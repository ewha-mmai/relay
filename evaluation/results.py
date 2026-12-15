"""Merge document shards and report durable ReLay evaluation results.

The shell launcher calls ``merge`` after a multi-GPU condition finishes and
``report`` after its condition queue ends. This module consumes saved evidence;
it does not load a model, run inference, retry documents, or schedule workers.

Outputs include a condition-level summary and merged public metrics, plus an
internal queue-status record and an optional terminal accuracy table. Original
shard evidence remains available for failure analysis and resume.
"""

import argparse
import csv
import json
from pathlib import Path
from relay.config import TASKS, MODELS
from evaluation.common import (
    save,
    runtime_dir,
    load_docs,
    summary,
    document_records,
    METRIC_CSV_FIELDS,
    metric_fields,
)


def finish_queue(args, failed, blocked, print_table=False):
    """Persist queue status and optionally print scores for the requested ratios.

    Args:
        args: Namespace containing output, model, ratios, and optional limit.
        failed: Recorded condition failures, each with ratio, task, returncode.
        blocked: Task names blocked by the queue controller.
        print_table: Whether to print the three-benchmark accuracy table.

    Returns:
        1 when the supplied failure list is nonempty, otherwise 0. Queue status
        follows that list; individual cell states still come from summaries.
        Missing summaries are pending, even if the queue itself has no failures.
    """
    base = args.output.resolve()
    # Keep controller evidence in the internal runtime directory, separate from
    # the public per-condition metrics. Sorting makes blocked-task output stable.
    save(
        runtime_dir(base) / "queue_status.json",
        dict(
            state="failed" if failed else "completed",
            failures=failed,
            blocked_tasks=sorted(blocked),
        ),
    )
    # Always show all three supported benchmarks. A task omitted from this run
    # remains pending unless an existing summary is present in the output root.
    table = []
    for ratio in args.ratios:
        cells = {}
        for task in TASKS:
            path = base / f"r{ratio}" / task / "summary.json"
            cells[task] = (
                json.loads(path.read_text())
                if path.exists()
                else {"state": "pending", "macro_acc": None}
            )
        # A worker failure takes precedence over a saved score: an old summary
        # must not make a failed condition appear successful.
        for failure in failed:
            if failure["ratio"] == ratio:
                cells[failure["task"]] = dict(
                    cells[failure["task"]],
                    state="failed",
                    worker_returncode=failure["returncode"],
                )
        # Avg is an equal-weight mean of the three benchmark macro accuracies,
        # not a pooled document accuracy. Suppress it if any cell is incomplete.
        complete = all(c["state"] == "completed" for c in cells.values())
        table.append(
            dict(
                ratio=ratio,
                cells=cells,
                avg_acc=(
                    sum(c["macro_acc"] for c in cells.values()) / 3
                    if complete
                    else None
                ),
            )
        )
    if print_table:
        if args.limit is not None:
            print(
                f"Partial evaluation: --limit {args.limit}; not full-benchmark accuracy"
            )
        print(f"ReLay {args.model} | Macro ACC (%)")
        print("R     AVUT          WorldSense    OmniVideoBench  Avg")

        def cell(value):
            """Show failure/pending states instead of presenting partial scores."""
            score = value.get("macro_acc")
            if value["state"] != "completed":
                return value["state"]
            return "--" if score is None else f"{score:.2f}"

        for row in table:
            values = [cell(row["cells"][task]) for task in TASKS]
            avg = "--" if row["avg_acc"] is None else f"{row['avg_acc']:.2f}"
            print(
                f"{row['ratio']:<5} {values[0]:<13} {values[1]:<13} {values[2]:<15} {avg}"
            )
        print(f"Results: {base}")
    return int(bool(failed))


def merge(folder, documents, task, count, limit=None):
    """Validate shard assignments and aggregate one task/ratio condition.

    Args:
        folder: Condition output directory containing shards/0, shards/1, etc.
        documents: Prepared document file defining input order and question IDs.
        task: Benchmark name passed to the shared document loader.
        count: Number of shards; CLI callers must supply a positive integer.
        limit: Optional prefix length, applied before assigning shard documents.

    Returns:
        0 only for a completed merged summary; 1 for incomplete/failed results.
        Duplicate or misplaced records raise ValueError instead of being hidden.

    Accuracy is recomputed from document records, never by averaging shard
    scores. The shared summary helper averages category accuracies over completed
    documents; failed records retain their failure status and counts.
    """
    folder = Path(folder)
    docs = load_docs(documents, task)
    if limit is not None:
        docs = docs[:limit]
    rows = []
    pending = []
    seen = set()
    for rank in range(count):
        shard = folder / "shards" / str(rank)
        # Reproduce the controller's strided partition exactly. Apply --limit
        # globally first so a partial run has the same expected IDs as its workers.
        expected = docs[rank::count]
        expected_ids = {doc["question_id"] for doc in expected}
        actual_ids = set()
        # The shared reader resolves durable records across current and legacy
        # evidence locations. "seen" also rejects duplicates across shards.
        for row in document_records(shard):
            qid = row["question_id"]
            if qid not in expected_ids or qid in seen:
                raise ValueError(f"Duplicate or incorrectly assigned document: {qid}")
            actual_ids.add(qid)
            seen.add(qid)
            rows.append(row)
        # Missing records are pending, not attempted-document failures or OOMs.
        pending.extend(sorted(expected_ids - actual_ids))
    result = summary(rows)
    result.update(
        expected=len(docs),
        pending=len(pending),
        pending_question_ids=pending,
        num_shards=count,
    )
    # A successful subset cannot make an incomplete condition successful.
    if pending:
        result["state"] = "failed"
    save(folder / "summary.json", result)
    # Keep raw shard evidence and expose convenient combined metrics at the parent.
    for name in ("metrics.jsonl", "metrics.csv"):
        sources = [folder / "shards" / str(rank) / name for rank in range(count)]
        sources = [path for path in sources if path.exists()]
        if not sources:
            continue
        dest = folder / name
        temp = dest.with_suffix(dest.suffix + ".tmp")
        # Public JSONL contains sample metrics only. Controller/document-result
        # records stay in the original evidence and are not copied as samples.
        if name.endswith(".jsonl"):
            with temp.open("w") as out:
                for source in sources:
                    with source.open() as stream:
                        for line in stream:
                            if not line.strip():
                                continue
                            row = json.loads(line)
                            if row.get("type") == "sample" or "type" not in row:
                                out.write(
                                    json.dumps(metric_fields(row), ensure_ascii=False)
                                    + "\n"
                                )
        else:
            # The public CSV uses a fixed schema; extra internal fields from
            # older shard CSVs are intentionally ignored by DictWriter.
            columns = list(METRIC_CSV_FIELDS) if name == "metrics.csv" else []
            for source in sources:
                with source.open(newline="") as stream:
                    for key in csv.DictReader(stream).fieldnames or []:
                        if name != "metrics.csv" and key not in columns:
                            columns.append(key)
            with temp.open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore")
                writer.writeheader()
                for source in sources:
                    with source.open(newline="") as stream:
                        writer.writerows(csv.DictReader(stream))
        # Publish each completed metrics file with a rename, avoiding a partly
        # written destination. This is per-file, not a multi-file transaction.
        temp.replace(dest)
    print(
        f"Merged {len(rows)}/{len(docs)} documents; state={result['state']}; macro_acc={result['macro_acc']}"
    )
    return int(result["state"] != "completed")


def main():
    """Dispatch the merge/report CLI used by scripts/base/eval_relay.sh.

    Both commands return a process exit status for the shell controller. Merge
    validates its shard count; report reads condition failures from JSONL rather
    than inferring worker success from the existence of output files.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    merge_parser = commands.add_parser("merge", help="Merge disjoint document shards")
    merge_parser.add_argument("--output", type=Path, required=True)
    merge_parser.add_argument("--documents", type=Path, required=True)
    merge_parser.add_argument("--task", required=True)
    merge_parser.add_argument("--num-shards", type=int, required=True)
    merge_parser.add_argument("--limit", type=int)
    report_parser = commands.add_parser(
        "report", help="Report evaluation queue results"
    )
    report_parser.add_argument("--model", choices=MODELS, required=True)
    report_parser.add_argument("--ratios", type=int, nargs="+", required=True)
    report_parser.add_argument("--output", type=Path, required=True)
    report_parser.add_argument("--queue-failures", type=Path, required=True)
    report_parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "merge":
        if args.num_shards < 1:
            merge_parser.error("--num-shards must be positive")
        return merge(
            args.output, args.documents, args.task, args.num_shards, args.limit
        )
    # Each nonblank line is one controller-recorded condition failure. Keep the
    # original failure fields when persisting the final queue-status record.
    failed = [
        json.loads(line)
        for line in args.queue_failures.read_text().splitlines()
        if line.strip()
    ]
    return finish_queue(args, failed, {r["task"] for r in failed}, print_table=True)


if __name__ == "__main__":
    raise SystemExit(main())
