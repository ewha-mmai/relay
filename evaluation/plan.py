"""Prepare lmms-eval inputs or print CPU-only evaluation plans.

The shell launcher calls --prepare once per task/ratio/shard before starting
lmms-eval. This module writes task files and condition metadata; it neither
loads model weights nor starts inference. --dry-run prints one JSON plan per
condition without creating task/output directories.
"""

import argparse
import json
import tempfile
from pathlib import Path

from evaluation.common import load_docs, runtime_read, save, validate_refs
from relay.config import MODELS, TASKS, profile
from relay.paths import ROOT


def _parse_args():
    """Parse and validate preparation options before writing any task files."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument(
        "--ratios", nargs="+", type=int, choices=[25, 15, 10], default=[25, 15, 10]
    )
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--output", type=Path)
    p.add_argument("--gpu", default="0")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--model-path")
    p.add_argument("--encoder-cache", type=Path)
    p.add_argument(
        "--encoder-cache-mode",
        choices=["readwrite", "read", "verify"],
        default="readwrite",
    )
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--task-dir", type=Path)
    a = p.parse_args()
    if a.output is None:
        a.output = ROOT / "outputs" / a.model
    # Shard IDs are zero-based and must identify exactly one partition.
    if a.num_shards < 1 or not 0 <= a.shard_index < a.num_shards:
        p.error("Invalid shard index/count")
    # Only 7B supports writing/verifying encoder caches through this entrypoint.
    if a.encoder_cache and a.model != "7b" and a.encoder_cache_mode != "read":
        p.error("30b/9b existing caches require --encoder-cache-mode read")
    if (
        a.encoder_cache
        and a.prepare
        and a.encoder_cache_mode in ("read", "verify")
        and not (
            a.encoder_cache if a.model == "9b" else a.encoder_cache / "objects"
        ).is_dir()
    ):
        p.error(
            f"Encoder cache missing: {a.encoder_cache}; select the existing model-specific project cache"
        )
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    if not a.dry_run and not a.prepare:
        p.error(
            "Run evaluation with run_*.sh; this module only prepares tasks or --dry-run"
        )
    # One temporary task directory represents exactly one worker condition.
    if a.prepare and (len(a.tasks) != 1 or len(a.ratios) != 1):
        p.error("--prepare requires one task and one R")
    return p, a


def main():
    """Print plans or materialize one worker's task, returning a CLI status."""
    p, a = _parse_args()
    # Resolve shared paths once. Every condition records the original manifest,
    # allowing the runtime to verify its contents and resume identity later.
    data_root = a.data.resolve()
    output_root = a.output.resolve()
    encoder_cache = str(a.encoder_cache.resolve()) if a.encoder_cache else None
    config_path = str(a.config.resolve()) if a.config else None
    for ratio in a.ratios:
        for task in a.tasks:
            docs = data_root / (task + ".jsonl")
            folder = output_root / f"r{ratio}" / task
            # Keep single-worker and sharded result layouts distinct. Mixing
            # them would make resume/merge read results from different runs.
            if a.num_shards > 1:
                if runtime_read(folder, "run_config.json").exists():
                    p.error(
                        "Existing single-GPU results; choose a new --output for sharded evaluation"
                    )
                folder = folder / "shards" / str(a.shard_index)
            elif (folder / "shards").exists():
                p.error(
                    "Existing sharded results; choose a new --output for single-GPU evaluation"
                )
            # Validate model/ratio/task settings even in prepare mode.
            config = profile(a.model, ratio, task, config_path=a.config)
            # Validate references when a manifest is available, but permit
            # planning before data installation. This branch writes no files.
            if a.dry_run:
                if docs.exists():
                    validate_refs(config, load_docs(docs, task))
                print(
                    json.dumps(
                        dict(
                            model=a.model,
                            ratio=ratio,
                            task=task,
                            documents=str(docs),
                            output=str(folder),
                            profile=config,
                            gpu=a.gpu,
                            num_shards=a.num_shards,
                            shard_index=a.shard_index,
                            encoder_cache=encoder_cache,
                            encoder_cache_mode=a.encoder_cache_mode,
                        ),
                        ensure_ascii=False,
                    )
                )
                continue
            # Resolve paths against the original manifest before HF loads the JSONL.
            rows = load_docs(docs, task)
            # Apply the global document limit before deterministic strided
            # sharding, matching condition.run_documents and worker identities.
            if a.limit:
                rows = rows[: a.limit]
            rows = rows[a.shard_index :: a.num_shards]
            # The launcher supplies and cleans its task directory. Standalone
            # callers may omit it to retain a newly created temporary directory.
            prepared = a.task_dir or Path(tempfile.mkdtemp(prefix="relay-task-"))
            prepared.mkdir(parents=True, exist_ok=True)
            datafile = prepared / "documents.jsonl"
            datafile.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            )
            # Preserve the original manifest path as well as shard coordinates;
            # the runtime uses them to validate and resume the same condition.
            condition = dict(
                task_dir=str(prepared.resolve()),
                model=a.model,
                ratio=ratio,
                task=task,
                documents=str(docs),
                output=str(folder),
                config=config_path,
                model_path=a.model_path,
                local_files_only=a.local_files_only,
                limit=a.limit,
                num_shards=a.num_shards,
                shard_index=a.shard_index,
                encoder_cache=encoder_cache,
                encoder_cache_mode=a.encoder_cache_mode,
            )
            save(prepared / "condition.json", condition)
            # lmms-eval resolves !function entries relative to the task module.
            # Reuse project callbacks rather than duplicating scoring logic.
            (prepared / "utils.py").write_text(
                "from evaluation.lmms_tasks import doc_to_text, doc_to_visual, process_results, aggregate\n"
            )
            # JSON quoting is valid YAML scalar quoting and handles spaces,
            # quotes and backslashes in dataset paths. Keep the one-token,
            # deterministic generation contract used by the model adapters.
            (prepared / "relay.yaml").write_text(f"""dataset_path: json
dataset_kwargs:
    data_files:
        test: {json.dumps(str(datafile))}
task: relay_{task}
test_split: test
output_type: generate_until
doc_to_text: !function utils.doc_to_text
doc_to_visual: !function utils.doc_to_visual
doc_to_target: answer
generation_kwargs:
    max_new_tokens: 1
    do_sample: false
    num_beams: 1
process_results: !function utils.process_results
metric_list:
    - metric: relay_macro_acc
      aggregation: !function utils.aggregate
      higher_is_better: true
""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
