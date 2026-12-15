"""Shared portable document I/O and configuration validation."""

import copy
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from relay.paths import ROOT

# Environment references may point to several historical manifest formats.
REFERENCE_SUFFIXES = ("REFERENCE", "REFERENCE_PATH", "PLAN_PATH", "TARGETS")
DOCUMENT_FIELDS = ("question_id", "video", "prompt", "answer", "original_doc")
METRIC_CSV_FIELDS = [
    "method",
    "task",
    "domain",
    "raw_pred",
    "parsed_pred",
    "gt",
    "pred",
    "score",
    "ttft_sec",
]
RUNTIME_ENV_PREFIXES = (
    "OMNI_",
    "OMNIVINCI_",
    "QWEN_OMNI_",
    "LMMS_",
    "L15_",
    "L17_",
    "EARLY_MODALITY_",
    "FRONTLOADED_",
    "RELAY_INITIAL_",
    "RELAY_BUDGET_",
    "RELAY_FIXED_BUDGET",
    "RELAY_AV_RETENTION",
    "RELAY_STAGE_SHAPE",
)


def setup():
    """Make bundled media utilities available without external installation."""
    path = str(ROOT / "third_party/qwen-omni-utils/src")
    if path not in sys.path:
        sys.path.insert(0, path)


def save(path, value):
    """Replace a JSON file atomically after writing its temporary sibling."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def load_docs(path, task):
    """Validate JSONL documents and resolve media paths beside the manifest."""
    docs = [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
    seen = set()
    for doc in docs:
        for key in DOCUMENT_FIELDS:
            if key not in doc:
                raise ValueError(f"Missing {key} in {path}")
        qid = str(doc["question_id"])
        if qid in seen:
            raise ValueError(f"Duplicate question ID: {qid}")
        seen.add(qid)
        doc["question_id"] = qid
        doc["task"] = task
        video = Path(doc["video"]).expanduser()
        if not video.is_absolute():
            video = Path(path).resolve().parent / video
        doc["video"] = str(video.resolve())
    return docs


def validate_refs(config, docs):
    """Validate current fixed-mode cost targets before model loading."""
    if config.get("budget_mode") == "fixed":
        from relay.budget.fixed import target_value

        for doc in docs:
            target_value(config["fixed_budget"]["target"], doc["question_id"])


def summary(rows):
    """Compute category-macro accuracy from completed documents only.

    Empty or incomplete evaluations remain failed; pending work is never
    classified as a document OOM by this generic summary.
    """
    good = [r for r in rows if r["state"] == "completed"]
    categories = {}
    for r in good:
        categories.setdefault(r["category"], []).append(r["score"])
    macro = (
        sum(sum(v) / len(v) for v in categories.values()) / len(categories) * 100
        if categories
        else None
    )
    return dict(
        state="completed" if len(good) == len(rows) and rows else "failed",
        attempted=len(rows),
        completed=len(good),
        failed=len(rows) - len(good),
        macro_acc=macro,
        category_counts={k: len(v) for k, v in categories.items()},
    )


def clean_environment():
    """Copy the environment without settings inherited from another condition."""
    return {
        k: v for k, v in os.environ.items() if not k.startswith(RUNTIME_ENV_PREFIXES)
    }


def runtime_dir(folder):
    """Internal evidence is outside user-facing result directories."""
    folder = Path(folder).resolve()
    try:
        identity = str(folder.relative_to(ROOT))
    except ValueError:
        identity = str(folder)
    return ROOT / ".cache/evaluation" / hashlib.sha256(identity.encode()).hexdigest()


def runtime_read(folder, name):
    """Prefer current internal state, falling back to a legacy output file."""
    current = runtime_dir(folder) / name
    return current if current.exists() else Path(folder) / name


def document_records(folder):
    """Read results from metrics; retain compatibility with earlier JSON records."""
    folder = Path(folder)
    records = {}
    internal = runtime_dir(folder)
    # Later sources override earlier records with the same question ID.
    # Preserve this precedence so durable progress retains original failures.
    for directory in (
        folder / "documents",
        folder / ".relay_state/documents",
        internal / "documents",
        internal / ".relay_state/documents",
    ):
        for path in directory.glob("*.json"):
            row = json.loads(path.read_text())
            records[row["question_id"]] = row
    path = folder / "metrics.jsonl"
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("type") == "document_result":
                    records[row["question_id"]] = row
    progress = runtime_read(folder, "progress.json")
    if progress.exists():
        records.update(json.loads(progress.read_text()).get("results", {}))
    return list(records.values())


def _load_progress(folder):
    """Read current or legacy progress without discarding unrelated fields."""
    source = runtime_read(folder, "progress.json")
    return json.loads(source.read_text()) if source.exists() else {}


def save_document(folder, row):
    """Keep resume IDs and original failure evidence in the existing progress file."""
    folder = Path(folder)
    path = runtime_dir(folder) / "progress.json"
    progress = _load_progress(folder)
    progress.setdefault("results", {})[row["question_id"]] = row
    progress.update(state=row["state"], question_id=row["question_id"])
    save(path, progress)


def preserve_records(folder, rows):
    """Merge resume records while retaining progress metadata and error evidence."""
    path = runtime_dir(folder) / "progress.json"
    progress = _load_progress(folder)
    progress.setdefault("results", {}).update({row["question_id"]: row for row in rows})
    save(path, progress)


def metric_fields(row):
    """Select the shared metric schema and normalize score and timing values."""
    result = {key: row.get(key) for key in METRIC_CSV_FIELDS}
    if result["score"] is not None:
        result["score"] = int(float(result["score"]))
    if isinstance(result["ttft_sec"], (int, float)):
        result["ttft_sec"] = round(result["ttft_sec"], 3)
    return result


def write_metrics(folder, row):
    """Native model metrics use the same compact schema as Qwen outputs."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    row = metric_fields(row)
    with (folder / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    path = folder / "metrics.csv"
    header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=METRIC_CSV_FIELDS)
        if header:
            writer.writeheader()
        writer.writerow(row)


def compatible_identity(previous, current):
    """Allow repository mount-prefix changes; historical relocations are archived."""

    def normalize(value):
        # Normalize a copy: callers still need the original run identities.
        data = copy.deepcopy(value)
        config = data.get("profile", {})
        # Renaming the initial fractions preserves execution and resume identity.
        environment = config.get("environment", {})
        for modality in ("AUDIO", "VIDEO"):
            old = f"OMNI_V3_INITIAL_{modality}_FRACTION"
            new = f"RELAY_INITIAL_{modality}_FRACTION"
            if old in environment and (
                new not in environment or environment[new] == environment[old]
            ):
                environment[new] = environment.pop(old)
        # Public naming metadata does not change execution. Normalize it away
        # when comparing historical resume identities, but keep all budgets,
        # hashes, boundaries and model revisions in the comparison.
        for field in ("profile_id", "model", "ratio", "method", "runtime_method"):
            config.pop(field, None)
        # These retired 7B environment fields have no runtime readers. Their
        # removal must not invalidate completed documents on an otherwise
        # identical run; retain strict comparison for every active setting.
        if data.get("model") == "7b":
            environment = config.get("environment", {})
            for key in (
                "OMNI_FORCE_DEVICE_MAP",
                "OMNI_SINGLE_TOKEN_EVAL",
                "OMNI_S14_A70_INITIAL_SCALE",
            ):
                environment.pop(key, None)
        # Profile cleanup removes provenance and options no active backend reads.
        if data.get("model") in ("30b", "9b"):
            for field in (
                "source_profile",
                "source_model_args_sha256",
                "verified_source_macro",
            ):
                config.pop(field, None)
            environment = config.get("environment", {})
            retired = (
                ("OMNI_FORCE_DEVICE_MAP", "OMNI_SINGLE_TOKEN_EVAL")
                if data["model"] == "30b"
                else ("OMNIVINCI_DISABLE_ADAPTIVE_AV",)
            )
            for key in retired:
                environment.pop(key, None)
            if data["model"] == "9b":
                # Variant A used the same default input builder. Only that
                # historical value is equivalent; other variants stay distinct.
                if environment.get("OMNIVINCI_S16_INPUT_VARIANT") == "A":
                    environment.pop("OMNIVINCI_S16_INPUT_VARIANT")
                if environment.get("OMNIVINCI_S14_HIGH_AUDIO60") == "1":
                    environment.pop("OMNIVINCI_S14_HIGH_AUDIO60")
                config.get("runtime", {}).pop("cost_tolerance", None)
        # Only the disabled historical workspace option is equivalent to absence.
        environment = config.get("environment", {})
        if environment.get("OMNI_REUSE_STATS_WORKSPACE") == "0":
            environment.pop("OMNI_REUSE_STATS_WORKSPACE")
        model_args = config.get("model_args", {})
        if "method" in model_args:
            from relay.core import canonical_method

            model_args["method"] = canonical_method(model_args["method"])
        # Historical 7B class defaults were implicit. Materialize only those
        # exact defaults for identity comparison; changed YAML bounds still fail.
        if data.get("model") == "7b" and model_args.get("method") == "relay":
            environment = config.setdefault("environment", {})
            environment.pop("OMNI_BOUNDARY_START_" + "EXPERIMENT", None)
            environment.setdefault("OMNI_BOUNDARY_START_LAYER", "14")
            environment.setdefault("OMNI_V3_REMOVE_AV_BEFORE", "23")
        prior = config.get("model_args", {}).get("OMNI_LLM_PRIOR_PATH") or config.get(
            "runtime", {}
        ).get("prior_path")
        prefix = (
            prior.split("/configs/priors/")[0]
            if isinstance(prior, str) and "/configs/priors/" in prior
            else str(ROOT)
        )

        def visit(item):
            if isinstance(item, dict):
                return {k: visit(v) for k, v in item.items()}
            if isinstance(item, list):
                return [visit(v) for v in item]
            if isinstance(item, str):
                if item.startswith(prefix + "/"):
                    item = "${ROOT}/" + item[len(prefix) + 1 :]
                return item
            return item

        return visit(data)

    old = normalize(previous)
    new = normalize(current)
    return old == new


if __name__ == "__main__":
    print(runtime_dir(sys.argv[1]))
