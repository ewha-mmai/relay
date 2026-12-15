"""lmms-eval prompt and macro-score functions for ReLay portable documents."""

import json
import os
from pathlib import Path
from evaluation.common import document_records, runtime_read
from functools import lru_cache


@lru_cache(maxsize=8)
def _results(folder, stamp):
    return {row["question_id"]: row for row in document_records(folder)}


def doc_to_text(doc, **kwargs):
    return doc["prompt"]


def doc_to_visual(doc):
    return [doc["video"]]


def process_results(doc, results):
    condition = json.loads(Path(os.environ["RELAY_LMMS_CONDITION"]).read_text())
    qid = str(doc["question_id"])
    metrics = runtime_read(condition["output"], "progress.json")
    row = _results(condition["output"], metrics.stat().st_mtime_ns)[qid]
    if (
        row["state"] != "completed"
        or len(results) != 1
        or row["prediction"] != results[0]
    ):
        raise ValueError(f"lmms-eval response differs from durable ReLay record: {qid}")
    return {"relay_macro_acc": {"category": doc["category"], "score": row["score"]}}


def aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["category"], []).append(row["score"])
    return (
        sum(sum(scores) / len(scores) for scores in groups.values()) / len(groups) * 100
        if groups
        else 0.0
    )
