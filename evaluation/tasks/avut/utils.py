"""AVUT video lookup, MCQ prompts, answer parsing, and scoring helpers."""

import os

VIDEO_ROOT = os.environ.get(
    "AVUT_VIDEO_ROOT", "/workspace/LV_understanding/datasets/AVUTBenchmark"
)

video_path_cache = {}
for root, dirs, files in os.walk(VIDEO_ROOT):
    for file in files:
        if file.endswith(".mp4"):
            video_path_cache[file] = os.path.join(root, file)


########################################
# 1. VIDEO LOADER
########################################
def avut_doc_to_visual(doc):
    """Resolve a video by basename using the prebuilt index, with a root-path fallback."""
    video_name = os.path.basename(doc["video_path"])

    if video_name in video_path_cache:
        real_video_path = video_path_cache[video_name]
    else:
        print(f"[WARNING] Video not found: {video_name}")
        real_video_path = os.path.join(VIDEO_ROOT, video_name)

    return [real_video_path]


########################################
# 2. PROMPT
########################################
def avut_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """Format the question and nonempty choices without changing the benchmark prompt."""
    question = doc["question"]

    # Build labeled choices directly from the source JSON option_A through option_D fields.
    options = [
        f"A. {doc.get('option_A', '')}",
        f"B. {doc.get('option_B', '')}",
        f"C. {doc.get('option_C', '')}",
        f"D. {doc.get('option_D', '')}",
    ]

    prompt = "Select the best answer to the following multiple-choice question based on the video.\n\n"
    prompt += f"Question: {question}\nOptions:\n"

    for opt in options:
        # Include a choice only when its stripped text extends beyond the label.
        if len(opt.strip()) > 3:
            prompt += opt + "\n"

    # Append the optional task-specific prompt suffix supplied by the caller.
    if lmms_eval_specific_kwargs and "post_prompt" in lmms_eval_specific_kwargs:
        prompt += lmms_eval_specific_kwargs["post_prompt"]

    return prompt


########################################
# 3. TARGET
########################################
def avut_doc_to_target(doc):
    """Return the annotated answer letter."""
    return doc["answer"]


########################################
# 4. ANSWER PARSING
########################################
def parse_answer(pred):
    """Parse an answer prefix using the historical AVUT fallback behavior."""
    pred = pred.strip().upper()

    # Accept the first matching A/B/C/D prefix after stripping and uppercasing.
    for ch in ["A", "B", "C", "D"]:
        if pred.startswith(ch):
            return ch

    # Preserve the historical fallback to A when no answer prefix matches.
    return "A"


########################################
# 5. PROCESS RESULT
########################################
# Map source task_type labels to the two-letter categories used in the OmniZip paper.
task_map = {
    "Audio Event Location": "EL",
    "Audio Object Matching": "OM",
    "Audio OCR Matching": "OR",
    "Audio Information Extraction": "IE",
    "Audio Content Counting": "CC",
    "Audio Character Matching": "CM",
}


def avut_process_results(doc, results):
    """Score one prediction and attach its mapped task category for aggregation."""
    pred = results[0]
    pred_ans = parse_answer(pred)
    gt = doc["answer"]

    print(
        f"[PARSE_DEBUG][avut] raw_pred={pred!r} parsed={pred_ans!r} gt={gt!r}",
        flush=True,
    )

    score = 1.0 if pred_ans == gt else 0.0

    raw_task = doc.get("task_type", "unknown")

    # Use UNKNOWN for source task labels outside the known category mapping.
    omnizip_task = task_map.get(raw_task, "UNKNOWN")

    return {"avut_score": {"score": score, "task_type": omnizip_task}}


########################################
# 6. AGGREGATE
########################################
from collections import defaultdict

ORDER = ["EL", "OR", "OM", "IE", "CC", "CM"]


def avut_aggregate_results(results):
    """Print category accuracies and return document-weighted overall accuracy in percent."""
    task_stats = defaultdict(lambda: {"correct": 0, "total": 0})

    for r in results:
        if not isinstance(r, dict):
            continue
        # lmms-eval may pass either:
        # 1) {"score": ..., "task_type": ...} (metric value only), or
        # 2) {"avut_score": {"score": ..., "task_type": ...}}.
        entry = r.get("avut_score", r)
        if not isinstance(entry, dict):
            continue
        task = entry.get("task_type", "UNKNOWN")
        score = float(entry.get("score", 0.0))
        task_stats[task]["total"] += 1
        task_stats[task]["correct"] += score

    print("\n===== AVUT Task-wise Results =====")

    total = 0
    correct = 0

    for t in ORDER:
        if t in task_stats:
            s = task_stats[t]
            acc = s["correct"] / s["total"] * 100
            print(f"{t}: {acc:.2f}")

            total += s["total"]
            correct += s["correct"]

    # Include categories outside the preferred display order, such as UNKNOWN.
    for t, s in task_stats.items():
        if t not in ORDER:
            acc = s["correct"] / s["total"] * 100
            print(f"{t}: {acc:.2f}")

            total += s["total"]
            correct += s["correct"]

    if total == 0:
        print("\nOverall: 0.00 (no valid samples)")
        return 0.0

    overall = correct / total * 100
    print(f"\nOverall: {overall:.2f}")

    return overall


def avut_select_requested_docs(dataset):
    """Apply an ordered AVUT subset only when an explicit selection file is configured."""
    import json
    from pathlib import Path

    path = os.environ.get("QWEN_OMNI_AVUT_IDS_FILE")
    if not path:
        return dataset
    ids = [str(q) for q in json.loads(Path(path).read_text())]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate AVUT subset IDs")
    lookup = {str(row["QA_id"]): i for i, row in enumerate(dataset)}
    missing = set(ids) - lookup.keys()
    if missing:
        raise ValueError(f"Missing AVUT subset IDs: {sorted(missing)[:10]}")
    return dataset.select([lookup[q] for q in ids])
