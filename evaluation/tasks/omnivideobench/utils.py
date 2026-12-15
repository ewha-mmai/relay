"""OmniVideoBench MCQ adapter for the project's controlled one-token protocol."""

import re
from pathlib import Path


def doc_to_visual(doc):
    """Return the video path after checking that the local file exists."""
    path = Path(doc["video_path"])
    if not path.is_file():
        raise FileNotFoundError(f"OmniVideoBench video missing: {path}")
    return [str(path)]


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    # Exact question/candidate suffix is shared with the verified Q-only selector.
    """Build the fixed audio/video MCQ prompt and preserve candidate order."""
    return (
        "Watch the video and listen to its audio. Select the correct answer. "
        "Respond with only the letter (A, B, C, or D).\n"
        + doc["question"]
        + "\n"
        + "".join(o + "\n" for o in doc["candidates"])
    )


def doc_to_target(doc):
    """Return the annotated answer letter."""
    return doc["answer"]


def parse_answer(prediction):
    # Invalid or ambiguous output is incorrect, never a default answer choice.
    """Accept a single A-D letter with optional parentheses and terminal punctuation."""
    match = re.fullmatch(r"\s*\(?([A-D])\)?[.!]?\s*", prediction, re.IGNORECASE)
    return match.group(1).upper() if match else ""


def process_results(doc, results):
    """Return binary correctness under the strict answer parser."""
    return {"omnivideobench_accuracy": float(parse_answer(results[0]) == doc["answer"])}
