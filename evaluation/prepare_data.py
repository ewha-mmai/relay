#!/usr/bin/env python3
"""Prepare benchmark JSONLs from local annotations without downloads.

Use --ensure to create a missing input using discovered dataset paths. Explicit
conversion accepts --annotations and --video-root. Both call the same prepare()
function; automatic preparation does not launch a second Python process.
"""

import argparse
import fcntl
import json
import os
import tempfile
from pathlib import Path
from evaluation.common import ROOT, setup, save


def prepare(task, annotations, video_root, output, relative_video_paths=False):
    """Convert local annotations to evaluation JSONL, preserving document order.

    Validate IDs, answers, and video files before writing the converted rows.
    This function is shared by explicit conversion and automatic preparation.

    Args:
        task: Supported benchmark name, validated by the command-line parser.
        annotations: Local JSON array, JSONL, or Hugging Face Arrow file.
        video_root: Directory used to resolve relative or relocated video paths.
        output: Destination JSONL; a sibling .manifest.json records its schema.
        relative_video_paths: Store paths relative to the JSONL parent directory
            instead of absolute paths, allowing the project tree to be relocated.

    All rows are validated before writing. Explicit conversion writes directly
    to output; ensure() supplies a temporary path for safer publication. This
    function neither downloads data nor computes encoder features.
    """
    annotations, video_root, output = map(Path, (annotations, video_root, output))
    # Make bundled task dependencies available before importing prompt helpers.
    setup()
    # Arrow input reuses an existing local HF dataset. Text inputs accept either
    # a JSON array or one JSON object per nonblank line; retain source order.
    if annotations.suffix == ".arrow":
        from datasets import Dataset

        docs = Dataset.from_file(str(annotations))
    else:
        raw = annotations.read_text()
        docs = (
            json.loads(raw)
            if raw.lstrip().startswith("[")
            else [json.loads(line) for line in raw.splitlines() if line.strip()]
        )
    # Use the same benchmark prompt builders as evaluation, so preparation
    # does not introduce a separate prompt format or reorder answer choices.
    if task == "avut_human":
        from evaluation.tasks.avut.utils import avut_doc_to_text as text, task_map
    elif task == "worldsense":
        from evaluation.tasks.worldsense.utils import worldsense_doc_to_text as text
    else:
        from evaluation.tasks.omnivideobench.utils import doc_to_text as text
    rows = []
    seen = set()
    # doc_id is the original row index used by existing encoder-cache lookups.
    # Do not sort, filter, or renumber the source annotations during conversion.
    for i, doc in enumerate(docs):
        # Prefer an explicit question ID, then benchmark-specific IDs, then the
        # source index. Normalize IDs to strings before checking uniqueness.
        qid = str(doc.get("question_id", doc.get("QA_id", doc.get("index", i))))
        if qid in seen:
            raise ValueError(f"Duplicate question ID {qid}")
        seen.add(qid)
        # Keep valid absolute paths. Otherwise resolve under video_root, first
        # preserving relative subdirectories and then trying the basename.
        video = Path(doc["video_path"])
        if not video.is_absolute() or not video.is_file():
            relative = Path(doc["video_path"])
            video = (
                video_root / relative
                if not relative.is_absolute()
                else video_root / relative.name
            )
            if not video.is_file():
                video = video_root / relative.name
        if not video.is_file():
            raise FileNotFoundError(video)
        # Preserve AVUT's one-letter suffix and category abbreviations. Other
        # benchmarks expose their grouping through domain or audio_type.
        if task == "avut_human":
            prompt = text(
                doc,
                {
                    "post_prompt": "\nRespond with only the letter (A, B, C, or D) of the correct option."
                },
            )
            category = task_map.get(doc["task_type"], doc["task_type"])
        else:
            prompt = text(doc)
            category = doc["domain"] if task == "worldsense" else doc["audio_type"]
        # Reject malformed annotations instead of silently changing their labels.
        if doc["answer"] not in "ABCD" or len(doc["answer"]) != 1:
            raise ValueError(f"Invalid answer {qid}")
        # Retain original_doc for provenance and model-specific consumers.
        # Relative video paths are anchored to output.parent, not the shell cwd.
        rows.append(
            dict(
                task=task,
                doc_id=i,
                question_id=qid,
                video=(
                    os.path.relpath(video.resolve(), output.resolve().parent)
                    if relative_video_paths
                    else str(video.resolve())
                ),
                prompt=prompt,
                answer=doc["answer"],
                category=category,
                original_doc=doc,
            )
        )
    # Publish only after every input row has passed validation. The manifest
    # describes the converted document schema; it is not encoder-cache metadata.
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    save(
        output.with_suffix(".manifest.json"),
        dict(task=task, count=len(rows), schema="relay-documents-v1"),
    )
    print(f"Wrote {len(rows)} documents: {output}")



def ensure(task, output):
    """Create a missing/empty JSONL from local datasets under an exclusive lock.

    An existing nonempty file is preserved without freshness or content checks.
    RELAY_<BENCHMARK>_ANNOTATIONS overrides annotation discovery, and
    RELAY_<BENCHMARK>_VIDEO_ROOT overrides the corresponding video directory.
    Dataset and HF roots default to sibling project locations and can be changed
    through RELAY_DATASETS_ROOT and HF_HOME.

    Ambiguous/missing inputs raise errors. Conversion runs in this process via
    prepare(); temporary files are removed even when conversion fails.
    """
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Serialize preparation when multiple model launchers start together.
    with (output.parent / ("." + task + ".prepare.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Recheck after acquiring the lock: another launcher may have completed
        # preparation while this process was waiting. Existing inputs win.
        if output.is_file() and output.stat().st_size:
            return
        # Root overrides support local installations without downloading datasets
        # or embedding one machine's absolute paths in the evaluation inputs.
        datasets = Path(
            os.environ.get("RELAY_DATASETS_ROOT", ROOT.parent.parent / "datasets")
        )
        hf = Path(os.environ.get("HF_HOME", ROOT.parent.parent / "hf_cache"))
        names = {
            "avut_human": "AVUT",
            "worldsense": "WORLDSENSE",
            "omnivideobench": "OMNIVIDEOBENCH",
        }
        key = names[task]
        # Explicit annotation paths take precedence. Automatic discovery must
        # find exactly one candidate rather than guess between dataset versions.
        explicit = os.environ.get(f"RELAY_{key}_ANNOTATIONS")
        if explicit:
            annotation = Path(explicit)
        elif task == "avut_human":
            annotation = datasets / "AVUTBenchmark/AV_Human_filtered_data.json"
        elif task == "worldsense":
            candidates = sorted(
                (hf / "datasets/lmms-lab___worldsense/default/0.0.0").glob(
                    "*/worldsense-test.arrow"
                )
            )
            if len(candidates) != 1:
                raise ValueError(
                    "Set RELAY_WORLDSENSE_ANNOTATIONS to the original test JSON/JSONL/Arrow"
                )
            annotation = candidates[0]
        else:
            candidates = [
                datasets / "OmniVideoBench" / name
                for name in ("annotations.json", "dataset.json", "annotations.jsonl")
            ]
            candidates = [p for p in candidates if p.is_file()]
            if len(candidates) != 1:
                raise ValueError(
                    "Set RELAY_OMNIVIDEOBENCH_ANNOTATIONS to the original evaluation JSON/JSONL; preserve its document order"
                )
            annotation = candidates[0]
        # Resolve the media root independently from the annotation location.
        # Check prerequisites before creating a temporary conversion output.
        defaults = {
            "avut_human": datasets / "AVUTBenchmark",
            "worldsense": hf / "WorldSense",
            "omnivideobench": datasets / "OmniVideoBench/videos",
        }
        videos = Path(os.environ.get(f"RELAY_{key}_VIDEO_ROOT", defaults[task]))
        if not annotation.is_file():
            raise FileNotFoundError(f"{annotation}; set RELAY_{key}_ANNOTATIONS")
        if not videos.is_dir():
            raise FileNotFoundError(f"{videos}; set RELAY_{key}_VIDEO_ROOT")
        # Publish only complete JSONLs. Keep temporary files beside the output so
        # relative video paths retain the same base directory after publication.
        with tempfile.NamedTemporaryFile(
            dir=output.parent, suffix=".jsonl", delete=False
        ) as stream:
            temp = Path(stream.name)
        manifest = temp.with_suffix(".manifest.json")
        try:
            # Share the converter directly; no subprocess or second CLI parser
            # is needed for the automatic preparation path.
            prepare(task, annotation.resolve(), videos.resolve(), temp,
                    relative_video_paths=True)
            # Each rename publishes a complete file. The pair is not a single
            # transaction: publish the manifest before exposing the final JSONL.
            manifest.replace(output.with_suffix(".manifest.json"))
            temp.replace(output)
            print(f"Prepared missing evaluation input: {output}", flush=True)
        finally:
            # Paths already renamed no longer exist; missing_ok also handles
            # partial conversion failures without masking the original error.
            temp.unlink(missing_ok=True)
            manifest.unlink(missing_ok=True)



def main():
    """Dispatch automatic preparation or explicit conversion from the CLI.

    The shell launcher uses --ensure before GPU workers start. Explicit mode
    accepts caller-provided paths and may overwrite an existing output JSONL.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["avut_human", "worldsense", "omnivideobench"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ensure", action="store_true", help="Create a missing JSONL using local dataset discovery")
    parser.add_argument("--annotations", type=Path, help="Original JSON, JSONL, or Arrow annotations")
    parser.add_argument("--video-root", type=Path)
    parser.add_argument("--relative-video-paths", action="store_true")
    args = parser.parse_args()
    # Keep modes unambiguous: discovery uses environment variables, whereas
    # explicit conversion requires both annotation and video-root arguments.
    if args.ensure:
        if args.annotations is not None or args.video_root is not None or args.relative_video_paths:
            parser.error("--ensure discovers paths from the environment; use explicit conversion options without --ensure")
        try:
            ensure(args.task, args.output)
        except (ValueError, OSError) as error:
            parser.exit(2, f"Cannot prepare {args.task}: {error}\n")
    else:
        if args.annotations is None or args.video_root is None:
            parser.error("Explicit conversion requires --annotations and --video-root; use --ensure for automatic preparation")
        prepare(args.task, args.annotations, args.video_root, args.output,
                relative_video_paths=args.relative_video_paths)


if __name__ == "__main__":
    main()
