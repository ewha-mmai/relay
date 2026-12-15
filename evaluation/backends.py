"""Build model-specific document inference functions for evaluation workers.

Imports are centralized here; weights are loaded only when a backend factory
is called. Each returned callable accepts one prepared document and returns
(prediction, score, metadata). Exceptions propagate to the condition controller
so initialization failures and document failures retain their original evidence.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch
from huggingface_hub import snapshot_download
from relay.config import MODELS, MODEL_REVISIONS



def qwen_backend(args, config, folder):
    """Load a 7B/30B Qwen wrapper and return a single-document inference closure.

    Apply the resolved profile before constructing the wrapper. Model-loading and
    document errors propagate to the condition controller for durable recording.
    """
    # Configure the Qwen wrapper and its per-document metric/token artifacts
    # before constructing the selected wrapper. Imports do not load weights.
    os.environ.update(config["environment"])
    if "OMNI_LLM_BOUNDARY_REFERENCE_PATH" in config["environment"]:
        os.environ["RELAY_BOUNDARY_REFERENCE_PATH"] = config["environment"][
            "OMNI_LLM_BOUNDARY_REFERENCE_PATH"
        ]
    os.environ["QWEN_OMNI_METRICS_JSONL"] = str(folder / "metrics.jsonl")
    os.environ["QWEN_OMNI_TOKEN_CSV"] = str(folder / "token_counts.csv")

    # Shared-v1 Qwen indexes restore processor inputs and encoder features.
    encoder_cache = getattr(args, "encoder_cache", None)
    if args.model in ("7b", "30b"):
        for key in (
            "OMNI_ENCODER_CACHE_DIR",
            "OMNI_ENCODER_CACHE_MODE",
            "OMNI_ENCODER_CACHE_DIRECT",
            "OMNI_CACHE_SOURCE_FIELDS",
        ):
            os.environ.pop(key, None)
        if encoder_cache:
            cache_mode = getattr(args, "encoder_cache_mode", "readwrite")
            if args.model == "30b" and cache_mode != "read":
                raise ValueError(
                    "30B existing caches require --encoder-cache-mode read"
                )
            os.environ.update(
                OMNI_ENCODER_CACHE_DIR=str(encoder_cache),
                OMNI_ENCODER_CACHE_MODE=cache_mode,
                OMNI_ENCODER_CACHE_DIRECT="1" if cache_mode == "read" else "0",
                OMNI_CACHE_SOURCE_FIELDS="1",
            )

    # 30B uses Qwen3; the other Qwen entry point uses the Qwen2.5 wrapper.
    if args.model == "30b":
        from evaluation.models.qwen3_omni import Qwen3_Omni as cls
    else:
        from evaluation.models.qwen2_5_omni import Qwen2_5_Omni as cls

    # Prefer an explicit local snapshot; otherwise resolve the pinned HF revision.
    # local_files_only controls whether snapshot resolution may download files.
    weights = args.model_path or snapshot_download(
        MODELS[args.model],
        revision=MODEL_REVISIONS[args.model],
        local_files_only=args.local_files_only,
    )
    # Copy arguments so worker-specific settings do not mutate the saved profile.
    # cuda:0 refers to the GPU exposed to this worker by CUDA_VISIBLE_DEVICES.
    kwargs = dict(config["model_args"])
    # Translate historical profile keys once; wrappers use ReLay names only.
    for old_key, new_key in {
        "OMNI_LLM_RESTORE_BEFORE": "RELAY_RESTORE_BEFORE",
        "OMNI_LLM_FIRST_DROP": "RELAY_FIRST_DROP",
        "OMNI_LLM_SECOND_DROP": "RELAY_SECOND_DROP",
        "OMNI_LLM_SUMMARY_MODE": "RELAY_SUMMARY_MODE",
        "OMNI_LLM_PRIOR_PATH": "RELAY_PRIOR_PATH",
        "OMNI_LLM_BUDGET_REFERENCE_ROOT": "RELAY_BUDGET_REFERENCE_ROOT",
    }.items():
        if old_key in kwargs:
            kwargs.setdefault(new_key, kwargs.pop(old_key))
    kwargs.update(
        pretrained=weights,
        local_files_only=args.local_files_only,
        device="cuda:0",
        device_map="cuda:0",
        batch_size=1,
    )
    kwargs["ratio"] = getattr(args, "ratio", None)
    model = cls(**kwargs)
    if encoder_cache:
        from relay.cache.encoder_cache import install

        # Shared cache signatures use the canonical HF ID, never a snapshot path.
        model.encoder_cache_model_id = MODELS[args.model]
        install(
            model.model.thinker, encoder_cache, model.encoder_cache_model_id, cache_mode
        )
        print(
            f"[{args.model}] encoder cache mode={cache_mode} direct={cache_mode == 'read'}: {encoder_cache}",
            flush=True,
        )
    # Metrics expose public names; algorithm branches retain legacy selectors.
    model.evaluation_method = config.get("method", "relay")
    model.evaluation_profile_id = config.get("profile_id")

    def infer(doc):
        """Generate and score one answer using the wrapper's benchmark rules."""
        # Preserve benchmark document metadata and ID used by the frozen budget lookup.
        original = dict(doc["original_doc"])
        original.update(
            QA_id=doc["question_id"],
            question_id=doc["question_id"],
            index=doc["question_id"],
        )
        if encoder_cache:
            original.update(
                encoder_cache_doc_id=doc["doc_id"],
                encoder_cache_task=(
                    "omnivideobench_full"
                    if args.task == "omnivideobench"
                    else args.task
                ),
            )
        model.task_dict = {args.task: {"test": {0: original}}}

        # Adapt one prepared document to the request tuple expected by the wrapper:
        # prompt, generation options, visual callback, document index, task, split.
        request = SimpleNamespace(
            args=(
                doc["prompt"],
                {
                    "max_new_tokens": 1,
                    "num_beams": 1,
                    "do_sample": False,
                    "temperature": 0,
                },
                lambda _: [doc["video"]],
                0,
                args.task,
                "test",
            )
        )
        # Reset the document seed before deterministic single-token MCQ generation.
        torch.manual_seed(42)
        predictions = model.generate_until([request])
        if len(predictions) != 1 or not predictions[0].strip():
            raise RuntimeError(
                "No answer token returned; inspect metrics.jsonl for document failure"
            )
        # Delegate benchmark scoring to the Qwen wrapper and require a real score.
        # Return the common (prediction, score, extra_metadata) backend contract.
        prediction = predictions[0]
        fields = model._build_task_result_fields(args.task, original, prediction)
        if fields.get("score") is None:
            raise ValueError("Missing benchmark score")
        return prediction, float(fields["score"]), {}

    return infer


def load_native_cached(cache, task, doc, ref, runtime, device="cpu", dtype=None):
    """Delegate native cache validation to the OmniVinci adapter."""
    from evaluation.models.omnivinci import load_native_cached as implementation

    return implementation(cache, task, doc, ref, runtime, device=device, dtype=dtype)


def omnivinci_backend(args, folder, config=None):
    """Build the native 9B adapter through its model-specific entry point."""
    from evaluation.models.omnivinci import omnivinci_backend as implementation

    return implementation(args, folder, config)


def parse_score(task, doc, prediction):
    """Preserve the scoring helper entry point for existing callers."""
    from evaluation.models.omnivinci import parse_score as implementation

    return implementation(task, doc, prediction)
