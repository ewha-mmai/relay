"""Native OmniVinci-9B evaluation adapter and cache/scoring helpers.

The shared backend dispatcher calls this factory for 9B conditions. Model
dependencies are imported at module scope; weights are loaded only when the
factory is called. Document failures propagate to the condition controller.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from types import SimpleNamespace

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from models.backbones.omnivinci.modeling_vila import VILAForCausalLM
from models.backbones.omnivinci.auto_processor import VILAProcessor

from evaluation.tasks.worldsense.utils import parse_multi_choice_response
from relay.cache import omnivinci_encoder_cache as encoder
from relay.preprocessing.omnivinci_video_decode import install_av1_decoder
from relay.runtime.omnivinci import adapter as runtime
from relay.config import MODELS, MODEL_REVISIONS, profile
from relay.compression.pre_llm import PreLLMConfig
from relay.preprocessing.omnivinci_embedding_provenance import (
    install_embedding_provenance,
)
from models.encoders.omnivinci import NativeEncoderMetadata


def load_native_cached(cache, task, doc, ref, runtime, device="cpu", dtype=None):
    """Read a native common cache strictly; never encode or write on a miss."""
    doc_id = str(ref["doc_id"])
    if not doc_id.isdigit():
        raise ValueError(f"Invalid native cache document ID: {doc_id}")
    path = Path(cache) / task / f"{doc_id}.pt"
    sample = runtime.load_packed(path, device=device, dtype=dtype)
    expected = dict(
        task=task,
        doc_id=ref["doc_id"],
        max_num_frames=ref["max_num_frames"],
        question_prompt=doc["prompt"],
        model=MODELS["9b"],
        cache_policy="common_non_visionzip_v1",
    )
    metadata = sample.native_metadata or {}
    for key, value in expected.items():
        actual = metadata.get(key)
        if key == "doc_id":
            actual, value = str(actual), str(value)
        if actual != value:
            raise ValueError(f"Native encoder cache mismatch ({key}): {path}")
    if (
        str(sample.question_id) != str(doc["question_id"])
        or sample.revision != MODEL_REVISIONS["9b"]
    ):
        raise ValueError(f"Native encoder cache question/revision mismatch: {path}")
    return sample


def omnivinci_backend(args, folder, config=None):
    """Load the 9B OmniVinci runtime and return a document inference closure.

    This module owns the native OmniVinci evaluation adapter. Unlike the
    Qwen backends, it does not instantiate QwenOmniEvaluation or call the Qwen
    generate_until() pipeline. It uses the native model/processor, packs encoder
    features through relay.cache.omnivinci_encoder_cache, and invokes
    relay.runtime.omnivinci.adapter.run_packed() before scoring the answer.
    All models still use the outer condition controller and durable records.

    Use YAML fixed-stage budgets.
    Runtime hooks below are changed process-wide and are not restored here.
    """

    config = profile("9b", args.ratio, args.task) if config is None else config
    if config.get("budget_mode") != "fixed":
        raise ValueError(
            "OmniVinci requires fixed budgets; historical replay is archived"
        )
    external_cache = getattr(args, "encoder_cache", None)
    if external_cache and getattr(args, "encoder_cache_mode", "readwrite") != "read":
        raise ValueError("9B existing caches require --encoder-cache-mode read")
    # Resolve the pinned snapshot once, then load model components locally.
    # OmniVinci requires repository-provided model/processor implementations.
    path = args.model_path or snapshot_download(
        MODELS["9b"],
        revision=MODEL_REVISIONS["9b"],
        local_files_only=args.local_files_only,
    )
    model = VILAForCausalLM.from_pretrained(
        path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
    ).eval()
    # Move nested towers left on CPU by the native loader without recasting
    # FP32 buffers such as RoPE inv_freq. Weights already load in BF16 above;
    # casting the entire model rounds position frequencies and changes answers.
    model.to(device="cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(
        str(Path(path) / "llm"), trust_remote_code=True, local_files_only=True
    )
    if external_cache:
        print(
            f"[9b] encoder cache read-only: {external_cache}; online encoding disabled",
            flush=True,
        )
    else:
        processor = VILAProcessor.from_pretrained(
            path, trust_remote_code=True, local_files_only=True
        )
        # Install video decoding support and process vision batches one item at a time
        # through the original tower forward method before concatenating outputs.
        install_av1_decoder(processor)
        tower = model.get_vision_tower()
        native = tower.forward
        tower.forward = lambda x: (
            torch.cat([native(y) for y in x.split(1)], 0)
            if isinstance(x, torch.Tensor) and x.shape[0] > 1
            else native(x)
        )
        # Capture encoder metadata required for packing and track embedding provenance.
        install_embedding_provenance(model)
        capture = NativeEncoderMetadata(model, store_keys=False)
    os.environ.update(config["environment"])
    # Select the profile's boundary start, budget solver, and runtime controls.
    options = config["runtime"]
    start = options["boundary_start"]
    # Optionally inject initial-input compression settings into the runtime builder.
    if options.get("pre_llm"):
        builder = runtime.decoder.build_initial_inputs
        initial_config = PreLLMConfig(**options["pre_llm"])

        def initial(*a, **kw):
            """Use the profile's initial A/V fractions without changing the builder."""
            kw["config"] = initial_config
            return builder(*a, **kw)

        runtime.decoder.build_initial_inputs = initial
    # Keep the runtime prior path and per-condition packed encoder artifact location.
    prior = Path(options["prior_path"])
    cache = folder / "encoder_cache"

    def infer(doc):
        """Encode, run the packed decoder, and score one native-model document."""
        if external_cache:
            # Common caches are indexed by dataset doc_id, not question_id.
            sample = load_native_cached(
                external_cache,
                args.task,
                doc,
                dict(doc_id=doc["doc_id"], max_num_frames=options["max_num_frames"]),
                runtime,
                device="cuda:0",
                dtype=next(model.llm.parameters()).dtype,
            )
        else:
            packed = cache / (
                hashlib.sha256((doc["video"] + doc["prompt"]).encode()).hexdigest()
                + ".pt"
            )
            request = dict(doc, max_num_frames=options["max_num_frames"])
            encoder.encode_document(
                model,
                processor,
                capture,
                request,
                packed,
                packed.with_suffix(".json"),
                SimpleNamespace(visionzip_keys=False),
            )
            capture.reset()
            sample = runtime.load_packed(
                packed, device="cuda:0", dtype=next(model.llm.parameters()).dtype
            )
        # Fixed mode derives schedules from the current input. Frozen mode
        # uses the historical row with offsets already included. Neither path
        # launches a replacement baseline evaluation for a missing target.
        torch.manual_seed(42)
        with torch.inference_mode():
            result = runtime.run_packed(
                model,
                sample,
                "relay",
                prior_path=prior,
                boundary_start=start,
            )
        # Decode the answer token, apply task-specific scoring, and preserve
        # runtime details plus frozen-budget provenance in the document record.
        prediction = tokenizer.decode([result["answer_token"]]).strip().upper()
        result["runtime_method"] = result["method"]
        result["method"] = config.get("method", "relay")
        result["profile_id"] = config.get("profile_id")
        score = parse_score(args.task, doc, prediction)
        return (
            prediction,
            score,
            {
                "runtime_result": result,
                "budget_reference_source": "fixed_yz_dynamic_x",
            },
        )

    return infer


def parse_score(task, doc, prediction):
    """Apply benchmark-specific answer parsing and return a binary float score.

    AVUT preserves its existing fallback to A for invalid leading answers;
    WorldSense uses its task parser, and other tasks require a strict A-D match.
    """

    # Preserve the original benchmark parsing rules, including fallback behavior.
    if task == "avut_human":
        parsed = prediction[0] if prediction and prediction[0] in "ABCD" else "A"
    elif task == "worldsense":

        candidates = doc["original_doc"]["candidates"]
        choices = list("ABCD")[: len(candidates)]
        parsed = parse_multi_choice_response(
            prediction, choices, {c: candidates[i][3:] for i, c in enumerate(choices)}
        )
    else:
        match = re.fullmatch(r"\s*\(?([A-D])\)?[.!]?\s*", prediction, re.IGNORECASE)
        parsed = match[1].upper() if match else ""
    return float(parsed == doc["answer"])
