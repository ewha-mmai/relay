"""Lossless, content-addressed encoder outputs before any token selection.

Unlike the legacy merged-prompt cache this restores the encoder side channels
used by both attention-only and WinDivPrune selectors, including Qwen3 DeepStack.
Preprocessing still runs so the key checks the actual encoder inputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import types
import time
from functools import lru_cache
from pathlib import Path

import torch

VERSION = 1
SIDES = ("_vz_attn_mean", "_vz_attn_key")


@lru_cache(maxsize=16)
def _document_id_map(path):
    return json.loads(Path(path).read_text())


def resolve_document(root, task, document, local_id):
    """Subset selection renumbers rows: use the source identity, never that row."""
    if os.environ.get("OMNI_CACHE_SOURCE_FIELDS") == "1":
        source_task = document.get("encoder_cache_task")
        source_id = document.get("encoder_cache_doc_id")
        if not source_task or source_id is None:
            raise ValueError("Explicit source cache identity missing")
        return str(source_task), int(source_id)
    if task.startswith("worldsense"):
        if "index" not in document:
            raise ValueError("WorldSense source index missing")
        return "worldsense", int(document["index"])
    if task == "avut_human":
        if "QA_id" not in document:
            raise ValueError("AVUT source QA_id missing")
        mapping = _document_id_map(str(Path(root) / "id_maps/avut_human.json"))
        identity = str(document["QA_id"])
        if identity not in mapping:
            raise ValueError(f"AVUT cache identity missing: {identity}")
        return task, int(mapping[identity])
    return task, local_id


def full_token_model_class():
    """Use the cache-producing encoder implementation without pruning hooks."""
    import importlib
    classes = importlib.import_module(
        "models.backbones.qwen2_5_omni.modeling_qwen2_5_omni"
    )
    forwards = importlib.import_module(
        "models.encoders.qwen2_5_omni"
    )
    for suffix in (
        "VisionFlashAttention2",
        "VisionBlock",
        "VisionEncoder",
        "AudioFlashAttention2",
        "AudioEncoderLayer",
        "AudioEncoder",
    ):
        name = "Qwen2_5Omni" + suffix
        getattr(classes, name).forward = getattr(forwards, name + "_forward_encoder_scores")
    return classes.Qwen2_5OmniForConditionalGeneration


def transform(value, fn):
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, tuple):
        return tuple(transform(x, fn) for x in value)
    if isinstance(value, list):
        return [transform(x, fn) for x in value]
    if isinstance(value, dict):
        return {k: transform(v, fn) for k, v in value.items()}
    return value


def digest(value):
    h = hashlib.sha256()

    def visit(x):
        if isinstance(x, torch.Tensor):
            t = x.detach().cpu().contiguous()
            h.update(str((str(t.dtype), tuple(t.shape))).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, dict):
            for key in sorted(x):
                h.update(str(key).encode())
                visit(x[key])
        elif isinstance(x, (list, tuple)):
            h.update(type(x).__name__.encode())
            for item in x:
                visit(item)
        else:
            h.update(repr(x).encode())

    visit(value)
    return h.hexdigest()


def atomic_save(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        torch.save(value, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def install(thinker, root, model_id, mode="readwrite"):
    """Wrap feature APIs, preserving their exact output structure and dtype."""
    if mode not in ("readwrite", "read", "verify"):
        raise ValueError(mode)
    if hasattr(thinker, "_encoder_cache"):
        return thinker._encoder_cache
    config = thinker.config.to_dict()
    # Hash the encoder implementation too: scores must have identical semantics.
    import inspect

    sources = []
    for tower in (thinker.audio_tower, thinker.visual):
        # The owned runtime binds the same encoder implementation per instance.
        # Hash the function actually executed, preserving existing shared-v1 keys.
        forward = (
            tower.forward
            if getattr(
                getattr(thinker, "model", None), "_omni_llm_owned_decoder", False
            )
            else type(tower).forward
        )
        try:
            # Keep shared-v1 signatures stable across the encoder function rename.
            sources.append(inspect.getsource(forward).replace(
                "_forward_encoder_scores", "_forward_visionzip"
            ))
        except (OSError, TypeError):
            sources.append(str(type(tower)))
    local = type(thinker).__module__ == "models.qwen2_5_omni"
    native30 = os.environ.get("OMNI_ENCODER_CACHE_VARIANT") == "qwen3_native"
    if native30 and "Qwen3" not in model_id:
        raise ValueError("qwen3_native cache requires a Qwen3 model")
    official_oz30 = "Qwen3" in model_id and bool(
        getattr(thinker, "_omni_omnizip_official", False)
    )
    side_names = SIDES + ("_oz_attn_mean",) if native30 or official_oz30 else SIDES
    profile = None
    if native30:
        method = getattr(thinker, "compression_method", "baseline")
        if method not in ("baseline", "random", "dycoke", "omnizip", "dash"):
            raise ValueError(f"Qwen3 native cache does not support {method}")
        profile = "fulltoken" if method in ("baseline", "random") else method
        root = Path(root) / profile
        sources.extend(
            inspect.getsource(getattr(type(thinker), api))
            for api in ("get_audio_features", "get_video_features")
        )
    if local:
        raise ValueError('Legacy local-backbone caches are not supported by this ReLay release')
    signature = digest(
        (VERSION, model_id, config, sources)
        if not (local or native30)
        else (
            VERSION,
            "qwen3_native_v1" if native30 else "local_encoder_v1",
            profile,
            model_id,
            config,
            sources,
        )
    )
    state = dict(
        root=str(root),
        signature=signature,
        entries={},
        counts=dict(hits=0, misses=0, writes=0),
        mode=mode,
        local=local,
        native30=native30,
        profile=profile,
    )
    thinker._encoder_cache = state
    for modality, api, tower in (
        ("audio", "get_audio_features", thinker.audio_tower),
        ("video", "get_video_features", thinker.visual),
    ):
        original = getattr(thinker, api)

        def wrap(original, modality, tower):
            def features(self, *args, **kwargs):
                direct = state.get("direct_record")
                if direct is not None:
                    if modality not in direct["entries"]:
                        raise ValueError(f"Missing direct {modality} output")
                    path = Path(state["root"]) / direct["entries"][modality]
                    key = path.stem
                else:
                    key = digest((signature, modality, args, kwargs))
                    path = (
                        Path(state["root"])
                        / "objects"
                        / modality
                        / key[:2]
                        / f"{key}.pt"
                    )
                state["entries"][modality] = str(path.relative_to(state["root"]))
                device = next(tower.parameters()).device
                if path.exists():
                    saved = state.get("perf_preloaded", {}).get(modality)
                    if saved is None:
                        saved = torch.load(path, map_location="cpu", weights_only=True)
                    if saved["signature"] != signature or saved["key"] != key:
                        raise ValueError(f"Invalid encoder cache: {path}")
                    if mode == "verify":
                        actual = original(*args, **kwargs)
                        current = dict(
                            output=transform(actual, lambda t: t.detach().cpu()),
                            sides={
                                k: transform(
                                    getattr(tower, k, None), lambda t: t.detach().cpu()
                                )
                                for k in side_names
                            },
                        )
                        if digest(current) != digest(
                            {k: saved[k] for k in ("output", "sides")}
                        ):
                            raise ValueError(f"Encoder cache parity mismatch: {path}")
                    state["counts"]["hits"] += 1
                    for name, value in saved["sides"].items():
                        setattr(tower, name, transform(value, lambda t: t.to(device)))
                    print(f"[EncoderCache] HIT {modality} {key[:12]}", flush=True)
                    return transform(saved["output"], lambda t: t.to(device))
                if (
                    mode == "read"
                    and int(os.environ.get("OMNI_ENCODER_CACHE_WAIT_SECONDS", "0")) > 0
                ):
                    deadline = time.monotonic() + int(
                        os.environ["OMNI_ENCODER_CACHE_WAIT_SECONDS"]
                    )
                    print(f"[EncoderCache] waiting for {path}", flush=True)
                    while not path.exists() and time.monotonic() < deadline:
                        time.sleep(2)
                    if path.exists():
                        return features(self, *args, **kwargs)
                state["counts"]["misses"] += 1
                if mode in ("read", "verify"):
                    raise FileNotFoundError(path)
                Path(root).mkdir(parents=True, exist_ok=True)
                if (
                    shutil.disk_usage(root).free
                    < int(os.environ.get("OMNI_ENCODER_CACHE_MIN_FREE_GIB", "100"))
                    * 2**30
                ):
                    raise OSError("Encoder cache stopped: disk free below reserve")
                output = original(*args, **kwargs)
                sides = {
                    k: transform(getattr(tower, k, None), lambda t: t.detach().cpu())
                    for k in side_names
                }
                if (
                    not (local or native30 or official_oz30)
                    and sides["_vz_attn_mean"] is None
                ):
                    raise ValueError(f"{modality} last-layer attention scores missing")
                if (
                    official_oz30
                    and modality == "audio"
                    and sides["_oz_attn_mean"] is None
                ):
                    raise ValueError(
                        "Official Qwen3 OmniZip requires its own audio salience"
                    )
                if (
                    local
                    and modality == "audio"
                    and (not isinstance(output, tuple) or output[1] is None)
                ):
                    raise ValueError(
                        "Local audio cache requires method-specific attention scores"
                    )
                if (
                    native30
                    and profile == "omnizip"
                    and modality == "audio"
                    and sides["_oz_attn_mean"] is None
                ):
                    raise ValueError("Qwen3 OmniZip attention scores missing")
                if (
                    native30
                    and profile == "dash"
                    and modality == "audio"
                    and sides["_vz_attn_mean"] is None
                ):
                    raise ValueError("Qwen3 DASH attention scores missing")
                atomic_save(
                    dict(
                        version=VERSION,
                        signature=signature,
                        key=key,
                        output=transform(output, lambda t: t.detach().cpu()),
                        sides=sides,
                    ),
                    path,
                )
                state["counts"]["writes"] += 1
                print(
                    f"[EncoderCache] saved {modality} {key[:12]} {path.stat().st_size/2**20:.1f} MiB",
                    flush=True,
                )
                return output

            return features

        setattr(
            thinker, api, types.MethodType(wrap(original, modality, tower), thinker)
        )
    return state


def prepare_direct(
    thinker,
    root,
    model_id,
    task,
    doc_id,
    tokenizer,
    context,
    system_prompt,
    fps,
    max_num_frames,
):
    """Restore processor inputs by document ID; never decode the source media."""
    state = install(thinker, root, model_id, "read")
    state.pop("perf_preloaded", None)
    path = Path(state["root"]) / "index" / task / f"{doc_id}.pt"
    record = torch.load(path, map_location="cpu", weights_only=True)
    if (
        record["signature"] != state["signature"]
        or record["task"] != task
        or str(record["doc_id"]) != str(doc_id)
    ):
        raise ValueError("Direct cache model/task/signature mismatch")
    if os.environ.get("OMNI_CACHED_PERF") == "1":
        # Materialize both encoder payloads before the common timing origin.
        state["perf_preloaded"] = {}
        for modality, relative in record["entries"].items():
            tower = thinker.audio_tower if modality == "audio" else thinker.visual
            device = next(tower.parameters()).device
            saved = torch.load(
                Path(state["root"]) / relative, map_location="cpu", weights_only=True
            )
            if (
                saved["signature"] != state["signature"]
                or saved["key"] != Path(relative).stem
            ):
                raise ValueError("Invalid profiling encoder payload")
            state["perf_preloaded"][modality] = transform(saved, lambda t: t.to(device))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        thinker._cached_perf_origin = time.perf_counter()
    metadata = record["metadata"]
    if (
        metadata.get("model") != model_id
        or metadata.get("fps") != fps
        or metadata.get("max_num_frames") != max_num_frames
    ):
        raise ValueError("Direct cache preprocessing mismatch")
    text = tokenizer.decode(record["inputs"]["input_ids"][0], skip_special_tokens=False)
    # Legacy indexes predate context hashes; check the actual cached prompt.
    if context not in text or system_prompt not in text:
        raise ValueError("Direct cache prompt differs from the requested prompt")
    state["direct_record"] = record

    from transformers.feature_extraction_utils import BatchFeature

    inputs = BatchFeature(dict(record["inputs"]))
    if "audio" in record["entries"]:
        inputs["input_features"] = torch.zeros(1, 128, 1)
    if "video" in record["entries"]:
        inputs["pixel_values_videos"] = torch.empty(0, 1)
    grid = inputs.get("video_grid_thw")
    thinker.nframes = int(grid[:, 0].sum()) * 2 if grid is not None else 0
    print(
        f"[EncoderCache] DIRECT {task}/{doc_id}: media decoding and processor skipped",
        flush=True,
    )
    return record, inputs


@torch.inference_mode()
def build(thinker, inputs, task, doc_id, metadata):
    """Only encoders run; no pruning, decoder, logits or benchmark answers."""
    state = thinker._encoder_cache
    state["entries"] = {}
    if state.get("local"):
        thinker.compression_method = (
            "dash" if state["profile"] != "token_importance" else "omnizip"
        )
    if inputs.get("input_features") is not None:
        thinker.get_audio_features(
            inputs["input_features"],
            feature_attention_mask=inputs.get("feature_attention_mask"),
            audio_feature_lengths=inputs.get("audio_feature_lengths"),
        )
    if inputs.get("pixel_values_videos") is not None:
        thinker.get_video_features(
            inputs["pixel_values_videos"], inputs.get("video_grid_thw")
        )
    if "video" not in state["entries"]:
        raise ValueError("Benchmark sample has no video encoder output")
    # Audio may legitimately be absent; record rather than fabricate features.
    excluded = {"input_features", "pixel_values", "pixel_values_videos"}
    record = dict(
        version=VERSION,
        signature=state["signature"],
        task=task,
        doc_id=str(doc_id),
        entries=dict(state["entries"]),
        metadata=metadata,
        inputs=transform(
            {k: v for k, v in inputs.items() if k not in excluded},
            lambda t: t.detach().cpu(),
        ),
    )
    atomic_save(record, Path(state["root"]) / "index" / task / f"{doc_id}.pt")
    print(f"[EncoderCache] COMPLETE {task}/{doc_id}", flush=True)
