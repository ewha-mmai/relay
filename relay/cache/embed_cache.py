"""Pre-compression token embedding cache utilities.

Save/load the fully-merged inputs_embeds + attn_logits + metadata
that are fed into omnizip() / _apply_fastvid_prefill(), keyed by (task, doc_id).

Usage
-----
Save pass  (CACHE_SAVE_DIR=/path/to/cache):
    Encodes video+audio once, saves state, runs LLM with NO compression.
    → gives baseline results AND fills the cache.

Load pass  (CACHE_LOAD_DIR=/path/to/cache):
    Loads saved state, skips vision/audio encoders entirely, applies compression,
    feeds compressed tokens to LLM.
    → much faster:
    1. Vision/audio encoders skipped
    2. Attention is O(N²) so compressed-token prefill is ~7x faster
        (e.g. 23155→8400 tokens: (8400/23155)² ≈ 0.13x the FLOPs)

Compatible across omnizip / ours / fastvid:
    All three models share the same vision+audio encoder so inputs_embeds
    is identical.  fastvid also needs frame_attn_weights (stored in cache
    if present; None otherwise).
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


def _cache_path(cache_dir: str, task: str, doc_id: int) -> Path:
    return Path(cache_dir) / str(task) / f"{doc_id}.pt"


def cache_exists(cache_dir: str, task: str, doc_id: int) -> bool:
    return _cache_path(cache_dir, task, doc_id).exists()


def save_embed_cache(
    cache_dir: str,
    task: str,
    doc_id: int,
    inputs_embeds: torch.Tensor,
    attn_logits: torch.Tensor | None,
    input_ids: torch.Tensor,
    video_grid_thw: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    rope_deltas: torch.Tensor | None = None,
    frame_attn_weights: torch.Tensor | None = None,
) -> str:
    """Save pre-compression state to disk.

    Tensors are stored as float16 on CPU to halve disk usage.
    rope_deltas  : self.rope_deltas set during prefill; needed for correct
                decode-step position IDs in load mode.
    frame_attn_weights : optional (fastvid only); shape [T, H*W/4].
    Returns the path written.
    """
    path = _cache_path(cache_dir, task, doc_id)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, object] = {
        "inputs_embeds": inputs_embeds.detach().cpu().to(torch.bfloat16),
        "attn_logits": attn_logits.detach().cpu() if attn_logits is not None else None,
        "input_ids": input_ids.detach().cpu(),
        "video_grid_thw": (
            video_grid_thw.detach().cpu() if video_grid_thw is not None else None
        ),
        "attention_mask": (
            attention_mask.detach().cpu() if attention_mask is not None else None
        ),
        "position_ids": (
            position_ids.detach().cpu() if position_ids is not None else None
        ),
        "rope_deltas": rope_deltas.detach().cpu() if rope_deltas is not None else None,
        "frame_attn_weights": (
            frame_attn_weights.detach().cpu()
            if frame_attn_weights is not None
            else None
        ),
    }
    torch.save(payload, path)

    file_mb = path.stat().st_size / (1024**2)
    logger.info(
        "[EmbedCache] SAVE  doc_id=%-6s  task=%s  →  %s\n"
        "  inputs_embeds     shape=%s  dtype=%s\n"
        "  attn_logits       shape=%s\n"
        "  input_ids         shape=%s\n"
        "  video_grid_thw    %s\n"
        "  attention_mask    shape=%s\n"
        "  position_ids      shape=%s\n"
        "  rope_deltas       shape=%s\n"
        "  frame_attn_weights shape=%s\n"
        "  file size         %.1f MB",
        doc_id,
        task,
        path,
        tuple(inputs_embeds.shape),
        inputs_embeds.dtype,
        tuple(attn_logits.shape) if attn_logits is not None else None,
        tuple(input_ids.shape),
        video_grid_thw.tolist() if video_grid_thw is not None else None,
        tuple(attention_mask.shape) if attention_mask is not None else None,
        tuple(position_ids.shape) if position_ids is not None else None,
        tuple(rope_deltas.shape) if rope_deltas is not None else None,
        tuple(frame_attn_weights.shape) if frame_attn_weights is not None else None,
        file_mb,
    )
    return str(path)


def load_embed_cache(
    cache_dir: str,
    task: str,
    doc_id: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor | None]:
    """Load pre-compression state from disk.

    Returns a dict with keys:
        inputs_embeds, attn_logits, input_ids, video_grid_thw,
        attention_mask, position_ids, frame_attn_weights (may be None).

    inputs_embeds is cast to (device, dtype).
    Other float tensors keep their saved dtype but are moved to device.
    """
    path = _cache_path(cache_dir, task, doc_id)
    if not path.exists():
        raise FileNotFoundError(
            f"[EmbedCache] Cache not found for doc_id={doc_id} task={task}: {path}"
        )

    payload = torch.load(path, map_location="cpu", weights_only=True)

    def _to(
        t: torch.Tensor | None, target_dtype: torch.dtype | None = None
    ) -> torch.Tensor | None:
        if t is None:
            return None
        t = t.to(device=device)
        if target_dtype is not None:
            t = t.to(dtype=target_dtype)
        return t

    result: dict[str, torch.Tensor | None] = {
        "inputs_embeds": _to(payload.get("inputs_embeds"), dtype),
        "attn_logits": _to(payload.get("attn_logits")),  # keep saved dtype
        "input_ids": _to(payload.get("input_ids")),
        "video_grid_thw": _to(payload.get("video_grid_thw")),
        "attention_mask": _to(payload.get("attention_mask")),
        "position_ids": _to(payload.get("position_ids")),
        "rope_deltas": _to(payload.get("rope_deltas")),  # for correct decode positions
        "frame_attn_weights": _to(
            payload.get("frame_attn_weights")
        ),  # None if omnizip/ours save
    }

    ie = result["inputs_embeds"]
    al = result["attn_logits"]
    rd = result["rope_deltas"]
    fw = result["frame_attn_weights"]
    logger.info(
        "[EmbedCache] LOAD  doc_id=%-6s  task=%s  ←  %s\n"
        "  inputs_embeds     shape=%s  dtype=%s\n"
        "  attn_logits       shape=%s\n"
        "  input_ids         shape=%s\n"
        "  video_grid_thw    %s\n"
        "  rope_deltas       shape=%s\n"
        "  frame_attn_weights shape=%s",
        doc_id,
        task,
        path,
        tuple(ie.shape) if ie is not None else None,
        ie.dtype if ie is not None else None,
        tuple(al.shape) if al is not None else None,
        tuple(result["input_ids"].shape) if result["input_ids"] is not None else None,
        (
            result["video_grid_thw"].tolist()
            if result["video_grid_thw"] is not None
            else None
        ),
        tuple(rd.shape) if rd is not None else None,
        tuple(fw.shape) if fw is not None else None,
    )
    return result


def validate_cached_video_frames(
    grid_thw, limit: int, temporal_patch_size: int = 2
) -> None:
    """Reject cached video inputs that bypass the current sampling limit."""
    if grid_thw is None:
        raise ValueError(
            "Video cache has no video_grid_thw; rebuild the cache with the current frame limit"
        )
    for temporal, _, _ in grid_thw.tolist():
        frames = int(temporal) * temporal_patch_size
        if frames > limit:
            raise ValueError(
                f"Video cache contains {frames} frames, exceeding the {limit}-frame limit; "
                "rebuild the cache or run with cache-mode none"
            )
