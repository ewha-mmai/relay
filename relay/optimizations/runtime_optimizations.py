"""FAST causal attention statistics and RoPE chunk-index optimization."""

import functools
import os

import torch


@torch.no_grad()
def attention_and_scores_fast(
    q,
    k,
    v,
    kinds,
    chunk=32,
    max_elements=8 * 1024 * 1024,
    sources=(0, 1),
    *,
    output_required=True,
):
    """Same FP32 operations/chunks; avoid per-chunk CUDA boolean indexing syncs."""
    b, h, n, d = q.shape
    if (
        k.shape != q.shape
        or (output_required and (v is None or v.shape != q.shape))
        or kinds.numel() != n
    ):
        raise ValueError("Expected aligned prefill Q/K/V")
    if chunk < 1:
        raise ValueError("Positive query chunk required")
    chunk = max(1, min(chunk, max_elements // max(1, b * h * n)))
    labels = kinds.detach().cpu().tolist()
    counts = {m: labels.count(m) for m in sources}
    # All variable-size index decisions happen on CPU once, before CUDA work.
    plans = []
    for start in range(0, n, chunk):
        group = {}
        for mod in sources:
            selected = [
                i for i, t in enumerate(labels[start : start + chunk]) if t == mod
            ]
            if not selected:
                continue
            group[mod] = (
                slice(selected[0], selected[-1] + 1)
                if selected[-1] - selected[0] + 1 == len(selected)
                else torch.tensor(selected, device=q.device)
            )
        plans.append(group)
    key = k.float().transpose(-1, -2)
    value = v.float() if output_required else None
    result = torch.empty_like(q) if output_required else None
    stats = {m: torch.zeros(n, device=q.device, dtype=torch.float32) for m in sources}
    columns = torch.arange(n, device=q.device)
    for start, group in zip(range(0, n, chunk), plans):
        stop = min(n, start + chunk)
        logits = q[:, :, start:stop].float() @ key
        logits.mul_(d**-0.5)
        visible = columns[None, :] <= columns[start:stop, None]
        probs = logits.masked_fill(~visible[None, None], -torch.inf).softmax(-1)
        if output_required:
            result[:, :, start:stop] = (probs @ value).to(q.dtype)
        for mod, index in group.items():
            selected = (
                probs[:, :, index]
                if isinstance(index, slice)
                else probs.index_select(2, index)
            )
            stats[mod] += selected.sum((0, 1, 2)) / (b * h * counts[mod])
    return result, stats, counts


def attention_and_scores(*args, **kwargs):
    """Compute attention output and modality statistics using the FAST backend."""
    return attention_and_scores_fast(*args, **kwargs)


@torch.no_grad()
def text_selection_scores(
    q, k, kinds, chunk=32, max_elements=8 * 1024 * 1024, *, work_audit=None
):
    """Compute Text-only selection statistics without the attention output."""
    if work_audit is not None:
        work_audit.update(
            query_rows=q.shape[2], total_query_rows=q.shape[2], skipped_query_chunks=0
        )
    return attention_and_scores_fast(
        q, k, None, kinds, chunk, max_elements,
        sources=(0,), output_required=False,
    )[1][0]


def install_fast_chunks(thinker):
    """Keep the original per-position threshold algorithm, avoiding Tensor scalar loops."""
    if getattr(thinker, "_fast_rope_chunks_installed", False):
        return
    original = thinker.get_chunked_index

    @functools.wraps(original)
    def chunks(token_indices, tokens_per_chunk, remove_index):
        if token_indices.dtype != torch.int64:
            return original(token_indices, tokens_per_chunk, remove_index)
        values = token_indices.detach().cpu().tolist()
        offset = int(remove_index)
        width = int(tokens_per_chunk)
        # Avoid changing fixed-width overflow semantics outside practical position ranges.
        if (
            not 0 < width <= 2**40
            or abs(offset) > 2**40
            or any(abs(v) > 2**40 for v in values)
        ):
            return original(token_indices, tokens_per_chunk, remove_index)
        result = []
        start = 0
        current = 1
        for i, value in enumerate(values):
            if value - offset >= current * width:
                result.append((start, i))
                start = i
                current += 1
        result.append((start, len(values)))
        if os.environ.get("OMNI_ROPE_CHUNKS_VERIFY") == "1":
            reference = original(token_indices, tokens_per_chunk, remove_index)
            if result != reference:
                raise RuntimeError("Optimized RoPE chunk boundaries differ")
            thinker._rope_chunks_verified = (
                getattr(thinker, "_rope_chunks_verified", 0) + 1
            )
        return result

    thinker.get_chunked_index = chunks
    thinker._fast_rope_chunks_installed = True
