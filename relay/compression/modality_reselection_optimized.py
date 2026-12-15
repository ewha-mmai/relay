"""Exact causal reselection with shared Key projection and only necessary Query sources."""

import math
import os

import torch

from models.backbones.qwen_attention import apply_multimodal_rotary_pos_emb as rope, repeat_kv


def mix_text_cross(text_scores, cross_scores, kinds, text_weight=0.8):
    """Normalize each source within its target modality before weighting."""
    result = torch.zeros_like(text_scores)
    for target, source in ((1, 2), (2, 1)):
        ids = (kinds == target).nonzero(as_tuple=True)[0]
        if not len(ids):
            continue
        t = text_scores[ids]
        c = cross_scores[source][ids]
        ts = t.sum()
        cs = c.sum()
        tn = t / ts if ts > 0 else torch.full_like(t, 1 / len(t))
        result[ids] = text_weight * tn + (1 - text_weight) * c / cs if cs > 0 else tn
    return result


def representative_ordinals(count):
    """One deterministic midpoint per sqrt(N) equal temporal bins."""
    bins = math.isqrt(count)
    return [((2 * i + 1) * count) // (2 * bins) for i in range(bins)]


@torch.no_grad()
def scores(
    layer,
    hidden,
    positions,
    kinds,
    rotary,
    targets,
    cross=False,
    text_weight=0.8,
    query_ordinals=None,
    video_cross_only=False,
    audio_cross=False,
    return_by_source=False,
    sample_cross=False,
):

    attn = layer.self_attn
    b, n, dmodel = hidden.shape
    d = attn.head_dim
    source = layer.input_layernorm(hidden)
    k = attn.k_proj(source).view(b, n, -1, d).transpose(1, 2)
    _, k = rope(k, k, *rotary(source, positions), attn.rope_scaling["mrope_section"])
    key = repeat_kv(k, attn.num_key_value_groups).float().transpose(-1, -2)
    cost = b * n * dmodel * attn.k_proj.out_features
    needed = [0] + (
        [1]
        if video_cross_only and 2 in targets
        else (
            [m for m in (1, 2) if (2 if m == 1 else 1) in targets]
            if cross and not video_cross_only
            else []
        )
    )
    if return_by_source:
        needed = [0, 1, 2]
    if audio_cross and 1 in targets and 2 not in needed:
        needed.append(2)
    output = {}
    query_counts = {}
    key_ids = torch.arange(n, device=hidden.device)
    requested = int(os.environ.get("OMNI_RESELECT_OPT_CHUNK", "16"))
    if requested < 1:
        raise ValueError("Query chunk must be positive")
    for mod in needed:
        ids = (kinds == mod).nonzero(as_tuple=True)[0]
        if mod == 0 and query_ordinals is not None:
            if any(i < 0 or i >= len(ids) for i in query_ordinals):
                raise ValueError("Question ordinal outside Text")
            ids = ids[query_ordinals]
        if sample_cross and mod in (1, 2):
            ids = ids[representative_ordinals(len(ids))]
        query_counts[mod] = len(ids)
        result = torch.zeros(n, device=hidden.device, dtype=torch.float32)
        if len(ids):
            q = attn.q_proj(source[:, ids]).view(b, len(ids), -1, d).transpose(1, 2)
            q, _ = rope(
                q,
                q,
                *rotary(source[:, ids], positions[:, :, ids]),
                attn.rope_scaling["mrope_section"],
            )
            # Chunk16 uses the original reduction order for exact-score verification.
            cap = 8 * 1024 * 1024 if requested == 16 else 32 * 1024 * 1024
            chunk = max(1, min(requested, cap // (q.shape[1] * n)))
            for start in range(0, len(ids), chunk):
                stop = min(start + chunk, len(ids))
                logits = (q[:, :, start:stop].float() @ key) * (d**-0.5)
                visible = key_ids[None, :] <= ids[start:stop, None]
                probs = logits.masked_fill(~visible[None, None], -torch.inf).softmax(-1)
                result += probs.sum((0, 1, 2)) / (b * q.shape[1] * len(ids))
            cost += b * (
                len(ids) * dmodel * attn.q_proj.out_features
                + len(ids) * n * attn.q_proj.out_features
            )
        output[mod] = result
    if return_by_source:
        return output, int(cost), query_counts
    if video_cross_only:
        result = output[0].clone()
        video = (kinds == 2).nonzero(as_tuple=True)[0]
        audio = output.get(1)
        if len(video) and audio is not None and bool(audio[video].sum() > 0):
            text = output[0][video]
            ts = text.sum()
            cs = audio[video].sum()
            if bool(ts > 0):
                result[video] = (
                    text_weight * text / ts + (1 - text_weight) * audio[video] / cs
                )
    elif cross:
        zero = torch.zeros_like(output[0])
        result = mix_text_cross(
            output[0],
            {1: output.get(1, zero), 2: output.get(2, zero)},
            kinds,
            text_weight=text_weight,
        )
    else:
        result = output[0]
    if audio_cross and 1 in targets:
        ids = (kinds == 1).nonzero(as_tuple=True)[0]
        cross_scores = output.get(2)
        if len(ids) and cross_scores is not None and bool(cross_scores[ids].sum() > 0):
            text = output[0][ids]
            ts = text.sum()
            cs = cross_scores[ids].sum()
            if bool(ts > 0):
                result[ids] = (
                    text_weight * text / ts + (1 - text_weight) * cross_scores[ids] / cs
                )
    return result, int(cost), query_counts
