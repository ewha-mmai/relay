"""Common Qwen multimodal RoPE/GQA operations, independent of compression methods.

The operation order follows the pinned Qwen implementation for exact parity.
"""

import torch


def rotate_half(x):
    first, second = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-second, first), dim=-1)


def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    sections = mrope_section * 2
    cos = torch.cat(
        [part[i % 3] for i, part in enumerate(cos.split(sections, dim=-1))], dim=-1
    ).unsqueeze(unsqueeze_dim)
    sin = torch.cat(
        [part[i % 3] for i, part in enumerate(sin.split(sections, dim=-1))], dim=-1
    ).unsqueeze(unsqueeze_dim)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def repeat_kv(hidden_states, n_rep):
    batch, heads, length, dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, heads, n_rep, length, dim)
        .reshape(batch, heads * n_rep, length, dim)
    )
