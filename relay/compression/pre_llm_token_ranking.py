"""Merge per-window token rankings for pre-LLM modality selection.

Preserve each window's ranking, prioritize baseline-selected tokens, and merge
remaining candidates by normalized rank depth across windows.
"""

from functools import lru_cache

import torch


@lru_cache(maxsize=32)
def _window_depth_order(lengths, device):
    """Cache score-independent geometry only; preserve FP64 depth/tie ordering."""
    depth = torch.cat(
        [
            (torch.arange(n, device=device, dtype=torch.float64) + 0.5) / n
            for n in lengths
        ]
    )
    return torch.argsort(depth, stable=True)


def merge_window_orders(windows, positions, baseline_mask, *, validate=True):
    """Baseline prefix first, then proportional window depth; never use LLM Q/K.

    Each window supplies its own token order rather than a global score.
    Merge by normalized rank depth, breaking ties by window/token order.
    Putting baseline-selected tokens first makes the baseline-sized prefix exact.
    """
    orders = []
    depths = []
    for ws, we, order in sorted(windows, key=lambda r: r[0]):
        n = we - ws
        if validate and (
            len(order) != n
            or not torch.equal(
                order.sort().values, torch.arange(n, device=order.device)
            )
        ):
            raise ValueError("Incomplete token ranking within window")
        orders.append(ws + order)
        if validate:
            depths.append(
                (torch.arange(n, device=order.device, dtype=torch.float64) + 0.5) / n
            )
    if not orders:
        if len(positions):
            raise ValueError("Missing token ranking windows")
        return positions.clone()
    ids = torch.cat(orders)
    if validate and not torch.equal(
        ids.sort().values, torch.arange(len(positions), device=ids.device)
    ):
        raise ValueError("Token ranking windows do not partition modality")
    if validate:
        rank = torch.argsort(torch.cat(depths), stable=True)
    else:
        lengths = tuple(we - ws for ws, we, _ in sorted(windows, key=lambda r: r[0]))
        # Resolve CUDA's current index so changing the active device cannot reuse
        # a tensor on another GPU. The cache never contains attention or IDs.
        device = ids.device
        rank = _window_depth_order(lengths, device)
    rank = rank[torch.argsort((~baseline_mask[ids[rank]]).long(), stable=True)]
    return positions[ids[rank]]
