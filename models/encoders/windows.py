from typing import List, Optional, Tuple


def get_window_idx_list(
    seq_len: int,
    window_tokens: int,
    grid_in_window: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """Build a list of token window intervals along a sequence.

    Each interval is a half-open range ``[start_idx, end_idx)``. The last
    window may be shorter than ``window_tokens`` if fewer tokens remain.

    Args:
        seq_len (`int`):
            Total sequence length in tokens.
        window_tokens (`int`):
            Number of tokens per window.
        grid_in_window (`int`, *optional*):
            If set, ``window_tokens`` must be divisible by this value.
            Used only for validation.

    Returns:
        `List[Tuple[int, int]]`: List of ``(start_idx, end_idx)`` window bounds.
    """
    if seq_len <= 0:
        return []
    assert (
        window_tokens >= 1
    ), f"get_window_idx_list(): window_tokens: {window_tokens} < 1"
    assert (
        grid_in_window is None or grid_in_window >= 1
    ), f"get_window_idx_list(): grid_in_window: {grid_in_window} < 1"
    assert (
        grid_in_window is None or window_tokens % grid_in_window == 0
    ), f"get_window_idx_list(): window_tokens: {window_tokens} % grid_in_window: {grid_in_window} != 0"
    return [
        (int(s), int(min(s + window_tokens, seq_len)))
        for s in range(0, seq_len, window_tokens)
    ]
