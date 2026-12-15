"""Preserve sampled video time when using the scalar-FPS Omni processor."""

from __future__ import annotations

import math

VIDEO_TIMING_VERSION = "sampled_fps_v2_audio_preserved"


def processor_video_timing(video_kwargs, video_count):
    """Convert loader FPS metadata to Omni's scalar videos_kwargs contract."""
    if not video_count:
        return {}
    rates = video_kwargs.get("fps")
    if rates is None:
        raise ValueError("Sampled video FPS is required to preserve A/V timestamps")
    if isinstance(rates, (int, float)):
        rates = [rates] * video_count
    else:
        rates = list(rates)
    if len(rates) != video_count:
        raise ValueError("Video/FPS metadata count mismatch")
    rates = [float(rate) for rate in rates]
    if any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        raise ValueError("Sampled video FPS must be finite and positive")
    if any(not math.isclose(rate, rates[0], rel_tol=1e-9) for rate in rates[1:]):
        raise ValueError(
            "Omni scalar FPS requires separate requests for videos with different sampling rates"
        )
    return {"fps": rates[0]}
