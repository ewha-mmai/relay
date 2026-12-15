"""Shared integer token allocation for modality quotas and Summary windows.

These helpers assign counts, rather than selecting or ranking individual tokens.
Callers supply feasible nonnegative integer budgets/capacities and aligned lists.
The same allocation routine is used by pre-LLM summaries and decoder schedules.
"""


def allocate(total, weights, capacities, minimum=None):
    """Allocate an exact integer budget using priorities and available capacity.

    Start from optional minimum counts and distribute the remaining budget among
    groups with room. Weights apply to additional counts, not final fractions.
    Negative weights become zero; if no positive weights remain, use free capacity.
    Callers provide aligned lists and feasible nonnegative integer counts.
    """
    caps = list(map(int, capacities))
    out = list(minimum or [0] * len(caps))
    # Start from mandatory counts. The budget must cover them and must fit
    # within the combined capacity; otherwise no exact allocation is possible.
    if any((x > c for x, c in zip(out, caps))) or not sum(out) <= total <= sum(caps):
        raise ValueError("Infeasible window allocation")
    while sum(out) < total:
        # Full groups no longer participate. Recompute priorities after each
        # pass so budget clipped by one group's capacity can reach other groups.
        eligible = [i for i, c in enumerate(caps) if out[i] < c]
        w = [max(0.0, float(weights[i])) for i in eligible]
        if sum(w) == 0:
            # With no positive priority left, use remaining room as the weight.
            # This also lets zero-weight groups receive tokens when needed to
            # satisfy total after the positive-weight groups have filled up.
            w = [caps[i] - out[i] for i in eligible]
        remaining = total - sum(out)
        ideal = [remaining * x / sum(w) for x in w]
        # Truncate nonnegative fractional shares to integers and cap each share
        # at the group's remaining room. Any residual is handled in later passes.
        added = [min(caps[i] - out[i], int(x)) for i, x in zip(eligible, ideal)]
        for i, x in zip(eligible, added):
            out[i] += x
        if not sum(added):
            # All shares are below one, so truncation alone cannot make progress.
            # Give one token to the largest shares; original group index breaks
            # ties deterministically. Each eligible group has room for a token.
            order = sorted(range(len(eligible)), key=lambda j: (-ideal[j], eligible[j]))
            for j in order[:remaining]:
                out[eligible[j]] += 1
    return out


def shift_audio_baseline(counts, capacities, scale=1.0):
    """Scale the Audio quota and transfer the remainder to Video.

    Preserve the combined budget and respect both capacities. Video capacity may
    limit the requested Audio reduction. Python round uses ties-to-even rounding.
    Callers provide feasible counts/capacities in Audio, Video order; scale must
    be in (0, 1].
    """
    if not 0 < scale <= 1:
        raise ValueError("Audio baseline scale must be in (0,1]")
    total = sum(counts)
    # Audio cannot exceed its own capacity. It must also retain at least
    # total-video_capacity tokens so the remaining Video quota fits.
    audio = max(total - capacities[1], min(capacities[0], round(counts[0] * scale)))
    return [audio, total - audio]
