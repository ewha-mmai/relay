"""Conservative A/V quotas from Text/cross-modal agreement relative to AV-Skills946."""

import json
import math
import os
from functools import lru_cache
from pathlib import Path

import torch

from .modality_reselection_optimized import representative_ordinals, scores
from .token_allocation import allocate, shift_audio_baseline


@lru_cache(maxsize=2)
def load_prior(path):
    """Load the completed full-token AV-Skills946 deployment prior."""
    data = json.loads(Path(path).read_text())
    if (
        data.get("random1000_size_ablation")
        or data.get("prior_size_ablation")
        or data.get("completed") != 946
        or not data.get("complete")
        or not data.get("full_token")
    ):
        raise ValueError(
            "Adaptive A/V requires the completed Full-token AV-Skills946 prior"
        )
    return data


def consensus_quota(
    total, baseline_audio, capacities, current, uniform, prior, prior_uniform
):
    """No new mixture weight: require both channels to agree, then take the smaller move.

    Matrices use A/V/T order. Each directional mass is divided by the uniform
    causal reference, then compared with its own direction in the fixed prior.
    Text evidence compares T→A/T→V; cross evidence compares V→A/A→V.
    """
    lo = max(0, total - capacities[1])
    hi = min(total, capacities[0])
    base = max(lo, min(hi, int(baseline_audio)))
    audit = dict(
        baseline_audio=base,
        total=total,
        rule="two_channel_agreement_nearest_proposal",
        allocation_rule="median",
    )
    if not 0 < base < total:
        return base, dict(audit, reason="single_modality_baseline")
    directions = ((2, 0), (2, 1), (1, 0), (0, 1))
    enrich = []
    directions_values = []
    no_log = os.environ.get("OMNI_ADAPTIVE_AV_NO_LOG") == "1"
    for q, k in directions:
        values = (current[q][k], uniform[q][k], prior[q][k], prior_uniform[q][k])
        if not all(math.isfinite(v) and v > 0 for v in values):
            return base, dict(audit, reason="missing_direction")
        directions_values.append(values)
        if not no_log:
            enrich.append(
                math.log(values[0])
                - math.log(values[1])
                - math.log(values[2])
                + math.log(values[3])
            )
    p = base / total
    if no_log:
        # Normalize products in base-2 representation: no log/exp/sigmoid,
        # and no overflow from multiplying very small/large attention masses.
        def scaled_product(values):
            mantissa = 1.0
            exponent = 0
            for value in values:
                m, e = math.frexp(value)
                mantissa *= m
                exponent += e
            m, e = math.frexp(mantissa)
            return m, exponent + e

        def proposal(a, b):
            ca, ua, pa, pua = directions_values[a]
            cb, ub, pb, pub = directions_values[b]
            nm, ne = scaled_product((p, ca, pua, ub, pb))
            dm, de = scaled_product((1 - p, ua, pa, cb, pub))
            scale = max(ne, de)
            n = math.ldexp(nm, ne - scale)
            d = math.ldexp(dm, de - scale)
            return n / (n + d)

        pt = proposal(0, 1)
        pc = proposal(2, 3)
        audit["allocation_form"] = "normalized_ratio_no_log"
    else:
        logodds = math.log(p) - math.log1p(-p)

        def posterior(e):
            z = logodds + e
            return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))

        pt = posterior(enrich[0] - enrich[1])
        pc = posterior(enrich[2] - enrich[3])
        audit["allocation_form"] = "log_odds"
    proposed = sorted((p, pt, pc))[1]
    audio = max(lo, min(hi, round(total * proposed)))
    return audio, dict(
        audit,
        reason="consensus" if (pt - p) * (pc - p) > 0 else "disagreement_keep_baseline",
        text_proposal=pt,
        cross_proposal=pc,
        baseline_fraction=p,
        proposed_fraction=proposed,
        realized_audio=audio,
        directional_log_enrichment=None if no_log else enrich,
    )


def select(
    layer,
    hidden,
    positions,
    kinds,
    rotary,
    number,
    original,
    weights,
    total,
    prior_path,
    measure_only=False,
    sample_cross=False,
    stored=None,
    current_text=False,
    prior_layer=None,
    fixed_quotas=None,
    baseline_audio_scale=1.0,
    reuse_modality=False,
):
    kwargs = dict(return_by_source=True)
    if sample_cross:
        kwargs["sample_cross"] = True
    if stored is None:
        by_source, cost, counts = scores(
            layer, hidden, positions, kinds, rotary, (1, 2), **kwargs
        )
    else:
        if sample_cross:
            raise ValueError("Stored full-query statistics cannot be sampled")
        by_source, counts = stored
        cost = 0
    # A causal uniform reference uses exactly the current token ordering and masks.
    mapping = (1, 2, 0)
    masks = tuple(kinds == m for m in (0, 1, 2)) if reuse_modality else None
    indices = (
        tuple(mask.nonzero(as_tuple=True)[0] for mask in masks)
        if reuse_modality
        else None
    )
    onehot = torch.stack(
        [(masks[m] if reuse_modality else kinds == m).float() for m in mapping], dim=-1
    )
    available = (
        onehot.cumsum(0) / torch.arange(1, len(kinds) + 1, device=kinds.device)[:, None]
    )
    if os.environ.get("OMNI_ADAPTIVE_AV_FAST") == "1" and not sample_cross:
        # Preserve each reduction, but transfer all scalar/row results together.
        matrix = (
            torch.stack(
                [
                    by_source[source][
                        masks[target] if reuse_modality else kinds == target
                    ].sum()
                    for source in mapping
                    for target in mapping
                ]
            )
            .reshape(3, 3)
            .cpu()
            .tolist()
        )
        uniform_rows = []
        for source in mapping:
            ids = (
                indices[source]
                if reuse_modality
                else (kinds == source).nonzero(as_tuple=True)[0]
            )
            uniform_rows.append(
                available[ids].mean(0) if len(ids) else available.new_zeros(3)
            )
        uniform = torch.stack(uniform_rows).cpu().tolist()
    else:
        matrix = []
        uniform = []
        for source in mapping:
            matrix.append(
                [
                    float(
                        by_source[source][
                            masks[target] if reuse_modality else kinds == target
                        ].sum()
                    )
                    for target in mapping
                ]
            )
            ids = (
                indices[source]
                if reuse_modality
                else (kinds == source).nonzero(as_tuple=True)[0]
            )
            if sample_cross and source in (1, 2):
                ids = ids[representative_ordinals(len(ids))]
            uniform.append(
                available[ids].mean(0).tolist() if len(ids) else [0.0, 0.0, 0.0]
            )
    data = load_prior(prior_path)
    prior = next(
        row["matrix_pct"]
        for row in data["layers"]
        if row["layer"] == (number if prior_layer is None else prior_layer)
    )
    caps = (
        [indices[m].numel() for m in (1, 2)]
        if reuse_modality
        else [int((kinds == m).sum()) for m in (1, 2)]
    )
    baseline = allocate(total, weights, caps)
    if baseline_audio_scale != 1.0:
        baseline = shift_audio_baseline(baseline, caps, baseline_audio_scale)
    audio, audit = consensus_quota(
        total,
        baseline[0],
        caps,
        matrix,
        uniform,
        prior,
        data["uniform_causal_reference_pct"],
    )
    audit["baseline_audio_scale"] = baseline_audio_scale
    audit["prior_layer"] = number if prior_layer is None else prior_layer
    audit["reused_attention"] = stored is not None
    audit["source_layer"] = number - 1 if stored is not None else number
    audit["sample_cross"] = sample_cross
    audit["suggested_audio"] = audio
    audit["measure_only"] = measure_only
    if measure_only:
        audit["suggestion_reason"] = audit["reason"]
        audit["reason"] = "measurement_only_keep_baseline"
        audio = baseline[0]
    if fixed_quotas is not None:
        fixed_quotas = tuple(map(int, fixed_quotas))
        if (
            len(fixed_quotas) != 2
            or sum(fixed_quotas) != total
            or any(n < 0 or n > c for n, c in zip(fixed_quotas, caps))
        ):
            raise ValueError("Infeasible fixed A/V quotas")
        audio = fixed_quotas[0]
        audit.update(
            reason="fixed_reference_modality_counts", fixed_quotas=list(fixed_quotas)
        )
    audit["realized_audio"] = audio
    quotas = (audio, total - audio)
    ranking = by_source[0]
    if current_text:
        if stored is None:
            raise ValueError("Current Text ranking requires stored quota evidence")
        ranking, cost, counts = scores(layer, hidden, positions, kinds, rotary, (1, 2))
    audit["ranking_source_layer"] = (
        number if current_text or stored is None else number - 1
    )
    audit["current_text_ranking"] = current_text
    parts = [indices[0] if reuse_modality else (kinds == 0).nonzero(as_tuple=True)[0]]
    for m, count in zip((1, 2), quotas):
        ids = indices[m] if reuse_modality else (kinds == m).nonzero(as_tuple=True)[0]
        parts.append(
            ids[torch.argsort(ranking[ids], descending=True, stable=True)[:count]]
        )
    audit.update(
        layer=number,
        current_matrix=matrix,
        current_uniform=uniform,
        prior_matrix_pct=prior,
        prior_uniform_pct=data["uniform_causal_reference_pct"],
        realized_counts=quotas,
        current_capacities=caps,
        prior_samples=data.get("completed", 946),
        prior_source=prior_path,
        query_tokens=counts,
        score_mode="all_text_topk_with_automatic_modality_quotas",
        extra_operations="mass sums, causal reference and quota arithmetic excluded from MAD decoder/projection/QK convention",
    )
    return torch.cat(parts).sort().values, cost, counts, audit, quotas
