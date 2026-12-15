"""Build fixed-tail token schedules from an explicit per-document cost target.

Y and Z are rounded fractions of the original audio/video token count. Only X
is fitted to the target; the R25/R15/R10 label is not an additional retention
constraint. Summary tokens count as AV, and text tokens survive every stage.

All fitting costs use TFLOPs, but their conventions differ: normalized Equation
uses AV10K/text0, whereas dense and MoE costs use actual decoder input lengths.
Keep those conventions separate when reading targets or interpreting audits.
"""

import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path

from relay.budget.prefill_flops import layer_flops
from relay.compression.token_allocation import allocate

from .moe import decoder_cost

FLOPS_PER_TFLOP = 1e12
NORMALIZED_AV_TOKENS = 10000
POLICY = "fixed_yz_dynamic_x_v1"


def equation_tflops(lengths, d=3584, m=18944, output_tokens=1):
    """Return Equation prefill/decode TFLOPs with one operation per MAC."""
    lengths = list(lengths)
    if not lengths or any(not math.isfinite(n) or n < 0 for n in lengths):
        raise ValueError("Layer token lengths must be finite and nonnegative")
    if d <= 0 or m <= 0 or output_tokens < 0:
        raise ValueError("Invalid model/output dimensions")
    prefill = sum(4 * n * d * d + 2 * n * n * d + 2 * n * d * m for n in lengths)
    decode = sum(
        output_tokens
        * (4 * d * d + 2 * d * m + 2 * (d * n + d * (output_tokens + 1) / 2))
        for n in lengths
    )
    return dict(
        prefill=prefill / 1e12, decode=decode / 1e12, total=(prefill + decode) / 1e12
    )


def enabled():
    """Return whether the current evaluation condition uses fixed Y/Z budgets."""
    return os.environ.get("RELAY_BUDGET_MODE") == "fixed"


@lru_cache(maxsize=32)
def _targets(path, mtime, size):
    """Cache parsed targets and their digest using file metadata as the key.

    mtime and size are intentionally part of the cache key even though the body
    only needs path. Replacing a target file normally invalidates the snapshot.
    """
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def target_value(spec, question_id):
    """Resolve one positive target without loading a frozen execution plan.

    A scalar in spec takes precedence over a file. Files may contain a common
    'tflops' value, a 'questions' ID-to-scalar map, or a bare ID-to-scalar map.
    A configured checksum prevents mixing targets across a running condition;
    cost_definition prevents interpreting a number with the wrong arithmetic.
    """
    if "tflops" in spec:
        value = spec["tflops"]
    elif "path" in spec:
        path = Path(spec["path"])
        stat = path.stat()
        data, digest = _targets(str(path), stat.st_mtime_ns, stat.st_size)
        if spec.get("sha256", digest) != digest:
            raise ValueError("Target file changed after configuration was resolved")
        if (
            data.get("cost_definition", spec["cost_definition"])
            != spec["cost_definition"]
        ):
            raise ValueError("Target file cost_definition mismatch")
        # A common scalar applies to every ID, including previously unseen IDs.
        row = (
            data["tflops"]
            if "tflops" in data
            else data.get("questions", data).get(str(question_id))
        )
        if row is None:
            raise ValueError(
                f"No target TFLOPs for {question_id}; supply a target for this input"
            )
        value = row
    else:
        raise ValueError(
            "Supply target.tflops or target.path; historical costs cannot be inferred from R alone"
        )
    # Use an exact type check: bool is an int subclass but is not a cost target.
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Target TFLOPs must be positive and finite")
    return value


def fit_x(cost, minimum, maximum, target, tolerance, *, check_integer_error=True):
    """Find the nearest feasible integer X for a monotone cost function.

    cost and target must use the same units. The caller sets minimum=Y to keep
    X >= Y >= Z and maximum to the available candidate count. tolerance is a
    relative cost error (0.001 means 0.1%), not a token-retention tolerance.
    """
    if minimum > maximum:
        raise ValueError("Fixed Y/Z exceed candidate capacity")
    low_cost, high_cost = cost(minimum), cost(maximum)
    if low_cost > target * (1 + tolerance) or high_cost < target * (1 - tolerance):
        raise ValueError(
            f"Infeasible X budget: target={target}, feasible=[{low_cost}, {high_cost}]"
        )
    # Search the last count below the target. At the lower endpoint, a small
    # overrun is still allowed if it fits the explicit symmetric tolerance.
    lo, hi = minimum, maximum
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cost(mid) <= target:
            lo = mid
        else:
            hi = mid - 1
    # Compare adjacent integers on both sides; prefer the smaller X on a tie.
    x = min({lo, min(maximum, lo + 1)}, key=lambda n: (abs(cost(n) - target), n))
    if check_integer_error and abs(cost(x) / target - 1) > tolerance:
        raise ValueError("Integer X cannot match target within configured tolerance")
    return x


def fixed_schedule(
    config,
    text,
    original,
    initial,
    candidates,
    *,
    settings,
    target_tflops,
    weights=None,
    vocab=None,
):
    """Fit a joint AV schedule and return its counts, lengths, and cost audit.

    Args:
        config: Decoder dimensions used by the selected cost model.
        text: Number of text tokens retained in every decoder layer.
        original: Original [audio, video] token counts, before selection.
        initial: Joint AV count entering the early decoder layers.
        candidates: Joint candidate capacity after summary restoration.
        settings: Model label, 1-based boundaries, B2/B3 fractions, cost
            definition, relative tolerance, and optional Equation MLP dimension.
        target_tflops: Explicit fitting target in the selected cost convention.
        weights: Accepted for the shared API; modality allocation happens later
            in dense_schedule or in the model-specific runtime.
        vocab: Optional vocabulary size override for the dense lm_head cost.

    Boundaries [r, s, t, remove] mark the starts of X, Y, Z, and text-only
    processing. Stage counts describe total AV capacity, not selected token IDs.
    """
    depth = config.num_hidden_layers
    total = sum(original)
    boundaries = settings["boundaries"]
    if (
        len(boundaries) != 4
        or any(type(n) is not int for n in boundaries)
        or not 1
        < boundaries[0]
        < boundaries[1]
        < boundaries[2]
        < boundaries[3]
        <= depth + 1
        or text < 1
        or total <= 0
        or not 0 <= initial <= candidates <= total
    ):
        raise ValueError("Invalid fixed-stage inputs or boundaries")
    r, s, t, remove = boundaries
    yf, zf = settings["b2"], settings["b3"]
    tolerance = settings.get("tolerance", 0.001)
    if not 0 <= zf <= yf <= 1 or not 0 < tolerance < 1:
        raise ValueError("Invalid fixed Y/Z fractions or tolerance")
    if (
        type(target_tflops) not in (int, float)
        or not math.isfinite(target_tflops)
        or target_tflops <= 0
    ):
        raise ValueError("Target TFLOPs must be positive and finite")
    # Preserve historical Python round() semantics; do not refit either tail.
    y, z = round(total * yf), round(total * zf)

    def av_lengths(x):
        # Boundaries are 1-based: the early stage contains r-1 layers, and
        # removal affects layer 'remove' itself. The widths sum to decoder depth.
        return (
            [initial] * (r - 1)
            + [x] * (s - r)
            + [y] * (t - s)
            + [z] * (remove - t)
            + [0] * (depth - remove + 1)
        )

    def lengths(x):
        # Decoder costs include text; normalized costs below use AV counts only.
        return [text + n for n in av_lengths(x)]

    kind = settings["target"]["cost_definition"]
    d = config.hidden_size
    selector = 0
    if settings["model"] != "30b" or kind == "dense_decoder_text_head_selector_mad1":
        kv = d // config.num_attention_heads * config.num_key_value_heads

        def scoring(n):
            # Historical MAD=1 All-Text Q, candidate K, and query-key work.
            return text * d * d + n * d * kv + text * n * d

        # Explicit scoring at restoration and same-count refresh; pruning
        # boundaries reuse attention statistics from the preceding layer.
        selector = scoring(text + candidates) + scoring(text + y)

    def dense_cost(x):
        """Actual-length dense cost with text-token head and explicit scoring."""
        return (
            sum(
                layer_flops(
                    n,
                    d,
                    config.intermediate_size,
                    config.num_attention_heads,
                    config.num_key_value_heads,
                )
                for n in lengths(x)
            )
            + text * d * (vocab or config.vocab_size)
            + selector
        ) / FLOPS_PER_TFLOP

    if kind == "normalized":

        def cost(x):
            return equation_tflops(
                # Normalize original AV to 10,000 tokens, exclude text, and use
                # equation_tflops' historical one-output-token convention.
                [NORMALIZED_AV_TOKENS * n / total for n in av_lengths(x)],
                d=d,
                m=settings.get("equation_intermediate", config.intermediate_size),
            )["total"]

    elif kind == "qwen3_active_expert_mad1":

        def cost(x):
            # Active-expert decoder + one-token head; selector work is excluded.
            return decoder_cost(config, lengths(x)) / FLOPS_PER_TFLOP

    elif kind == "dense_decoder_text_head_selector_mad1":
        cost = dense_cost

    else:
        raise ValueError(f"Unknown target cost definition: {kind}")
    # Historical normalized Equation fitting accepts the nearest integer even
    # when quantization alone exceeds tolerance; feasibility remains checked.
    x = fit_x(
        cost,
        y,
        candidates,
        target_tflops,
        tolerance,
        check_integer_error=kind != "normalized",
    )
    predicted = cost(x)
    # Generic cost fields always refer to the selected fitting convention.
    # Realized retention is measured, never forced to equal the R profile label.
    audit = {
        "policy": POLICY,
        "budget_policy": POLICY,
        "stage_counts": [[r, x], [s, y], [t, z]],
        "layer_input_lengths": lengths(x),
        "remove_av_before": remove,
        "first_drop": s,
        "second_drop": t,
        "target_tflops": target_tflops,
        "predicted_tflops": predicted,
        "cost_delta_pct": 100 * (predicted / target_tflops - 1),
        "cost_definition": kind,
        "target_source": settings["target"],
        "x_only_solved": True,
        "y_fraction": yf,
        "z_fraction": zf,
        "summary_counted_as_av": True,
        "realized_av_retention": sum(av_lengths(x)) / (depth * total),
        "selector_cost_included": kind == "dense_decoder_text_head_selector_mad1",
        "predicted_reselection_tflops": selector / FLOPS_PER_TFLOP,
    }
    if kind == "normalized":
        audit["target_equation_tflops"] = target_tflops
        audit["predicted_equation_tflops"] = predicted
        # Runtime FLOPs are separate from normalized AV10K/text0 Equation.
        if settings["model"] == "30b":
            audit["decoder_tflops"] = decoder_cost(config, lengths(x)) / FLOPS_PER_TFLOP
        else:
            # For dense models this reporting field also includes selection and
            # the historical text-token head, matching the dense cost convention.
            audit["decoder_tflops"] = dense_cost(x)
    return audit


def from_environment(
    config,
    text,
    original,
    initial,
    candidates,
    *,
    question_id=None,
    weights=None,
    vocab=None,
):
    """Resolve this worker's settings and document target, then fit X.

    Native OmniVinci supplies question_id explicitly. Qwen runtimes normally
    obtain it from per-document evidence metadata set by their evaluation wrapper.
    """
    settings = json.loads(os.environ["RELAY_FIXED_BUDGET"])
    target = target_value(
        settings["target"],
        question_id or os.environ.get("OMNI_EVIDENCE_QUESTION_ID", ""),
    )
    audit = fixed_schedule(
        config,
        text,
        original,
        initial,
        candidates,
        settings=settings,
        target_tflops=target,
        weights=weights,
        vocab=vocab,
    )
    return audit


def dense_schedule(
    config, text, original, initial, candidates, weights, vocab, *, question_id=None
):
    """Adapt joint X/Y/Z counts to the 7B/9B modality-specific runtime format.

    initial and candidates are [audio, video] counts here, unlike the joint
    scalars accepted by fixed_schedule. Return per-layer modality fractions and
    an audit whose stage_counts are (layer, audio_count, video_count) rows.
    """
    audit = from_environment(
        config,
        text,
        original,
        sum(initial),
        sum(candidates),
        question_id=question_id,
        weights=weights,
        vocab=vocab,
    )
    rows = [(1, *initial)]
    capacity = candidates
    for number, count in audit["stage_counts"]:
        # Each stage may only select from the preceding stage's modality pool.
        # The runtime can subsequently revise the A/V split using attention;
        # the total X/Y/Z budgets remain fixed.
        capacity = allocate(count, weights, capacity)
        rows.append((number, *capacity))
    # Refresh recomputes selection at an unchanged count. It must follow the
    # first pruning boundary, including when that boundary moves past L18.
    refresh = max(18, audit["first_drop"] + 1)
    refresh_counts = next(row[1:] for row in reversed(rows) if row[0] <= refresh)
    rows.extend([(refresh, *refresh_counts), (audit["remove_av_before"], 0, 0)])
    rows.sort()
    audit.update(
        stage_counts=rows,
        initial_modality_weights=weights,
        middle_summary_count=0,
        first_prune_layer=audit["first_drop"],
        refresh_layer=refresh,
    )
    return (
        tuple(
            # Avoid division by zero for inputs with an empty modality.
            (n, a / max(1, original[0]), v / max(1, original[1]))
            for n, a, v in rows
        ),
        audit,
    )
