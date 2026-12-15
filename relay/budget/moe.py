"""Owned Qwen3 MAD=1 arithmetic model and integer three-plateau solver.

This is an explicit active-expert estimate, not hardware FLOPs or AV10K Eq.15.
Reference costs must be recomputed with this same model from historical lengths.
"""

import math

COST_DEFINITION = "qwen3_active_expert_mad1_v1; decoder+one-token lm_head; encoders/selector/elementwise excluded"


def layer_cost(config, n, index):
    d = config.hidden_size
    q = config.num_attention_heads * config.head_dim
    kv = config.num_key_value_heads * config.head_dim
    attention = n * (2 * d * q + 2 * d * kv) + 2 * n * n * q
    sparse = (
        index not in config.mlp_only_layers
        and config.num_experts > 0
        and (index + 1) % config.decoder_sparse_step == 0
    )
    if sparse:
        mlp = (
            3 * n * d * config.moe_intermediate_size * config.num_experts_per_tok
            + n * d * config.num_experts
        )
    else:
        mlp = 3 * n * d * config.intermediate_size
    return attention + mlp


def decoder_cost(config, lengths, head_tokens=1):
    if len(lengths) != config.num_hidden_layers or min(lengths) < 1:
        raise ValueError("One positive input length per decoder layer required")
    return (
        sum(layer_cost(config, n, i) for i, n in enumerate(lengths))
        + head_tokens * config.hidden_size * config.vocab_size
    )


def solve(
    config,
    text,
    original,
    initial,
    candidates,
    target_flops,
    restore_before=5,
    first_drop=22,
    second_drop=34,
    remove_before=40,
    retention=0.25,
    tolerance=0.001,
    first_feasible=False,
):
    """Fit monotone integer budgets to both retention and historical decoder cost.

    Boundaries are profiling candidates, not selected accuracy-optimal defaults.
    Summary tokens count as AV. Exact layer-token total is used when attainable;
    a gcd-sized integer residue is allowed only within the explicit tolerance.
    """
    depth = config.num_hidden_layers
    if (
        depth != 48
        or not 1 < restore_before < first_drop < second_drop < remove_before == 40
    ):
        raise ValueError(
            "Expected 48 layers and 1 < restore < drop1 < drop2 < remove=40"
        )
    if not 0 < retention < 1 or not 0 < tolerance <= 0.001 or target_flops <= 0:
        raise ValueError("Invalid target or tolerance")
    total = sum(original)
    if total <= 0 or not 0 <= initial <= candidates <= total:
        raise ValueError("Invalid original/initial/candidate counts")
    a, b, c = (
        first_drop - restore_before,
        second_drop - first_drop,
        remove_before - second_drop,
    )
    desired = round(retention * depth * total)
    remainder = desired - (restore_before - 1) * initial
    g = math.gcd(b, c)
    # Precompute exact quadratic coefficients; long-video searches must not
    # re-evaluate all 48 layers for every integer candidate.
    cuts = (restore_before - 1, first_drop - 1, second_drop - 1, remove_before - 1)
    coefficients = []
    for start, end in zip(cuts, cuts[1:]):
        f1 = sum(layer_cost(config, 1, i) for i in range(start, end))
        f2 = sum(layer_cost(config, 2, i) for i in range(start, end))
        quadratic = (f2 - 2 * f1) // 2
        coefficients.append((f1 - quadratic, quadratic))
    fixed = sum(layer_cost(config, text + initial, i) for i in range(cuts[0]))
    fixed += sum(layer_cost(config, text, i) for i in range(cuts[-1], depth))
    fixed += config.hidden_size * config.vocab_size
    best = None
    for x in range(
        max(0, math.floor(remainder / (a + b + c)) - 1),
        min(candidates, max(0, math.ceil(remainder / a) + 1)) + 1,
    ):
        residual = remainder - a * x
        # Closest solvable integer layer-token total for this x.
        residual = round(residual / g) * g
        if (
            abs((restore_before - 1) * initial + a * x + residual - desired)
            > tolerance * depth * total
        ):
            continue
        lower = max(0, math.ceil((residual - c * x) / b), math.ceil(residual / (b + c)))
        upper = min(x, residual // b)
        if lower > upper:
            continue
        # b*y == residual (mod c); parameterize all integer solutions.
        modulus = c // g
        base = (
            ((residual // g) * pow(b // g, -1, modulus)) % modulus if modulus > 1 else 0
        )
        start = lower + (base - lower) % modulus
        if start > upper:
            continue

        def evaluate(t):
            y = start + t * modulus
            z = (residual - b * y) // c
            cost = fixed + sum(
                linear * (text + n) + quadratic * (text + n) ** 2
                for n, (linear, quadratic) in zip((x, y, z), coefficients)
            )
            return cost, (x, y, z)

        lo, hi = 0, (upper - start) // modulus
        if evaluate(lo)[0] > target_flops:
            continue
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if evaluate(mid)[0] <= target_flops:
                lo = mid
            else:
                hi = mid - 1
        cost, budgets = evaluate(lo)
        if best is None or cost > best[0]:
            best = cost, budgets
        if (
            first_feasible
            and best is not None
            and 0 <= 1 - best[0] / target_flops <= tolerance
        ):
            break
    if best is None or 1 - best[0] / target_flops > tolerance:
        closest = None if best is None else best[0] / 1e12
        raise ValueError(
            f"Infeasible AV25 + historical cost: target={target_flops/1e12}, closest_below={closest}; boundaries={(restore_before,first_drop,second_drop)}"
        )
    cost, budgets = best
    x, y, z = budgets
    lengths = (
        [text + initial] * (restore_before - 1)
        + [text + x] * a
        + [text + y] * b
        + [text + z] * c
        + [text] * (depth - remove_before + 1)
    )
    realized = sum(n - text for n in lengths) / (depth * total)
    return dict(
        stage_counts=list(zip((restore_before, first_drop, second_drop), budgets)),
        remove_av_before=remove_before,
        layer_input_lengths=lengths,
        predicted_tflops=cost / 1e12,
        target_tflops=target_flops / 1e12,
        cost_definition=COST_DEFINITION,
        cost_delta_pct=100 * (cost / target_flops - 1),
        target_av_retention=retention,
        realized_av_retention=realized,
        retention_delta_pp=100 * (realized - retention),
        tolerance=tolerance,
        summary_counted_as_av=True,
        selector_cost_included=False,
    )


def solve_with_minimum_overrun(
    config,
    text,
    original,
    initial,
    candidates,
    target_flops,
    restore_before=5,
    first_drop=22,
    second_drop=34,
    remove_before=40,
    retention=0.25,
    tolerance=0.001,
    first_feasible=True,
):
    """Preserve legacy solutions; complete integer search before minimum-cost fallback.

    Retention tolerance is unchanged. Overrun is permitted only if the minimum
    achievable integer cost exceeds the reference. No arbitrary overrun cap.
    """
    try:
        audit = solve(
            config,
            text,
            original,
            initial,
            candidates,
            target_flops,
            restore_before,
            first_drop,
            second_drop,
            remove_before,
            retention,
            tolerance,
            first_feasible,
        )
        audit.update(
            budget_policy="precision_then_minimum_overrun_v1",
            budget_resolution="legacy_within_tolerance",
            cost_overrun_pct=0.0,
        )
        return audit
    except ValueError as error:
        if not str(error).startswith("Infeasible AV25"):
            raise
    import numpy as np

    depth = config.num_hidden_layers
    total = sum(original)
    r = restore_before
    a = first_drop - r
    b = second_drop - first_drop
    c = remove_before - second_drop
    fixed_tokens = (r - 1) * initial
    desired = round(retention * depth * total)
    slack = tolerance * depth * total
    low = math.ceil(desired - slack - fixed_tokens)
    high = math.floor(desired + slack - fixed_tokens)
    cuts = (r - 1, first_drop - 1, second_drop - 1, remove_before - 1)
    coeff = []
    for start, end in zip(cuts, cuts[1:]):
        f1 = sum(layer_cost(config, 1, i) for i in range(start, end))
        f2 = sum(layer_cost(config, 2, i) for i in range(start, end))
        quadratic = (f2 - 2 * f1) // 2
        coeff.append((f1 - quadratic, quadratic))
    fixed = sum(layer_cost(config, text + initial, i) for i in range(r - 1))
    fixed += sum(layer_cost(config, text, i) for i in range(remove_before - 1, depth))
    fixed += config.hidden_size * config.vocab_size

    def costs(x, y, z):
        return fixed + sum(
            l * (text + n) + q * (text + n) ** 2 for n, (l, q) in zip((x, y, z), coeff)
        )

    xs = np.arange(
        max(0, math.ceil(low / (a + b + c))),
        min(candidates, high // a) + 1,
        dtype=np.int64,
    )
    if not xs.size:
        raise ValueError("Infeasible retention under candidate capacity")
    # For minimum cost, z is its smallest permitted integer for each (x,y).
    # Partition y by its residue modulo c/gcd(b,c): z is affine in each part,
    # until it reaches zero. Cost is convex quadratic in the remaining index.
    g = math.gcd(b, c)
    step = c // g
    k = b // g
    minimum = None
    for residue in range(step):
        yl = np.maximum(0, np.ceil((low - a * xs) / (b + c)).astype(np.int64))
        yu = np.minimum(xs, np.floor((high - a * xs) / b).astype(np.int64))
        start = yl + (residue - yl) % step
        end = (yu - start) // step
        intercept = np.ceil((low - a * xs - b * start) / c).astype(np.int64)
        ly, qy = coeff[1]
        lz, qz = coeff[2]
        vertex = (
            k * (lz + 2 * qz * (text + intercept))
            - step * (ly + 2 * qy * (text + start))
        ) / (2 * (qy * step * step + qz * k * k))
        zero = np.ceil(intercept / k).astype(np.int64)
        for proposal in (
            np.zeros_like(xs),
            end,
            np.floor(vertex).astype(np.int64),
            np.ceil(vertex).astype(np.int64),
            zero,
            zero - 1,
        ):
            t = np.maximum(0, np.minimum(end, proposal))
            ys = start + step * t
            zs = np.maximum(0, intercept - k * t)
            used = a * xs + b * ys + c * zs
            valid = (
                (end >= 0) & (ys <= xs) & (zs <= ys) & (used >= low) & (used <= high)
            )
            vals = costs(xs, ys, zs)
            if np.any(valid):
                idx = np.flatnonzero(valid)[np.argmin(vals[valid])]
                candidate = (int(vals[idx]), int(xs[idx]), int(ys[idx]), int(zs[idx]))
                if minimum is None or candidate[0] < minimum[0]:
                    minimum = candidate
    if minimum is None:
        raise ValueError("Infeasible integer retention under candidate capacity")
    found = None
    if minimum[0] <= target_flops:
        # Full search of all x,y; solve the monotone quadratic for the largest z
        # below target, covering every allowed retention sum rather than one sum.
        for x in xs.tolist():
            ys = np.arange(
                max(0, math.ceil((low - a * x) / (b + c))),
                min(x, (high - a * x) // b) + 1,
                dtype=np.int64,
            )
            if not ys.size:
                continue
            zl = np.maximum(0, (low - a * x - b * ys + c - 1) // c)
            zh = np.minimum(ys, (high - a * x - b * ys) // c)
            base = (
                fixed
                + coeff[0][0] * (text + x)
                + coeff[0][1] * (text + x) ** 2
                + coeff[1][0] * (text + ys)
                + coeff[1][1] * (text + ys) ** 2
            )
            # The discriminant exceeds int64 for long videos when target_flops is
            # an integer (the runtime path). Promote before multiplying; costs
            # below are still checked against the original exact ceiling.
            linear, quad = coeff[2]
            disc = float(linear) ** 2 + 4.0 * quad * (target_flops - base)
            zs = np.minimum(
                zh,
                np.floor(
                    (-linear + np.sqrt(np.maximum(0, disc))) / (2 * quad) - text
                ).astype(np.int64),
            )
            vals = costs(x, ys, zs)
            zs = zs - (vals > target_flops).astype(np.int64)
            up = zs + 1
            zs = np.where((up <= zh) & (costs(x, ys, up) <= target_flops), up, zs)
            vals = costs(x, ys, zs)
            valid = (
                (disc >= 0)
                & (zs >= zl)
                & (zs <= zh)
                & (vals <= target_flops)
                & (vals >= target_flops * (1 - tolerance))
            )
            if np.any(valid):
                idx = np.flatnonzero(valid)[np.argmax(vals[valid])]
                found = (int(vals[idx]), x, int(ys[idx]), int(zs[idx]))
                break
        if found is None:
            # A discrete gap around the reference is not proof that every cost
            # exceeds it. Do not silently change the underspend policy.
            raise ValueError(
                f"No solution within cost tolerance; minimum remains below target; text={text}, original={original}, initial={initial}, candidates={candidates}, target={target_flops}, minimum={minimum}, restore={r}"
            )
        resolution = "precision_within_tolerance"
    else:
        found = minimum
        resolution = "minimum_integer_cost_overrun"
    _, x, y, z = found
    lengths = (
        [text + initial] * (r - 1)
        + [text + x] * a
        + [text + y] * b
        + [text + z] * c
        + [text] * (depth - remove_before + 1)
    )
    cost = decoder_cost(config, lengths)
    realized = sum(n - text for n in lengths) / (depth * total)
    assert abs(sum(n - text for n in lengths) - desired) <= slack
    return dict(
        stage_counts=list(zip((r, first_drop, second_drop), (x, y, z))),
        remove_av_before=remove_before,
        layer_input_lengths=lengths,
        predicted_tflops=cost / 1e12,
        target_tflops=target_flops / 1e12,
        cost_definition=COST_DEFINITION,
        cost_delta_pct=100 * (cost / target_flops - 1),
        target_av_retention=retention,
        realized_av_retention=realized,
        retention_delta_pp=100 * (realized - retention),
        tolerance=tolerance,
        summary_counted_as_av=True,
        selector_cost_included=False,
        budget_policy="precision_then_minimum_overrun_v1",
        budget_resolution=resolution,
        cost_overrun_pct=max(0.0, 100 * (cost / target_flops - 1)),
        minimum_feasible_tflops=minimum[0] / 1e12,
    )


def fixed_tail_budget(
    config,
    text,
    original,
    initial,
    candidates,
    target_flops,
    tail_counts,
    restore_before=5,
    first_drop=16,
    second_drop=34,
    remove_before=40,
    tolerance=0.001,
    allow_capacity_underfill=False,
    allow_symmetric_tolerance=False,
):
    """Change the first late boundary with exact per-question Y/Z totals fixed.

    Search X only. Decoder cost matches the reference R run; average retention
    is measured, not constrained to 25%. Infeasible items are explicit exclusions.
    """
    depth = config.num_hidden_layers
    if (
        depth != 48
        or not 1 < restore_before < first_drop < second_drop < remove_before == 40
    ):
        raise ValueError("Invalid fixed-tail boundaries")
    if len(tail_counts) != 2 or any(int(v) != v for v in tail_counts):
        raise ValueError("Integer Y/Z reference counts required")
    y, z = map(int, tail_counts)
    total = sum(original)
    if not (
        total > 0
        and text > 0
        and 0 <= initial <= candidates <= total
        and 0 <= z <= y <= candidates
        and target_flops > 0
        and 0 < tolerance <= 0.001
    ):
        raise ValueError("Invalid fixed-tail counts/cost")
    r, s, t = restore_before, first_drop, second_drop

    def lengths(x):
        return (
            [text + initial] * (r - 1)
            + [text + x] * (s - r)
            + [text + y] * (t - s)
            + [text + z] * (remove_before - t)
            + [text] * (depth - remove_before + 1)
        )

    fixed = decoder_cost(config, lengths(0))
    linear = quad = 0
    for i in range(r - 1, s - 1):
        f1 = layer_cost(config, 1, i)
        f2 = layer_cost(config, 2, i)
        q = (f2 - 2 * f1) // 2
        quad += q
        linear += f1 - q + 2 * q * text

    def cost(x):
        return fixed + linear * x + quad * x * x

    lo, hi = y, candidates
    if cost(lo) > target_flops:
        raise ValueError("Fixed Y/Z minimum cost exceeds R reference")
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cost(mid) <= target_flops:
            lo = mid
        else:
            hi = mid - 1
    if allow_symmetric_tolerance:
        choices = [lo]
        if lo < candidates and cost(lo + 1) <= target_flops * (1 + tolerance):
            choices.append(lo + 1)
        lo = min(choices, key=lambda x: abs(cost(x) - target_flops))
    realized_cost = cost(lo)
    if 1 - realized_cost / target_flops > tolerance and not (
        allow_capacity_underfill and lo == candidates
    ):
        raise ValueError("Fixed Y/Z cannot match R reference within 0.1%")
    lens = lengths(lo)
    actual = decoder_cost(config, lens)
    assert actual == realized_cost
    retention = sum(n - text for n in lens) / (depth * total)
    return dict(
        stage_counts=[(r, lo), (s, y), (t, z)],
        remove_av_before=remove_before,
        layer_input_lengths=lens,
        predicted_tflops=actual / 1e12,
        target_tflops=target_flops / 1e12,
        cost_definition=COST_DEFINITION,
        cost_delta_pct=100 * (actual / target_flops - 1),
        cost_overrun_pct=max(0.0, 100 * (actual / target_flops - 1)),
        target_av_retention=None,
        realized_av_retention=retention,
        retention_delta_pp=None,
        tolerance=tolerance,
        summary_counted_as_av=True,
        selector_cost_included=False,
        budget_policy="fixed_tail_boundary_v1",
        budget_resolution=(
            "x_capacity_underfill"
            if 1 - realized_cost / target_flops > tolerance
            else "integer_x_bisection"
        ),
        fixed_tail_counts=[y, z],
        x_capacity=candidates,
        allow_capacity_underfill=allow_capacity_underfill,
        allow_symmetric_tolerance=allow_symmetric_tolerance,
    )


def static_budget(
    config,
    text,
    original,
    initial,
    candidates,
    target_flops,
    ratios,
    restore_before=5,
    first_drop=22,
    second_drop=34,
    remove_before=40,
):
    """Apply one frozen ratio triple to every question; never fit per-item cost."""
    if (
        config.num_hidden_layers != 48
        or not 1 < restore_before < first_drop < second_drop < remove_before == 40
    ):
        raise ValueError("Invalid static 48-layer boundaries")
    if (
        len(ratios) != 3
        or not all(math.isfinite(v) for v in ratios)
        or not 0 <= ratios[2] <= ratios[1] <= ratios[0] <= 1
    ):
        raise ValueError("Static ratios must be three finite decreasing fractions")
    total = sum(original)
    if (
        total <= 0
        or text <= 0
        or target_flops <= 0
        or not 0 <= initial <= candidates <= total
    ):
        raise ValueError("Invalid static budget inputs")
    counts = [round(total * ratio) for ratio in ratios]
    if counts[0] > candidates:
        raise ValueError(
            f"Static X={counts[0]} exceeds restored capacity={candidates}; refusing to silently clamp"
        )
    x, y, z = counts
    lengths = (
        [text + initial] * (restore_before - 1)
        + [text + x] * (first_drop - restore_before)
        + [text + y] * (second_drop - first_drop)
        + [text + z] * (remove_before - second_drop)
        + [text] * (config.num_hidden_layers - remove_before + 1)
    )
    cost = decoder_cost(config, lengths)
    realized = sum(n - text for n in lengths) / (config.num_hidden_layers * total)
    return dict(
        stage_counts=list(zip((restore_before, first_drop, second_drop), counts)),
        remove_av_before=remove_before,
        layer_input_lengths=lengths,
        predicted_tflops=cost / 1e12,
        target_tflops=target_flops / 1e12,
        cost_definition=COST_DEFINITION,
        cost_delta_pct=100 * (cost / target_flops - 1),
        cost_overrun_pct=max(0.0, 100 * (cost / target_flops - 1)),
        target_av_retention=None,
        realized_av_retention=realized,
        retention_delta_pp=None,
        summary_counted_as_av=True,
        selector_cost_included=False,
        budget_policy="static_xyz_equal_benchmark_v1",
        budget_resolution="frozen_ratios_no_search",
        static_ratios=list(ratios),
        per_question_cost_matching=False,
    )
