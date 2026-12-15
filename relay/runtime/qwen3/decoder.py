"""Qwen3 ReLay inner-LLM selection and decoder execution.

Shared pinned Qwen backbone/encoder score providers are external dependencies.
Prefill only, batch one, one answer token; fixed budgets.

The request moves through four phases: encoder-based initial selection, budget
resolution, decoder execution with restoration/reselection, and runtime auditing.
This module executes token plans; cost arithmetic lives in relay.budget.

Index conventions are critical: active contains indices into the original full
sequence, whereas keep/local index the current compact hidden-state sequence.
The identity hidden[:, i] <-> full token active[i] must survive every gather.
Layer numbers in schedules are 1-based; Python layer-list indices are 0-based.
"""

import hashlib
import json
import os
import time
import types
from functools import lru_cache
from pathlib import Path

import torch
from models.backbones.qwen_attention import repeat_kv, rotate_half
from transformers.modeling_outputs import BaseModelOutputWithPast

from relay.budget.fixed import enabled as fixed_budget_enabled
from relay.budget.fixed import from_environment as fixed_schedule
from relay.budget.moe import (
    COST_DEFINITION,
    decoder_cost,
    fixed_tail_budget,
    solve,
    static_budget,
)
from relay.compression.adaptive_av_prior import select
from relay.optimizations.runtime_optimizations import (
    attention_and_scores,
    text_selection_scores,
)
from relay.compression.token_allocation import allocate, shift_audio_baseline
from relay.compression.pre_llm import (
    PreLLMConfig,
    build_initial_inputs,
    prepare_encoder_selection,
    selection_metadata,
)

def projected_attention(attn, hidden, rotary):
    """Build normalized, rotary-positioned Q/K/V for one observer attention pass.

    hidden has shape [batch, active_tokens, hidden_size]. Projections are reshaped
    to [batch, heads, active_tokens, head_dim]; K/V are repeated across query-head
    groups for grouped-query attention. Rotary positions describe the surviving
    original tokens, not their compact indices after pruning.
    """
    shape = (*hidden.shape[:-1], -1, attn.head_dim)
    q = attn.q_norm(attn.q_proj(hidden).view(shape)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(hidden).view(shape)).transpose(1, 2)
    v = attn.v_proj(hidden).view(shape).transpose(1, 2)
    cos, sin = (x.unsqueeze(1) for x in rotary)
    q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
    return (
        q,
        repeat_kv(k, attn.num_key_value_groups),
        repeat_kv(v, attn.num_key_value_groups),
    )


def projected_selection_qk(attn, hidden, rotary):
    """Project only the Q/K tensors needed for restoration-boundary scoring.

    This follows projected_attention's normalization, RoPE, and grouped-query
    expansion exactly. V and the attention output are not needed to rank the
    restored candidates, so no unused V projection is performed here.
    """
    shape = (*hidden.shape[:-1], -1, attn.head_dim)
    q = attn.q_norm(attn.q_proj(hidden).view(shape)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(hidden).view(shape)).transpose(1, 2)
    cos, sin = (x.unsqueeze(1) for x in rotary)
    q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
    return q, repeat_kv(k, attn.num_key_value_groups)


class _LayerInputCache:
    """One request's position-only inputs; never cache hidden states or Q/K/V.

    Active token tensors are replaced, never mutated, at every selection,
    restoration and removal boundary. Identity avoids GPU equality checks.
    """

    def __init__(self, decoder, positions, kinds, enabled=True):
        """Keep request-local full-sequence metadata and one cached active layout."""
        self.decoder, self.positions, self.kinds = decoder, positions, kinds
        self.enabled = enabled
        self.active = None
        self.key = None
        self.inputs = None
        self.builds = self.hits = 0

    def get(self, hidden, active):
        """Return positions, RoPE, modality masks, cache positions, and causal mask.

        Reuse is valid only for the same active tensor object and compatible
        dtype/device/length/backend. Selection creates a new active tensor and
        invalidates the layout automatically. Hidden values and attention
        projections always change with the layer and are never cached here.
        """
        implementation = self.decoder.config._attn_implementation
        key = (hidden.dtype, hidden.device, hidden.shape[1], implementation)
        if self.enabled and active is self.active and key == self.key:
            self.hits += 1
            return self.inputs
        self.inputs = None
        pos = self.positions[:, :, active]
        local_kinds = self.kinds[active]
        rotary = self.decoder.rotary_emb(hidden, pos)
        cache_position = torch.arange(hidden.shape[1], device=hidden.device)
        mask = None
        if implementation != "flash_attention_2":
            # Non-Flash backends receive an explicit additive causal mask.
            # The diagonal/lower triangle is zero; future positions get the
            # minimum finite value representable by the hidden-state dtype.
            n = hidden.shape[1]
            mask = torch.full(
                (n, n),
                torch.finfo(hidden.dtype).min,
                device=hidden.device,
                dtype=hidden.dtype,
            ).triu(1)[None, None]
        self.inputs = (
            pos,
            rotary,
            local_kinds == 1,
            local_kinds == 2,
            cache_position,
            mask,
            local_kinds,
        )
        self.active, self.key = active, key
        self.builds += 1
        return self.inputs


def run(decoder, thinker, ids, grid, embeds, positions, visual_mask, deepstack, config):
    """Execute one aligned audio/video request through the owned Qwen3 decoder.

    Args:
        decoder: Text decoder whose layers, rotary embedding, and norm are used.
        thinker: Multimodal parent providing modality IDs and encoder metadata.
        ids: Full processor token IDs, shaped [1, sequence_length].
        grid: Video grid metadata consumed by encoder-selection preparation.
        embeds: Full multimodal embeddings, shaped [1, sequence_length, width].
        positions: Multiaxis rotary positions aligned to the original sequence;
            an optional leading fourth axis is removed before selection.
        visual_mask: Original-sequence visual slots used to align DeepStack data.
        deepstack: Optional early-layer visual residuals from the native model.
        config: Resolved runtime options, including summary mode and prior path.

    The default fixed mode reads YAML-derived boundaries and fits X to a target
    while keeping Y/Z fixed. The solver produces a layer-length
    plan that must agree exactly with the realized decoder execution.

    Returns:
        BaseModelOutputWithPast containing only the normalized final answer
        position. The native thinker applies lm_head; no decode KV cache is kept.
    """

    fixed_budget = fixed_budget_enabled()
    if not fixed_budget:
        raise ValueError("ReLay requires fixed budget mode")

    # Opt-in diagnostic only: synchronization changes latency; never mix these
    # measurements with the dashboard's ordinary performance runs.
    prep_profile = os.environ.get("OMNI_QWEN3_PRE_LLM_PROFILE") == "1"
    prep_times = {}

    def prep_mark(label):
        """Record one synchronized preparation interval only when diagnostics run."""
        nonlocal prep_started
        if not prep_profile:
            return
        if embeds.is_cuda:
            torch.cuda.synchronize(embeds.device)
        now = time.perf_counter()
        prep_times[label] = now - prep_started
        prep_started = now

    if prep_profile and embeds.is_cuda:
        torch.cuda.synchronize(embeds.device)
    prep_started = time.perf_counter() if prep_profile else 0.0

    if positions.shape[0] == 4:
        positions = positions[1:]
    full = embeds.clone()
    # Global modality labels: 0=text (including special tokens), 1=audio, 2=video.
    # The full ordering stays fixed even while active/hidden are compacted.
    kinds = torch.zeros(ids.shape[1], dtype=torch.long, device=ids.device)
    kinds[ids[0] == thinker.config.audio_token_id] = 1
    kinds[ids[0] == thinker.config.video_token_id] = 2
    metadata_fast = os.environ.get("OMNI_30B_PERF_PREP_FAST") == "1"
    metadata = selection_metadata(kinds) if metadata_fast else None
    original = (
        list(metadata.counts[1:])
        if metadata is not None
        else [int((kinds == m).sum()) for m in (1, 2)]
    )
    if min(original) <= 0:
        raise ValueError("Aligned Audio and Video required")
    text = metadata.counts[0] if metadata is not None else int((kinds == 0).sum())
    # The same immutable input is checked against multiple frozen references.
    # Hash its bytes once; retain every reference/hash equality check.
    input_ids_sha256 = (
        hashlib.sha256(ids.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        if metadata_fast
        else None
    )
    origin = positions[0, 0, kinds != 0].min()
    prep_mark("input_clone_and_modality_setup")
    vm, am = prepare_encoder_selection(
        thinker,
        ids,
        grid,
        audio_tokens_per_second=13,
        position_ids=positions,
        video_time_windows=False,
        metadata=metadata,
        time_origin=origin,
    )
    prep_mark("attention_order_masks_and_validation")
    # Reference-mask counts provide initial A/V allocation weights. They do not
    # impose X/Y/Z totals; those are resolved independently by the budget policy.
    if metadata is not None:
        selected = vm & am
        weights = (
            torch.stack([(selected & metadata.masks[m]).sum() for m in (1, 2)])
            .cpu()
            .tolist()
        )
    else:
        weights = [int(((vm & am) & (kinds == m)).sum()) for m in (1, 2)]
    orders = decoder._early_windivprune_order
    summary_mode = config.get("summary_mode", "video")
    if summary_mode not in ("video", "none"):
        raise ValueError("summary_mode must be video or none")
    if metadata is not None:
        # Preserve the original scalar value while avoiding repeated CUDA .item().
        summary_origin = float(origin)
    else:
        summary_origin = origin
    if summary_mode == "video":
        # The early input contains selected raw video plus summary anchors.
        # Deferred video members remain recoverable from the summary metadata,
        # making the post-restoration candidate capacity larger than early input.
        initial_kwargs = {}
        active, audio, summary = build_initial_inputs(
            full,
            kinds,
            positions,
            orders,
            summary_origin,
            float(thinker.config.position_id_per_seconds),
            metadata=metadata,
            **initial_kwargs,
        )
        candidates = len(audio) + len(summary["video"]) + len(summary["raw_video"])
    else:
        # Same initial A80/V35 count; every token is Raw and processed from L1.
        audio = orders[1][: round(0.8 * original[0])].sort().values
        video = orders[2][: round(0.35 * original[1])].sort().values
        active = (
            torch.cat(((kinds == 0).nonzero(as_tuple=True)[0], audio, video))
            .sort()
            .values
        )
        summary = None
        candidates = len(audio) + len(video)
    r, s1, s2 = (
        int(config.get(k, v))
        for k, v in (("restore_before", 5), ("first_drop", 22), ("second_drop", 34))
    )
    if fixed_budget:
        r, s1, s2, _ = json.loads(os.environ["RELAY_FIXED_BUDGET"])["boundaries"]
    # Native visual injections must finish before replacing summary anchors
    # with restored member states, otherwise residual alignment would change.
    if deepstack is not None and len(deepstack) >= r:
        raise ValueError("Restore boundary must follow all DeepStack injections")
    prep_mark("initial_selection_summary_and_metadata")
    fixed_stage_av = None
    dynamic_layers = (s1, s2)
    if fixed_budget:
        # Preferred path: load the current document's target, hold Y/Z fixed,
        # and fit X. No historical execution-plan lookup is required.

        audit = fixed_schedule(
            decoder.config, text, original, len(active) - text, candidates
        )
    remove_before = audit.get("remove_av_before", 40)
    stages = dict(audit["stage_counts"])
    # The solver returns joint AV counts keyed by the layer where they apply.
    # hidden is gathered in the same order as active to preserve global identity.
    hidden = full[:, active]
    cached = None
    events = []
    observed_lengths = []
    selection_trace = []
    selector_flops = 0
    layer_inputs = _LayerInputCache(
        decoder,
        positions,
        kinds,
        enabled=os.environ.get("OMNI_QWEN3_REUSE_LAYER_INPUTS", "1") != "0",
    )
    observer_layers = frozenset(n - 1 for n in dynamic_layers)
    # Each reduction uses statistics from its immediately preceding layer,
    # avoiding an extra attention pass at the reduction boundary itself.
    prep_mark("reference_budget_solver_and_initial_gather")
    if prep_profile:
        audit["pre_llm_profile_sec"] = prep_times
        audit["pre_llm_profile_scope"] = (
            "synchronized wall; runtime entry to initial gather; excludes decoder; diagnostic overhead included"
        )
    for number, layer in enumerate(decoder.layers, 1):
        if number == r:
            # Restore deferred video BEFORE this layer consumes its inputs.
            # searchsorted is valid because active remains globally sorted.
            if summary is not None:
                local = torch.searchsorted(active, summary["anchors"])
                # Transfer each Summary's total delta to its deferred members.
                with torch.no_grad():
                    recovered = summary["original"] + (
                        hidden[:, local] - summary["entry"]
                    )[:, summary["owner"]]
                raw = (
                    (kinds[active] != 2) | torch.isin(active, summary["raw_video"])
                ).nonzero(as_tuple=True)[0]
                merged = torch.cat((active[raw], summary["video"]))
                order = merged.argsort()
                hidden = torch.cat((hidden[:, raw], recovered), dim=1)[:, order]
                active = merged[order]
            # Rank all restored candidates with All-Text query attention,
            # allocate the joint X budget between modalities, and preserve
            # every text token. Stable sorting makes score ties repeatable.
            selection_kinds = kinds[active]
            modality_indices = tuple(
                (selection_kinds == m).nonzero(as_tuple=True)[0] for m in (0, 1, 2)
            )
            capacities = [local.numel() for local in modality_indices[1:]]
            normalized = layer.input_layernorm(hidden)
            q, k = projected_selection_qk(
                layer.self_attn,
                normalized,
                decoder.rotary_emb(hidden, positions[:, :, active]),
            )
            selection_work = {}
            text_scores = text_selection_scores(
                q, k, selection_kinds, work_audit=selection_work
            )
            audit["initial_selection_work"] = selection_work
            selection_work["projected_query_rows"] = hidden.shape[1]
            n = hidden.shape[1]
            d = decoder.config.hidden_size
            qw = decoder.config.num_attention_heads * decoder.config.head_dim
            kv = decoder.config.num_key_value_heads * decoder.config.head_dim
            selector_flops += (
                selection_work["projected_query_rows"] * d * qw
                + n * d * kv
                + 2 * n * selection_work["query_rows"] * qw
            )
            quotas = allocate(
                stages[number],
                weights,
                capacities,
            )
            audio_scale = float(
                os.environ.get("OMNI_QWEN3_BASELINE_AUDIO_SCALE", "1")
            )
            if audio_scale != 1.0:

                quotas = shift_audio_baseline(quotas, capacities, audio_scale)
            if fixed_stage_av is not None:
                # Frozen downstream quotas are lower bounds on the initial
                # A/V split; allocate only the remaining X capacity freely.
                minima = fixed_stage_av[0]
                if (
                    any(n > c for n, c in zip(minima, capacities))
                    or sum(minima) > stages[number]
                ):
                    raise ValueError("L5 cannot supply fixed downstream A/V quotas")
                extra = allocate(
                    stages[number] - sum(minima),
                    weights,
                    [c - n for c, n in zip(capacities, minima)],
                )
                quotas = [n + e for n, e in zip(minima, extra)]
                audit["initial_x_modality_counts"] = quotas
            parts = [modality_indices[0]]
            for m, count in zip((1, 2), quotas):
                local = modality_indices[m]
                parts.append(
                    local[
                        text_scores[local].argsort(descending=True, stable=True)[
                            :count
                        ]
                    ]
                )
            keep = torch.cat(parts).sort().values
            hidden, active = hidden[:, keep], active[keep]
        elif number in dynamic_layers:
            # Attention statistics are meaningful only for the exact token IDs
            # observed in the preceding layer; stale layouts are rejected.
            if (
                cached is None
                or cached[0] != number - 1
                or not torch.equal(cached[1], active)
            ):
                raise ValueError(
                    "Previous-layer attention statistics/token IDs mismatch"
                )
            keep, _, _, event, _ = select(
                None,
                hidden,
                positions[:, :, active],
                kinds[active],
                None,
                number,
                original,
                weights,
                stages[number],
                config["prior_path"],
                stored=cached[2:],
                prior_layer=None,
                fixed_quotas=(
                    fixed_stage_av[dynamic_layers.index(number)]
                    if fixed_stage_av is not None
                    else None
                ),
                baseline_audio_scale=float(
                    os.environ.get("OMNI_QWEN3_BASELINE_AUDIO_SCALE", "1")
                ),
                reuse_modality=True,
            )
            events.append(event)
            hidden, active = hidden[:, keep], active[keep]
        elif number == remove_before:
            # AV removal happens before the removal layer, leaving text-only
            # computation for this layer and the remaining decoder tail.
            keep = (kinds[active] == 0).nonzero(as_tuple=True)[0]
            hidden, active = hidden[:, keep], active[keep]
        if os.environ.get("OMNI_RESELECT_CAPTURE_IDS") == "1" and number in (
            r,
            *dynamic_layers,
            remove_before,
        ):
            selection_trace.append(dict(layer=number, ids=active.detach().clone()))
        (
            pos,
            rotary,
            audio_mask,
            video_mask,
            cache_position,
            causal_mask,
            local_kinds,
        ) = layer_inputs.get(hidden, active)
        decoder.relay_audio_token_mask = audio_mask
        decoder.relay_video_token_mask = video_mask
        observed_lengths.append(hidden.shape[1])
        observer = number in observer_layers
        native_attention = layer.self_attn.forward
        captured = {}
        if observer:
            # Temporarily replace attention only on layers whose statistics
            # feed a later reduction. Other layers keep their native forward.

            def attention(
                self, hidden_states, position_embeddings, attention_mask=None, **kwargs
            ):
                q, k, v = projected_attention(self, hidden_states, position_embeddings)
                out, stats, counts = attention_and_scores(
                    q, k, v, local_kinds, sources=(0, 1, 2)
                )
                captured.update(stats=stats, counts=counts)
                out = (
                    out.transpose(1, 2)
                    .reshape(*hidden_states.shape[:-1], -1)
                    .contiguous()
                )
                return self.o_proj(out), None

            layer.self_attn.forward = types.MethodType(attention, layer.self_attn)
        try:
            hidden = layer(
                hidden,
                position_embeddings=rotary,
                attention_mask=causal_mask,
                position_ids=pos[0],
                past_key_values=None,
                cache_position=cache_position,
            )
        finally:
            # Never leave a patched attention method installed after a failure.
            layer.self_attn.forward = native_attention
        if deepstack is not None and number <= len(deepstack):
            # Align native DeepStack residuals to raw and Summary tokens.
            delta = torch.zeros_like(embeds)
            mask = visual_mask[..., 0] if visual_mask.ndim == 3 else visual_mask
            delta[mask] = deepstack[number - 1].to(delta)
            if summary is not None:
                summed = torch.zeros_like(summary["entry"][0], dtype=torch.float32)
                summed.index_add_(
                    0, summary["owner"], delta[0, summary["video"]].float()
                )
                summed /= torch.bincount(summary["owner"], minlength=len(summed))[
                    :, None
                ]
                delta[:, summary["anchors"]] = summed.to(delta.dtype)[None]
            hidden = hidden + delta[:, active]
        if observer:
            # Clone active so the stored statistics carry an immutable layout
            # witness rather than relying on the next iteration's local state.
            cached = (number, active.clone(), captured["stats"], captured["counts"])
    if observed_lengths != audit["layer_input_lengths"]:
        # A cost match is invalid if runtime selection realizes another schedule.
        raise ValueError("Realized decoder lengths differ from solved budget")
    if os.environ.get("OMNI_QWEN3_AUDIO_PHYSICAL_2S") == "1":

        if (
            PreLLMConfig().audio_window_seconds != 2
            or thinker.audio_tower.sec_in_audio_window != 2
        ):
            raise ValueError(
                "Requested physical 2-second audio windows were not applied"
            )
        audit.update(
            audio_window_seconds=2,
            audio_window_basis="physical_mrope_time",
            audio_tokens_per_second_fallback=13,
            audio_window_revision="physical_timestamp_2s_v1",
        )
    audit.update(
        # Keep measured layout/caching facts separate from predicted costs.
        # selector_flops reports explicit restoration-boundary scoring work;
        # whether it belongs to the fitting target depends on cost_definition.
        layer_input_reuse_enabled=layer_inputs.enabled,
        layer_input_builds=layer_inputs.builds,
        layer_input_cache_hits=layer_inputs.hits,
        baseline_audio_scale=float(
            os.environ.get("OMNI_QWEN3_BASELINE_AUDIO_SCALE", "1")
        ),
        adaptive_events=events,
        selector_tflops=selector_flops / 1e12,
        original_audio_tokens=original[0],
        original_video_tokens=original[1],
        initial_av_tokens=sum(n - text for n in audit["layer_input_lengths"][: r - 1])
        // (r - 1),
        restore_before=r if summary is not None else None,
        first_reselection_before=r,
        summary_mode=summary_mode,
        first_drop=s1,
        second_drop=s2,
        llm_prefill_layer_input_lengths=observed_lengths,
        av_layer_average_retention=audit["realized_av_retention"],
    )
    if hasattr(thinker, "_qwen3_rope_evidence"):
        audit["rope_index_optimization"] = thinker._qwen3_rope_evidence
    thinker.runtime_method_stats = dict(method="omni_llm", model="30b", **audit)
    decoder._relay_budget_audit = audit
    if os.environ.get("OMNI_RESELECT_CAPTURE_IDS") == "1":
        decoder._reselection_capture = selection_trace
    # Native thinker applies its lm_head; keep only the answer position (MAD=1).
    return BaseModelOutputWithPast(
        last_hidden_state=decoder.norm(hidden[:, -1:]), past_key_values=None
    )
