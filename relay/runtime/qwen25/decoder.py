"""Standard ReLay decoder for Qwen2.5-Omni-7B R25, R15 and R10.

All three profiles share this pipeline. YAML provides the initial A/V fractions
and layer boundaries; the document budget determines the stage token counts.
"""

import os

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPast

from models.backbones.qwen_attention import apply_multimodal_rotary_pos_emb, repeat_kv
from relay.compression.adaptive_av_prior import select as adaptive_select
from relay.optimizations.runtime_optimizations import attention_and_scores
from relay.budget.fixed import dense_schedule as fixed_schedule
from relay.budget.fixed import enabled as fixed_enabled
from relay.compression.modality_reselection_optimized import (
    scores as optimized_scores,
)
from relay.compression.pre_llm import build_initial_inputs


def fractions(layer, stages):
    """Return the audio/video retention fractions active at a 1-based layer.

    Each stage is (start_layer, audio_fraction, video_fraction), ordered by
    start layer. Fractions use the original full-input modality counts as
    denominators, rather than the number of tokens surviving the last stage.
    Searching backward selects the latest stage that has already started.
    """
    return next(((a, v) for start, a, v in reversed(stages) if layer >= start))


def top_modality_ids(
    scores, kinds, original_counts, layer, stages, skip_unchanged=False
):
    """Return sorted local indices for Text and the stage's A/V quotas.

    ``scores`` and ``kinds`` describe the current compact sequence. All Text
    tokens survive; audio and video are ranked independently. Stable sorting
    preserves sequence order when scores tie. The final sort restores causal
    sequence order across modalities after their selected indices are merged.
    """
    parts = [(kinds == 0).nonzero(as_tuple=True)[0]]
    for mod, fraction in zip((1, 2), fractions(layer, stages)):
        ids = (kinds == mod).nonzero(as_tuple=True)[0]
        # Use the same rounding rule as the schedule's integer token budget.
        count = round(original_counts[mod] * fraction)
        if count > len(ids):
            raise ValueError("Cannot restore deleted modality tokens")
        # Avoid reading scores when every token of this modality survives.
        parts.append(
            ids
            if skip_unchanged and count == len(ids)
            else ids[torch.argsort(scores[ids], descending=True, stable=True)[:count]]
        )
    return torch.cat(parts).sort().values


@torch.no_grad()
def run(decoder, thinker, hidden, positions, return_dict):
    """Execute the shared R25/R15/R10 prefill pipeline without a KV cache.

    ``hidden`` is [batch, current_tokens, hidden_size]; ``positions`` carries
    the corresponding multimodal rotary positions. The caller also supplies
    full-input states and selection metadata through decoder attributes.

    ``active_token_ids`` always refers to positions in the original processor
    sequence. In contrast, ``local`` indexes the current compact hidden tensor.
    Keeping these coordinate systems separate allows restoration and pruning
    to preserve token identity, causal order and original rotary positions.

    The pipeline builds initial A/V inputs, propagates video summary updates,
    restores deferred video at L5, applies the document's X/Y/Z token budgets,
    then removes A/V before the configured layer. Text survives every stage.
    The return value follows the caller's tuple/ModelOutput convention.
    """

    # This marker means the caller prepared ReLay's full-input states and
    # selection context. It does not identify a model ratio or a budget value.
    if not getattr(decoder, "_omni_llm_owned_pre_llm", False):
        raise ValueError("ReLay requires the owned pre-LLM pipeline")
    # Consume the caller's full sequence and baseline selection. Verify both
    # hidden states and positions before rebuilding the initial compact input.
    full_hidden_states, input_ids, full_position_ids = decoder._early_full
    initial_token_ids = decoder._early_baseline_indices
    ranked_token_ids_by_modality = decoder._early_windivprune_order
    if not torch.equal(
        full_hidden_states[:, initial_token_ids], hidden
    ) or not torch.equal(full_position_ids[:, :, initial_token_ids], positions):
        raise ValueError("Initial baseline hidden/position mismatch")
    # Remove temporary decoder references after taking local ownership, so
    # the decoder does not retain these full-size buffers after this prefill.
    del (
        decoder._early_full,
        decoder._early_baseline_indices,
        decoder._early_windivprune_order,
    )
    # Modality codes are shared by selection, attention statistics and masks:
    # 0 = Text (including non-A/V special tokens), 1 = Audio, 2 = Video.
    token_modalities = torch.zeros(
        input_ids.shape[1], device=input_ids.device, dtype=torch.long
    )
    token_modalities[input_ids[0] == thinker.config.audio_token_id] = 1
    token_modalities[input_ids[0] == thinker.config.video_token_id] = 2
    text_token_ids = (token_modalities == 0).nonzero(as_tuple=True)[0]
    original_counts = {m: int((token_modalities == m).sum()) for m in (1, 2)}
    # The profile resolver exports the YAML removal boundary to this variable.
    # At this 1-based layer, only Text enters the decoder block.
    av_remove_before = int(os.environ["OMNI_V3_REMOVE_AV_BEFORE"])
    context = getattr(decoder, "_omni_llm_prefill_context", None)
    if context is None:
        raise ValueError("Missing pre-LLM input context")
    # Select the initial audio pool, raw video tokens and video summary anchors.
    # Deferred video states stay in early_video_state for restoration at L5.
    # The context supplies the model/input metadata needed by the selector.
    active_token_ids, audio_pool, early_video_state = build_initial_inputs(
        full_hidden_states,
        token_modalities,
        full_position_ids,
        ranked_token_ids_by_modality,
        decoder.experiment_time_origin,
        float(thinker.config.position_id_per_seconds),
        selection_context=(thinker, *context),
    )
    decoder._pre_llm_pipeline_audit = dict(
        revision="selection_then_summary_v3",
        selector="attention_topk",
        summary_builds=1,
        legacy_summary_built=False,
    )
    if len(decoder.layers) != 28 or early_video_state is None:
        raise ValueError(
            "Qwen2.5-7B requires 28 decoder layers and video summary state"
        )
    # The profile resolver accepts only R25/R15/R10. Its document budget
    # supplies the stage fractions; this decoder has no experimental modes.

    # Pass original counts, initial execution counts, restoration capacities
    # and baseline A/V weights to the budget planner. In fixed mode, YAML fixes
    # Y/Z via B2/B3 and the planner solves X against the document target TFLOPs.
    # The returned audit predicts layer lengths and extra reselection cost.
    initial_modality_weights = [
        int((token_modalities[initial_token_ids] == m).sum()) for m in (1, 2)
    ]
    schedule_args = (
        thinker.config.text_config,
        len(text_token_ids),
        [original_counts[m] for m in (1, 2)],
        [int((token_modalities[active_token_ids] == m).sum()) for m in (1, 2)],
        [
            len(audio_pool),
            len(early_video_state["video"]) + len(early_video_state["raw_video"]),
        ],
        initial_modality_weights,
        thinker.lm_head.out_features,
    )
    if fixed_enabled():
        stages, matched_budget_audit = fixed_schedule(*schedule_args)
    else:
        raise ValueError("ReLay requires fixed budget mode")
    # Gather once into execution order. Deferred states remain available via
    # early_video_state; the full-input tensors can now be released locally.
    hidden = full_hidden_states[:, active_token_ids]
    positions = full_position_ids[:, :, active_token_ids]
    del full_hidden_states, full_position_ids, input_ids
    # Reset per-document accounting. Selection FLOPs are recorded separately
    # from decoder-layer FLOPs to avoid charging reused attention twice.
    decoder._omni_fullkv_extra_flops = 0
    decoder._omni_head_audio_saved_flops = 0
    decoder._omni_reselection_flop_events = []
    records = []
    selection_trace = []
    first_prune = int(os.environ["OMNI_BOUNDARY_START_LAYER"])
    # The standard 7B pipeline refreshes selection after the first pruning
    # boundary and reallocates again at L21; these are runtime schedule rules.
    boundary_refresh = max(18, first_prune + 1)
    attention_cache = {}
    # Restore deferred video at L5; select X/Y/Z according to the document plan.
    for layer_number, layer in enumerate(decoder.layers, 1):
        if early_video_state is not None and layer_number == 5:
            summary_local = torch.searchsorted(
                active_token_ids, early_video_state["anchors"]
            )
            # Despite its name, "original" now includes the summary deltas
            # propagated after L1-L4 by the per-layer updates below.
            recovered = early_video_state["original"]
            # Drop summary anchors, retain Text/Audio and raw Video, then merge
            # in deferred Video. Apply one permutation to IDs, states and RoPE
            # positions so all three remain aligned in original sequence order.
            raw_local = (
                (token_modalities[active_token_ids] != 2)
                | torch.isin(active_token_ids, early_video_state["raw_video"])
            ).nonzero(as_tuple=True)[0]
            combined_ids = torch.cat(
                [active_token_ids[raw_local], early_video_state["video"]]
            )
            sorting = torch.argsort(combined_ids)
            hidden = torch.cat([hidden[:, raw_local], recovered], dim=1)[:, sorting]
            positions = torch.cat(
                [positions[:, :, raw_local], early_video_state["positions"]], dim=2
            )[:, :, sorting]
            active_token_ids = combined_ids[sorting]
        # Selection happens before the block consumes its input. Intermediate
        # layers keep the existing compact sequence and reuse its RoPE tensors.
        boundaries = tuple((l for l, a, v in stages if 5 <= l < av_remove_before))
        if layer_number in boundaries:
            query_counts = None
            reused_attention = False
            adaptive_boundary = layer_number in (first_prune, 21)
            adaptive_local = None
            if adaptive_boundary:

                # Preserve the joint A/V budget while letting the calibrated
                # prior choose the token count for each modality.
                total = sum(
                    (
                        round(original_counts[m] * f)
                        for m, f in zip((1, 2), fractions(layer_number, stages))
                    )
                )
                # Reuse only the immediately preceding layer's statistics for
                # exactly the same token IDs; stale scores would rank wrong keys.
                if attention_cache.get("layer") != layer_number - 1 or not torch.equal(
                    attention_cache["ids"], active_token_ids
                ):
                    raise ValueError("Missing or stale adaptive attention statistics")
                stored = (attention_cache["stats"], attention_cache["counts"])
                adaptive_local, cost, query_counts, _, quotas = adaptive_select(
                    layer,
                    hidden,
                    positions,
                    token_modalities[active_token_ids],
                    decoder.rotary_emb,
                    layer_number,
                    original_counts,
                    initial_modality_weights,
                    total,
                    os.environ["OMNI_ADAPTIVE_AV_PRIOR_PATH"],
                    measure_only=False,
                    sample_cross=False,
                    stored=stored,
                    current_text=False,
                )
                # Reused QK statistics add no new projection/attention FLOPs.
                # Report zero newly evaluated queries for this selection event.
                if cost == 0:
                    reused_attention = True
                    query_counts = {0: 0, 1: 0, 2: 0}
                # Carry the new modality split into the same-budget refresh.
                # Store fractions relative to original counts for later stages.
                changed = (
                    (first_prune, boundary_refresh)
                    if layer_number == first_prune
                    else (21,)
                )
                stages = tuple(
                    (
                        (
                            (
                                l,
                                quotas[0] / max(1, original_counts[1]),
                                quotas[1] / max(1, original_counts[2]),
                            )
                            if l in changed
                            else (l, a, v)
                        )
                        for l, a, v in stages
                    )
                )
                scores = None
            else:

                # At restoration/refresh boundaries, score current A/V keys
                # using Text queries. Only shrinking modalities require ranking.
                current = {1: records[-1]["audio"], 2: records[-1]["video"]}
                targets = tuple(
                    (
                        m
                        for m, f in zip((1, 2), fractions(layer_number, stages))
                        if round(original_counts[m] * f) < current[m]
                    )
                )
                scores, cost, query_counts = optimized_scores(
                    layer,
                    hidden,
                    positions,
                    token_modalities[active_token_ids],
                    decoder.rotary_emb,
                    targets,
                    cross=False,
                    text_weight=0.8,
                    audio_cross=False,
                )
            local = (
                adaptive_local
                if adaptive_boundary
                else top_modality_ids(
                    scores,
                    token_modalities[active_token_ids],
                    original_counts,
                    layer_number,
                    stages,
                    skip_unchanged=True,
                )
            )
            # Save the selection's query counts, source layer and arithmetic
            # cost for output reporting and the final budget consistency check.
            decoder._omni_reselection_flop_events.append(
                dict(
                    layer=layer_number,
                    reused_attention=reused_attention,
                    score_source_layer=(
                        layer_number - 1 if reused_attention else layer_number
                    ),
                    query_mode=(
                        "avskills946_prior_consensus_all_text_selection"
                        if adaptive_boundary
                        else "all_text_mean_over_queries_and_heads"
                    ),
                    optimized=True,
                    query_tokens=(
                        sum(query_counts.values())
                        if query_counts is not None
                        else int((token_modalities[active_token_ids] == 0).sum())
                    ),
                    text_query_tokens=(
                        query_counts.get(0, 0)
                        if reused_attention
                        else len(text_token_ids)
                    ),
                    audio_query_tokens=(
                        query_counts.get(1, 0) if query_counts is not None else 0
                    ),
                    video_query_tokens=(
                        query_counts.get(2, 0) if query_counts is not None else 0
                    ),
                    keys="current A/V/Text",
                    candidate_tokens=len(active_token_ids),
                    total=cost,
                )
            )
            selected_token_ids = active_token_ids[local]
            if os.environ.get("OMNI_RESELECT_CAPTURE_IDS") == "1":
                selection_trace.append(
                    dict(layer=layer_number, ids=selected_token_ids.detach().clone())
                )
        elif layer_number == av_remove_before:
            selected_token_ids = active_token_ids[
                token_modalities[active_token_ids] == 0
            ]
        else:
            selected_token_ids = active_token_ids
        # Object identity marks the no-selection path. Otherwise, map global
        # IDs back to current local rows and reject any accidental resurrection
        # of pruned tokens. Rebuild masks and RoPE only when gathering is needed.
        unchanged = selected_token_ids is active_token_ids and bool(records)
        if not unchanged:
            local = torch.searchsorted(active_token_ids, selected_token_ids)
            if bool((local >= len(active_token_ids)).any()) or not torch.equal(
                active_token_ids[local], selected_token_ids
            ):
                raise ValueError("Schedule attempted to restore removed tokens")
            hidden = hidden[:, local]
            positions = positions[:, :, local]
            active_token_ids = selected_token_ids
            local_kinds = token_modalities[active_token_ids]
            decoder.relay_audio_token_mask = local_kinds == 1
            decoder.relay_video_token_mask = local_kinds == 2
            decoder.omni_llm_text_token_mask = local_kinds == 0
            rotary_position_embeddings = decoder.rotary_emb(hidden, positions)
            a = int((local_kinds == 1).sum())
            v = int((local_kinds == 2).sum())
        # Temporarily replace attention for this block only. Observer layers
        # expose statistics for the next pruning boundary; other layers use SDPA.
        original = layer.self_attn.forward

        def attention(
            hidden_states, position_embeddings=None, *, attn=layer.self_attn, **kwargs
        ):
            # Project the same compact sequence into Q/K/V, preserve original
            # multimodal positions, then expand grouped KV heads for attention.
            b, n, _ = hidden_states.shape
            d = attn.head_dim
            q = attn.q_proj(hidden_states).view(b, n, -1, d).transpose(1, 2)
            k = attn.k_proj(hidden_states).view(b, n, -1, d).transpose(1, 2)
            v = attn.v_proj(hidden_states).view(b, n, -1, d).transpose(1, 2)
            q, k = apply_multimodal_rotary_pos_emb(
                q, k, *position_embeddings, attn.rope_scaling["mrope_section"]
            )
            # Collect Text/Audio/Video statistics during the normal attention
            # pass immediately before the two adaptive selection boundaries.
            if layer_number in (first_prune - 1, 20):

                out, stats, counts = attention_and_scores(
                    q,
                    repeat_kv(k, attn.num_key_value_groups),
                    repeat_kv(v, attn.num_key_value_groups),
                    local_kinds,
                    sources=(0, 1, 2),
                )
                attention_cache.update(
                    layer=layer_number,
                    ids=active_token_ids.clone(),
                    stats=stats,
                    counts=counts,
                )
            else:
                out = F.scaled_dot_product_attention(
                    q,
                    repeat_kv(k, attn.num_key_value_groups),
                    repeat_kv(v, attn.num_key_value_groups),
                    is_causal=True,
                    dropout_p=0.0,
                )
            return (attn.o_proj(out.transpose(1, 2).reshape(b, n, -1)), None, None)

        layer.self_attn.forward = attention
        try:
            hidden = layer(
                hidden,
                attention_mask=None,
                position_ids=positions,
                past_key_value=None,
                output_attentions=False,
                use_cache=False,
                cache_position=torch.arange(hidden.shape[1], device=hidden.device),
                position_embeddings=rotary_position_embeddings,
            )[0]
        finally:
            # Restore the model even if block execution raises an exception.
            layer.self_attn.forward = original
        # Transfer each anchor's latest hidden-state delta to its deferred
        # members. These updated member states are restored before L5.
        if layer_number <= 4:

            summary_local = torch.searchsorted(
                active_token_ids, early_video_state["anchors"]
            )
            if early_video_state["entry"].shape[1] != 0:
                current = hidden[:, summary_local]
                previous = early_video_state.get("previous", early_video_state["entry"])
                early_video_state["original"] = early_video_state["original"] + (
                    current - previous
                )[:, early_video_state["owner"]]
                early_video_state["previous"] = current.clone()
                early_video_state["updates"] = early_video_state.get("updates", 0) + 1
        # Count executed tokens, separating early raw Video from summary
        # anchors. Their sum is the actual Video sequence length seen by Q/K/V.
        records.append(
            dict(
                layer=layer_number,
                audio=a,
                video=len(early_video_state["raw_video"]) if layer_number <= 4 else v,
                text=len(text_token_ids),
                audio_summary=0,
                video_summary=(
                    len(early_video_state["anchors"]) if layer_number <= 4 else 0
                ),
                av_count=a + v,
                kv_tokens=len(active_token_ids),
                qkv_same_ids=True,
            )
        )
    # Verify physical layer input lengths and extra selection TFLOPs against
    # the planner. A mismatch is an error, not a silently accepted budget drift.
    realized = [
        r["audio"] + r["video"] + r["audio_summary"] + r["video_summary"] + r["text"]
        for r in records
    ]
    if realized != matched_budget_audit["layer_input_lengths"]:
        raise ValueError("Matched-budget realized layer counts differ from prediction")
    realized_scoring = (
        sum((e["total"] for e in decoder._omni_reselection_flop_events))
        / 1000000000000.0
    )
    if (
        abs(realized_scoring - matched_budget_audit["predicted_reselection_tflops"])
        > 1e-09
    ):
        raise ValueError(
            "Matched-budget reselection accounting differs from prediction"
        )
    if os.environ.get("OMNI_RESELECT_CAPTURE_IDS") == "1":
        decoder._reselection_capture = selection_trace
    # A/V have been removed at their boundary; normalize the surviving Text
    # states and preserve the output type expected by the model wrapper.
    out = decoder.norm(hidden)
    return (
        (out,)
        if return_dict is False
        else BaseModelOutputWithPast(last_hidden_state=out)
    )
