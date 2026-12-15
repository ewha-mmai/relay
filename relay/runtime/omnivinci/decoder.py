"""Native OmniVinci decoder execution, attention and token-selection helpers."""

from functools import lru_cache
from pathlib import Path
import json
import os

import torch
import torch.nn.functional as F

from relay.compression.pre_llm_token_ranking import merge_window_orders
from relay.core import canonical_method
from relay.budget.fixed import enabled as fixed_budget_enabled
from relay.budget.fixed import dense_schedule as fixed_schedule
from relay.optimizations.runtime_optimizations import (
    attention_and_scores,
    text_selection_scores,
)
from relay.compression.token_allocation import allocate
from relay.compression.adaptive_av_prior import consensus_quota
from relay.budget.prefill_flops import layer_flops
from relay.compression.pre_llm import build_initial_inputs
from .packed_input import MODEL_ID


def _rotate(x):
    """Rotate each head's feature halves as required by the native RoPE layout."""
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def _qkv(layer, decoder, hidden, ids, *, output_required=True):
    """Project normalized states and apply RoPE at original sequence positions.

    ``hidden`` is [1, current_tokens, hidden_size]; ``ids`` contains the original
    sequence positions of those tokens. The native path processes one document
    at a time. Returned tensors use [1, query_heads, current_tokens, head_dim].

    With ``output_required=False``, skip V projection for selection-only calls.
    Normal attention requests V as well. Grouped KV heads are expanded to match
    the number of query heads before returning.
    """
    attn = layer.self_attn
    cfg = decoder.config
    heads, kv = cfg.num_attention_heads, cfg.num_key_value_heads
    d = cfg.hidden_size // heads
    normed = layer.input_layernorm(hidden)
    q = attn.q_proj(normed).view(1, -1, heads, d).transpose(1, 2)
    k = attn.k_proj(normed).view(1, -1, kv, d).transpose(1, 2)
    v = (
        attn.v_proj(normed).view(1, -1, kv, d).transpose(1, 2)
        if output_required
        else None
    )
    # Reuse trigonometric tensors only for the same position-ID tensor,
    # mutation version, dtype and device. Token selection creates new IDs and
    # therefore invalidates this cache even if the sequence length is unchanged.
    cache = getattr(decoder, "_omnivinci_rope_fast_cache", None)
    # Inference tensors have no version counter; ordinary tensors expose one
    # so in-place changes to positions invalidate an otherwise identical object.
    version = None if ids.is_inference() else ids._version
    if (
        cache is not None
        and cache.get("ids") is ids
        and cache.get("version") == version
        and cache.get("dtype") == hidden.dtype
        and cache.get("device") == hidden.device
    ):
        cos, sin = cache["cos"], cache["sin"]
    else:
        cos, sin = decoder.rotary_emb(hidden, ids[None])
        if cache is not None:
            cache.update(
                ids=ids,
                version=version,
                dtype=hidden.dtype,
                device=hidden.device,
                cos=cos,
                sin=sin,
            )
    # Broadcast positional factors over attention heads. Using original IDs
    # preserves positional spacing across tokens removed by earlier pruning.
    cos, sin = cos[:, None], sin[:, None]
    q, k = q * cos + _rotate(q) * sin, k * cos + _rotate(k) * sin
    return (
        q,
        k.repeat_interleave(heads // kv, 1),
        v.repeat_interleave(heads // kv, 1) if output_required else None,
    )


def _select(scores, kinds, quotas):
    """Return current-sequence indices for all Text and the requested A/V token counts.

    Modality codes are 0=Text, 1=Audio and 2=Video. Quotas are integer counts
    for Audio and Video, respectively. Ranking is independent per modality;
    stable sorting resolves equal scores by their existing sequence order.
    """
    parts = [(kinds == 0).nonzero(as_tuple=True)[0]]
    for m, count in zip((1, 2), quotas):
        ids = (kinds == m).nonzero(as_tuple=True)[0]
        if not 0 <= count <= len(ids):
            raise ValueError("Requested quota exceeds surviving candidates")
        parts.append(
            ids[torch.argsort(scores[ids], descending=True, stable=True)[:count]]
        )
    # Restore causal sequence order after concatenating modality selections.
    # These are local rows; the caller maps them back through its active IDs.
    return torch.cat(parts).sort().values


def _shift_audio_baseline(counts, capacities):
    """Apply the profile's audio scale while preserving the joint A/V budget.

    This scale is part of the standard 9B profiles. Reducing the baseline audio
    count increases the Video token budget, subject to surviving candidate capacities.
    The clamp also prevents requesting more Audio than is currently available.
    """
    scale = float(os.environ.get("OMNIVINCI_BASELINE_AUDIO_SCALE", "1"))
    if not 0 < scale <= 1:
        raise ValueError("Baseline audio scale must be in (0,1]")
    total = sum(counts)
    audio = max(total - capacities[1], min(capacities[0], round(counts[0] * scale)))
    return (audio, total - audio)


def _adaptive(stats, kinds, weights, total, prior, number):
    """Reallocate a fixed joint A/V quota using previous-layer attention.

    ``stats`` maps each query modality to per-key attention mass. The caller
    verifies that these statistics came from the immediately preceding layer
    and the same surviving token IDs. ``weights`` supplies the baseline A/V
    allocation, and ``prior`` is the calibrated attention reference.

    Return local selected indices plus an audit event. Reallocation changes
    the A/V split while retaining ``total`` A/V tokens and every Text token.
    """
    # Calibration matrices use Audio/Video/Text order, while token modality
    # codes use Text/Audio/Video. Use this mapping for both matrix axes.
    mapping = (1, 2, 0)
    onehot = torch.stack([(kinds == m).float() for m in mapping], -1)
    # At each causal query position, count the modality shares among visible
    # keys. Averaging by query modality gives a length/order-aware uniform
    # reference against which observed attention enrichment can be measured.
    uniform = (
        onehot.cumsum(0) / torch.arange(1, len(kinds) + 1, device=kinds.device)[:, None]
    )
    # Aggregate per-key mass into a 3x3 query-modality/key-modality matrix.
    matrix = [[float(stats[m][kinds == k].sum()) for k in mapping] for m in mapping]
    u = [uniform[kinds == m].mean(0).tolist() for m in mapping]
    caps = [int((kinds == m).sum()) for m in (1, 2)]
    # Allocate the joint budget with capacity constraints, then apply the
    # profile's baseline audio scale before asking the prior for an adjustment.
    baseline = _shift_audio_baseline(allocate(total, weights, caps), caps)
    p = next(row["matrix_pct"] for row in prior["layers"] if row["layer"] == number)
    # Text and cross-modal evidence determine the conservative adjustment.
    # The quota helper bounds the result by both surviving modality capacities.
    audio, event = consensus_quota(
        total, baseline[0], caps, matrix, u, p, prior["uniform_causal_reference_pct"]
    )
    # Statistics are reused from normal attention, so no second attention
    # projection/pass is charged at this selection boundary. Rank with Text
    # attention (stats[0]) after determining the new modality seat counts.
    event.update(layer=number, source_layer=number - 1, reused_attention=True)
    return _select(stats[0], kinds, (audio, total - audio)), event


def _encoder_orders(sample, physical_windows=False):
    counts = [int((sample.kinds == m).sum()) for m in (1, 2)]
    lo, hi = 0.0, 1.0
    for _ in range(40):
        v = (lo + hi) / 2
        if counts[0] * min(1.0, 2.75 * v) + counts[1] * v < 0.35 * sum(counts):
            lo = v
        else:
            hi = v
    ratios = (min(1.0, 2.75 * (lo + hi) / 2), (lo + hi) / 2)
    orders, weights = {}, []
    for m, ratio in zip((1, 2), ratios):
        ids = (sample.kinds == m).nonzero(as_tuple=True)[0]
        windows = (
            torch.floor(sample.times[ids].double() / 2).long()
            if physical_windows
            else sample.windows[ids]
        )
        blocks = [ids[windows == w] for w in windows.unique(sorted=True)]
        baseline = []
        for block in blocks:
            # Merge native windows by the same proportional-depth policy.
            baseline.append(max(1, round(ratio * len(block))))
        flat = torch.cat(blocks)
        # attention_order also puts the reference-mask prefix first.

        spans = []
        mask = torch.zeros(len(flat), dtype=torch.bool, device=flat.device)
        start = 0
        optimized = (
            os.environ.get("OMNIVINCI_PREFILL_TTFT_FAST") == "1"
            and os.environ.get("OMNIVINCI_RELAY_SELECTION_FAST", "1") != "0"
        )
        if optimized:
            groups = {}
            spans = [None] * len(blocks)
            for index, (block, n) in enumerate(zip(blocks, baseline)):
                groups.setdefault(len(block), []).append((index, block, n, start))
                start += len(block)
            for length, entries in groups.items():
                batch = torch.stack(
                    [sample.encoder_scores[block] for _, block, _, _ in entries]
                )
                ranked_batch = torch.argsort(
                    batch, dim=-1, descending=True, stable=True
                )
                # Keep each window's original quota and position even if
                # irregular native windows of the same length are separated.
                for row, (index, block, n, offset) in enumerate(entries):
                    order = ranked_batch[row]
                    mask[offset + order[:n]] = True
                    spans[index] = (offset, offset + length, order)
        else:
            for block, n in zip(blocks, baseline):
                order = torch.argsort(
                    sample.encoder_scores[block], descending=True, stable=True
                )
                mask[start + order[:n]] = True
                spans.append((start, start + len(block), order))
                start += len(block)
        orders[m] = merge_window_orders(
            spans,
            flat,
            mask,
            validate=not optimized
            or os.environ.get("OMNI_PRE_LLM_VALIDATE_ORDER") == "1",
        )
        weights.append(int(mask.sum()))
    return orders, weights


def _load_native_prior(path, revision):
    data = json.loads(Path(path).read_text())
    if (
        data.get("model") != MODEL_ID
        or data.get("revision") != revision
        or data.get("completed") != 946
        or data.get("random1000_size_ablation")
        or data.get("prior_size_ablation")
        or not data.get("complete")
        or not data.get("full_token")
        or data.get("query_and_key_order") != ["Audio", "Video", "Text"]
    ):
        raise ValueError(
            "Require a completed OmniVinci-native AV-Skills946 prior for this checkpoint"
        )
    if {r["layer"] for r in data["layers"]} != set(range(1, 29)):
        raise ValueError("Prior must cover all 28 OmniVinci layers")
    for matrix in [
        data["uniform_causal_reference_pct"],
        *[r["matrix_pct"] for r in data["layers"]],
    ]:
        t = torch.tensor(matrix)
        if (
            t.shape != (3, 3)
            or not bool(torch.isfinite(t).all())
            or bool((t < 0).any())
        ):
            raise ValueError("Invalid native prior matrix")
    return data


@lru_cache(maxsize=8)
def _cached_native_prior(path, revision, mtime_ns, size):
    return _load_native_prior(path, revision)


def load_native_prior(path, revision):
    if os.environ.get("OMNIVINCI_PREFILL_TTFT_FAST") != "1":
        return _load_native_prior(path, revision)
    path = Path(path).resolve()
    stat = path.stat()
    return _cached_native_prior(str(path), revision, stat.st_mtime_ns, stat.st_size)


@torch.inference_mode()
def run_packed(
    model,
    sample,
    method="baseline",
    prior_path=None,
    profile=False,
    return_logits=False,
    boundary_start=14,
    max_new_tokens=1,
    eos_token_id=None,
    token_callback=None,
):
    """Run native dense Qwen2 layers, preserving original 1-D RoPE positions.

    Fixed mode resolves the configured cost target and preserves original positions.
    """
    # Normalize the public method name before selecting the execution path.

    method = canonical_method(method)
    METHODS = ("baseline", "relay")
    if method not in METHODS:
        raise ValueError("Unsupported OmniVinci method: " + method)
    if max_new_tokens not in (1, 2):
        raise ValueError("Native profiling supports max_new_tokens 1 or 2")
    decode_cache = []
    llm = model.llm
    decoder = llm.model
    fast = os.environ.get("OMNIVINCI_PREFILL_TTFT_FAST") == "1" and method == "relay"
    decoder._omnivinci_rope_fast_cache = {} if fast else None
    cfg = decoder.config
    if (
        cfg.model_type != "qwen2"
        or len(decoder.layers) != 28
        or getattr(cfg, "use_sliding_window", False)
    ):
        raise ValueError(
            "Expected native 28-layer dense Qwen2 OmniVinci decoder without sliding windows"
        )
    if model.training or llm.training:
        raise ValueError("Inference/eval mode required")
    sample.validate(
        cfg.hidden_size, require_encoder_scores=method == "relay"
    )
    prior = (
        load_native_prior(prior_path, sample.revision)
        if method == "relay"
        else None
    )

    fixed_budget = fixed_budget_enabled()
    if fixed_budget:
        # Ignore historical function defaults in the YAML-driven fixed path.
        boundary_start = json.loads(os.environ["RELAY_FIXED_BUDGET"])["boundaries"][1]
    signature = sample.signature()
    remove_before = 23
    original = [int((sample.kinds == m).sum()) for m in (1, 2)]
    text = int((sample.kinds == 0).sum())

    def cost(lengths):
        return (
            sum(
                layer_flops(
                    n,
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                )
                for n in lengths
            )
            + text * cfg.hidden_size * cfg.vocab_size
        )

    full = sample.embeddings.clone()
    active = torch.arange(full.shape[1], device=full.device)
    summary = None
    budget = None
    events = []
    observations = []
    uniform_rows = []
    if method == "relay":
        orders, weights = _encoder_orders(
            sample,
            physical_windows=os.environ.get("OMNIVINCI_OURS_WINDOW_MODE", "physical_2s")
            != "cached",
        )
        # Physical times are only used by the shared Summary grouping, never RoPE.
        time_positions = sample.times[None, None]
        active, audio, summary = build_initial_inputs(
            full, sample.kinds, time_positions, orders, 0.0, 1.0
        )
        candidates = [len(audio), len(summary["video"]) + len(summary["raw_video"])]
        initial = [int((sample.kinds[active] == m).sum()) for m in (1, 2)]
        if fixed_budget:

            _, budget = fixed_schedule(
                cfg,
                text,
                original,
                initial,
                candidates,
                weights,
                cfg.vocab_size,
                question_id=sample.question_id,
            )
            stages = {number: (a, v) for number, a, v in budget["stage_counts"]}
            remove_before = budget["remove_av_before"]
        else:
            raise ValueError("ReLay requires fixed budget mode")

    if (
        method == "relay"
        and os.environ.get("OMNIVINCI_BASELINE_AUDIO_SCALE", "1") != "1"
    ):
        original_stage_counts = budget["stage_counts"]
        stages[5] = _shift_audio_baseline(stages[5], candidates)
        budget.update(
            baseline_audio_scale=float(os.environ["OMNIVINCI_BASELINE_AUDIO_SCALE"]),
            original_stage_counts=original_stage_counts,
            stage_counts=[
                (n, *(stages[5] if n == 5 else (a, v)))
                for n, a, v in original_stage_counts
            ],
            allocation_note="L5 baseline audio scaled by baseline_audio_scale, remainder video; L16/L21 use shifted baseline; total stage budgets unchanged",
        )
    first_drop = (
        boundary_start if method == "relay" else 16
    )
    refresh = max(18, first_drop + 1)
    hidden = full[:, active]
    lengths = []
    cached = None
    for number, layer in enumerate(decoder.layers, 1):
        if (
            method == "relay"
            and number == 5
            and summary is not None
        ):
            anchors = torch.searchsorted(active, summary["anchors"])
            recovered = (
                summary["original"]
                + (hidden[:, anchors] - summary["entry"])[:, summary["owner"]]
            )
            keep = ~torch.isin(active, summary["anchors"])
            ids = torch.cat([active[keep], summary["video"]])
            sort = ids.argsort()
            hidden = torch.cat([hidden[:, keep], recovered], 1)[:, sort]
            active = ids[sort]
        kinds = sample.kinds[active]
        if method == "relay":
            if number >= remove_before:
                local = (
                    (kinds == 0).nonzero(as_tuple=True)[0]
                    if number == remove_before
                    else None
                )
            elif number in (first_drop, 21):
                if (
                    cached is None
                    or cached[0] != number - 1
                    or not torch.equal(cached[1], active)
                ):
                    raise ValueError("Stale previous-layer attention statistics")
                local, event = _adaptive(
                    cached[2], kinds, weights, sum(stages[number]), prior, number
                )
                events.append(event)
                if number == first_drop:
                    stages[refresh] = tuple(
                        int((kinds[local] == m).sum()) for m in (1, 2)
                    )
            elif number in (5, refresh):
                if (
                    fast
                    and os.environ.get("OMNIVINCI_RELAY_SELECTION_FAST", "1") != "0"
                ):
                    q, k, _ = _qkv(
                        layer, decoder, hidden, active, output_required=False
                    )
                    selection_scores = text_selection_scores(q, k, kinds)
                else:
                    q, k, v = _qkv(layer, decoder, hidden, active)
                    _, stats, _ = attention_and_scores(q, k, v, kinds, sources=(0,))
                    selection_scores = stats[0]
                local = _select(selection_scores, kinds, stages[number])
            else:
                local = None
            if local is not None:
                hidden = hidden[:, local]
                active = active[local]
                kinds = sample.kinds[active]
        lengths.append(len(active))
        q, k, v = _qkv(layer, decoder, hidden, active)
        if max_new_tokens == 2:
            decode_cache.append((k, v))
        observe = profile or (
            method == "relay"
            and number < remove_before
            and number in (first_drop - 1, 20)
        )
        if observe:
            attn, stats, counts = attention_and_scores(
                q, k, v, kinds, sources=(0, 1, 2)
            )
            cached = (number, active.clone(), stats)
            if profile:
                mapping = (1, 2, 0)
                observations.append(
                    [
                        [float(stats[m][kinds == t].sum()) for t in mapping]
                        for m in mapping
                    ]
                )
                onehot = torch.stack([(kinds == m).float() for m in mapping], -1)
                uniform = (
                    onehot.cumsum(0)
                    / torch.arange(1, len(kinds) + 1, device=kinds.device)[:, None]
                )
                uniform_rows.append(
                    [
                        (
                            uniform[kinds == m].mean(0).tolist()
                            if bool((kinds == m).any())
                            else [0.0, 0.0, 0.0]
                        )
                        for m in mapping
                    ]
                )
        else:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        hidden = hidden + layer.self_attn.o_proj(
            attn.transpose(1, 2).reshape(1, len(active), cfg.hidden_size)
        )
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    logits = llm.lm_head(decoder.norm(hidden)[:, -1:]).float()[0, 0]
    first_token = int(logits.argmax())
    generated_tokens = [first_token]
    if token_callback is not None:
        token_callback(first_token)
    eos = (
        []
        if eos_token_id is None
        else eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id]
    )
    if max_new_tokens == 2 and first_token not in eos:
        hidden = decoder.embed_tokens(
            torch.tensor([[first_token]], device=hidden.device)
        )
        next_ids = torch.tensor([sample.embeddings.shape[1]], device=hidden.device)
        for index, layer in enumerate(decoder.layers):
            q, k, v = _qkv(layer, decoder, hidden, next_ids)
            old_k, old_v = decode_cache[index]
            out = F.scaled_dot_product_attention(
                q, torch.cat((old_k, k), 2), torch.cat((old_v, v), 2), is_causal=False
            )
            hidden = hidden + layer.self_attn.o_proj(
                out.transpose(1, 2).reshape(1, 1, cfg.hidden_size)
            )
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        next_logits = llm.lm_head(decoder.norm(hidden)).float()[0, 0]
        generated_tokens.append(int(next_logits.argmax()))
        if token_callback is not None:
            token_callback(generated_tokens[-1])
    result = dict(
        model=MODEL_ID,
        revision=sample.revision,
        question_id=sample.question_id,
        input_sha256=signature,
        method=method,
        implementation="omnivinci_native_qwen2_packed_v1",
        answer_token=int(logits.argmax()),
        layer_input_lengths=lengths,
        decoder_lm_head_tflops=(
            cost(lengths) - (text - 1) * cfg.hidden_size * cfg.vocab_size
        )
        / 1e12,
        budget_reference_tflops=cost(lengths) / 1e12,
        average_av_retention=sum(n - text for n in lengths) / (28 * sum(original)),
        original_av=original,
        text_tokens=text,
        adaptive_events=events,
        budget=budget,
        summary_modality="video" if method == "relay" else None,
        cost_scope="MAD=1 dense decoder + one-token lm_head; encoder/selection excluded; budget reference separately uses text-token head convention",
    )
    result.update(
        generated_token_ids=generated_tokens,
        generated_tokens=len(generated_tokens),
        max_new_tokens=max_new_tokens,
    )
    if profile:
        result.update(
            mass=observations,
            uniform=uniform_rows,
            full_token=method == "baseline",
            causal=True,
        )
    if return_logits:
        result["logits"] = logits.cpu().tolist()
    decoder._omnivinci_rope_fast_cache = None
    result["prefill_ttft_fast"] = fast
    return result
