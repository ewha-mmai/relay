"""Shared pre-decoder token selection and video summaries for ReLay.

Run after modality encoders produce embeddings and attention scores, but before
LLM layer 1. Selection uses global indices into the original processor sequence;
pruning never renumbers the original multimodal rotary positions.

prepare_encoder_selection builds window-ranked candidate orders and reference
masks. build_initial_inputs selects the actual profile-specific Audio/Video
input, stores deferred video states and writes summary means into anchor slots.
This module does not solve X/Y/Z or load per-question TFLOPs targets.
"""

from dataclasses import dataclass, replace
import hashlib
import os

import torch

from relay.compression.token_allocation import allocate
from relay.compression.pre_llm_token_ranking import merge_window_orders


def cosine_groups(hidden, count, chunk=512):
    """Fixed-count cosine anchor groups; force anchor ownership to avoid empty groups."""
    count = min(count, len(hidden))
    anchors = torch.linspace(0, len(hidden) - 1, count, device=hidden.device).long()
    norm = torch.nn.functional.normalize(hidden.float(), dim=-1)
    centers = norm[anchors]
    labels = torch.cat(
        [
            (norm[i : i + chunk] @ centers.T).argmax(-1)
            for i in range(0, len(hidden), chunk)
        ]
    )
    labels[anchors] = torch.arange(count, device=hidden.device)
    return labels


@dataclass(frozen=True)
class PreLLMConfig:
    """Immutable defaults; YAML-exported fractions are resolved per document.

    audio_fraction retains raw Audio. video_candidate_fraction bounds the pool
    available after restoration, while video_input_fraction sets the smaller
    early Video budget (raw tokens plus summaries). video_raw_fraction controls
    the raw share, subject to reserving summaries for every occupied window.
    Reference fractions define allocation weights, not the X/Y/Z stage totals.
    """

    audio_fraction: float = 0.80
    video_candidate_fraction: float = 0.50
    video_input_fraction: float = 0.35
    video_raw_fraction: float = 0.75
    audio_window_seconds: int = 2
    video_window_grids: int = 2
    summary_window_seconds: float = 2.0
    reference_av_fraction: float = 0.35
    reference_audio_video_ratio: float = 2.75


@dataclass(frozen=True)
class SelectionMetadata:
    """Per-input modality indices shared by selection and summary construction."""

    masks: tuple
    indices: tuple
    counts: tuple


def selection_metadata(kinds):
    """Cache Text/Audio/Video masks, global indices and counts for one input.

    Modality codes are 0=Text, 1=Audio and 2=Video. Callers can reuse these
    tensors to avoid repeated mask construction and device-to-host counting.
    """
    masks = tuple(kinds == m for m in (0, 1, 2))
    indices = tuple(mask.nonzero(as_tuple=True)[0] for mask in masks)
    return SelectionMetadata(masks, indices, tuple(index.numel() for index in indices))


def attention_order(positions, scores, window_tokens, reference_ratio, window_ids=None):
    """Return a full global-ID ranking and its reference-prefix membership.

    ``positions`` contains the original sequence IDs for one modality; scores
    must follow the same order. Split by physical window IDs when available,
    otherwise by fixed token counts. Rank scores stably inside each window,
    then merge the reference prefix and remaining ranks across windows using
    the shared window-depth ordering. The mask is local to this modality.
    """
    if window_tokens <= 0 or not 0 <= reference_ratio <= 1:
        raise ValueError("Invalid pre-LLM window or reference ratio")
    scores = scores.flatten()
    if len(scores) != len(positions):
        raise ValueError("Encoder attention must align with every modality token")
    selected = torch.zeros(len(positions), dtype=torch.bool, device=positions.device)
    if window_ids is None:
        bounds = [
            (start, min(start + window_tokens, len(positions)))
            for start in range(0, len(positions), window_tokens)
        ]
    else:
        if len(window_ids) != len(positions):
            raise ValueError("Window timestamps must align with modality tokens")
        if len(window_ids) > 1 and bool((window_ids[1:] < window_ids[:-1]).any()):
            raise ValueError("Modality timestamps must be chronological")
        cuts = (window_ids[1:] != window_ids[:-1]).nonzero(as_tuple=True)[0] + 1
        edges = [0, *cuts.tolist(), len(positions)]
        bounds = [(a, b) for a, b in zip(edges, edges[1:]) if b > a]
    # Equal-length windows share a sort kernel. Keep the original window and
    # stable tie order: merge_window_orders uses both to break depth ties.
    groups = {}
    for index, (start, end) in enumerate(bounds):
        groups.setdefault(end - start, []).append((index, start, end))
    windows = [None] * len(bounds)
    for length, entries in groups.items():
        batch = torch.stack([scores[start:end] for _, start, end in entries])
        orders = torch.argsort(batch, dim=-1, descending=True, stable=True)
        count = max(1, min(length, round(reference_ratio * length)))
        starts = torch.tensor(
            [start for _, start, _ in entries],
            dtype=torch.long,
            device=positions.device,
        )
        selected[(starts[:, None] + orders[:, :count]).reshape(-1)] = True
        for row, (index, start, end) in enumerate(entries):
            windows[index] = (start, end, orders[row])
    # argsort already guarantees a permutation. Expensive re-sorting and
    # host-visible equality checks are useful only in explicit diagnostics.
    validate = os.environ.get("OMNI_PRE_LLM_VALIDATE_ORDER") == "1"
    return (
        merge_window_orders(windows, positions, selected, validate=validate),
        selected,
    )


@torch.no_grad()
def prepare_encoder_selection(
    thinker,
    input_ids,
    video_grid_thw,
    audio_tokens_per_second=25,
    position_ids=None,
    video_time_windows=True,
    metadata=None,
    time_origin=None,
):
    """Build encoder-attention rankings and full-sequence reference masks.

    Encoders must already expose per-token attention via ``_vz_attn_mean``.
    The returned (video_mask, audio_mask) retains non-target tokens in each mask;
    their intersection forms the reference selection used for A/V weights.
    These masks do not define the actual profile's initial retention fractions.
    Store full modality rankings on the decoder for build_initial_inputs.

    Qwen2.5 uses token-count windows when position_ids is omitted; callers with
    timestamps can request physical time windows. metadata optionally reuses
    already computed modality indices/counts without changing token ordering.
    """
    if input_ids.shape[0] != 1 or len(video_grid_thw) != 1:
        raise ValueError("OmniLLM requires one sample and one video")
    cfg = PreLLMConfig()
    decoder = thinker.model
    na = (
        metadata.counts[1]
        if metadata is not None
        else int((input_ids[0] == thinker.config.audio_token_id).sum())
    )
    nv = (
        metadata.counts[2]
        if metadata is not None
        else int((input_ids[0] == thinker.config.video_token_id).sum())
    )
    # Find reference A/V retention rates with a fixed joint reference fraction
    # and audio preference. Audio is capped at 100% of its original tokens.
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        kept = na * min(1.0, cfg.reference_audio_video_ratio * mid) + nv * mid
        if kept < cfg.reference_av_fraction * (na + nv):
            lo = mid
        else:
            hi = mid
    video_reference = (lo + hi) / 2
    audio_reference = min(1.0, cfg.reference_audio_video_ratio * video_reference)
    orders = {}
    masks = {}
    # Timestamp windows share an A/V origin so synchronized events align.
    # Without timestamps, preserve the model's fixed token-window convention.
    time_axis = None
    if position_ids is not None:
        time_axis = position_ids[0, 0]
        if time_origin is None:
            av = (input_ids[0] == thinker.config.audio_token_id) | (
                input_ids[0] == thinker.config.video_token_id
            )
            time_origin = time_axis[av].min()
        ticks_per_window = cfg.audio_window_seconds * float(
            thinker.config.position_id_per_seconds
        )
        if ticks_per_window <= 0:
            raise ValueError("Timestamp rate must be positive")
    for mod, name, token_id, tower, ratio, window in (
        (
            1,
            "audio",
            thinker.config.audio_token_id,
            thinker.audio_tower,
            audio_reference,
            cfg.audio_window_seconds * audio_tokens_per_second,
        ),
        (
            2,
            "video",
            thinker.config.video_token_id,
            thinker.visual,
            video_reference,
            int(
                cfg.video_window_grids
                * video_grid_thw[0][1]
                * video_grid_thw[0][2]
                // thinker.config.vision_config.spatial_merge_size**2
            ),
        ),
    ):
        positions = (
            metadata.indices[mod]
            if metadata is not None
            else (input_ids[0] == token_id).nonzero(as_tuple=True)[0]
        )
        # Ranking needs the full encoder attention vector, before LLM pruning.
        scores = getattr(tower, "_vz_attn_mean", None)
        if scores is None:
            raise ValueError(f"OmniLLM requires full {name} encoder attention")
        window_ids = (
            None
            if time_axis is None or (mod == 2 and not video_time_windows)
            else torch.floor(
                (time_axis[positions].double() - time_origin.double())
                / ticks_per_window
            ).long()
        )
        orders[mod], selected = attention_order(
            positions, scores, window, float(ratio), window_ids
        )
        mask = torch.ones(input_ids.shape[1], dtype=torch.bool, device=input_ids.device)
        mask[positions] = selected
        masks[mod] = mask
    decoder._early_windivprune_order = orders  # historical decoder field contract
    decoder._omni_llm_pre_llm_implementation = "owned_attention_only"
    return masks[2], masks[1]


@torch.no_grad()
def video_summary(
    full, positions, video, raw, count, origin, positions_per_second, seconds
):
    """Summarize candidate Video tokens not retained as raw early inputs.

    Group deferred members within physical time windows using cosine features.
    Allocate at least one group per occupied window, then compute each group's
    mean in FP32. ``owner[i]`` maps deferred member i to its summary group.

    Each group uses its greatest original token ID as an anchor. The returned
    state keeps member hidden states and rotary positions for later restoration;
    the decoder propagates anchor deltas into those saved member states.
    """
    members = video[~torch.isin(video, raw)]
    windows = torch.floor(
        (positions[0, 0, members].float() - float(origin))
        / (seconds * positions_per_second)
    ).long()
    blocks = [
        (windows == w).nonzero(as_tuple=True)[0] for w in windows.unique(sorted=True)
    ]
    if count <= 0 or count < len(blocks):
        raise ValueError("Video Summary budget cannot cover every occupied window")
    # Allocate summary tokens by window population without exceeding capacity.
    counts = allocate(
        count,
        [len(b) for b in blocks],
        [len(b) for b in blocks],
        minimum=[1] * len(blocks),
    )
    original = full[:, members].clone()
    owner = torch.empty(len(members), dtype=torch.long, device=full.device)
    offset = 0
    for block, n in zip(blocks, counts):
        owner[block] = cosine_groups(original[0, block], n) + offset
        offset += n
    entry = torch.zeros(
        (count, full.shape[-1]), dtype=torch.float32, device=full.device
    )
    # FP32 accumulation avoids low-precision error when many members share an
    # anchor. Convert the completed means back to the embedding dtype only once.
    entry.index_add_(0, owner, original[0].float())
    entry /= torch.bincount(owner, minlength=count)[:, None]
    anchors = torch.full((count,), -1, dtype=torch.long, device=full.device)
    # Anchor IDs are real candidate positions; no synthetic positions are added.
    anchors.scatter_reduce_(0, owner, members, reduce="amax", include_self=True)
    return dict(
        raw_video=raw,
        video=members,
        original=original,
        owner=owner,
        entry=entry.to(full.dtype)[None],
        anchors=anchors,
        positions=positions[:, :, members].clone(),
        window_count=len(blocks),
        window_seconds=seconds,
        temporal_counts=None,
        spatial_coarsened_windows=0,
    )


def _resolve_initial_config(config):
    """Apply exported profile fractions in their existing precedence order.

    Generic fractions override dataclass defaults; explicit Qwen3 fractions
    take precedence last. Retaining
    this order preserves callers that provide both generic and model settings.
    """
    if os.environ.get("RELAY_INITIAL_AUDIO_FRACTION") or os.environ.get(
        "RELAY_INITIAL_VIDEO_FRACTION"
    ):
        config = replace(
            config,
            audio_fraction=float(
                os.environ.get("RELAY_INITIAL_AUDIO_FRACTION", config.audio_fraction)
            ),
            video_input_fraction=float(
                os.environ.get(
                    "RELAY_INITIAL_VIDEO_FRACTION", config.video_input_fraction
                )
            ),
        )
    if os.environ.get("OMNI_QWEN3_INITIAL_AUDIO_FRACTION") or os.environ.get(
        "OMNI_QWEN3_INITIAL_VIDEO_FRACTION"
    ):
        af = float(
            os.environ.get(
                "OMNI_QWEN3_INITIAL_AUDIO_FRACTION", str(config.audio_fraction)
            )
        )
        vf = float(
            os.environ.get(
                "OMNI_QWEN3_INITIAL_VIDEO_FRACTION", str(config.video_input_fraction)
            )
        )
        if not 0 < af <= 1 or not 0 < vf <= config.video_candidate_fraction:
            raise ValueError("Invalid custom initial Audio/Video fractions")
        config = replace(config, audio_fraction=af, video_input_fraction=vf)
    return config


@torch.no_grad()
def build_initial_inputs(
    full,
    kinds,
    positions,
    orders,
    origin,
    positions_per_second,
    config=PreLLMConfig(),
    selection_context=None,
    metadata=None,
):
    """Build the actual initial decoder sequence using resolved A/V fractions.

    ``full`` is [1, original_tokens, hidden_size]; ``kinds`` labels its tokens,
    ``positions`` holds original rotary coordinates, and ``orders`` contains
    global IDs ranked by encoder attention for Audio (1) and Video (2).

    Defaults retain A80 and V35 from a V50 candidate pool; profiles can override
    the initial fractions (including R10). All Text survives. Video input tokens
    are split into raw tokens and summary anchors; deferred candidate members
    are stored for restoration rather than executed individually in early layers.

    Return (sorted active global IDs, selected Audio IDs, video summary state).
    This function mutates ``full`` at summary anchors to insert group means.
    ``selection_context`` is retained for caller compatibility and is unused.
    """
    config = _resolve_initial_config(config)
    audio_count = (
        metadata.counts[1] if metadata is not None else int((kinds == 1).sum())
    )
    video_count = (
        metadata.counts[2] if metadata is not None else int((kinds == 2).sum())
    )
    # Select ranked prefixes, then restore original causal sequence order.
    audio = orders[1][: round(config.audio_fraction * audio_count)].sort().values
    video = (
        orders[2][: round(config.video_candidate_fraction * video_count)].sort().values
    )
    budget = round(config.video_input_fraction * video_count)
    # Historical recipe computes the Raw cap before reducing Video80 to Video50.
    preliminary_video = orders[2][: round(0.8 * video_count)].sort().values
    windows = torch.floor(
        (positions[0, 0, preliminary_video].float() - float(origin))
        / (config.summary_window_seconds * positions_per_second)
    ).long()
    # Reserve enough summary tokens to cover all measured temporal windows.
    raw_count = max(
        0,
        min(
            int(budget * config.video_raw_fraction),
            budget - int(windows.unique().numel()),
        ),
    )
    replacement = os.environ.get("OMNI_PRE_LLM_REPLACEMENT", "")
    if replacement:
        raise ValueError(
            "Baseline pre-LLM replacements are not included in this ReLay release"
        )
    raw = orders[2][:raw_count].sort().values
    state = video_summary(
        full,
        positions,
        video,
        raw,
        budget - len(raw),
        origin,
        positions_per_second,
        config.summary_window_seconds,
    )
    # Retain audit fields consumed by existing runtime/output readers.
    state["pre_llm_replacement"] = None
    state["budget"] = len(audio) + budget
    state.update(
        local_pool=None,
        summary_diversity=None,
        one_second_pool=None,
        video_candidate_fraction=config.video_candidate_fraction,
        video_pool_count=len(video),
        video_pool_ids_sha256=hashlib.sha256(
            video.cpu().contiguous().numpy().tobytes()
        ).hexdigest(),
        raw_video_ids=raw.cpu().tolist(),
        audio_ratio_preselection=None,
        audio_pool_requested=len(audio),
        audio_pool_actual=len(audio),
        implementation="owned_attention_only",
    )
    # Store summary means in the full tensor before gathering active inputs.
    # The saved member clone was taken earlier, so restoration data stays intact.
    full[:, state["anchors"]] = state["entry"]
    text = (
        metadata.indices[0]
        if metadata is not None
        else (kinds == 0).nonzero(as_tuple=True)[0]
    )
    active = torch.cat([text, audio, raw, state["anchors"]]).sort().values
    return active, audio, state
