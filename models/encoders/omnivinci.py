"""Observe native SigLIP/Whisper Q/K without replacing encoder operations."""

import math
import torch
import torch.nn.functional as F


class NativeEncoderMetadata:
    def __init__(self, model, store_keys=True):
        self.model = model
        self.store_keys = store_keys
        self.audio = []
        self.video = []
        self.handles = []
        vision = [
            m
            for m in model.get_vision_tower().modules()
            if "Siglip" in type(m).__name__
            and all(hasattr(m, a) for a in ("q_proj", "k_proj", "num_heads"))
        ]
        audio = [
            m
            for m in model.get_sound_tower().modules()
            if (
                all(hasattr(m, a) for a in ("q_proj", "k_proj", "num_heads"))
                or all(hasattr(m, a) for a in ("query", "key", "n_head"))
            )
        ]
        if not vision or not audio:
            raise ValueError("Pinned native SigLIP/Whisper attention modules not found")
        # Qwen2Audio pools each encoder chunk AFTER its last self-attention.
        # Apply that same geometry to scores/keys before concatenating chunks.
        self.audio_pooler = getattr(
            getattr(model.get_sound_tower(), "audio_tower", None), "avg_pooler", None
        )
        selected = int(model.config.mm_vision_select_layer)
        index = len(vision) + selected if selected < 0 else selected - 1
        self.handles.append(
            vision[index].register_forward_pre_hook(
                self._hook(self.video), with_kwargs=True
            )
        )
        self.handles.append(
            audio[-1].register_forward_pre_hook(
                self._hook(self.audio), with_kwargs=True
            )
        )

    def _hook(self, dest):
        @torch.no_grad()
        def observe(module, args, kw):
            h = kw.get("hidden_states", args[0] if args else None)
            if h is None or kw.get("key_value_states") is not None:
                raise ValueError("Expected native encoder self attention")
            b, n, d = h.shape
            heads = getattr(module, "num_heads", getattr(module, "n_head", None))
            hd = d // heads
            q_proj = getattr(module, "q_proj", None) or module.query
            k_proj = getattr(module, "k_proj", None) or module.key
            q = q_proj(h).view(b, n, heads, hd).transpose(1, 2)
            k = k_proj(h).view(b, n, heads, hd).transpose(1, 2)
            received = torch.zeros(b, n, device=h.device, dtype=torch.float32)
            mask = kw.get("attention_mask", kw.get("mask"))
            for start in range(0, n, 128):
                scores = q[:, :, start : start + 128].float() @ k.float().transpose(
                    -1, -2
                )
                scores *= hd**-0.5
                if mask is not None:
                    scores += mask[..., start : start + 128, :].float()
                received += scores.softmax(-1).sum((1, 2)) / (heads * n)
            dest.append(
                (
                    received.detach(),
                    (
                        k.float().mean(1).detach()
                        if getattr(self, "store_keys", True)
                        else None
                    ),
                )
            )

        return observe

    def close(self):
        for h in self.handles:
            h.remove()

    def reset(self):
        self.audio.clear()
        self.video.clear()

    def pack(self, kinds, media):
        media = getattr(self.model, "_analysis_media_info", media)
        device = kinds.device
        na = int((kinds == 1).sum())
        nv = int((kinds == 2).sum())
        audio = []
        pooler = getattr(self, "audio_pooler", None)
        for score, key in self.audio:
            if pooler is not None:
                score = pooler(score[:, None, :]).squeeze(1)
                if key is not None:
                    key = pooler(key.transpose(1, 2)).transpose(1, 2)
            audio.append((score, key))
        am = torch.cat([score.flatten() for score, key in audio])
        ak = (
            torch.cat([key.reshape(-1, key.shape[-1]) for score, key in audio])
            if getattr(self, "store_keys", True)
            else None
        )
        # Match native _embed's exact STFT-index slice; padding is not guessed.
        ai = [r for batch in media["audio_info"] if batch is not None for r in batch]
        vi = [r for batch in media["video_info"] if batch is not None for r in batch]
        if len(ai) != 1 or len(vi) != 1:
            raise ValueError("Single real AV input required for validation")
        original_audio_length = len(am)
        if len(am) != na:
            segments = vi[0]["segment_aud_indices_list"]
            nonempty = [segment for segment in segments if len(segment)]
            if not nonempty:
                raise ValueError("Native video has no audio segments")
            end = min(
                len(am),
                math.ceil(
                    nonempty[-1][-1] * len(am) / ai[0]["new_audio_n_stft_frames"]
                ),
            )
            if end != na:
                raise ValueError(
                    f"Native audio attention/projector mapping mismatch: end={end}, kept={na}"
                )
            am = am[:end]
            if ak is not None:
                ak = ak[:end]

        vm = torch.cat([s for s, k in self.video])
        vk = (
            torch.cat([k for s, k in self.video])
            if getattr(self, "store_keys", True)
            else None
        )
        frames = vm.shape[0]
        original_frames = frames
        video_config = getattr(getattr(self.model, "config", None), "video_encoder", {})
        pools = video_config.get("pool_sizes", [[1, 1, 1]])
        if len(pools) != 1 or pools[0][1:] != [1, 1]:
            raise ValueError("Unsupported native video pooling scales")
        temporal = pools[0][0]

        def temporal_pool(value):
            remainder = value.shape[0] % temporal
            if remainder:
                padding = (
                    value[-remainder:]
                    .mean()
                    .expand((temporal - remainder,) + value.shape[1:])
                )
                value = torch.cat((value, padding), 0)
            return value.reshape(-1, temporal, *value.shape[1:]).mean(1)

        frames = math.ceil(original_frames / temporal)
        if nv % frames:
            raise ValueError(
                "Multiple video feature scales need an explicit native mapping"
            )
        side = math.isqrt(vm.shape[1])
        target = math.isqrt(nv // frames)
        projector = getattr(self.model, "mm_projector", None)
        factor = getattr(projector, "downsample_rate", math.ceil(side / target))
        if (
            side * side != vm.shape[1]
            or target * target != nv // frames
            or math.ceil(side / factor) != target
        ):
            raise ValueError("Unsupported native vision pooling geometry")
        padded_side = target * factor
        pad = padded_side - side
        # Native mlp_downsample zero-pads odd grids before grouping 2x2.
        vm = F.avg_pool2d(
            F.pad(vm.reshape(original_frames, 1, side, side), (0, pad, 0, pad)), factor
        ).reshape(-1)
        if vk is not None:
            vk = (
                F.avg_pool2d(
                    F.pad(
                        vk.reshape(original_frames, side, side, -1).permute(0, 3, 1, 2),
                        (0, pad, 0, pad),
                    ),
                    factor,
                )
                .permute(0, 2, 3, 1)
                .reshape(-1, vk.shape[-1])
            )
        vm = temporal_pool(vm.reshape(original_frames, target * target)).reshape(-1)
        if vk is not None:
            vk = temporal_pool(
                vk.reshape(original_frames, target * target, -1)
            ).reshape(-1, vk.shape[-1])
        vt = torch.as_tensor(
            vi[0]["video_frame_times"], device=device, dtype=torch.float32
        )
        if len(vt) != original_frames:
            raise ValueError("Native sampled-frame times do not align")
        vt = temporal_pool(vt)
        duration = float(ai[0]["new_audio_chunk_length"])
        start = float(ai[0]["audio_start_sec"])
        at = (
            start
            + (torch.arange(na, device=device) + 0.5) * duration / original_audio_length
        )
        times = torch.zeros(len(kinds), device=device)
        times[kinds == 1] = at
        times[kinds == 2] = vt.repeat_interleave(target * target)
        windows = torch.zeros_like(kinds)
        windows[kinds == 1] = (at / 2).long()
        windows[kinds == 2] = (
            torch.arange(frames, device=device) // 2
        ).repeat_interleave(target * target)
        scores = torch.zeros(len(kinds), device=device)
        scores[kinds == 1] = am
        scores[kinds == 2] = vm
        metadata = dict(
            model="nvidia/omnivinci",
            video_grid_thw=torch.tensor(
                [[frames, padded_side, padded_side]], device=device
            ),
            spatial_merge_unit=factor * factor,
            num_input_frames=frames,
            audio_tokens_per_frame=na / frames,
            audio_tokens_per_second=original_audio_length / duration,
            score_source="native encoder Q/K received attention; SigLIP selected layer, Whisper last layer",
            vision_pool_factor=factor,
        )
        if ak is not None:
            metadata["audio_attn_key"] = ak[None]
            metadata["video_attn_key"] = vk[None]
        return times, scores, windows, metadata
