# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Embedding assembly adapted from NVIDIA OmniVinci modeling_vila.py,
# revision 7b3777b1c1f7c4e85f7bdef7b765dee1e76c1b7f.
"""Explicit native embedding assembly with aligned modality provenance.

No runtime source inspection, string rewriting or dynamic compilation is used.
Text/separator=0, Audio=1, Video/Image=2. Intended for single-request inference.
"""

import copy
from collections import deque
from types import MethodType
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

IGNORE_INDEX = -100


def embed_with_provenance(
    self,
    input_ids: torch.Tensor,
    media: Dict[str, List[torch.Tensor]],
    media_config: Dict[str, Dict[str, Any]],
    labels: Optional[torch.Tensor],
    attention_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble native embeddings and aligned A/V/Text labels for one request.

    This explicit inference implementation follows the pinned NVIDIA _embed
    assembly order, including interleaved separators and dummy operations.
    """
    if self.training:
        raise ValueError("Embedding provenance supports inference only")
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Embedding provenance requires a single input sequence")
    media = copy.deepcopy(media)
    media_config = copy.deepcopy(media_config)

    labels = labels if labels is not None else torch.full_like(input_ids, IGNORE_INDEX)
    attention_mask = (
        attention_mask
        if attention_mask is not None
        else torch.ones_like(input_ids, dtype=torch.bool)
    )

    # Extract text and media embeddings
    text_embeds = self.llm_model_embed_tokens(input_ids)

    mm_info = {}
    if media is not None and "video_info" in media:
        video_info = media["video_info"]
        del media["video_info"]
        mm_info["video_info"] = video_info
    else:
        video_info = None

    if media is not None and "audio_info" in media:
        audio_info = media["audio_info"]
        del media["audio_info"]
        mm_info["audio_info"] = audio_info
    else:
        audio_info = None

    if media is not None:
        media_embeds = self._provenance_embed_media(media, media_config, mm_info)
        self._analysis_media_info = mm_info
    else:
        # no media was provided, so we just return an empty dict
        media_embeds = {}

    media_kinds = {
        name: deque(
            torch.full(
                (len(x),),
                (
                    1
                    if name in ("sound", "speech")
                    else 2 if name in ("video", "image") else 0
                ),
                device=x.device,
                dtype=torch.long,
            )
            for x in xs
        )
        for name, xs in media_embeds.items()
    }
    # This is a workaround to make sure the dummy embeddings are consumed
    while media_embeds.get("dummy"):
        dummy_embed = media_embeds["dummy"].popleft()
        text_embeds += torch.sum(dummy_embed) * 0

    # Based on segment_aud_indices_list and segment_vis_indices_list, get interleaved vis-aud embeddings for video
    video_sound_embeds_idx = 0
    sep_embed = self.encoders["video"].embed_tokens("\n")
    text_embeds = text_embeds.to(self.dtype)
    sep_embed = sep_embed.to(text_embeds.dtype)

    if (
        video_info is not None
        and self.config.load_audio_in_video
        and self.config.interleaved_vis_aud_in_video
    ):
        assert (
            self.encoders["video"].end_tokens is None
        ), "end_tokens must be None for interleaved vis-aud in video"
        new_video_embeds = deque()
        new_video_kinds = deque()
        video_embeds_idx = 0
        for k in range(len(video_info)):
            if video_info[k] is None:
                continue
            for i in range(len(video_info[k])):
                has_audio = video_info[k][i]["has_audio"]
                if not has_audio:
                    new_video_embeds.append(media_embeds["video"][video_embeds_idx])
                    new_video_kinds.append(media_kinds["video"][video_embeds_idx])
                    video_embeds_idx += 1
                    continue

                # Check bounds for sound embeddings
                if video_sound_embeds_idx >= len(media_embeds["sound"]):
                    raise ValueError(
                        f"Sound embeddings index {video_sound_embeds_idx} out of bounds for video_info[{k}][{i}]"
                    )

                segment_aud_indices_list = video_info[k][i]["segment_aud_indices_list"]
                segment_vis_indices_list = video_info[k][i]["segment_vis_indices_list"]

                vis_fea_len_per_frame = (
                    media_embeds["video"][video_embeds_idx].shape[0]
                    / video_info[k][i]["expected_frame_count"]
                )
                aud_fea_len_per_stft_frame = (
                    media_embeds["sound"][video_sound_embeds_idx].shape[0]
                    / audio_info[k][i]["new_audio_n_stft_frames"]
                )
                vis_end = 0
                aud_end = 0
                _new_video_embed = []
                _new_video_kind = []
                for j in range(len(segment_vis_indices_list)):
                    _vis_aud_fea = []
                    _vis_aud_kind = []
                    if len(segment_vis_indices_list[j]) > 0:
                        _new_frames = [
                            int(np.ceil((_frame + 1) * vis_fea_len_per_frame))
                            for _frame in segment_vis_indices_list[j]
                        ]
                        _vis_fea_end = _new_frames[-1]
                        # Ensure we don't exceed the available features
                        _vis_fea_end = min(
                            _vis_fea_end,
                            media_embeds["video"][video_embeds_idx].shape[0],
                        )
                        if (
                            j == len(segment_vis_indices_list) - 1
                            and i == len(video_info) - 1
                            and k == len(video_info[i]) - 1
                            and not _vis_fea_end
                            == media_embeds["video"][video_embeds_idx].shape[0]
                        ):
                            print(
                                f"Warning: The number of last interleaved video features does not match the video feature length. Expected: {media_embeds['video'][video_embeds_idx].shape[0]}, Got: {_vis_fea_end}"
                            )
                            _vis_fea_end = media_embeds["video"][
                                video_embeds_idx
                            ].shape[0]
                        _vis_fea = media_embeds["video"][video_embeds_idx][
                            vis_end:_vis_fea_end
                        ]
                        vis_end = _vis_fea_end
                        _vis_aud_fea.append(_vis_fea)
                        _vis_aud_kind.append(
                            torch.full(
                                (len(_vis_fea),),
                                2,
                                device=_vis_fea.device,
                                dtype=torch.long,
                            )
                        )
                    _vis_aud_fea.append(sep_embed)
                    _vis_aud_kind.append(
                        torch.zeros(
                            len(sep_embed), device=sep_embed.device, dtype=torch.long
                        )
                    )
                    if len(segment_aud_indices_list[j]) > 0:
                        _new_audio_indices = [
                            int(np.ceil(_fea * aud_fea_len_per_stft_frame))
                            for _fea in segment_aud_indices_list[j]
                        ]
                        _aud_fea_end = _new_audio_indices[-1]
                        # Ensure we don't exceed the available features
                        _aud_fea_end = min(
                            _aud_fea_end,
                            media_embeds["sound"][video_sound_embeds_idx].shape[0],
                        )
                        _aud_fea = media_embeds["sound"][video_sound_embeds_idx][
                            aud_end:_aud_fea_end
                        ]
                        _vis_aud_fea.append(_aud_fea)
                        _vis_aud_kind.append(
                            torch.ones(
                                len(_aud_fea), device=_aud_fea.device, dtype=torch.long
                            )
                        )
                        aud_end = _aud_fea_end
                    _vis_aud_fea.append(sep_embed)
                    _vis_aud_kind.append(
                        torch.zeros(
                            len(sep_embed), device=sep_embed.device, dtype=torch.long
                        )
                    )
                    _new_video_embed.append(torch.cat(_vis_aud_fea, dim=0))
                    _new_video_kind.append(torch.cat(_vis_aud_kind))
                video_sound_embeds_idx += 1
                new_video_embeds.append(torch.cat(_new_video_embed, dim=0))
                new_video_kinds.append(torch.cat(_new_video_kind))
                video_embeds_idx += 1

        assert len(new_video_embeds) == len(
            media_embeds["video"]
        ), "The number of new video embeddings does not match the number of original video embeddings."
        media_embeds["video"] = new_video_embeds
        media_kinds["video"] = new_video_kinds
    # Remove padding
    batch_size = labels.shape[0]
    text_embeds = [text_embeds[k][attention_mask[k]] for k in range(batch_size)]
    labels = [labels[k][attention_mask[k]] for k in range(batch_size)]
    # Build inverse mapping from token ID to media name
    media_tokens = {}
    for name, token_id in self.tokenizer.media_token_ids.items():
        media_tokens[token_id] = name

    # Fuse text and media embeddings
    inputs_m, labels_m = [], []
    kinds_m = []
    sound_embeds_idx = 0
    for k in range(batch_size):
        inputs_mk, labels_mk = [], []
        kinds_mk = []
        pos = 0
        while pos < len(labels[k]):
            if input_ids[k][pos].item() in media_tokens:
                name = media_tokens[input_ids[k][pos].item()]
                if input_ids[k][pos].item() == self.tokenizer.media_token_ids["sound"]:
                    if self.config.interleaved_vis_aud_in_video:
                        if sound_embeds_idx < video_sound_embeds_idx:
                            media_embeds[name].popleft()
                            media_kinds[name].popleft()
                            sound_embeds_idx += 1
                            pos += 1
                            continue
                    sound_embeds_idx += 1

                end = pos + 1
                input = media_embeds[name].popleft()
                kind = media_kinds[name].popleft()
                label = torch.full(
                    [input.shape[0]],
                    IGNORE_INDEX,
                    device=labels[k].device,
                    dtype=labels[k].dtype,
                )
            else:
                end = pos
                while (
                    end < len(labels[k])
                    and input_ids[k][end].item() not in media_tokens
                ):
                    end += 1
                input = text_embeds[k][pos:end]
                kind = torch.zeros(len(input), device=input.device, dtype=torch.long)
                label = labels[k][pos:end]

            inputs_mk.append(input)
            kinds_mk.append(kind)
            labels_mk.append(label)
            pos = end
        inputs_m.append(torch.cat(inputs_mk, dim=0))
        kinds_m.append(torch.cat(kinds_mk))
        labels_m.append(torch.cat(labels_mk, dim=0))
    inputs, labels = inputs_m, labels_m
    assert len(kinds_m) == 1 and len(kinds_m[0]) == len(inputs[0])
    self._analysis_kinds = kinds_m[0]

    inputs[0] += sep_embed.mean() * 0  # dummy embedding
    # Check if all media embeddings are consumed

    for name in media_embeds:
        if media_embeds[name]:
            raise ValueError(
                f"Not all {name} embeddings are consumed! Still {len(media_embeds[name])} left."
            )

    # Truncate sequences to `model_max_length` as media embeddings are inserted
    inputs, labels = self._provenance_truncate(inputs, labels)

    # Pad sequences to the longest one in the batch
    return self._provenance_batchify(inputs, labels)


def install_embedding_provenance(model):
    """Install once, retaining the pinned model's native encoder/padding helpers."""
    if getattr(model, "_embedding_provenance_installed", False):
        return
    original = model._embed.__func__
    owner = original.__qualname__.split(".")[-2]
    helpers = {}
    for target, name in (
        ("_provenance_embed_media", "embed_media_tokens"),
        ("_provenance_truncate", "truncate_sequence"),
        ("_provenance_batchify", "batchify_sequence"),
    ):
        helper = getattr(model, f"_{owner.lstrip('_')}__{name}", None)
        if not callable(helper):
            raise ValueError(f"Pinned OmniVinci helper missing: {name}")
        helpers[target] = helper
    for name, helper in helpers.items():
        setattr(model, name, helper)
    model._embed = MethodType(embed_with_provenance, model)
    model._embedding_provenance_installed = True
