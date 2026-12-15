"""Owned OmniLLM prefill/decoder hooks on the shared Qwen backbone.

ReLay installs its own selector, schedule and decoder hooks. The pinned Qwen
backbone and encoder attention-score provider remain shared code.
Only batch-one, aligned single-video, one-answer-token inference is supported.
"""
from relay.paths import ROOT as REPO_ROOT

import functools
import importlib
import os
import types
from pathlib import Path

import torch


def backbone():
    from models.backbones.qwen2_5_omni import modeling_qwen2_5_omni
    return modeling_qwen2_5_omni


def model_class():
    return backbone().Qwen2_5OmniForConditionalGeneration


def install_encoder_scores(thinker):
    """Bind the existing score provider to each encoder instance."""
    provider = importlib.import_module(
        "models.encoders.qwen2_5_omni"
    )
    names = (
        "VisionFlashAttention2",
        "VisionBlock",
        "VisionEncoder",
        "AudioFlashAttention2",
        "AudioEncoderLayer",
        "AudioEncoder",
    )
    replacements = {
        f"Qwen2_5Omni{name}": getattr(provider, f"Qwen2_5Omni{name}_forward_encoder_scores")
        for name in names
    }
    for tower in (thinker.visual, thinker.audio_tower):
        for module in tower.modules():
            replacement = replacements.get(type(module).__name__)
            if replacement is not None:
                module.forward = types.MethodType(replacement, module)
    thinker.visual.grid_in_window = 2
    thinker.audio_tower.sec_in_audio_window = 2
    costs = importlib.import_module("relay.budget.cost_metrics")
    thinker._profile_stats = costs.init_profile_stats()


def install_decoder(thinker):
    """Connect full embeddings to our selection and L1–L28 execution directly."""
    decoder = thinker.model
    if len(decoder.layers) != 28:
        raise ValueError("Canonical OmniLLM supports 7B/28 layers only")
    decoder._omni_llm_owned_pre_llm = True
    decoder._omni_llm_owned_decoder = True

    @torch.no_grad()
    def decode(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        cache_position=None,
        **kwargs,
    ):
        if self.training or output_attentions or output_hidden_states:
            raise ValueError("OmniLLM requires inference without intermediate outputs")
        if past_key_values is not None and past_key_values.get_seq_length() > 0:
            raise ValueError("Multi-token decoding is unsupported")
        if inputs_embeds is None or position_ids is None:
            raise ValueError(
                "OmniLLM requires complete embeddings and multimodal positions"
            )
        ids, grid = self._omni_llm_prefill_context
        if inputs_embeds.shape[:2] != ids.shape:
            raise ValueError("Full embedding/token shape mismatch")
        from relay.compression.pre_llm import prepare_encoder_selection
        from relay.runtime.qwen25.decoder import run

        # Qwen2.5-7B: preserve historical token-count windows (A50 / V2 grids).
        video_mask, audio_mask = prepare_encoder_selection(thinker, ids, grid)
        base = (video_mask & audio_mask).nonzero(as_tuple=True)[0]
        av = (ids[0] == thinker.config.audio_token_id) | (
            ids[0] == thinker.config.video_token_id
        )
        self.experiment_time_origin = position_ids[0, 0, av].min()
        self._early_full = (inputs_embeds.clone(), ids.clone(), position_ids.clone())
        self._early_baseline_indices = base
        self._omni_original_av_tokens = int(av.sum())
        return run(
            self,
            thinker,
            inputs_embeds[:, base],
            position_ids[:, :, base],
            return_dict,
        )

    decoder.forward = types.MethodType(decode, decoder)


def configure(model, config):
    """Keep the uncompressed Qwen thinker forward; own compression at decoder entry."""
    thinker = model.thinker
    if getattr(thinker.model, "_omni_llm_owned_decoder", False):
        raise ValueError("OmniLLM runtime already installed")
    native = thinker.forward
    if getattr(native, "__func__", None) is not getattr(type(thinker), "forward", None):
        raise ValueError("Install OmniLLM on a fresh backbone with its original forward")
    # These are the same prefill/window settings used by the historical bridge.
    os.environ.update(
        OMNI_AV_BUDGET_ROUNDING="round",
        OMNI_AUDIO_TRUNCATION="false",
        QWEN_OMNI_REQUIRE_ALIGNED_AV_TIMESTAMPS="1",
    )
    thinker.alternative19_new_21_profile_dir = None
    install_encoder_scores(thinker)
    install_decoder(thinker)

    @functools.wraps(native)
    def forward(self, *args, **kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        grid = kwargs.get("video_grid_thw")
        if ids is None or ids.shape[0] != 1 or ids.shape[1] <= 1:
            raise ValueError("OmniLLM requires batch_size=1 and one-token answers")
        if (
            grid is None
            or len(grid) != 1
            or not kwargs.get("use_audio_in_video", False)
        ):
            raise ValueError("OmniLLM requires a single video with aligned audio")
        decoder = self.model
        decoder._omni_llm_prefill_context = (ids, grid)
        decoder.experiment_counts = {
            1: int((ids == self.config.audio_token_id).sum()),
            2: int((ids == self.config.video_token_id).sum()),
        }
        kwargs["use_cache"] = False
        try:
            return native(*args, **kwargs)
        finally:
            del decoder._omni_llm_prefill_context

    thinker.forward = types.MethodType(forward, thinker)
    return model
