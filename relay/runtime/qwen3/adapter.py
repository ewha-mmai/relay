"""Install ReLay encoder and decoder hooks on the pinned Qwen3-Omni backbone."""

import functools
import json
import os
import types
from pathlib import Path

from models.backbones.qwen3_omni_moe import modeling_qwen3_omni_moe
from relay.budget import cost_metrics as costs
from models.encoders import qwen3_omni as provider
from relay.runtime.qwen3.decoder import run
from relay.paths import ROOT as REPO_ROOT


# Return the pinned backbone module imported at module initialization.
def backbone():
    return modeling_qwen3_omni_moe


# Expose the model class through the factory interface used by the wrapper.
def model_class():
    return backbone().Qwen3OmniMoeForConditionalGeneration


# Bind matching score-aware forward implementations to individual encoder
# modules. Unmatched module types keep their original forward methods.
def install_encoder_scores(thinker):
    for tower in (thinker.visual, thinker.audio_tower):
        for module in tower.modules():
            name = type(module).__name__ + "_forward_encoder_scores"
            replacement = getattr(provider, name, None)
            if replacement is not None:
                module.forward = types.MethodType(replacement, module)
    # Match the window sizes expected by the score-aware encoder implementation.
    thinker.visual.grid_in_window = 2
    thinker.audio_tower.sec_in_audio_window = 2
    # Attach fresh profiling counters to this thinker instance.
    thinker._profile_stats = costs.init_profile_stats()


# Configure one fresh Qwen3 model for the audited ReLay inference protocol.
# This mutates model hooks and decoder ownership flags and returns the same model.
def configure(model, config):
    thinker = model.thinker
    decoder = thinker.model
    # Reject incompatible layer counts or models already owned by another
    # compression path to avoid stacking conflicting decoder modifications.
    if len(decoder.layers) != 48:
        raise ValueError("Require a fresh 48-layer Qwen3 backbone")
    # Copy the caller mapping before resolving its prior path. Relative paths
    # are anchored to the repository root, independent of the process cwd.
    config = dict(config)
    root = REPO_ROOT
    prior = Path(
        config.get(
            "prior_path", root / "configs/priors/avskills_modality_matrix_946_30b.json"
        )
    )
    if not prior.is_absolute():
        prior = root / prior
    # Require the complete audited 946-document, 48-layer full-token 30B prior.
    # Partial priors and priors for another model must fail before hooks are installed.
    data = json.loads(prior.read_text())
    if (
        data.get("model") != "Qwen/Qwen3-Omni-30B-A3B-Instruct"
        or data.get("completed") != 946
        or not data.get("complete")
        or not data.get("full_token")
        or len(data.get("layers", [])) != 48
        or data.get("uniform_causal_reference_pct") is None
    ):
        raise ValueError("Require complete 48-layer Full-token 30B prior")
    config["prior_path"] = str(prior)
    install_encoder_scores(thinker)
    # Mark both compression stages as owned by ReLay and retain the original
    # thinker forward method for encoder execution and output construction.
    decoder._omni_llm_owned_pre_llm = decoder._omni_llm_owned_decoder = True
    native = thinker.forward

    # Wrap the thinker prefill path while retaining the original method metadata.
    @functools.wraps(native)
    def forward(self, *args, **kwargs):
        # Accept aligned audio/video prefill for one document only. Single-token
        # decode calls, training, and inputs without one video grid are unsupported.
        ids = kwargs.get("input_ids", args[0] if args else None)
        grid = kwargs.get("video_grid_thw")
        if (
            self.training
            or ids is None
            or ids.shape[0] != 1
            or ids.shape[1] <= 1
            or grid is None
            or len(grid) != 1
            or not kwargs.get("use_audio_in_video")
        ):
            raise ValueError(
                "OmniLLM30B requires batch-one aligned AV prefill and one answer token"
            )
        if (
            kwargs.get("labels") is not None
            or kwargs.get("output_router_logits")
            or kwargs.get("output_hidden_states")
            or kwargs.get("output_attentions")
        ):
            raise ValueError("Training/intermediate outputs unsupported")
        # ReLay performs a fresh prefill and rejects nonempty KV caches.
        past = kwargs.get("past_key_values")
        if past is not None and past.get_seq_length():
            raise ValueError("Cached decode unsupported")
        # Save the current decoder entry point for restoration after this call.
        original = decoder.forward

        # Temporarily route decoder execution through ReLay's compression runtime.
        # Require named inputs and an unpadded all-valid attention mask.
        def decode(module, *a, **kw):
            if a:
                raise ValueError("Expected named decoder inputs")
            mask = kw.get("attention_mask")
            if mask is not None and (mask.ndim != 2 or not bool(mask.all())):
                raise ValueError("Padding/custom masks unsupported")
            # Forward original token/grid metadata and encoder embeddings to the
            # ReLay decoder implementation together with the validated prior config.
            return run(
                module,
                self,
                ids,
                grid,
                kw["inputs_embeds"],
                kw["position_ids"],
                kw.get("visual_pos_masks"),
                kw.get("deepstack_visual_embeds"),
                config,
            )

        # Replace the decoder only for the duration of this thinker call and
        # disable KV caching under the single-answer-token evaluation protocol.
        decoder.forward = types.MethodType(decode, decoder)
        kwargs["use_cache"] = False
        try:
            return native(*args, **kwargs)
        # Always restore the decoder, including when encoder/decoder execution fails.
        finally:
            decoder.forward = original

    # Keep the thinker wrapper installed for future calls and enable evidence
    # collection through the runtime environment flag.
    thinker.forward = types.MethodType(forward, thinker)
    os.environ["OMNI_EVIDENCE_EXPERIMENT"] = "1"
    return model
