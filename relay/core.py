"""ReLay method validation, model installation and runtime dispatch.

The 28-layer and 48-layer model implementations share this public entry point.
"""

from __future__ import annotations

from relay.paths import ROOT as REPO_ROOT

import os
from pathlib import Path


SETTINGS = {
    "OMNI_EVIDENCE_EXPERIMENT": "1",
    "OMNI_ADAPTIVE_AV_REUSE": "1",
    "OMNI_ADAPTIVE_AV_PRIOR": "1",
    "OMNI_COUNT_RESELECTION_FLOPS": "1",
    "OMNI_RESELECT_OPTIMIZED": "1",
    "OMNI_RESELECT_OPT_CHUNK": "64",
    "OMNI_ADAPTIVE_AV_PRIOR_PATH": str(
        REPO_ROOT / "configs/priors/avskills_modality_matrix_946_7b.json"
    ),
    "OMNI_WINDOW_ATTN_TOPK_POOL": "1",
}


class OmniLLMBaseMethod:
    @classmethod
    def configure_model(cls, model, config):
        settings = dict(SETTINGS, **cls.overrides)
        # Layer boundaries come from the resolved YAML profile in every mode.
        for key in ("OMNI_BOUNDARY_START_LAYER", "OMNI_V3_REMOVE_AV_BEFORE"):
            if key in os.environ:
                settings[key] = os.environ[key]
        if os.environ.get("RELAY_BUDGET_MODE") in ("input", "fixed"):
            for key in (
                "RELAY_INITIAL_AUDIO_FRACTION",
                "RELAY_INITIAL_VIDEO_FRACTION",
                "OMNI_V3_AUDIO_CANDIDATE_FRACTION",
            ):
                if key in os.environ:
                    settings[key] = os.environ[key]
        os.environ.update(settings)
        if len(model.thinker.model.layers) == 48:
            from relay.runtime.qwen3.adapter import configure
        else:
            from relay.runtime.qwen25.adapter import configure

        result = configure(model, config)
        return result


class ReLayMethod(OmniLLMBaseMethod):
    """Dispatch the public name to an unchanged model-specific implementation."""

    name = "relay"

    @classmethod
    def configure_model(cls, model, config):
        runtime = (
            ReLayMoEMethod
            if len(model.thinker.model.layers) == 48
            else ReLayDenseMethod
        )
        return runtime.configure_model(model, config)


class ReLayMoEMethod(OmniLLMBaseMethod):
    name = "relay"
    overrides = {}

    @classmethod
    def configure_model(cls, model, config):
        result = super().configure_model(model, config)
        prior = Path(
            config.get("prior_path", "configs/priors/avskills_modality_matrix_946_7b.json")
        )
        if not prior.is_absolute():
            prior = REPO_ROOT / prior
        if not prior.is_file():
            raise FileNotFoundError(f"OmniLLM prior missing: {prior}")
        os.environ["OMNI_ADAPTIVE_AV_PRIOR_PATH"] = str(prior)
        return result


class ReLayDenseMethod(OmniLLMBaseMethod):
    """Released 7B boundary profile, using the same shared runtime configuration."""

    name = "relay"
    overrides = {
        "OMNI_ADAPTIVE_AV_FAST": "1",
    }


OMNI_METHODS = ("relay",)


def canonical_method(name):
    """Normalize public spelling; historical names remain unsupported."""
    return name.strip().lower()


def get_method(name, config=None):
    if canonical_method(name) != "relay":
        raise ValueError(f"Method not part of this ReLay release: {canonical_method(name)}")
    return ReLayMethod()
