"""Pinned models and fixed-budget ReLay profiles."""

import copy
import hashlib
import json
from pathlib import Path
import yaml
from relay.paths import ROOT

TASKS = ("avut_human", "worldsense", "omnivideobench")
MODELS = {
    "7b": "Qwen/Qwen2.5-Omni-7B",
    "30b": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    "9b": "nvidia/omnivinci",
}
MODEL_REVISIONS = {
    "7b": "ae9e1690543ffd5c0221dc27f79834d0294cba00",
    "30b": "26291f793822fb6be9555850f06dfe95f2d7e695",
    "9b": "7b3777b1c1f7c4e85f7bdef7b765dee1e76c1b7f",
}
MODEL_NAMES = {"7b": "qwen25_7b", "30b": "qwen3_30b", "9b": "omnivinci_9b"}


def expanded(value):
    if isinstance(value, dict):
        return {k: expanded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expanded(v) for v in value]
    return value.replace("${ROOT}", str(ROOT)) if isinstance(value, str) else value


PROFILE_FILES = {
    "7b": "config_qwen25_7b.yaml",
    "30b": "config_qwen3_30b.yaml",
    "9b": "config_omnivinci_9b.yaml",
}


def profile(model, ratio, task, config_path=None, budget_mode=None):
    model = {name: key for key, name in MODEL_NAMES.items()}.get(model, model)
    if model not in MODELS or ratio not in (25, 15, 10) or task not in TASKS:
        raise ValueError(f"Unsupported ReLay profile: {model}/R{ratio}/{task}")
    path = (
        Path(config_path).expanduser()
        if config_path is not None
        else ROOT / "relay/yaml" / PROFILE_FILES[model]
    )
    if not path.is_absolute():
        path = ROOT / path
    data = yaml.safe_load(path.read_text())
    if data.get("model") not in (model, MODEL_NAMES[model]):
        raise ValueError(f"Invalid ReLay model config: {path}")
    mode = data.get("budget_mode", "fixed") if budget_mode is None else budget_mode
    if mode not in ("fixed",):
        raise ValueError("Only fixed budget mode is supported")
    if data.get("schema") != "relay-method-config-v1":
        raise ValueError(f"Require relay-method-config-v1 YAML: {path}")
    config = method_profile(data, model, ratio, task)
    configure_common_inputs(config, data, model, task)
    if model == "7b":
        restore, first, second, remove = data["fixed_budget"]["boundaries"]
        if restore != 5 or second != 21 or remove not in (23, 24):
            raise ValueError(
                "Dense runtime supports restore=5, second drop=21, removal=23/24"
            )
    configure_fixed_budget(config, data, model, ratio, task)
    # Stable public labels are saved with each prepared evaluation condition.
    profile_id = data.get("profile_ids", {}).get(
        str(ratio), f"{MODEL_NAMES[model]}_r{ratio}"
    )
    if profile_id != f"{MODEL_NAMES[model]}_r{ratio}":
        raise ValueError(f"Profile ID does not match model/ratio: {profile_id}")
    config.update(
        profile_id=profile_id,
        model=MODEL_NAMES[model],
        ratio=ratio,
        method="relay",
        runtime_method="relay",
    )
    if model != "9b":
        config["model_args"]["method"] = "relay"
    return config


def configure_fixed_budget(config, data, model, ratio, task):
    """Use explicit fixed stage settings without loading historical plans."""
    definition = data["fixed_budget"]
    settings = copy.deepcopy(definition["ratios"][str(ratio)])
    settings.update(model=model, boundaries=list(definition["boundaries"]))
    bounds = settings["boundaries"]
    depth = 48 if model == "30b" else 28
    if (
        len(bounds) != 4
        or any(type(n) is not int for n in bounds)
        or not 1 < bounds[0] < bounds[1] < bounds[2] < bounds[3] <= depth + 1
        or not 0 < settings["initial_audio"] <= 1
        or not 0 < settings["initial_video"] <= 0.5
        or not 0 <= settings["b3"] <= settings["b2"] <= 1
    ):
        raise ValueError("Invalid fixed budget fractions or boundaries")
    target = settings["target"]
    if "by_task" in target:
        selected = target.pop("by_task")[task]
        target.update(selected)
    target.update(expanded(target))
    if "path" in target:
        path = Path(target["path"]).expanduser()
        target["path"] = str(path if path.is_absolute() else ROOT / path)
        target["sha256"] = hashlib.sha256(Path(target["path"]).read_bytes()).hexdigest()
    env = config["environment"]
    env.update(
        RELAY_BUDGET_MODE="fixed",
        RELAY_FIXED_BUDGET=json.dumps(settings),
        OMNI_V3_AUDIO_CANDIDATE_FRACTION=str(settings["initial_audio"]),
        RELAY_INITIAL_AUDIO_FRACTION=str(settings["initial_audio"]),
        RELAY_INITIAL_VIDEO_FRACTION=str(settings["initial_video"]),
        OMNI_QWEN3_INITIAL_AUDIO_FRACTION=str(settings["initial_audio"]),
        OMNI_QWEN3_INITIAL_VIDEO_FRACTION=str(settings["initial_video"]),
    )
    r, s, t, remove = settings["boundaries"]
    if model == "30b":
        config["model_args"].update(
            OMNI_LLM_RESTORE_BEFORE=r, OMNI_LLM_FIRST_DROP=s, OMNI_LLM_SECOND_DROP=t
        )
    else:
        # Current dense runtime restores at L5 and enters its Z stage at L21.
        if r != 5 or t != 21:
            raise ValueError("Dense runtime requires restore=5 and second drop=21")
        if max(18, s + 1) >= t:
            raise ValueError("Dense refresh must precede the second drop")
        env.update(
            OMNI_BOUNDARY_START_LAYER=str(s),
            OMNI_V3_REMOVE_AV_BEFORE=str(remove),
        )
        if model == "9b":
            config["runtime"].update(
                boundary_start=s,
                pre_llm=dict(
                    audio_fraction=settings["initial_audio"],
                    video_input_fraction=settings["initial_video"],
                ),
            )
    config.update(budget_mode="fixed", fixed_budget=settings)


def configure_common_inputs(config, data, model, task):
    """Resolve model input settings for fixed-budget evaluation."""
    if model == "9b":
        config["runtime"]["max_num_frames"] = data["max_num_frames"][task]


def method_profile(data, model, ratio, task):
    """Apply readable method parameters to an audited execution profile."""
    manifest_path = Path(expanded(data["execution_profiles"]))
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("schema") != "relay-model-profiles-v1"
        or manifest.get("model") != model
    ):
        raise ValueError(f"Invalid ReLay execution profile manifest: {manifest_path}")
    config = expanded(manifest["profiles"][str(ratio)][task])
    if model == "9b":
        settings = data["ratio_settings"][str(ratio)]
        runtime = config["runtime"]
        runtime.update(
            boundary_start=data["fixed_budget"]["boundaries"][1],
            prior_path=expanded(data["prior_path"]),
        )
        if "pre_llm" in settings:
            runtime["pre_llm"] = dict(settings["pre_llm"])
        config["environment"]["OMNIVINCI_BASELINE_AUDIO_SCALE"] = str(
            settings["baseline_audio_scale"]
        )
        return config
    if model == "7b":
        config["model_args"].update(
            method=data["method"],
            OMNI_LLM_PRIOR_PATH=expanded(data["prior_path"]),
            fps=data["fps"],
            max_num_frames=data["max_num_frames"][task],
        )
        return config
    restore, first, second, _ = data["fixed_budget"]["boundaries"]
    layers = [first, second]
    if (
        not isinstance(layers, list)
        or len(layers) != 2
        or not all(type(layer) is int for layer in [restore, *layers])
        or not 1 <= restore <= layers[0] < layers[1] < 40
    ):
        raise ValueError(
            "Qwen3 boundaries must satisfy restore <= first drop < second drop < 40"
        )
    config["model_args"].update(
        OMNI_LLM_RESTORE_BEFORE=restore,
        OMNI_LLM_FIRST_DROP=layers[0],
        OMNI_LLM_SECOND_DROP=layers[1],
        OMNI_LLM_SUMMARY_MODE=data["summary_mode"],
        OMNI_LLM_PRIOR_PATH=expanded(data["prior_path"]),
        fps=data["fps"],
        max_num_frames=data["max_num_frames"][task],
    )
    return config
