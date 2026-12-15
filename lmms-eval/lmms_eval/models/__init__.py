# Model discovery for the evaluator: registry keys -> module paths -> wrapper classes.
# Import this package before calling get_model() so configured plugins are registered.

import importlib
import os
import sys
from typing import Literal

from loguru import logger

# Configure the shared Loguru logger when this package is imported. Removing
# handlers affects other users of the same logger; the CLI may configure it again.
logger.remove()
# Include the emitting module, function, and line in warning/error messages.
log_format = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)
logger.add(sys.stdout, level="WARNING", format=log_format)


# Map CLI model names to simple-interface wrapper class names. Built-in entries
# are resolved lazily under lmms_eval.models.simple.<model_name>; listing these
# models does not instantiate them or load their weights.
AVAILABLE_SIMPLE_MODELS = {
    "aero": "Aero",
    "plm": "PerceptionLM",
    "aria": "Aria",
    "auroracap": "AuroraCap",
    "bagel": "Bagel",
    "batch_gpt4": "BatchGPT4",
    "claude": "Claude",
    "cogvlm2": "CogVLM2",
    "from_log": "FromLog",
    "fuyu": "Fuyu",
    "gemini_api": "GeminiAPI",
    "gpt4o_audio": "GPT4OAudio",
    "gemma3": "Gemma3",
    "gpt4v": "GPT4V",
    "idefics2": "Idefics2",
    "instructblip": "InstructBLIP",
    "internvideo2": "InternVideo2",
    "internvl": "InternVLChat",
    "internvl2": "InternVL2",
    "llama_vid": "LLaMAVid",
    "llama_vision": "LlamaVision",
    "llava": "Llava",
    "llava_hf": "LlavaHf",
    "llava_onevision": "Llava_OneVision",
    "llava_onevision1_5": "Llava_OneVision1_5",
    "llava_onevision_moviechat": "Llava_OneVision_MovieChat",
    "llava_sglang": "LlavaSglang",
    "llava_vid": "LlavaVid",
    "longva": "LongVA",
    "mantis": "Mantis",
    "minicpm_v": "MiniCPM_V",
    "minimonkey": "MiniMonkey",
    "moviechat": "MovieChat",
    "mplug_owl_video": "mplug_Owl",
    "ola": "Ola",
    "openai_compatible": "OpenAICompatible",
    "oryx": "Oryx",
    "phi3v": "Phi3v",
    "phi4_multimodal": "Phi4",
    "qwen3_vl": "Qwen3_VL",
    "qwen3_omni": "Qwen3_Omni",
    "qwen2_5_omni": "Qwen2_5_Omni",
    "qwen2_5_omni_fastvid": "Qwen2_5_Omni",
    "qwen2_5_omni_random": "Qwen2_5_Omni_Random",
    "qwen2_5_omni_ourstt": "Qwen2_5_Omni_OursTT",
    "qwen2_5_omni_omnidrop": "Qwen2_5_Omni_OmniDrop",
    "qwen2_5_omni_dash": "Qwen2_5_Omni_DASH",
    "qwen2_5_omni_dycoke": "Qwen2_5_Omni_DyCoke",
    "qwen2_5_vl": "Qwen2_5_VL",
    "qwen2_5_vl_interleave": "Qwen2_5_VL_Interleave",
    "qwen2_audio": "Qwen2_Audio",
    "qwen2_vl": "Qwen2_VL",
    "qwen_vl": "Qwen_VL",
    "qwen_vl_api": "Qwen_VL_API",
    "reka": "Reka",
    "ross": "Ross",
    "slime": "Slime",
    "srt_api": "SRT_API",
    "tinyllava": "TinyLlava",
    "videoChatGPT": "VideoChatGPT",
    "videochat2": "VideoChat2",
    "videollama3": "VideoLLaMA3",
    "video_llava": "VideoLLaVA",
    "vila": "VILA",
    "vita": "VITA",
    "vllm": "VLLM",
    "xcomposer2_4KHD": "XComposer2_4KHD",
    "xcomposer2d5": "XComposer2D5",
    "egogpt": "EgoGPT",
    "internvideo2_5": "InternVideo2_5",
    "videochat_flash": "VideoChat_Flash",
    "whisper": "Whisper",
    "whisper_vllm": "WhisperVllm",
    "vora": "VoRA",
}

# Chat-interface wrappers are resolved under lmms_eval.models.chat.<model_name>.
# A name can appear in both mappings; get_model() prefers chat unless overridden.
AVAILABLE_CHAT_TEMPLATE_MODELS = {
    "llava_hf": "LlavaHf",
    "qwen3_vl": "Qwen3_VL",
    "qwen2_5_vl": "Qwen2_5_VL",
    "thyme": "Thyme",
    "openai_compatible": "OpenAICompatible",
    "vllm": "VLLM",
    "vllm_generate": "VLLMGenerate",
    "sglang": "Sglang",
    "huggingface": "Huggingface",
    "async_openai": "AsyncOpenAIChat",
    "longvila": "LongVila",
    "llava_onevision1_5": "Llava_OneVision1_5",
}


def get_model(model_name, force_simple: bool = False):
    """Resolve a registered model name and return its wrapper class.

    Prefer the chat implementation when present. force_simple selects a simple
    implementation only if one is registered. Import the selected module lazily;
    the caller is responsible for constructing the returned class.
    """
    # Validate the registry key before selecting an interface or importing code.
    if (
        model_name not in AVAILABLE_SIMPLE_MODELS
        and model_name not in AVAILABLE_CHAT_TEMPLATE_MODELS
    ):
        raise ValueError(f"Model {model_name} not found in available models.")

    # Prefer chat for names supporting both interfaces.
    if model_name in AVAILABLE_CHAT_TEMPLATE_MODELS:
        model_type = "chat"
        AVAILABLE_MODELS = AVAILABLE_CHAT_TEMPLATE_MODELS
    else:
        model_type = "simple"
        AVAILABLE_MODELS = AVAILABLE_SIMPLE_MODELS

    # A chat-only model remains chat even when force_simple is requested.
    if force_simple and model_name in AVAILABLE_SIMPLE_MODELS:
        model_type = "simple"
        AVAILABLE_MODELS = AVAILABLE_SIMPLE_MODELS

    # Built-ins store a short class name; plugins register a dotted import path.
    model_class = AVAILABLE_MODELS[model_name]
    if "." not in model_class:
        model_class = f"lmms_eval.models.{model_type}.{model_name}.{model_class}"

    # Import the selected implementation and return the class object, not an instance.
    try:
        model_module, model_class = model_class.rsplit(".", 1)
        module = __import__(model_module, fromlist=[model_class])
        return getattr(module, model_class)
    # Preserve the original import error after adding model-specific context.
    except Exception as e:
        logger.error(f"Failed to import {model_class} from {model_name}: {e}")
        raise


# Discover external model packages at import time. For example, the ReLay shell
# sets LMMS_EVAL_PLUGINS=evaluation, which loads evaluation.models.AVAILABLE_MODELS.
if os.environ.get("LMMS_EVAL_PLUGINS", None):
    # Interpret the environment value as comma-separated package names.
    for plugin in os.environ["LMMS_EVAL_PLUGINS"].split(","):
        # Each plugin must expose a models module with an AVAILABLE_MODELS mapping.
        m = importlib.import_module(f"{plugin}.models")
        # Register plugin wrappers in the simple mapping using full import paths.
        # Matching simple keys are overwritten; chat entries still take precedence
        # in get_model() unless force_simple selects the simple implementation.
        # Example: relay -> evaluation.models.relay.ReLay.
        for model_name, model_class in getattr(m, "AVAILABLE_MODELS").items():
            AVAILABLE_SIMPLE_MODELS[model_name] = (
                f"{plugin}.models.{model_name}.{model_class}"
            )
