"""Shared evaluation machinery for the two Qwen-Omni ReLay wrappers.

Consumers:
    * qwen2_5_omni.Qwen2_5_Omni: Qwen2.5-Omni-7B.
    * qwen3_omni.Qwen3_Omni: Qwen3-Omni-30B-A3B, with model,
    processor and loading-option hooks overridden by that wrapper.

OmniVinci-9B does NOT inherit this class. Its native model/processor,
encoder packing and decoder execution are orchestrated by
evaluation.models.omnivinci, native encoding/preprocessing helpers and
relay.runtime.omnivinci.adapter. All three models share the outer condition
controller and durable document records in evaluation.condition/common,
rather than sharing this Qwen-specific generation implementation.

Responsibilities here are Qwen model initialization, multimodal request
preparation, optional encoder-cache integration, one-token answer generation,
timing/memory/token/cost measurements, benchmark answer parsing and sample
artifact writing. R25/R15/R10 budgets are resolved upstream from YAML profiles;
this module does not select the ratio or schedule GPU shards.

The public lmms-eval adapter is evaluation.models.relay.ReLay. It delegates
condition execution to evaluation.condition, which builds a backend. The Qwen
backend creates one of the wrappers above and adapts each document to the
request tuple consumed by generate_until(). Model-specific ReLay algorithms
remain in relay/runtime/*/adapter.py and decoder.py.
"""

from relay.paths import ROOT as REPO_ROOT

import time
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
import av
import librosa
import numpy as np
import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger

try:
    from moviepy import VideoFileClip
except ImportError:
    from moviepy.editor import VideoFileClip
import csv
import os
from evaluation.models.relay_compat import utils, Instance, lmms, register_model
from PIL import Image
from tqdm import tqdm
from transformers import Qwen2_5OmniProcessor
from third_party.lmms_eval_media.audio_processing import split_audio
from third_party.lmms_eval_media.load_video import read_video_pyav_base64
from relay.cache.embed_cache import validate_cached_video_frames
from relay.preprocessing.video_fps import (
    VIDEO_TIMING_VERSION,
    processor_video_timing,
)

try:
    import qwen_omni_utils
    from qwen_omni_utils import process_mm_info
except ImportError:
    qwen_omni_utils = None
    eval_logger.warning(
        "Failed to import qwen_omni_utils; Please install it via `pip install qwen-omni-utils[decord]`"
    )
from evaluation.metrics import (
    GenerationLatencyTimer,
    GenerationTimingStreamer,
    empty_latency_metrics,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)
import hashlib


def _np_hash(x):
    """Return a short content hash of a contiguous NumPy-compatible array."""
    arr = np.ascontiguousarray(np.asarray(x))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _hash_tensor(x):
    """Hash detached CPU tensor bytes for input/debug evidence."""
    x = x.detach().cpu().contiguous()
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()[:16]


def _env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean environment switch using the accepted true spellings."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}


def _parse_doc_id_filter_env():
    """Parse optional numeric document filters from an environment string/file.

    This is a diagnostic filter, separate from the controller's manifest limit
    and shard assignment. Invalid entries are logged and ignored.
    """
    raw_parts = []
    raw_csv = os.environ.get("QWEN_OMNI_DOC_IDS_CSV", "").strip()
    if raw_csv:
        raw_parts.append(raw_csv)
    raw_file = os.environ.get("QWEN_OMNI_DOC_IDS_FILE", "").strip()
    if raw_file:
        try:
            raw_parts.append(Path(raw_file).read_text(encoding="utf-8"))
        except OSError as exc:
            eval_logger.warning(
                f"Could not read QWEN_OMNI_DOC_IDS_FILE={raw_file!r}: {exc}"
            )
    if not raw_parts:
        return None
    out = set()
    raw = ",".join(raw_parts)
    for part in raw.replace(";", ",").replace("\n", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.add(int(part))
        except ValueError:
            eval_logger.warning(f"Ignoring non-integer doc-id filter entry: {part!r}")
    return out


class QwenOmniEvaluation(lmms):
    """Qwen-only generation and reporting base used by the 7B and 30B wrappers.

    Subclass hooks choose the backbone class, matching processor and extra
    loading options. The remaining path shares Qwen's thinker, multimodal token
    IDs, processor inputs and generation API; it is not an abstract interface
    for arbitrary multimodal models such as OmniVinci.

    Construction loads weights and installs ReLay hooks. generate_until() handles
    requests, while the outer condition controller owns manifest validation,
    sharding, durable progress and resume decisions. Metrics written here are
    sample/performance artifacts, not the controller's final completion state.
    """

    def _generation_model_class(self):
        """Select the 7B ReLay backbone without loading its weights.

        Qwen3 overrides this hook to select its own 48-layer MoE implementation.
        """
        from relay.runtime.qwen25.adapter import model_class

        return model_class()

    def _processor_class(self):
        """Select the Qwen2.5 processor; the Qwen3 wrapper overrides this hook."""
        return Qwen2_5OmniProcessor

    def _model_load_options(self):
        """Return extra weight-loading options; Qwen3 can override memory limits."""
        return {}

    def __init__(
        self,
        pretrained: str = "Qwen/Qwen2.5-Omni-7B",
        method: str = "relay",
        device: str | None = "cuda",
        device_map: str | None = "auto",
        batch_size: int | str | None = 1,
        use_cache=True,
        attn_implementation: bool | None = "eager",
        model_dtype: str = "auto",
        disable_audio_output: bool = True,
        local_files_only: bool = True,
        max_num_frames: int | None = None,
        use_custom_video_loader: bool | None = False,
        fps: float | None = None,
        max_image_size: int | None = None,
        system_prompt: str = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech. Please analyze the video carefully and select the most appropriate answer from the given options.",
        CACHE_SAVE_DIR: str | None = None,
        CACHE_LOAD_DIR: str | None = None,
        **kwargs,
    ) -> None:
        """Initialize the shared Qwen evaluation state and install ReLay.

        The wrappers validate supported method/ratio values. This constructor reads
        ReLay settings, requires single-document evaluation and standard A/V inputs,
        loads the selected backbone and matching processor, disables audio generation,
        and installs ReLay plus per-layer token-count hooks. Accelerate supplies the
        worker's logical device and optional distributed model wrapping.

        Output paths and diagnostic filters come from the worker environment. The
        RELAY_* constructor keys describe ReLay settings; the backend translates
        historical profile keys before reaching this constructor. Ratio-specific
        budgets and frame limits are supplied by the resolved upstream profile.

        CACHE_LOAD_DIR/CACHE_SAVE_DIR refer to embedding caches and are rejected
        for ReLay. They are distinct from the encoder-output cache hooks used later
        in generate_until(). Model weights still load when encoder outputs are cached.
        """
        super().__init__()
        is_qwen3 = type(self).__name__ == "Qwen3_Omni"
        requested_method = str(method).strip().lower()
        from relay.core import OMNI_METHODS, canonical_method

        requested_method = canonical_method(requested_method)
        if requested_method == "relay":
            self.evaluation_method = "relay"
        if requested_method not in OMNI_METHODS:
            raise ValueError(
                f"Only ReLay methods are supported: {OMNI_METHODS}; got {requested_method}"
            )
        self.relay_stage_config = {
            k: int(kwargs.pop(arg, default))
            for k, arg, default in (
                ("restore_before", "RELAY_RESTORE_BEFORE", 5),
                ("first_drop", "RELAY_FIRST_DROP", 22),
                ("second_drop", "RELAY_SECOND_DROP", 34),
            )
        }
        self.relay_stage_config["summary_mode"] = kwargs.pop(
            "RELAY_SUMMARY_MODE", "video"
        )
        self.relay_prior_path = kwargs.pop(
            "RELAY_PRIOR_PATH", "configs/priors/avskills_modality_matrix_946_7b.json"
        )
        self.relay_method = (
            requested_method if requested_method in OMNI_METHODS else None
        )
        self.is_relay = self.relay_method is not None
        if self.is_relay:
            if use_custom_video_loader or CACHE_LOAD_DIR or CACHE_SAVE_DIR:
                raise ValueError("ReLay requires fresh standard-loader A/V inputs")
            if int(batch_size) != 1:
                raise ValueError("ReLay requires batch_size=1")
            method = "relay"
            fps = 2 if fps is None else fps
            use_cache = False
            kwargs.setdefault("RELAY_VIDEO_RATIO", 0.17018869459862174)
            kwargs.setdefault("RELAY_AUDIO_RATIO", 0.46801891014620983)
        max_num_frames = (
            (128 if self.is_relay else 768)
            if max_num_frames is None
            else max_num_frames
        )
        self.method = str(method).strip().lower()
        self.compression_method = self.method
        self.compression_config = self._build_compression_config(self.method, kwargs)
        model_cls = self._generation_model_class()
        if str(attn_implementation) != "flash_attention_2":
            raise ValueError("ReLay encoder hooks require flash_attention_2")
        self.cache_save_dir = CACHE_SAVE_DIR if CACHE_SAVE_DIR else None
        self.cache_load_dir = CACHE_LOAD_DIR if CACHE_LOAD_DIR else None
        self.use_custom_video_loader = use_custom_video_loader
        self.fps = fps
        self.encoder_cache_model_id = pretrained
        self.max_image_size = max_image_size
        self.accelerator = Accelerator()
        if self.accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{self.accelerator.local_process_index}")
            self.device_map = f"cuda:{self.accelerator.local_process_index}"
        elif self.accelerator.num_processes == 1 and device_map == "auto":
            self._device = torch.device(f"cuda:{self.accelerator.local_process_index}")
            self.device_map = "auto"
        else:
            self._device = torch.device(f"cuda:{self.accelerator.local_process_index}")
            self.device_map = device_map
        if self.max_image_size and (not self.use_custom_video_loader):
            raise ValueError(
                "max_image_size is only applicable if use_custom_video_loader is True"
            )
        eval_logger.info(
            f"[qwen2_5_omni] model_class={model_cls.__module__}.{model_cls.__name__}"
        )
        eval_logger.info(
            f"[qwen2_5_omni] unified method={self.compression_method} config_keys={sorted(self.compression_config.keys())}"
        )
        if self.cache_save_dir:
            eval_logger.info(f"[EmbedCache] SAVE mode  → {self.cache_save_dir}")
        if self.cache_load_dir:
            eval_logger.info(f"[EmbedCache] LOAD mode  ← {self.cache_load_dir}")
        accelerator = Accelerator()
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        elif accelerator.num_processes == 1 and device_map == "auto":
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = "auto"
        else:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = device_map
        model_dtype_key = str(model_dtype).lower()
        dtype_map = {
            "auto": "auto",
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        torch_dtype = dtype_map.get(model_dtype_key)
        if torch_dtype is None:
            raise ValueError(
                f"Unsupported model_dtype={model_dtype}. Use one of: auto, bfloat16/bf16, float16/fp16, float32/fp32"
            )
        model_cls._tp_plan = [] if model_cls._tp_plan is None else model_cls._tp_plan
        if isinstance(disable_audio_output, str):
            disable_audio_output_flag = disable_audio_output.strip().lower() in {
                "1",
                "true",
                "yes",
                "y",
                "on",
            }
        else:
            disable_audio_output_flag = bool(disable_audio_output)
        if isinstance(local_files_only, str):
            local_files_only_flag = local_files_only.strip().lower() in {
                "1",
                "true",
                "yes",
                "y",
                "on",
            }
        else:
            local_files_only_flag = bool(local_files_only)
        model_config = None
        if disable_audio_output_flag:
            model_config = model_cls.config_class.from_pretrained(
                pretrained, local_files_only=local_files_only_flag
            )
            if hasattr(model_config, "enable_audio_output"):
                model_config.enable_audio_output = False
                eval_logger.info(
                    "disable_audio_output=True: skip loading talker/token2wav modules"
                )
        self._model = model_cls.from_pretrained(
            pretrained,
            config=model_config,
            torch_dtype=torch_dtype,
            device_map=self.device_map,
            attn_implementation=attn_implementation,
            local_files_only=local_files_only_flag,
            **self._model_load_options(),
        ).eval()
        self._model.thinker.compression_method = self.compression_method
        # Install the model-specific ReLay implementation through the common
        # method registry. Token selection/decoder algorithms live in relay/,
        # while this evaluator observes their inputs and writes result artifacts.
        from relay import ReLayConfig, relay as apply_relay

        method_config = dict(self.compression_config)
        if os.environ.get("RELAY_BUDGET_MODE") != "input":
            method_config["prior_path"] = self.relay_prior_path
            if is_qwen3:
                method_config.update(self.relay_stage_config)
        apply_relay(self._model, ReLayConfig(method="relay", parameters=method_config))
        if self.is_relay:
            self._comparison_layer_inputs = []

            def capture_comparison_layer(layer, args, kwargs):
                decoder = self._model.thinker.model
                states = kwargs.get("hidden_states", args[0] if args else None)
                if states is not None and states.shape[1] > 1:
                    self._comparison_layer_inputs.append(
                        {
                            "seq_len": int(states.shape[1]),
                            "audio_tokens": int(
                                getattr(decoder, "relay_audio_token_mask").sum()
                            ),
                            "video_tokens": int(
                                getattr(decoder, "relay_video_token_mask").sum()
                            ),
                        }
                    )

            for layer in self._model.thinker.model.layers:
                layer.register_forward_pre_hook(
                    capture_comparison_layer, with_kwargs=True
                )
        self.processor = self._processor_class().from_pretrained(
            pretrained, local_files_only=local_files_only_flag
        )
        self.max_num_frames = max_num_frames
        self._tokenizer = self.processor.tokenizer
        self._config = self.model.config
        self.batch_size_per_gpu = int(batch_size)
        self.use_cache = use_cache
        self._model.disable_talker()
        self.system_prompt = system_prompt
        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
            ], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            if accelerator.distributed_type == DistributedType.FSDP:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(
                    self.model, evaluation_mode=True
                )
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(
                    f"Using {accelerator.num_processes} devices with data parallelism"
                )
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else:
            self._rank = 0
            self._world_size = 1
        self._perf_records = []
        self._metrics_out_path = None
        metrics_out = os.environ.get("QWEN_OMNI_METRICS_JSONL")
        if metrics_out:
            out_path = Path(metrics_out)
            if self._world_size > 1:
                suffix = out_path.suffix if out_path.suffix else ".jsonl"
                out_path = out_path.with_name(
                    f"{out_path.stem}_rank{self._rank}{suffix}"
                )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            self._metrics_out_path = out_path
        self._pref_result_path = None
        pref_out = os.environ.get("PREF_RESULT_JSONL")
        if pref_out:
            pref_path = Path(pref_out)
            if self._world_size > 1:
                suffix = pref_path.suffix if pref_path.suffix else ".jsonl"
                pref_path = pref_path.with_name(
                    f"{pref_path.stem}_rank{self._rank}{suffix}"
                )
            pref_path.parent.mkdir(parents=True, exist_ok=True)
            self._pref_result_path = pref_path
        self._doc_id_filter = _parse_doc_id_filter_env()
        if self._pref_result_path is None:
            self._pref_result_path = self._metrics_out_path
        self._pref_result_csv_path = None
        if self._pref_result_path is not None:
            self._pref_result_csv_path = self._pref_result_path.with_suffix(".csv")
        self._token_count_csv_path = None
        token_csv_out = os.environ.get("QWEN_OMNI_TOKEN_CSV")
        if token_csv_out:
            token_csv_path = Path(token_csv_out)
            if self._world_size > 1:
                suffix = token_csv_path.suffix if token_csv_path.suffix else ".csv"
                token_csv_path = token_csv_path.with_name(
                    f"{token_csv_path.stem}_rank{self._rank}{suffix}"
                )
            token_csv_path.parent.mkdir(parents=True, exist_ok=True)
            self._token_count_csv_path = token_csv_path
        self._audio_len_debug_path = None
        audio_len_debug_out = os.environ.get("QWEN_AUDIO_LEN_DEBUG_JSONL")
        if audio_len_debug_out:
            audio_debug_path = Path(audio_len_debug_out)
            if self._world_size > 1:
                suffix = (
                    audio_debug_path.suffix if audio_debug_path.suffix else ".jsonl"
                )
                audio_debug_path = audio_debug_path.with_name(
                    f"{audio_debug_path.stem}_rank{self._rank}{suffix}"
                )
            audio_debug_path.parent.mkdir(parents=True, exist_ok=True)
            self._audio_len_debug_path = audio_debug_path

    def _build_compression_config(self, method: str, kwargs: dict) -> dict:
        """Build the shared ReLay encoder/selection configuration.

        RELAY_* keyword overrides are converted to the types expected by the runtime.
        These defaults retain the released wrapper settings; the selected profile
        supplies the actual per-ratio stage budgets through the runtime environment.
        The method parameter is retained in the helper signature but does not select
        an alternative compression method.
        """
        return {
            key: kind(self._pop_arg(kwargs, "RELAY_" + key.upper(), default))
            for key, kind, default in (
                (
                    "encoder_video_calibrate25",
                    lambda x: str(x).lower() in ("true", "1"),
                    False,
                ),
                ("decoder_video_remove_from_layer", int, 0),
                ("decoder_video_drop_multiplier", float, 1.0),
                (
                    "decoder_compensate_video",
                    lambda x: str(x).lower() in ("true", "1"),
                    False,
                ),
                (
                    "decoder_preserve_audio",
                    lambda x: str(x).lower() in ("true", "1"),
                    False,
                ),
                ("video_ratio", float, 0.2),
                ("audio_ratio", float, 0.55),
                ("encoder_ratio_scale", float, 1.4),
                ("grid_in_window", int, 2),
                ("sec_in_audio_window", int, 2),
                (
                    "progressive_drop_layers",
                    str,
                    "16-18-20" if self.relay_method else "15-17-20",
                ),
                ("late_block_layer", int, 24 if self.relay_method else 23),
                ("progressive_schedule", str, "exp" if self.relay_method else "linear"),
            )
        }

    @staticmethod
    def _to_bool(value) -> bool:
        """Normalize a boolean constructor option, including string values."""
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y", "on"}
        return bool(value)

    @staticmethod
    def _pop_arg(kwargs: dict, name: str, default):
        """Consume a constructor keyword without mutating a saved profile mapping."""
        return kwargs.pop(name, default)

    @property
    def config(self):
        """Expose the loaded backbone configuration to the evaluation interface."""
        return self._config

    @property
    def tokenizer(self):
        """Expose the tokenizer belonging to the selected model processor."""
        return self._tokenizer

    @property
    def model(self):
        """Return the underlying model, unwrapping Accelerate when present."""
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        else:
            return self._model

    @property
    def eot_token_id(self):
        """Expose the tokenizer end-of-sequence token used for answer termination."""
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        """Report the wrapper context-length limit to the request interface."""
        return self._max_length

    @property
    def batch_size(self):
        """Report the configured per-worker batch size (ReLay requires one)."""
        return self.batch_size_per_gpu

    @property
    def device(self):
        """Expose this worker's logical torch device."""
        return self._device

    @property
    def rank(self):
        """Expose the local evaluation rank used for output naming."""
        return self._rank

    @property
    def world_size(self):
        """Expose the number of processes managed by this wrapper."""
        return self._world_size

    def loglikelihood(self, requests: list[Instance]) -> list[tuple[float, bool]]:
        """Reject likelihood scoring; this evaluator uses generated MCQ answers."""
        raise NotImplementedError("Loglikelihood is not implemented for Qwen2.5_Omni")

    def flatten(self, input):
        """Flatten one level of visual lists returned by document callbacks."""
        return [item for group in input for item in group]

    def resample_audio(self, audio: np.ndarray, current_sample_rate: int):
        """Resample an audio waveform to the processor sampling rate when needed."""
        if current_sample_rate != 16000 and isinstance(audio, np.ndarray):
            audio = librosa.resample(
                audio, orig_sr=current_sample_rate, target_sr=16000
            ).astype(np.float32)
        return audio

    def _check_if_video_has_audio(self, video_path):
        """Probe a video container for an audio stream before A/V preparation."""
        try:
            clip = VideoFileClip(video_path)
            return clip.audio is not None
        except Exception:
            return True

    def _sync_cuda(self):
        """Synchronize CUDA when available to delimit measured GPU work."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _json_safe(self, value):
        """Convert runtime evidence to JSON-compatible values.

        Small scalar tensors become scalars; larger tensors are represented by
        metadata instead of serializing their full contents. Dataclasses, nested
        containers and public object attributes are converted recursively.
        """
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
        if torch.is_tensor(value):
            if value.numel() == 1:
                return value.detach().cpu().item()
            return {
                "type": "tensor",
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "device": str(value.device),
            }
        if is_dataclass(value):
            return self._json_safe(asdict(value))
        if isinstance(value, dict):
            return {str(k): self._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [self._json_safe(v) for v in value]
        if hasattr(value, "__dict__"):
            return {
                "type": type(value).__name__,
                **{
                    str(k): self._json_safe(v)
                    for k, v in vars(value).items()
                    if not str(k).startswith("_")
                },
            }
        return repr(value)

    def _extract_runtime_stats(self):
        """Read and serialize statistics published by the Qwen thinker runtime."""
        if hasattr(self.model, "thinker") and hasattr(
            self.model.thinker, "runtime_method_stats"
        ):
            stats = self.model.thinker.runtime_method_stats
            if isinstance(stats, dict):
                return self._json_safe(stats)
        return {}

    def _estimate_flops_ratios(self, runtime_stats: dict):
        """Extract runtime ratios, falling back to rough token-based estimates.

        The fallback attention estimate is token_ratio squared, and the total estimate
        is an equal-weight linear/quadratic mixture. These are approximate ratios,
        not measured hardware FLOPs or the explicit decoder TFLOPs accounting below.
        """
        token_ratio = runtime_stats.get("token_ratio")
        attn_ratio = runtime_stats.get("attn_flops_ratio")
        total_ratio = runtime_stats.get("approx_total_flops_ratio")
        input_tokens = (
            runtime_stats.get("input_tokens")
            or runtime_stats.get("input_tokens_before")
            or runtime_stats.get("total_tokens_before_compress")
        )
        kept_tokens = (
            runtime_stats.get("kept_tokens")
            or runtime_stats.get("input_tokens_kept")
            or runtime_stats.get("total_tokens_after_compress")
        )
        if token_ratio is None and input_tokens and kept_tokens:
            token_ratio = float(kept_tokens) / float(input_tokens)
        if token_ratio is None:
            token_ratio = 1.0
        if attn_ratio is None:
            attn_ratio = float(token_ratio) * float(token_ratio)
        if total_ratio is None:
            total_ratio = 0.5 * float(token_ratio) + 0.5 * float(attn_ratio)
        return (float(token_ratio), float(attn_ratio), float(total_ratio))

    def _write_pref_record(self, record: dict):
        """Write an enabled sample JSONL record with evaluation/runtime labels."""
        if self._pref_result_path is None or record.get("type") != "sample":
            return
        from evaluation.common import metric_fields

        if not getattr(self, "_metrics_schema_ready", False):
            if self._pref_result_path.exists():
                temp = self._pref_result_path.with_suffix(".jsonl.tmp")
                with self._pref_result_path.open() as src, temp.open("w") as out:
                    for line in src:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        if row.get("type") == "sample" or "type" not in row:
                            out.write(
                                json.dumps(metric_fields(row), ensure_ascii=False)
                                + "\n"
                            )
                temp.replace(self._pref_result_path)
            self._metrics_schema_ready = True
        with self._pref_result_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(metric_fields(record), ensure_ascii=False) + "\n")

    def _write_audio_len_debug_record(self, record: dict):
        """Append optional audio-length and processor diagnostics as JSONL."""
        if self._audio_len_debug_path is None:
            return
        with self._audio_len_debug_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _write_result_csv_record(self, record: dict):
        """Project one sample record onto the benchmark-result CSV schema."""

        def _round3(value):
            if isinstance(value, (int, float)):
                return round(float(value), 3)
            return value

        def _int_score(value):
            if value is None:
                return None
            try:
                return int(float(value))
            except (TypeError, ValueError):
                return value

        if self._pref_result_csv_path is None:
            return
        if record.get("type") != "sample":
            return
        from evaluation.common import METRIC_CSV_FIELDS

        fieldnames = METRIC_CSV_FIELDS
        row = {key: record.get(key) for key in fieldnames}
        row["score"] = _int_score(row["score"])
        row["ttft_sec"] = _round3(row["ttft_sec"])
        write_header = (
            not self._pref_result_csv_path.exists()
            or self._pref_result_csv_path.stat().st_size == 0
        )
        if not write_header:
            with self._pref_result_csv_path.open(
                encoding="utf-8", newline=""
            ) as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != fieldnames:
                    temp = self._pref_result_csv_path.with_suffix(".csv.tmp")
                    with temp.open("w", encoding="utf-8", newline="") as out:
                        writer = csv.DictWriter(
                            out, fieldnames=fieldnames, extrasaction="ignore"
                        )
                        writer.writeheader()
                        writer.writerows(reader)
                    temp.replace(self._pref_result_csv_path)
        with self._pref_result_csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _write_token_count_record(self, record: dict):
        """Append token-count evidence to the optional token CSV output."""
        if self._token_count_csv_path is None:
            return
        if record.get("type") != "sample":
            return

        def _round3(value):
            if isinstance(value, (int, float)):
                return round(float(value), 3)
            return value

        def _int_score(value):
            if value is None:
                return None
            try:
                return int(float(value))
            except (TypeError, ValueError):
                return value

        fieldnames = [
            "doc_id",
            "task",
            "domain",
            "task_type",
            "sub_category",
            "gt",
            "pred",
            "parsed_pred",
            "score",
            "audio_tokens_before",
            "audio_tokens_after",
            "video_tokens_before",
            "video_tokens_after",
            "av_tokens_before",
            "av_tokens_after",
            "audio_token_ratio",
            "video_token_ratio",
            "av_token_ratio",
        ]
        row = {
            "doc_id": record.get("doc_id"),
            "task": record.get("task"),
            "domain": record.get("domain"),
            "task_type": record.get("task_type"),
            "sub_category": record.get("sub_category"),
            "gt": record.get("gt"),
            "pred": record.get("pred"),
            "parsed_pred": record.get("parsed_pred"),
            "score": _int_score(record.get("score")),
            "audio_tokens_before": record.get("audio_tokens_before"),
            "audio_tokens_after": record.get("audio_tokens_after"),
            "video_tokens_before": record.get("video_tokens_before"),
            "video_tokens_after": record.get("video_tokens_after"),
            "av_tokens_before": record.get("av_tokens_before"),
            "av_tokens_after": record.get("av_tokens_after"),
            "audio_token_ratio": _round3(record.get("audio_token_ratio")),
            "video_token_ratio": _round3(record.get("video_token_ratio")),
            "av_token_ratio": _round3(record.get("av_token_ratio")),
        }
        write_header = not self._token_count_csv_path.exists()
        with self._token_count_csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _build_task_result_fields(self, task, doc, raw_pred):
        """Parse the answer and attach benchmark-specific ground truth/metadata.

        AVUT, WorldSense and OmniVideoBench use their own answer parsers and ID
        conventions. Additional diagnostic/compatibility task branches are retained.
        The outer backend requires a real score for a benchmark result; this helper
        does not decide condition completion or merge category accuracy.

        In this integration, lmms_tasks.process_results() validates the response
        against the durable document record and reads its saved score; it does
        not reparse the answer. lmms_tasks.aggregate() computes category-macro
        accuracy from those scores. Therefore the backend still needs this
        per-document parser/scorer before it can persist a completed result.
        generate_until() also uses these fields for its sample JSONL/CSV output.
        LV-OmniBench and VideoMME scoring are not supported by this helper.
        """
        fields = {
            "raw_pred": raw_pred,
            "parsed_pred": None,
            "gt": doc.get("answer"),
            "score": None,
        }
        try:
            if task.startswith("observ1_videomarathon"):
                from scripts.videomarathon_observ1_data import result_fields

                fields.update(result_fields(doc, raw_pred))
            elif task == "avskills_attention" or task.startswith("avskills_heads_"):
                fields.update(
                    question_id=doc["QA_id"],
                    gt=None,
                    score=None,
                    parsed_pred=raw_pred,
                    task_category="instruction_attention_diagnostic",
                )
            elif task.startswith("omnivideobench"):
                from evaluation.tasks.omnivideobench.utils import parse_answer

                parsed_pred = parse_answer(raw_pred)
                fields.update(
                    parsed_pred=parsed_pred,
                    gt=doc["answer"],
                    score=float(parsed_pred == doc["answer"]),
                    question_id=doc["index"],
                    domain=doc["audio_type"],
                    audio_class=doc["audio_type"],
                    duration=doc["duration_sec"],
                )
            elif task.startswith("avut"):
                from evaluation.tasks.avut.utils import parse_answer, task_map

                parsed_pred = parse_answer(raw_pred)
                gt = doc.get("answer")
                raw_task = doc.get("task_type", "unknown")
                fields.update(
                    {
                        "parsed_pred": parsed_pred,
                        "gt": gt,
                        "score": 1.0 if parsed_pred == gt else 0.0,
                        "task_type_mapped": task_map.get(raw_task, "UNKNOWN"),
                        "question_id": doc.get("QA_id", doc.get("question_id")),
                    }
                )
            elif task.startswith("worldsense"):
                from evaluation.tasks.worldsense.utils import (
                    parse_multi_choice_response,
                )

                options = doc.get("candidates", [])
                if len(options) == 3:
                    all_choices = ["A", "B", "C"]
                    option_list = {
                        "A": options[0][3:],
                        "B": options[1][3:],
                        "C": options[2][3:],
                    }
                else:
                    all_choices = ["A", "B", "C", "D"]
                    option_list = {
                        "A": options[0][3:],
                        "B": options[1][3:],
                        "C": options[2][3:],
                        "D": options[3][3:],
                    }
                parsed_pred = parse_multi_choice_response(
                    raw_pred, all_choices, option_list
                )
                gt = doc.get("answer")
                fields.update(
                    {
                        "parsed_pred": parsed_pred,
                        "gt": gt,
                        "score": 1.0 if parsed_pred == gt else 0.0,
                        "question_id": doc.get("index"),
                        "task_type": doc.get("task_type"),
                        "task_domain": doc.get("task_domain"),
                        "domain": doc.get("domain"),
                        "duration": doc.get("duration"),
                        "audio_class": doc.get("audio_class"),
                    }
                )
        except Exception as e:
            eval_logger.warning(f"[{task}] failed to build parsed result fields: {e}")
        return fields

    def _log_perf_summary(self):
        """Log aggregate timing/performance statistics collected by this wrapper."""
        if not self._perf_records:
            return
        latencies = [
            r["latency_sec"]
            for r in self._perf_records
            if r.get("latency_sec") is not None
        ]
        llm_latencies = [
            r["llm_latency_sec"]
            for r in self._perf_records
            if r.get("llm_latency_sec") is not None
        ]
        ttfts = [
            r["ttft_sec"] for r in self._perf_records if r.get("ttft_sec") is not None
        ]
        prefills = [
            r["prefill_sec"]
            for r in self._perf_records
            if r.get("prefill_sec") is not None
        ]
        decodes = [
            r["decode_sec"]
            for r in self._perf_records
            if r.get("decode_sec") is not None
        ]
        mem_allocs = [
            r["mem_allocated"]
            for r in self._perf_records
            if r.get("mem_allocated") is not None
        ]
        mem_reserves = [
            r["mem_reserved"]
            for r in self._perf_records
            if r.get("mem_reserved") is not None
        ]
        flops = [
            r["attn_flops_ratio"]
            for r in self._perf_records
            if r.get("attn_flops_ratio") is not None
        ]
        totals = [
            r["approx_total_flops_ratio"]
            for r in self._perf_records
            if r.get("approx_total_flops_ratio") is not None
        ]
        model_latencies = [
            r["model_latency_sec"]
            for r in self._perf_records
            if r.get("model_latency_sec") is not None
        ]

        def _avg(values):
            return sum(values) / len(values) if values else None

        avg_latency = _avg(latencies)
        avg_llm_latency = _avg(llm_latencies)
        avg_model_latency = _avg(model_latencies)
        avg_ttft = _avg(ttfts)
        avg_prefill = _avg(prefills)
        avg_decode = _avg(decodes)
        avg_mem_alloc = _avg(mem_allocs)
        avg_mem_reserved = _avg(mem_reserves)
        max_mem_alloc = max(mem_allocs) if mem_allocs else None
        max_mem_reserved = max(mem_reserves) if mem_reserves else None
        avg_flops = _avg(flops)
        avg_total = _avg(totals)
        eval_logger.info(
            f"ttft={(avg_ttft if avg_ttft is not None else float('nan')):.4f}s"
        )
        summary = {
            "type": "summary",
            "n": len(self._perf_records),
            "latency_sec_avg": avg_latency,
            "llm_latency_sec_avg": avg_llm_latency,
            "model_latency_sec_avg": avg_model_latency,
            "ttft_sec_avg": avg_ttft,
            "prefill_sec_avg": avg_prefill,
            "decode_sec_avg": avg_decode,
            "latency": avg_latency,
            "per_example_latency": avg_latency,
            "profiling_time": avg_llm_latency,
            "prefill_latency": avg_prefill,
            "decode_latency": avg_decode,
            "mem_alloc_avg_gb": avg_mem_alloc,
            "mem_alloc_max_gb": max_mem_alloc,
            "mem_reserved_avg_gb": avg_mem_reserved,
            "mem_reserved_max_gb": max_mem_reserved,
            "attn_flops_ratio": avg_flops,
            "approx_total_flops_ratio": avg_total,
        }
        self._write_pref_record(summary)

    def generate_until(self, requests: list[Instance]) -> list[str]:
        """Prepare Qwen multimodal inputs, generate MCQ answers and record evidence.

        Each request contains prompt, generation kwargs, a visual callback, document
        index, task name and split. The collator restores original request order after
        processing. ReLay uses batch size one, one answer token and one beam.

        Input paths:
            Online: decode media, run the processor, then execute the encoders.
            Encoder cache: feature API hooks restore stored encoder outputs; ordinary
                preprocessing can still run unless direct mode is enabled.
            Direct encoder cache: restore document-indexed processor inputs and encoder
                payloads, bypassing media decoding and processor execution.
            Embedding-cache branches are retained for compatibility, but ReLay
                construction rejects embedding-cache input/output directories.

        Cache selection here is controlled by the effective OMNI_ENCODER_CACHE_*
        environment settings, not merely by a CLI argument being present. This method
        calls helpers in relay.cache.encoder_cache; those helpers own tensor loading,
        cache validation and feature API interception. ReLay selection and decoder
        execution still run after cached encoder features are restored.

        The method captures timing, peak memory, encoder calls, input hashes, retained
        token counts and decoder-cost evidence, then writes sample JSONL/CSV records
        and attaches runtime_metrics to requests when available. Timing scopes differ
        for online, cached and direct-cached execution and are labeled in the record.

        Failures must remain visible to the outer backend/controller. In particular,
        automatic retries are not performed here. LV-OmniBench is unsupported
        by this entry point. Optional failure-evidence branches and the
        outer durable document records have different responsibilities. A returned
        empty answer must not be interpreted by the backend as a successful result.
        """
        if any(request.args[4] == "lvomnibench" for request in requests):
            raise ValueError(
                "LV-OmniBench is not supported by this evaluation entry point"
            )
        res = []
        current_use_audio = False
        self._perf_records = []
        perf_outputs = []

        def _collate(x):
            toks = self.tokenizer.encode(x[0])
            return (-len(toks), x[0])

        pbar = tqdm(
            total=len(requests), disable=self.rank != 0, desc="Model Responding"
        )
        re_ords = utils.Collator(
            [reg.args for reg in requests], _collate, grouping=True
        )
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        for chunk in chunks:
            timer = GenerationLatencyTimer(self._sync_cuda)
            timer.start_total()
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
            task = task[0]
            max_video_frames = int(self.max_num_frames)
            split = split[0]
            _doc_ids_int = []
            for _id in doc_id:
                try:
                    _doc_ids_int.append(int(_id))
                except (TypeError, ValueError):
                    _doc_ids_int.append(None)
            if self._doc_id_filter is not None and (
                not any((_id in self._doc_id_filter for _id in _doc_ids_int))
            ):
                res.extend([""] * len(doc_id))
                for _context in contexts:
                    perf_outputs.append(
                        {
                            "context": _context,
                            "skipped_by_doc_id_filter": True,
                            "runtime_stats": {},
                        }
                    )
                pbar.update(len(doc_id))
                continue
            if os.environ.get("OMNI_EVAL_DOC_LOG") == "1":
                print(f"[EvalDoc] {task}/{_doc_ids_int[0]}", flush=True)
            # Direct-cache mode resolves source document identity before any
            # visual callback, preventing unnecessary media reads on that path.
            _direct_cache = None
            _prep_marks = []

            def _prep_mark(label):
                if (
                    os.environ.get("OMNI_CACHED_PERF") == "1"
                    and _direct_cache is not None
                ):
                    _prep_marks.append((label, time.perf_counter()))

            _direct_inputs = None
            if os.environ.get("OMNI_ENCODER_CACHE_DIRECT") == "1":
                if len(doc_id) != 1 or not os.environ.get("OMNI_ENCODER_CACHE_DIR"):
                    raise ValueError(
                        "Direct encoder cache requires one document and cache root"
                    )
                from relay.cache.encoder_cache import prepare_direct, resolve_document

                _source_cache_task, _source_cache_id = resolve_document(
                    os.environ["OMNI_ENCODER_CACHE_DIR"],
                    task,
                    self.task_dict[task][split][doc_id[0]],
                    _doc_ids_int[0],
                )
                _direct_cache, _direct_inputs = prepare_direct(
                    self.model.thinker,
                    os.environ["OMNI_ENCODER_CACHE_DIR"],
                    self.encoder_cache_model_id,
                    _source_cache_task,
                    _source_cache_id,
                    self.tokenizer,
                    contexts[0],
                    self.system_prompt,
                    self.fps,
                    max_video_frames,
                )
                _prep_mark("cache_prompt_validation")
                visuals = []
            else:
                visuals = [
                    doc_to_visual[0](self.task_dict[task][split][ids]) for ids in doc_id
                ]
                visuals = self.flatten(visuals)
            gen_kwargs = all_gen_kwargs[0]
            until = [self.tokenizer.decode(self.eot_token_id)]
            if "until" in gen_kwargs:
                until = gen_kwargs.pop("until")
                if isinstance(until, str):
                    until = [until]
                elif not isinstance(until, list):
                    raise ValueError(
                        f"Expected `gen_kwargs['until']` to be of type Union[str,list] but got {type(until)}"
                    )
            _preloaded = None
            _current_doc_id = _doc_ids_int[0] if _doc_ids_int else None
            _cache_task = task
            _cache_doc_id = _current_doc_id
            if (
                task == "worldsense_daily_life"
                or (
                    task.startswith("worldsense")
                    and os.environ.get("OMNI_BUILD_ENCODER_SCORES") == "1"
                )
            ) and _current_doc_id is not None:
                try:
                    _cache_doc = self.task_dict[task][split][_current_doc_id]
                    _cache_task = "worldsense"
                    _cache_doc_id = int(_cache_doc.get("index", _current_doc_id))
                except Exception:
                    _cache_task = "worldsense"
            if hasattr(self.model, "thinker"):
                self.model.thinker.current_doc_id = _current_doc_id
                if hasattr(self, "_comparison_layer_inputs"):
                    self._comparison_layer_inputs.clear()
                    self.model.thinker._omni_early_costs = {}
            message = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": self.system_prompt}],
                }
            ]
            current_use_audio = False
            for i, context in enumerate(contexts):
                if len(visuals) > 0:
                    visual = visuals[i] if i < len(visuals) else None
                    if isinstance(visual, str) and visual.endswith(
                        (".mp4", ".avi", ".mov")
                    ):
                        current_use_audio = self._check_if_video_has_audio(visual)
                        if self.use_custom_video_loader:
                            source_video_path = visual
                            visual = read_video_pyav_base64(
                                visual,
                                num_frm=max_video_frames,
                                fps=self.fps,
                                img_format="JPEG",
                                max_image_size=self.max_image_size,
                            )
                            with av.open(source_video_path) as timing_container:
                                timing_stream = timing_container.streams.video[0]
                                if timing_stream.frames and timing_stream.average_rate:
                                    source_duration = timing_stream.frames / float(
                                        timing_stream.average_rate
                                    )
                                elif timing_stream.duration is not None:
                                    source_duration = float(
                                        timing_stream.duration * timing_stream.time_base
                                    )
                                else:
                                    raise ValueError(
                                        "Video duration is required for sampled frame timestamps"
                                    )
                            sampled_frame_fps = len(visual) / source_duration
                            image_contents = [
                                f"data:image/jpeg;base64,{x}" for x in visual
                            ]
                            message.append(
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "video",
                                            "video": image_contents,
                                            "fps": sampled_frame_fps,
                                        },
                                        {"type": "text", "text": context},
                                    ],
                                }
                            )
                        else:
                            message.append(
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "video",
                                            "video": visual,
                                            "max_frames": max_video_frames,
                                            **(
                                                {"fps": float(self.fps)}
                                                if self.fps is not None
                                                else {}
                                            ),
                                        },
                                        {"type": "text", "text": context},
                                    ],
                                }
                            )
                    elif isinstance(visual, Image.Image):
                        message.append(
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "image": visual},
                                    {"type": "text", "text": context},
                                ],
                            }
                        )
                    elif isinstance(visual, dict):
                        current_use_audio = True
                        audio = self.resample_audio(
                            visual["array"], visual["sampling_rate"]
                        )
                        audio_splits = split_audio(audio, 4800000)
                        single_message = {"role": "user", "content": []}
                        for audio_chunk in audio_splits:
                            single_message["content"].append(
                                {"type": "audio", "audio": audio_chunk}
                            )
                        single_message["content"].append(
                            {"type": "text", "text": context}
                        )
                        message.append(single_message)
                    elif isinstance(visual, (list, tuple)) and all(
                        (isinstance(v, Image.Image) for v in visual)
                    ):
                        single_message = {"role": "user", "content": []}
                        for v in visual:
                            single_message["content"].append(
                                {"type": "image", "image": v}
                            )
                        single_message["content"].append(
                            {"type": "text", "text": context}
                        )
                        message.append(single_message)
                    elif isinstance(visual, (list, tuple)) and all(
                        (isinstance(v, dict) for v in visual)
                    ):
                        current_use_audio = True
                        for v in visual:
                            audio = self.resample_audio(v["array"], v["sampling_rate"])
                            audio_splits = split_audio(audio, 4800000)
                            single_message = {"role": "user", "content": []}
                            for audio_chunk in audio_splits:
                                single_message["content"].append(
                                    {"type": "audio", "audio": audio_chunk}
                                )
                            single_message["content"].append(
                                {"type": "text", "text": context}
                            )
                            message.append(single_message)
                    else:
                        raise ValueError(f"Unknown visual type: {type(visual)}")
                else:
                    message.append(
                        {"role": "user", "content": [{"type": "text", "text": context}]}
                    )
            _use_embed_cache_load = bool(self.cache_load_dir)
            _skip_mm_processing = False
            if _use_embed_cache_load and _current_doc_id is not None:
                from relay.cache.embed_cache import cache_exists as _cache_exists

                _skip_mm_processing = _cache_exists(
                    self.cache_load_dir, _cache_task, _cache_doc_id
                )
            if _direct_cache is not None:
                current_use_audio = _direct_cache["metadata"]["use_audio_in_video"]
                text = ""
                audios, images, videos = ([], [], [])
                video_kwargs = {}
            elif _skip_mm_processing:
                from relay.cache.embed_cache import (
                    load_embed_cache as _load_embed_cache,
                )

                _ref_emb = self.model.thinker.get_input_embeddings()
                _preloaded = _load_embed_cache(
                    self.cache_load_dir,
                    _cache_task,
                    _cache_doc_id,
                    device=self._device,
                    dtype=_ref_emb.weight.dtype,
                )
                if task.lower().startswith("worldsense"):
                    validate_cached_video_frames(
                        _preloaded.get("video_grid_thw"),
                        max_video_frames,
                        int(
                            getattr(
                                self.processor.image_processor, "temporal_patch_size", 2
                            )
                        ),
                    )
                self.model.thinker._preloaded_embed_cache = _preloaded
                _text_only_msg = [
                    {
                        "role": m["role"],
                        "content": [
                            item for item in m["content"] if item.get("type") == "text"
                        ],
                    }
                    for m in message
                    if any((item.get("type") == "text" for item in m["content"]))
                ]
                text = self.processor.apply_chat_template(
                    _text_only_msg, add_generation_prompt=True, tokenize=False
                )
                audios, images, videos = ([], [], [])
                video_kwargs = {}
            else:
                text = self.processor.apply_chat_template(
                    message, add_generation_prompt=True, tokenize=False
                )
                audios, images, videos, video_kwargs = process_mm_info(
                    message,
                    use_audio_in_video=current_use_audio,
                    return_video_kwargs=True,
                )
            if hasattr(self.model, "thinker"):
                self.model.thinker.compression_method = self.compression_method
                self.model.thinker.compression_config = self.compression_config
                if videos:
                    first_video = videos[0]
                    if hasattr(first_video, "shape"):
                        self.model.thinker.nframes = int(first_video.shape[0])
                    elif isinstance(first_video, (list, tuple)):
                        self.model.thinker.nframes = len(first_video)
                if self.cache_save_dir:
                    self.model.thinker.embed_cache_mode = "save"
                    self.model.thinker.embed_cache_dir = self.cache_save_dir
                    self.model.thinker.embed_cache_task = _cache_task
                    self.model.thinker.embed_cache_doc_id = _cache_doc_id
                elif _use_embed_cache_load:
                    self.model.thinker.embed_cache_mode = "load"
                    self.model.thinker.embed_cache_dir = self.cache_load_dir
                    self.model.thinker.embed_cache_task = _cache_task
                    self.model.thinker.embed_cache_doc_id = _cache_doc_id
                else:
                    self.model.thinker.embed_cache_mode = None
            processor_kwargs = {
                "text": text,
                "audio": audios or None,
                "images": images or None,
                "videos": videos or None,
                "return_tensors": "pt",
                "padding": True,
                "use_audio_in_video": current_use_audio,
            }
            # ReLay preserves full audio for every supported model and task.
            audio_truncation = False
            processor_kwargs["audio_kwargs"] = {
                **processor_kwargs.get("audio_kwargs", {}),
                "truncation": False,
            }
            audio_truncation_false = True
            if videos:
                processor_kwargs.update(
                    processor_video_timing(video_kwargs, len(videos))
                )
            if (
                _skip_mm_processing
                and os.environ.get("QWEN_OMNI_REQUIRE_ALIGNED_AV_TIMESTAMPS") == "1"
            ):
                raise ValueError(
                    "Aligned A/V evaluation requires fresh encoder inputs; legacy cache timestamps are unverified"
                )
            sampled_video_fps = processor_kwargs.get("fps")
            inputs = (
                _direct_inputs
                if _direct_inputs is not None
                else self.processor(**processor_kwargs)
            )
            _prep_mark("message_and_processor_setup")
            processor_audio_tokens = int(
                (inputs.input_ids == self.model.thinker.config.audio_token_id).sum()
            )
            processor_video_tokens = int(
                (inputs.input_ids == self.model.thinker.config.video_token_id).sum()
            )
            if (
                videos
                and current_use_audio
                and (audios is not None)
                and len(audios)
                and (processor_audio_tokens == 0)
            ):
                raise RuntimeError(
                    "Video audio was loaded but processor emitted zero audio tokens"
                )
            _input_audit = {
                "video_timing_version": (
                    VIDEO_TIMING_VERSION
                    if not _skip_mm_processing
                    else "legacy_cache_unverified"
                ),
                "sampled_video_fps": sampled_video_fps,
                "audio_token_count": processor_audio_tokens,
                "video_token_count": processor_video_tokens,
                "use_audio_in_video": current_use_audio,
                "system_prompt_sha256": hashlib.sha256(
                    self.system_prompt.encode()
                ).hexdigest(),
                "audio_truncation": audio_truncation,
                "processor_inputs": {},
            }
            for _key, _value in inputs.items():
                if torch.is_tensor(_value):
                    assert (
                        _value.device.type == "cpu"
                    ), "Input audit must precede CUDA transfer"
                    _bytes = (
                        _value.detach()
                        .contiguous()
                        .reshape(-1)
                        .view(torch.uint8)
                        .numpy()
                        .tobytes()
                    )
                    _input_audit["processor_inputs"][_key] = {
                        "shape": list(_value.shape),
                        "dtype": str(_value.dtype),
                        "sha256": hashlib.sha256(_bytes).hexdigest(),
                    }
                else:
                    _input_audit["processor_inputs"][_key] = self._json_safe(_value)
            if (
                os.environ.get("AVSKILLS_DELTA_REFERENCE") == "1"
                or os.environ.get("AVSKILLS_HIDDEN_DELTA") == "1"
            ):
                self._model.thinker.model._hidden_delta_input_audit = _input_audit
            _prep_mark("input_audit")
            audio_token_id = getattr(self.model.config, "audio_token_id", None)
            video_token_id = getattr(self.model.config, "video_token_id", None)
            ids = inputs["input_ids"][0]
            if "attention_mask" in inputs:
                ids = ids[inputs["attention_mask"][0].bool()]
            if self._audio_len_debug_path is not None:
                try:
                    audio_token_id = getattr(self.model.config, "audio_token_id", None)
                    audio_lengths = [len(a) for a in audios] if audios else []
                    audio_secs = [float(n / 16000.0) for n in audio_lengths]
                    feature_attention_sum = (
                        inputs["feature_attention_mask"].sum(-1).detach().cpu().tolist()
                        if "feature_attention_mask" in inputs
                        else None
                    )
                    audio_slots = (
                        int((inputs["input_ids"] == audio_token_id).sum().item())
                        if audio_token_id is not None and "input_ids" in inputs
                        else None
                    )
                    self._write_audio_len_debug_record(
                        {
                            "type": "audio_len_debug",
                            "method": self.compression_method,
                            "task": task,
                            "doc_id": _current_doc_id,
                            "use_audio_in_video": bool(current_use_audio),
                            "skip_mm_processing": bool(_skip_mm_processing),
                            "audio_truncation_false": bool(audio_truncation_false),
                            "raw_audio_samples": audio_lengths,
                            "raw_audio_sec": audio_secs,
                            "input_ids_shape": (
                                list(inputs["input_ids"].shape)
                                if "input_ids" in inputs
                                else None
                            ),
                            "input_features_shape": (
                                list(inputs["input_features"].shape)
                                if "input_features" in inputs
                                else None
                            ),
                            "feature_attention_sum": feature_attention_sum,
                            "audio_slots": audio_slots,
                            "video_grid_thw": self._json_safe(
                                inputs.get("video_grid_thw")
                            ),
                            "video_second_per_grid": self._json_safe(
                                inputs.get("video_second_per_grid")
                            ),
                        }
                    )
                except Exception as e:
                    eval_logger.warning(
                        f"[AUDIO_LEN_DEBUG] failed to write record: {e}"
                    )
            _prep_mark("auxiliary_input_analysis")
            if self.device_map == "auto":
                inputs = inputs.to("cuda").to(self.model.dtype)
            else:
                inputs = inputs.to(self.model.device).to(self.model.dtype)
            _prep_mark("device_transfer")
            if _preloaded is not None:
                inputs["input_ids"] = _preloaded["input_ids"].to(self._device)
                if _preloaded.get("attention_mask") is not None:
                    inputs["attention_mask"] = _preloaded["attention_mask"].to(
                        self._device
                    )
            total_input_tokens = int(inputs.input_ids.shape[1])
            # Feature-cache hooks sit at the encoder API boundary. They do not
            # cache ReLay selections or LLM predictions, which remain per request.
            encoder_cache_root = os.environ.get("OMNI_ENCODER_CACHE_DIR")
            if encoder_cache_root:
                from relay.cache.encoder_cache import install, build

                install(
                    self.model.thinker,
                    encoder_cache_root,
                    self.encoder_cache_model_id,
                    os.environ.get("OMNI_ENCODER_CACHE_MODE", "readwrite"),
                )
                if os.environ.get("OMNI_ENCODER_CACHE_BUILD_ONLY") == "1":
                    build(
                        self.model.thinker,
                        inputs,
                        _cache_task,
                        _cache_doc_id,
                        dict(
                            model=self.encoder_cache_model_id,
                            fps=self.fps,
                            max_num_frames=max_video_frames,
                            use_audio_in_video=current_use_audio,
                            purpose="encoder_cache_only_unscored",
                        ),
                    )
                    res.extend([""] * len(doc_id))
                    perf_outputs.append(
                        {
                            "context": contexts[0],
                            "encoder_cache_only": True,
                            "runtime_stats": {},
                        }
                    )
                    pbar.update(len(doc_id))
                    continue
            if "max_new_tokens" not in gen_kwargs:
                gen_kwargs["max_new_tokens"] = 1
            if "temperature" not in gen_kwargs:
                gen_kwargs["temperature"] = 0
            if "top_p" not in gen_kwargs:
                gen_kwargs["top_p"] = None
            if "num_beams" not in gen_kwargs:
                gen_kwargs["num_beams"] = 1
            if self.is_relay and (
                gen_kwargs["max_new_tokens"] != 1 or gen_kwargs["num_beams"] != 1
            ):
                raise ValueError("ReLay requires max_new_tokens=1 and num_beams=1")
            pad_token_id = self.tokenizer.pad_token_id
            _prep_mark("compression_and_generation_setup")
            if os.environ.get("OMNI_EVIDENCE_EXPERIMENT") == "1":
                if len(doc_id) != 1:
                    raise ValueError("Evidence experiments require batch_size=1")
                evidence_doc = self.task_dict[task][split][doc_id[0]]
                evidence_qid = evidence_doc.get(
                    "QA_id", evidence_doc.get("question_id", evidence_doc.get("index"))
                )
                if evidence_qid is None:
                    raise ValueError("Missing evidence question ID")
                import hashlib as evidence_hashlib

                os.environ["OMNI_EVIDENCE_QUESTION_ID"] = str(evidence_qid)
                os.environ["OMNI_EVIDENCE_CONTEXT_SHA256"] = evidence_hashlib.sha256(
                    contexts[0].encode()
                ).hexdigest()
                evidence_text_ids = inputs.input_ids[0][
                    (inputs.input_ids[0] != self.model.thinker.config.audio_token_id)
                    & (inputs.input_ids[0] != self.model.thinker.config.video_token_id)
                ].tolist()

                def _evidence_key(token):
                    token = int(token)
                    cache = getattr(self, "_evidence_token_descriptions", None)
                    if cache is None:
                        cache = {}
                        self._evidence_token_descriptions = cache
                    if token not in cache:
                        cache[token] = dict(
                            token_id=token,
                            token=self.tokenizer.convert_ids_to_tokens(token),
                            decoded=self.tokenizer.decode([token]),
                        )
                    return cache[token]

                if (
                    self.relay_method == "relay"
                    and len(self.model.thinker.model.layers) == 28
                ) and os.environ.get("OMNI_INPUT_PREP_FAST") == "1":
                    os.environ["OMNI_EVIDENCE_TEXT_KEYS"] = json.dumps(
                        [_evidence_key(t) for t in evidence_text_ids],
                        ensure_ascii=False,
                    )
                else:
                    os.environ["OMNI_EVIDENCE_TEXT_KEYS"] = json.dumps(
                        [
                            {
                                "token_id": int(token),
                                "token": self.tokenizer.convert_ids_to_tokens(
                                    int(token)
                                ),
                                "decoded": self.tokenizer.decode([int(token)]),
                            }
                            for token in evidence_text_ids
                        ],
                        ensure_ascii=False,
                    )
            _prep_mark("evidence_metadata")
            if os.environ.get("OMNI_L21_AUDIO_TARGETS"):
                if len(doc_id) != 1:
                    raise ValueError("Matched L21 audio budget requires batch_size=1")
                _l21_doc = self.task_dict[task][split][doc_id[0]]
                _l21_qid = _l21_doc.get("QA_id", _l21_doc.get("question_id"))
                if _l21_qid is None:
                    raise ValueError("Missing AVUT question ID")
                os.environ["OMNI_L21_TARGET_QUESTION_ID"] = str(_l21_qid)
                import hashlib as _l21_hashlib

                os.environ["OMNI_L21_CONTEXT_SHA256"] = _l21_hashlib.sha256(
                    contexts[0].encode()
                ).hexdigest()
            if hasattr(self.model, "thinker"):
                self.model.thinker._selection_text_groups = None
            single_selection = bool(
                os.environ.get("OMNI_SINGLE_LAYER_SELECTION", "").strip()
            )
            if single_selection:
                raise ValueError(
                    "Experimental single-layer selection is not included in this ReLay release"
                )
            _require_online_encoders = (
                os.environ.get("QWEN_OMNI_REQUIRE_ONLINE_ENCODERS") == "1"
            )
            _encoder_forward_calls = {"audio": 0, "video": 0}
            _encoder_audit_handles = []
            from relay.budget.prefill_flops import PrefillFlopsCapture

            _prefill_flops_capture = PrefillFlopsCapture(self.model.thinker)
            try:
                if _require_online_encoders:
                    assert (
                        not self.cache_load_dir
                        and (not self.cache_save_dir)
                        and (_preloaded is None)
                    ), "Online TTFT forbids embedding cache"
                prompt_token_count = (
                    int(inputs.input_ids.numel()) if hasattr(inputs, "input_ids") else 0
                )
                timing_streamer = GenerationTimingStreamer(
                    self._sync_cuda, prompt_token_count=prompt_token_count
                )
                if _require_online_encoders:

                    def _audit_encoder(
                        name,
                        timer=timer,
                        timing_streamer=timing_streamer,
                        encoder_forward_calls=_encoder_forward_calls,
                    ):

                        def record(module, args, output):
                            assert (
                                timer.model_start_time is not None
                            ), "Encoder ran before TTFT timer"
                            assert (
                                timing_streamer.first_generated_token_time is None
                            ), "Encoder ran after first token"
                            encoder_forward_calls[name] += 1

                        return record

                    for name, module in (
                        ("audio", self.model.thinker.audio_tower),
                        ("video", self.model.thinker.visual),
                    ):
                        _encoder_audit_handles.append(
                            module.register_forward_hook(_audit_encoder(name))
                        )
                if hasattr(self, "_time_answer_observer"):
                    self._time_answer_observer.begin(inputs.input_ids)
                if (
                    self.relay_method == "relay"
                    and len(self.model.thinker.model.layers) == 28
                ) and os.environ.get("OMNI_ROPE_CHUNKS_FAST") == "1":
                    from relay.optimizations.runtime_optimizations import (
                        install_fast_chunks,
                    )

                    install_fast_chunks(self.model.thinker)
                _cached_perf = os.environ.get("OMNI_CACHED_PERF") == "1"
                _cached_perf_boundary = {}
                _cached_perf_handle = None
                if _cached_perf or _require_online_encoders:
                    if _cached_perf and _direct_cache is None:
                        raise ValueError(
                            "OMNI_CACHED_PERF requires direct encoder cache"
                        )

                    def _capture_llm_entry(module, args):
                        if not _cached_perf_boundary:
                            self._sync_cuda()
                            _cached_perf_boundary["time"] = time.perf_counter()
                            if _cached_perf:
                                _prep_mark("generate_to_first_decoder_layer")

                    _cached_perf_handle = self.model.thinker.model.layers[
                        0
                    ].register_forward_pre_hook(_capture_llm_entry)
                _prep_mark("generation_observers_and_checks")
                timer.start_model()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                cont = self.model.generate(
                    **inputs,
                    return_audio=False,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=pad_token_id,
                    do_sample=gen_kwargs["temperature"] > 0,
                    temperature=gen_kwargs["temperature"],
                    top_p=gen_kwargs["top_p"],
                    num_beams=gen_kwargs["num_beams"],
                    thinker_max_new_tokens=gen_kwargs["max_new_tokens"],
                    use_cache=self.use_cache,
                    use_audio_in_video=current_use_audio,
                    thinker_do_sample=False,
                    streamer=timing_streamer,
                )
                if isinstance(cont, tuple):
                    cont = cont[0]
                timer.finish_model()
                _generate_peak_alloc = (
                    torch.cuda.max_memory_allocated() / 1024**3
                    if torch.cuda.is_available()
                    else None
                )
                _generate_peak_reserved = (
                    torch.cuda.max_memory_reserved() / 1024**3
                    if torch.cuda.is_available()
                    else None
                )
                if _require_online_encoders:
                    assert all(
                        _encoder_forward_calls.values()
                    ), "Online AV TTFT requires real audio and video encoder execution"
                    assert (
                        timing_streamer.first_generated_token_time is not None
                    ), "Missing first generated token timestamp"
            except Exception as e:
                if task == "lvomnibench" and (
                    isinstance(e, torch.cuda.OutOfMemoryError)
                    or "cuda out of memory" in str(e).lower()
                ):
                    raise
                if os.environ.get("RELAY_BUDGET_MODE") == "input":
                    # Let the controller preserve the original error/traceback.
                    raise
                self._last_generation_error = e
                eval_logger.exception(f"Error {e} in generating")
                if os.environ.get("OMNI_BOUNDARY_OOM_ZERO_NO_RETRY") == "1" and (
                    isinstance(e, torch.OutOfMemoryError)
                    or "CUDA out of memory" in str(e)
                ):
                    failed_doc = self.task_dict[task][split][doc_id[0]]
                    fields = self._build_task_result_fields(task, failed_doc, "")
                    target_sha256 = (
                        json.loads(os.environ.get("RELAY_FIXED_BUDGET", "{}"))
                        .get("target", {})
                        .get("sha256")
                    )
                    failed_record = dict(
                        fields,
                        type="sample",
                        task=task,
                        doc_id=doc_id[0],
                        method=self.compression_method,
                        model=getattr(self, "pretrained", None),
                        context=context,
                        score=0,
                        raw_pred="",
                        generated_tokens=0,
                        evaluation_status="oom_zero",
                        error_type="CUDAOutOfMemory",
                        oom_policy="score_zero_no_retry",
                        budget_target_sha256=target_sha256,
                        input_audit=_input_audit,
                        latency_sec=None,
                        ttft_sec=None,
                    )
                    self._write_pref_record(failed_record)
                    self._write_result_csv_record(failed_record)
                if task.startswith("observ1_videomarathon"):
                    failed_doc = self.task_dict[task][split][doc_id[0]]
                    failure = dict(
                        self._build_task_result_fields(task, failed_doc, ""),
                        type="sample",
                        doc_id=doc_id[0],
                        task=task,
                        raw_pred="",
                        generated_tokens=0,
                        evaluation_status=(
                            "oom_excluded"
                            if (
                                isinstance(e, torch.cuda.OutOfMemoryError)
                                or "cuda out of memory" in str(e).lower()
                            )
                            else "failed"
                        ),
                        error=str(e),
                        retry=False,
                        observ1=dict(condition=os.environ.get("OBSERV1_CONDITION")),
                    )
                    self._write_pref_record(failure)
                answer = ""
                res.append(answer)
                perf_outputs.append(
                    {
                        "context": context,
                        **empty_latency_metrics(),
                        "mem_allocated": None,
                        "mem_reserved": None,
                        "generated_tokens": None,
                        "token_ratio": None,
                        "attn_flops_ratio": None,
                        "approx_total_flops_ratio": None,
                        "runtime_stats": {},
                    }
                )
                pbar.update(1)
                self.cache_hook.add_partial(
                    "generate_until", (context, gen_kwargs), answer
                )
                continue
            finally:
                if locals().get("_cached_perf_handle") is not None:
                    _cached_perf_handle.remove()
                    _cached_perf_handle = None
                _prefill_flops_capture.close()
                for handle in _encoder_audit_handles:
                    handle.remove()
            generated_ids_trimmed = [
                out_ids[len(in_ids) :]
                for in_ids, out_ids in zip(inputs.input_ids, cont)
            ]
            if any(
                (
                    len(ids) > gen_kwargs["max_new_tokens"]
                    for ids in generated_ids_trimmed
                )
            ):
                raise RuntimeError(
                    "Thinker exceeded the requested generation token limit"
                )
            for i, ids in enumerate(generated_ids_trimmed):
                token_ids = (
                    ids.detach().cpu().tolist() if hasattr(ids, "detach") else list(ids)
                )
                [
                    self.tokenizer.decode([tid], skip_special_tokens=False)
                    for tid in token_ids
                ]
                self.tokenizer.decode(
                    token_ids,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                self.tokenizer.decode(
                    token_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
            generated_lens = [len(ids) for ids in generated_ids_trimmed]
            answers = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for ai, answer in enumerate(answers):
                for stop_str in until:
                    if stop_str and stop_str in answer:
                        answer = answer.split(stop_str)[0]
                answers[ai] = answer.strip()
            runtime_stats = self._extract_runtime_stats()
            token_ratio, attn_flops_ratio, total_flops_ratio = (
                self._estimate_flops_ratios(runtime_stats)
            )
            timer.finish_total()
            latency_metrics = timer.build_metrics(timing_streamer, runtime_stats)
            latency_sec = latency_metrics["latency_sec"]
            llm_latency_sec = latency_metrics["llm_latency_sec"]
            model_latency_sec = latency_metrics["model_latency_sec"]
            ttft_sec = latency_metrics["ttft_sec"]
            prefill_sec = latency_metrics["prefill_sec"]
            if _cached_perf:
                origin = self.model.thinker._cached_perf_origin
                boundary = _cached_perf_boundary.get("time")
                first = timing_streamer.first_generated_token_time
                if boundary is None or first is None:
                    raise RuntimeError(
                        "Missing cached profiling boundary or generated token"
                    )
                prefill_sec = boundary - origin
                ttft_sec = first - origin
                latency_metrics.update(
                    prefill_sec=prefill_sec,
                    ttft_sec=ttft_sec,
                    prefill_ttft_sec=ttft_sec,
                    prefill_measurement="cache_loaded_to_first_decoder_layer",
                )
            elif _require_online_encoders:
                origin = timer.model_start_time
                boundary = _cached_perf_boundary.get("time")
                first = timing_streamer.first_generated_token_time
                if origin is None or boundary is None or first is None:
                    raise RuntimeError(
                        "Missing online profiling boundary or generated token"
                    )
                if not origin <= boundary <= first:
                    raise RuntimeError("Invalid online profiling boundary order")
                prefill_sec = boundary - origin
                ttft_sec = first - origin
                latency_metrics.update(
                    prefill_sec=prefill_sec,
                    ttft_sec=ttft_sec,
                    prefill_ttft_sec=ttft_sec,
                    prefill_measurement="online_encoder_to_first_decoder_layer",
                )
            latency_metrics["prefill_ttft_sec"]
            latency_metrics["prefill_measurement"]
            decode_sec = latency_metrics["decode_sec"]
            if torch.cuda.is_available():
                mem_allocated = _generate_peak_alloc
                mem_reserved = _generate_peak_reserved
            else:
                mem_allocated = None
                mem_reserved = None
            top_level_token_ratio = token_ratio
            has_before = any(
                (
                    k in runtime_stats
                    for k in (
                        "total_tokens_before_compress",
                        "input_tokens",
                        "input_tokens_before",
                    )
                )
            )
            has_after = any(
                (
                    k in runtime_stats
                    for k in (
                        "total_tokens_after_compress",
                        "kept_tokens",
                        "input_tokens_kept",
                    )
                )
            )
            if not (has_before and has_after) and self._pref_result_path is not None:
                thinker_cfg = getattr(
                    getattr(self.model, "thinker", self.model), "config", None
                )
                video_tok_id = getattr(thinker_cfg, "video_token_id", None)
                audio_tok_id = getattr(thinker_cfg, "audio_token_id", None)
                stats_input_ids = None
                if _preloaded is not None and _preloaded.get("input_ids") is not None:
                    stats_input_ids = _preloaded["input_ids"]
                else:
                    stats_input_ids = inputs.input_ids
                flat_ids = stats_input_ids.reshape(-1)
                n_video = (
                    int((flat_ids == video_tok_id).sum())
                    if video_tok_id is not None
                    else None
                )
                n_audio = (
                    int((flat_ids == audio_tok_id).sum())
                    if audio_tok_id is not None
                    else None
                )
                input_token_stats = {
                    "total_tokens_before_compress": total_input_tokens,
                    "total_tokens_after_compress": total_input_tokens,
                    "video_tokens_input": n_video,
                    "video_tokens_kept": n_video,
                    "audio_tokens_input": n_audio,
                    "audio_tokens_kept": n_audio,
                }
            else:
                input_token_stats = runtime_stats
            for i, ans in enumerate(answers):
                answers[i] = ans
            content = []
            for i, (ans, context) in enumerate(zip(answers, contexts)):
                res.append(ans)
                content.append(ans)
                runtime_stats = getattr(
                    self.model.thinker, "runtime_method_stats", None
                )
                perf_record = {
                    "context": context,
                    **latency_metrics,
                    "latency": latency_sec,
                    "per_example_latency": latency_sec,
                    "profiling_time": llm_latency_sec,
                    "prefill_latency": prefill_sec,
                    "decode_latency": decode_sec,
                    "mem_allocated": mem_allocated,
                    "mem_reserved": mem_reserved,
                    "generated_tokens": (
                        int(generated_lens[i]) if i < len(generated_lens) else None
                    ),
                    "token_ratio": top_level_token_ratio,
                    "attn_flops_ratio": attn_flops_ratio,
                    "approx_total_flops_ratio": total_flops_ratio,
                    "runtime_stats": runtime_stats,
                }
                perf_outputs.append(perf_record)
                self._perf_records.append(perf_record)
                if self._pref_result_path is not None:
                    current_doc_id = doc_id[i]
                    try:
                        doc = self.task_dict[task][split][current_doc_id]
                    except Exception:
                        doc = {}
                    video_before = input_token_stats.get("video_tokens_input")
                    video_after = input_token_stats.get("video_tokens_kept")
                    audio_before = input_token_stats.get("audio_tokens_input")
                    audio_after = input_token_stats.get("audio_tokens_kept")

                    def _ratio(after, before):
                        if (
                            isinstance(before, (int, float))
                            and before > 0
                            and isinstance(after, (int, float))
                        ):
                            return float(after) / float(before)
                        return None

                    video_token_ratio = _ratio(video_after, video_before)
                    audio_token_ratio = _ratio(audio_after, audio_before)
                    av_before = None
                    av_after = None
                    av_token_ratio = None
                    if isinstance(video_before, (int, float)) and isinstance(
                        audio_before, (int, float)
                    ):
                        av_before = video_before + audio_before
                    if isinstance(video_after, (int, float)) and isinstance(
                        audio_after, (int, float)
                    ):
                        av_after = video_after + audio_after
                    if (
                        isinstance(av_before, (int, float))
                        and av_before > 0
                        and isinstance(av_after, (int, float))
                    ):
                        av_token_ratio = float(av_after) / float(av_before)
                    if (
                        isinstance(latency_sec, (int, float))
                        and latency_sec > 0
                        and isinstance(ttft_sec, (int, float))
                    ):
                        float(ttft_sec) / float(latency_sec)
                    task_result_fields = self._build_task_result_fields(task, doc, ans)
                    result_record = {
                        "type": "sample",
                        "generated_tokens": int(generated_lens[i]),
                        "doc_id": current_doc_id,
                        "task": task,
                        "method": self.compression_method,
                        "model": getattr(self, "pretrained", None),
                        "retained_ratio": (
                            self.compression_config.get("retention_ratio")
                            if isinstance(self.compression_config, dict)
                            else None
                        ),
                        "cache": self.use_cache,
                        "task_type": task_result_fields.get(
                            "task_type", doc.get("task_type")
                        ),
                        "domain": task_result_fields.get("domain", doc.get("domain")),
                        "sub_category": doc.get("sub_category"),
                        "context": context,
                        "gt": task_result_fields.get("gt"),
                        "pred": task_result_fields.get("parsed_pred") or ans,
                        "raw_pred": task_result_fields.get("raw_pred"),
                        "parsed_pred": task_result_fields.get("parsed_pred"),
                        "score": task_result_fields.get("score"),
                        "question_id": task_result_fields.get("question_id"),
                        "input_audit": _input_audit,
                        "observ1": (
                            getattr(self.model.thinker, "_observ1_last", None)
                            if os.environ.get("OBSERV1_CONDITION")
                            else None
                        ),
                        "task_type_mapped": task_result_fields.get("task_type_mapped"),
                        "task_domain": task_result_fields.get("task_domain"),
                        "task_category": task_result_fields.get("task_category"),
                        "duration": task_result_fields.get("duration"),
                        "audio_class": task_result_fields.get("audio_class"),
                        "difficulty": task_result_fields.get("difficulty"),
                        "video_id": task_result_fields.get("video_id"),
                        "latency_sec": latency_sec,
                        "model_latency_sec": model_latency_sec,
                        "ttft_sec": ttft_sec,
                        "prefill_sec": prefill_sec,
                        "mem_allocated": mem_allocated,
                        "mem_reserved": mem_reserved,
                        "memory_unit": "GiB",
                        "prefill_scope": (
                            "cache_loaded_to_first_decoder_layer"
                            if _cached_perf
                            else (
                                "online_encoder_to_first_decoder_layer"
                                if _require_online_encoders
                                else "legacy_ttft"
                            )
                        ),
                        "cached_perf_enabled": _cached_perf,
                        "input_prep_fast": (
                            self.relay_method == "relay"
                            and len(self.model.thinker.model.layers) == 28
                        )
                        and os.environ.get("OMNI_INPUT_PREP_FAST") == "1",
                        "rope_chunks_fast": (
                            self.relay_method == "relay"
                            and len(self.model.thinker.model.layers) == 28
                        )
                        and os.environ.get("OMNI_ROPE_CHUNKS_FAST") == "1",
                        "rope_chunks_verified_calls": getattr(
                            self.model.thinker, "_rope_chunks_verified", 0
                        ),
                        "evidence_text_keys_sha256": hashlib.sha256(
                            os.environ.get("OMNI_EVIDENCE_TEXT_KEYS", "").encode()
                        ).hexdigest(),
                        "prefill_phase_wall_sec": (
                            {
                                label: stamp
                                - (
                                    _prep_marks[i - 1][1]
                                    if i
                                    else self.model.thinker._cached_perf_origin
                                )
                                for i, (label, stamp) in enumerate(_prep_marks)
                            }
                            if _cached_perf
                            else None
                        ),
                        "reselection_ids": (
                            [
                                dict(
                                    layer=e["layer"],
                                    ids=e["ids"].detach().cpu().tolist(),
                                )
                                for e in getattr(
                                    self.model.thinker.model, "_reselection_capture", []
                                )
                            ]
                            if os.environ.get("OMNI_RESELECT_CAPTURE_IDS") == "1"
                            else None
                        ),
                        "reselection_optimized": os.environ.get(
                            "OMNI_RESELECT_OPTIMIZED"
                        )
                        == "1",
                        "reuse_stats_backend": "fast",
                        "adaptive_av_fast": os.environ.get("OMNI_ADAPTIVE_AV_FAST")
                        == "1",
                        "reselection_opt_chunk": int(
                            os.environ.get("OMNI_RESELECT_OPT_CHUNK", "16")
                        ),
                        **_prefill_flops_capture.result(),
                        "encoder_cache_direct": _direct_cache is not None,
                        "encoder_cache_source_doc_id": (
                            _direct_cache["doc_id"]
                            if _direct_cache is not None
                            else None
                        ),
                        "encoder_cache_source_task": (
                            _direct_cache["task"] if _direct_cache is not None else None
                        ),
                        "encoder_output_cache_mode": (
                            os.environ.get("OMNI_ENCODER_CACHE_MODE")
                            if encoder_cache_root
                            else None
                        ),
                        "encoder_output_cache_dir": encoder_cache_root,
                        "embedding_cache_hit": _preloaded is not None,
                        "ttft_scope": (
                            "cache_loaded_to_first_generated_token"
                            if _cached_perf
                            else (
                                "encoder_output_direct_cached_generation"
                                if _direct_cache is not None
                                else (
                                    "encoder_output_cached_generation"
                                    if encoder_cache_root
                                    else (
                                        "online_encoder_to_first_token"
                                        if _require_online_encoders
                                        else (
                                            "cached_generation"
                                            if _preloaded is not None
                                            else "model_generation"
                                        )
                                    )
                                )
                            )
                        ),
                        "encoder_forward_calls": (
                            dict(_encoder_forward_calls)
                            if _require_online_encoders
                            else None
                        ),
                        "audio_tokens_before": audio_before,
                        "audio_tokens_after": audio_after,
                        "video_tokens_before": video_before,
                        "video_tokens_after": video_after,
                        "av_tokens_before": av_before,
                        "av_tokens_after": av_after,
                        "av_token_ratio": av_token_ratio,
                        "audio_token_ratio": audio_token_ratio,
                        "video_token_ratio": video_token_ratio,
                    }
                    if self.relay_method:
                        result_record["method"] = getattr(
                            self, "evaluation_method", self.relay_method
                        )
                        result_record["profile_id"] = getattr(
                            self, "evaluation_profile_id", None
                        )
                    # Compute explicit decoder arithmetic from observed layer
                    # lengths. Dense and MoE backbones use different cost models;
                    # these figures exclude encoder execution and IO.
                    captured = getattr(self, "_comparison_layer_inputs", [])
                    if len(captured) == len(self.model.thinker.model.layers):
                        # Export observed prefill inputs for offline target calculation.
                        result_record["layer_input_lengths"] = [r["seq_len"] for r in captured]
                        result_record["text_tokens"] = (captured[0]["seq_len"]
                            - captured[0]["audio_tokens"] - captured[0]["video_tokens"])
                        result_record["measured_retention"] = {
                            "original_audio_tokens": int(audio_before),
                            "original_video_tokens": int(video_before),
                            "layer_inputs": [dict(layer=i + 1, **r) for i, r in enumerate(captured)],
                        }
                        from relay.budget import cost_metrics as costs

                        cfg = self.model.thinker.config.text_config
                        owned30 = self.relay_method == "relay" and len(captured) == 48
                        if owned30:
                            from relay.budget.moe import decoder_cost

                            total = decoder_cost(cfg, [r["seq_len"] for r in captured])
                        else:
                            total = sum(
                                (
                                    costs.estimate_transformer_layer_flops(
                                        seq_len=r["seq_len"],
                                        hidden_size=cfg.hidden_size,
                                        intermediate_size=cfg.intermediate_size,
                                        num_heads=cfg.num_attention_heads,
                                        num_kv_heads=cfg.num_key_value_heads,
                                    )
                                    for r in captured
                                )
                            )
                            total += (
                                captured[-1]["seq_len"]
                                * cfg.hidden_size
                                * cfg.vocab_size
                            )
                        result_record["llm_prefill_tflops"] = total / 1000000000000.0
                        early_costs = getattr(
                            self.model.thinker, "_omni_early_costs", {}
                        )
                        if early_costs:
                            total -= sum(
                                (r["saved_flops"] for r in early_costs.values())
                            )
                            result_record["llm_prefill_sparse_tflops"] = (
                                total / 1000000000000.0
                            )
                        result_record["llm_cost_convention"] = (
                            "MAD=1; decoder projections/MLP/QK/AV/logits; excludes encoders, selection, pooling, norms, softmax"
                        )
                    if self.relay_method == "relay" and len(captured) == 48:
                        from relay.budget.moe import COST_DEFINITION

                        result_record["llm_cost_convention"] = COST_DEFINITION
                        result_record["relay_budget"] = getattr(
                            self.model.thinker.model, "_relay_budget_audit", {}
                        )
                    fullkv_extra = (
                        getattr(self.model.thinker.model, "_omni_fullkv_extra_flops", 0)
                        / 1000000000000.0
                    )
                    if fullkv_extra and "llm_prefill_tflops" in result_record:
                        result_record["llm_fullkv_extra_tflops"] = fullkv_extra
                        result_record["llm_prefill_tflops"] += fullkv_extra
                        if "llm_prefill_sparse_tflops" in result_record:
                            result_record["llm_prefill_sparse_tflops"] += fullkv_extra
                    if os.environ.get("OMNI_TEXT_MEAN_KV") == "1":
                        result_record["llm_cost_convention"] = (
                            "MAD=1; Q35 decoder/MLP/logits + full-pool K + selected KV V + all-text/full-pool QK ranking; excludes encoders, norms, RoPE, softmax, sorting, correction arithmetic and copies"
                        )
                    head_saved = (
                        getattr(
                            self.model.thinker.model, "_omni_head_audio_saved_flops", 0
                        )
                        / 1000000000000.0
                    )
                    if head_saved and "llm_prefill_tflops" in result_record:
                        result_record["llm_head_audio_saved_tflops"] = head_saved
                        result_record["llm_prefill_tflops"] -= head_saved
                        if "llm_prefill_sparse_tflops" in result_record:
                            result_record["llm_prefill_sparse_tflops"] -= head_saved
                    if os.environ.get("OMNI_COUNT_RESELECTION_FLOPS") == "1":
                        events = getattr(
                            self.model.thinker.model,
                            "_omni_reselection_flop_events",
                            [],
                        )
                        extra = (
                            sum((event["total"] for event in events)) / 1000000000000.0
                        )
                        decoder_only = result_record.get("llm_prefill_tflops")
                        if decoder_only is not None:
                            result_record["llm_decoder_only_tflops"] = decoder_only
                            result_record["llm_reselection_tflops"] = extra
                            result_record["llm_reselection_flop_events"] = events
                            result_record["llm_prefill_tflops"] = decoder_only + extra
                            if "llm_prefill_sparse_tflops" in result_record:
                                result_record["llm_prefill_sparse_tflops"] += extra
                            result_record["llm_cost_convention"] = (
                                "MAD=1; decoder+lm_head + post-L15/L17/L20 reselection full Q/K projections and QK matmul + summary-delta restore arithmetic; excludes encoders, norms, RoPE, softmax, sorting, clustering, reductions, memory copies"
                            )
                    if os.environ.get("OMNI_AV25_BYPASS_RETURN") == "1":
                        result_record["llm_cost_convention"] = (
                            "MAC=1; decoder+lm_head incl raw and summaries; initial35 candidate selection Q/K/QK included; excludes encoders, summary means/grouping, elementwise bypass delta, norms, RoPE, softmax, sorting and copies; auxiliary ops in av25_bypass_return audit"
                        )
                    if os.environ.get("OMNI_ORACLE_LAYER_KV") == "1":
                        fullcost = (
                            getattr(
                                self.model.thinker.model,
                                "_omni_oracle_full_pass_flops",
                                0,
                            )
                            / 1000000000000.0
                        )
                        result_record["llm_oracle_replay_tflops"] = result_record.get(
                            "llm_prefill_tflops"
                        )
                        result_record["llm_oracle_full_pass_tflops"] = fullcost
                        result_record["llm_oracle_replay_hidden_relative_l2"] = getattr(
                            self.model.thinker.model, "_omni_oracle_replay_error", None
                        )
                        result_record["llm_prefill_tflops"] += fullcost
                        result_record["llm_cost_convention"] = (
                            "MAD=1; full-token first-pass decoder + active-query replay decoder + replay logits; excludes encoder, IO, norm, softmax, query grouping/merging; diagnostic oracle, not acceleration"
                        )
                    self._write_pref_record(result_record)
                    self._write_result_csv_record(result_record)
                self.cache_hook.add_partial(
                    "generate_until", (context, gen_kwargs), ans
                )
                pbar.update(1)
        res = re_ords.get_original(res)
        perf_outputs = re_ords.get_original(perf_outputs) if perf_outputs else []
        if len(perf_outputs) == len(requests):
            for req, perf_record in zip(requests, perf_outputs):
                req.runtime_metrics = perf_record
        pbar.close()
        self._log_perf_summary()
        return res

    def generate_until_multi_round(self, requests) -> list[str]:
        """Reject multi-round generation; the released evaluation is single-round."""
        raise NotImplementedError("TODO: Implement multi-round generation")
