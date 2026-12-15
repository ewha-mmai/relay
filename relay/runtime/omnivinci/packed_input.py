"""Validated native OmniVinci encoder features and durable serialization."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import os

import torch

MODEL_ID = "nvidia/omnivinci"
SCHEMA = "omnivinci-packed-v1"


@dataclass
class PackedInput:
    embeddings: torch.Tensor  # [1,N,D], native full projected embeddings
    kinds: torch.Tensor  # [N]: Text=0, Audio=1, Video=2
    times: torch.Tensor  # [N]: seconds for media, arbitrary zero for Text
    encoder_scores: torch.Tensor  # [N]: native encoder mean received attention
    windows: torch.Tensor  # [N]: native 2-second / 2-frame window IDs
    question_id: str
    revision: str
    native_metadata: dict | None = None

    def validate(self, hidden_size, require_encoder_scores=True):
        n = self.embeddings.shape[1] if self.embeddings.ndim == 3 else 0
        if self.embeddings.shape != (1, n, hidden_size) or n == 0:
            raise ValueError("Expected native [1,N,D] embeddings")
        for value in (self.kinds, self.times, self.encoder_scores, self.windows):
            if value.shape != (n,) or value.device != self.embeddings.device:
                raise ValueError(
                    "All metadata must align with the native packed sequence"
                )
        if self.kinds.dtype != torch.long or self.windows.dtype != torch.long:
            raise ValueError("kinds/windows must be int64")
        if not bool(torch.isin(self.kinds, self.kinds.new_tensor([0, 1, 2])).all()):
            raise ValueError("Unknown modality")
        if (
            any(not bool((self.kinds == m).any()) for m in (0, 1, 2))
            or self.kinds[-1] != 0
        ):
            raise ValueError("Aligned Audio/Video/Text and a final Text query required")
        if not all(
            bool(torch.isfinite(x).all())
            for x in (self.embeddings, self.times, self.encoder_scores)
        ):
            raise ValueError("Nonfinite packed features")
        if bool((self.encoder_scores[self.kinds != 0] < 0).any()):
            raise ValueError("Encoder attention scores must be nonnegative")
        if require_encoder_scores and any(
            float(self.encoder_scores[self.kinds == m].sum()) <= 0 for m in (1, 2)
        ):
            raise ValueError("Missing native encoder attention scores")
        if bool((self.times[self.kinds != 0] < 0).any()) or bool(
            (self.windows[self.kinds != 0] < 0).any()
        ):
            raise ValueError("Native media times/windows must be nonnegative")
        if not self.revision or not self.question_id:
            raise ValueError("Checkpoint revision and question identity required")

    def signature(self):
        cacheable = (
            os.environ.get("OMNIVINCI_PREFILL_TTFT_FAST") == "1"
            and os.environ.get("OMNIVINCI_RELAY_SELECTION_FAST", "1") != "0"
        )

        def identity(value):
            if torch.is_tensor(value):
                if value.is_inference():
                    raise ValueError("No mutation version")
                return (
                    id(value),
                    value._version,
                    tuple(value.shape),
                    value.dtype,
                    value.device,
                )
            if isinstance(value, dict):
                return tuple((k, identity(value[k])) for k in sorted(value))
            if isinstance(value, (list, tuple)):
                return tuple(identity(v) for v in value)
            return repr(value)

        key = None
        if cacheable:
            try:
                key = identity(
                    (
                        self.embeddings,
                        self.kinds,
                        self.times,
                        self.windows,
                        self.encoder_scores,
                        self.native_metadata,
                    )
                )
            except ValueError:
                pass
            cached = getattr(self, "_signature_cache", None)
            if key is not None and cached is not None and cached[0] == key:
                return cached[1]
        h = hashlib.sha256()
        for t in (
            self.embeddings,
            self.kinds,
            self.times,
            self.windows,
            self.encoder_scores,
        ):
            h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())

        def metadata_hash(value):
            if torch.is_tensor(value):
                h.update(str((value.dtype, tuple(value.shape))).encode())
                h.update(
                    value.detach()
                    .cpu()
                    .contiguous()
                    .view(torch.uint8)
                    .numpy()
                    .tobytes()
                )
            elif isinstance(value, dict):
                for key in sorted(value):
                    h.update(str(key).encode())
                    metadata_hash(value[key])
            elif isinstance(value, (list, tuple)):
                for item in value:
                    metadata_hash(item)
            else:
                h.update(repr(value).encode())

        metadata_hash(self.native_metadata)
        result = h.hexdigest()
        if key is not None:
            self._signature_cache = (key, result)
        return result


def load_packed(path, device="cpu", dtype=None):
    data = torch.load(path, map_location=device, weights_only=True)
    if data.get("schema") != SCHEMA or data.get("model") != MODEL_ID:
        raise ValueError(
            "Require OmniVinci-native packed features; Qwen caches cannot be reused"
        )
    sample = PackedInput(**{k: data.get(k) for k in PackedInput.__dataclass_fields__})
    if dtype is not None:
        sample.embeddings = sample.embeddings.to(dtype)
    return sample


def save_packed(sample, path):
    """Persist already aligned native features; never infer modality from values.

    Extraction of native encoder attention/timestamps is the caller's contract.
    This writer is not a raw-video encoder or a Qwen-cache migration utility.
    """
    sample.validate(sample.embeddings.shape[-1])
    data = dict(schema=SCHEMA, model=MODEL_ID)
    for name in PackedInput.__dataclass_fields__:
        value = getattr(sample, name)

        def cpu(value):
            if torch.is_tensor(value):
                return value.detach().cpu()
            if isinstance(value, dict):
                return {k: cpu(v) for k, v in value.items()}
            if isinstance(value, list):
                return [cpu(v) for v in value]
            if isinstance(value, tuple):
                return tuple(cpu(v) for v in value)
            return value

        data[name] = cpu(value)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


