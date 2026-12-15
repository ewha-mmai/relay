"""Measure request and generation latency in Qwen Omni evaluation wrappers.

Typical lifecycle: start_total(), prepare model inputs, start_model(), call
model.generate(streamer=...), finish_model(), process the answer, finish_total(),
and build_metrics(). The caller chooses the exact boundaries of the total span.
All timestamps use time.perf_counter(); returned durations are in seconds.

These helpers measure elapsed wall time, not GPU kernel time. Synchronization
is injected by the caller so the same code can support CUDA and CPU execution
without importing torch. Evaluation wrappers may override the default metrics
when a profiling mode uses a different timing origin or prefill boundary.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

# On CUDA, the callback should wait for the relevant device work to finish.
# CPU callers can supply a no-op callback.
SyncFn = Callable[[], None]


def _count_tokens(value: Any) -> int:
    """Estimate how many token elements a streamer payload contains.

    Tensor-like objects contribute numel(), nested lists/tuples are counted
    recursively, and other sized objects contribute len(). An unsized value is
    treated as one token. This is a structural count, not text tokenization;
    callers must provide token IDs with a matching prompt_token_count convention.
    """
    if value is None:
        return 0
    # Prefer element count: len(tensor) would only count its first dimension.
    if hasattr(value, "numel"):
        try:
            return int(value.numel())
        except (
            Exception
        ):  # noqa: BLE001, S110 -- Best-effort token counting accepts arbitrary backend objects.
            pass
    if isinstance(value, (list, tuple)):
        return sum(_count_tokens(v) for v in value)
    try:
        return len(value)
    except (
        Exception
    ):  # noqa: BLE001 -- Best-effort token counting accepts arbitrary backend objects.
        return 1


def _float_or_none(value: Any) -> float | None:
    """Normalize Python int/float values; leave unsupported values unavailable.

    Strings and tensor scalars are not coerced. Since bool subclasses int,
    boolean inputs also follow the numeric conversion branch.
    """
    if isinstance(value, (int, float)):
        return float(value)
    return None


class GenerationTimingStreamer:
    """Streamer that records the first generated-token timestamp.

    Some generate implementations call streamer.put() for prompt tokens first.
    prompt_token_count lets us skip those and measure the first generated token.
    Set it to the number of prompt elements actually emitted through put(); use
    zero if the backend emits generated tokens only. Counts are cumulative across
    payloads, so this helper assumes the prompt is emitted before generated IDs.

    A fresh instance is required for each generation request. This streamer only
    observes timestamps; it does not decode, display, or retain token payloads.
    """

    def __init__(self, sync_cuda_fn: SyncFn, prompt_token_count: int = 0):
        # Keep the first callback time even if that callback contains only prompt IDs.
        self.first_put_time: float | None = None
        self.first_generated_token_time: float | None = None
        self.first_token_time: float | None = None  # backward-compatible alias
        self._sync_cuda = sync_cuda_fn
        self._prompt_token_count = max(0, int(prompt_token_count))
        self._seen_token_count = 0

    def put(self, value: Any) -> None:
        """Observe one payload and record the first prompt-exceeding callback.

        A payload can contain several tokens; timing resolution is one callback,
        rather than an individual timestamp for each token within that payload.
        """
        now = None
        if self.first_put_time is None:
            self._sync_cuda()
            now = time.perf_counter()
            self.first_put_time = now

        # Crossing this threshold means at least one generated ID was observed.
        self._seen_token_count += _count_tokens(value)

        if (
            self.first_generated_token_time is None
            and self._seen_token_count > self._prompt_token_count
        ):
            # Reuse the first callback timestamp when it already includes output.
            # Later callbacks need a fresh synchronization and timestamp.
            if now is None:
                self._sync_cuda()
                now = time.perf_counter()
            self.first_generated_token_time = now
            self.first_token_time = now

    def end(self) -> None:
        """Satisfy the generation streamer protocol; no buffered output exists."""
        return None


@dataclass
class GenerationLatencyTimer:
    """Track the caller-defined request span and the model.generate() span.

    The total span can include input preparation and answer postprocessing. The
    model span includes everything executed within generate(), including any
    multimodal encoders it invokes; it is not necessarily decoder-only latency.
    Missing timestamps remain None so incomplete measurements are distinguishable
    from valid zero-duration measurements. Use a new timer for each request.
    """

    sync_cuda_fn: SyncFn
    total_start_time: float | None = None
    total_end_time: float | None = None
    model_start_time: float | None = None
    model_end_time: float | None = None

    def start_total(self) -> None:
        """Start the outer request span without forcing device synchronization."""
        self.total_start_time = time.perf_counter()

    def start_model(self) -> None:
        """Wait for prior device work before starting the generation span."""
        self.sync_cuda_fn()
        self.model_start_time = time.perf_counter()

    def finish_model(self) -> None:
        """Include outstanding generation device work before stopping the span."""
        self.sync_cuda_fn()
        self.model_end_time = time.perf_counter()

    def finish_total(self) -> None:
        """Stop the outer span after the caller finishes request processing."""
        self.total_end_time = time.perf_counter()

    def build_metrics(
        self,
        streamer: GenerationTimingStreamer | None = None,
        runtime_stats: Mapping[str, Any] | None = None,
    ) -> dict[str, float | str | None]:
        """Build a result record without changing or completing timer state.

        Prefer the first generated-token timestamp for TTFT. If only the first
        streamer callback is available, use it as a fallback; that callback may
        represent prompt emission, so the fallback is not guaranteed true TTFT.
        Without either timestamp, TTFT and its derived durations remain None.
        """
        runtime_stats = runtime_stats or {}

        total_start = self.total_start_time
        total_end = self.total_end_time
        model_start = self.model_start_time
        model_end = self.model_end_time

        latency_sec = (
            total_end - total_start
            if total_start is not None and total_end is not None
            else None
        )
        model_latency_sec = (
            model_end - model_start
            if model_start is not None and model_end is not None
            else None
        )

        first_generated = None
        first_put = None
        if streamer is not None:
            first_generated = streamer.first_generated_token_time
            first_put = streamer.first_put_time

        if first_generated is not None and model_start is not None:
            ttft_sec = first_generated - model_start
        elif first_put is not None and model_start is not None:
            ttft_sec = first_put - model_start
        else:
            ttft_sec = None

        # Default prefill is a TTFT proxy, including work up to the first output
        # callback, rather than a separately instrumented prefill forward pass.
        prefill_sec = ttft_sec
        # This residual includes all remaining generate() work, including final
        # bookkeeping. Clamp at zero to avoid reporting a negative residual.
        decode_sec = (
            max(0.0, model_latency_sec - prefill_sec)
            if model_latency_sec is not None and prefill_sec is not None
            else None
        )

        # Pass through the separately instrumented runtime value when available;
        # do not infer a model-forward duration from the TTFT proxy.
        prefill_model_forward_sec = _float_or_none(
            runtime_stats.get("prefill_model_forward_sec")
        )

        return {
            "latency_sec": latency_sec,
            # Historical alias: both fields describe the same generate() span.
            "llm_latency_sec": model_latency_sec,
            "model_latency_sec": model_latency_sec,
            "ttft_sec": ttft_sec,
            "prefill_sec": prefill_sec,
            "prefill_ttft_sec": ttft_sec,
            "prefill_model_forward_sec": prefill_model_forward_sec,
            "prefill_measurement": "ttft_generated_token",
            "decode_sec": decode_sec,
        }


def empty_latency_metrics() -> dict[str, float | str | None]:
    """Return the common schema when a request has no valid timing result.

    None means unavailable, not zero seconds. Keep the measurement label and
    field names aligned with build_metrics() so downstream result consumers can
    process successful and failed requests with the same schema. The label is
    metadata only; it does not imply that a first token was actually observed.
    """
    return {
        "latency_sec": None,
        "llm_latency_sec": None,
        "model_latency_sec": None,
        "ttft_sec": None,
        "prefill_sec": None,
        "prefill_ttft_sec": None,
        "prefill_model_forward_sec": None,
        "prefill_measurement": "ttft_generated_token",
        "decode_sec": None,
    }
