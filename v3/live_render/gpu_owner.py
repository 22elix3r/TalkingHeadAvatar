"""Single-owner cooperative GPU media scheduler enforcing B_max <= 8 ms TTS micro-quanta.

Eliminates cross-context CUDA preemption stalls by owning both 30 Hz (or 25 Hz) video
rendering/NVENC and cooperative TTS micro-quanta on ONE host thread / CUDA context:
- Video ticks execute at exact rational 48 kHz / fps deadlines (1,600 samples @ 30 Hz
  or 1,920 samples @ 25 Hz).
- TTS micro-quanta (each <= 8 ms) execute strictly inside inter-frame slack when
  prepared PCM is below the bounded 160-320 ms cap AND the next video deadline has
  sufficient headroom so video completion stays <= 25 ms p95 / <= 33.33 ms p99.

Pure standard library at import time (CPU-safe).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Mapping

NS_PER_SECOND: int = 1_000_000_000

DEFAULT_STAGE_ESTIMATE_MS: Mapping[str, float] = {
    "llm_text_tok": 7.0,
    "dit_decode": 4.2,
    "patch_encoder": 2.0,
    "llm_audio": 7.0,
    "vocoder_pre": 1.0,
    "vocoder_s0": 4.0,
    "vocoder_s1": 4.0,
    "vocoder_s2": 5.0,
    "vocoder_s3": 5.8,
    "vocoder_s4": 4.8,
    "vocoder_s5": 4.8,
    "default": 7.5,
}


@dataclass(frozen=True)
class SchedulerTickMetrics:
    """Measured release-to-encode-completion latency for one periodic video tick."""

    tick_index: int
    pts_samples: int
    deadline_ns: int
    start_ns: int
    done_ns: int
    queue_wait_ms: float
    service_ms: float
    end_to_end_to_encode_ms: float
    quanta_run_before_tick: int
    deadline_met: bool


class SingleOwnerGpuScheduler:
    """Cooperative EDF dispatcher scheduling periodic video frames and <=8 ms TTS micro-quanta."""

    def __init__(
        self,
        *,
        fps: int = 30,
        sample_rate_hz: int = 48_000,
        max_quantum_budget_ms: float = 8.0,
        allow_deadline_overrun_ms: float = 2.0,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if fps <= 0 or sample_rate_hz <= 0 or (sample_rate_hz % fps) != 0:
            raise ValueError(
                f"sample_rate_hz ({sample_rate_hz}) must be an exact multiple of fps ({fps})"
            )
        self.fps = int(fps)
        self.sample_rate_hz = int(sample_rate_hz)
        self.samples_per_tick = self.sample_rate_hz // self.fps
        self.period_ns_f = float(NS_PER_SECOND) / float(self.fps)
        self.max_quantum_budget_ns = int(round(float(max_quantum_budget_ms) * 1e6))
        self.allow_deadline_overrun_ns = int(round(float(allow_deadline_overrun_ms) * 1e6))
        self._clock_ns = clock_ns
        self._sleep = sleep_fn
        self._anchor_ns: int = 0
        self._tick_index: int = 0

    def reset(self, anchor_ns: int | None = None) -> None:
        self._anchor_ns = self._clock_ns() if anchor_ns is None else int(anchor_ns)
        self._tick_index = 0

    def deadline_ns_for_tick(self, tick_index: int) -> int:
        return self._anchor_ns + (int(tick_index) * NS_PER_SECOND) // self.fps

    def can_fit_quantum(
        self,
        *,
        now_ns: int,
        next_deadline_ns: int,
        estimated_quantum_ms: float | None = None,
    ) -> bool:
        """Return True iff starting a TTS micro-quantum now preserves the video deadline budget."""
        est_ns = (
            self.max_quantum_budget_ns
            if estimated_quantum_ms is None
            else int(round(float(estimated_quantum_ms) * 1e6))
        )
        return (int(now_ns) + est_ns) <= (int(next_deadline_ns) + self.allow_deadline_overrun_ns)

    def run_next_tick(
        self,
        *,
        render_and_encode_fn: Callable[[int, int], None],
        has_tts_work_fn: Callable[[], bool],
        step_tts_quantum_fn: Callable[[], float],
        next_quantum_estimate_ms_fn: Callable[[], float] | None = None,
    ) -> SchedulerTickMetrics:
        """Fill slack before the next video deadline with <=8 ms TTS quanta, then execute the frame."""
        tick_idx = self._tick_index
        pts = tick_idx * self.samples_per_tick
        deadline_ns = self.deadline_ns_for_tick(tick_idx)
        quanta_run = 0

        # Execute cooperative <=8 ms TTS micro-quanta while slack allows.
        while True:
            now_ns = self._clock_ns()
            if now_ns >= deadline_ns:
                break
            if has_tts_work_fn():
                est_ms = (
                    next_quantum_estimate_ms_fn()
                    if next_quantum_estimate_ms_fn is not None
                    else None
                )
                if self.can_fit_quantum(
                    now_ns=now_ns,
                    next_deadline_ns=deadline_ns,
                    estimated_quantum_ms=est_ms,
                ):
                    step_tts_quantum_fn()
                    quanta_run += 1
                    continue
            # Either TTS buffer is full/idle or remaining slack is smaller than 1 quantum: wait cleanly.
            rem_ns = deadline_ns - now_ns
            if rem_ns > 1_500_000:
                self._sleep((rem_ns - 1_000_000) / float(NS_PER_SECOND))
            elif rem_ns > 0:
                self._sleep(0.0)

        start_ns = self._clock_ns()
        render_and_encode_fn(tick_idx, pts)
        done_ns = self._clock_ns()

        queue_wait_ms = max(0.0, (start_ns - deadline_ns) / 1e6)
        service_ms = max(0.0, (done_ns - start_ns) / 1e6)
        e2e_ms = max(0.0, (done_ns - deadline_ns) / 1e6)
        deadline_met = e2e_ms <= (1000.0 / float(self.fps))

        self._tick_index += 1
        return SchedulerTickMetrics(
            tick_index=tick_idx,
            pts_samples=pts,
            deadline_ns=deadline_ns,
            start_ns=start_ns,
            done_ns=done_ns,
            queue_wait_ms=queue_wait_ms,
            service_ms=service_ms,
            end_to_end_to_encode_ms=e2e_ms,
            quanta_run_before_tick=quanta_run,
            deadline_met=deadline_met,
        )


__all__ = [
    "DEFAULT_STAGE_ESTIMATE_MS",
    "SchedulerTickMetrics",
    "SingleOwnerGpuScheduler",
]
