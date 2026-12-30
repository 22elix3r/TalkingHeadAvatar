"""Stage 1A deterministic virtual-clock tests for SingleOwnerGpuScheduler (B_max <= 8 ms)."""

from __future__ import annotations

import numpy as np

from v3.live_render.gpu_owner import SingleOwnerGpuScheduler


class _VirtualClock:
    def __init__(self, start_ns: int = 1_000_000_000) -> None:
        self.now_ns = start_ns

    def __call__(self) -> int:
        return self.now_ns

    def advance_ms(self, ms: float) -> None:
        self.now_ns += int(round(ms * 1e6))

    def sleep(self, seconds: float) -> None:
        if seconds <= 0.0:
            self.now_ns += 200_000  # 0.2 ms fine spin granularity
        else:
            self.now_ns += int(round(seconds * 1e9))


def test_single_owner_scheduler_meets_gate_e2_with_6ms_video_and_7ms_quanta() -> None:
    """60-second (1,800-frame) virtual-clock proof: <=6 ms render + <=7 ms TTS quanta."""
    clk = _VirtualClock()
    sched = SingleOwnerGpuScheduler(
        fps=30,
        sample_rate_hz=48_000,
        max_quantum_budget_ms=7.0,
        allow_deadline_overrun_ms=2.0,
        clock_ns=clk,
        sleep_fn=clk.sleep,
    )
    sched.reset(clk())

    # Simulate dots micro-quanta pattern totaling ~48 ms per 160 ms audio patch (7,680 samples)
    quanta_pattern_ms = [6.3, 6.3, 3.8, 1.7, 6.3, 0.5, 3.4, 3.5, 4.4, 5.2, 4.2, 4.1]
    q_idx = 0
    prepared_samples = 7_680  # 160 ms startup lead
    cap_samples = 15_360  # 320 ms unified prepared cap
    underruns = 0
    e2e_ms: list[float] = []
    deadlines_met = 0

    def _render_video(_tick: int, _pts: int) -> None:
        nonlocal prepared_samples, underruns
        clk.advance_ms(6.0)
        if prepared_samples >= 1_600:
            prepared_samples -= 1_600
        else:
            underruns += 1

    def _step_tts() -> float:
        nonlocal q_idx, prepared_samples
        dur = quanta_pattern_ms[q_idx]
        clk.advance_ms(dur)
        q_idx += 1
        if q_idx == len(quanta_pattern_ms):
            q_idx = 0
            prepared_samples += 7_680
        return dur

    for _ in range(1_800):  # 60 seconds at 30 Hz
        m = sched.run_next_tick(
            render_and_encode_fn=_render_video,
            has_tts_work_fn=lambda: prepared_samples < cap_samples,
            step_tts_quantum_fn=_step_tts,
            next_quantum_estimate_ms_fn=lambda: quanta_pattern_ms[q_idx],
        )
        e2e_ms.append(m.end_to_end_to_encode_ms)
        if m.deadline_met:
            deadlines_met += 1

    arr = np.asarray(e2e_ms, dtype=np.float64)
    assert underruns == 0
    assert float(np.percentile(arr, 95)) <= 12.0  # << 25.0 ms Gate E2 target
    assert float(np.percentile(arr, 99)) <= 15.0  # << 33.33 ms Gate E2 target
    assert deadlines_met == 1_800  # 100% 30 Hz deadlines
