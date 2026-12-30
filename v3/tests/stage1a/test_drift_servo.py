"""Stage 1A unit tests for AudioWorklet clock-drift servo & separate capture/playout ClockMapping.

Simulates +/-200 ppm audio DAC crystal skew over 600 s (18,000 ticks at 30 Hz / 48 kHz)
with realistic AudioWorklet ack jitter, proving:
1. Open-loop EpochPacer DOES starve at +200 ppm and accumulates ~120 ms skew at -200 ppm.
2. AudioWorkletDriftServo maintains exact 1,600 samples/tick, 0 starvation events,
   bounded steady-state queue skew (< 10 ms), accurate drift_ppm convergence, and
   independent capture (16 kHz) vs playout (48 kHz) ClockMapping tracking.
"""

from __future__ import annotations

import math
import random

import pytest

from v3.live_session import (
    DEFAULT_MAX_IRREVERSIBLE_SENDER_SAMPLES,
    DEFAULT_MAX_PCM_QUEUE_SAMPLES,
    SAMPLES_PER_TICK,
    SAMPLE_RATE_HZ,
    VIDEO_FPS,
    ClockMappingEstimator,
    EpochPacer,
    SessionConfig,
)
from v3.live_session.clock import NS_PER_SECOND, sample_offset_ns
from v3.live_voice.config import (
    DEFAULT_MAX_BUFFERED_SAMPLES,
    DEFAULT_UNIFIED_PREPARED_SAMPLES,
)


def _simulate_600s_playout(
    *,
    crystal_skew_ppm: float,
    enable_servo: bool,
    initial_prime_ticks: int = 2,
    num_ticks: int = 18_000,
    jitter_ms: float = 1.5,
    seed: int = 42,
) -> dict[str, float | int]:
    """Discrete-event simulation of host tick producer vs browser AudioWorklet DAC over 600 s.

    Positive `crystal_skew_ppm` means the AudioWorklet DAC runs FASTER than host CLOCK_MONOTONIC
    (consumes 48000 * (1 + ppm*1e-6) samples per host second -> starves an open-loop host!).
    """
    rng = random.Random(seed)
    target_lead_samples = float(initial_prime_ticks * SAMPLES_PER_TICK)
    pacer = EpochPacer(
        tick_period_s=None,
        max_catchup_ticks=1,
        enable_drift_servo=enable_servo,
        target_lead_samples=target_lead_samples,
        max_drift_ppm=500.0,
    )
    anchor_ns = 10_000_000_000
    pacer.reset(anchor_ns)

    dac_rate_hz = float(SAMPLE_RATE_HZ) * (1.0 + crystal_skew_ppm * 1e-6)
    prime_end_ns: float | None = None
    produced_samples = 0
    played_samples_exact = 0.0
    starvation_ticks = 0
    min_queue_samples = float("inf")
    max_queue_samples = 0.0
    steady_abs_err_ms: list[float] = []
    last_deadline_ns = anchor_ns

    for tick in range(num_ticks):
        deadline_ns = pacer.deadline_ns(tick)
        assert deadline_ns >= last_deadline_ns, "Tick deadlines must remain monotonic"
        last_deadline_ns = deadline_ns

        # Advance physical DAC playback between ticks once primed.
        if prime_end_ns is not None and deadline_ns > prime_end_ns:
            elapsed_s = (deadline_ns - prime_end_ns) / float(NS_PER_SECOND)
            wanted_played = elapsed_s * dac_rate_hz
            if wanted_played > produced_samples:
                # AudioWorklet ran out of queued samples -> underrun/starvation!
                starvation_ticks += 1
                played_samples_exact = float(produced_samples)
            else:
                played_samples_exact = wanted_played

        # Host emits exact 1,600 samples for this tick.
        produced_samples += SAMPLES_PER_TICK
        if prime_end_ns is None and tick + 1 == initial_prime_ticks:
            # Playback starts once prime buffer reaches initial_prime_ticks.
            prime_end_ns = float(deadline_ns)
            played_samples_exact = 0.0

        queued_samples = float(produced_samples) - played_samples_exact
        if prime_end_ns is not None:
            min_queue_samples = min(min_queue_samples, queued_samples)
            max_queue_samples = max(max_queue_samples, queued_samples)
            if tick >= 600:  # after 20 s settling
                steady_abs_err_ms.append(
                    abs(queued_samples - target_lead_samples) * 1000.0 / float(SAMPLE_RATE_HZ)
                )

            # Browser AudioWorklet sends ack with realistic +/- jitter_ms timing jitter.
            ack_jitter_ns = int(round(rng.uniform(-jitter_ms, jitter_ms) * 1e6))
            ack_ns = max(anchor_ns, deadline_ns + ack_jitter_ns)
            played_int = int(round(played_samples_exact))
            queued_int = max(0, int(round(queued_samples)))
            pacer.observe_playout_ack(
                ack_monotonic_ns=ack_ns,
                played_sample=played_int,
                produced_samples=produced_samples,
                queued_samples=queued_int,
            )

    mapping = pacer.playout_clock_mapping
    return {
        "ticks": num_ticks,
        "total_samples": produced_samples,
        "starvation_ticks": starvation_ticks,
        "min_queue_ms": min_queue_samples * 1000.0 / float(SAMPLE_RATE_HZ),
        "max_queue_ms": max_queue_samples * 1000.0 / float(SAMPLE_RATE_HZ),
        "final_queue_ms": (float(produced_samples) - played_samples_exact) * 1000.0 / float(SAMPLE_RATE_HZ),
        "steady_max_abs_err_ms": max(steady_abs_err_ms) if steady_abs_err_ms else 0.0,
        "steady_mean_abs_err_ms": (
            sum(steady_abs_err_ms) / len(steady_abs_err_ms) if steady_abs_err_ms else 0.0
        ),
        "estimated_drift_ppm": mapping.drift_ppm,
        "integral_drift_ppm": pacer.drift_servo.integral_drift_ppm,
        "uncertainty_ns": mapping.uncertainty_ns,
    }


def test_collapsed_buffer_defaults_enforce_160_to_320ms_prepared_and_40ms_sender_cap() -> None:
    """Verify legacy 1,280 ms (2x30,720) double-buffer collapsed to bounded 160-320 ms."""
    assert DEFAULT_MAX_BUFFERED_SAMPLES == 7_680  # 160 ms single-patch Voice IPC cap
    assert DEFAULT_MAX_PCM_QUEUE_SAMPLES == 15_360  # 320 ms Session prepared cap
    assert DEFAULT_UNIFIED_PREPARED_SAMPLES == 15_360
    assert DEFAULT_MAX_IRREVERSIBLE_SENDER_SAMPLES == 1_920  # 40 ms irreversible sender cap
    # Combined worst-case Voice + Session <= 480 ms (down from 1,280 ms)
    assert DEFAULT_MAX_BUFFERED_SAMPLES + DEFAULT_MAX_PCM_QUEUE_SAMPLES <= 23_040
    cfg = SessionConfig()
    assert cfg.max_pcm_queue_samples == 15_360
    assert cfg.max_irreversible_sender_samples == 1_920


def test_open_loop_control_demonstrates_200ppm_starvation_and_drift() -> None:
    """Positive control: proves +/-200 ppm skew breaks open-loop EpochPacer over 600 s."""
    fast_dac = _simulate_600s_playout(crystal_skew_ppm=+200.0, enable_servo=False)
    assert fast_dac["starvation_ticks"] > 1_000, "Open-loop pacer must starve under +200 ppm DAC"

    slow_dac = _simulate_600s_playout(crystal_skew_ppm=-200.0, enable_servo=False)
    assert slow_dac["starvation_ticks"] == 0
    # -200 ppm over 600 s accumulates ~120 ms of extra queue backlog beyond initial 66.7 ms prime
    assert slow_dac["final_queue_ms"] > 170.0


@pytest.mark.parametrize("skew_ppm", [+200.0, -200.0, +100.0, -100.0, 0.0])
def test_audioworklet_drift_servo_zero_starvation_and_zero_drift_over_600s(skew_ppm: float) -> None:
    """18,000-tick (600 s) test under +/-200 ppm crystal skew with ack jitter."""
    res = _simulate_600s_playout(crystal_skew_ppm=skew_ppm, enable_servo=True)

    # Exact 1,600 samples/tick preserved across all 18,000 ticks (zero stretching/dropping).
    assert res["total_samples"] == 18_000 * SAMPLES_PER_TICK
    # Zero AudioWorklet starvation events over the entire 10-minute call.
    assert res["starvation_ticks"] == 0
    # Receiver buffer never comes close to emptying or overflowing (centered at 66.7 ms = 2 ticks).
    assert res["min_queue_ms"] > 40.0
    assert res["max_queue_ms"] < 95.0
    # Zero drift accumulation: steady-state error stays well under 5 ms (vs 120 ms open-loop).
    assert res["steady_max_abs_err_ms"] < 5.0
    assert res["steady_mean_abs_err_ms"] < 1.5
    # ClockMapping drift estimate converges closely to true crystal skew.
    assert abs(float(res["estimated_drift_ppm"]) - skew_ppm) < 5.0
    assert abs(float(res["integral_drift_ppm"]) - skew_ppm) < 10.0


def test_separate_capture_and_playout_clock_mappings_remain_independent() -> None:
    """16 kHz mic capture clock and 48 kHz playout clock track distinct skews independently."""
    cap_est = ClockMappingEstimator(source_clock_id="capture-mic-16k", target_clock_id="host-monotonic")
    play_est = ClockMappingEstimator(source_clock_id="browser-audioworklet-48k", target_clock_id="host-monotonic")

    t0 = 50_000_000_000
    cap_skew = -175.0  # mic crystal slower by 175 ppm
    play_skew = +210.0  # DAC crystal faster by 210 ppm

    for step in range(300):  # 6 s of 20 ms mic frames / 10 s of 33.3 ms playout ticks
        t_cap = t0 + step * 20_000_000
        cap_samples = int(round((step * 0.020) * 16_000.0 * (1.0 + cap_skew * 1e-6)))
        cap_est.update(source_ns=sample_offset_ns(cap_samples, 16_000), target_ns=t_cap)

        t_play = t0 + (step * NS_PER_SECOND) // VIDEO_FPS
        play_samples = int(round((step / float(VIDEO_FPS)) * 48_000.0 * (1.0 + play_skew * 1e-6)))
        play_est.update(source_ns=sample_offset_ns(play_samples, 48_000), target_ns=t_play)

    cap_map = cap_est.mapping
    play_map = play_est.mapping
    assert cap_map.source_clock_id == "capture-mic-16k"
    assert play_map.source_clock_id == "browser-audioworklet-48k"
    assert abs(cap_map.drift_ppm - cap_skew) < 5.0
    assert abs(play_map.drift_ppm - play_skew) < 5.0
    assert math.isfinite(cap_map.uncertainty_ns) and cap_map.uncertainty_ns > 0
    assert math.isfinite(play_map.uncertainty_ns) and play_map.uncertainty_ns > 0
