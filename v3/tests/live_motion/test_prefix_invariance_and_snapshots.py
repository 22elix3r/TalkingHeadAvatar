"""CPU tests for strict causal prefix invariance and independent snapshot/restore."""

from __future__ import annotations

import copy
import numpy as np

from v3.live_motion import TICK_SAMPLES, Motion

from .synthetic_audio import (
    float32_to_pcm16_ticks,
    silence_tick,
    synth_labiodental_f,
    synth_open_aa,
    synth_round_uw,
    synth_spread_iy,
)


def test_strict_causal_prefix_invariance_zero_lookahead() -> None:
    """Identical prefixes with diverging future suffixes must emit bit-identical ControlStates."""
    prefix_audio = np.concatenate(
        [
            np.zeros(10 * TICK_SAMPLES, dtype=np.float32),
            synth_open_aa(12, target_rms=0.18, f0_hz=150.0, f0_end_hz=195.0),
            synth_round_uw(8, target_rms=0.18),
        ]
    )
    prefix_ticks = float32_to_pcm16_ticks(prefix_audio)
    prefix_flags = [i < 10 for i in range(len(prefix_ticks))]

    suffix_a = float32_to_pcm16_ticks(synth_spread_iy(15, target_rms=0.20))
    suffix_b = float32_to_pcm16_ticks(synth_labiodental_f(15, target_rms=0.07))
    suffix_c = [silence_tick() for _ in range(15)]

    m_a = Motion(seed=4242)
    m_b = Motion(seed=4242)
    m_c = Motion(seed=4242)

    out_a = []
    out_b = []
    out_c = []

    for i, (pcm, is_listen) in enumerate(zip(prefix_ticks, prefix_flags, strict=True)):
        pts = i * TICK_SAMPLES
        out_a.append(m_a.step(pts=pts, pcm=pcm, listening=is_listen))
        out_b.append(m_b.step(pts=pts, pcm=pcm, listening=is_listen))
        out_c.append(m_c.step(pts=pts, pcm=pcm, listening=is_listen))

    # Every single prefix tick (0..len(prefix)-1) must be bit-for-bit identical!
    assert out_a == out_b == out_c

    # Now feed completely different suffixes (including an interrupt on branch C).
    m_c.interrupt()
    k = len(prefix_ticks)
    tail_a, tail_b, tail_c = [], [], []
    for j in range(15):
        tail_a.append(m_a.step(pts=(k + j) * TICK_SAMPLES, pcm=suffix_a[j], listening=False))
        tail_b.append(m_b.step(pts=(k + j) * TICK_SAMPLES, pcm=suffix_b[j], listening=False))
        tail_c.append(m_c.step(pts=j * TICK_SAMPLES, pcm=suffix_c[j], listening=True))

    # Suffixes must actually diverge on oral controls (proving real sensitivity to future inputs).
    assert max(s.controls["spread"] for s in tail_a) > max(s.controls["spread"] for s in tail_b) + 0.12
    assert max(s.controls["labiodental"] for s in tail_b) > max(s.controls["labiodental"] for s in tail_a) + 0.15
    assert tail_c[-1].controls["jaw"] < 0.02


def test_snapshot_restore_exact_replay_independence_and_pre_step_rewind() -> None:
    """Snapshots must be independent, deepcopy-safe, reusable, and exact across rewinds."""
    motion = Motion(seed=2026)

    # 1. Snapshot BEFORE tick 0 (matching v3.live_session.Session.start()).
    snap_init = motion.snapshot()
    snap_init_copy = copy.deepcopy(snap_init)
    assert snap_init == snap_init_copy

    stream = float32_to_pcm16_ticks(
        np.concatenate(
            [
                np.zeros(6 * TICK_SAMPLES, dtype=np.float32),
                synth_open_aa(14, target_rms=0.19, f0_hz=155.0, f0_end_hz=210.0),
                synth_round_uw(10, target_rms=0.17),
                synth_spread_iy(10, target_rms=0.17),
            ]
        )
    )
    flags = [i < 6 for i in range(len(stream))]

    # First run + capture mid-speech snapshot at tick 18.
    first_run = []
    snap_mid = None
    for i, (pcm, is_listen) in enumerate(zip(stream, flags, strict=True)):
        first_run.append(motion.step(pts=i * TICK_SAMPLES, pcm=pcm, listening=is_listen))
        if i == 18:
            snap_mid = motion.snapshot()
    assert snap_mid is not None

    # Mutate motion heavily afterwards (interrupt + 40 more ticks + epoch reset).
    motion.interrupt()
    for j in range(40):
        motion.step(pts=j * TICK_SAMPLES, pcm=silence_tick(), listening=True)

    # 2. Restore initial snapshot and verify bit-identical full replay.
    motion.restore(snap_init)
    replay_full = [
        motion.step(pts=i * TICK_SAMPLES, pcm=pcm, listening=is_listen)
        for i, (pcm, is_listen) in enumerate(zip(stream, flags, strict=True))
    ]
    assert replay_full == first_run

    # 3. Restore mid-speech snapshot TWICE and verify exact bit-identical tail both times
    #    (proves restore() never aliases or mutates the stored snapshot!).
    for _ in range(2):
        motion.restore(snap_mid)
        replay_tail = [
            motion.step(pts=i * TICK_SAMPLES, pcm=stream[i], listening=flags[i])
            for i in range(19, len(stream))
        ]
        assert replay_tail == first_run[19:]
        # Perturb after replay before second restore.
        motion.interrupt()
        motion.step(pts=0, pcm=silence_tick(), listening=True)

    # 4. Cross-instance restore into a fresh Motion with a DIFFERENT initial seed reproduces exact tail!
    fresh = Motion(seed=777777)
    fresh.restore(copy.deepcopy(snap_mid))
    fresh_tail = [
        fresh.step(pts=i * TICK_SAMPLES, pcm=stream[i], listening=flags[i])
        for i in range(19, len(stream))
    ]
    assert fresh_tail == first_run[19:]


def test_epoch_local_pts_reset_preserves_physical_state_without_interrupt() -> None:
    """Epoch-local pts=0 transition (e.g. listening -> speaking) preserves pose, gaze, blink, breath."""
    motion = Motion(seed=55)
    prev = None
    for i in range(45):
        prev = motion.step(pts=i * TICK_SAMPLES, pcm=silence_tick(), listening=True)
    assert prev is not None
    oc_before = motion.last_ocular_state
    assert oc_before is not None

    # Transition to epoch 1 at pts=0 without calling interrupt().
    speech_ticks = float32_to_pcm16_ticks(synth_open_aa(6, target_rms=0.18))
    first_new = motion.step(pts=0, pcm=speech_ticks[0], listening=False)
    oc_after = motion.last_ocular_state
    assert oc_after is not None

    assert first_new.frame_id == 0
    assert first_new.epoch == prev.epoch + 1
    assert first_new.turn == prev.turn + 1
    assert motion.continuous_tick == 46
    # Physical head pose, breath phase, and gaze fixation remain continuous across pts=0 reset.
    assert abs(first_new.yaw_deg - prev.yaw_deg) < 1.5
    assert abs(first_new.pitch_deg - prev.pitch_deg) < 1.0
    assert abs(first_new.roll_deg - prev.roll_deg) < 0.8
    assert 0.02 < (first_new.breath_phase_rad - prev.breath_phase_rad) < 0.10
    assert abs(first_new.controls["gaze_x"] - prev.controls["gaze_x"]) <= 5.0 / 30.0 + 1e-4
