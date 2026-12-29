"""CPU tests for stopping phonetics, mid-blink interruption, and long non-periodic idle."""

from __future__ import annotations

import numpy as np

from v3.live_motion import TICK_SAMPLES, Motion, MotionConfig
from v3.portrait.contracts import KinematicLimits, PoseBounds, VIDEO_FPS

from .synthetic_audio import (
    float32_to_pcm16_ticks,
    silence_tick,
    synth_open_aa,
    synth_round_uw,
    synth_spread_iy,
)


def test_interrupt_stops_phonetics_smoothly_without_pop_or_ghost_syllables() -> None:
    """Interrupt mid-vowel clears phonetics, preserves inertia, settles cleanly with zero ghosting."""
    motion = Motion(seed=808)
    aa_ticks = float32_to_pcm16_ticks(synth_open_aa(14, target_rms=0.20))

    pre_states = [
        motion.step(pts=i * TICK_SAMPLES, pcm=pcm, listening=False)
        for i, pcm in enumerate(aa_ticks)
    ]
    cutoff = pre_states[-1]
    assert cutoff.controls["jaw"] >= 0.45, f"Expected mid-vowel open jaw, got {cutoff.controls['jaw']:.3f}"

    # Call interrupt() and start new listening epoch at pts=0.
    motion.interrupt()
    post_states = [
        motion.step(pts=j * TICK_SAMPLES, pcm=silence_tick(), listening=True)
        for j in range(20)
    ]

    # 1. Physical inertia preserved on tick 0 (smooth decay, not a harsh instantaneous snap to 0
    #    and strictly inside KinematicLimits).
    assert 0.08 < post_states[0].controls["jaw"] < cutoff.controls["jaw"]
    assert abs(post_states[0].yaw_deg - cutoff.yaw_deg) < 1.5
    assert post_states[0].breath_phase_rad > cutoff.breath_phase_rad
    assert post_states[0].frame_id == 0
    assert post_states[0].epoch == cutoff.epoch + 1

    # 2. Rapid clean settling to rest closure (~167-200 ms = 5-6 ticks) with zero rebound / ghost syllables.
    assert post_states[5].controls["jaw"] < 0.05
    assert post_states[8].controls["jaw"] < 0.015
    assert post_states[-1].controls["jaw"] == 0.0
    assert post_states[-1].controls["round"] == 0.0
    assert post_states[-1].controls["labiodental"] == 0.0
    # Monotonic non-increasing jaw after cutoff (zero ghost syllable reopening!).
    jaws = [cutoff.controls["jaw"]] + [s.controls["jaw"] for s in post_states]
    for a, b in zip(jaws[:-1], jaws[1:], strict=True):
        assert b <= a + 1e-4, f"Ghost jaw rebound after interrupt: {a:.4f} -> {b:.4f}"

    # 3. No false hard bilabial slam on interrupt into silence (seal settles gently near rest_seal ~0.22).
    assert max(s.controls["seal"] for s in post_states) < 0.45


def test_interrupt_mid_vowel_into_immediate_new_utterance_clears_old_phonetics() -> None:
    """Interrupt mid-/u/ followed immediately by /i/ at pts=0 must not carry stale /u/ rounding."""
    motion = Motion(seed=909)
    uw_ticks = float32_to_pcm16_ticks(synth_round_uw(12, target_rms=0.18))
    for i, pcm in enumerate(uw_ticks):
        st = motion.step(pts=i * TICK_SAMPLES, pcm=pcm, listening=False)
    assert st.controls["round"] >= 0.35

    motion.interrupt()
    iy_ticks = float32_to_pcm16_ticks(synth_spread_iy(12, target_rms=0.18))
    new_states = [
        motion.step(pts=j * TICK_SAMPLES, pcm=pcm, listening=False)
        for j, pcm in enumerate(iy_ticks)
    ]
    # Rounding decays rapidly and /i/ spread takes over cleanly without a spurious occlusion spike.
    assert new_states[4].controls["round"] < 0.12
    assert new_states[-1].controls["spread"] >= 0.35
    assert max(s.controls["seal"] for s in new_states) < 0.35


def test_mid_blink_interruption_and_epoch_reset_completes_blink_and_preserves_gaze() -> None:
    """Interrupt + epoch-local pts=0 reset mid-blink must finish the blink and preserve fixation."""
    motion = Motion(seed=20261229)
    speech_loop = float32_to_pcm16_ticks(synth_open_aa(240, target_rms=0.18))

    # Advance during active speech until a natural blink enters the closing stroke.
    blink_cut_idx: int | None = None
    cut_state = None
    cut_ocular = None
    for i, pcm in enumerate(speech_loop):
        st = motion.step(pts=i * TICK_SAMPLES, pcm=pcm, listening=False)
        oc = motion.last_ocular_state
        assert oc is not None
        if oc["lid_phase"] == "closing" and 0.15 <= st.controls["blink_l"] <= 0.85:
            blink_cut_idx = i
            cut_state = st
            cut_ocular = oc
            break

    assert blink_cut_idx is not None and cut_state is not None and cut_ocular is not None
    fix_before = cut_ocular["fixation_camera_m"]
    assert cut_state.controls["jaw"] >= 0.35  # genuinely mid-speech AND mid-blink!

    # Snapshot right at mid-blink, interrupt, and reset pts=0 in listening mode.
    snap_mid_blink = motion.snapshot()
    motion.interrupt()

    post = []
    post_ocular = []
    for j in range(18):
        st = motion.step(pts=j * TICK_SAMPLES, pcm=silence_tick(), listening=True)
        post.append(st)
        oc = motion.last_ocular_state
        assert oc is not None
        post_ocular.append(oc)

    # 1. Blink MUST continue rising to full closure peak (>= 0.88), never snap back open on tick 0!
    assert post[0].controls["blink_l"] > cut_state.controls["blink_l"]
    peak_blink = max(s.controls["blink_l"] for s in post[:8])
    assert peak_blink >= 0.88, f"Mid-blink was aborted on interrupt: peak={peak_blink:.3f}"

    # 2. Blink MUST finish reopening cleanly (no stuck-closed stall; near-closed span <= 220 ms).
    near_closed_frames = sum(1 for s in post[:14] if s.controls["blink_l"] >= 0.65)
    assert 1 <= near_closed_frames <= 7, f"Unexpected near-closed span: {near_closed_frames} frames"
    assert post[12].controls["blink_l"] < 0.08
    assert post[12].controls["blink_r"] < 0.08
    assert post_ocular[12]["lid_phase"] == "open"

    # 3. Persistent 3D binocular fixation target survives blink occlusion across interrupt!
    while_closed_fix = post_ocular[1]["fixation_camera_m"]
    assert while_closed_fix == fix_before

    # 4. Head pose, velocity, and breathing phase remain smooth across interrupt + pts=0 reset.
    assert abs(post[0].yaw_deg - cut_state.yaw_deg) <= 1.5
    assert abs(post[0].pitch_deg - cut_state.pitch_deg) <= 1.0
    assert post[0].breath_phase_rad > cut_state.breath_phase_rad

    # 5. Meanwhile speech phonetics settled cleanly to zero!
    assert post[8].controls["jaw"] < 0.02

    # 6. Rewind to the exact mid-blink snapshot and test epoch-local pts=0 reset WITHOUT interrupt().
    motion.restore(snap_mid_blink)
    post_no_int = [
        motion.step(pts=j * TICK_SAMPLES, pcm=silence_tick(), listening=True)
        for j in range(15)
    ]
    assert post_no_int[0].controls["blink_l"] > cut_state.controls["blink_l"]
    assert max(s.controls["blink_l"] for s in post_no_int[:8]) >= 0.88
    assert post_no_int[12].controls["blink_l"] < 0.08


def test_long_idle_living_non_periodic_presence_and_zero_lip_chatter() -> None:
    """25 s (750 ticks) of listening silence: zero lip quiver, natural irregular blinks, non-looping posture."""
    pb = PoseBounds(-12.0, 12.0, -7.0, 7.0, -5.0, 5.0)
    lim = KinematicLimits()
    motion = Motion(config=MotionConfig(seed=42, pose_bounds=pb, kinematic_limits=lim))

    num_ticks = 25 * VIDEO_FPS  # 750 ticks = 25.0 s
    states = [
        motion.step(pts=i * TICK_SAMPLES, pcm=silence_tick(), listening=True)
        for i in range(num_ticks)
    ]

    # 1. Zero lip chatter / mouth flapping during entire 25 s idle.
    assert max(s.controls["jaw"] for s in states) == 0.0
    assert max(s.controls["round"] for s in states) == 0.0
    assert max(s.controls["labiodental"] for s in states) == 0.0
    assert min(s.controls["seal"] for s in states) >= 0.15

    # 2. Natural physiological blinks: multiple blinks over 25 s, bounded duration, irregular IBIs.
    blinks = np.array([0.5 * (s.controls["blink_l"] + s.controls["blink_r"]) for s in states])
    in_blink = blinks >= 0.65
    starts: list[int] = []
    durations: list[int] = []
    run = 0
    for i, flag in enumerate(in_blink):
        if flag:
            if run == 0:
                starts.append(i)
            run += 1
        elif run > 0:
            durations.append(run)
            run = 0
    if run > 0:
        durations.append(run)

    assert 3 <= len(starts) <= 12, f"Expected 3..12 natural blinks in 25 s, got {len(starts)}"
    assert all(1 <= d <= 7 for d in durations), f"Unphysiological blink closure durations (frames): {durations}"
    ibis_s = np.diff(starts) / float(VIDEO_FPS)
    assert float(np.std(ibis_s)) > 0.15, f"Inter-blink intervals appear rigidly periodic: {ibis_s}"

    # 3. Persistent living binocular gaze: stays bounded, makes subtle shifts/aversion returns (not frozen!).
    gx = np.array([s.controls["gaze_x"] for s in states])
    gy = np.array([s.controls["gaze_y"] for s in states])
    assert float(np.max(np.hypot(gx, gy))) <= lim.max_gaze_travel_norm + 1e-6
    assert float(np.ptp(gx)) >= 0.12, f"Gaze appears frozen over 25 s idle: ptp(gaze_x)={np.ptp(gx):.3f}"

    # 4. Living smooth bounded head posture with NO repetitive periodic oscillation.
    yaws = np.array([s.yaw_deg for s in states], dtype=np.float64)
    pitches = np.array([s.pitch_deg for s in states], dtype=np.float64)
    rolls = np.array([s.roll_deg for s in states], dtype=np.float64)
    assert all(pb.contains(s.yaw_deg, s.pitch_deg, s.roll_deg) for s in states)
    assert float(np.ptp(yaws)) >= 1.5, f"Head yaw looks frozen over 25 s idle: ptp={np.ptp(yaws):.3f}"
    assert float(np.ptp(pitches)) >= 0.6
    assert float(np.ptp(rolls)) >= 0.4

    # Check normalized autocorrelation at lags 3..12 s does not reveal a fixed periodic sine loop.
    y_zm = yaws - float(np.mean(yaws))
    var = float(np.dot(y_zm, y_zm))
    assert var > 1e-3
    ac_vals = [
        float(np.dot(y_zm[:-lag], y_zm[lag:])) / var
        for lag in range(3 * VIDEO_FPS, 12 * VIDEO_FPS)
    ]
    assert max(ac_vals) < 0.72, f"Detected repetitive periodic yaw oscillation (max ac={max(ac_vals):.3f})"

    # 5. Continuous monotonic breathing throughout 25 s idle (~4-7 full respiratory cycles).
    phases = np.array([s.breath_phase_rad for s in states])
    assert np.all(np.diff(phases) > 0.0)
    cycles = (phases[-1] - phases[0]) / (2.0 * np.pi)
    assert 3.8 <= cycles <= 7.5, f"Unexpected respiratory cycle count in 25 s: {cycles:.2f}"
