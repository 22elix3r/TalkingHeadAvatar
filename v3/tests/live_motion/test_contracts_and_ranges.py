"""CPU tests for v3.live_motion public contract, validation, control ranges, and renderer bounds."""

from __future__ import annotations

import math

import numpy as np
import pytest

from v3.live_motion import (
    DEFAULT_CONTROL_BOUNDS,
    DRIVER_CAPABILITIES,
    TICK_SAMPLES,
    LiveMotionError,
    Motion,
    MotionConfig,
    MotionSnapshot,
)
from v3.portrait.contracts import (
    ALL_CONTROL_NAMES,
    CalibrationPack,
    ControlState,
    KinematicLimits,
    PoseBounds,
    VIDEO_FPS,
    compute_basis_revision,
)

from .synthetic_audio import (
    float32_to_pcm16_ticks,
    silence_tick,
    synth_bilabial_nasal_m,
    synth_labiodental_f,
    synth_open_aa,
    synth_round_uw,
    synth_sibilant_s,
    synth_spread_iy,
)


def _assert_valid_control_state(
    state: ControlState,
    *,
    pose_bounds: PoseBounds,
    control_bounds: dict[str, tuple[float, float]],
    max_gaze_travel: float,
    prev: ControlState | None = None,
    limits: KinematicLimits | None = None,
) -> None:
    assert isinstance(state, ControlState)
    assert math.isfinite(state.yaw_deg)
    assert math.isfinite(state.pitch_deg)
    assert math.isfinite(state.roll_deg)
    assert math.isfinite(state.breath_phase_rad)
    assert math.isfinite(state.breath_amplitude)
    assert state.breath_amplitude >= 0.0
    assert pose_bounds.contains(state.yaw_deg, state.pitch_deg, state.roll_deg, tol=1e-5)

    assert set(state.controls.keys()) == set(ALL_CONTROL_NAMES)
    for k in ALL_CONTROL_NAMES:
        val = state.controls[k]
        assert isinstance(val, float)
        assert math.isfinite(val), f"Non-finite control {k}={val}"
        lo, hi = control_bounds[k]
        assert lo - 1e-6 <= val <= hi + 1e-6, f"Control {k}={val} out of [{lo}, {hi}]"

    gaze_norm = math.hypot(state.controls["gaze_x"], state.controls["gaze_y"])
    assert gaze_norm <= max_gaze_travel + 1e-6

    # Acting priorities: strong seal suppresses jaw; strong blink attenuates gaze.
    if state.controls["seal"] >= 0.90:
        assert state.controls["jaw"] <= 0.12
    if max(state.controls["blink_l"], state.controls["blink_r"]) >= 0.92:
        assert gaze_norm <= 0.25

    if prev is not None and limits is not None:
        dt = 1.0 / float(VIDEO_FPS)
        assert abs(state.yaw_deg - prev.yaw_deg) / dt <= limits.max_yaw_vel_deg_s + 1e-3
        assert abs(state.pitch_deg - prev.pitch_deg) / dt <= limits.max_pitch_vel_deg_s + 1e-3
        assert abs(state.roll_deg - prev.roll_deg) / dt <= limits.max_roll_vel_deg_s + 1e-3
        assert abs(state.controls["gaze_x"] - prev.controls["gaze_x"]) / dt <= limits.max_gaze_vel_norm_s + 1e-3
        assert abs(state.controls["gaze_y"] - prev.controls["gaze_y"]) / dt <= limits.max_gaze_vel_norm_s + 1e-3
        # Breath phase advances monotonically without snapping back.
        assert state.breath_phase_rad > prev.breath_phase_rad


def test_public_exports_capabilities_and_heuristic_limitations() -> None:
    motion = Motion()
    caps = motion.capabilities()
    assert caps == DRIVER_CAPABILITIES
    assert caps.sample_rate_hz == 48_000
    assert caps.video_fps == 30
    assert caps.tick_samples == TICK_SAMPLES == 1600
    assert caps.future_lookahead_samples == 0
    assert caps.future_lookahead_ms == 0.0
    assert caps.uses_offline_alignment is False
    assert caps.uses_donor_motion is False
    assert caps.uses_trained_viseme_model is False
    assert caps.qualifies_r3_closure_gate is False
    assert len(caps.limitations) >= 4
    joined = " ".join(caps.limitations).lower()
    assert "lookahead" in joined or "anticipatory" in joined
    assert "/m/" in joined and "/f" in joined


def test_input_validation_and_clock_contract() -> None:
    motion = Motion()
    sil = silence_tick()

    with pytest.raises(LiveMotionError, match="3200 bytes"):
        motion.step(pts=0, pcm=b"\x00" * 1600, listening=True)
    with pytest.raises(LiveMotionError, match="bytes-like"):
        motion.step(pts=0, pcm="not-bytes", listening=True)  # type: ignore[arg-type]
    with pytest.raises(LiveMotionError, match="bool"):
        motion.step(pts=0, pcm=sil, listening=1)  # type: ignore[arg-type]
    with pytest.raises(LiveMotionError, match="exact int"):
        motion.step(pts=True, pcm=sil, listening=True)  # type: ignore[arg-type]
    with pytest.raises(LiveMotionError, match=">= 0"):
        motion.step(pts=-1600, pcm=sil, listening=True)
    with pytest.raises(LiveMotionError, match="multiple of 1600"):
        motion.step(pts=800, pcm=sil, listening=True)

    motion.step(pts=0, pcm=sil, listening=True)
    motion.step(pts=1600, pcm=sil, listening=True)

    # Duplicate non-zero pts and skipped non-zero pts are rejected.
    with pytest.raises(LiveMotionError, match="Non-contiguous"):
        motion.step(pts=1600, pcm=sil, listening=True)
    with pytest.raises(LiveMotionError, match="Non-contiguous"):
        motion.step(pts=4800, pcm=sil, listening=True)

    # Epoch-local pts=0 reset is accepted and increments epoch without resetting tick count.
    st_reset = motion.step(pts=0, pcm=sil, listening=False)
    assert st_reset.frame_id == 0
    assert st_reset.epoch == 1
    assert motion.continuous_tick == 3

    # Invalid restore inputs are rejected cleanly.
    with pytest.raises(LiveMotionError, match="MotionSnapshot"):
        motion.restore({"not": "a snapshot"})  # type: ignore[arg-type]
    bad_snap = MotionSnapshot(
        schema_version=999,
        driver_id=DRIVER_CAPABILITIES.driver_id,
        continuous_tick=0,
        epoch=0,
        turn=0,
        last_pts=None,
        payload=(),
    )
    with pytest.raises(LiveMotionError, match="schema_version"):
        motion.restore(bad_snap)


def test_control_ranges_kinematic_limits_and_calibration_compatibility() -> None:
    pb = PoseBounds(-12.0, 12.0, -7.0, 7.0, -5.0, 5.0)
    lim = KinematicLimits()
    motion = Motion(pose_bounds=pb, kinematic_limits=lim, seed=1337)

    # Concatenate extreme variety: idle -> /a/ -> /m/ -> /u/ -> /i/ -> /f/ -> /s/ -> impulse -> interrupt -> idle.
    audio = np.concatenate(
        [
            np.zeros(12 * TICK_SAMPLES, dtype=np.float32),
            synth_open_aa(10, target_rms=0.28, f0_hz=145.0, f0_end_hz=235.0),
            synth_bilabial_nasal_m(4, target_rms=0.03),
            synth_round_uw(10, target_rms=0.22),
            synth_spread_iy(10, target_rms=0.22),
            synth_labiodental_f(8, target_rms=0.09),
            synth_sibilant_s(8, target_rms=0.24),
            np.full(2 * TICK_SAMPLES, 0.99, dtype=np.float32),  # full-scale DC/clipping stress
            synth_open_aa(8, target_rms=0.25),
        ]
    )
    ticks = float32_to_pcm16_ticks(audio)

    # Synthetic calibration pack matching v3/portrait/contracts.py dimensions (13 x 63).
    basis = np.zeros((len(ALL_CONTROL_NAMES), 63), dtype=np.float32)
    for i in range(len(ALL_CONTROL_NAMES)):
        basis[i, i] = 0.02
    ctrl_bounds_list = {k: [v[0], v[1]] for k, v in DEFAULT_CONTROL_BOUNDS.items()}
    pose_bounds_deg = {"yaw": [-12.0, 12.0], "pitch": [-7.0, 7.0], "roll": [-5.0, 5.0]}
    basis_rev = compute_basis_revision(
        character_revision="test-char-v1",
        control_names=list(ALL_CONTROL_NAMES),
        control_basis=basis.tolist(),
        control_bounds=ctrl_bounds_list,
        pose_bounds_deg=pose_bounds_deg,
    )
    cal = CalibrationPack(
        schema_version=1,
        character_id="test_char",
        character_revision="test-char-v1",
        basis_revision=basis_rev,
        evidence_class="synthetic_fixture_analytic",
        observer_kind="analytic_fixture_observer",
        control_names=list(ALL_CONTROL_NAMES),
        observation_names=[],
        latent_dim=63,
        probe_eps=0.025,
        lambda_leak=8.0,
        lambda_reg=0.01,
        jacobian=[],
        control_basis=basis.tolist(),
        control_response=[],
        control_bounds=ctrl_bounds_list,
        pose_bounds_deg=pose_bounds_deg,
        leakage_summary={},
        phoneme_pose_checks={},
    )

    prev: ControlState | None = None
    prev_vel = np.zeros(3, dtype=np.float64)
    dt = 1.0 / float(VIDEO_FPS)

    for idx, pcm in enumerate(ticks):
        listening = idx < 12
        st = motion.step(pts=idx * TICK_SAMPLES, pcm=pcm, listening=listening)
        _assert_valid_control_state(
            st,
            pose_bounds=pb,
            control_bounds=DEFAULT_CONTROL_BOUNDS,
            max_gaze_travel=lim.max_gaze_travel_norm,
            prev=prev,
            limits=lim,
        )
        if prev is not None:
            cur_vel = np.array(
                [st.yaw_deg - prev.yaw_deg, st.pitch_deg - prev.pitch_deg, st.roll_deg - prev.roll_deg],
                dtype=np.float64,
            ) / dt
            if idx >= 2:
                accel = np.abs(cur_vel - prev_vel) / dt
                assert float(np.max(accel)) <= lim.max_angular_accel_deg_s2 + 1e-2
            prev_vel = cur_vel
        # Compatible with portrait CalibrationPack.to_delta_exp without errors.
        delta_exp = cal.to_delta_exp(st.controls)
        assert delta_exp.shape == (21, 3)
        assert np.isfinite(delta_exp).all()
        prev = st

    # Interrupt + epoch-local pts=0 reset must also obey every kinematic and range bound.
    motion.interrupt()
    for j in range(25):
        st = motion.step(pts=j * TICK_SAMPLES, pcm=silence_tick(), listening=True)
        _assert_valid_control_state(
            st,
            pose_bounds=pb,
            control_bounds=DEFAULT_CONTROL_BOUNDS,
            max_gaze_travel=lim.max_gaze_travel_norm,
            prev=prev,
            limits=lim,
        )
        prev = st


def test_custom_tighter_bounds_respected_and_no_global_mutable_state() -> None:
    tight_pose = PoseBounds(-4.0, 4.0, -2.5, 2.5, -2.0, 2.0)
    tight_controls = dict(DEFAULT_CONTROL_BOUNDS)
    tight_controls["jaw"] = (0.0, 0.45)
    tight_controls["gaze_x"] = (-0.30, 0.30)
    tight_controls["gaze_y"] = (-0.20, 0.20)
    tight_limits = KinematicLimits(max_gaze_travel_norm=0.32)

    m_a = Motion(
        config=MotionConfig(
            seed=99,
            pose_bounds=tight_pose,
            kinematic_limits=tight_limits,
            control_bounds=tight_controls,
        )
    )
    m_b = Motion(
        config=MotionConfig(
            seed=99,
            pose_bounds=tight_pose,
            kinematic_limits=tight_limits,
            control_bounds=tight_controls,
        )
    )
    m_other = Motion(seed=12345)

    ticks = float32_to_pcm16_ticks(synth_open_aa(20, target_rms=0.25))
    prev_a: ControlState | None = None
    for i, pcm in enumerate(ticks):
        # Interleave a third instance with different seed & inputs to prove zero shared global state.
        m_other.step(pts=i * TICK_SAMPLES, pcm=silence_tick(), listening=True)
        sa = m_a.step(pts=i * TICK_SAMPLES, pcm=pcm, listening=False)
        sb = m_b.step(pts=i * TICK_SAMPLES, pcm=pcm, listening=False)
        assert sa == sb
        _assert_valid_control_state(
            sa,
            pose_bounds=tight_pose,
            control_bounds=tight_controls,
            max_gaze_travel=0.32,
            prev=prev_a,
            limits=tight_limits,
        )
        # Mutating caller's copy of returned controls dict must not affect subsequent steps!
        sa.controls["jaw"] = 999.0
        sa.controls["gaze_x"] = -999.0
        prev_a = sb
