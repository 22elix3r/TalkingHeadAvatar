"""Offline CPU tests for finite-difference calibration, leakage suppression, phoneme separation & governor."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from v3.portrait.calibrate import (
    AnalyticFixtureObserver,
    DenseFlowRegionObserver,
    calibrate_portrait,
    probe_latent_jacobian,
    solve_regularized_control_basis,
)
from v3.portrait.contracts import (
    ALL_CONTROL_NAMES,
    CalibrationPack,
    ControlGovernor,
    ControlState,
    KinematicLimits,
    OBSERVATION_CHANNELS,
    PoseBounds,
    enforce_control_priorities,
)
from v3.portrait.render import AnalyticFixtureRenderer, build_synthetic_fixture_pack


def test_leakage_penalty_suppresses_cross_region_bleed_and_separates_phonemes(tmp_path: Path) -> None:
    pack = build_synthetic_fixture_pack()
    renderer = AnalyticFixtureRenderer()
    renderer.prepare_source(pack.source_crop_512, pack.character_revision)
    obs = AnalyticFixtureObserver(renderer)

    probe_dirs, jac, _ = probe_latent_jacobian(renderer, obs, probe_eps=0.05)
    assert probe_dirs.shape[1] == 63
    assert jac.shape[0] == len(OBSERVATION_CHANNELS)

    _, _, leak_unpenalized = solve_regularized_control_basis(probe_dirs, jac, lambda_leak=0.0, lambda_reg=1e-2, max_latent_norm=2.0)
    _, _, leak_penalized = solve_regularized_control_basis(probe_dirs, jac, lambda_leak=12.0, lambda_reg=1e-2, max_latent_norm=2.0)

    # Jaw and blink_l have intentional raw coupling in AnalyticFixtureRenderer; penalty must reduce leakage.
    assert leak_penalized["jaw"] <= leak_unpenalized["jaw"] + 1e-4
    assert leak_penalized["jaw"] < 0.05
    assert leak_penalized["blink_l"] < 0.05
    assert leak_penalized["seal"] < 0.05

    cal = calibrate_portrait(renderer, pack, observer=obs, max_latent_norm=2.0)
    assert cal.phoneme_pose_checks["all_yaws_distinct"] is True
    for yaw_key in ("-12.0", "+0.0", "+12.0"):
        entry = cal.phoneme_pose_checks["per_yaw"][yaw_key]
        assert entry["distinct"] is True
        # Open /a/ must have significantly larger inner lip gap than sealed /m/
        assert entry["mouth_inner_gap_a"] > entry["mouth_inner_gap_m"] + 5.0
        # Rounded /u/ must narrow corners and raise roundness
        assert entry["mouth_corner_spread_u"] < 0.0
        assert entry["mouth_roundness_u"] > 0.0
        # Labiodental /f/ must strongly elevate lower_lip_retract
        assert entry["lower_lip_retract_f"] > 2.0

    # Roundtrip save/load and revision integrity check
    cpath = tmp_path / "cal.json"
    cal.save(cpath)
    loaded = CalibrationPack.load(cpath)
    loaded.verify_revision(pack.character_revision, cal.basis_revision)
    assert loaded.basis_matrix().shape == (len(ALL_CONTROL_NAMES), 63)


def test_dense_flow_observer_detects_rendered_mouth_and_blink_motion() -> None:
    pack = build_synthetic_fixture_pack()
    renderer = AnalyticFixtureRenderer()
    cal = calibrate_portrait(renderer, pack, max_latent_norm=2.0)
    flow_obs = DenseFlowRegionObserver(pack.roi_anchors)

    st_neu = ControlState(character_revision=cal.character_revision, basis_revision=cal.basis_revision)
    st_open = ControlState(controls={"jaw": 0.9}, character_revision=cal.character_revision, basis_revision=cal.basis_revision)
    st_blink = ControlState(controls={"blink_l": 1.0, "blink_r": 1.0}, character_revision=cal.character_revision, basis_revision=cal.basis_revision)

    img_neu = renderer.render_state(st_neu, cal).rgb_512
    img_open = renderer.render_state(st_open, cal).rgb_512
    img_blink = renderer.render_state(st_blink, cal).rgb_512

    y_open = flow_obs.observe(img_open, img_neu)
    y_blink = flow_obs.observe(img_blink, img_neu)

    idx_gap = OBSERVATION_CHANNELS.index("mouth_inner_gap")
    idx_le = OBSERVATION_CHANNELS.index("left_eye_aperture")
    idx_re = OBSERVATION_CHANNELS.index("right_eye_aperture")

    assert y_open[idx_gap] > 0.5, f"Expected positive optical-flow mouth gap on /a/, got {y_open[idx_gap]}"
    assert abs(y_open[idx_le]) < abs(y_open[idx_gap])
    assert (y_blink[idx_le] + y_blink[idx_re]) < -0.1 or np.linalg.norm(y_blink[:2]) > 0.05


def test_control_priorities_and_kinematic_governor() -> None:
    # Lip seal outranks jaw and smile/cheek; blink outranks gaze; gaze magnitude bounded
    eff = enforce_control_priorities(
        {"seal": 1.0, "jaw": 0.8, "cheek": 0.9, "spread": 0.8, "blink_l": 1.0, "gaze_x": 0.9, "gaze_y": 0.9},
        max_gaze_travel=0.85,
    )
    assert eff["jaw"] == 0.0
    assert eff["cheek"] < 0.2
    assert eff["spread"] < 0.2
    assert math.hypot(eff["gaze_x"], eff["gaze_y"]) < 0.25

    # Governor enforces yaw/pitch/roll bounds and angular speed cap
    pb = PoseBounds(-12.0, 12.0, -7.0, 7.0, -5.0, 5.0)
    lim = KinematicLimits(max_yaw_vel_deg_s=45.0, max_pitch_vel_deg_s=30.0, max_roll_vel_deg_s=25.0, max_angular_accel_deg_s2=240.0)
    gov = ControlGovernor(pb, lim, dt=1.0 / 30.0)

    s0 = gov.step(ControlState(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0))
    s1 = gov.step(ControlState(yaw_deg=20.0, pitch_deg=-15.0, roll_deg=12.0))
    assert pb.contains(s1.yaw_deg, s1.pitch_deg, s1.roll_deg)
    assert abs(s1.yaw_deg - s0.yaw_deg) <= lim.max_yaw_vel_deg_s / 30.0 + 1e-6
    assert abs(s1.pitch_deg - s0.pitch_deg) <= lim.max_pitch_vel_deg_s / 30.0 + 1e-6
    assert abs(s1.roll_deg - s0.roll_deg) <= lim.max_roll_vel_deg_s / 30.0 + 1e-6


def test_pose_governor_brakes_before_a_fixed_target_without_rebounding() -> None:
    limits = KinematicLimits()
    gov = ControlGovernor(PoseBounds(-12, 12, -7, 7, -5, 5), limits, dt=1 / 30)
    samples = [gov.step(ControlState(yaw_deg=1.3))]
    samples.extend(gov.step(ControlState(yaw_deg=-8, pitch_deg=7, roll_deg=-5)) for _ in range(30))
    poses = np.array([(s.yaw_deg, s.pitch_deg, s.roll_deg) for s in samples])
    np.testing.assert_allclose(poses[-1], [-8, 7, -5])
    speed = np.diff(poses, axis=0) * 30
    assert np.all(speed * [-1, 1, -1] >= -1e-8)
    assert np.max(np.abs(np.diff(speed, axis=0))) * 30 <= limits.max_angular_accel_deg_s2 + 1e-8
