"""CPU unit tests for neutral+open calibration, 3D rendering, catchlights, occlusion, and outside-eye invariance."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from v3.eye_surface.calibration import (
    calibrate_binocular_model,
    verify_and_load_neutral_portrait,
)
from v3.eye_surface.contracts import (
    ANATOMICAL_EYEBALL_RADIUS_M,
    ANATOMICAL_IRIS_HALF_ANGLE_RAD,
    AssetVerificationError,
    BinocularCalibration,
    CalibrationError,
    CameraIntrinsics,
    CorrectionConfig,
    GazeState,
)
from v3.eye_surface.gaze import fit_joint_binocular_gaze
from v3.eye_surface.renderer import render_frame_eye_correction
from v3.eye_surface.tracking import observe_frame, verify_landmarker_asset
from v3.tests.eye_surface.synthetic import (
    DictSyntheticTracker,
    SYNTHETIC_LIGHT_DIR_CAM,
    SyntheticFrameSpec,
    synthesize_frame,
)


def _make_calibrated_synthetic_model(
    *, include_open_clip_frames: bool = True
) -> tuple[BinocularCalibration, CameraIntrinsics]:
    cfg = CorrectionConfig(verify_asset_hashes=False)
    # Neutral portrait at 1280x720 (matching master-720.png geometry)
    neutral_spec = SyntheticFrameSpec(frame_tag=100, depth_m=0.62)
    neutral_rgb, neutral_det, _ = synthesize_frame(neutral_spec, width=1280, height=720)
    dets = {100: neutral_det}

    open_candidates = []
    clip_intr = CameraIntrinsics.from_image_size(512, 512, focal_length_factor=cfg.focal_length_factor)
    if include_open_clip_frames:
        # Mix clean steady open frames (0, 1), a frame immediately preceding blink drop (2),
        # a smeared pre-blink frame (3), and a closed blink frame (4): only 0 & 1 should enter calibration!
        clip_specs = [
            SyntheticFrameSpec(frame_tag=1, yaw_deg=-6.0, pitch_deg=2.0, gaze_yaw_deg=5.0, gaze_pitch_deg=-2.0),
            SyntheticFrameSpec(frame_tag=2, yaw_deg=5.0, pitch_deg=-2.0, gaze_yaw_deg=-6.0, gaze_pitch_deg=3.0),
            SyntheticFrameSpec(frame_tag=3, yaw_deg=2.0, pitch_deg=1.0, gaze_yaw_deg=0.0, gaze_pitch_deg=0.0),
            SyntheticFrameSpec(frame_tag=4, smear_irises=True, left_aperture_scale=0.55, right_aperture_scale=0.55),
            SyntheticFrameSpec(frame_tag=5, left_aperture_scale=0.05, right_aperture_scale=0.05),
        ]
        for idx, sp in enumerate(clip_specs):
            rgb_c, det_c, _ = synthesize_frame(sp, width=512, height=512)
            dets[sp.frame_tag] = det_c
            obs_c = observe_frame(
                idx, rgb_c, DictSyntheticTracker(dets), clip_intr, config=cfg
            )
            open_candidates.append((idx, rgb_c, obs_c))

    tracker = DictSyntheticTracker(dets)
    calib = calibrate_binocular_model(
        neutral_rgb,
        tracker,
        config=cfg,
        open_clip_candidates=open_candidates or None,
        clip_intrinsics=clip_intr,
        neutral_portrait_path="synthetic_master_720.png",
        neutral_portrait_sha256="synthetic_sha256",
    )
    return calib, clip_intr


def test_calibration_geometry_lighting_and_persistence(tmp_path: Path) -> None:
    calib, _ = _make_calibrated_synthetic_model(include_open_clip_frames=True)
    # Steady clean open frames (0, 1) are accepted; blink-adjacent (2), smeared (3), and closed (4) are rejected!
    selected = calib.calibration_metrics["selected_open_frame_indices"]
    assert set(selected) == {0, 1}

    # Verify recovered physical eyeball geometry is close to ground truth
    for side in ("image_left", "image_right"):
        em = calib.eyes[side]
        assert abs(em.eyeball_radius_m - ANATOMICAL_EYEBALL_RADIUS_M) < 0.0018
        assert abs(em.iris_half_angle_rad - ANATOMICAL_IRIS_HALF_ANGLE_RAD) < 0.08
        assert np.isfinite(em.albedo_polar_linear).all()
        assert float(np.mean(em.sclera_color_linear)) > float(np.mean(em.iris_color_linear)) + 0.15

    # Verify primary catchlight direction recovered in upper-left front camera quadrant (-X, -Y, -Z)
    assert len(calib.lighting.catchlights) >= 1
    l_dir = calib.lighting.catchlights[0].direction_cam
    assert float(np.dot(l_dir, SYNTHETIC_LIGHT_DIR_CAM)) > 0.85

    # Pickle-free save/load round-trip + tamper detection
    jpath, npath = calib.save(tmp_path / "calib")
    loaded = BinocularCalibration.load(jpath)
    assert np.allclose(loaded.rigid_template_3d, calib.rigid_template_3d)
    assert np.allclose(
        loaded.eyes["image_left"].albedo_polar_linear,
        calib.eyes["image_left"].albedo_polar_linear,
    )

    # Corrupt NPZ bytes -> SHA-256 verification must raise CalibrationError
    raw = bytearray(npath.read_bytes())
    raw[-1] ^= 0xFF
    npath.write_bytes(bytes(raw))
    with pytest.raises(CalibrationError, match="SHA-256 mismatch"):
        BinocularCalibration.load(jpath)


def test_asset_hash_verification_errors(tmp_path: Path) -> None:
    dummy = tmp_path / "dummy.bin"
    dummy.write_bytes(b"synthetic-asset")
    with pytest.raises(AssetVerificationError, match="SHA-256 mismatch"):
        verify_landmarker_asset(dummy, expected_sha256="0" * 64)
    with pytest.raises(AssetVerificationError, match="not found"):
        verify_landmarker_asset(tmp_path / "missing.task")
    with pytest.raises(AssetVerificationError, match="SHA-256 mismatch"):
        verify_and_load_neutral_portrait(dummy, verify_hash=True, expected_sha256="0" * 64)


def test_3d_render_outside_eye_invariance_and_roundtrip_fidelity() -> None:
    calib, intr = _make_calibrated_synthetic_model(include_open_clip_frames=True)
    cfg = CorrectionConfig(mode="analytic", verify_asset_hashes=False)

    # Novel rotated head pose + shifted gaze on 512x512 clip frame
    spec = SyntheticFrameSpec(
        frame_tag=21,
        yaw_deg=8.0,
        pitch_deg=-3.5,
        roll_deg=2.0,
        gaze_yaw_deg=-9.0,
        gaze_pitch_deg=4.0,
    )
    rgb, det, gt_eye_masks = synthesize_frame(spec, width=512, height=512)
    tracker = DictSyntheticTracker({21: det})
    obs = observe_frame(
        0, rgb, tracker, intr, rigid_template_3d=calib.rigid_template_3d, config=cfg
    )
    assert obs.geometry_trusted
    fit = fit_joint_binocular_gaze(obs, calib, intr, cfg)
    assert fit.valid
    assert math.isclose(fit.yaw_deg, -9.0, abs_tol=1.5)
    assert math.isclose(fit.pitch_deg, 4.0, abs_tol=1.5)

    gaze = GazeState(
        yaw_deg=fit.yaw_deg,
        pitch_deg=fit.pitch_deg,
        vergence_deg=fit.vergence_deg,
        confidence=fit.confidence,
        source="analytic_fit",
    )
    res = render_frame_eye_correction(rgb, obs, gaze, calib, intr, config=cfg)
    assert res.applied is True
    assert res.outside_eye_changed_pixels == 0
    assert res.outside_eye_max_abs_diff == 0

    # Every pixel outside the ground-truth eyelid masks must be bit-for-bit identical
    gt_union = gt_eye_masks["image_left"] | gt_eye_masks["image_right"]
    # Rendered eye_mask must stay strictly inside (or on) the visible aperture
    assert np.array_equal(res.rgb_u8[~res.eye_mask], rgb[~res.eye_mask])
    assert int(np.sum(res.eye_mask & (~gt_union))) == 0
    # Rendered 3D appearance should closely match ground-truth 3D synthetic eye
    assert res.inside_eye_mean_abs_diff < 18.0


def test_closed_eyelids_external_occluder_and_untrusted_passthrough() -> None:
    calib, intr = _make_calibrated_synthetic_model(include_open_clip_frames=False)
    cfg = CorrectionConfig(mode="analytic", verify_asset_hashes=False)
    neutral_gaze = GazeState(0.0, 0.0, 1.5, 1.0, "external")

    # 1. Closed eyelids (frames 59-75 scenario): must pass through untouched, no lid reconstruction!
    closed_spec = SyntheticFrameSpec(
        frame_tag=31, left_aperture_scale=0.05, right_aperture_scale=0.05
    )
    rgb_c, det_c, _ = synthesize_frame(closed_spec)
    obs_c = observe_frame(
        0, rgb_c, DictSyntheticTracker({31: det_c}), intr, rigid_template_3d=calib.rigid_template_3d, config=cfg
    )
    res_c = render_frame_eye_correction(rgb_c, obs_c, neutral_gaze, calib, intr, config=cfg)
    assert res_c.applied is False
    assert res_c.status == "passthrough_closed"
    assert np.array_equal(res_c.rgb_u8, rgb_c)

    # 2. Genuine foreign external occluder covering image_left eye: must respect occlusion!
    occ_spec = SyntheticFrameSpec(
        frame_tag=32,
        external_occluder_side="image_left",
        occluder_rgb_u8=(25, 235, 35),
        occluder_fraction=0.80,
    )
    rgb_o, det_o, _ = synthesize_frame(occ_spec)
    obs_o = observe_frame(
        1, rgb_o, DictSyntheticTracker({32: det_o}), intr, rigid_template_3d=calib.rigid_template_3d, config=cfg
    )
    res_o = render_frame_eye_correction(rgb_o, obs_o, neutral_gaze, calib, intr, config=cfg)
    assert res_o.eyes["image_left"].applied is False
    assert res_o.eyes["image_left"].status == "passthrough_occluded"
    assert res_o.eyes["image_right"].applied is True
    assert res_o.outside_eye_changed_pixels == 0

    # 3. Untrusted geometry: fail closed bit-for-bit passthrough
    bad_spec = SyntheticFrameSpec(frame_tag=33, corrupt_mp_pose_deg=30.0)
    rgb_b, det_b, _ = synthesize_frame(bad_spec)
    obs_b = observe_frame(
        2, rgb_b, DictSyntheticTracker({33: det_b}), intr, rigid_template_3d=calib.rigid_template_3d, config=cfg
    )
    assert obs_b.geometry_trusted is False
    res_b = render_frame_eye_correction(rgb_b, obs_b, neutral_gaze, calib, intr, config=cfg)
    assert res_b.applied is False
    assert res_b.status == "passthrough_untrusted_geometry"
    assert np.array_equal(res_b.rgb_u8, rgb_b)


def test_corneal_catchlight_toggle_changes_specular_peak() -> None:
    calib, intr = _make_calibrated_synthetic_model(include_open_clip_frames=False)
    spec = SyntheticFrameSpec(frame_tag=40, gaze_yaw_deg=0.0, gaze_pitch_deg=0.0)
    rgb, det, _ = synthesize_frame(spec)
    obs = observe_frame(
        0, rgb, DictSyntheticTracker({40: det}), intr, rigid_template_3d=calib.rigid_template_3d
    )
    gaze = GazeState(0.0, 0.0, 1.5, 1.0, "external")
    res_on = render_frame_eye_correction(
        rgb, obs, gaze, calib, intr, config=CorrectionConfig(enable_catchlights=True)
    )
    res_off = render_frame_eye_correction(
        rgb, obs, gaze, calib, intr, config=CorrectionConfig(enable_catchlights=False)
    )
    boost = res_on.rgb_u8.astype(np.int16) - res_off.rgb_u8.astype(np.int16)
    # Catchlights must never darken pixels and must add a crisp corneal highlight on the iris
    assert int(np.min(boost[res_on.eye_mask])) >= 0
    assert int(np.max(boost[res_on.eye_mask])) > 40
    # Peak corneal catchlight must sit inside the calibrated iris radius (upper-left quadrant)
    luma_boost = np.mean(boost, axis=-1)
    peak_y, peak_x = np.unravel_index(int(np.argmax(luma_boost)), luma_boost.shape)
    dists = [
        float(np.hypot(peak_x - obs.eyes[s].iris_center_xy[0], peak_y - obs.eyes[s].iris_center_xy[1]))
        / obs.eyes[s].iris_radius_px
        for s in ("image_left", "image_right")
    ]
    assert min(dists) < 1.05
