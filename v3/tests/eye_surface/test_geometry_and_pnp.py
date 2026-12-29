"""CPU unit tests for 3D camera/head/eye geometry, Listing's law, eyelid splines, and fail-closed PnP."""

from __future__ import annotations

import math

import numpy as np
import pytest

from v3.eye_surface.contracts import CameraIntrinsics, CorrectionConfig
from v3.eye_surface.geometry import (
    EyelidApertureSpline,
    R_CAM_FROM_HEAD_NEUTRAL,
    angles_from_gaze_direction_head,
    binocular_eye_angles,
    corneal_dome_normal_eye,
    euler_deg_from_head_rotation,
    fixation_target_from_binocular_angles,
    gaze_angles_from_fixation_target,
    gaze_direction_head,
    head_rotation_from_euler_deg,
    linear_to_srgb,
    listing_rotation_from_gaze,
    mediapipe_transform_to_r_cam_from_head,
    pixel_rays_cam,
    project_points_cam,
    ray_sphere_intersect,
    rotation_angle_deg,
    srgb_to_linear,
)
from v3.eye_surface.tracking import observe_frame, solve_rigid_skull_pnp
from v3.tests.eye_surface.synthetic import (
    DictSyntheticTracker,
    SyntheticFrameSpec,
    synthesize_frame,
)


def test_head_euler_roundtrip_and_v3_axis_signs() -> None:
    for yaw, pitch, roll in [
        (0.0, 0.0, 0.0),
        (11.5, -5.0, 3.5),
        (-9.0, 6.5, -4.2),
        (18.0, 12.0, -8.0),
    ]:
        r = head_rotation_from_euler_deg(yaw, pitch, roll)
        assert np.allclose(r.T @ r, np.eye(3), atol=1e-9)
        assert math.isclose(float(np.linalg.det(r)), 1.0, abs_tol=1e-9)
        y2, p2, r2 = euler_deg_from_head_rotation(r)
        assert math.isclose(y2, yaw, abs_tol=1e-6)
        assert math.isclose(p2, pitch, abs_tol=1e-6)
        assert math.isclose(r2, roll, abs_tol=1e-6)

    # Check V3 manifest sign conventions explicitly:
    # +yaw turns nose (+Z_h) toward camera-right (+X_c)
    nose_h = np.array([0.0, 0.0, 1.0])
    r_yaw_pos = head_rotation_from_euler_deg(15.0, 0.0, 0.0)
    assert (r_yaw_pos @ nose_h)[0] > 0.2

    # +pitch pitches chin down: nose (+Z_h) moves downward (+Y_c)
    r_pitch_pos = head_rotation_from_euler_deg(0.0, 15.0, 0.0)
    assert (r_pitch_pos @ nose_h)[1] > 0.2

    # +roll tilts top of head (+Y_h) clockwise in image (toward +X_c)
    top_h = np.array([0.0, 1.0, 0.0])
    r_roll_pos = head_rotation_from_euler_deg(0.0, 0.0, 15.0)
    assert (r_roll_pos @ top_h)[0] > 0.2


def test_listing_rotation_zero_torsion_and_gaze_roundtrip() -> None:
    for yaw, pitch in [(0.0, 0.0), (14.0, -8.0), (-22.0, 11.5), (5.0, 15.0)]:
        g = gaze_direction_head(yaw, pitch)
        assert math.isclose(float(np.linalg.norm(g)), 1.0, abs_tol=1e-9)
        y2, p2 = angles_from_gaze_direction_head(g)
        assert math.isclose(y2, yaw, abs_tol=1e-6)
        assert math.isclose(p2, pitch, abs_tol=1e-6)

        r_eye = listing_rotation_from_gaze(g)
        assert np.allclose(r_eye.T @ r_eye, np.eye(3), atol=1e-9)
        assert math.isclose(float(np.linalg.det(r_eye)), 1.0, abs_tol=1e-9)
        # Optical axis (0,0,1) maps exactly to g
        assert np.allclose(r_eye @ np.array([0.0, 0.0, 1.0]), g, atol=1e-9)
        # Zero ocular torsion: skew-symmetric part has zero Z component (r[0,1] == r[1,0])
        assert math.isclose(float(r_eye[0, 1]), float(r_eye[1, 0]), abs_tol=1e-9)


def test_binocular_fixation_target_roundtrip() -> None:
    c_l = np.array([-0.032, 0.021, 0.022])
    c_r = np.array([0.032, 0.021, 0.022])
    target = fixation_target_from_binocular_angles(8.0, -4.0, 3.0, c_l, c_r)
    y, p, v = gaze_angles_from_fixation_target(np.array(target), c_l, c_r)
    assert math.isclose(y, 8.0, abs_tol=0.15)
    assert math.isclose(p, -4.0, abs_tol=0.15)
    assert math.isclose(v, 3.0, abs_tol=0.15)

    ang = binocular_eye_angles(8.0, -4.0, 3.0)
    assert ang["image_left"] == (9.5, -4.0)
    assert ang["image_right"] == (6.5, -4.0)


def test_scale_invariant_pinhole_720p_vs_512_center_crop() -> None:
    intr_720 = CameraIntrinsics.from_image_size(1280, 720, focal_length_factor=1.6)
    intr_512 = CameraIntrinsics.from_image_size(512, 512, focal_length_factor=1.6)
    pt_cam = np.array([0.045, -0.022, 0.65])
    uv_720 = project_points_cam(pt_cam, intr_720.focal_px, intr_720.cx_px, intr_720.cy_px)
    uv_512 = project_points_cam(pt_cam, intr_512.focal_px, intr_512.cx_px, intr_512.cy_px)
    # Center-crop 1280x720 -> 720x720 (x0=280) and scale by 512/720
    uv_expected = np.array([(uv_720[0] - 280.0) * (512.0 / 720.0), uv_720[1] * (512.0 / 720.0)])
    assert np.allclose(uv_512, uv_expected, atol=1e-9)


def test_ray_sphere_and_corneal_dome_normals() -> None:
    intr = CameraIntrinsics.from_image_size(512, 512, focal_length_factor=1.6)
    center = np.array([-0.032, -0.020, 0.60])
    radius = 0.012
    # Ray straight through sphere center hits front apex at z = 0.60 - 0.012
    uv_c = project_points_cam(center, intr.focal_px, intr.cx_px, intr.cy_px)
    rays = pixel_rays_cam(
        np.array([uv_c[0], 0.0]),
        np.array([uv_c[1], 0.0]),
        intr.focal_px,
        intr.cx_px,
        intr.cy_px,
    )
    hit, pts, normals, _ = ray_sphere_intersect(rays, center, radius)
    assert bool(hit[0]) is True
    assert bool(hit[1]) is False
    assert math.isclose(float(np.linalg.norm(pts[0] - center)), radius, abs_tol=1e-9)
    assert normals[0, 2] < -0.95  # facing camera (-Z_c)

    # Corneal normal tilts steeper inside limbus and matches sphere outside limbus
    theta_iris = 0.51
    q_inside = np.array([[math.sin(0.25), 0.0, math.cos(0.25)]])
    q_outside = np.array([[math.sin(0.85), 0.0, math.cos(0.85)]])
    n_in = corneal_dome_normal_eye(q_inside, theta_iris, 12.0 / 7.8)
    n_out = corneal_dome_normal_eye(q_outside, theta_iris, 12.0 / 7.8)
    assert n_in[0, 0] > q_inside[0, 0] + 0.08
    assert np.allclose(n_out, q_outside, atol=1e-6)


def test_srgb_linear_roundtrip() -> None:
    vals = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    rt = linear_to_srgb(srgb_to_linear(vals))
    assert np.allclose(rt, vals, atol=1e-5)


def test_eyelid_aperture_spline_strict_zero_outside() -> None:
    s = np.linspace(100.0, 150.0, 9)
    arch = np.sin(np.pi * np.linspace(0.0, 1.0, 9))
    up = np.stack([s, 200.0 - 9.0 * arch], axis=1)
    lo = np.stack([s, 200.0 + 6.0 * arch], axis=1)
    spline = EyelidApertureSpline(up, lo)
    assert spline.valid and spline.confidence > 0.9
    assert math.isclose(spline.center_aperture_px, 15.0, abs_tol=0.2)

    uu, vv = np.meshgrid(np.arange(90, 160, dtype=np.float64), np.arange(180, 220, dtype=np.float64))
    ev = spline.evaluate_grid(uu, vv, inset_px=0.35, feather_px=1.0)
    assert np.all(ev.alpha[~ev.inside_mask] == 0.0)
    assert float(ev.alpha[20, 35]) > 0.99  # center of eye (u=125, v=200)


@pytest.mark.parametrize(
    "yaw,pitch,roll",
    [(0.0, 0.0, 0.0), (11.0, -5.5, 4.0), (-12.0, 6.5, -4.5)],
)
def test_rigid_skull_pnp_recovers_exact_pose(yaw: float, pitch: float, roll: float) -> None:
    spec = SyntheticFrameSpec(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll, depth_m=0.64)
    _, det, _ = synthesize_frame(spec)
    assert det.landmarks_2d is not None and det.mp_transform_4x4 is not None
    intr = CameraIntrinsics.from_image_size(512, 512, focal_length_factor=1.6)
    pose = solve_rigid_skull_pnp(
        det.landmarks_2d, intr, mp_transform_4x4=det.mp_transform_4x4
    )
    assert pose is not None
    assert math.isclose(pose.yaw_deg, yaw, abs_tol=0.15)
    assert math.isclose(pose.pitch_deg, pitch, abs_tol=0.15)
    assert math.isclose(pose.roll_deg, roll, abs_tol=0.15)
    assert pose.canthus_reproj_error_px < 0.25
    assert pose.mp_rotation_diff_deg is not None and pose.mp_rotation_diff_deg < 0.25

    r_mp = mediapipe_transform_to_r_cam_from_head(det.mp_transform_4x4)
    assert rotation_angle_deg(r_mp, R_CAM_FROM_HEAD_NEUTRAL @ (R_CAM_FROM_HEAD_NEUTRAL.T @ pose.r_cam_from_head)) < 0.25


@pytest.mark.parametrize(
    "bad_kwargs,expected_reason",
    [
        ({"face_count": 0}, "no_face_detected"),
        ({"face_count": 2}, "multiple_faces_detected"),
        ({"corrupt_nan": True}, "non_finite_landmarks"),
        ({"corrupt_canthus_order": True}, "invalid_canthus_horizontal_order"),
        ({"corrupt_mp_pose_deg": 28.0}, "mediapipe_pose_disagreement"),
        ({"yaw_deg": 55.0}, "head_yaw_out_of_bounds"),
    ],
)
def test_observe_frame_fails_closed_on_untrusted_geometry(
    bad_kwargs: dict[str, object], expected_reason: str
) -> None:
    spec = SyntheticFrameSpec(frame_tag=7, **bad_kwargs)  # type: ignore[arg-type]
    rgb, det, _ = synthesize_frame(spec)
    tracker = DictSyntheticTracker({7: det})
    intr = CameraIntrinsics.from_image_size(512, 512, focal_length_factor=1.6)
    obs = observe_frame(0, rgb, tracker, intr, config=CorrectionConfig())
    assert obs.geometry_trusted is False
    assert expected_reason in obs.trust_failure_reasons
