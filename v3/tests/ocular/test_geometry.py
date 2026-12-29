"""Synthetic CPU unit tests for head-local 3D eyeball kinematics, vergence, and sign conventions."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from v3.ocular.contracts import HeadPoseV3, OcularContractError, OcularGeometryConfig
from v3.ocular.geometry import (
    distance_to_vergence_rad,
    eye_centers_head_m,
    eyeball_origin_head_m,
    forward_project_iris_offset_cam_m,
    gaze_angles_to_rot_6d,
    gaze_angles_to_rotation_matrix,
    gaze_angles_to_unit_vec,
    head_pose_v3_from_mediapipe_matrix,
    head_rotation_matrix_from_v3_pose,
    invert_head_local_gaze_from_camera_offset,
    solve_binocular_from_fixation_point,
    solve_binocular_from_version_vergence,
    unit_vec_to_gaze_angles,
    vergence_to_distance_m,
)


def test_head_pose_v3_euler_sign_conventions_match_v3() -> None:
    # V3: yaw+ = subject-left/cam-right (+mp y), pitch+ = chin-down (+mp x), roll+ = CW (-mp z)
    pose = HeadPoseV3(yaw_deg=11.5, pitch_deg=6.2, roll_deg=-4.3)
    mat = head_rotation_matrix_from_v3_pose(pose)
    recovered = head_pose_v3_from_mediapipe_matrix(mat)
    assert recovered.yaw_deg == pytest.approx(pose.yaw_deg, abs=1e-6)
    assert recovered.pitch_deg == pytest.approx(pose.pitch_deg, abs=1e-6)
    assert recovered.roll_deg == pytest.approx(pose.roll_deg, abs=1e-6)

    # Pure +yaw turns nose (+Z) toward +X (camera-right / subject-left)
    r_yaw = head_rotation_matrix_from_v3_pose(HeadPoseV3(yaw_deg=10.0, pitch_deg=0.0, roll_deg=0.0))
    nose_yaw = r_yaw @ np.array([0.0, 0.0, 1.0])
    assert nose_yaw[0] > 0.15
    assert abs(nose_yaw[1]) < 1e-6

    # Pure +pitch tilts nose (+Z) downward toward -Y (chin-down)
    r_pitch = head_rotation_matrix_from_v3_pose(HeadPoseV3(yaw_deg=0.0, pitch_deg=7.0, roll_deg=0.0))
    nose_pitch = r_pitch @ np.array([0.0, 0.0, 1.0])
    assert nose_pitch[1] < -0.10

    # Pure +roll tilts crown (+Y) clockwise toward +X
    r_roll = head_rotation_matrix_from_v3_pose(HeadPoseV3(yaw_deg=0.0, pitch_deg=0.0, roll_deg=5.0))
    crown_roll = r_roll @ np.array([0.0, 1.0, 0.0])
    assert crown_roll[0] > 0.05


def test_gaze_angles_unit_vec_and_6d_rotation_roundtrip() -> None:
    for yaw_deg in (-22.0, -5.0, 0.0, 8.5, 24.0):
        for pitch_deg in (-16.0, 0.0, 12.0):
            y_rad = math.radians(yaw_deg)
            p_rad = math.radians(pitch_deg)
            vec = gaze_angles_to_unit_vec(y_rad, p_rad)
            assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-9)
            # Sign checks: yaw+ -> +X, pitch+ -> -Y, forward -> +Z
            if yaw_deg > 0:
                assert vec[0] > 0.0
            if pitch_deg > 0:
                assert vec[1] < 0.0
            assert vec[2] > 0.0

            ry, rp = unit_vec_to_gaze_angles(vec)
            assert ry == pytest.approx(y_rad, abs=1e-9)
            assert rp == pytest.approx(p_rad, abs=1e-9)

            rot = gaze_angles_to_rotation_matrix(y_rad, p_rad)
            np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-9)
            assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-9)
            np.testing.assert_allclose(rot @ np.array([0.0, 0.0, 1.0]), vec, atol=1e-9)

            d6 = gaze_angles_to_rot_6d(y_rad, p_rad)
            assert len(d6) == 6
            # Reconstruct SO(3) from Zhou 6D (first two rows)
            b1 = np.array(d6[:3])
            b2 = np.array(d6[3:])
            b3 = np.cross(b1, b2)
            recon = np.stack([b1, b2, b3], axis=0)
            np.testing.assert_allclose(recon, rot, atol=1e-9)


@pytest.mark.parametrize(
    ("head_yaw", "head_pitch", "head_roll"),
    [
        (0.0, 0.0, 0.0),
        (12.0, 0.0, 0.0),
        (-12.0, 6.5, 4.5),
        (9.0, -6.0, -5.0),
    ],
)
@pytest.mark.parametrize(
    ("gaze_yaw_deg", "gaze_pitch_deg"),
    [
        (0.0, 0.0),
        (14.0, -8.0),
        (-16.0, 10.0),
        (6.0, 5.0),
    ],
)
def test_closed_form_head_local_gaze_inversion_exact_under_3d_head_rotation(
    head_yaw: float,
    head_pitch: float,
    head_roll: float,
    gaze_yaw_deg: float,
    gaze_pitch_deg: float,
) -> None:
    cfg = OcularGeometryConfig()
    pose = HeadPoseV3(yaw_deg=head_yaw, pitch_deg=head_pitch, roll_deg=head_roll)
    head_rot = head_rotation_matrix_from_v3_pose(pose)
    gt_y = math.radians(gaze_yaw_deg)
    gt_p = math.radians(gaze_pitch_deg)

    dx_m, dy_m = forward_project_iris_offset_cam_m(gt_y, gt_p, head_rot, cfg)
    rec_y, rec_p, plaus = invert_head_local_gaze_from_camera_offset(dx_m, dy_m, head_rot, cfg)

    assert plaus == pytest.approx(1.0, abs=1e-6)
    assert rec_y == pytest.approx(gt_y, abs=1e-6)
    assert rec_p == pytest.approx(gt_p, abs=1e-6)


def test_binocular_shared_fixation_and_small_vergence_geometry() -> None:
    cfg = OcularGeometryConfig(ipd_m=0.064)
    left_c, right_c = eye_centers_head_m(cfg)
    assert left_c[0] == pytest.approx(+0.032)
    assert right_c[0] == pytest.approx(-0.032)

    vg_in = distance_to_vergence_rad(0.80, cfg)
    assert vergence_to_distance_m(vg_in, cfg) == pytest.approx(0.80, rel=1e-6)
    assert math.radians(4.0) < vg_in < math.radians(5.0)

    sol = solve_binocular_from_version_vergence(
        version_yaw_rad=math.radians(8.0),
        version_pitch_rad=math.radians(4.0),
        vergence_rad=vg_in,
        cfg=cfg,
    )
    # Left (+X) and right (-X) rays must intersect at the exact shared 3D fixation point
    fix = np.array(sol.fixation_point_head_m)
    u_l = np.array(sol.left_gaze_vec)
    u_r = np.array(sol.right_gaze_vec)
    dist_l = float(np.linalg.norm(fix - left_c))
    dist_r = float(np.linalg.norm(fix - right_c))
    np.testing.assert_allclose(left_c + dist_l * u_l, fix, atol=1e-9)
    np.testing.assert_allclose(right_c + dist_r * u_r, fix, atol=1e-9)

    # Positive convergence: right eye turns more +X than left eye
    assert sol.vergence_rad > 0.0
    assert sol.right_yaw_rad > sol.left_yaw_rad
    assert cfg.min_vergence_rad * 0.9 <= sol.vergence_rad <= cfg.max_vergence_rad * 1.05

    # Round-trip from explicit 3D fixation point
    sol2 = solve_binocular_from_fixation_point(sol.fixation_point_head_m, cfg)
    assert sol2.version_yaw_rad == pytest.approx(sol.version_yaw_rad, abs=1e-6)
    assert sol2.version_pitch_rad == pytest.approx(sol.version_pitch_rad, abs=1e-6)
    assert sol2.fixation_distance_m == pytest.approx(sol.fixation_distance_m, rel=1e-5)


def test_geometry_rejects_wall_eyed_and_behind_head_fixation() -> None:
    cfg = OcularGeometryConfig()
    sol = solve_binocular_from_version_vergence(0.0, 0.0, -0.25, cfg)
    assert sol.vergence_rad >= cfg.min_vergence_rad * 0.99
    with pytest.raises(OcularContractError):
        solve_binocular_from_fixation_point((0.0, 0.0, -0.5), cfg)
    # Non-finite matrix rejected
    bad = np.full((3, 3), np.nan)
    with pytest.raises(OcularContractError):
        head_pose_v3_from_mediapipe_matrix(bad)
    # Check scipy rotation compatibility sanity
    m_z = Rotation.from_euler("xyz", [0.0, 0.0, -5.0], degrees=True).as_matrix()
    assert head_pose_v3_from_mediapipe_matrix(m_z).roll_deg == pytest.approx(5.0, abs=1e-6)


@pytest.mark.parametrize("eye_side", ["left", "right"])
@pytest.mark.parametrize(
    ("head_yaw", "head_pitch", "head_roll"),
    [
        (0.0, 0.0, 0.0),
        (-7.5, 5.5, 2.5),
        (11.0, -4.0, -4.5),
    ],
)
def test_anatomical_eyeball_origin_offsets_roundtrip_under_3d_head_rotation(
    eye_side: str,
    head_yaw: float,
    head_pitch: float,
    head_roll: float,
) -> None:
    cfg = OcularGeometryConfig(
        eyeball_x_offset_m=0.0018,
        eyeball_y_offset_m=0.0021,
        eyeball_setback_m=0.0040,
    )
    o_left = eyeball_origin_head_m(cfg, eye_side="left")
    o_right = eyeball_origin_head_m(cfg, eye_side="right")
    assert o_left[0] == pytest.approx(+0.0018)
    assert o_right[0] == pytest.approx(-0.0018)
    assert o_left[1] == pytest.approx(+0.0021)
    assert o_right[1] == pytest.approx(+0.0021)
    assert o_left[2] == pytest.approx(-0.0040)

    extra = (0.0004, -0.0003, 0.0) if eye_side == "left" else (-0.0004, 0.0003, 0.0)
    pose = HeadPoseV3(yaw_deg=head_yaw, pitch_deg=head_pitch, roll_deg=head_roll)
    rot = head_rotation_matrix_from_v3_pose(pose)
    gt_y = math.radians(7.5 if eye_side == "left" else 11.5)
    gt_p = math.radians(-6.0)

    dx_m, dy_m = forward_project_iris_offset_cam_m(
        gt_y, gt_p, rot, cfg, eye_side=eye_side, origin_offset_head_m=extra
    )
    rec_y, rec_p, plaus = invert_head_local_gaze_from_camera_offset(
        dx_m, dy_m, rot, cfg, eye_side=eye_side, origin_offset_head_m=extra
    )
    assert plaus == pytest.approx(1.0, abs=1e-6)
    assert rec_y == pytest.approx(gt_y, abs=1e-6)
    assert rec_p == pytest.approx(gt_p, abs=1e-6)

    with pytest.raises(OcularContractError):
        eyeball_origin_head_m(cfg, eye_side="center")
