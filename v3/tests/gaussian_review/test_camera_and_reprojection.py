"""Offline CPU tests for camera conventions, yaw sign checks, and calibrated 3D anchor reprojection."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from v3.bench.gaussian_review import (
    CameraIntrinsics,
    backproject_pixel_to_head,
    compose_head_to_camera,
    compute_calibrated_anchor_reprojection,
    convert_camera_points_to_opencv,
    evaluate_yaw_convention,
    mediapipe_matrix_to_v3_euler,
    project_points_3d,
)


def _rot_y_deg(deg: float) -> np.ndarray:
    return Rotation.from_euler("y", deg, degrees=True).as_matrix()


def _fake_cell(yaw_deg: float, nose_dx: float, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> dict:
    return {
        "detected": True,
        "pose": {
            "mp_yaw_deg": yaw_deg,
            "mp_pitch_deg": pitch_deg,
            "mp_roll_deg": roll_deg,
            "nose_dx_norm": nose_dx,
        },
    }


def test_mediapipe_matrix_to_v3_euler_sign_conventions() -> None:
    # V3 convention: yaw+ = subject left -> camera right (+mp y), pitch+ = chin down (+mp x), roll+ = CW (-mp z)
    m_yaw = Rotation.from_euler("xyz", [0.0, 10.0, 0.0], degrees=True).as_matrix()
    yaw, pitch, roll = mediapipe_matrix_to_v3_euler(m_yaw)
    assert yaw == pytest.approx(10.0, abs=1e-6)
    assert pitch == pytest.approx(0.0, abs=1e-6)
    assert roll == pytest.approx(0.0, abs=1e-6)

    m_pitch = Rotation.from_euler("xyz", [6.5, 0.0, 0.0], degrees=True).as_matrix()
    yaw, pitch, roll = mediapipe_matrix_to_v3_euler(m_pitch)
    assert pitch == pytest.approx(6.5, abs=1e-6)

    m_roll = Rotation.from_euler("xyz", [0.0, 0.0, -5.0], degrees=True).as_matrix()
    yaw, pitch, roll = mediapipe_matrix_to_v3_euler(m_roll)
    assert roll == pytest.approx(5.0, abs=1e-6)


@pytest.mark.parametrize("convention", ["opencv", "opengl"])
def test_camera_project_and_backproject_roundtrip_both_conventions(convention: str) -> None:
    intr = CameraIntrinsics(fx=920.0, fy=920.0, cx=256.0, cy=256.0, convention=convention)
    pts_head = np.array(
        [
            [-0.03, 0.02, 0.06],
            [0.03, 0.02, 0.06],
            [0.0, 0.0, 0.09],
            [0.0, -0.06, 0.05],
        ],
        dtype=np.float64,
    )
    r_h2c = _rot_y_deg(11.0)
    t_h2c = np.array([0.01, -0.01, 0.85 if convention == "opencv" else -0.85], dtype=np.float64)

    uv, z_cv = project_points_3d(pts_head, r_h2c, t_h2c, intr)
    assert uv.shape == (4, 2)
    assert np.all(z_cv > 0.5)
    recovered = backproject_pixel_to_head(uv, z_cv, r_h2c, t_h2c, intr)
    assert np.allclose(recovered, pts_head, atol=1e-6)


def test_camera_rejects_unknown_convention_and_behind_camera_points() -> None:
    with pytest.raises(ValueError, match="Unsupported camera convention"):
        CameraIntrinsics(fx=500.0, fy=500.0, cx=256.0, cy=256.0, convention="blender_magic")
    with pytest.raises(ValueError, match="Unsupported camera convention"):
        convert_camera_points_to_opencv(np.zeros((1, 3)), "invalid")
    with pytest.raises(ValueError, match="positive"):
        CameraIntrinsics(fx=0.0, fy=500.0, cx=256.0, cy=256.0)

    intr = CameraIntrinsics(fx=800.0, fy=800.0, cx=256.0, cy=256.0, convention="opencv")
    with pytest.raises(ValueError, match="behind camera"):
        project_points_3d(
            np.array([[0.0, 0.0, 0.0]]),
            np.eye(3),
            np.array([0.0, 0.0, -0.5]),
            intr,
        )


def test_yaw_convention_detects_ok_inverted_flat_nonmonotonic_and_conflict() -> None:
    # 1. Valid positive yaw = subject left toward camera right
    ok_row = {
        -12: _fake_cell(-9.0, -0.095),
        -6: _fake_cell(-4.5, -0.048),
        0: _fake_cell(0.0, 0.000),
        6: _fake_cell(4.6, 0.046),
        12: _fake_cell(9.1, 0.092),
    }
    res_ok = evaluate_yaw_convention(ok_row)
    assert res_ok["status"] == "ok"
    assert res_ok["yaw_sign_matches_convention"] is True
    assert res_ok["yaw_sign_inverted"] is False
    assert res_ok["yaw_gain_slope"] > 0.7

    # 2. Inverted yaw sign
    inv_row = {k: _fake_cell(-v["pose"]["mp_yaw_deg"], -v["pose"]["nose_dx_norm"]) for k, v in ok_row.items()}
    res_inv = evaluate_yaw_convention(inv_row)
    assert res_inv["status"] == "inverted"
    assert res_inv["yaw_sign_matches_convention"] is False
    assert res_inv["yaw_sign_inverted"] is True

    # 3. Frozen / flat yaw
    flat_row = {y: _fake_cell(0.2, 0.001) for y in (-12, -6, 0, 6, 12)}
    res_flat = evaluate_yaw_convention(flat_row)
    assert res_flat["status"] == "insufficient_span"
    assert res_flat["yaw_sign_matches_convention"] is False

    # 4. Non-monotonic glitch in middle
    nonmono_row = {
        -12: _fake_cell(-9.0, -0.09),
        -6: _fake_cell(3.0, 0.03),
        0: _fake_cell(-1.0, -0.01),
        6: _fake_cell(5.0, 0.05),
        12: _fake_cell(9.0, 0.09),
    }
    res_nm = evaluate_yaw_convention(nonmono_row)
    assert res_nm["status"] == "non_monotonic"
    assert res_nm["yaw_sign_matches_convention"] is False

    # 5. Pose matrix vs landmark nose_dx sign conflict
    conflict_row = {
        -12: _fake_cell(-9.0, +0.09),
        -6: _fake_cell(-4.5, +0.045),
        0: _fake_cell(0.0, 0.0),
        6: _fake_cell(4.5, -0.045),
        12: _fake_cell(9.0, -0.09),
    }
    res_cf = evaluate_yaw_convention(conflict_row)
    assert res_cf["status"] == "pose_landmark_sign_conflict"
    assert res_cf["yaw_sign_matches_convention"] is False

    # 6. Insufficient detections
    res_short = evaluate_yaw_convention({0: _fake_cell(0.0, 0.0), 12: _fake_cell(9.0, 0.09)})
    assert res_short["status"] == "insufficient_valid_cells"


@pytest.mark.parametrize("mode", ["rotating_head_opencv", "inverse_camera_opengl"])
def test_calibrated_reprojection_zero_slip_on_pure_rigid_perspective_turn(mode: str) -> None:
    """Verify pure 3D rigid turn has nonzero 2D perspective foreshortening but ~0 px measured slip."""
    convention = "opencv" if mode == "rotating_head_opencv" else "opengl"
    intr = CameraIntrinsics(fx=1050.0, fy=1050.0, cx=256.0, cy=256.0, convention=convention)

    # Canonical 3D head-space anchors in meters (origin at head center, +Z toward front in OpenGL / -Z in OpenCV)
    # Use consistent right-handed head coordinates (+X right, +Y down, +Z back in OpenCV; we place head at z=+0.75m).
    anchors_3d = {
        "left_eye_outer": [-0.045, -0.015, -0.065],
        "right_eye_outer": [0.045, -0.015, -0.065],
        "nose_tip": [0.0, 0.010, -0.105],
        "mouth_left": [-0.026, 0.042, -0.075],
        "mouth_right": [0.026, 0.042, -0.075],
        "chin": [0.0, 0.088, -0.070],
    }
    anchor_names = sorted(anchors_3d.keys())
    pts_3d = np.array([anchors_3d[n] for n in anchor_names], dtype=np.float64)

    yaws = np.linspace(-15.0, 15.0, 13)
    observed: dict[int, dict[str, list[float]]] = {}
    eye_spans: dict[int, float] = {}
    gt_frames: list[dict] = []
    apparent_widths: list[float] = []

    for fid, yaw in enumerate(yaws):
        if mode == "rotating_head_opencv":
            r_h2c = _rot_y_deg(float(yaw))
            t_h2c = np.array([0.0, 0.0, 0.75], dtype=np.float64)
            frame_spec = {
                "frame_id": fid,
                "yaw_deg": float(yaw),
                "R_head_to_cam": r_h2c.tolist(),
                "t_head_to_cam": t_h2c.tolist(),
            }
        else:
            # Fixed head at world origin, inverse camera orbit around head center in OpenGL (+Y up, -Z forward)
            # Head points use +Y down in OpenCV so flip Y/Z for OpenGL head coords -> R_h2w = diag(1,-1,-1)
            r_h2w = np.diag([1.0, -1.0, -1.0])
            t_h2w = np.zeros(3)
            # Moving camera in opposite direction around Y gives identical relative projection
            r_w2c = _rot_y_deg(-float(yaw))
            t_w2c = np.array([0.0, 0.0, -0.75], dtype=np.float64)
            r_h2c, t_h2c = compose_head_to_camera(r_h2w, t_h2w, r_w2c, t_w2c)
            frame_spec = {
                "frame_id": fid,
                "yaw_deg": float(yaw),
                "R_head_to_world": r_h2w.tolist(),
                "t_head_to_world": t_h2w.tolist(),
                "R_world_to_cam": r_w2c.tolist(),
                "t_world_to_cam": t_w2c.tolist(),
            }
        gt_frames.append(frame_spec)
        uv, _ = project_points_3d(pts_3d, r_h2c, t_h2c, intr)
        obs_f = {name: [float(uv[i, 0]), float(uv[i, 1])] for i, name in enumerate(anchor_names)}
        observed[fid] = obs_f
        span = float(np.linalg.norm(np.array(obs_f["left_eye_outer"]) - np.array(obs_f["right_eye_outer"])))
        eye_spans[fid] = span
        mw = float(np.linalg.norm(np.array(obs_f["mouth_left"]) - np.array(obs_f["mouth_right"])))
        apparent_widths.append(mw)

    # Pure perspective foreshortening clearly shrinks apparent 2D mouth width at ±15 deg
    assert apparent_widths[6] - min(apparent_widths[0], apparent_widths[-1]) > 1.5

    gt = {
        "intrinsics": {
            "fx": intr.fx,
            "fy": intr.fy,
            "cx": intr.cx,
            "cy": intr.cy,
            "width": intr.width,
            "height": intr.height,
            "convention": intr.convention,
        },
        "anchors_3d_head": anchors_3d,
        "frames": gt_frames,
    }
    res = compute_calibrated_anchor_reprojection(observed, eye_spans, gt)
    assert res["available"] is True
    assert res["camera_convention"] == convention
    assert res["evaluated_frames"] == len(yaws)
    # Zero slip under exact rigid perspective motion!
    assert res["aggregate"]["lip_corners_measured_slip_px"]["max"] < 1e-4
    assert res["aggregate"]["all_anchors_measured_slip_px"]["max"] < 1e-4


def test_calibrated_reprojection_detects_injected_nonrigid_lip_slip() -> None:
    """Verify non-rigid lip sliding during a turn is quantitatively measured in measured_slip_px."""
    intr = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=256.0, cy=256.0, convention="opencv")
    anchors_3d = {
        "left_eye_outer": [-0.045, -0.015, -0.065],
        "right_eye_outer": [0.045, -0.015, -0.065],
        "nose_tip": [0.0, 0.010, -0.105],
        "mouth_left": [-0.026, 0.042, -0.075],
        "mouth_right": [0.026, 0.042, -0.075],
        "chin": [0.0, 0.088, -0.070],
    }
    anchor_names = sorted(anchors_3d.keys())
    pts_3d = np.array([anchors_3d[n] for n in anchor_names], dtype=np.float64)

    yaws = [-12.0, -6.0, 0.0, 6.0, 12.0]
    observed: dict[int, dict[str, list[float]]] = {}
    eye_spans: dict[int, float] = {}
    gt_frames: list[dict] = []

    for fid, yaw in enumerate(yaws):
        r_h2c = _rot_y_deg(yaw)
        t_h2c = np.array([0.0, 0.0, 0.75], dtype=np.float64)
        gt_frames.append(
            {
                "frame_id": fid,
                "yaw_deg": yaw,
                "R_head_to_cam": r_h2c.tolist(),
                "t_head_to_cam": t_h2c.tolist(),
            }
        )
        uv, _ = project_points_3d(pts_3d, r_h2c, t_h2c, intr)
        obs_f = {name: [float(uv[i, 0]), float(uv[i, 1])] for i, name in enumerate(anchor_names)}
        # Inject 5.0 px non-rigid lip slip at ±12 deg yaw, while eyes/nose remain rigid
        slip_x = 5.0 * (yaw / 12.0)
        obs_f["mouth_left"][0] += slip_x
        obs_f["mouth_right"][0] += slip_x
        observed[fid] = obs_f
        eye_spans[fid] = float(
            np.linalg.norm(np.array(obs_f["left_eye_outer"]) - np.array(obs_f["right_eye_outer"]))
        )

    gt = {
        "intrinsics": {"fx": 1000.0, "fy": 1000.0, "cx": 256.0, "cy": 256.0, "convention": "opencv"},
        "anchors_3d_head": anchors_3d,
        "frames": gt_frames,
    }
    res = compute_calibrated_anchor_reprojection(observed, eye_spans, gt)
    assert res["available"] is True
    assert res["per_anchor"]["nose_tip"]["measured_slip_px"]["max"] < 1e-4
    assert res["per_anchor"]["mouth_left"]["measured_slip_px"]["max"] == pytest.approx(5.0, abs=0.05)
    assert res["per_anchor"]["mouth_right"]["measured_slip_px"]["max"] == pytest.approx(5.0, abs=0.05)
    assert res["aggregate"]["lip_corners_measured_slip_px"]["max"] == pytest.approx(5.0, abs=0.05)
    assert math.isfinite(res["aggregate"]["lip_corners_measured_slip_pct_eye_span"]["max"])
