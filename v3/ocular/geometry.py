"""Head-local 3D eyeball kinematics, binocular fixation, small vergence, and 6D eye rotations.

All vectors live in the V3 head-local right-handed metric frame (meters):
  +X : subject's anatomical left / camera-right
  +Y : upward / superior
  +Z : forward toward camera / anterior

Gaze rotation convention (torsion-free Listing/Helmholtz form):
  R_eye = Ry(yaw_rad) @ Rx(pitch_rad)
  gaze_vec = R_eye @ [0, 0, 1]^T
           = [cos(pitch) * sin(yaw), -sin(pitch), cos(pitch) * cos(yaw)]
  - yaw_rad > 0   -> looking toward +X (subject's anatomical left / camera-right)
  - pitch_rad > 0 -> looking downward toward -Y (matching V3 pitch_positive = chin_down)
  - vergence_rad  = right_eye_yaw_rad - left_eye_yaw_rad >= 0 (positive = convergence)
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import HeadPoseV3, OcularContractError, OcularGeometryConfig


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def nearest_so3(matrix_3x3: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto the nearest proper rotation matrix in SO(3)."""
    mat = np.asarray(matrix_3x3, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(mat)):
        raise OcularContractError("Non-finite rotation matrix")
    u, _, vt = np.linalg.svd(mat)
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot


def head_pose_v3_from_mediapipe_matrix(mat_3x3: np.ndarray) -> HeadPoseV3:
    """Convert MediaPipe facial_transformation_matrix[:3, :3] to V3 signed Euler degrees.

    Matches ``v3.bench.gaussian_review.mediapipe_matrix_to_v3_euler``:
      - V3 yaw+   (subject-left / camera-right) = +euler_xyz[1]
      - V3 pitch+ (chin-down)                   = +euler_xyz[0]
      - V3 roll+  (clockwise in image)          = -euler_xyz[2]
    """
    rot = nearest_so3(mat_3x3)
    pitch_mp, yaw_mp, roll_mp = Rotation.from_matrix(rot).as_euler("xyz", degrees=True)
    return HeadPoseV3(
        yaw_deg=float(yaw_mp),
        pitch_deg=float(pitch_mp),
        roll_deg=float(-roll_mp),
    )


def head_rotation_matrix_from_v3_pose(pose: HeadPoseV3) -> np.ndarray:
    """Build head-to-camera SO(3) matrix from V3 signed Euler degrees.

    Inverse of ``head_pose_v3_from_mediapipe_matrix``. Maps head-local (+X left/cam-right,
    +Y up, +Z toward camera) vectors into camera-space (+X right, +Y up, +Z toward camera).
    """
    return Rotation.from_euler(
        "xyz",
        [pose.pitch_deg, pose.yaw_deg, -pose.roll_deg],
        degrees=True,
    ).as_matrix()


def gaze_angles_to_unit_vec(yaw_rad: float, pitch_rad: float) -> np.ndarray:
    """Map head-local (yaw_rad, pitch_rad) to unit 3D gaze direction vector."""
    cp = math.cos(pitch_rad)
    return np.array(
        [
            cp * math.sin(yaw_rad),
            -math.sin(pitch_rad),
            cp * math.cos(yaw_rad),
        ],
        dtype=np.float64,
    )


def unit_vec_to_gaze_angles(vec: np.ndarray) -> tuple[float, float]:
    """Invert a 3D head-local gaze vector to (yaw_rad, pitch_rad)."""
    v = np.asarray(vec, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(v))
    if norm < 1e-12 or not np.all(np.isfinite(v)):
        raise OcularContractError("Degenerate gaze vector")
    v = v / norm
    yaw = math.atan2(float(v[0]), float(v[2]))
    pitch = math.atan2(float(-v[1]), math.hypot(float(v[0]), float(v[2])))
    return yaw, pitch


def gaze_angles_to_rotation_matrix(yaw_rad: float, pitch_rad: float) -> np.ndarray:
    """Return torsion-free 3x3 eyeball rotation matrix R = Ry(yaw) @ Rx(pitch)."""
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    return np.array(
        [
            [cy, sy * sp, sy * cp],
            [0.0, cp, -sp],
            [-sy, cy * sp, cy * cp],
        ],
        dtype=np.float64,
    )


def rotation_matrix_to_6d(mat: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Flatten first two rows of a 3x3 rotation matrix (Zhou 6D matching ``v3.flex1.controls``)."""
    m = np.asarray(mat, dtype=np.float64).reshape(3, 3)
    return (
        float(m[0, 0]),
        float(m[0, 1]),
        float(m[0, 2]),
        float(m[1, 0]),
        float(m[1, 1]),
        float(m[1, 2]),
    )


def gaze_angles_to_rot_6d(
    yaw_rad: float, pitch_rad: float
) -> tuple[float, float, float, float, float, float]:
    """Return Zhou 6D rotation matching ``v3.flex1.controls`` for a head-local eyeball orientation."""
    return rotation_matrix_to_6d(gaze_angles_to_rotation_matrix(yaw_rad, pitch_rad))


def eye_centers_head_m(cfg: OcularGeometryConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return (left_eye_center_m, right_eye_center_m) in head-local coordinates."""
    half_ipd = 0.5 * cfg.ipd_m
    left_center = np.array([+half_ipd, 0.0, 0.0], dtype=np.float64)
    right_center = np.array([-half_ipd, 0.0, 0.0], dtype=np.float64)
    return left_center, right_center


def vergence_to_distance_m(vergence_rad: float, cfg: OcularGeometryConfig) -> float:
    """Convert binocular vergence angle (radians) to cyclopean fixation distance (meters)."""
    v = clamp(vergence_rad, cfg.min_vergence_rad, cfg.max_vergence_rad)
    return (0.5 * cfg.ipd_m) / math.tan(0.5 * v)


def distance_to_vergence_rad(distance_m: float, cfg: OcularGeometryConfig) -> float:
    """Convert cyclopean fixation distance (meters) to bounded positive vergence (radians)."""
    d = max(0.15, float(distance_m))
    raw = 2.0 * math.atan((0.5 * cfg.ipd_m) / d)
    return clamp(raw, cfg.min_vergence_rad, cfg.max_vergence_rad)


@dataclass(frozen=True)
class BinocularSolution:
    """Exact geometrically consistent binocular eye solution for a shared 3D fixation point."""

    version_yaw_rad: float
    version_pitch_rad: float
    vergence_rad: float
    fixation_distance_m: float
    fixation_point_head_m: tuple[float, float, float]
    left_yaw_rad: float
    left_pitch_rad: float
    right_yaw_rad: float
    right_pitch_rad: float
    left_gaze_vec: tuple[float, float, float]
    right_gaze_vec: tuple[float, float, float]
    left_eye_rot_6d: tuple[float, float, float, float, float, float]
    right_eye_rot_6d: tuple[float, float, float, float, float, float]


def solve_binocular_from_version_vergence(
    version_yaw_rad: float,
    version_pitch_rad: float,
    vergence_rad: float,
    cfg: OcularGeometryConfig,
) -> BinocularSolution:
    """Construct exact per-eye rays, angles, 6D rotations, and shared 3D fixation target.

    Every emitted left and right visual ray intersects cleanly at ``fixation_point_head_m``.
    """
    vy = clamp(version_yaw_rad, -cfg.max_gaze_yaw_rad, cfg.max_gaze_yaw_rad)
    vp = clamp(version_pitch_rad, -cfg.max_gaze_pitch_rad, cfg.max_gaze_pitch_rad)
    vg = clamp(vergence_rad, cfg.min_vergence_rad, cfg.max_vergence_rad)

    dist_m = vergence_to_distance_m(vg, cfg)
    cyc_vec = gaze_angles_to_unit_vec(vy, vp)
    fix_pt = dist_m * cyc_vec

    left_center, right_center = eye_centers_head_m(cfg)
    v_left = fix_pt - left_center
    v_right = fix_pt - right_center
    u_left = v_left / float(np.linalg.norm(v_left))
    u_right = v_right / float(np.linalg.norm(v_right))

    l_yaw, l_pitch = unit_vec_to_gaze_angles(u_left)
    r_yaw, r_pitch = unit_vec_to_gaze_angles(u_right)
    # Recompute exact realized vergence from the 3D intersection (matches vg closely at small yaw)
    realized_vg = max(0.0, r_yaw - l_yaw)

    return BinocularSolution(
        version_yaw_rad=vy,
        version_pitch_rad=vp,
        vergence_rad=realized_vg,
        fixation_distance_m=dist_m,
        fixation_point_head_m=(float(fix_pt[0]), float(fix_pt[1]), float(fix_pt[2])),
        left_yaw_rad=l_yaw,
        left_pitch_rad=l_pitch,
        right_yaw_rad=r_yaw,
        right_pitch_rad=r_pitch,
        left_gaze_vec=(float(u_left[0]), float(u_left[1]), float(u_left[2])),
        right_gaze_vec=(float(u_right[0]), float(u_right[1]), float(u_right[2])),
        left_eye_rot_6d=gaze_angles_to_rot_6d(l_yaw, l_pitch),
        right_eye_rot_6d=gaze_angles_to_rot_6d(r_yaw, r_pitch),
    )


def solve_binocular_from_fixation_point(
    fixation_point_head_m: tuple[float, float, float],
    cfg: OcularGeometryConfig,
) -> BinocularSolution:
    """Convert an explicit 3D head-local fixation point (meters) into bounded binocular controls."""
    pt = np.asarray(fixation_point_head_m, dtype=np.float64).reshape(3)
    if pt[2] <= 0.05:
        raise OcularContractError(f"Fixation point must lie in front of head (z > 0.05), got {pt[2]}")
    dist = float(np.linalg.norm(pt))
    vy, vp = unit_vec_to_gaze_angles(pt)
    vg = distance_to_vergence_rad(dist, cfg)
    return solve_binocular_from_version_vergence(vy, vp, vg, cfg)


def eyeball_origin_head_m(
    cfg: OcularGeometryConfig,
    *,
    eye_side: str | None = None,
    origin_offset_head_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Return 3D head-local eyeball rotation center relative to the eye's canthus midpoint (m).

    Because the medial canthus (caruncle) sits medially and slightly inferiorly relative to the
    eyeball center, symmetric anatomical lateral offset ``cfg.eyeball_x_offset_m`` applies with
    sign ``+1`` on the subject's anatomical left eye (``+X``) and ``-1`` on the subject's
    anatomical right eye (``-X``). Optional ``origin_offset_head_m`` adds per-eye calibrated
    head-local offsets ``(dx_m, dy_m, dz_m)`` that rotate rigidly with 3D head pose.
    """
    if eye_side is None:
        x_side = 0.0
    elif eye_side == "left":
        x_side = +cfg.eyeball_x_offset_m
    elif eye_side == "right":
        x_side = -cfg.eyeball_x_offset_m
    else:
        raise OcularContractError(
            f"eye_side must be 'left', 'right', or None, got {eye_side!r}"
        )
    if len(origin_offset_head_m) != 3:
        raise OcularContractError(
            f"origin_offset_head_m must be a 3-tuple, got length {len(origin_offset_head_m)}"
        )
    ox, oy, oz = (float(v) for v in origin_offset_head_m)
    if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(oz)):
        raise OcularContractError("origin_offset_head_m must contain finite values")
    return np.array(
        [
            x_side + ox,
            cfg.eyeball_y_offset_m + oy,
            -cfg.eyeball_setback_m + oz,
        ],
        dtype=np.float64,
    )


def invert_head_local_gaze_from_camera_offset(
    dx_cam_m: float,
    dy_cam_m: float,
    head_rot_h2c: np.ndarray,
    cfg: OcularGeometryConfig,
    *,
    eye_side: str | None = None,
    origin_offset_head_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[float, float, float]:
    """Closed-form inversion from 2D camera-plane iris offset (meters) to head-local gaze angles.

    Model: in head-local coordinates relative to the eye's canthus midpoint, the eyeball
    rotation center sits at ``O_ball = eyeball_origin_head_m(cfg, eye_side=...,
    origin_offset_head_m=...)`` and the corneal/pupil center sits at
    ``P_pupil = O_ball + R_ball * g_head`` with ``||g_head|| = 1``.
    Given camera-plane projection ``(dx_cam_m, dy_cam_m) = (r0 . P_pupil, r1 . P_pupil)``
    where ``r0, r1, r2`` are the orthonormal rows of ``head_rot_h2c``:
        a = (dx_cam_m - r0 . O_ball) / R_ball
        b = (dy_cam_m - r1 . O_ball) / R_ball
        c = sqrt(max(0, 1 - a^2 - b^2))
        g_head = a * r0 + b * r1 + c * r2

    Returns:
        ``(yaw_rad, pitch_rad, plausibility_score)`` where ``plausibility_score`` in ``[0, 1]``
        drops when the measured iris displacement exceeds physiological eyeball limits.
    """
    rot = nearest_so3(head_rot_h2c)
    o_ball = eyeball_origin_head_m(
        cfg, eye_side=eye_side, origin_offset_head_m=origin_offset_head_m
    )
    r0, r1, r2 = rot[0], rot[1], rot[2]
    a_raw = (float(dx_cam_m) - float(np.dot(r0, o_ball))) / cfg.eyeball_radius_m
    b_raw = (float(dy_cam_m) - float(np.dot(r1, o_ball))) / cfg.eyeball_radius_m

    rho = math.hypot(a_raw, b_raw)
    max_phys_rho = math.sin(math.radians(48.0))
    clamp_rho = 0.96
    if rho > clamp_rho:
        scale = clamp_rho / rho
        a, b = a_raw * scale, b_raw * scale
    else:
        a, b = a_raw, b_raw

    c = math.sqrt(max(0.0, 1.0 - a * a - b * b))
    g_head = a * r0 + b * r1 + c * r2
    yaw_rad, pitch_rad = unit_vec_to_gaze_angles(g_head)

    # Plausibility falls smoothly past physical gaze range or if head-local ray points behind eye
    if g_head[2] <= 0.15:
        plausibility = 0.0
    elif rho <= max_phys_rho:
        plausibility = 1.0
    else:
        excess = (rho - max_phys_rho) / max(1e-6, 1.15 - max_phys_rho)
        plausibility = clamp(1.0 - excess, 0.0, 1.0)

    return yaw_rad, pitch_rad, plausibility


def forward_project_iris_offset_cam_m(
    yaw_rad: float,
    pitch_rad: float,
    head_rot_h2c: np.ndarray,
    cfg: OcularGeometryConfig,
    *,
    eye_side: str | None = None,
    origin_offset_head_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[float, float]:
    """Forward projection counterpart of ``invert_head_local_gaze_from_camera_offset`` (for tests)."""
    rot = nearest_so3(head_rot_h2c)
    o_ball = eyeball_origin_head_m(
        cfg, eye_side=eye_side, origin_offset_head_m=origin_offset_head_m
    )
    g_head = gaze_angles_to_unit_vec(yaw_rad, pitch_rad)
    p_pupil_head = o_ball + cfg.eyeball_radius_m * g_head
    p_cam = rot @ p_pupil_head
    return float(p_cam[0]), float(p_cam[1])
