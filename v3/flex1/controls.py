"""Exact 135-D FLEX-1 control basis, 6D rotations, and single-application camera/pose contracts.

Control layout verified against pinned tobias-kirschstein/flexavatar@6e009870cad61150163da30b7ee4fedca316d773:
  - models/FLEX-1/model_config.json: head_transformer.d_expression_codes = 135
  - models/FLEX-1/dataset_config.json: expression_code_config =
      {expression_code_type: 'flame', use_eyes: true, use_eyelids: true,
       use_jaw: true, use_neck: true, use_head_pose: true}
  - src/flexavatar/config/expression_config.py:
      [0:100]   exp       (100 FLAME expression PCA coefficients)
      [100:112] eyes      (12 = left_eye 6D [100:106] + right_eye 6D [106:112])
      [112:114] eyelids   (2 = left, right eyelid closure)
      [114:120] neck      (6 = neck 6D rotation)
      [120:126] jaw       (6 = jaw 6D rotation)
      [126:132] R         (6 = global head 6D rotation)
      [132:135] t         (3 = global head translation)
    Total = 135 floats. Silent padding or truncation is strictly forbidden.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .contracts import Flex1ContractError

# Exact slice boundaries of the 135-D FLEX-1 control vector.
SLICE_EXP = slice(0, 100)
SLICE_EYES = slice(100, 112)
SLICE_LEFT_EYE = slice(100, 106)
SLICE_RIGHT_EYE = slice(106, 112)
SLICE_EYELIDS = slice(112, 114)
SLICE_NECK = slice(114, 120)
SLICE_JAW = slice(120, 126)
SLICE_HEAD_ROT = slice(126, 132)
SLICE_HEAD_TRANS = slice(132, 135)
FLEX1_CONTROL_DIM: int = 135

IDENTITY_ROT_6D: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)

# Shared V3 Gaussian candidate artifact grid convention.
GRID_EXPRESSIONS: tuple[str, ...] = ("neutral", "blink", "seal", "open", "round")
GRID_YAWS_DEG: tuple[int, ...] = (-12, -6, 0, 6, 12)
STRESS_YAWS_DEG: tuple[int, ...] = (-20, -16, -12, -6, 0, 6, 12, 16, 20)


def grid_cell_relpath(expression: str, yaw_deg: int) -> str:
    """Return shared relative path `grid/<expr>/yaw_<+03d>.png`."""
    if expression not in GRID_EXPRESSIONS:
        raise Flex1ContractError(
            f"Unsupported grid expression {expression!r}; expected one of {GRID_EXPRESSIONS}"
        )
    if not isinstance(yaw_deg, int):
        raise Flex1ContractError(f"Grid yaw must be an int degree, got {yaw_deg!r}")
    return f"grid/{expression}/yaw_{yaw_deg:+03d}.png"


# ---------------------------------------------------------------------------
# 6D Rotation Math (Zhou et al. CVPR 2019, matching flexavatar/util/rotation.py)
# ---------------------------------------------------------------------------


def rotation_6d_to_matrix_torch(d6: torch.Tensor) -> torch.Tensor:
    """Convert (*, 6) 6D rotation to (*, 3, 3) proper rotation matrix (row-stacked basis)."""
    if d6.shape[-1] != 6:
        raise Flex1ContractError(f"Expected last dim 6 for 6D rotation, got {tuple(d6.shape)}")
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def rotation_6d_to_matrix_np(d6: np.ndarray) -> np.ndarray:
    """NumPy equivalent of upstream flexavatar.util.rotation.rotation_6d_to_matrix."""
    arr = np.asarray(d6, dtype=np.float64)
    if arr.shape[-1] != 6:
        raise Flex1ContractError(f"Expected last dim 6 for 6D rotation, got {arr.shape}")
    a1 = arr[..., :3]
    a2 = arr[..., 3:]
    b1 = a1 / np.clip(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-12, None)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / np.clip(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-12, None)
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-2).astype(np.float32)


def matrix_to_rotation_6d_np(mat: np.ndarray) -> np.ndarray:
    """Inverse of rotation_6d_to_matrix_np: flatten first two rows of a (..., 3, 3) matrix."""
    arr = np.asarray(mat, dtype=np.float32)
    if arr.shape[-2:] != (3, 3):
        raise Flex1ContractError(f"Expected (..., 3, 3) matrix, got {arr.shape}")
    return np.concatenate([arr[..., 0, :], arr[..., 1, :]], axis=-1).astype(np.float32)


def euler_xyz_to_matrix_np(rx_rad: float, ry_rad: float, rz_rad: float) -> np.ndarray:
    """Right-handed rotation matrix Rz @ Ry @ Rx."""
    cx, sx = math.cos(rx_rad), math.sin(rx_rad)
    cy, sy = math.cos(ry_rad), math.sin(ry_rad)
    cz, sz = math.cos(rz_rad), math.sin(rz_rad)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return (rz @ ry @ rx).astype(np.float32)


def rotation_matrix_angle_deg(mat: np.ndarray) -> float:
    """Geodesic rotation angle in degrees from identity."""
    m = np.asarray(mat, dtype=np.float64)
    tr = float(np.trace(m))
    cos_theta = float(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(cos_theta))


def nearest_proper_rotation(matrix: np.ndarray) -> np.ndarray:
    """Project a near-orthonormal 3x3 matrix onto SO(3) (det = +1)."""
    u, _, vt = np.linalg.svd(np.asarray(matrix, dtype=np.float64))
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot.astype(np.float32)


# ---------------------------------------------------------------------------
# 135-D Control Vector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Flex1ControlVector:
    """Strict 135-D FLEX-1 control vector with named anatomical partitions."""

    exp: np.ndarray          # (100,)
    left_eye_6d: np.ndarray  # (6,)
    right_eye_6d: np.ndarray # (6,)
    eyelids: np.ndarray      # (2,)
    neck_6d: np.ndarray      # (6,)
    jaw_6d: np.ndarray       # (6,)
    head_rot_6d: np.ndarray  # (6,)
    head_trans: np.ndarray   # (3,)

    def __post_init__(self) -> None:
        checks = (
            ("exp", self.exp, (100,)),
            ("left_eye_6d", self.left_eye_6d, (6,)),
            ("right_eye_6d", self.right_eye_6d, (6,)),
            ("eyelids", self.eyelids, (2,)),
            ("neck_6d", self.neck_6d, (6,)),
            ("jaw_6d", self.jaw_6d, (6,)),
            ("head_rot_6d", self.head_rot_6d, (6,)),
            ("head_trans", self.head_trans, (3,)),
        )
        for name, arr, shape in checks:
            a = np.asarray(arr, dtype=np.float32)
            if a.shape != shape:
                raise Flex1ContractError(
                    f"Control field {name} shape mismatch: got {a.shape}, expected {shape} "
                    "(silent padding/truncation forbidden)."
                )
            if not np.all(np.isfinite(a)):
                raise Flex1ContractError(f"Non-finite values in control field {name}")
            object.__setattr__(self, name, a.copy())

    @classmethod
    def canonical_neutral(cls) -> "Flex1ControlVector":
        """Canonical neutral 135-D vector: zero expression, identity 6D rotations, zero trans."""
        return cls(
            exp=np.zeros(100, dtype=np.float32),
            left_eye_6d=IDENTITY_ROT_6D.copy(),
            right_eye_6d=IDENTITY_ROT_6D.copy(),
            eyelids=np.zeros(2, dtype=np.float32),
            neck_6d=IDENTITY_ROT_6D.copy(),
            jaw_6d=IDENTITY_ROT_6D.copy(),
            head_rot_6d=IDENTITY_ROT_6D.copy(),
            head_trans=np.zeros(3, dtype=np.float32),
        )

    @classmethod
    def from_array(cls, vec: Sequence[float] | np.ndarray) -> "Flex1ControlVector":
        """Strictly parse a flat 135-D vector in FLEX-1 ExpressionCodeConfig order."""
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != FLEX1_CONTROL_DIM:
            raise Flex1ContractError(
                f"FLEX-1 control vector must have exact shape ({FLEX1_CONTROL_DIM},), "
                f"got {arr.shape} (no silent padding/truncation)."
            )
        return cls(
            exp=arr[SLICE_EXP],
            left_eye_6d=arr[SLICE_LEFT_EYE],
            right_eye_6d=arr[SLICE_RIGHT_EYE],
            eyelids=arr[SLICE_EYELIDS],
            neck_6d=arr[SLICE_NECK],
            jaw_6d=arr[SLICE_JAW],
            head_rot_6d=arr[SLICE_HEAD_ROT],
            head_trans=arr[SLICE_HEAD_TRANS],
        )

    @classmethod
    def from_pixel3dmm_tracking(cls, tracking: Mapping[str, Any]) -> "Flex1ControlVector":
        """Extract exact 135-D control vector from a safely loaded Pixel3DMM `.frame` dict."""
        if "flame" not in tracking or not isinstance(tracking["flame"], Mapping):
            raise Flex1ContractError("Pixel3DMM tracking dict missing 'flame' mapping")
        fl = tracking["flame"]
        parts = []
        expected = (
            ("exp", 100),
            ("eyes", 12),
            ("eyelids", 2),
            ("neck", 6),
            ("jaw", 6),
            ("R", 6),
            ("t", 3),
        )
        for key, dim in expected:
            if key not in fl:
                raise Flex1ContractError(f"Pixel3DMM tracking['flame'] missing key {key!r}")
            v = np.asarray(fl[key], dtype=np.float32).reshape(-1)
            if v.shape != (dim,):
                raise Flex1ContractError(
                    f"Pixel3DMM flame[{key!r}] expected {dim} values, got shape {v.shape}"
                )
            parts.append(v)
        return cls.from_array(np.concatenate(parts, axis=0))

    def to_array(self) -> np.ndarray:
        """Pack into flat float32 (135,) vector matching FLEX-1 ExpressionCodeConfig."""
        out = np.concatenate(
            [
                self.exp,
                self.left_eye_6d,
                self.right_eye_6d,
                self.eyelids,
                self.neck_6d,
                self.jaw_6d,
                self.head_rot_6d,
                self.head_trans,
            ],
            axis=0,
        ).astype(np.float32)
        assert out.shape == (FLEX1_CONTROL_DIM,)
        return out

    def to_tensor(self, device: torch.device | str = "cpu") -> torch.Tensor:
        """Return (1, 1, 135) float32 tensor ready for FlexAvatarModel."""
        return torch.from_numpy(self.to_array()).to(device=device, dtype=torch.float32)[None, None]

    def with_canonical_global_pose(self) -> "Flex1ControlVector":
        """Return copy with head_rot_6d=I, head_trans=0, neck_6d=I so camera owns global pose."""
        return Flex1ControlVector(
            exp=self.exp,
            left_eye_6d=self.left_eye_6d,
            right_eye_6d=self.right_eye_6d,
            eyelids=self.eyelids,
            neck_6d=IDENTITY_ROT_6D.copy(),
            jaw_6d=self.jaw_6d,
            head_rot_6d=IDENTITY_ROT_6D.copy(),
            head_trans=np.zeros(3, dtype=np.float32),
        )

    def head_pose_angle_deg(self) -> float:
        """Angle in degrees of global head_rot_6d from identity."""
        return rotation_matrix_angle_deg(rotation_6d_to_matrix_np(self.head_rot_6d))

    def neck_angle_deg(self) -> float:
        """Angle in degrees of neck_6d from identity."""
        return rotation_matrix_angle_deg(rotation_6d_to_matrix_np(self.neck_6d))

    def jaw_angle_deg(self) -> float:
        """Angle in degrees of jaw_6d from identity."""
        return rotation_matrix_angle_deg(rotation_6d_to_matrix_np(self.jaw_6d))


# ---------------------------------------------------------------------------
# Camera & Single-Application Global Pose Contract
# ---------------------------------------------------------------------------


class PoseApplicationMode(str, Enum):
    """Explicit ownership of global head pose to prevent double-application."""

    CAMERA_ORBIT_CANONICAL_CODE = "camera_orbit_canonical_code"
    CODE_POSE_FIXED_CAMERA = "code_pose_fixed_camera"


@dataclass(frozen=True)
class Flex1Camera:
    """OpenCV pinhole camera in head-centric FLAME world space.

    World space (gghead_template.obj / FLAME head-centric):
      +X: subject left / camera right (for frontal camera at +Z looking toward 0)
      +Y: up
      +Z: forward out of face toward frontal camera

    OpenCV camera space:
      +X_cv: image right
      +Y_cv: image down
      +Z_cv: camera forward (into scene)
    """

    cam2world_opencv: np.ndarray  # (4, 4) float32
    intrinsics_px: np.ndarray     # (3, 3) float32 at (width, height)
    width: int = 512
    height: int = 512

    def __post_init__(self) -> None:
        c2w = np.asarray(self.cam2world_opencv, dtype=np.float32)
        k = np.asarray(self.intrinsics_px, dtype=np.float32)
        if c2w.shape != (4, 4) or not np.all(np.isfinite(c2w)):
            raise Flex1ContractError(f"Invalid cam2world_opencv shape/values: {c2w.shape}")
        if k.shape != (3, 3) or not np.all(np.isfinite(k)):
            raise Flex1ContractError(f"Invalid intrinsics_px shape/values: {k.shape}")
        rot = c2w[:3, :3]
        det = float(np.linalg.det(rot))
        ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
        if abs(det - 1.0) > 1e-3 or ortho_err > 1e-3:
            raise Flex1ContractError(
                f"cam2world rotation not proper SO(3): det={det:.6f}, ortho_err={ortho_err:.6f}"
            )
        if self.width <= 0 or self.height <= 0:
            raise Flex1ContractError(f"Invalid image size: {(self.width, self.height)}")
        object.__setattr__(self, "cam2world_opencv", c2w.copy())
        object.__setattr__(self, "intrinsics_px", k.copy())

    @property
    def world2cam_opencv(self) -> np.ndarray:
        """Exact rigid inverse (4, 4) OpenCV world-to-camera view matrix."""
        r = self.cam2world_opencv[:3, :3]
        t = self.cam2world_opencv[:3, 3]
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = r.T
        w2c[:3, 3] = -(r.T @ t)
        return w2c

    @property
    def intrinsics_normalized(self) -> np.ndarray:
        """Canonical normalized intrinsics `K / width` (matching FLEX-1 `rescale(1 / 512)`)."""
        k_norm = self.intrinsics_px.copy()
        k_norm[0, 0] /= float(self.width)
        k_norm[1, 1] /= float(self.height)
        k_norm[0, 2] /= float(self.width)
        k_norm[1, 2] /= float(self.height)
        return k_norm

    def project_points(self, points_world: np.ndarray) -> np.ndarray:
        """Project (N, 3) world points into (N, 2) pixel coordinates (u, v)."""
        pts = np.asarray(points_world, dtype=np.float64)
        w2c = self.world2cam_opencv.astype(np.float64)
        p_cam = (w2c[:3, :3] @ pts.T).T + w2c[:3, 3]
        z = np.clip(p_cam[:, 2:3], 1e-6, None)
        uv_h = (self.intrinsics_px.astype(np.float64) @ (p_cam / z).T).T
        return uv_h[:, :2].astype(np.float32)


def look_at_cam2world_opencv(
    eye: Sequence[float],
    target: Sequence[float] = (0.0, 0.0, 0.0),
    up_world: Sequence[float] = (0.0, 1.0, 0.0),
) -> np.ndarray:
    """Build an OpenCV cam2world matrix looking from `eye` toward `target` with `+Y` world up."""
    e = np.asarray(eye, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    up = np.asarray(up_world, dtype=np.float64)

    forward = tgt - e
    f_norm = float(np.linalg.norm(forward))
    if f_norm < 1e-8:
        raise Flex1ContractError("Camera eye and target coincide")
    z_cv = forward / f_norm  # OpenCV +Z points into scene

    x_cv = np.cross(z_cv, up)  # OpenCV +X points camera right
    x_norm = float(np.linalg.norm(x_cv))
    if x_norm < 1e-8:
        raise Flex1ContractError("Camera forward vector is collinear with world up")
    x_cv /= x_norm

    y_cv = np.cross(z_cv, x_cv)  # OpenCV +Y points camera down; det([x_cv, y_cv, z_cv]) = +1
    y_cv /= float(np.linalg.norm(y_cv))

    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = x_cv
    c2w[:3, 1] = y_cv
    c2w[:3, 2] = z_cv
    c2w[:3, 3] = e
    return c2w


def build_calibrated_orbit_camera(
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    base_camera: Flex1Camera | None = None,
    distance: float = 1.0,
    focal_px: float = 1500.0,
    cx_px: float | None = None,
    cy_px: float | None = None,
    pivot_world: Sequence[float] = (0.0, -0.01, -0.02),
    width: int = 512,
    height: int = 512,
) -> Flex1Camera:
    """Orbit the calibrated call camera around `pivot_world` for a requested subject pose.

    Sign convention (matching v3/character/manifest.json):
      - yaw_deg > 0: subject turns left toward camera right (nose moves to +X_cv / right of image).
        Equivalent camera orbit rotates camera by -yaw around +Y_world:
        eye_x = pivot_x - d * sin(yaw), eye_z = pivot_z + d * cos(yaw).
      - pitch_deg > 0: chin down (nose moves down / +Y_cv in image).
        Equivalent camera orbit raises camera in +Y_world:
        eye_y = pivot_y + d * sin(pitch).
      - roll_deg > 0: clockwise in image.
        Equivalent camera roll rotates camera counter-clockwise around +Z_cv.
    """
    pivot = np.asarray(pivot_world, dtype=np.float64)

    if base_camera is not None:
        base_c2w = base_camera.cam2world_opencv.astype(np.float64)
        base_k = base_camera.intrinsics_px.copy()
        w, h = base_camera.width, base_camera.height
        # Rotate camera position & orientation around pivot by inverse of subject rotation.
        # Subject yaw (+Y), pitch (+X chin down = -Rx in +Y-up/+Z-front), roll (-Z_world = CW in image).
        # Let R_subject map head points: nose (0,0,+z) -> (+z*sin(yaw), -z*sin(pitch), z*cos)
        yaw_rad = math.radians(yaw_deg)
        pitch_rad = math.radians(pitch_deg)
        roll_rad = math.radians(roll_deg)
        # In world space (+X right, +Y up, +Z front):
        #   +yaw around +Y turns +Z toward +X (subject left / camera right) -> Ry(+yaw)
        #   +pitch (chin down) turns +Z toward -Y -> Rx(+pitch) sends (0,0,1) -> (0, -sin, cos)
        #   +roll (clockwise in image, viewing from +Z toward -Z) sends +Y toward +X -> Rz(-roll)
        r_subj = euler_xyz_to_matrix_np(pitch_rad, yaw_rad, -roll_rad).astype(np.float64)
        r_cam_orbit = r_subj.T  # Inverse rigid transform applied to camera!

        new_c2w = np.eye(4, dtype=np.float64)
        new_c2w[:3, :3] = r_cam_orbit @ base_c2w[:3, :3]
        new_c2w[:3, 3] = pivot + r_cam_orbit @ (base_c2w[:3, 3] - pivot)
        new_c2w[:3, :3] = nearest_proper_rotation(new_c2w[:3, :3])
        return Flex1Camera(
            cam2world_opencv=new_c2w.astype(np.float32),
            intrinsics_px=base_k,
            width=w,
            height=h,
        )

    yaw_rad = math.radians(yaw_deg)
    pitch_rad = math.radians(pitch_deg)
    roll_rad = math.radians(roll_deg)

    # Frontal base camera at pivot + (0, 0, +distance) looking at pivot.
    base_eye = pivot + np.array([0.0, 0.0, float(distance)], dtype=np.float64)
    base_c2w = look_at_cam2world_opencv(base_eye, pivot)
    cx = float(width) * 0.5 if cx_px is None else float(cx_px)
    cy = float(height) * 0.5 if cy_px is None else float(cy_px)
    k = np.array(
        [[float(focal_px), 0.0, cx], [0.0, float(focal_px), cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    frontal = Flex1Camera(cam2world_opencv=base_c2w, intrinsics_px=k, width=width, height=height)
    if yaw_rad == 0.0 and pitch_rad == 0.0 and roll_rad == 0.0:
        return frontal
    return build_calibrated_orbit_camera(
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        base_camera=frontal,
        pivot_world=pivot_world,
    )


def verify_global_pose_applied_once(
    *,
    requested_yaw_deg: float,
    requested_pitch_deg: float,
    requested_roll_deg: float,
    camera: Flex1Camera,
    base_camera: Flex1Camera,
    control: Flex1ControlVector,
    mode: PoseApplicationMode = PoseApplicationMode.CAMERA_ORBIT_CANONICAL_CODE,
    tol_deg: float = 0.25,
) -> dict[str, Any]:
    """Assert that global head rotation is applied by EXACTLY ONE stage (camera OR code, never both)."""
    r_base = base_camera.cam2world_opencv[:3, :3].astype(np.float64)
    r_cur = camera.cam2world_opencv[:3, :3].astype(np.float64)
    r_cam_delta = r_cur @ r_base.T
    cam_delta_deg = rotation_matrix_angle_deg(r_cam_delta)

    code_head_deg = control.head_pose_angle_deg()
    code_neck_deg = control.neck_angle_deg()
    req_mat = euler_xyz_to_matrix_np(
        math.radians(requested_pitch_deg),
        math.radians(requested_yaw_deg),
        math.radians(-requested_roll_deg),
    )
    req_total_deg = rotation_matrix_angle_deg(req_mat)

    if mode == PoseApplicationMode.CAMERA_ORBIT_CANONICAL_CODE:
        if code_head_deg > tol_deg or code_neck_deg > tol_deg:
            raise Flex1ContractError(
                f"Global pose double-application risk in {mode.value}: "
                f"code head_rot={code_head_deg:.3f} deg, neck={code_neck_deg:.3f} deg "
                f"(must be canonical identity <= {tol_deg} deg while camera orbits)."
            )
        if abs(cam_delta_deg - req_total_deg) > tol_deg:
            raise Flex1ContractError(
                f"Camera orbit angle mismatch: cam_delta={cam_delta_deg:.3f} deg != "
                f"requested={req_total_deg:.3f} deg"
            )
    elif mode == PoseApplicationMode.CODE_POSE_FIXED_CAMERA:
        if cam_delta_deg > tol_deg:
            raise Flex1ContractError(
                f"Global pose double-application risk in {mode.value}: "
                f"camera rotated {cam_delta_deg:.3f} deg while code owns pose."
            )
    else:
        raise Flex1ContractError(f"Unknown pose mode: {mode!r}")

    return {
        "mode": mode.value,
        "requested_total_deg": round(req_total_deg, 4),
        "camera_delta_deg": round(cam_delta_deg, 4),
        "code_head_rot_deg": round(code_head_deg, 4),
        "code_neck_rot_deg": round(code_neck_deg, 4),
        "applied_once_verified": True,
    }


def pixel3dmm_camera_and_head_pose_to_flex1_camera(
    tracking: Mapping[str, Any],
    *,
    crop_ymin_ymax_xmin_xmax: Sequence[int] | np.ndarray,
    orig_image_height: int,
    enlarge_factor: float = 0.1,
    width: int = 512,
    height: int = 512,
) -> tuple[Flex1Camera, np.ndarray]:
    """Reproduce exact FLEX-1 `InTheWildDataAdapter` + `create_example_batch` camera transform.

    Returns `(input_camera_in_head_centric_flame_space, canonical_flame_to_world)`.
    Matches:
      - `Pixel3DMMDataAdapter.load_head_pose`
      - `Pixel3DMMDataAdapter.load_camera_params`
      - `InTheWildDataAdapter.load_camera_params` (ITW_ENLARGE_FACTOR = 0.1)
      - `create_example_batch`: `inv(canonical_flame_to_world) @ cam2world_opencv`
    """
    fl = tracking["flame"]
    cam = tracking["camera"]
    jt = np.asarray(tracking["joint_transforms"], dtype=np.float64)

    head_rot = rotation_6d_to_matrix_np(np.asarray(fl["R"], dtype=np.float32)[0]).astype(np.float64)
    flame2world = np.eye(4, dtype=np.float64)
    flame2world[:3, :3] = head_rot
    flame2world[:3, 3] = np.asarray(fl["t"], dtype=np.float64).reshape(3)

    canonical_flame_to_world = flame2world @ jt[0, 1, :, :]
    canonical_flame_to_world[:3, :3] = nearest_proper_rotation(canonical_flame_to_world[:3, :3])

    # OpenGL world2cam -> invert -> OpenGL cam2world -> flip Y, Z columns -> OpenCV cam2world
    w2c_gl = np.eye(4, dtype=np.float64)
    w2c_gl[:3, :3] = np.asarray(cam["R_base_0"], dtype=np.float64)[0]
    w2c_gl[:3, 3] = np.asarray(cam["t_base_0"], dtype=np.float64)[0]
    c2w_gl = np.linalg.inv(w2c_gl)
    gl_to_cv = np.diag([1.0, -1.0, -1.0, 1.0])
    c2w_cv = c2w_gl @ gl_to_cv

    # Relative camera pose in canonical head-centric FLAME space
    c2w_head_cv = np.linalg.inv(canonical_flame_to_world) @ c2w_cv
    c2w_head_cv[:3, :3] = nearest_proper_rotation(c2w_head_cv[:3, :3])

    # Intrinsics at 512 before ITW crop enlargement
    fl_val = float(np.asarray(cam["fl"]).reshape(-1)[0])
    pp = np.asarray(cam["pp"], dtype=np.float64).reshape(2)
    fx = fl_val * 512.0
    fy = fl_val * 512.0
    cx = pp[0] * (512.0 / 2.0 + 0.5) + 512.0 / 2.0 + 0.5
    cy = pp[1] * (512.0 / 2.0 + 0.5) + 512.0 / 2.0 + 0.5

    # Exact ITW crop enlargement (InTheWildDataAdapter.load_camera_params)
    crop = np.asarray(crop_ymin_ymax_xmin_xmax, dtype=np.int64).reshape(4)
    crop_h = int(crop[1] - crop[0])
    offset_raw = int(crop_h * enlarge_factor)
    extend_bottom = max(0, offset_raw - (int(orig_image_height) - int(crop[1])))
    offset_top_px = (offset_raw + extend_bottom) / float(crop_h) * 512.0
    offset_x_px = 512.0 * enlarge_factor

    # crop(-offset_x_px, -offset_top_px) adds (+offset_x_px, +offset_top_px) to (cx, cy),
    # then rescale(512 / (512 + 2 * offset_x_px)) scales fx, fy, cx, cy.
    scale = 512.0 / (512.0 + 2.0 * offset_x_px)
    cx = (cx + offset_x_px) * scale
    cy = (cy + offset_top_px) * scale
    fx *= scale
    fy *= scale

    # Optional rescale if output width/height != 512
    sx = float(width) / 512.0
    sy = float(height) / 512.0
    k_px = np.array(
        [[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return (
        Flex1Camera(
            cam2world_opencv=c2w_head_cv.astype(np.float32),
            intrinsics_px=k_px,
            width=width,
            height=height,
        ),
        canonical_flame_to_world.astype(np.float32),
    )
