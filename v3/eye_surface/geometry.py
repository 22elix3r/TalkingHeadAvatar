"""Camera-relative 3D eyeball geometry, Listing's Law rotation, corneal normals, and lid aperture splines."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

# Neutral mapping from head-local (+X right/subject-left, +Y up, +Z toward camera)
# to OpenCV camera (+X right, +Y down, +Z forward into scene).
R_CAM_FROM_HEAD_NEUTRAL: np.ndarray = np.diag([1.0, -1.0, -1.0])


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB float array in [0, 1] to linear RGB (IEC 61966-2-1)."""
    x = np.clip(np.asarray(srgb, dtype=np.float32), 0.0, 1.0)
    return np.where(
        x <= 0.04045,
        x / 12.92,
        np.power((x + 0.055) / 1.055, 2.4),
    ).astype(np.float32)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert linear RGB float array in [0, 1] to sRGB (IEC 61966-2-1)."""
    x = np.clip(np.asarray(linear, dtype=np.float32), 0.0, 1.0)
    return np.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def uint8_srgb_to_linear(rgb_u8: np.ndarray) -> np.ndarray:
    return srgb_to_linear(np.asarray(rgb_u8, dtype=np.float32) / 255.0)


def linear_to_uint8_srgb(linear: np.ndarray) -> np.ndarray:
    srgb = linear_to_srgb(linear)
    return np.clip(np.rint(srgb * 255.0), 0.0, 255.0).astype(np.uint8)


def nearest_proper_rotation(matrix: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto SO(3) via SVD."""
    u, _, vt = np.linalg.svd(np.asarray(matrix, dtype=np.float64))
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def rotation_angle_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    """Geodesic angular distance in degrees between two SO(3) rotation matrices."""
    rel = np.asarray(r_a, dtype=np.float64).T @ np.asarray(r_b, dtype=np.float64)
    cos_theta = float(np.clip(0.5 * (np.trace(rel) - 1.0), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_theta)))


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def head_rotation_from_euler_deg(
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
) -> np.ndarray:
    """Return ``R_cam_from_head`` in SO(3) for V3 pose conventions.

    Conventions (matching ``v3/character/manifest.json``):
      - ``yaw_deg > 0``: face turns toward camera-right (subject anatomical left)
      - ``pitch_deg > 0``: chin pitches downward
      - ``roll_deg > 0``: head tilts clockwise in the image
    """
    r_head = (
        _rot_z(-math.radians(roll_deg))
        @ _rot_y(math.radians(yaw_deg))
        @ _rot_x(math.radians(pitch_deg))
    )
    return R_CAM_FROM_HEAD_NEUTRAL @ r_head


def euler_deg_from_head_rotation(r_cam_from_head: np.ndarray) -> tuple[float, float, float]:
    """Invert ``head_rotation_from_euler_deg`` to ``(yaw_deg, pitch_deg, roll_deg)``."""
    r_head = R_CAM_FROM_HEAD_NEUTRAL.T @ nearest_proper_rotation(r_cam_from_head)
    sin_yaw = float(np.clip(-r_head[2, 0], -1.0, 1.0))
    yaw = math.asin(sin_yaw)
    cos_yaw = math.cos(yaw)
    if abs(cos_yaw) > 1e-6:
        roll = math.atan2(-r_head[1, 0], r_head[0, 0])
        pitch = math.atan2(r_head[2, 1], r_head[2, 2])
    else:
        roll = math.atan2(r_head[0, 1], r_head[1, 1])
        pitch = 0.0
    return (
        float(math.degrees(yaw)),
        float(math.degrees(pitch)),
        float(math.degrees(roll)),
    )


def mediapipe_transform_to_r_cam_from_head(mp_transform_4x4: np.ndarray) -> np.ndarray:
    """Convert MediaPipe's OpenGL-camera face transform to OpenCV ``R_cam_from_head``.

    MediaPipe's 4x4 face transform maps canonical face space (+X camera-right,
    +Y up, +Z toward camera) to OpenGL camera space (+X right, +Y up, -Z forward).
    Multiplying on the left by ``diag(1, -1, -1)`` converts OpenGL camera to OpenCV
    camera (+X right, +Y down, +Z forward).
    """
    r_gl = nearest_proper_rotation(np.asarray(mp_transform_4x4, dtype=np.float64)[:3, :3])
    return nearest_proper_rotation(R_CAM_FROM_HEAD_NEUTRAL @ r_gl)


def gaze_direction_head(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Unit 3D optical axis in head-local space (+X right, +Y up, +Z forward).

    ``yaw_deg > 0`` looks toward camera-right (+X); ``pitch_deg > 0`` looks down (-Y).
    """
    psi = math.radians(yaw_deg)
    phi = math.radians(pitch_deg)
    c_phi = math.cos(phi)
    vec = np.array(
        [c_phi * math.sin(psi), -math.sin(phi), c_phi * math.cos(psi)],
        dtype=np.float64,
    )
    return vec / max(1e-12, float(np.linalg.norm(vec)))


def angles_from_gaze_direction_head(g_head: np.ndarray) -> tuple[float, float]:
    """Invert ``gaze_direction_head`` to ``(yaw_deg, pitch_deg)``."""
    v = np.asarray(g_head, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        return 0.0, 0.0
    v = v / n
    yaw = math.atan2(v[0], v[2])
    pitch = math.asin(float(np.clip(-v[1], -1.0, 1.0)))
    return float(math.degrees(yaw)), float(math.degrees(pitch))


def listing_rotation_from_gaze(g_head: np.ndarray) -> np.ndarray:
    """Listing's-law (zero-torsion) SO(3) eyeball rotation mapping ``(0, 0, 1) -> g_head``."""
    g = np.asarray(g_head, dtype=np.float64)
    norm = float(np.linalg.norm(g))
    if norm <= 1e-12:
        return np.eye(3, dtype=np.float64)
    gx, gy, gz = (g / norm).tolist()
    denom = 1.0 + gz
    if denom <= 1e-7:
        # Degenerate 180-deg flip (unreachable for physiological gaze); rotate around Y.
        return np.diag([-1.0, 1.0, -1.0])
    return np.array(
        [
            [1.0 - (gx * gx) / denom, -(gx * gy) / denom, gx],
            [-(gx * gy) / denom, 1.0 - (gy * gy) / denom, gy],
            [-gx, -gy, gz],
        ],
        dtype=np.float64,
    )


def binocular_eye_angles(
    yaw_deg: float,
    pitch_deg: float,
    vergence_deg: float,
) -> dict[str, tuple[float, float]]:
    """Split conjugate ``(yaw_deg, pitch_deg)`` and inward ``vergence_deg`` per eye.

    Image-left eye sits at ``X_h < 0``, so inward convergence adds ``+vergence/2`` to yaw.
    Image-right eye sits at ``X_h > 0``, so inward convergence adds ``-vergence/2`` to yaw.
    """
    half_v = 0.5 * float(vergence_deg)
    return {
        "image_left": (float(yaw_deg) + half_v, float(pitch_deg)),
        "image_right": (float(yaw_deg) - half_v, float(pitch_deg)),
    }


def gaze_angles_from_fixation_target(
    target_head_m: np.ndarray,
    center_left_head_m: np.ndarray,
    center_right_head_m: np.ndarray,
) -> tuple[float, float, float]:
    """Compute binocular ``(yaw_deg, pitch_deg, vergence_deg)`` for a 3D fixation point."""
    target = np.asarray(target_head_m, dtype=np.float64)
    g_l = target - np.asarray(center_left_head_m, dtype=np.float64)
    g_r = target - np.asarray(center_right_head_m, dtype=np.float64)
    yaw_l, pitch_l = angles_from_gaze_direction_head(g_l)
    yaw_r, pitch_r = angles_from_gaze_direction_head(g_r)
    yaw = 0.5 * (yaw_l + yaw_r)
    pitch = 0.5 * (pitch_l + pitch_r)
    vergence = max(0.0, yaw_l - yaw_r)
    return float(yaw), float(pitch), float(vergence)


def fixation_target_from_binocular_angles(
    yaw_deg: float,
    pitch_deg: float,
    vergence_deg: float,
    center_left_head_m: np.ndarray,
    center_right_head_m: np.ndarray,
    *,
    max_distance_m: float = 10.0,
) -> tuple[float, float, float]:
    """Triangulate the 3D head-local fixation point from conjugate gaze and vergence."""
    c_l = np.asarray(center_left_head_m, dtype=np.float64)
    c_r = np.asarray(center_right_head_m, dtype=np.float64)
    mid = 0.5 * (c_l + c_r)
    ipd = float(np.linalg.norm(c_r - c_l))
    g_mid = gaze_direction_head(yaw_deg, pitch_deg)
    v_rad = math.radians(max(0.0, vergence_deg))
    if v_rad < 1e-4:
        dist = max_distance_m
    else:
        dist = min(max_distance_m, ipd / (2.0 * math.tan(0.5 * v_rad)))
    pt = mid + dist * g_mid
    return (float(pt[0]), float(pt[1]), float(pt[2]))


def project_points_cam(
    pts_cam: np.ndarray,
    focal_px: float,
    cx_px: float,
    cy_px: float,
) -> np.ndarray:
    """Project camera-space 3D points ``(..., 3)`` to image pixel coordinates ``(..., 2)``."""
    pts = np.asarray(pts_cam, dtype=np.float64)
    z = np.maximum(pts[..., 2], 1e-6)
    u = focal_px * (pts[..., 0] / z) + cx_px
    v = focal_px * (pts[..., 1] / z) + cy_px
    return np.stack([u, v], axis=-1)


def pixel_rays_cam(
    u_px: np.ndarray,
    v_px: np.ndarray,
    focal_px: float,
    cx_px: float,
    cy_px: float,
) -> np.ndarray:
    """Unit camera-space viewing rays for pixel coordinates ``(u_px, v_px)``."""
    x = (np.asarray(u_px, dtype=np.float64) - cx_px) / focal_px
    y = (np.asarray(v_px, dtype=np.float64) - cy_px) / focal_px
    z = np.ones_like(x, dtype=np.float64)
    rays = np.stack([x, y, z], axis=-1)
    norms = np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays / np.maximum(norms, 1e-12)


def ray_sphere_intersect(
    rays_cam: np.ndarray,
    center_cam: np.ndarray,
    radius_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized front-hemisphere ray-sphere intersection from camera origin.

    Returns ``(hit_mask, hit_points_cam, sphere_normals_cam, hit_t)``.
    """
    rays = np.asarray(rays_cam, dtype=np.float64)
    c = np.asarray(center_cam, dtype=np.float64)
    b = np.einsum("...i,i->...", rays, c)
    c_dot_c = float(np.dot(c, c))
    disc = b * b - (c_dot_c - radius_m * radius_m)
    safe_disc = np.maximum(disc, 0.0)
    t_hit = b - np.sqrt(safe_disc)
    hit = (disc >= 0.0) & (t_hit > 0.0)
    pts = rays * np.where(hit, t_hit, 0.0)[..., None]
    normals = (pts - c) / max(1e-9, float(radius_m))
    # Normalize safely on hits to eliminate floating-point drift
    n_len = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.where(hit[..., None], normals / np.maximum(n_len, 1e-12), 0.0)
    return hit, pts, normals, t_hit


def corneal_dome_normal_eye(
    q_eye: np.ndarray,
    iris_half_angle_rad: float,
    curvature_ratio: float = 12.0 / 7.8,
) -> np.ndarray:
    """Compute eye-local surface normal accounting for anterior corneal curvature.

    Outside the limbus (``theta > iris_half_angle_rad``), the normal matches the
    scleral sphere ``q_eye``. Inside the limbus, the normal tilts smoothly steeper
    to match the ~7.8 mm anterior corneal dome for physically accurate catchlights.
    """
    q = np.asarray(q_eye, dtype=np.float64)
    qz = np.clip(q[..., 2], -1.0, 1.0)
    r_xy = np.hypot(q[..., 0], q[..., 1])
    theta = np.arccos(qz)

    # Smooth transition across [0.85 * theta_iris, 1.15 * theta_iris]
    t0 = 0.85 * iris_half_angle_rad
    t1 = 1.15 * iris_half_angle_rad
    u = np.clip((theta - t0) / max(1e-6, t1 - t0), 0.0, 1.0)
    blend_cornea = 1.0 - (u * u * (3.0 - 2.0 * u))

    sin_cornea = np.clip(curvature_ratio * np.sin(theta), 0.0, 0.96)
    theta_cornea = np.arcsin(sin_cornea)
    theta_eff = theta + blend_cornea * (theta_cornea - theta)

    sin_eff = np.sin(theta_eff)
    cos_eff = np.cos(theta_eff)
    inv_r = np.where(r_xy > 1e-8, 1.0 / np.maximum(r_xy, 1e-8), 0.0)
    nx = np.where(r_xy > 1e-8, q[..., 0] * inv_r * sin_eff, 0.0)
    ny = np.where(r_xy > 1e-8, q[..., 1] * inv_r * sin_eff, 0.0)
    nz = cos_eff
    out = np.stack([nx, ny, nz], axis=-1)
    n_len = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.maximum(n_len, 1e-12)


@dataclass(frozen=True)
class ApertureEvaluation:
    """Evaluated eye-aligned lid geometry over an ROI pixel grid."""

    inside_mask: np.ndarray  # bool (H_roi, W_roi) strictly inside lid spline
    alpha: np.ndarray  # float32 (H_roi, W_roi) in [0, 1], strictly 0 outside polygon
    dist_upper_px: np.ndarray  # float32 signed distance below upper lid (>0 inside)
    dist_lower_px: np.ndarray  # float32 signed distance above lower lid (>0 inside)
    local_aperture_px: np.ndarray  # float32 local vertical opening at each pixel's s
    s_norm: np.ndarray  # float32 normalized horizontal position in [0, 1]


class EyelidApertureSpline:
    """Shape-preserving eyelid spline in eye-aligned ``(s, t)`` coordinates.

    ``s`` runs from ``leftmost_canthus`` (0) to ``rightmost_canthus`` (``chord_len``);
    ``t`` points orthogonally downward in image space.
    """

    def __init__(self, upper_lid_xy: np.ndarray, lower_lid_xy: np.ndarray) -> None:
        up = np.asarray(upper_lid_xy, dtype=np.float64)
        lo = np.asarray(lower_lid_xy, dtype=np.float64)
        if up.ndim != 2 or up.shape[1] != 2 or up.shape[0] < 3:
            raise ValueError(f"Expected upper_lid_xy (N>=3, 2), got {up.shape}")
        if lo.ndim != 2 or lo.shape[1] != 2 or lo.shape[0] < 3:
            raise ValueError(f"Expected lower_lid_xy (N>=3, 2), got {lo.shape}")

        self.origin_xy = 0.5 * (up[0] + lo[0])
        end_xy = 0.5 * (up[-1] + lo[-1])
        chord = end_xy - self.origin_xy
        self.chord_len_px = float(np.linalg.norm(chord))
        if self.chord_len_px < 1e-3:
            self.valid = False
            self.confidence = 0.0
            self.u_axis = np.array([1.0, 0.0], dtype=np.float64)
            self.v_axis = np.array([0.0, 1.0], dtype=np.float64)
            self._upper_interp = None
            self._lower_interp = None
            self.max_aperture_px = 0.0
            self.center_aperture_px = 0.0
            return

        self.u_axis = chord / self.chord_len_px
        # Rotate +90 deg in image coordinates (+u right, +v down) -> downward normal
        self.v_axis = np.array([-self.u_axis[1], self.u_axis[0]], dtype=np.float64)
        if self.v_axis[1] < 0.0:
            self.v_axis = -self.v_axis

        up_s, up_t, up_mono = self._project_and_prepare(up)
        lo_s, lo_t, lo_mono = self._project_and_prepare(lo)

        if up_s.size < 2 or lo_s.size < 2:
            self.valid = False
            self.confidence = 0.0
            self._upper_interp = None
            self._lower_interp = None
            self.max_aperture_px = 0.0
            self.center_aperture_px = 0.0
            return

        self._upper_interp = PchipInterpolator(up_s, up_t, extrapolate=False)
        self._lower_interp = PchipInterpolator(lo_s, lo_t, extrapolate=False)

        samples_s = np.linspace(0.05 * self.chord_len_px, 0.95 * self.chord_len_px, 33)
        t_up = np.asarray(self._upper_interp(samples_s), dtype=np.float64)
        t_lo = np.asarray(self._lower_interp(samples_s), dtype=np.float64)
        gaps = t_lo - t_up
        self.max_aperture_px = float(max(0.0, np.nanmax(gaps)))
        self.center_aperture_px = float(max(0.0, gaps[len(gaps) // 2]))

        # Confidence combines horizontal monotonicity and absence of wild lid inversions
        crossing_penalty = float(np.mean(gaps < -0.5))
        mono_score = 0.5 * (up_mono + lo_mono)
        # Mild check that endpoints meet cleanly near t=0
        end_mismatch = float(
            np.linalg.norm(up[0] - lo[0]) + np.linalg.norm(up[-1] - lo[-1])
        ) / max(1.0, self.chord_len_px)
        end_score = float(np.clip(1.0 - 2.0 * end_mismatch, 0.0, 1.0))
        self.confidence = float(
            np.clip(mono_score * end_score * (1.0 - 0.8 * crossing_penalty), 0.0, 1.0)
        )
        self.valid = self.confidence > 0.1

    def _project_and_prepare(
        self, pts_xy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        rel = pts_xy - self.origin_xy
        s_raw = rel @ self.u_axis
        t_raw = rel @ self.v_axis
        diffs = np.diff(s_raw)
        mono_frac = float(np.mean(diffs > -0.25)) if diffs.size else 1.0

        # Anchor endpoints tightly at s=0 and s=chord_len
        s = s_raw.copy()
        s[0] = 0.0
        s[-1] = self.chord_len_px
        order = np.argsort(s, kind="mergesort")
        s = s[order]
        t = t_raw[order]
        # Deduplicate strictly increasing s values for PchipInterpolator
        keep_s = [float(s[0])]
        keep_t = [float(t[0])]
        for sv, tv in zip(s[1:], t[1:], strict=True):
            if sv - keep_s[-1] > 1e-4:
                keep_s.append(float(sv))
                keep_t.append(float(tv))
            else:
                keep_t[-1] = 0.5 * (keep_t[-1] + float(tv))
        return np.array(keep_s, dtype=np.float64), np.array(keep_t, dtype=np.float64), mono_frac

    def bounding_box(
        self, width: int, height: int, *, pad_px: int = 4
    ) -> tuple[int, int, int, int]:
        """Return integer ``(x0, y0, x1, y1)`` ROI clamped to image bounds."""
        if not self.valid or self._upper_interp is None or self._lower_interp is None:
            return 0, 0, 0, 0
        s_grid = np.linspace(0.0, self.chord_len_px, 33)
        t_up = np.asarray(self._upper_interp(s_grid), dtype=np.float64)
        t_lo = np.asarray(self._lower_interp(s_grid), dtype=np.float64)
        pts_up = self.origin_xy + s_grid[:, None] * self.u_axis + t_up[:, None] * self.v_axis
        pts_lo = self.origin_xy + s_grid[:, None] * self.u_axis + t_lo[:, None] * self.v_axis
        pts = np.concatenate([pts_up, pts_lo], axis=0)
        x0 = max(0, int(math.floor(float(np.min(pts[:, 0])))) - pad_px)
        y0 = max(0, int(math.floor(float(np.min(pts[:, 1])))) - pad_px)
        x1 = min(width, int(math.ceil(float(np.max(pts[:, 0])))) + pad_px + 1)
        y1 = min(height, int(math.ceil(float(np.max(pts[:, 1])))) + pad_px + 1)
        return x0, y0, x1, y1

    def evaluate_grid(
        self,
        u_grid: np.ndarray,
        v_grid: np.ndarray,
        *,
        inset_px: float = 0.35,
        feather_px: float = 1.15,
    ) -> ApertureEvaluation:
        """Evaluate aperture membership, signed lid distances, and inner feather alpha.

        ``alpha`` is strictly ``0.0`` everywhere outside the lid spline polygon.
        """
        shape = u_grid.shape
        if not self.valid or self._upper_interp is None or self._lower_interp is None:
            zeros = np.zeros(shape, dtype=np.float32)
            return ApertureEvaluation(
                inside_mask=np.zeros(shape, dtype=bool),
                alpha=zeros,
                dist_upper_px=zeros,
                dist_lower_px=zeros,
                local_aperture_px=zeros,
                s_norm=zeros,
            )

        du = u_grid - self.origin_xy[0]
        dv = v_grid - self.origin_xy[1]
        s = du * self.u_axis[0] + dv * self.u_axis[1]
        t = du * self.v_axis[0] + dv * self.v_axis[1]

        in_s = (s > 0.0) & (s < self.chord_len_px)
        s_clamped = np.clip(s, 0.0, self.chord_len_px)
        t_up = np.asarray(self._upper_interp(s_clamped), dtype=np.float64)
        t_lo = np.asarray(self._lower_interp(s_clamped), dtype=np.float64)

        dist_upper = t - t_up
        dist_lower = t_lo - t
        local_ap = np.maximum(0.0, t_lo - t_up)
        dist_s = np.minimum(s, self.chord_len_px - s)

        inside = in_s & (dist_upper > 0.0) & (dist_lower > 0.0)
        dist_edge = np.minimum(np.minimum(dist_upper, dist_lower), dist_s)

        eff_feather = max(1e-3, float(feather_px))
        # Strictly 0 outside (dist_edge <= inset_px), smoothly ramping to 1 inside.
        raw_alpha = np.clip((dist_edge - float(inset_px)) / eff_feather, 0.0, 1.0)
        smooth_alpha = raw_alpha * raw_alpha * (3.0 - 2.0 * raw_alpha)
        alpha = np.where(inside & (dist_edge > float(inset_px)), smooth_alpha, 0.0)

        return ApertureEvaluation(
            inside_mask=inside,
            alpha=alpha.astype(np.float32),
            dist_upper_px=dist_upper.astype(np.float32),
            dist_lower_px=dist_lower.astype(np.float32),
            local_aperture_px=local_ap.astype(np.float32),
            s_norm=np.clip(s / self.chord_len_px, 0.0, 1.0).astype(np.float32),
        )
