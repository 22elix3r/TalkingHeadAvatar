"""Deterministic 3D synthetic ground-truth portrait and video fixtures for CPU-only unit tests."""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from v3.eye_surface.contracts import (
    ANATOMICAL_CORNEA_CURVATURE_RATIO,
    ANATOMICAL_EYEBALL_DEPTH_BEHIND_CANTHUS_MID_M,
    ANATOMICAL_EYEBALL_RADIUS_M,
    ANATOMICAL_IRIS_HALF_ANGLE_RAD,
    EYE_SIDES,
    EYE_TOPOLOGIES,
    RIGID_ANCHOR_CANONICAL_XYZ,
    RIGID_ANCHOR_INDICES,
    CameraIntrinsics,
)
from v3.eye_surface.geometry import (
    EyelidApertureSpline,
    R_CAM_FROM_HEAD_NEUTRAL,
    binocular_eye_angles,
    corneal_dome_normal_eye,
    gaze_direction_head,
    head_rotation_from_euler_deg,
    linear_to_uint8_srgb,
    listing_rotation_from_gaze,
    pixel_rays_cam,
    project_points_cam,
    ray_sphere_intersect,
)
from v3.eye_surface.tracking import RawFaceDetection

SYNTHETIC_LIGHT_DIR_CAM: np.ndarray = np.array([-0.32, -0.44, -0.84], dtype=np.float64)
SYNTHETIC_LIGHT_DIR_CAM /= float(np.linalg.norm(SYNTHETIC_LIGHT_DIR_CAM))


@dataclass(frozen=True)
class SyntheticFrameSpec:
    """Ground-truth parameters for one synthetic 3D talking-head eye test frame."""

    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    depth_m: float = 0.62
    gaze_yaw_deg: float = 0.0
    gaze_pitch_deg: float = 0.0
    gaze_vergence_deg: float = 1.5
    left_aperture_scale: float = 1.0  # 1.0 = wide open, 0.0 = closed
    right_aperture_scale: float = 1.0
    smear_irises: bool = False  # simulates b_77_512 frames 252-253 iris smear near blink
    smear_severity: float = 1.0  # [0, 1] smear blend strength when smear_irises=True
    smear_iris_only: bool = False  # confine smear blur/wash to iris+limbus region
    smear_iris_shift_px: tuple[float, float] = (3.5, 2.2)
    smear_iris_right_shift_px: tuple[float, float] | None = None
    landmark_jitter_left_px: tuple[float, float] = (0.0, 0.0)
    landmark_jitter_right_px: tuple[float, float] = (0.0, 0.0)
    catchlight_strength: float = 0.48
    external_occluder_side: str | None = None  # "image_left", "image_right", or "both"
    occluder_rgb_u8: tuple[int, int, int] = (20, 220, 40)
    occluder_fraction: float = 0.75
    face_count: int = 1
    corrupt_canthus_order: bool = False
    corrupt_mp_pose_deg: float = 0.0
    corrupt_nan: bool = False
    exposure_scale: float = 1.0
    frame_tag: int = 0


def _canonical_eyeball_centers_head() -> dict[str, np.ndarray]:
    mid_l = 0.5 * (RIGID_ANCHOR_CANONICAL_XYZ[0] + RIGID_ANCHOR_CANONICAL_XYZ[1])
    mid_r = 0.5 * (RIGID_ANCHOR_CANONICAL_XYZ[2] + RIGID_ANCHOR_CANONICAL_XYZ[3])
    return {
        "image_left": np.array(
            [mid_l[0], mid_l[1], mid_l[2] - ANATOMICAL_EYEBALL_DEPTH_BEHIND_CANTHUS_MID_M],
            dtype=np.float64,
        ),
        "image_right": np.array(
            [mid_r[0], mid_r[1], mid_r[2] - ANATOMICAL_EYEBALL_DEPTH_BEHIND_CANTHUS_MID_M],
            dtype=np.float64,
        ),
    }


def _analytic_eye_albedo_linear(q_eye: np.ndarray, iris_half_angle: float) -> np.ndarray:
    """Deterministic photorealistic-style radial iris + limbal ring + creamy sclera in linear RGB."""
    qz = np.clip(q_eye[..., 2], -1.0, 1.0)
    theta = np.arccos(qz)
    phi = np.arctan2(q_eye[..., 1], q_eye[..., 0])

    pupil_ang = 0.34 * iris_half_angle
    # Smooth radial transitions
    u_pup = np.clip((theta - pupil_ang) / (0.08 * iris_half_angle), 0.0, 1.0)
    u_lim = np.clip((theta - iris_half_angle) / (0.09 * iris_half_angle), 0.0, 1.0)

    # Subtle radial iris fibers (strictly eye-local)
    fiber = 0.5 + 0.5 * np.cos(14.0 * phi + 1.5 * np.sin(5.0 * phi))
    r_frac = np.clip((theta - pupil_ang) / max(1e-4, iris_half_angle - pupil_ang), 0.0, 1.0)
    limbal_darken = 1.0 - 0.55 * np.exp(-((r_frac - 0.94) / 0.10) ** 2)

    pupil_col = np.array([0.015, 0.013, 0.012], dtype=np.float32)
    iris_base = np.array([0.13, 0.085, 0.045], dtype=np.float32)
    iris_hi = np.array([0.22, 0.145, 0.068], dtype=np.float32)
    sclera_col = np.array([0.62, 0.58, 0.54], dtype=np.float32)

    iris_rgb = (
        (1.0 - 0.35 * fiber[..., None]) * iris_base
        + (0.35 * fiber[..., None]) * iris_hi
    ) * limbal_darken[..., None]

    # Blend pupil -> iris -> sclera
    rgb = (1.0 - u_pup[..., None]) * pupil_col + u_pup[..., None] * iris_rgb
    rgb = (1.0 - u_lim[..., None]) * rgb + u_lim[..., None] * sclera_col
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def synthesize_frame(
    spec: SyntheticFrameSpec,
    *,
    width: int = 512,
    height: int = 512,
    focal_length_factor: float = 1.6,
    render_clean_truth: bool = False,
) -> tuple[np.ndarray, RawFaceDetection, dict[str, np.ndarray]]:
    """Render a deterministic 3D synthetic portrait frame + exact projected MediaPipe landmarks.

    When ``render_clean_truth=True``, ignores ``smear_irises`` and returns the un-smeared
    ground-truth image at the exact same pose, gaze, and lid aperture for quantitative scoring.
    """
    intr = CameraIntrinsics.from_image_size(
        width, height, focal_length_factor=focal_length_factor
    )
    r_cam_from_head = head_rotation_from_euler_deg(
        spec.yaw_deg, spec.pitch_deg, spec.roll_deg
    )
    t_cam_from_head = np.array([0.0, 0.0, float(spec.depth_m)], dtype=np.float64)

    # Textured warm background + smooth skin oval so outside-eye pixels are non-trivial
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    bg = np.stack(
        [
            0.14 + 0.04 * np.sin(xx * 0.025 + spec.frame_tag * 0.1),
            0.16 + 0.03 * np.cos(yy * 0.02),
            0.19 + 0.02 * np.sin((xx + yy) * 0.015),
        ],
        axis=-1,
    )
    # Face oval centered on projected nose bridge
    face_center_2d = project_points_cam(
        r_cam_from_head @ np.array([0.0, 0.0, 0.03]) + t_cam_from_head,
        intr.focal_px,
        intr.cx_px,
        intr.cy_px,
    )
    rad_x = 0.25 * height
    rad_y = 0.34 * height
    oval = (
        ((xx - face_center_2d[0]) / rad_x) ** 2
        + ((yy - face_center_2d[1]) / rad_y) ** 2
    ) <= 1.0
    skin_lin = np.stack(
        [
            0.44 + 0.03 * np.cos((xx - face_center_2d[0]) / rad_x),
            0.29 + 0.02 * np.cos((yy - face_center_2d[1]) / rad_y),
            0.21 + 0.015 * np.sin(xx * 0.05),
        ],
        axis=-1,
    )
    img_lin = np.where(oval[..., None], skin_lin, bg).astype(np.float32)
    img_lin = np.clip(img_lin * float(spec.exposure_scale), 0.0, 1.0)

    # Project all 14 rigid skull landmarks
    lms = np.zeros((478, 2), dtype=np.float64)
    pts_rigid_cam = RIGID_ANCHOR_CANONICAL_XYZ @ r_cam_from_head.T + t_cam_from_head
    pts_rigid_2d = project_points_cam(
        pts_rigid_cam, intr.focal_px, intr.cx_px, intr.cy_px
    )
    for lm_id, xy in zip(RIGID_ANCHOR_INDICES, pts_rigid_2d, strict=True):
        lms[lm_id] = xy

    centers_head = _canonical_eyeball_centers_head()
    ang_map = binocular_eye_angles(
        spec.gaze_yaw_deg, spec.gaze_pitch_deg, spec.gaze_vergence_deg
    )
    ap_scales = {
        "image_left": float(spec.left_aperture_scale),
        "image_right": float(spec.right_aperture_scale),
    }
    eye_masks: dict[str, np.ndarray] = {}

    for side in EYE_SIDES:
        topo = EYE_TOPOLOGIES[side]
        c_left_h = RIGID_ANCHOR_CANONICAL_XYZ[0 if side == "image_left" else 2]
        c_right_h = RIGID_ANCHOR_CANONICAL_XYZ[1 if side == "image_left" else 3]
        c_left_2d = lms[topo.leftmost_canthus]
        c_right_2d = lms[topo.rightmost_canthus]

        # Construct realistic curved 9-point upper and lower eyelid contours in 3D head space
        ap_s = ap_scales[side]
        # Wide open eye vertical aperture ~ 0.0105 m (height ~ 38% of ~27.5 mm eye width)
        upper_arch_m = 0.0064 * ap_s
        lower_arch_m = 0.0042 * ap_s
        s_fracs = np.linspace(0.0, 1.0, len(topo.upper_lid))
        arch = np.sin(np.pi * s_fracs) ** 0.85

        up_pts_h = np.zeros((len(topo.upper_lid), 3), dtype=np.float64)
        lo_pts_h = np.zeros((len(topo.lower_lid), 3), dtype=np.float64)
        for k, sf in enumerate(s_fracs):
            base_h = (1.0 - sf) * c_left_h + sf * c_right_h
            # Lid bulges slightly forward over eyeball cornea
            z_bulge = 0.0038 * math.sin(math.pi * sf)
            up_pts_h[k] = base_h + np.array([0.0, upper_arch_m * arch[k], z_bulge])
            lo_pts_h[k] = base_h + np.array([0.0, -lower_arch_m * arch[k], z_bulge])

        up_2d = project_points_cam(
            up_pts_h @ r_cam_from_head.T + t_cam_from_head,
            intr.focal_px,
            intr.cx_px,
            intr.cy_px,
        )
        lo_2d = project_points_cam(
            lo_pts_h @ r_cam_from_head.T + t_cam_from_head,
            intr.focal_px,
            intr.cx_px,
            intr.cy_px,
        )
        # Ensure exact canthus match
        up_2d[0], up_2d[-1] = c_left_2d, c_right_2d
        lo_2d[0], lo_2d[-1] = c_left_2d, c_right_2d
        for lm_id, xy in zip(topo.upper_lid, up_2d, strict=True):
            lms[lm_id] = xy
        for lm_id, xy in zip(topo.lower_lid, lo_2d, strict=True):
            lms[lm_id] = xy

        # Exact 3D projected iris center & 4-point contour on the rotated eyeball sphere
        c_cam = r_cam_from_head @ centers_head[side] + t_cam_from_head
        r_eye = listing_rotation_from_gaze(gaze_direction_head(*ang_map[side]))
        r_cam_from_eye = r_cam_from_head @ r_eye

        iris_center_cam = c_cam + ANATOMICAL_EYEBALL_RADIUS_M * (
            r_cam_from_eye @ np.array([0.0, 0.0, 1.0])
        )
        iris_center_2d = project_points_cam(
            iris_center_cam, intr.focal_px, intr.cx_px, intr.cy_px
        )
        sin_i = math.sin(ANATOMICAL_IRIS_HALF_ANGLE_RAD)
        cos_i = math.cos(ANATOMICAL_IRIS_HALF_ANGLE_RAD)
        ring_eye = np.array(
            [
                [sin_i, 0.0, cos_i],
                [0.0, sin_i, cos_i],
                [-sin_i, 0.0, cos_i],
                [0.0, -sin_i, cos_i],
            ],
            dtype=np.float64,
        )
        ring_cam = c_cam[None, :] + ANATOMICAL_EYEBALL_RADIUS_M * (
            ring_eye @ r_cam_from_eye.T
        )
        ring_2d = project_points_cam(ring_cam, intr.focal_px, intr.cx_px, intr.cy_px)

        if spec.smear_irises and not render_clean_truth:
            # Corrupt tracked iris landmarks to mimic smeared/squashed near-blink tracking
            raw_shift = (
                spec.smear_iris_right_shift_px
                if (side == "image_right" and spec.smear_iris_right_shift_px is not None)
                else spec.smear_iris_shift_px
            )
            shift = np.asarray(raw_shift, dtype=np.float64) * float(spec.smear_severity)
            lms[topo.iris_center] = iris_center_2d + shift
            sq_x = 1.0 + 0.45 * float(spec.smear_severity)
            sq_y = 1.0 - 0.58 * float(spec.smear_severity)
            squashed = (ring_2d - iris_center_2d[None, :]) * np.array([[sq_x, sq_y]])
            lms[list(topo.iris_contour)] = iris_center_2d[None, :] + shift[None, :] + squashed
        else:
            jitter = np.asarray(
                spec.landmark_jitter_left_px
                if side == "image_left"
                else spec.landmark_jitter_right_px,
                dtype=np.float64,
            )
            lms[topo.iris_center] = iris_center_2d + jitter
            lms[list(topo.iris_contour)] = ring_2d + jitter[None, :]

        # Ray-trace the 3D eyeball inside the visible lid aperture
        spline = EyelidApertureSpline(up_2d, lo_2d)
        x0, y0, x1, y1 = spline.bounding_box(width, height, pad_px=2)
        mask_full = np.zeros((height, width), dtype=bool)
        if ap_s > 0.02 and x1 > x0 and y1 > y0:
            uu, vv = np.meshgrid(
                np.arange(x0, x1, dtype=np.float64) + 0.5,
                np.arange(y0, y1, dtype=np.float64) + 0.5,
            )
            ap_eval = spline.evaluate_grid(uu, vv, inset_px=0.0, feather_px=0.8)
            inside = ap_eval.inside_mask & (ap_eval.alpha > 0.0)
            mask_full[y0:y1, x0:x1] = inside

            rays = pixel_rays_cam(uu, vv, intr.focal_px, intr.cx_px, intr.cy_px)
            hit, _, n_cam, _ = ray_sphere_intersect(rays, c_cam, ANATOMICAL_EYEBALL_RADIUS_M)
            active = inside & hit
            if np.any(active):
                q_eye = np.einsum("ij,...j->...i", r_cam_from_eye.T, n_cam)
                albedo = _analytic_eye_albedo_linear(q_eye, ANATOMICAL_IRIS_HALF_ANGLE_RAD)
                ndotl = np.maximum(
                    0.0, np.einsum("...i,i->...", n_cam, SYNTHETIC_LIGHT_DIR_CAM)
                )
                diff_sh = (0.68 + 0.35 * ndotl).astype(np.float32)

                scale_ref = max(0.5, float(np.linalg.norm(c_right_2d - c_left_2d)) / 40.0)
                decay = 2.6 * scale_ref
                corner_dist = np.minimum(ap_eval.s_norm, 1.0 - ap_eval.s_norm)
                lid_sh = np.clip(
                    1.0
                    - 0.34 * np.exp(-np.maximum(0.0, ap_eval.dist_upper_px) / decay)
                    - 0.14 * np.exp(-corner_dist / 0.12),
                    0.28,
                    1.0,
                ).astype(np.float32)
                lit = albedo * (diff_sh * lid_sh)[..., None] * float(spec.exposure_scale)

                # Crisp corneal dome specular catchlight
                n_cornea_eye = corneal_dome_normal_eye(
                    q_eye,
                    ANATOMICAL_IRIS_HALF_ANGLE_RAD,
                    ANATOMICAL_CORNEA_CURVATURE_RATIO,
                )
                n_cornea_cam = np.einsum("ij,...j->...i", r_cam_from_eye, n_cornea_eye)
                v_cam = -rays
                h_vec = SYNTHETIC_LIGHT_DIR_CAM[None, None, :] + v_cam
                h_vec /= np.maximum(1e-8, np.linalg.norm(h_vec, axis=-1, keepdims=True))
                ndoth = np.clip(np.einsum("...i,...i->...", n_cornea_cam, h_vec), 0.0, 1.0)
                lid_vis = np.clip(
                    (ap_eval.dist_upper_px - 0.5 * scale_ref) / (2.2 * scale_ref),
                    0.0,
                    1.0,
                ).astype(np.float32)
                spec_val = (
                    float(spec.catchlight_strength) * np.power(ndoth, 220.0) * lid_vis
                ).astype(np.float32)
                eye_lin = np.clip(lit + spec_val[..., None], 0.0, 1.0)

                if spec.smear_irises and not render_clean_truth:
                    # Simulate strong horizontal/vertical smear + dark wash across aperture
                    sev = float(np.clip(spec.smear_severity, 0.0, 1.0))
                    smeared = cv2.GaussianBlur(eye_lin, (15, 7), 4.5)
                    smeared = np.clip(0.55 * smeared + 0.18, 0.0, 1.0)
                    if spec.smear_iris_only:
                        theta_s = np.arccos(np.clip(q_eye[..., 2], -1.0, 1.0))
                        u_s = np.clip(
                            (theta_s - ANATOMICAL_IRIS_HALF_ANGLE_RAD * 1.05)
                            / (ANATOMICAL_IRIS_HALF_ANGLE_RAD * 0.30),
                            0.0,
                            1.0,
                        )
                        s_w = (1.0 - u_s * u_s * (3.0 - 2.0 * u_s)).astype(np.float32) * sev
                        eye_lin = (1.0 - s_w[..., None]) * eye_lin + s_w[..., None] * smeared
                    else:
                        eye_lin = (1.0 - sev) * eye_lin + sev * smeared

                roi = img_lin[y0:y1, x0:x1]
                a = np.where(active, ap_eval.alpha, 0.0)[..., None]
                img_lin[y0:y1, x0:x1] = a * eye_lin + (1.0 - a) * roi

        # Optional genuine foreign external occluder (e.g. bright green strip crossing eye)
        if (
            not render_clean_truth
            and spec.external_occluder_side in (side, "both")
            and np.any(mask_full)
        ):
            ys_m, xs_m = np.nonzero(mask_full)
            x_min, x_max = int(np.min(xs_m)), int(np.max(xs_m))
            cut_x = x_min + int(round((x_max - x_min + 1) * float(spec.occluder_fraction)))
            occ_box = mask_full & (np.arange(width)[None, :] <= cut_x)
            occ_lin = np.array(spec.occluder_rgb_u8, dtype=np.float32) / 255.0
            occ_lin = np.power(occ_lin, 2.2)
            img_lin[occ_box] = occ_lin

        eye_masks[side] = mask_full

    rgb_u8 = linear_to_uint8_srgb(img_lin)

    # Embed a tiny deterministic frame tag in top-left 2 pixels (strictly outside eyes)
    # so SequenceSyntheticTracker can match Pass 1 and Pass 2 frames unambiguously.
    rgb_u8[0, 0] = np.array(
        [spec.frame_tag & 255, (spec.frame_tag >> 8) & 255, 173], dtype=np.uint8
    )

    # Build MediaPipe-convention 4x4 face transform (OpenGL camera space)
    r_gl = R_CAM_FROM_HEAD_NEUTRAL.T @ r_cam_from_head
    if abs(spec.corrupt_mp_pose_deg) > 1e-6:
        r_bad = head_rotation_from_euler_deg(spec.corrupt_mp_pose_deg, 0.0, 0.0)
        r_gl = R_CAM_FROM_HEAD_NEUTRAL.T @ (r_bad @ R_CAM_FROM_HEAD_NEUTRAL.T @ r_cam_from_head)
    mp_mat = np.eye(4, dtype=np.float64)
    mp_mat[:3, :3] = r_gl
    mp_mat[:3, 3] = np.array([0.0, 0.0, -spec.depth_m * 100.0])

    if spec.corrupt_canthus_order:
        lms[33], lms[133] = lms[133].copy(), lms[33].copy()
    if spec.corrupt_nan:
        lms[33] = np.array([np.nan, np.nan])

    if spec.face_count != 1:
        det = RawFaceDetection(
            face_count=spec.face_count,
            landmarks_2d=None,
            mp_transform_4x4=None,
            blendshapes=None,
        )
    else:
        bs = {
            "eyeBlinkRight": float(np.clip(1.0 - spec.left_aperture_scale, 0.0, 1.0)),
            "eyeBlinkLeft": float(np.clip(1.0 - spec.right_aperture_scale, 0.0, 1.0)),
        }
        det = RawFaceDetection(
            face_count=1,
            landmarks_2d=lms,
            mp_transform_4x4=mp_mat,
            blendshapes=bs,
        )

    return rgb_u8, det, eye_masks


class DictSyntheticTracker:
    """Deterministic test ``FaceTracker`` keyed by embedded frame tag or image shape."""

    def __init__(
        self,
        detections_by_tag: dict[int, RawFaceDetection],
        *,
        sha256: str = "synthetic_test_landmarker_sha256",
    ) -> None:
        self._by_tag = dict(detections_by_tag)
        self._sha256 = sha256

    @property
    def landmarker_sha256(self) -> str | None:
        return self._sha256

    def detect(self, rgb_u8: np.ndarray) -> RawFaceDetection:
        # Recover embedded tag from pixel (0, 0); tolerate minor H.264 quantization via nearest tag
        r, g = int(rgb_u8[0, 0, 0]), int(rgb_u8[0, 0, 1])
        tag = r | (g << 8)
        if tag in self._by_tag:
            return self._by_tag[tag]
        # Nearest tag fallback after lossy MP4 encoding
        best_tag = min(self._by_tag, key=lambda k: abs(k - tag))
        return self._by_tag[best_tag]


class SequentialSyntheticTracker:
    """Deterministic test ``FaceTracker`` returning detections by call sequence (supports multi-pass)."""

    def __init__(
        self,
        neutral_det: RawFaceDetection,
        clip_dets: Sequence[RawFaceDetection],
        *,
        neutral_shape_hw: tuple[int, int] = (720, 1280),
        sha256: str = "synthetic_test_landmarker_sha256",
    ) -> None:
        self._neutral_det = neutral_det
        self._neutral_hw = neutral_shape_hw
        self._clip_dets = list(clip_dets)
        self._clip_cursor = 0
        self._sha256 = sha256

    @property
    def landmarker_sha256(self) -> str | None:
        return self._sha256

    def detect(self, rgb_u8: np.ndarray) -> RawFaceDetection:
        if rgb_u8.shape[:2] == self._neutral_hw:
            return self._neutral_det
        if not self._clip_dets:
            return self._neutral_det
        det = self._clip_dets[self._clip_cursor % len(self._clip_dets)]
        self._clip_cursor += 1
        return det


def write_synthetic_mp4(
    output_path: Path,
    frames_rgb: Sequence[np.ndarray],
    *,
    fps_num: int = 25,
    fps_den: int = 1,
    video_track_timescale: int = 12800,
    include_audio: bool = True,
    audio_sample_rate: int = 48_000,
) -> Path:
    """Encode synthetic RGB frames (+ optional 48 kHz sine audio) to MP4 via ffmpeg."""
    if not frames_rgb:
        raise ValueError("frames_rgb cannot be empty")
    h, w = frames_rgb[0].shape[:2]
    n = len(frames_rgb)
    duration_s = float(n * fps_den) / float(fps_num)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps_num}/{fps_den}",
        "-i",
        "-",
    ]
    if include_audio:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:sample_rate={audio_sample_rate}:duration={duration_s:.6f}",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:a",
                "aac",
                "-ar",
                str(audio_sample_rate),
                "-b:a",
                "128k",
            ]
        )
    cmd.extend(
        [
            "-vf",
            "scale=out_color_matrix=bt709",
            "-colorspace",
            "bt709",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-r",
            f"{fps_num}/{fps_den}",
            "-video_track_timescale",
            str(video_track_timescale),
            "-movie_timescale",
            str(audio_sample_rate),
            "-movflags",
            "+faststart",
            str(out),
        ]
    )
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for frame in frames_rgb:
        proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Failed to write synthetic MP4 (exit {rc})")
    return out
