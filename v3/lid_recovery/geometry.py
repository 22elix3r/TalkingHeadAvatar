"""Stable-anchor periocular geometry, brow/cheek protection masks, and non-lid skin descriptors."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import cv2
import numpy as np

from .contracts import (
    CANTHUS_ANCHOR_SLICE,
    EYE_SIDES,
    EYE_TOPOLOGIES,
    EyeTopology,
    MP_LIP_LOWER,
    MP_LIP_UPPER,
    MP_MOUTH_LEFT_IMG,
    MP_MOUTH_RIGHT_IMG,
    MP_NOSE_BRIDGE,
    MP_NOSE_DORSUM_UPPER,
    OcularFrameRecord,
    RIGID_ANCHOR_INDICES,
    RIGID_ANCHOR_WEIGHTS,
    RecoveryConfig,
)
from .tracking import RawFaceDetection

RING_THUMB_H: int = 24
RING_THUMB_W: int = 64


_SRGB_U8_TO_LINEAR_LUT: np.ndarray = (
    lambda s: np.where(s <= 0.04045, s / 12.92, np.power((s + 0.055) / 1.055, 2.4)).astype(
        np.float32
    )
)(np.arange(256, dtype=np.float32) * (1.0 / 255.0))


def srgb_u8_to_linear(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB image to float32 linear light [0, 1] via IEC 61966-2-1."""
    arr = np.asarray(rgb_u8)
    if arr.dtype == np.uint8:
        return _SRGB_U8_TO_LINEAR_LUT[arr]
    s = arr.astype(np.float32) * (1.0 / 255.0)
    return np.where(s <= 0.04045, s / 12.92, np.power((s + 0.055) / 1.055, 2.4)).astype(
        np.float32
    )


def linear_to_srgb_u8(rgb_lin: np.ndarray) -> np.ndarray:
    """Convert float32 linear light [0, 1] to uint8 sRGB via exact IEC 61966-2-1."""
    lin = np.clip(np.asarray(rgb_lin, dtype=np.float32), 0.0, 1.0)
    s = np.where(
        lin <= 0.0031308,
        12.92 * lin,
        1.055 * np.power(np.maximum(lin, 0.0031308), 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.rint(s * 255.0), 0.0, 255.0).astype(np.uint8)


def rgb_u8_to_cie_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image to float32 CIE Lab (L in [0, 100], a/b in [-128, 127])."""
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb_u8, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    lab_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = np.empty_like(lab_u8, dtype=np.float32)
    out[..., 0] = lab_u8[..., 0] * (100.0 / 255.0)
    out[..., 1] = lab_u8[..., 1] - 128.0
    out[..., 2] = lab_u8[..., 2] - 128.0
    return out


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return np.array([1.0, 0.0], dtype=np.float64)
    return (v / n).astype(np.float64)


def _points_populated(pts: np.ndarray, width: int, height: int) -> bool:
    if not np.isfinite(pts).all():
        return False
    # Treat all-zero unset landmark slots in minimal synthetic fixtures as unpopulated
    if float(np.max(np.abs(pts))) < 1e-3:
        return False
    return bool(
        np.all(pts[:, 0] >= -0.1 * width)
        and np.all(pts[:, 0] <= 1.1 * width)
        and np.all(pts[:, 1] >= -0.1 * height)
        and np.all(pts[:, 1] <= 1.1 * height)
    )


def _order_along_axis(pts: np.ndarray, axis_unit: np.ndarray) -> np.ndarray:
    proj = pts @ axis_unit
    order = np.argsort(proj)
    return pts[order]


@dataclass(frozen=True)
class EyeGeometry:
    """Per-eye landmark geometry, brow/cheek barriers, and image-space sharpness."""

    side: str
    leftmost_canthus_xy: np.ndarray  # (2,)
    rightmost_canthus_xy: np.ndarray  # (2,)
    outer_canthus_xy: np.ndarray  # (2,)
    inner_canthus_xy: np.ndarray  # (2,)
    eye_width_px: float
    upper_lid_xy: np.ndarray  # (9, 2) ordered left->right
    lower_lid_xy: np.ndarray  # (9, 2) ordered left->right
    aperture_px: float
    iris_center_xy: np.ndarray  # (2,)
    brow_barrier_xy: np.ndarray  # (M, 2) lower brow margin ordered left->right
    brow_upper_xy: np.ndarray  # (K, 2) upper brow arch ordered left->right
    cheek_anchor_xy: np.ndarray  # (2,)
    sharpness_score: float | None


@dataclass(frozen=True)
class ExpressionDescriptor:
    """Scale-normalized upper-face expression descriptor for donor compatibility matching."""

    brow_height_left_norm: float
    brow_height_right_norm: float
    cheek_dist_left_norm: float
    cheek_dist_right_norm: float
    mouth_width_norm: float | None
    lip_gap_norm: float | None
    expressive_closure_score: float


@dataclass(frozen=True)
class PeriocularLightingDescriptor:
    """Illumination and color descriptor measured strictly on stable non-lid periocular skin."""

    left_ring_lab: tuple[float, float, float]
    right_ring_lab: tuple[float, float, float]
    mean_ring_lab: tuple[float, float, float]
    lr_luma_diff: float  # right_L - left_L
    tb_luma_diff: float  # sub-brow L - infraorbital L
    ring_luma_std: float
    ring_thumb_lab: np.ndarray | None  # (RING_THUMB_H, RING_THUMB_W, 3) float32
    ring_thumb_mask: np.ndarray | None  # (RING_THUMB_H, RING_THUMB_W) bool


@dataclass(frozen=True)
class FrameGeometry:
    """Extracted stable-anchor orbital geometry, expression, and skin lighting for one frame."""

    frame_index: int
    trusted: bool
    failure_reason: str | None
    width: int
    height: int
    outer_canthus_span_px: float = 0.0
    face_x_unit: np.ndarray | None = None
    face_y_down_unit: np.ndarray | None = None
    nasal_midline_origin: np.ndarray | None = None
    nasal_midline_dir: np.ndarray | None = None
    rigid_anchors_xy: np.ndarray | None = None  # (len(RIGID_ANCHOR_INDICES), 2)
    rigid_anchor_valid: np.ndarray | None = None  # (len(RIGID_ANCHOR_INDICES),) bool
    eyes: Mapping[str, EyeGeometry] | None = None
    expression: ExpressionDescriptor | None = None
    lighting: PeriocularLightingDescriptor | None = None


@dataclass(frozen=True)
class EyeAnchorTransform:
    """Per-eye canthus-locked affine transform derived from rigid skull anchors."""

    side: str
    affine_2x3: np.ndarray  # maps donor pixel -> target pixel
    scale_x: float
    scale_y: float
    anisotropy: float
    shear: float
    rotation_deg: float


@dataclass(frozen=True)
class BinocularAnchorFit:
    """Rigid skull + per-eye stable-anchor alignment from a donor frame to a target frame."""

    valid: bool
    failure_reason: str | None
    skull_affine_2x3: np.ndarray | None
    skull_residual_px: float
    skull_residual_norm: float
    canthus_residual_px: float
    canthus_residual_norm: float
    eye_transforms: Mapping[str, EyeAnchorTransform] | None
    max_scale_dev: float
    max_anisotropy_dev: float
    max_shear_abs: float


@dataclass(frozen=True)
class RgbPatch:
    """Cropped RGB24 image patch anchored at integer top-left coordinates (x0, y0) in full frame."""

    x0: int
    y0: int
    rgb_u8: np.ndarray  # (H_patch, W_patch, 3) uint8
    full_width: int
    full_height: int

    @property
    def x1(self) -> int:
        return self.x0 + int(self.rgb_u8.shape[1])

    @property
    def y1(self) -> int:
        return self.y0 + int(self.rgb_u8.shape[0])

    def slice_roi_u8(self, rx0: int, ry0: int, rx1: int, ry1: int) -> np.ndarray:
        """Return exact uint8 ROI [ry0:ry1, rx0:rx1] in full-image coordinates."""
        if rx0 >= self.x0 and ry0 >= self.y0 and rx1 <= self.x1 and ry1 <= self.y1:
            return self.rgb_u8[ry0 - self.y0 : ry1 - self.y0, rx0 - self.x0 : rx1 - self.x0]
        # Safe replicate fallback only if an extreme ROI extends past patch bounds
        h_roi = max(1, ry1 - ry0)
        w_roi = max(1, rx1 - rx0)
        yy = np.clip(np.arange(ry0, ry1) - self.y0, 0, self.rgb_u8.shape[0] - 1)
        xx = np.clip(np.arange(rx0, rx1) - self.x0, 0, self.rgb_u8.shape[1] - 1)
        return self.rgb_u8[np.ix_(yy, xx)].reshape((h_roi, w_roi, 3))


def as_rgb_patch(img_or_patch: np.ndarray | RgbPatch) -> RgbPatch:
    """Normalize a full RGB frame ndarray or an existing RgbPatch into an RgbPatch."""
    if isinstance(img_or_patch, RgbPatch):
        return img_or_patch
    arr = np.asarray(img_or_patch, dtype=np.uint8)
    return RgbPatch(
        x0=0,
        y0=0,
        rgb_u8=arr,
        full_width=int(arr.shape[1]),
        full_height=int(arr.shape[0]),
    )


def extract_periocular_patch(
    rgb_u8: np.ndarray,
    geom: FrameGeometry,
) -> RgbPatch | None:
    """Extract a lightweight periocular RGB crop wide enough for bit-exact eye warping & seam fits."""
    if not geom.trusted or geom.eyes is None:
        return None
    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    el = geom.eyes["image_left"]
    er = geom.eyes["image_right"]
    pts = np.vstack(
        [
            el.upper_lid_xy,
            el.lower_lid_xy,
            er.upper_lid_xy,
            er.lower_lid_xy,
            el.brow_upper_xy,
            er.brow_upper_xy,
            el.cheek_anchor_xy[None, :],
            er.cheek_anchor_xy[None, :],
        ]
    )
    # Generous padding (~1.95x eye width) ensures warped donor ROIs stay strictly inside the crop
    pad = max(32, int(math.ceil(0.65 * geom.outer_canthus_span_px)))
    x0 = max(0, int(math.floor(float(np.min(pts[:, 0])))) - pad)
    y0 = max(0, int(math.floor(float(np.min(pts[:, 1])))) - pad)
    x1 = min(w, int(math.ceil(float(np.max(pts[:, 0])))) + pad + 1)
    y1 = min(h, int(math.ceil(float(np.max(pts[:, 1])))) + pad + 1)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None
    return RgbPatch(
        x0=x0,
        y0=y0,
        rgb_u8=np.ascontiguousarray(rgb_u8[y0:y1, x0:x1], dtype=np.uint8),
        full_width=w,
        full_height=h,
    )


@dataclass(frozen=True)
class EyePeriocularMasks:
    """Strictly brow/cheek-protected periocular masks in integer ROI coordinates."""

    side: str
    x0: int
    y0: int
    x1: int
    y1: int
    brow_zone_mask: np.ndarray  # bool (H_roi, W_roi)
    cheek_zone_mask: np.ndarray  # bool (H_roi, W_roi)
    safe_orbital_mask: np.ndarray  # bool (H_roi, W_roi)
    donor_aperture_mask: np.ndarray  # bool (H_roi, W_roi)
    target_aperture_mask: np.ndarray  # bool (H_roi, W_roi)
    target_closed_lid_mask: np.ndarray  # bool (H_roi, W_roi)
    core_mask: np.ndarray  # bool (H_roi, W_roi) where alpha == 1.0 (anti-ghost / anti-double-iris lock)
    outer_mask: np.ndarray  # bool (H_roi, W_roi) full support where alpha > 0
    ring_mask: np.ndarray  # bool (H_roi, W_roi) surrounding stable skin for photometric fit
    alpha: np.ndarray  # float32 (H_roi, W_roi) in [0, 1], 0 strictly outside outer_mask
    aperture_inside_safe_fraction: float
    brow_cheek_intrusion: bool


def _compute_eye_sharpness(
    rgb_u8: np.ndarray,
    upper_lid: np.ndarray,
    lower_lid: np.ndarray,
) -> float | None:
    """Exposure-normalized gradient sharpness strictly inside an eye's palpebral contour."""
    h, w = rgb_u8.shape[:2]
    poly = np.vstack([upper_lid, lower_lid[::-1]])
    x0 = max(0, int(math.floor(float(np.min(poly[:, 0])))) - 2)
    y0 = max(0, int(math.floor(float(np.min(poly[:, 1])))) - 2)
    x1 = min(w, int(math.ceil(float(np.max(poly[:, 0])))) + 3)
    y1 = min(h, int(math.ceil(float(np.max(poly[:, 1])))) + 3)
    if (x1 - x0) < 5 or (y1 - y0) < 4:
        return None

    patch = rgb_u8[y0:y1, x0:x1].astype(np.float32)
    lum = 0.2126 * patch[..., 0] + 0.7152 * patch[..., 1] + 0.0722 * patch[..., 2]
    mask = np.zeros(lum.shape, dtype=np.uint8)
    poly_local = np.rint(poly - np.array([x0, y0], dtype=np.float64)).astype(np.int32)
    cv2.fillPoly(mask, [poly_local], 255)
    if int(np.count_nonzero(mask)) >= 32:
        mask = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    inside = mask > 0
    if int(np.count_nonzero(inside)) < 10:
        return None
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    mean_lum = max(18.0, float(np.mean(lum[inside])))
    return float(np.percentile(grad[inside], 85)) / mean_lum


def _build_brow_barrier_curve(
    lms: np.ndarray,
    topo: EyeTopology,
    eye_mid: np.ndarray,
    eye_width_px: float,
    face_x_unit: np.ndarray,
    face_y_down_unit: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (lower_brow_barrier_xy, upper_brow_arch_xy) strictly above the eye."""
    prim = lms[list(topo.brow_primary)]
    up_all = lms[list(topo.brow_upper)]
    lo_all = lms[list(topo.brow_lower)]

    if _points_populated(up_all, width, height):
        upper_curve = _order_along_axis(up_all.copy(), face_x_unit)
    elif _points_populated(prim, width, height):
        upper_curve = _order_along_axis(prim.copy(), face_x_unit)
    else:
        # Conservative fallback strictly above the eye if a synthetic tracker omitted brow indices
        c_l = lms[topo.leftmost_canthus]
        c_r = lms[topo.rightmost_canthus]
        upper_curve = np.array(
            [
                c_l - face_y_down_unit * (0.62 * eye_width_px),
                eye_mid - face_y_down_unit * (0.72 * eye_width_px),
                c_r - face_y_down_unit * (0.62 * eye_width_px),
            ],
            dtype=np.float64,
        )

    # Check if lower-brow margin landmarks are genuinely populated and lie above eye midpoint
    lo_valid = _points_populated(lo_all, width, height)
    if lo_valid:
        lo_above = float(np.mean((eye_mid[None, :] - lo_all) @ face_y_down_unit))
        if lo_above < 0.15 * eye_width_px:
            lo_valid = False
    if lo_valid:
        lower_curve = _order_along_axis(lo_all.copy(), face_x_unit)
    else:
        # Offset primary/upper brow curve downward by standard brow half-thickness
        lower_curve = upper_curve + face_y_down_unit[None, :] * (0.16 * eye_width_px)

    return lower_curve, upper_curve


def _extract_lighting_descriptor(
    rgb_u8: np.ndarray,
    eyes: Mapping[str, EyeGeometry],
    face_x_unit: np.ndarray,
    face_y_down_unit: np.ndarray,
    span_px: float,
) -> PeriocularLightingDescriptor:
    """Measure illumination/color strictly on stable non-lid periocular skin."""
    h, w = rgb_u8.shape[:2]
    lab = rgb_u8_to_cie_lab(rgb_u8)

    # Construct canonical eye-aligned orbital band affine mapping image -> (64, 24)
    el = eyes["image_left"]
    er = eyes["image_right"]
    c_mid = 0.5 * (el.outer_canthus_xy + er.outer_canthus_xy)
    half_w = 0.72 * span_px
    half_h = 0.27 * span_px

    src_tri = np.array(
        [
            c_mid - face_x_unit * half_w - face_y_down_unit * half_h,
            c_mid + face_x_unit * half_w - face_y_down_unit * half_h,
            c_mid - face_x_unit * half_w + face_y_down_unit * half_h,
        ],
        dtype=np.float32,
    )
    dst_tri = np.array(
        [
            [0.0, 0.0],
            [float(RING_THUMB_W - 1), 0.0],
            [0.0, float(RING_THUMB_H - 1)],
        ],
        dtype=np.float32,
    )
    mat = cv2.getAffineTransform(src_tri, dst_tri)
    thumb_lab = cv2.warpAffine(
        lab,
        mat,
        (RING_THUMB_W, RING_THUMB_H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)

    # Mask out the moving eyelid apertures & brow/cheek edges in canonical thumbnail space
    valid_mask = np.ones((RING_THUMB_H, RING_THUMB_W), dtype=np.uint8) * 255
    valid_mask[:2, :] = 0
    valid_mask[-2:, :] = 0
    valid_mask[:, :2] = 0
    valid_mask[:, -2:] = 0

    for side in EYE_SIDES:
        eg = eyes[side]
        # Mask out expanded orbital lid ellipse centered on canthus midpoint
        pts = np.vstack([eg.upper_lid_xy, eg.lower_lid_xy[::-1]])
        pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
        pts_t = (pts_h @ mat.T).astype(np.float64)
        cx_t = float(np.mean(pts_t[:, 0]))
        cy_t = float(np.mean(pts_t[:, 1]))
        rx_t = max(4.0, 0.55 * float(np.max(pts_t[:, 0]) - np.min(pts_t[:, 0])) + 2.0)
        ry_t = max(4.0, 0.28 * rx_t + 3.0)
        cv2.ellipse(
            valid_mask,
            (int(round(cx_t)), int(round(cy_t))),
            (int(round(rx_t)), int(round(ry_t))),
            0.0,
            0.0,
            360.0,
            0,
            thickness=-1,
        )

    mask_bool = valid_mask > 0
    if int(np.count_nonzero(mask_bool)) < 40:
        mask_bool = np.ones((RING_THUMB_H, RING_THUMB_W), dtype=bool)

    left_half = mask_bool.copy()
    left_half[:, RING_THUMB_W // 2 :] = False
    right_half = mask_bool.copy()
    right_half[:, : RING_THUMB_W // 2] = False
    top_half = mask_bool.copy()
    top_half[RING_THUMB_H // 2 :, :] = False
    bot_half = mask_bool.copy()
    bot_half[: RING_THUMB_H // 2, :] = False

    def _mean_lab(m: np.ndarray) -> tuple[float, float, float]:
        if int(np.count_nonzero(m)) == 0:
            vals = thumb_lab[mask_bool]
        else:
            vals = thumb_lab[m]
        mu = np.mean(vals, axis=0)
        return (float(mu[0]), float(mu[1]), float(mu[2]))

    l_lab = _mean_lab(left_half)
    r_lab = _mean_lab(right_half)
    m_lab = _mean_lab(mask_bool)
    t_lab = _mean_lab(top_half)
    b_lab = _mean_lab(bot_half)
    luma_std = float(np.std(thumb_lab[mask_bool, 0]))

    # Sanity guard for tiny/corrupt images
    if h < 16 or w < 16:
        return PeriocularLightingDescriptor(
            left_ring_lab=m_lab,
            right_ring_lab=m_lab,
            mean_ring_lab=m_lab,
            lr_luma_diff=0.0,
            tb_luma_diff=0.0,
            ring_luma_std=luma_std,
            ring_thumb_lab=None,
            ring_thumb_mask=None,
        )

    return PeriocularLightingDescriptor(
        left_ring_lab=l_lab,
        right_ring_lab=r_lab,
        mean_ring_lab=m_lab,
        lr_luma_diff=float(r_lab[0] - l_lab[0]),
        tb_luma_diff=float(t_lab[0] - b_lab[0]),
        ring_luma_std=luma_std,
        ring_thumb_lab=thumb_lab,
        ring_thumb_mask=mask_bool,
    )


def extract_frame_geometry(
    frame_index: int,
    rgb_u8: np.ndarray,
    detection: RawFaceDetection,
    ocular_rec: OcularFrameRecord,
    cfg: RecoveryConfig,
) -> FrameGeometry:
    """Validate single-face landmarks and extract stable-anchor periocular geometry & descriptors."""
    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    if detection.face_count != 1 or detection.landmarks_2d is None:
        reason = "no_face_detected" if detection.face_count == 0 else "multiple_faces_detected"
        return FrameGeometry(
            frame_index=frame_index,
            trusted=False,
            failure_reason=reason,
            width=w,
            height=h,
        )

    lms = np.asarray(detection.landmarks_2d, dtype=np.float64)
    if lms.ndim != 2 or lms.shape[0] < 478 or lms.shape[1] != 2:
        return FrameGeometry(
            frame_index=frame_index,
            trusted=False,
            failure_reason="invalid_landmark_shape",
            width=w,
            height=h,
        )

    # Validate the 4 core canthi and upper nasal bridge anchors
    core_ids = [33, 133, 362, 263, MP_NOSE_BRIDGE, MP_NOSE_DORSUM_UPPER]
    core_pts = lms[core_ids]
    if not np.isfinite(core_pts).all():
        return FrameGeometry(
            frame_index=frame_index,
            trusted=False,
            failure_reason="nonfinite_canthus_landmarks",
            width=w,
            height=h,
        )
    margin = float(cfg.border_margin_px)
    canthi = lms[[33, 133, 362, 263]]
    if (
        float(np.min(canthi[:, 0])) < margin
        or float(np.max(canthi[:, 0])) > w - 1 - margin
        or float(np.min(canthi[:, 1])) < margin
        or float(np.max(canthi[:, 1])) > h - 1 - margin
    ):
        return FrameGeometry(
            frame_index=frame_index,
            trusted=False,
            failure_reason="canthi_near_image_border",
            width=w,
            height=h,
        )

    span_vec = lms[263] - lms[33]
    span_px = float(np.linalg.norm(span_vec))
    if span_px < cfg.min_canthus_span_px:
        return FrameGeometry(
            frame_index=frame_index,
            trusted=False,
            failure_reason="degenerate_canthus_span",
            width=w,
            height=h,
        )

    face_x = span_vec / span_px
    # Image coordinates: +x right, +y down => downward perpendicular to face_x is (-face_x[1], face_x[0])
    face_y_down = np.array([-face_x[1], face_x[0]], dtype=np.float64)
    if face_y_down[1] < 0.0:
        face_y_down = -face_y_down

    # Strictly verify monotonic left-to-right canthus ordering: 33 < 133 < 362 < 263 along face_x
    c_proj = canthi @ face_x
    if not (c_proj[0] < c_proj[1] < c_proj[2] < c_proj[3]):
        return FrameGeometry(
            frame_index=frame_index,
            trusted=False,
            failure_reason="corrupted_canthus_ordering",
            width=w,
            height=h,
        )

    # Rigid anchors (mark which auxiliary anchors like temples/forehead are validly populated)
    rigid_xy = lms[list(RIGID_ANCHOR_INDICES)].copy()
    rigid_valid = np.ones(len(RIGID_ANCHOR_INDICES), dtype=bool)
    for k, pt in enumerate(rigid_xy):
        if (
            not np.isfinite(pt).all()
            or (k >= 4 and float(np.linalg.norm(pt)) < 1e-3)
            or pt[0] < -0.15 * w
            or pt[0] > 1.15 * w
            or pt[1] < -0.15 * h
            or pt[1] > 1.15 * h
        ):
            rigid_valid[k] = False
    if int(np.count_nonzero(rigid_valid[:6])) < 5:
        return FrameGeometry(
            frame_index=frame_index,
            trusted=False,
            failure_reason="missing_core_rigid_anchors",
            width=w,
            height=h,
        )

    # Nasal midline separating image-left and image-right eye sockets
    inner_mid = 0.5 * (lms[133] + lms[362])
    bridge_pt = lms[MP_NOSE_BRIDGE]
    dorsum_pt = lms[MP_NOSE_DORSUM_UPPER]
    mid_dir = dorsum_pt - bridge_pt
    if float(np.linalg.norm(mid_dir)) < 2.0:
        mid_dir = face_y_down.copy()
    else:
        mid_dir = _unit_vec(mid_dir)
        if float(np.dot(mid_dir, face_y_down)) < 0.0:
            mid_dir = -mid_dir

    eyes: dict[str, EyeGeometry] = {}
    for side in EYE_SIDES:
        topo = EYE_TOPOLOGIES[side]
        up_xy = lms[list(topo.upper_lid)].copy()
        lo_xy = lms[list(topo.lower_lid)].copy()
        if not (np.isfinite(up_xy).all() and np.isfinite(lo_xy).all()):
            return FrameGeometry(
                frame_index=frame_index,
                trusted=False,
                failure_reason=f"nonfinite_lid_landmarks_{side}",
                width=w,
                height=h,
            )
        c_left = lms[topo.leftmost_canthus].copy()
        c_right = lms[topo.rightmost_canthus].copy()
        eye_w = float(np.linalg.norm(c_right - c_left))
        if eye_w < 6.0:
            return FrameGeometry(
                frame_index=frame_index,
                trusted=False,
                failure_reason=f"degenerate_eye_width_{side}",
                width=w,
                height=h,
            )
        eye_mid = 0.5 * (c_left + c_right)
        mid_idx = len(topo.upper_lid) // 2
        aperture_px = max(
            0.0, float(np.dot(lo_xy[mid_idx] - up_xy[mid_idx], face_y_down))
        )
        iris_xy = lms[topo.iris_center].copy()
        if not np.isfinite(iris_xy).all() or float(np.linalg.norm(iris_xy)) < 1e-3:
            iris_xy = eye_mid.copy()

        brow_lo, brow_up = _build_brow_barrier_curve(
            lms, topo, eye_mid, eye_w, face_x, face_y_down, w, h
        )
        cheek_pt = lms[topo.cheek_anchor].copy()
        if (
            not _points_populated(cheek_pt[None, :], w, h)
            or float(np.dot(cheek_pt - eye_mid, face_y_down)) < 0.25 * eye_w
        ):
            cheek_pt = eye_mid + face_y_down * (0.85 * eye_w)

        sharp = _compute_eye_sharpness(rgb_u8, up_xy, lo_xy)
        eyes[side] = EyeGeometry(
            side=side,
            leftmost_canthus_xy=c_left,
            rightmost_canthus_xy=c_right,
            outer_canthus_xy=lms[topo.outer_canthus].copy(),
            inner_canthus_xy=lms[topo.inner_canthus].copy(),
            eye_width_px=eye_w,
            upper_lid_xy=up_xy,
            lower_lid_xy=lo_xy,
            aperture_px=aperture_px,
            iris_center_xy=iris_xy,
            brow_barrier_xy=brow_lo,
            brow_upper_xy=brow_up,
            cheek_anchor_xy=cheek_pt,
            sharpness_score=sharp,
        )

    # Scale-normalized expression descriptor (brow elevation, cheek proximity, optional mouth cues)
    el, er = eyes["image_left"], eyes["image_right"]
    el_mid = 0.5 * (el.leftmost_canthus_xy + el.rightmost_canthus_xy)
    er_mid = 0.5 * (er.leftmost_canthus_xy + er.rightmost_canthus_xy)
    brow_h_l = float(np.mean((el_mid[None, :] - el.brow_upper_xy) @ face_y_down)) / span_px
    brow_h_r = float(np.mean((er_mid[None, :] - er.brow_upper_xy) @ face_y_down)) / span_px
    cheek_d_l = float(np.dot(el.cheek_anchor_xy - el_mid, face_y_down)) / span_px
    cheek_d_r = float(np.dot(er.cheek_anchor_xy - er_mid, face_y_down)) / span_px

    mouth_pts = lms[[MP_MOUTH_LEFT_IMG, MP_MOUTH_RIGHT_IMG, MP_LIP_UPPER, MP_LIP_LOWER]]
    if _points_populated(mouth_pts, w, h):
        mouth_w_norm: float | None = float(np.linalg.norm(mouth_pts[1] - mouth_pts[0])) / span_px
        lip_gap_norm: float | None = float(np.linalg.norm(mouth_pts[3] - mouth_pts[2])) / span_px
    else:
        mouth_w_norm = None
        lip_gap_norm = None

    expr = ExpressionDescriptor(
        brow_height_left_norm=brow_h_l,
        brow_height_right_norm=brow_h_r,
        cheek_dist_left_norm=cheek_d_l,
        cheek_dist_right_norm=cheek_d_r,
        mouth_width_norm=mouth_w_norm,
        lip_gap_norm=lip_gap_norm,
        expressive_closure_score=ocular_rec.raw_expressive_closure_score,
    )
    lighting = _extract_lighting_descriptor(rgb_u8, eyes, face_x, face_y_down, span_px)

    return FrameGeometry(
        frame_index=frame_index,
        trusted=True,
        failure_reason=None,
        width=w,
        height=h,
        outer_canthus_span_px=span_px,
        face_x_unit=face_x,
        face_y_down_unit=face_y_down,
        nasal_midline_origin=inner_mid,
        nasal_midline_dir=mid_dir,
        rigid_anchors_xy=rigid_xy,
        rigid_anchor_valid=rigid_valid,
        eyes=eyes,
        expression=expr,
        lighting=lighting,
    )


def _fit_weighted_affine_irls(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    weights: np.ndarray,
    *,
    huber_delta_px: float = 2.0,
    iters: int = 5,
) -> np.ndarray | None:
    """Solve Huber-IRLS weighted 2D affine mapping src_pts (N, 2) -> dst_pts (N, 2)."""
    n = len(src_pts)
    if n < 3:
        return None
    x_mat = np.hstack([src_pts, np.ones((n, 1), dtype=np.float64)])  # (N, 3)
    w_cur = np.asarray(weights, dtype=np.float64).copy()
    affine = np.zeros((2, 3), dtype=np.float64)

    for _ in range(max(1, iters)):
        sw = np.sqrt(np.maximum(w_cur, 1e-8))[:, None]
        a_w = x_mat * sw
        bx_w = dst_pts[:, 0] * sw[:, 0]
        by_w = dst_pts[:, 1] * sw[:, 0]
        try:
            px, _, rank_x, _ = np.linalg.lstsq(a_w, bx_w, rcond=None)
            py, _, rank_y, _ = np.linalg.lstsq(a_w, by_w, rcond=None)
        except np.linalg.LinAlgError:
            return None
        if rank_x < 3 or rank_y < 3:
            return None
        affine[0] = px
        affine[1] = py
        if not np.isfinite(affine).all():
            return None
        pred = x_mat @ affine.T
        err = np.linalg.norm(pred - dst_pts, axis=1)
        huber_w = np.where(err <= huber_delta_px, 1.0, huber_delta_px / np.maximum(err, 1e-6))
        w_cur = weights * huber_w
    return affine


def fit_donor_to_target_geometry(
    donor: FrameGeometry,
    target: FrameGeometry,
    cfg: RecoveryConfig,
) -> BinocularAnchorFit:
    """Fit stable-anchor rigid skull + canthus-locked per-eye orbital affines (donor -> target).

    Strictly excludes moving eyelid, brow, cheek, and mouth landmarks so blinking and speech
    cannot distort orbital geometry.
    """
    if (
        not donor.trusted
        or not target.trusted
        or donor.rigid_anchors_xy is None
        or target.rigid_anchors_xy is None
        or donor.rigid_anchor_valid is None
        or target.rigid_anchor_valid is None
        or donor.eyes is None
        or target.eyes is None
    ):
        return BinocularAnchorFit(
            valid=False,
            failure_reason="untrusted_geometry",
            skull_affine_2x3=None,
            skull_residual_px=float("inf"),
            skull_residual_norm=float("inf"),
            canthus_residual_px=float("inf"),
            canthus_residual_norm=float("inf"),
            eye_transforms=None,
            max_scale_dev=float("inf"),
            max_anisotropy_dev=float("inf"),
            max_shear_abs=float("inf"),
        )

    both_valid = donor.rigid_anchor_valid & target.rigid_anchor_valid
    if int(np.count_nonzero(both_valid[:4])) < 4 or int(np.count_nonzero(both_valid)) < 5:
        return BinocularAnchorFit(
            valid=False,
            failure_reason="insufficient_shared_rigid_anchors",
            skull_affine_2x3=None,
            skull_residual_px=float("inf"),
            skull_residual_norm=float("inf"),
            canthus_residual_px=float("inf"),
            canthus_residual_norm=float("inf"),
            eye_transforms=None,
            max_scale_dev=float("inf"),
            max_anisotropy_dev=float("inf"),
            max_shear_abs=float("inf"),
        )

    src_pts = donor.rigid_anchors_xy[both_valid]
    dst_pts = target.rigid_anchors_xy[both_valid]
    wts = RIGID_ANCHOR_WEIGHTS[both_valid]
    skull_aff = _fit_weighted_affine_irls(src_pts, dst_pts, wts)
    if skull_aff is None:
        return BinocularAnchorFit(
            valid=False,
            failure_reason="singular_skull_affine",
            skull_affine_2x3=None,
            skull_residual_px=float("inf"),
            skull_residual_norm=float("inf"),
            canthus_residual_px=float("inf"),
            canthus_residual_norm=float("inf"),
            eye_transforms=None,
            max_scale_dev=float("inf"),
            max_anisotropy_dev=float("inf"),
            max_shear_abs=float("inf"),
        )

    src_h = np.hstack([src_pts, np.ones((len(src_pts), 1), dtype=np.float64)])
    pred_dst = src_h @ skull_aff.T
    per_err = np.linalg.norm(pred_dst - dst_pts, axis=1)
    skull_res_px = float(np.sum(per_err * wts) / max(1e-9, float(np.sum(wts))))

    # Canthus-specific error and worst-case error across core orbital + upper nasal bridge anchors
    canth_src = donor.rigid_anchors_xy[CANTHUS_ANCHOR_SLICE]
    canth_dst = target.rigid_anchors_xy[CANTHUS_ANCHOR_SLICE]
    canth_pred = np.hstack([canth_src, np.ones((4, 1), dtype=np.float64)]) @ skull_aff.T
    canth_res_px = float(np.mean(np.linalg.norm(canth_pred - canth_dst, axis=1)))

    core_valid_mask = both_valid[:6]
    core_src = donor.rigid_anchors_xy[:6][core_valid_mask]
    core_dst = target.rigid_anchors_xy[:6][core_valid_mask]
    core_pred = np.hstack([core_src, np.ones((len(core_src), 1), dtype=np.float64)]) @ skull_aff.T
    core_max_res_px = (
        float(np.max(np.linalg.norm(core_pred - core_dst, axis=1)))
        if len(core_src) > 0
        else 0.0
    )

    span = max(1.0, float(target.outer_canthus_span_px))
    skull_res_norm = skull_res_px / span
    canth_res_norm = canth_res_px / span
    core_max_res_norm = core_max_res_px / span

    m_skull = skull_aff[:, :2]
    det_skull = float(np.linalg.det(m_skull))
    if det_skull <= 0.1:
        return BinocularAnchorFit(
            valid=False,
            failure_reason="inverted_skull_affine",
            skull_affine_2x3=skull_aff,
            skull_residual_px=skull_res_px,
            skull_residual_norm=skull_res_norm,
            canthus_residual_px=canth_res_px,
            canthus_residual_norm=canth_res_norm,
            eye_transforms=None,
            max_scale_dev=float("inf"),
            max_anisotropy_dev=float("inf"),
            max_shear_abs=float("inf"),
        )

    # Fit per-eye canthus-locked affine: exact canthus match + rigid skull vertical Jacobian
    eye_transforms: dict[str, EyeAnchorTransform] = {}
    max_scale_dev = 0.0
    max_aniso_dev = 0.0
    max_shear_abs = 0.0
    fail_reason: str | None = None

    for side in EYE_SIDES:
        de = donor.eyes[side]
        te = target.eyes[side]
        c0_d, c1_d = de.leftmost_canthus_xy, de.rightmost_canthus_xy
        c0_t, c1_t = te.leftmost_canthus_xy, te.rightmost_canthus_xy
        u_d = c1_d - c0_d
        u_t = c1_t - c0_t
        len_d = float(np.linalg.norm(u_d))
        len_t = float(np.linalg.norm(u_t))
        if len_d < 4.0 or len_t < 4.0:
            fail_reason = f"degenerate_canthus_{side}"
            break

        # Downward perpendicular in donor coords (same length as u_d)
        v_d = np.array([-u_d[1], u_d[0]], dtype=np.float64)
        if v_d[1] < 0.0:
            v_d = -v_d
        v_t_skull = m_skull @ v_d

        u_t_hat = u_t / len_t
        n_t_hat = np.array([-u_t_hat[1], u_t_hat[0]], dtype=np.float64)
        if n_t_hat[1] < 0.0:
            n_t_hat = -n_t_hat

        scale_x = len_t / len_d
        scale_y = float(np.dot(v_t_skull, n_t_hat)) / len_d
        shear = float(np.dot(v_t_skull, u_t_hat)) / max(1e-6, len_t)
        if scale_y <= 0.1:
            fail_reason = f"inverted_vertical_scale_{side}"
            break
        aniso = scale_y / max(1e-6, scale_x)
        rot_deg = math.degrees(
            math.atan2(u_t[1], u_t[0]) - math.atan2(u_d[1], u_d[0])
        )
        # Wrap rotation delta to [-180, 180]
        rot_deg = (rot_deg + 180.0) % 360.0 - 180.0

        max_scale_dev = max(max_scale_dev, abs(scale_x - 1.0), abs(scale_y - 1.0))
        max_aniso_dev = max(max_aniso_dev, abs(aniso - 1.0))
        max_shear_abs = max(max_shear_abs, abs(shear))

        if (
            scale_x < cfg.min_eye_scale_ratio
            or scale_x > cfg.max_eye_scale_ratio
            or scale_y < cfg.min_eye_scale_ratio
            or scale_y > cfg.max_eye_scale_ratio
        ):
            fail_reason = f"eye_scale_out_of_bounds_{side}"
        elif aniso < cfg.min_eye_anisotropy or aniso > cfg.max_eye_anisotropy:
            fail_reason = f"eye_anisotropy_out_of_bounds_{side}"
        elif abs(shear) > cfg.max_eye_shear:
            fail_reason = f"eye_shear_out_of_bounds_{side}"

        # Construct exact 2x3 affine mapping (c0_d, c1_d, c0_d + v_d) -> (c0_t, c1_t, c0_t + v_t)
        clamped_shear = float(np.clip(shear, -0.10, 0.10))
        v_t = (scale_y * len_d) * n_t_hat + (clamped_shear * len_t) * u_t_hat
        tri_d = np.array([c0_d, c1_d, c0_d + v_d], dtype=np.float32)
        tri_t = np.array([c0_t, c1_t, c0_t + v_t], dtype=np.float32)
        aff_eye = cv2.getAffineTransform(tri_d, tri_t).astype(np.float64)

        eye_transforms[side] = EyeAnchorTransform(
            side=side,
            affine_2x3=aff_eye,
            scale_x=scale_x,
            scale_y=scale_y,
            anisotropy=aniso,
            shear=shear,
            rotation_deg=rot_deg,
        )

    if fail_reason is None:
        if skull_res_norm > cfg.max_anchor_residual_norm:
            fail_reason = "skull_anchor_residual_exceeded"
        elif canth_res_norm > cfg.max_canthus_residual_norm:
            fail_reason = "canthus_anchor_residual_exceeded"
        elif core_max_res_norm > cfg.max_core_anchor_residual_norm:
            fail_reason = "core_orbital_nasal_anchor_corrupted"

    return BinocularAnchorFit(
        valid=(fail_reason is None and len(eye_transforms) == 2),
        failure_reason=fail_reason,
        skull_affine_2x3=skull_aff,
        skull_residual_px=skull_res_px,
        skull_residual_norm=skull_res_norm,
        canthus_residual_px=canth_res_px,
        canthus_residual_norm=canth_res_norm,
        eye_transforms=eye_transforms if len(eye_transforms) == 2 else None,
        max_scale_dev=max_scale_dev,
        max_anisotropy_dev=max_aniso_dev,
        max_shear_abs=max_shear_abs,
    )


def apply_affine_points(pts: np.ndarray, affine_2x3: np.ndarray) -> np.ndarray:
    """Apply a 2x3 affine matrix to (N, 2) float64 points."""
    p = np.asarray(pts, dtype=np.float64)
    return p @ affine_2x3[:, :2].T + affine_2x3[:, 2][None, :]


def build_eye_periocular_masks(
    side: str,
    donor_eye: EyeGeometry,
    target_geom: FrameGeometry,
    eye_affine_2x3: np.ndarray,
    cfg: RecoveryConfig,
    *,
    compute_alpha: bool = True,
) -> EyePeriocularMasks:
    """Build strictly brow-, cheek-, and midline-protected periocular masks for one eye.

    Guarantees:
      - ``alpha == 1.0`` everywhere inside ``core_mask`` (warped donor open lids + target closed
        lash seam), preventing translucent ghosting.
      - ``alpha == 0.0`` strictly everywhere inside ``brow_zone_mask``, ``cheek_zone_mask``,
        across the nasal midline, and outside ``outer_mask``.
      - ``ring_mask`` covers stable surrounding periocular skin strictly outside moving lids and
        strictly excluding brow hairs and cheek.
    """
    assert target_geom.eyes is not None
    assert target_geom.face_x_unit is not None
    assert target_geom.face_y_down_unit is not None
    assert target_geom.nasal_midline_origin is not None
    assert target_geom.nasal_midline_dir is not None

    te = target_geom.eyes[side]
    h, w = target_geom.height, target_geom.width
    eye_w = te.eye_width_px

    # Eye-local orthonormal axes aligned to the target eye's canthus line
    c_l = te.leftmost_canthus_xy
    c_r = te.rightmost_canthus_xy
    eye_mid = 0.5 * (c_l + c_r)
    ex = _unit_vec(c_r - c_l)
    ey = np.array([-ex[1], ex[0]], dtype=np.float64)
    if ey[1] < 0.0:
        ey = -ey

    # Transform donor upper/lower lids into target image space
    d_up_t = apply_affine_points(donor_eye.upper_lid_xy, eye_affine_2x3)
    d_lo_t = apply_affine_points(donor_eye.lower_lid_xy, eye_affine_2x3)
    d_ap_poly = np.vstack([d_up_t, d_lo_t[::-1]])

    # Build expanded donor moving-lid envelope (upper lash + supratarsal crease, lower lash line)
    n_u = len(d_up_t)
    s_u = np.linspace(0.0, 1.0, n_u)
    arch_u = np.sin(np.pi * s_u) ** 0.72
    up_pad = (0.21 * eye_w) * arch_u + (0.05 * eye_w)
    lo_pad = (0.11 * eye_w) * arch_u + (0.04 * eye_w)

    env_up = d_up_t - ey[None, :] * up_pad[:, None]
    env_lo = d_lo_t + ey[None, :] * lo_pad[:, None]
    # Small horizontal corner extension along ex
    corner_pad = 0.07 * eye_w
    env_up[0] -= ex * corner_pad
    env_lo[0] -= ex * corner_pad
    env_up[-1] += ex * corner_pad
    env_lo[-1] += ex * corner_pad
    donor_env_poly = np.vstack([env_up, env_lo[::-1]])

    # Target closed-lid contour polygon
    t_lid_poly = np.vstack([te.upper_lid_xy, te.lower_lid_xy[::-1]])

    # Tight integer ROI enclosing lids, feather, and surrounding photometric skin ring
    roi_pad = int(math.ceil(0.65 * eye_w)) + 6
    all_pts = np.vstack([donor_env_poly, t_lid_poly, te.brow_barrier_xy, te.cheek_anchor_xy[None, :]])
    x0 = max(0, int(math.floor(float(np.min(all_pts[:, 0])))) - roi_pad)
    y0 = max(0, int(math.floor(float(np.min(all_pts[:, 1])))) - roi_pad)
    x1 = min(w, int(math.ceil(float(np.max(all_pts[:, 0])))) + roi_pad + 1)
    y1 = min(h, int(math.ceil(float(np.max(all_pts[:, 1])))) + roi_pad + 1)
    # Clamp ROI tightly around the eye itself so ROI doesn't bloat to cheek/forehead
    ex_min = float(np.min(np.vstack([donor_env_poly, t_lid_poly])[:, 0]))
    ex_max = float(np.max(np.vstack([donor_env_poly, t_lid_poly])[:, 0]))
    ey_min = float(np.min(np.vstack([donor_env_poly, t_lid_poly])[:, 1]))
    ey_max = float(np.max(np.vstack([donor_env_poly, t_lid_poly])[:, 1]))
    x0 = max(0, int(math.floor(ex_min - 0.65 * eye_w)) - 6)
    x1 = min(w, int(math.ceil(ex_max + 0.65 * eye_w)) + 7)
    y0 = max(0, int(math.floor(ey_min - 0.85 * eye_w)) - 6)
    y1 = min(h, int(math.ceil(ey_max + 0.85 * eye_w)) + 7)

    h_roi = max(1, y1 - y0)
    w_roi = max(1, x1 - x0)
    yy_abs, xx_abs = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    # Pixel centers
    px = xx_abs + 0.5
    py = yy_abs + 0.5
    dx = px - eye_mid[0]
    dy = py - eye_mid[1]
    u_local = dx * ex[0] + dy * ex[1]  # signed px along eye horizontal axis
    v_local = dx * ey[0] + dy * ey[1]  # signed px downward from eye canthus line

    # 1. Hard BROW exclusion zone: everything at or above target's lower-brow margin + safety clearance
    brow_rel = te.brow_barrier_xy - eye_mid[None, :]
    brow_u = brow_rel @ ex
    brow_v = brow_rel @ ey  # negative (above canthus line)
    order = np.argsort(brow_u)
    brow_u_s = brow_u[order]
    brow_v_s = brow_v[order]
    brow_v_grid = np.interp(u_local, brow_u_s, brow_v_s)
    brow_gap_px = max(4.0, float(-np.median(brow_v_s)))
    brow_margin_px = max(2.0, min(4.5, 0.14 * brow_gap_px))
    brow_halfplane = v_local <= (brow_v_grid + brow_margin_px)

    # 2. Hard CHEEK exclusion zone: strictly above target cheek anchor with explicit clearance
    cheek_v = float(np.dot(te.cheek_anchor_xy - eye_mid, ey))
    lower_lid_max_v = float(np.max((np.vstack([d_lo_t, te.lower_lid_xy]) - eye_mid[None, :]) @ ey))
    cheek_clearance = max(2.5, 0.28 * max(cheek_v, 6.0))
    cheek_barrier_v = min(cheek_v - cheek_clearance, lower_lid_max_v + 0.34 * eye_w)
    cheek_halfplane = v_local >= cheek_barrier_v

    # 3. Nasal midline & lateral orbital bounds (keep left & right masks strictly disjoint, off temple/hair)
    mid_o = target_geom.nasal_midline_origin
    mid_d = target_geom.nasal_midline_dir
    mid_nx = np.array([mid_d[1], -mid_d[0]], dtype=np.float64)
    # Orient normal toward +face_x (camera-right)
    if float(np.dot(mid_nx, target_geom.face_x_unit)) < 0.0:
        mid_nx = -mid_nx
    signed_mid = (px - mid_o[0]) * mid_nx[0] + (py - mid_o[1]) * mid_nx[1]
    mid_clear = max(2.0, 0.06 * eye_w)
    if side == "image_left":
        own_side = signed_mid <= 0.0
        nasal_ok = signed_mid <= -mid_clear
        outer_u = float(np.dot(te.outer_canthus_xy - eye_mid, ex))
        lateral_ok = u_local >= (outer_u - 0.24 * eye_w)
    else:
        own_side = signed_mid >= 0.0
        nasal_ok = signed_mid >= mid_clear
        outer_u = float(np.dot(te.outer_canthus_xy - eye_mid, ex))
        lateral_ok = u_local <= (outer_u + 0.24 * eye_w)

    # Scope each eye's brow & cheek exclusion zones to its own side of the nasal midline
    brow_zone = brow_halfplane & own_side
    cheek_zone = cheek_halfplane & own_side
    safe_orbital = (~brow_halfplane) & (~cheek_halfplane) & nasal_ok & lateral_ok

    def _fill_poly(poly_abs: np.ndarray) -> np.ndarray:
        m = np.zeros((h_roi, w_roi), dtype=np.uint8)
        pts_i = np.rint(poly_abs - np.array([x0, y0], dtype=np.float64)).astype(np.int32)
        cv2.fillPoly(m, [pts_i], 255)
        return m > 0

    donor_ap_mask = _fill_poly(d_ap_poly)
    donor_env_mask = _fill_poly(donor_env_poly)
    target_ap_mask = _fill_poly(t_lid_poly)
    t_lid_raw = target_ap_mask.astype(np.uint8) * 255
    # Also draw target lid midline polyline explicitly so zero-aperture closed slits rasterize solidly
    t_mid_pts = np.rint(
        0.5 * (te.upper_lid_xy + te.lower_lid_xy) - np.array([x0, y0], dtype=np.float64)
    ).astype(np.int32)
    cv2.polylines(t_lid_raw, [t_mid_pts], False, 255, thickness=max(2, int(round(0.06 * eye_w))))
    k_closed = max(3, int(round(0.12 * eye_w)) | 1)
    t_closed_mask = cv2.dilate(
        t_lid_raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_closed, k_closed))
    ) > 0

    # Check if brow or cheek barrier intrudes into the donor's visible palpebral aperture
    ap_count = int(np.count_nonzero(donor_ap_mask))
    if ap_count > 0:
        ap_safe_frac = float(np.count_nonzero(donor_ap_mask & safe_orbital)) / float(ap_count)
    else:
        ap_safe_frac = 1.0
    intrusion = ap_safe_frac < cfg.min_aperture_inside_safe_fraction

    # Core mask: 100% donor (zero ghosting over lashes, iris, sclera, closed seam, or settling target iris)
    core_mask = (donor_env_mask | t_closed_mask | target_ap_mask) & safe_orbital

    # Outer feathered mask: expand core strictly inside safe_orbital
    feather_r = max(3, int(round(0.14 * eye_w)))
    k_feath = 2 * feather_r + 1
    ker_feath = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_feath, k_feath))
    outer_mask = (cv2.dilate(core_mask.astype(np.uint8) * 255, ker_feath) > 0) & safe_orbital

    # Smooth C2 distance-transform feather: 1.0 on core_mask, 0.0 outside outer_mask
    alpha = np.zeros((h_roi, w_roi), dtype=np.float32)
    if compute_alpha and np.any(core_mask) and np.any(outer_mask):
        dist_from_core = cv2.distanceTransform(
            (~core_mask).astype(np.uint8), cv2.DIST_L2, 5
        )
        dist_to_outer = cv2.distanceTransform(
            outer_mask.astype(np.uint8), cv2.DIST_L2, 5
        )
        band = outer_mask & (~core_mask)
        alpha[core_mask] = 1.0
        if np.any(band):
            denom = np.maximum(dist_from_core[band] + dist_to_outer[band], 1e-5)
            t = np.clip(dist_to_outer[band] / denom, 0.0, 1.0)
            alpha[band] = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    elif np.any(core_mask):
        alpha[core_mask] = 1.0
    # Enforce hard zero outside outer_mask and inside brow/cheek zones
    alpha[~outer_mask] = 0.0
    alpha[brow_zone] = 0.0
    alpha[cheek_zone] = 0.0

    # Photometric stable skin ring: immediately outside core_mask, strictly non-brow / non-cheek
    ring_r = max(4, int(round(0.22 * eye_w)))
    k_ring = 2 * ring_r + 1
    ker_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ring, k_ring))
    ring_dil = cv2.dilate(outer_mask.astype(np.uint8) * 255, ker_ring) > 0
    ring_mask = ring_dil & (~core_mask) & safe_orbital
    if int(np.count_nonzero(ring_mask)) < 36:
        # Fallback to outer skin band if orbital vertical space is very narrow
        ring_mask = outer_mask & (~donor_ap_mask) & (~t_closed_mask) & safe_orbital

    return EyePeriocularMasks(
        side=side,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        brow_zone_mask=brow_zone,
        cheek_zone_mask=cheek_zone,
        safe_orbital_mask=safe_orbital,
        donor_aperture_mask=donor_ap_mask,
        target_aperture_mask=target_ap_mask,
        target_closed_lid_mask=t_closed_mask,
        core_mask=core_mask,
        outer_mask=outer_mask,
        ring_mask=ring_mask,
        alpha=alpha,
        aperture_inside_safe_fraction=ap_safe_frac,
        brow_cheek_intrusion=intrusion,
    )


def compute_ring_thumbnail_similarity(
    donor_light: PeriocularLightingDescriptor | None,
    target_light: PeriocularLightingDescriptor | None,
) -> tuple[float, float]:
    """Compare non-lid periocular skin thumbnails; returns (mean_abs_lab_luma, ncc_in_0_1)."""
    if (
        donor_light is None
        or target_light is None
        or donor_light.ring_thumb_lab is None
        or target_light.ring_thumb_lab is None
        or donor_light.ring_thumb_mask is None
        or target_light.ring_thumb_mask is None
    ):
        return 0.0, 1.0
    overlap = donor_light.ring_thumb_mask & target_light.ring_thumb_mask
    if int(np.count_nonzero(overlap)) < 32:
        return 0.0, 1.0
    dl = donor_light.ring_thumb_lab[overlap, 0]
    tl = target_light.ring_thumb_lab[overlap, 0]
    mae_l = float(np.mean(np.abs(dl - tl)))
    dl_c = dl - float(np.mean(dl))
    tl_c = tl - float(np.mean(tl))
    denom = float(np.linalg.norm(dl_c) * np.linalg.norm(tl_c))
    if denom < 1e-4:
        ncc = 1.0
    else:
        ncc = float(np.clip(np.dot(dl_c, tl_c) / denom, -1.0, 1.0))
    return mae_l, 0.5 * (ncc + 1.0)
