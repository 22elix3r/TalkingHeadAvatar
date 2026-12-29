"""Shared per-eye linear-light warping, gain harmonization, and seam ring measurement.

Used by both the seam-aware trajectory planner and the final compositor so donor selection
sees the exact same per-eye harmonized seam MAE and p95 enforced by fail-closed compositing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import cv2
import numpy as np

from .contracts import (
    EYE_SIDES,
    REASON_ANCHOR_GEOMETRY_ERROR,
    REASON_BROW_CHEEK_INTRUSION,
    REASON_EMPTY_MASK,
    REASON_SEAM_PHOTOMETRIC_MISMATCH,
    RecoveryConfig,
)
from .geometry import (
    BinocularAnchorFit,
    FrameGeometry,
    RgbPatch,
    as_rgb_patch,
    build_eye_periocular_masks,
    linear_to_srgb_u8,
    srgb_u8_to_linear,
)


@dataclass(frozen=True)
class SeamDiagnosticSample:
    """Per-(frame, donor, eye) harmonized seam measurement, logged on both acceptance and failure."""

    frame_index: int
    donor_frame: int
    side: str
    seam_ring_mae_u8: float
    seam_ring_p95_u8: float
    raw_dc_gain: tuple[float, float, float]
    ring_pixel_count: int
    exceeded_mae: bool
    exceeded_p95: bool
    exceeded_raw_gain: bool
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": int(self.frame_index),
            "donor_frame": int(self.donor_frame),
            "side": self.side,
            "seam_ring_mae_u8": round(float(self.seam_ring_mae_u8), 3),
            "seam_ring_p95_u8": round(float(self.seam_ring_p95_u8), 3),
            "raw_dc_gain": [round(float(v), 4) for v in self.raw_dc_gain],
            "ring_pixel_count": int(self.ring_pixel_count),
            "exceeded_mae": bool(self.exceeded_mae),
            "exceeded_p95": bool(self.exceeded_p95),
            "exceeded_raw_gain": bool(self.exceeded_raw_gain),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class EyeSeamAssessment:
    """Single-eye harmonized seam evaluation for one (target, donor) pair."""

    side: str
    seam_ring_mae_u8: float
    seam_ring_p95_u8: float
    raw_dc_gain: tuple[float, float, float]
    gain_rgb_dc: tuple[float, float, float]
    ring_pixel_count: int
    aperture_inside_safe_fraction: float
    brow_cheek_intrusion: bool
    empty_mask: bool
    raw_gain_out_of_bounds: bool
    exceeded_mae: bool
    exceeded_p95: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "seam_ring_mae_u8": round(float(self.seam_ring_mae_u8), 3),
            "seam_ring_p95_u8": round(float(self.seam_ring_p95_u8), 3),
            "raw_dc_gain": [round(float(v), 4) for v in self.raw_dc_gain],
            "gain_rgb_dc": [round(float(v), 4) for v in self.gain_rgb_dc],
            "ring_pixel_count": int(self.ring_pixel_count),
            "aperture_inside_safe_fraction": round(float(self.aperture_inside_safe_fraction), 4),
            "brow_cheek_intrusion": bool(self.brow_cheek_intrusion),
            "empty_mask": bool(self.empty_mask),
            "raw_gain_out_of_bounds": bool(self.raw_gain_out_of_bounds),
            "exceeded_mae": bool(self.exceeded_mae),
            "exceeded_p95": bool(self.exceeded_p95),
        }


@dataclass(frozen=True)
class PairSeamAssessment:
    """Binocular harmonized seam evaluation for one (target_frame, donor_frame) pair."""

    target_frame: int
    donor_frame: int
    eligible: bool
    rejection_reason: str | None
    max_seam_ring_mae_u8: float
    max_seam_ring_p95_u8: float
    worst_mae_eye: str | None
    worst_p95_eye: str | None
    worst_eye: str | None
    worst_mae_sample: SeamDiagnosticSample | None
    worst_p95_sample: SeamDiagnosticSample | None
    eyes: Mapping[str, EyeSeamAssessment]


def warp_donor_roi_linear(
    donor_img: np.ndarray | RgbPatch,
    eye_affine_2x3: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> np.ndarray:
    """Warp donor image (or periocular RgbPatch) in linear light into target ROI (x0..x1, y0..y1)."""
    patch = as_rgb_patch(donor_img)
    w_roi = x1 - x0
    h_roi = y1 - y0
    inv_aff = cv2.invertAffineTransform(eye_affine_2x3.astype(np.float64))
    corners_t = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=np.float64)
    corners_d = corners_t @ inv_aff[:, :2].T + inv_aff[:, 2][None, :]

    dx0 = max(patch.x0, int(math.floor(float(np.min(corners_d[:, 0])))) - 4)
    dy0 = max(patch.y0, int(math.floor(float(np.min(corners_d[:, 1])))) - 4)
    dx1 = min(patch.x1, int(math.ceil(float(np.max(corners_d[:, 0])))) + 5)
    dy1 = min(patch.y1, int(math.ceil(float(np.max(corners_d[:, 1])))) + 5)

    if dx1 <= dx0 + 1 or dy1 <= dy0 + 1:
        sub_lin = srgb_u8_to_linear(patch.rgb_u8)
        m_local = eye_affine_2x3.copy()
        shift_p = eye_affine_2x3[:, :2] @ np.array(
            [float(patch.x0), float(patch.y0)], dtype=np.float64
        )
        m_local[:, 2] = eye_affine_2x3[:, 2] + shift_p - np.array([float(x0), float(y0)])
        warped = cv2.warpAffine(
            sub_lin,
            m_local,
            (w_roi, h_roi),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return np.clip(warped, 0.0, 1.0).astype(np.float32)

    sub_u8 = patch.rgb_u8[dy0 - patch.y0 : dy1 - patch.y0, dx0 - patch.x0 : dx1 - patch.x0]
    sub_lin = srgb_u8_to_linear(sub_u8)
    m_local = eye_affine_2x3.copy()
    shift_d = eye_affine_2x3[:, :2] @ np.array([float(dx0), float(dy0)], dtype=np.float64)
    m_local[:, 2] = eye_affine_2x3[:, 2] + shift_d - np.array([float(x0), float(y0)])
    warped = cv2.warpAffine(
        sub_lin,
        m_local,
        (w_roi, h_roi),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.clip(warped, 0.0, 1.0).astype(np.float32)


def fit_ring_gain_plane(
    donor_lin: np.ndarray,
    target_lin: np.ndarray,
    ring_mask: np.ndarray,
    cfg: RecoveryConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit bounded spatially-varying linear-light gain plane on the stable periocular skin ring.

    Returns ``(gain_params_3x3, raw_dc_gain_3, u_norm_grid, v_norm_grid)``.
    """
    h_roi, w_roi = ring_mask.shape
    yy, xx = np.mgrid[0:h_roi, 0:w_roi].astype(np.float32)
    ys, xs = np.nonzero(ring_mask)
    if len(xs) == 0:
        u_n = np.zeros((h_roi, w_roi), dtype=np.float32)
        v_n = np.zeros((h_roi, w_roi), dtype=np.float32)
        ident = np.array([[1.0, 0.0, 0.0]] * 3, dtype=np.float64)
        return ident, np.ones(3, dtype=np.float64), u_n, v_n

    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    rx = max(2.0, float(np.max(np.abs(xs - cx))))
    ry = max(2.0, float(np.max(np.abs(ys - cy))))
    u_n = ((xx - cx) / rx).astype(np.float32)
    v_n = ((yy - cy) / ry).astype(np.float32)

    u_s = u_n[ys, xs].astype(np.float64)
    v_s = v_n[ys, xs].astype(np.float64)
    gain_params = np.zeros((3, 3), dtype=np.float64)
    raw_dc = np.ones(3, dtype=np.float64)

    reg = np.diag([0.08, 1.8, 1.8])
    prior = np.array([0.08, 0.0, 0.0], dtype=np.float64)

    for c in range(3):
        d_c = donor_lin[ys, xs, c].astype(np.float64)
        t_c = target_lin[ys, xs, c].astype(np.float64)
        valid = d_c >= 0.015
        if int(np.count_nonzero(valid)) < 12:
            gain_params[c] = np.array([1.0, 0.0, 0.0])
            raw_dc[c] = 1.0
            continue
        dv = d_c[valid]
        tv = t_c[valid]
        uv = u_s[valid]
        vv = v_s[valid]
        raw_dc[c] = float(np.median(tv / np.maximum(dv, 1e-4)))

        design = np.stack([dv, dv * uv, dv * vv], axis=1)
        w = np.ones(len(dv), dtype=np.float64)
        theta = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        for _ in range(3):
            dw = design * w[:, None]
            lhs = dw.T @ design + reg
            rhs = dw.T @ tv + prior
            try:
                theta = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError:
                theta = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                break
            resid = np.abs(design @ theta - tv)
            w = np.where(resid <= 0.04, 1.0, 0.04 / np.maximum(resid, 1e-5))

        a_c = float(np.clip(theta[0], cfg.min_photometric_gain, cfg.max_photometric_gain))
        b_c = float(np.clip(theta[1], -0.18, 0.18))
        d_slope = float(np.clip(theta[2], -0.18, 0.18))
        gain_params[c] = np.array([a_c, b_c, d_slope], dtype=np.float64)

    return gain_params, raw_dc, u_n, v_n


def apply_gain_field(
    donor_lin: np.ndarray,
    gain_params: np.ndarray,
    u_n: np.ndarray,
    v_n: np.ndarray,
    cfg: RecoveryConfig,
) -> np.ndarray:
    """Apply bounded spatially-varying linear-light gain plane to warped donor ROI."""
    out = np.empty_like(donor_lin, dtype=np.float32)
    lo = float(cfg.min_photometric_gain) * 0.92
    hi = float(cfg.max_photometric_gain) * 1.05
    for c in range(3):
        a_c, b_c, d_c = gain_params[c]
        g_field = np.clip(a_c + b_c * u_n + d_c * v_n, lo, hi).astype(np.float32)
        out[..., c] = np.clip(donor_lin[..., c] * g_field, 0.0, 1.0)
    return out


def is_raw_gain_out_of_bounds(raw_dc: np.ndarray, cfg: RecoveryConfig) -> bool:
    """True if unclamped DC gain exceeds safe physical harmonization headroom."""
    return bool(
        float(np.min(raw_dc)) < cfg.min_photometric_gain * 0.80
        or float(np.max(raw_dc)) > cfg.max_photometric_gain * 1.20
    )


def measure_ring_seam_u8(
    harm_u8: np.ndarray,
    target_roi_u8: np.ndarray,
    ring_mask: np.ndarray,
) -> tuple[float, float, int]:
    """Measure post-harmonization per-eye seam ring MAE and p95 (channel-max L_inf) in uint8."""
    ring_count = int(np.count_nonzero(ring_mask))
    if ring_count == 0:
        return 0.0, 0.0, 0
    ring_diff = np.abs(
        harm_u8[ring_mask].astype(np.int16) - target_roi_u8[ring_mask].astype(np.int16)
    )
    ring_mae = float(np.mean(ring_diff))
    ring_p95 = float(np.percentile(np.max(ring_diff, axis=-1), 95))
    return ring_mae, ring_p95, ring_count


def evaluate_pair_seam(
    target_frame: int,
    donor_frame: int,
    donor_img: np.ndarray | RgbPatch,
    target_img: np.ndarray | RgbPatch,
    donor_geom: FrameGeometry,
    target_geom: FrameGeometry,
    anchor_fit: BinocularAnchorFit,
    cfg: RecoveryConfig,
) -> PairSeamAssessment:
    """Evaluate exact per-eye harmonized seam MAE/p95, raw gain, and brow/cheek guards for one pair."""
    if not anchor_fit.valid or anchor_fit.eye_transforms is None or donor_geom.eyes is None:
        return PairSeamAssessment(
            target_frame=target_frame,
            donor_frame=donor_frame,
            eligible=False,
            rejection_reason=REASON_ANCHOR_GEOMETRY_ERROR,
            max_seam_ring_mae_u8=0.0,
            max_seam_ring_p95_u8=0.0,
            worst_mae_eye=None,
            worst_p95_eye=None,
            worst_eye=None,
            worst_mae_sample=None,
            worst_p95_sample=None,
            eyes={},
        )

    tgt_patch = as_rgb_patch(target_img)
    eye_results: dict[str, EyeSeamAssessment] = {}
    worst_mae = -1.0
    worst_p95 = -1.0
    worst_mae_sample: SeamDiagnosticSample | None = None
    worst_p95_sample: SeamDiagnosticSample | None = None
    worst_ratio = -1.0
    worst_eye: str | None = None
    rejection_reason: str | None = None

    for side in EYE_SIDES:
        eye_tf = anchor_fit.eye_transforms[side]
        masks = build_eye_periocular_masks(
            side,
            donor_geom.eyes[side],
            target_geom,
            eye_tf.affine_2x3,
            cfg,
            compute_alpha=False,
        )
        empty_mask = (not np.any(masks.core_mask)) or (not np.any(masks.outer_mask))
        tgt_roi_u8 = tgt_patch.slice_roi_u8(masks.x0, masks.y0, masks.x1, masks.y1)
        tgt_roi_lin = srgb_u8_to_linear(tgt_roi_u8)
        donor_roi_lin = warp_donor_roi_linear(
            donor_img, eye_tf.affine_2x3, masks.x0, masks.y0, masks.x1, masks.y1
        )
        g_params, raw_dc, u_n, v_n = fit_ring_gain_plane(
            donor_roi_lin, tgt_roi_lin, masks.ring_mask, cfg
        )
        raw_oob = is_raw_gain_out_of_bounds(raw_dc, cfg)
        # Evaluate gain & sRGB strictly on ring_mask pixels (bit-exact to full ROI, faster on CPU)
        ring_count = int(np.count_nonzero(masks.ring_mask))
        if ring_count > 0:
            d_ring = donor_roi_lin[masks.ring_mask]
            u_ring = u_n[masks.ring_mask]
            v_ring = v_n[masks.ring_mask]
            lo_g = float(cfg.min_photometric_gain) * 0.92
            hi_g = float(cfg.max_photometric_gain) * 1.05
            harm_ring_lin = np.empty_like(d_ring, dtype=np.float32)
            for c in range(3):
                a_c, b_c, d_c = g_params[c]
                g_ring = np.clip(a_c + b_c * u_ring + d_c * v_ring, lo_g, hi_g).astype(np.float32)
                harm_ring_lin[:, c] = np.clip(d_ring[:, c] * g_ring, 0.0, 1.0)
            harm_ring_u8 = linear_to_srgb_u8(harm_ring_lin)
            ring_diff = np.abs(
                harm_ring_u8.astype(np.int16) - tgt_roi_u8[masks.ring_mask].astype(np.int16)
            )
            ring_mae = float(np.mean(ring_diff))
            ring_p95 = float(np.percentile(np.max(ring_diff, axis=-1), 95))
        else:
            ring_mae = 0.0
            ring_p95 = 0.0

        exceeded_mae = ring_mae > cfg.max_seam_ring_mae_u8
        exceeded_p95 = ring_p95 > cfg.max_seam_ring_p95_u8

        eye_reason: str | None = None
        if masks.brow_cheek_intrusion:
            eye_reason = REASON_BROW_CHEEK_INTRUSION
        elif empty_mask:
            eye_reason = REASON_EMPTY_MASK
        elif raw_oob or exceeded_mae or exceeded_p95:
            eye_reason = REASON_SEAM_PHOTOMETRIC_MISMATCH

        if rejection_reason is None and eye_reason is not None:
            rejection_reason = eye_reason
        elif eye_reason == REASON_BROW_CHEEK_INTRUSION:
            # Always prioritize explicit brow/cheek intrusion if either eye triggers it
            rejection_reason = REASON_BROW_CHEEK_INTRUSION

        raw_dc_t = (float(raw_dc[0]), float(raw_dc[1]), float(raw_dc[2]))
        sample = SeamDiagnosticSample(
            frame_index=target_frame,
            donor_frame=donor_frame,
            side=side,
            seam_ring_mae_u8=ring_mae,
            seam_ring_p95_u8=ring_p95,
            raw_dc_gain=raw_dc_t,
            ring_pixel_count=ring_count,
            exceeded_mae=exceeded_mae,
            exceeded_p95=exceeded_p95,
            exceeded_raw_gain=raw_oob,
            reason=eye_reason,
        )
        if ring_mae > worst_mae:
            worst_mae = ring_mae
            worst_mae_sample = sample
        if ring_p95 > worst_p95:
            worst_p95 = ring_p95
            worst_p95_sample = sample

        norm_ratio = max(
            ring_mae / max(1e-6, cfg.max_seam_ring_mae_u8),
            ring_p95 / max(1e-6, cfg.max_seam_ring_p95_u8),
        )
        if norm_ratio > worst_ratio:
            worst_ratio = norm_ratio
            worst_eye = side

        eye_results[side] = EyeSeamAssessment(
            side=side,
            seam_ring_mae_u8=ring_mae,
            seam_ring_p95_u8=ring_p95,
            raw_dc_gain=raw_dc_t,
            gain_rgb_dc=(float(g_params[0, 0]), float(g_params[1, 0]), float(g_params[2, 0])),
            ring_pixel_count=ring_count,
            aperture_inside_safe_fraction=masks.aperture_inside_safe_fraction,
            brow_cheek_intrusion=masks.brow_cheek_intrusion,
            empty_mask=empty_mask,
            raw_gain_out_of_bounds=raw_oob,
            exceeded_mae=exceeded_mae,
            exceeded_p95=exceeded_p95,
        )

    return PairSeamAssessment(
        target_frame=target_frame,
        donor_frame=donor_frame,
        eligible=(rejection_reason is None),
        rejection_reason=rejection_reason,
        max_seam_ring_mae_u8=max(0.0, worst_mae),
        max_seam_ring_p95_u8=max(0.0, worst_p95),
        worst_mae_eye=None if worst_mae_sample is None else worst_mae_sample.side,
        worst_p95_eye=None if worst_p95_sample is None else worst_p95_sample.side,
        worst_eye=worst_eye,
        worst_mae_sample=worst_mae_sample,
        worst_p95_sample=worst_p95_sample,
        eyes=eye_results,
    )
