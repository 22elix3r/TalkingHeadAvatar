"""Linear-light periocular donor compositing with photometric harmonization and strict invariants."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .contracts import (
    EYE_SIDES,
    LidRecoveryError,
    REASON_ANCHOR_GEOMETRY_ERROR,
    REASON_BROW_CHEEK_INTRUSION,
    REASON_EMPTY_MASK,
    REASON_SEAM_PHOTOMETRIC_MISMATCH,
    RecoveryConfig,
)
from .geometry import (
    EyePeriocularMasks,
    FrameGeometry,
    build_eye_periocular_masks,
    fit_donor_to_target_geometry,
    linear_to_srgb_u8,
    srgb_u8_to_linear,
)
from .planner import PlannedStallFrame, StallPlan


@dataclass(frozen=True)
class EyeCompositeMetrics:
    """Per-eye compositing diagnostics and strict pre-encode pixel deltas."""

    side: str
    gain_rgb_dc: tuple[float, float, float]
    seam_ring_mae_u8: float
    aperture_inside_safe_fraction: float
    modified_pixels: int
    mean_abs_diff_u8: float
    max_abs_diff_u8: int
    brow_zone_changed_pixels: int
    cheek_zone_changed_pixels: int
    outside_mask_changed_pixels: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "gain_rgb_dc": [round(float(v), 4) for v in self.gain_rgb_dc],
            "seam_ring_mae_u8": round(float(self.seam_ring_mae_u8), 3),
            "aperture_inside_safe_fraction": round(float(self.aperture_inside_safe_fraction), 4),
            "modified_pixels": int(self.modified_pixels),
            "mean_abs_diff_u8": round(float(self.mean_abs_diff_u8), 3),
            "max_abs_diff_u8": int(self.max_abs_diff_u8),
            "brow_zone_changed_pixels": int(self.brow_zone_changed_pixels),
            "cheek_zone_changed_pixels": int(self.cheek_zone_changed_pixels),
            "outside_mask_changed_pixels": int(self.outside_mask_changed_pixels),
        }


@dataclass(frozen=True)
class RenderedStallFrame:
    """Reconstructed frame plus pre-encode invariance proof and optional donor debug crop."""

    frame_index: int
    donor_frame: int
    target_role: str
    rgb_u8: np.ndarray
    aligned_donor_rgb_u8: np.ndarray  # warped & harmonized donor inside outer masks (for dumps)
    allowed_mask: np.ndarray  # bool (H, W) union of eye outer masks
    brow_mask: np.ndarray  # bool (H, W) union of eye brow protection zones
    cheek_mask: np.ndarray  # bool (H, W) union of eye cheek protection zones
    eyes: Mapping[str, EyeCompositeMetrics]
    outside_mask_changed_pixels: int
    outside_mask_max_abs_diff: int
    brow_zone_changed_pixels: int
    cheek_zone_changed_pixels: int
    inside_mask_changed_pixels: int
    inside_mask_mean_abs_diff: float
    inside_mask_max_abs_diff: int


@dataclass(frozen=True)
class StallCompositeResult:
    """Atomic span-level composite outcome: either every frame succeeds cleanly or the span refuses."""

    stall_id: int
    accepted: bool
    refusal_reasons: tuple[str, ...] = field(default_factory=tuple)
    frames: Mapping[int, RenderedStallFrame] = field(default_factory=dict)
    max_seam_ring_mae_u8: float = 0.0


@dataclass
class _PreparedEyeStage:
    side: str
    masks: EyePeriocularMasks
    donor_roi_lin: np.ndarray  # (H_roi, W_roi, 3) float32
    target_roi_lin: np.ndarray  # (H_roi, W_roi, 3) float32
    target_roi_u8: np.ndarray  # (H_roi, W_roi, 3) uint8
    gain_params: np.ndarray  # (3, 3) float64: per-channel [a, b_u, d_v]
    raw_dc_gain: np.ndarray  # (3,) float64 unclamped DC gain for mismatch detection
    u_norm: np.ndarray  # (H_roi, W_roi) float32
    v_norm: np.ndarray  # (H_roi, W_roi) float32


def _warp_donor_roi_linear(
    donor_rgb_u8: np.ndarray,
    eye_affine_2x3: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> np.ndarray:
    """Warp donor image in linear light directly into target ROI (x0..x1, y0..y1)."""
    w_roi = x1 - x0
    h_roi = y1 - y0
    # Crop tight donor bbox around inverse-mapped ROI corners to avoid converting the whole frame
    inv_aff = cv2.invertAffineTransform(eye_affine_2x3.astype(np.float64))
    corners_t = np.array(
        [[x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=np.float64
    )
    corners_d = corners_t @ inv_aff[:, :2].T + inv_aff[:, 2][None, :]
    dh, dw = donor_rgb_u8.shape[:2]
    dx0 = max(0, int(math.floor(float(np.min(corners_d[:, 0])))) - 4)
    dy0 = max(0, int(math.floor(float(np.min(corners_d[:, 1])))) - 4)
    dx1 = min(dw, int(math.ceil(float(np.max(corners_d[:, 0])))) + 5)
    dy1 = min(dh, int(math.ceil(float(np.max(corners_d[:, 1])))) + 5)
    if dx1 <= dx0 + 1 or dy1 <= dy0 + 1:
        donor_lin = srgb_u8_to_linear(donor_rgb_u8)
        m_shift = eye_affine_2x3.copy()
        m_shift[0, 2] -= float(x0)
        m_shift[1, 2] -= float(y0)
        warped = cv2.warpAffine(
            donor_lin,
            m_shift,
            (w_roi, h_roi),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return np.clip(warped, 0.0, 1.0).astype(np.float32)

    sub_lin = srgb_u8_to_linear(donor_rgb_u8[dy0:dy1, dx0:dx1])
    # Map local donor coords (x_d - dx0, y_d - dy0) -> local target ROI coords (x_t - x0, y_t - y0)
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


def _fit_ring_gain_plane(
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

    # Regularization keeps spatial slopes smooth and prevents overfitting narrow rings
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

        design = np.stack([dv, dv * uv, dv * vv], axis=1)  # (N, 3)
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


def _smooth_gain_sequence(
    gains: Sequence[np.ndarray],
    sigma: float,
) -> list[np.ndarray]:
    """Smooth (3, 3) linear photometric gain planes smoothly across a stall span."""
    n = len(gains)
    if n <= 1 or sigma <= 0.0:
        return [g.copy() for g in gains]
    arr = np.stack(gains, axis=0)  # (N, 3, 3)
    out: list[np.ndarray] = []
    idx = np.arange(n, dtype=np.float64)
    for k in range(n):
        w = np.exp(-0.5 * ((idx - float(k)) / sigma) ** 2)
        w /= float(np.sum(w))
        out.append(np.tensordot(w, arr, axes=(0, 0)))
    return out


def _apply_gain_field(
    donor_lin: np.ndarray,
    gain_params: np.ndarray,
    u_n: np.ndarray,
    v_n: np.ndarray,
    cfg: RecoveryConfig,
) -> np.ndarray:
    out = np.empty_like(donor_lin, dtype=np.float32)
    lo = float(cfg.min_photometric_gain) * 0.92
    hi = float(cfg.max_photometric_gain) * 1.05
    for c in range(3):
        a_c, b_c, d_c = gain_params[c]
        g_field = np.clip(a_c + b_c * u_n + d_c * v_n, lo, hi).astype(np.float32)
        out[..., c] = np.clip(donor_lin[..., c] * g_field, 0.0, 1.0)
    return out


def _screened_harmonic_boundary_delta(
    donor_harm_lin: np.ndarray,
    target_lin: np.ndarray,
    outer_mask: np.ndarray,
    aperture_mask: np.ndarray,
    *,
    max_delta_linear: float,
) -> np.ndarray:
    """Solve screened Laplace membrane inside outer_mask to match target seam with zero step.

    Solves ``(4 + gamma(p)) * Delta(p) - sum_{q in N4(p) cap Omega} Delta(q) = sum_{q outside} b(q)``
    where ``b(q) = clip(target(q) - donor_harm(q), -max_delta, +max_delta)``.
    Higher screening ``gamma`` inside the eyeball aperture prevents dark boundary shadows from
    tinting the white sclera or iris while skin seams vanish seamlessly.
    """
    h, w = outer_mask.shape
    ys, xs = np.nonzero(outer_mask)
    n_pix = len(xs)
    if n_pix == 0:
        return np.zeros_like(donor_harm_lin, dtype=np.float32)

    idx_map = np.full((h, w), -1, dtype=np.int32)
    idx_map[ys, xs] = np.arange(n_pix, dtype=np.int32)

    # Boundary residual clamped to safe linear-light envelope
    diff_all = np.clip(
        target_lin.astype(np.float64) - donor_harm_lin.astype(np.float64),
        -float(max_delta_linear),
        float(max_delta_linear),
    )

    in_ap = aperture_mask[ys, xs]
    gamma = np.where(in_ap, 0.06, 0.0025).astype(np.float64)

    rows: list[np.ndarray] = [np.arange(n_pix, dtype=np.int32)]
    cols: list[np.ndarray] = [np.arange(n_pix, dtype=np.int32)]
    vals: list[np.ndarray] = [4.0 + gamma]
    rhs = np.zeros((n_pix, 3), dtype=np.float64)

    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny = ys + dy
        nx = xs + dx
        in_bounds = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        if np.any(in_bounds):
            ib_idx = np.nonzero(in_bounds)[0]
            nb_id = idx_map[ny[ib_idx], nx[ib_idx]]
            inside_nb = nb_id >= 0
            if np.any(inside_nb):
                r_in = ib_idx[inside_nb]
                c_in = nb_id[inside_nb]
                rows.append(r_in.astype(np.int32))
                cols.append(c_in.astype(np.int32))
                vals.append(np.full(len(r_in), -1.0, dtype=np.float64))
            outside_nb = ~inside_nb
            if np.any(outside_nb):
                r_out = ib_idx[outside_nb]
                rhs[r_out] += diff_all[ny[r_out], nx[r_out]]
        # Image-border pixels treat boundary difference as 0 (Neumann-like safe clamp)

    mat = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_pix, n_pix),
        dtype=np.float64,
    ).tocsc()
    sol = spsolve(mat, rhs)
    if sol.ndim == 1:
        sol = sol[:, None]
    delta = np.zeros((h, w, 3), dtype=np.float32)
    delta[ys, xs] = np.clip(sol, -float(max_delta_linear), float(max_delta_linear)).astype(
        np.float32
    )
    return delta


def composite_stall_span(
    plan: StallPlan,
    target_frames_rgb: Mapping[int, np.ndarray],
    donor_frames_rgb: Mapping[int, np.ndarray],
    geometries: Sequence[FrameGeometry],
    cfg: RecoveryConfig,
) -> StallCompositeResult:
    """Atomically render and validate all frames in an accepted stall span.

    Performs per-eye stable-anchor warping, brow/cheek exclusion checks, span-wide temporally
    smoothed photometric harmonization, screened harmonic seamless blending, and strict
    pre-encode outside-mask / brow / cheek zero-change invariance assertions.
    If ANY frame fails geometry, brow/cheek, or seam photometric checks, the ENTIRE stall span
    is atomically refused (passthrough) so no single-frame glitch or flicker can occur.
    """
    if not plan.accepted or not plan.frames:
        return StallCompositeResult(
            stall_id=plan.spec.stall_id,
            accepted=False,
            refusal_reasons=plan.refusal_reasons,
        )

    # Stage 1: Prepare masks, warped linear ROIs, and raw per-frame photometric gain fits
    prepared_by_frame: list[tuple[PlannedStallFrame, dict[str, _PreparedEyeStage]]] = []
    refusal_reasons: list[str] = []

    for pf in plan.frames:
        ti = pf.target_spec.frame_index
        di = pf.donor.frame_index
        t_rgb = target_frames_rgb[ti]
        d_rgb = donor_frames_rgb[di]
        t_geom = geometries[ti]
        d_geom = geometries[di]

        anc_fit = pf.match.anchor_fit
        if anc_fit is None or not anc_fit.valid or anc_fit.eye_transforms is None:
            anc_fit = fit_donor_to_target_geometry(d_geom, t_geom, cfg)
        if not anc_fit.valid or anc_fit.eye_transforms is None or d_geom.eyes is None:
            refusal_reasons.append(REASON_ANCHOR_GEOMETRY_ERROR)
            break

        eye_stages: dict[str, _PreparedEyeStage] = {}
        frame_ok = True
        for side in EYE_SIDES:
            eye_tf = anc_fit.eye_transforms[side]
            masks = build_eye_periocular_masks(
                side,
                d_geom.eyes[side],
                t_geom,
                eye_tf.affine_2x3,
                cfg,
            )
            if masks.brow_cheek_intrusion:
                refusal_reasons.append(REASON_BROW_CHEEK_INTRUSION)
                frame_ok = False
                break
            if not np.any(masks.core_mask) or not np.any(masks.outer_mask):
                refusal_reasons.append(REASON_EMPTY_MASK)
                frame_ok = False
                break

            tgt_roi_u8 = t_rgb[masks.y0 : masks.y1, masks.x0 : masks.x1]
            tgt_roi_lin = srgb_u8_to_linear(tgt_roi_u8)
            donor_roi_lin = _warp_donor_roi_linear(
                d_rgb, eye_tf.affine_2x3, masks.x0, masks.y0, masks.x1, masks.y1
            )
            g_params, raw_dc, u_n, v_n = _fit_ring_gain_plane(
                donor_roi_lin, tgt_roi_lin, masks.ring_mask, cfg
            )
            # Fail closed if raw lighting/exposure ratio is wildly outside physical range
            if float(np.min(raw_dc)) < cfg.min_photometric_gain * 0.80 or float(
                np.max(raw_dc)
            ) > cfg.max_photometric_gain * 1.20:
                refusal_reasons.append(REASON_SEAM_PHOTOMETRIC_MISMATCH)
                frame_ok = False
                break

            eye_stages[side] = _PreparedEyeStage(
                side=side,
                masks=masks,
                donor_roi_lin=donor_roi_lin,
                target_roi_lin=tgt_roi_lin,
                target_roi_u8=tgt_roi_u8,
                gain_params=g_params,
                raw_dc_gain=raw_dc,
                u_norm=u_n,
                v_norm=v_n,
            )
        if not frame_ok:
            break
        prepared_by_frame.append((pf, eye_stages))

    if refusal_reasons:
        return StallCompositeResult(
            stall_id=plan.spec.stall_id,
            accepted=False,
            refusal_reasons=tuple(dict.fromkeys(refusal_reasons)),
        )

    # Stage 2: Smooth per-eye photometric gain planes smoothly across the stall span
    smoothed_gains: dict[str, list[np.ndarray]] = {}
    for side in EYE_SIDES:
        raw_seq = [stages[side].gain_params for _, stages in prepared_by_frame]
        smoothed_gains[side] = _smooth_gain_sequence(raw_seq, cfg.temporal_gain_smooth_sigma)

    # Stage 3: Render each frame with screened harmonic seamless blending & verify all invariants
    rendered_frames: dict[int, RenderedStallFrame] = {}
    max_ring_mae = 0.0

    for k, (pf, stages) in enumerate(prepared_by_frame):
        ti = pf.target_spec.frame_index
        di = pf.donor.frame_index
        src_rgb = target_frames_rgb[ti]
        h, w = src_rgb.shape[:2]

        out_rgb = src_rgb.copy()
        donor_vis_rgb = src_rgb.copy()
        allowed_full = np.zeros((h, w), dtype=bool)
        brow_full = np.zeros((h, w), dtype=bool)
        cheek_full = np.zeros((h, w), dtype=bool)
        eye_metrics: dict[str, EyeCompositeMetrics] = {}

        for side in EYE_SIDES:
            st = stages[side]
            m = st.masks
            g_smooth = smoothed_gains[side][k]
            donor_harm_lin = _apply_gain_field(st.donor_roi_lin, g_smooth, st.u_norm, st.v_norm, cfg)

            # Check post-harmonization skin-ring MAE & p95 (catches localized occluders on one edge!)
            harm_u8 = linear_to_srgb_u8(donor_harm_lin)
            if np.any(m.ring_mask):
                ring_diff = np.abs(
                    harm_u8[m.ring_mask].astype(np.int16)
                    - st.target_roi_u8[m.ring_mask].astype(np.int16)
                )
                ring_mae = float(np.mean(ring_diff))
                ring_p95 = float(np.percentile(np.max(ring_diff, axis=-1), 95))
            else:
                ring_mae = 0.0
                ring_p95 = 0.0
            max_ring_mae = max(max_ring_mae, ring_mae)
            if ring_mae > cfg.max_seam_ring_mae_u8 or ring_p95 > cfg.max_seam_ring_p95_u8:
                return StallCompositeResult(
                    stall_id=plan.spec.stall_id,
                    accepted=False,
                    refusal_reasons=(REASON_SEAM_PHOTOMETRIC_MISMATCH,),
                    max_seam_ring_mae_u8=max_ring_mae,
                )

            delta_lin = _screened_harmonic_boundary_delta(
                donor_harm_lin,
                st.target_roi_lin,
                m.outer_mask,
                m.donor_aperture_mask,
                max_delta_linear=cfg.max_harmonic_delta_linear,
            )
            seam_donor_lin = np.clip(donor_harm_lin + delta_lin, 0.0, 1.0)
            a3 = m.alpha[..., None]
            comp_lin = a3 * seam_donor_lin + (1.0 - a3) * st.target_roi_lin
            comp_u8 = linear_to_srgb_u8(comp_lin)

            # Bit-exact outer-mask clamp guarantees 0 changed pixels outside outer_mask
            out_roi_u8 = np.where(m.outer_mask[..., None], comp_u8, st.target_roi_u8)
            donor_roi_vis_u8 = np.where(m.outer_mask[..., None], harm_u8, st.target_roi_u8)

            out_rgb[m.y0 : m.y1, m.x0 : m.x1] = out_roi_u8
            donor_vis_rgb[m.y0 : m.y1, m.x0 : m.x1] = donor_roi_vis_u8
            allowed_full[m.y0 : m.y1, m.x0 : m.x1] |= m.outer_mask
            brow_full[m.y0 : m.y1, m.x0 : m.x1] |= m.brow_zone_mask
            cheek_full[m.y0 : m.y1, m.x0 : m.x1] |= m.cheek_zone_mask

            roi_abs = np.abs(out_roi_u8.astype(np.int16) - st.target_roi_u8.astype(np.int16))
            roi_changed = np.any(roi_abs > 0, axis=-1)
            out_changed = int(np.count_nonzero(roi_changed & (~m.outer_mask)))
            brow_changed = int(np.count_nonzero(roi_changed & m.brow_zone_mask))
            cheek_changed = int(np.count_nonzero(roi_changed & m.cheek_zone_mask))
            in_changed = int(np.count_nonzero(roi_changed & m.outer_mask))
            in_vals = roi_abs[m.outer_mask]
            in_mean = float(np.mean(in_vals)) if in_vals.size > 0 else 0.0
            in_max = int(np.max(in_vals)) if in_vals.size > 0 else 0

            eye_metrics[side] = EyeCompositeMetrics(
                side=side,
                gain_rgb_dc=(
                    float(g_smooth[0, 0]),
                    float(g_smooth[1, 0]),
                    float(g_smooth[2, 0]),
                ),
                seam_ring_mae_u8=ring_mae,
                aperture_inside_safe_fraction=m.aperture_inside_safe_fraction,
                modified_pixels=in_changed,
                mean_abs_diff_u8=in_mean,
                max_abs_diff_u8=in_max,
                brow_zone_changed_pixels=brow_changed,
                cheek_zone_changed_pixels=cheek_changed,
                outside_mask_changed_pixels=out_changed,
            )

        # Full-frame pre-encode invariance check
        full_abs = np.abs(out_rgb.astype(np.int16) - src_rgb.astype(np.int16))
        full_changed = np.any(full_abs > 0, axis=-1)
        outside_mask = ~allowed_full
        outside_changed = int(np.count_nonzero(full_changed & outside_mask))
        outside_max = int(np.max(full_abs[outside_mask])) if np.any(outside_mask) else 0
        brow_changed_full = int(np.count_nonzero(full_changed & brow_full))
        cheek_changed_full = int(np.count_nonzero(full_changed & cheek_full))
        inside_changed = int(np.count_nonzero(full_changed & allowed_full))
        inside_vals = full_abs[allowed_full]
        inside_mean = float(np.mean(inside_vals)) if inside_vals.size > 0 else 0.0
        inside_max = int(np.max(inside_vals)) if inside_vals.size > 0 else 0

        if outside_changed != 0 or brow_changed_full != 0 or cheek_changed_full != 0:
            raise LidRecoveryError(
                f"Pre-encode invariance violated at frame {ti}: "
                f"outside={outside_changed}, brow={brow_changed_full}, cheek={cheek_changed_full}"
            )

        rendered_frames[ti] = RenderedStallFrame(
            frame_index=ti,
            donor_frame=di,
            target_role=pf.target_spec.role,
            rgb_u8=out_rgb,
            aligned_donor_rgb_u8=donor_vis_rgb,
            allowed_mask=allowed_full,
            brow_mask=brow_full,
            cheek_mask=cheek_full,
            eyes=eye_metrics,
            outside_mask_changed_pixels=outside_changed,
            outside_mask_max_abs_diff=outside_max,
            brow_zone_changed_pixels=brow_changed_full,
            cheek_zone_changed_pixels=cheek_changed_full,
            inside_mask_changed_pixels=inside_changed,
            inside_mask_mean_abs_diff=inside_mean,
            inside_mask_max_abs_diff=inside_max,
        )

    return StallCompositeResult(
        stall_id=plan.spec.stall_id,
        accepted=True,
        refusal_reasons=(),
        frames=rendered_frames,
        max_seam_ring_mae_u8=max_ring_mae,
    )
