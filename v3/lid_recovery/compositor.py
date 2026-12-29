"""Linear-light periocular donor compositing with photometric harmonization and strict invariants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .contracts import (
    EYE_SIDES,
    LidRecoveryError,
    OcularFrameRecord,
    REASON_ANCHOR_GEOMETRY_ERROR,
    REASON_BROW_CHEEK_INTRUSION,
    REASON_EMPTY_MASK,
    REASON_LOW_FRAME_CONFIDENCE,
    REASON_LOW_SPAN_CONFIDENCE,
    REASON_LOW_TARGET_CONFIDENCE,
    REASON_NO_VALID_DONORS,
    REASON_SEAM_PHOTOMETRIC_MISMATCH,
    REASON_TRAJECTORY_FRAGMENTED,
    REASON_UNTRUSTED_TARGET_GEOMETRY,
    RecoveryConfig,
    StallSpanSpec,
)
from .geometry import (
    EyePeriocularMasks,
    FrameGeometry,
    RgbPatch,
    as_rgb_patch,
    build_eye_periocular_masks,
    fit_donor_to_target_geometry,
    linear_to_srgb_u8,
    srgb_u8_to_linear,
)
from .planner import DonorCandidate, PlannedStallFrame, StallPlan, plan_stall_trajectory
from .seam import (
    PairSeamAssessment,
    SeamDiagnosticSample,
    apply_gain_field,
    fit_ring_gain_plane,
    is_raw_gain_out_of_bounds,
    measure_ring_seam_u8,
    warp_donor_roi_linear,
)


@dataclass(frozen=True)
class EyeCompositeMetrics:
    """Per-eye compositing diagnostics and strict pre-encode pixel deltas."""

    side: str
    gain_rgb_dc: tuple[float, float, float]
    seam_ring_mae_u8: float
    seam_ring_p95_u8: float
    raw_dc_gain: tuple[float, float, float]
    ring_pixel_count: int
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
            "raw_dc_gain": [round(float(v), 4) for v in self.raw_dc_gain],
            "seam_ring_mae_u8": round(float(self.seam_ring_mae_u8), 3),
            "seam_ring_p95_u8": round(float(self.seam_ring_p95_u8), 3),
            "ring_pixel_count": int(self.ring_pixel_count),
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
    max_seam_ring_p95_u8: float = 0.0
    worst_seam_mae: SeamDiagnosticSample | None = None
    worst_seam_p95: SeamDiagnosticSample | None = None
    failing_frames: tuple[SeamDiagnosticSample, ...] = field(default_factory=tuple)


@dataclass
class _PreparedEyeStage:
    side: str
    masks: EyePeriocularMasks
    donor_roi_lin: np.ndarray  # (H_roi, W_roi, 3) float32
    target_roi_lin: np.ndarray  # (H_roi, W_roi, 3) float32
    target_roi_u8: np.ndarray  # (H_roi, W_roi, 3) uint8
    gain_params: np.ndarray  # (3, 3) float64: per-channel [a, b_u, d_v]
    raw_dc_gain: np.ndarray  # (3,) float64 unclamped DC gain for mismatch detection
    raw_gain_out_of_bounds: bool
    u_norm: np.ndarray  # (H_roi, W_roi) float32
    v_norm: np.ndarray  # (H_roi, W_roi) float32


def _smooth_gain_sequence(
    gains: Sequence[np.ndarray],
    sigma: float,
) -> list[np.ndarray]:
    """Smooth (3, 3) linear photometric gain planes smoothly across a contiguous sequence."""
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


def _smooth_gain_sequence_by_segments(
    gains: Sequence[np.ndarray],
    donor_ids: Sequence[int],
    sigma: float,
    *,
    per_segment: bool,
) -> list[np.ndarray]:
    """Smooth gain planes per contiguous donor run so exposure jumps never bleed across segments."""
    n = len(gains)
    if n <= 1 or sigma <= 0.0 or not per_segment:
        return _smooth_gain_sequence(gains, sigma)
    out: list[np.ndarray] = [g.copy() for g in gains]
    seg_start = 0
    for k in range(1, n + 1):
        is_break = (k == n) or ((int(donor_ids[k]) - int(donor_ids[k - 1])) not in (0, 1, 2))
        if is_break:
            smoothed = _smooth_gain_sequence(gains[seg_start:k], sigma)
            out[seg_start:k] = smoothed
            seg_start = k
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
    target_frames_rgb: Mapping[int, np.ndarray | RgbPatch],
    donor_frames_rgb: Mapping[int, np.ndarray | RgbPatch],
    geometries: Sequence[FrameGeometry],
    cfg: RecoveryConfig,
    *,
    verify_only: bool = False,
) -> StallCompositeResult:
    """Atomically render and validate all frames in an accepted stall span.

    Evaluates ALL frames and BOTH eyes across the span before deciding pass/fail so that
    worst-frame / worst-eye harmonized seam MAE and p95 diagnostics are always logged even on
    failure, and no sparse harmonic PDE work is wasted on rejected trajectories.
    If ANY frame fails geometry, brow/cheek, or seam photometric checks, the ENTIRE stall span
    is atomically refused (passthrough) so no single-frame glitch or flicker can occur.
    """
    if not plan.accepted or not plan.frames:
        return StallCompositeResult(
            stall_id=plan.spec.stall_id,
            accepted=False,
            refusal_reasons=plan.refusal_reasons,
            max_seam_ring_mae_u8=plan.max_seam_ring_mae_u8,
            max_seam_ring_p95_u8=plan.max_seam_ring_p95_u8,
            worst_seam_mae=plan.worst_seam_mae,
            worst_seam_p95=plan.worst_seam_p95,
        )

    # Stage 1: Prepare masks, warped linear ROIs, and raw per-frame photometric gain fits across ALL frames
    prepared_by_frame: list[tuple[PlannedStallFrame, dict[str, _PreparedEyeStage]]] = []
    refusal_reasons: list[str] = []
    failing_samples: list[SeamDiagnosticSample] = []

    for pf in plan.frames:
        ti = pf.target_spec.frame_index
        di = pf.donor.frame_index
        t_patch = as_rgb_patch(target_frames_rgb[ti])
        d_src = donor_frames_rgb[di]
        t_geom = geometries[ti]
        d_geom = geometries[di]

        anc_fit = pf.match.anchor_fit
        if anc_fit is None or not anc_fit.valid or anc_fit.eye_transforms is None:
            anc_fit = fit_donor_to_target_geometry(d_geom, t_geom, cfg)
        if not anc_fit.valid or anc_fit.eye_transforms is None or d_geom.eyes is None:
            refusal_reasons.append(REASON_ANCHOR_GEOMETRY_ERROR)
            failing_samples.append(
                SeamDiagnosticSample(
                    frame_index=ti,
                    donor_frame=di,
                    side="binocular",
                    seam_ring_mae_u8=0.0,
                    seam_ring_p95_u8=0.0,
                    raw_dc_gain=(1.0, 1.0, 1.0),
                    ring_pixel_count=0,
                    exceeded_mae=False,
                    exceeded_p95=False,
                    exceeded_raw_gain=False,
                    reason=REASON_ANCHOR_GEOMETRY_ERROR,
                )
            )
            continue

        eye_stages: dict[str, _PreparedEyeStage] = {}
        frame_geom_ok = True
        for side in EYE_SIDES:
            eye_tf = anc_fit.eye_transforms[side]
            masks = build_eye_periocular_masks(
                side,
                d_geom.eyes[side],
                t_geom,
                eye_tf.affine_2x3,
                cfg,
                compute_alpha=not verify_only,
            )
            empty_mask = (not np.any(masks.core_mask)) or (not np.any(masks.outer_mask))
            tgt_roi_u8 = t_patch.slice_roi_u8(masks.x0, masks.y0, masks.x1, masks.y1)
            tgt_roi_lin = srgb_u8_to_linear(tgt_roi_u8)
            donor_roi_lin = warp_donor_roi_linear(
                d_src, eye_tf.affine_2x3, masks.x0, masks.y0, masks.x1, masks.y1
            )
            g_params, raw_dc, u_n, v_n = fit_ring_gain_plane(
                donor_roi_lin, tgt_roi_lin, masks.ring_mask, cfg
            )
            raw_oob = is_raw_gain_out_of_bounds(raw_dc, cfg)

            if masks.brow_cheek_intrusion:
                refusal_reasons.append(REASON_BROW_CHEEK_INTRUSION)
                frame_geom_ok = False
                failing_samples.append(
                    SeamDiagnosticSample(
                        frame_index=ti,
                        donor_frame=di,
                        side=side,
                        seam_ring_mae_u8=0.0,
                        seam_ring_p95_u8=0.0,
                        raw_dc_gain=(float(raw_dc[0]), float(raw_dc[1]), float(raw_dc[2])),
                        ring_pixel_count=int(np.count_nonzero(masks.ring_mask)),
                        exceeded_mae=False,
                        exceeded_p95=False,
                        exceeded_raw_gain=raw_oob,
                        reason=REASON_BROW_CHEEK_INTRUSION,
                    )
                )
            elif empty_mask:
                refusal_reasons.append(REASON_EMPTY_MASK)
                frame_geom_ok = False
                failing_samples.append(
                    SeamDiagnosticSample(
                        frame_index=ti,
                        donor_frame=di,
                        side=side,
                        seam_ring_mae_u8=0.0,
                        seam_ring_p95_u8=0.0,
                        raw_dc_gain=(float(raw_dc[0]), float(raw_dc[1]), float(raw_dc[2])),
                        ring_pixel_count=int(np.count_nonzero(masks.ring_mask)),
                        exceeded_mae=False,
                        exceeded_p95=False,
                        exceeded_raw_gain=raw_oob,
                        reason=REASON_EMPTY_MASK,
                    )
                )

            eye_stages[side] = _PreparedEyeStage(
                side=side,
                masks=masks,
                donor_roi_lin=donor_roi_lin,
                target_roi_lin=tgt_roi_lin,
                target_roi_u8=tgt_roi_u8,
                gain_params=g_params,
                raw_dc_gain=raw_dc,
                raw_gain_out_of_bounds=raw_oob,
                u_norm=u_n,
                v_norm=v_n,
            )

        if frame_geom_ok or len(eye_stages) == 2:
            prepared_by_frame.append((pf, eye_stages))

    # Stage 2: Smooth per-eye photometric gain planes (per contiguous donor segment by default)
    smoothed_gains: dict[str, list[np.ndarray]] = {}
    prep_donor_ids = [pf.donor.frame_index for pf, _ in prepared_by_frame]
    for side in EYE_SIDES:
        raw_seq = [stages[side].gain_params for _, stages in prepared_by_frame]
        smoothed_gains[side] = _smooth_gain_sequence_by_segments(
            raw_seq,
            prep_donor_ids,
            cfg.temporal_gain_smooth_sigma,
            per_segment=cfg.smooth_gain_per_segment,
        )

    # Stage 3A: Evaluate harmonized per-eye seam MAE & p95 across ALL frames & BOTH eyes
    # before running sparse harmonic solves so refusal logs exact worst frame/eye/values.
    harm_cache: list[dict[str, tuple[np.ndarray, np.ndarray, float, float, int]]] = []
    max_ring_mae = 0.0
    max_ring_p95 = 0.0
    worst_mae_sample: SeamDiagnosticSample | None = None
    worst_p95_sample: SeamDiagnosticSample | None = None

    for k, (pf, stages) in enumerate(prepared_by_frame):
        ti = pf.target_spec.frame_index
        di = pf.donor.frame_index
        frame_harm: dict[str, tuple[np.ndarray, np.ndarray, float, float, int]] = {}
        for side in EYE_SIDES:
            st = stages[side]
            m = st.masks
            g_smooth = smoothed_gains[side][k]
            donor_harm_lin = apply_gain_field(st.donor_roi_lin, g_smooth, st.u_norm, st.v_norm, cfg)
            harm_u8 = linear_to_srgb_u8(donor_harm_lin)
            ring_mae, ring_p95, ring_count = measure_ring_seam_u8(
                harm_u8, st.target_roi_u8, m.ring_mask
            )
            exceeded_mae = ring_mae > cfg.max_seam_ring_mae_u8
            exceeded_p95 = ring_p95 > cfg.max_seam_ring_p95_u8
            seam_bad = exceeded_mae or exceeded_p95 or st.raw_gain_out_of_bounds
            sample = SeamDiagnosticSample(
                frame_index=ti,
                donor_frame=di,
                side=side,
                seam_ring_mae_u8=ring_mae,
                seam_ring_p95_u8=ring_p95,
                raw_dc_gain=(
                    float(st.raw_dc_gain[0]),
                    float(st.raw_dc_gain[1]),
                    float(st.raw_dc_gain[2]),
                ),
                ring_pixel_count=ring_count,
                exceeded_mae=exceeded_mae,
                exceeded_p95=exceeded_p95,
                exceeded_raw_gain=st.raw_gain_out_of_bounds,
                reason=REASON_SEAM_PHOTOMETRIC_MISMATCH if seam_bad else None,
            )
            if worst_mae_sample is None or ring_mae > max_ring_mae:
                max_ring_mae = ring_mae
                worst_mae_sample = sample
            if worst_p95_sample is None or ring_p95 > max_ring_p95:
                max_ring_p95 = ring_p95
                worst_p95_sample = sample
            if seam_bad:
                refusal_reasons.append(REASON_SEAM_PHOTOMETRIC_MISMATCH)
                failing_samples.append(sample)

            frame_harm[side] = (donor_harm_lin, harm_u8, ring_mae, ring_p95, ring_count)
        harm_cache.append(frame_harm)

    if refusal_reasons:
        return StallCompositeResult(
            stall_id=plan.spec.stall_id,
            accepted=False,
            refusal_reasons=tuple(dict.fromkeys(refusal_reasons)),
            max_seam_ring_mae_u8=max_ring_mae,
            max_seam_ring_p95_u8=max_ring_p95,
            worst_seam_mae=worst_mae_sample,
            worst_seam_p95=worst_p95_sample,
            failing_frames=tuple(failing_samples),
        )

    if verify_only:
        return StallCompositeResult(
            stall_id=plan.spec.stall_id,
            accepted=True,
            refusal_reasons=(),
            frames={},
            max_seam_ring_mae_u8=max_ring_mae,
            max_seam_ring_p95_u8=max_ring_p95,
            worst_seam_mae=worst_mae_sample,
            worst_seam_p95=worst_p95_sample,
            failing_frames=(),
        )

    # Stage 3B: Render each frame with screened harmonic seamless blending & verify all invariants
    rendered_frames: dict[int, RenderedStallFrame] = {}

    for k, (pf, stages) in enumerate(prepared_by_frame):
        ti = pf.target_spec.frame_index
        di = pf.donor.frame_index
        src_obj = target_frames_rgb[ti]
        if isinstance(src_obj, RgbPatch):
            raise LidRecoveryError(
                f"Full target RGB frame required for rendering frame {ti} when verify_only=False"
            )
        src_rgb = src_obj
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
            donor_harm_lin, harm_u8, ring_mae, ring_p95, ring_count = harm_cache[k][side]

            # Anti-double-iris invariant: both donor and target eye apertures inside safe orbital
            # bounds must be strictly locked to alpha == 1.0 (never crossfading two irises!)
            eye_ap_union = (m.donor_aperture_mask | m.target_aperture_mask) & m.safe_orbital_mask
            if np.any(eye_ap_union) and float(np.min(m.alpha[eye_ap_union])) < 0.9999:
                raise LidRecoveryError(
                    f"Anti-double-iris alpha lock violated at frame {ti} ({side})"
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
                seam_ring_p95_u8=ring_p95,
                raw_dc_gain=(
                    float(st.raw_dc_gain[0]),
                    float(st.raw_dc_gain[1]),
                    float(st.raw_dc_gain[2]),
                ),
                ring_pixel_count=ring_count,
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
        max_seam_ring_p95_u8=max_ring_p95,
        worst_seam_mae=worst_mae_sample,
        worst_seam_p95=worst_p95_sample,
        failing_frames=(),
    )


@dataclass(frozen=True)
class StallAttemptSummary:
    """Structured diagnostic record for one planned/verified coherent trajectory attempt."""

    attempt_index: int
    status: str  # "accepted" | "rejected_planner" | "rejected_compositor"
    donor_ids: tuple[int, ...]
    donor_segments: tuple[tuple[int, int], ...]
    num_jumps: int
    min_confidence: float
    mean_confidence: float
    max_seam_ring_mae_u8: float
    max_seam_ring_p95_u8: float
    worst_seam_mae: SeamDiagnosticSample | None
    worst_seam_p95: SeamDiagnosticSample | None
    refusal_reasons: tuple[str, ...]
    failing_frames_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_index": int(self.attempt_index),
            "status": self.status,
            "donor_ids": list(self.donor_ids),
            "donor_segments": [list(seg) for seg in self.donor_segments],
            "num_jumps": int(self.num_jumps),
            "min_confidence": round(float(self.min_confidence), 4),
            "mean_confidence": round(float(self.mean_confidence), 4),
            "max_seam_ring_mae_u8": round(float(self.max_seam_ring_mae_u8), 3),
            "max_seam_ring_p95_u8": round(float(self.max_seam_ring_p95_u8), 3),
            "worst_seam_mae": (
                None if self.worst_seam_mae is None else self.worst_seam_mae.to_dict()
            ),
            "worst_seam_p95": (
                None if self.worst_seam_p95 is None else self.worst_seam_p95.to_dict()
            ),
            "refusal_reasons": list(self.refusal_reasons),
            "failing_frames_count": int(self.failing_frames_count),
        }


@dataclass(frozen=True)
class StallRecoveryExecution:
    """Final stall plan, composite verification/render result, and bounded retry history."""

    plan: StallPlan
    composite: StallCompositeResult
    attempts: tuple[StallAttemptSummary, ...]


def _split_planned_segments(
    frames: Sequence[PlannedStallFrame],
) -> list[tuple[tuple[int, int], list[PlannedStallFrame]]]:
    if not frames:
        return []
    groups: list[list[PlannedStallFrame]] = [[frames[0]]]
    for pf in frames[1:]:
        prev_d = groups[-1][-1].donor.frame_index
        cur_d = pf.donor.frame_index
        if (cur_d - prev_d) in (0, 1, 2):
            groups[-1].append(pf)
        else:
            groups.append([pf])
    return [((g[0].donor.frame_index, g[-1].donor.frame_index), g) for g in groups]


def _comp_violation_score(comp: StallCompositeResult, cfg: RecoveryConfig) -> float:
    return max(
        comp.max_seam_ring_mae_u8 / max(1e-6, cfg.max_seam_ring_mae_u8),
        comp.max_seam_ring_p95_u8 / max(1e-6, cfg.max_seam_ring_p95_u8),
    )


def plan_and_composite_stall(
    spec: StallSpanSpec,
    records: Sequence[OcularFrameRecord],
    geometries: Sequence[FrameGeometry],
    donors: Sequence[DonorCandidate],
    target_frames_rgb: Mapping[int, np.ndarray | RgbPatch],
    donor_frames_rgb: Mapping[int, np.ndarray | RgbPatch],
    cfg: RecoveryConfig,
    *,
    verify_only: bool = False,
) -> StallRecoveryExecution:
    """Plan seam-aware coherent donor trajectory and retry bounded alternates on rejection.

    Preserves strict color limits and occlusion protections: every accepted trajectory must pass
    the full span-level ``composite_stall_span`` checks. On refusal, logs exact worst frame/eye
    and harmonized seam MAE/p95 values across all attempted coherent trajectories.
    """
    seam_cache: dict[tuple[int, int], PairSeamAssessment] = {}
    excluded_pairs: set[tuple[int, int]] = set()
    failed_segment_ranges: list[tuple[int, int]] = []
    attempts: list[StallAttemptSummary] = []

    best_rejected_plan: StallPlan | None = None
    best_rejected_comp: StallCompositeResult | None = None
    best_rejected_score = float("inf")
    last_plan: StallPlan | None = None
    last_comp: StallCompositeResult | None = None

    max_attempts = 1 + int(cfg.max_trajectory_retries)
    for attempt_idx in range(max_attempts):
        plan = plan_stall_trajectory(
            spec,
            records,
            geometries,
            donors,
            cfg,
            target_rgb=target_frames_rgb,
            donor_rgb=donor_frames_rgb,
            seam_cache=seam_cache,
            excluded_pairs=excluded_pairs if excluded_pairs else None,
        )
        last_plan = plan

        if not plan.accepted:
            comp_ref = StallCompositeResult(
                stall_id=spec.stall_id,
                accepted=False,
                refusal_reasons=plan.refusal_reasons,
                max_seam_ring_mae_u8=plan.max_seam_ring_mae_u8,
                max_seam_ring_p95_u8=plan.max_seam_ring_p95_u8,
                worst_seam_mae=plan.worst_seam_mae,
                worst_seam_p95=plan.worst_seam_p95,
            )
            last_comp = comp_ref
            attempts.append(
                StallAttemptSummary(
                    attempt_index=attempt_idx,
                    status="rejected_planner",
                    donor_ids=plan.donor_ids,
                    donor_segments=plan.donor_segments,
                    num_jumps=plan.num_jumps,
                    min_confidence=plan.min_confidence,
                    mean_confidence=plan.mean_confidence,
                    max_seam_ring_mae_u8=plan.max_seam_ring_mae_u8,
                    max_seam_ring_p95_u8=plan.max_seam_ring_p95_u8,
                    worst_seam_mae=plan.worst_seam_mae,
                    worst_seam_p95=plan.worst_seam_p95,
                    refusal_reasons=plan.refusal_reasons,
                    failing_frames_count=len(plan.infeasible_seam_steps),
                )
            )
            # Stop immediately if no feasible path exists or target itself is untrusted
            if (
                not plan.frames
                or REASON_NO_VALID_DONORS in plan.refusal_reasons
                or REASON_UNTRUSTED_TARGET_GEOMETRY in plan.refusal_reasons
                or REASON_LOW_TARGET_CONFIDENCE in plan.refusal_reasons
                or attempt_idx + 1 >= max_attempts
            ):
                break

            before_sz = len(excluded_pairs)
            if (
                REASON_LOW_FRAME_CONFIDENCE in plan.refusal_reasons
                or REASON_LOW_SPAN_CONFIDENCE in plan.refusal_reasons
            ):
                worst_pf = min(plan.frames, key=lambda pf: pf.match.confidence)
                excluded_pairs.add((worst_pf.target_spec.frame_index, worst_pf.donor.frame_index))
            elif REASON_TRAJECTORY_FRAGMENTED in plan.refusal_reasons:
                seg_groups = _split_planned_segments(plan.frames)
                smallest_seg = min(seg_groups, key=lambda item: (len(item[1]), -item[1][0].match.unary_cost))
                for pf in smallest_seg[1]:
                    excluded_pairs.add((pf.target_spec.frame_index, pf.donor.frame_index))
            if len(excluded_pairs) == before_sz:
                break
            continue

        comp = composite_stall_span(
            plan,
            target_frames_rgb,
            donor_frames_rgb,
            geometries,
            cfg,
            verify_only=verify_only,
        )
        last_comp = comp
        attempts.append(
            StallAttemptSummary(
                attempt_index=attempt_idx,
                status="accepted" if comp.accepted else "rejected_compositor",
                donor_ids=plan.donor_ids,
                donor_segments=plan.donor_segments,
                num_jumps=plan.num_jumps,
                min_confidence=plan.min_confidence,
                mean_confidence=plan.mean_confidence,
                max_seam_ring_mae_u8=comp.max_seam_ring_mae_u8,
                max_seam_ring_p95_u8=comp.max_seam_ring_p95_u8,
                worst_seam_mae=comp.worst_seam_mae,
                worst_seam_p95=comp.worst_seam_p95,
                refusal_reasons=comp.refusal_reasons,
                failing_frames_count=len(comp.failing_frames),
            )
        )
        if comp.accepted:
            return StallRecoveryExecution(
                plan=plan,
                composite=comp,
                attempts=tuple(attempts),
            )

        v_score = _comp_violation_score(comp, cfg)
        if best_rejected_comp is None or v_score < best_rejected_score:
            best_rejected_score = v_score
            best_rejected_plan = plan
            best_rejected_comp = comp

        if attempt_idx + 1 >= max_attempts:
            break

        before_sz = len(excluded_pairs)
        failed_frame_set: set[int] = set()
        for fs in comp.failing_frames:
            excluded_pairs.add((fs.frame_index, fs.donor_frame))
            failed_frame_set.add(fs.frame_index)

        # If a contiguous donor segment fails on >=2 target frames, has <=2 frames, or overlaps
        # a previously failed donor neighborhood, exclude that donor range for those target frames
        # so retries move to a genuinely alternate coherent donor sequence instead of shifting +1.
        for seg_bounds, seg_frames in _split_planned_segments(plan.frames):
            seg_fail_count = sum(
                1 for pf in seg_frames if pf.target_spec.frame_index in failed_frame_set
            )
            if seg_fail_count == 0:
                continue
            seg_lo, seg_hi = seg_bounds
            overlapping = [
                (p_lo, p_hi)
                for p_lo, p_hi in failed_segment_ranges
                if seg_lo <= p_hi + 2 and p_lo <= seg_hi + 2
            ]
            failed_segment_ranges.append(seg_bounds)
            if seg_fail_count >= 2 or len(seg_frames) <= 2 or len(overlapping) > 0:
                excl_lo = min([seg_lo, *(p_lo for p_lo, _ in overlapping)])
                excl_hi = max([seg_hi, *(p_hi for _, p_hi in overlapping)])
                for pf in seg_frames:
                    for d_id in range(excl_lo, excl_hi + 1):
                        excluded_pairs.add((pf.target_spec.frame_index, d_id))

        if len(excluded_pairs) == before_sz:
            break

    # All attempts refused: report best rejected composite attempt (if any reached compositing)
    # so diagnostics always include real worst frame/eye/MAE/p95 alongside full attempt history.
    if best_rejected_plan is not None and best_rejected_comp is not None:
        return StallRecoveryExecution(
            plan=best_rejected_plan,
            composite=best_rejected_comp,
            attempts=tuple(attempts),
        )
    assert last_plan is not None and last_comp is not None
    return StallRecoveryExecution(
        plan=last_plan,
        composite=last_comp,
        attempts=tuple(attempts),
    )
