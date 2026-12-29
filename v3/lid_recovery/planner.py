"""Same-take binocular donor pool, match scoring, and Viterbi smooth trajectory planner."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .contracts import (
    DONOR_ROLE_OPEN_BINOCULAR,
    DONOR_ROLE_TRANSITIONAL_REOPENING,
    EYE_SIDES,
    OcularFrameRecord,
    REASON_ANCHOR_GEOMETRY_ERROR,
    REASON_BROW_CHEEK_INTRUSION,
    REASON_CLOSURE_PHASE_MISMATCH,
    REASON_EMPTY_MASK,
    REASON_EXPRESSION_MISMATCH,
    REASON_GAZE_MISMATCH,
    REASON_LIGHTING_MISMATCH,
    REASON_LOW_FRAME_CONFIDENCE,
    REASON_LOW_SPAN_CONFIDENCE,
    REASON_LOW_TARGET_CONFIDENCE,
    REASON_NO_VALID_DONORS,
    REASON_POSE_MISMATCH,
    REASON_SEAM_PHOTOMETRIC_MISMATCH,
    REASON_TRAJECTORY_FRAGMENTED,
    REASON_UNTRUSTED_TARGET_GEOMETRY,
    RecoveryConfig,
    StallSpanSpec,
    StallTargetFrame,
)
from .geometry import (
    BinocularAnchorFit,
    FrameGeometry,
    RgbPatch,
    compute_ring_thumbnail_similarity,
    fit_donor_to_target_geometry,
)
from .seam import PairSeamAssessment, SeamDiagnosticSample, evaluate_pair_seam
from .trace import (
    is_directed_closure_frame,
    is_expressive_closure_frame,
    is_protected_or_new_blink_frame,
)


@dataclass(frozen=True)
class DonorCandidate:
    """One eligible same-take binocular donor frame (either clean open or transitional)."""

    frame_index: int
    role: str  # DONOR_ROLE_OPEN_BINOCULAR | DONOR_ROLE_TRANSITIONAL_REOPENING
    raw_closure: float
    raw_left_closure: float
    raw_right_closure: float
    observed_lid_phase: str
    gaze_yaw_deg: float
    gaze_pitch_deg: float
    gaze_accepted: bool
    open_iris_confidence: float
    lid_edge_confidence: float
    iris_smeared: bool
    iris_occluded: bool
    iris_texture_flicker: float
    sharpness_ratio: float
    raw_aperture_norm: float | None = None


@dataclass(frozen=True)
class PairMatchAssessment:
    """Detailed match metrics and confidence for pairing one donor frame with one target frame."""

    target_frame: int
    donor_frame: int
    donor_role: str
    eligible: bool
    rejection_reason: str | None
    unary_cost: float
    confidence: float
    pose_weighted_deg: float
    pose_yaw_diff_deg: float
    pose_pitch_diff_deg: float
    pose_roll_diff_deg: float
    closure_error: float
    gaze_error_deg: float
    expression_error: float
    lighting_lab_delta_e: float
    ring_luma_mae: float
    ring_ncc_01: float
    anchor_residual_norm: float
    canthus_residual_norm: float
    anchor_residual_px: float
    anchor_fit: BinocularAnchorFit | None = None
    seam_left_mae_u8: float | None = None
    seam_left_p95_u8: float | None = None
    seam_right_mae_u8: float | None = None
    seam_right_p95_u8: float | None = None
    seam_max_mae_u8: float | None = None
    seam_max_p95_u8: float | None = None
    seam_worst_eye: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "target_frame": self.target_frame,
            "donor_frame": self.donor_frame,
            "donor_role": self.donor_role,
            "confidence": round(float(self.confidence), 4),
            "unary_cost": round(float(self.unary_cost), 4),
            "pose_weighted_deg": round(float(self.pose_weighted_deg), 3),
            "pose_yaw_diff_deg": round(float(self.pose_yaw_diff_deg), 3),
            "pose_pitch_diff_deg": round(float(self.pose_pitch_diff_deg), 3),
            "pose_roll_diff_deg": round(float(self.pose_roll_diff_deg), 3),
            "closure_error": round(float(self.closure_error), 4),
            "gaze_error_deg": round(float(self.gaze_error_deg), 3),
            "expression_error": round(float(self.expression_error), 4),
            "lighting_lab_delta_e": round(float(self.lighting_lab_delta_e), 3),
            "ring_luma_mae": round(float(self.ring_luma_mae), 3),
            "ring_ncc_01": round(float(self.ring_ncc_01), 4),
            "anchor_residual_norm": round(float(self.anchor_residual_norm), 5),
            "canthus_residual_norm": round(float(self.canthus_residual_norm), 5),
            "anchor_residual_px": round(float(self.anchor_residual_px), 3),
        }
        if self.seam_max_mae_u8 is not None:
            out["seam_left_mae_u8"] = (
                None if self.seam_left_mae_u8 is None else round(float(self.seam_left_mae_u8), 3)
            )
            out["seam_left_p95_u8"] = (
                None if self.seam_left_p95_u8 is None else round(float(self.seam_left_p95_u8), 3)
            )
            out["seam_right_mae_u8"] = (
                None if self.seam_right_mae_u8 is None else round(float(self.seam_right_mae_u8), 3)
            )
            out["seam_right_p95_u8"] = (
                None if self.seam_right_p95_u8 is None else round(float(self.seam_right_p95_u8), 3)
            )
            out["seam_max_mae_u8"] = round(float(self.seam_max_mae_u8), 3)
            out["seam_max_p95_u8"] = (
                None if self.seam_max_p95_u8 is None else round(float(self.seam_max_p95_u8), 3)
            )
            out["seam_worst_eye"] = self.seam_worst_eye
        return out


@dataclass(frozen=True)
class PlannedStallFrame:
    """One frame's planned donor assignment inside a stall span."""

    target_spec: StallTargetFrame
    donor: DonorCandidate
    match: PairMatchAssessment


@dataclass(frozen=True)
class StallPlan:
    """Complete trajectory plan (or fail-closed refusal) for one detected stall span."""

    spec: StallSpanSpec
    accepted: bool
    refusal_reasons: tuple[str, ...] = field(default_factory=tuple)
    rejection_histogram: Mapping[str, int] = field(default_factory=dict)
    frames: tuple[PlannedStallFrame, ...] = field(default_factory=tuple)
    donor_ids: tuple[int, ...] = field(default_factory=tuple)
    donor_segments: tuple[tuple[int, int], ...] = field(default_factory=tuple)
    num_jumps: int = 0
    min_confidence: float = 0.0
    mean_confidence: float = 0.0
    max_pose_error_deg: float = 0.0
    max_gaze_error_deg: float = 0.0
    max_closure_error: float = 0.0
    max_anchor_residual_px: float = 0.0
    exit_gaze_delta_deg: float | None = None
    exit_closure_delta: float | None = None
    exit_aperture_delta_norm: float | None = None
    exit_velocity_mismatch: float | None = None
    max_seam_ring_mae_u8: float = 0.0
    max_seam_ring_p95_u8: float = 0.0
    worst_seam_mae: SeamDiagnosticSample | None = None
    worst_seam_p95: SeamDiagnosticSample | None = None
    infeasible_seam_steps: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stall_id": self.spec.stall_id,
            "core_span": [self.spec.core_start, self.spec.core_end],
            "effective_span": [self.spec.effective_start, self.spec.effective_end],
            "pre_blink_open_frame": self.spec.pre_blink_open_frame,
            "post_stall_open_frame": self.spec.post_stall_open_frame,
            "exit_return_frame": self.spec.exit_return_frame,
            "status": "accepted" if self.accepted else "refused",
            "refusal_reasons": list(self.refusal_reasons),
            "rejection_histogram": dict(self.rejection_histogram),
            "donor_ids": list(self.donor_ids),
            "donor_segments": [list(seg) for seg in self.donor_segments],
            "num_jumps": int(self.num_jumps),
            "min_confidence": round(float(self.min_confidence), 4),
            "mean_confidence": round(float(self.mean_confidence), 4),
            "max_pose_error_deg": round(float(self.max_pose_error_deg), 3),
            "max_gaze_error_deg": round(float(self.max_gaze_error_deg), 3),
            "max_closure_error": round(float(self.max_closure_error), 4),
            "max_anchor_residual_px": round(float(self.max_anchor_residual_px), 3),
            "max_seam_ring_mae_u8": round(float(self.max_seam_ring_mae_u8), 3),
            "max_seam_ring_p95_u8": round(float(self.max_seam_ring_p95_u8), 3),
            "worst_seam_mae": (
                None if self.worst_seam_mae is None else self.worst_seam_mae.to_dict()
            ),
            "worst_seam_p95": (
                None if self.worst_seam_p95 is None else self.worst_seam_p95.to_dict()
            ),
            "infeasible_seam_steps": list(self.infeasible_seam_steps),
            "exit_gaze_delta_deg": (
                None if self.exit_gaze_delta_deg is None else round(float(self.exit_gaze_delta_deg), 3)
            ),
            "exit_closure_delta": (
                None if self.exit_closure_delta is None else round(float(self.exit_closure_delta), 4)
            ),
            "exit_aperture_delta_norm": (
                None
                if self.exit_aperture_delta_norm is None
                else round(float(self.exit_aperture_delta_norm), 4)
            ),
            "exit_velocity_mismatch": (
                None
                if self.exit_velocity_mismatch is None
                else round(float(self.exit_velocity_mismatch), 4)
            ),
            "per_frame": [
                {
                    "frame_index": pf.target_spec.frame_index,
                    "target_role": pf.target_spec.role,
                    "raw_closure": round(float(pf.target_spec.raw_closure), 4),
                    "target_closure": round(float(pf.target_spec.target_closure), 4),
                    "donor_frame": pf.donor.frame_index,
                    "donor_role": pf.donor.role,
                    "donor_raw_closure": round(float(pf.donor.raw_closure), 4),
                    "donor_raw_aperture_norm": (
                        None
                        if pf.donor.raw_aperture_norm is None
                        else round(float(pf.donor.raw_aperture_norm), 4)
                    ),
                    "donor_observed_phase": pf.donor.observed_lid_phase,
                    "match": pf.match.to_summary_dict(),
                }
                for pf in self.frames
            ],
        }


def _mean_eye_sharpness(geom: FrameGeometry) -> float | None:
    if not geom.trusted or geom.eyes is None:
        return None
    vals = [geom.eyes[s].sharpness_score for s in EYE_SIDES if geom.eyes[s].sharpness_score is not None]
    if len(vals) < 2:
        return None
    return 0.5 * (float(vals[0]) + float(vals[1]))


def build_donor_pool(
    records: Sequence[OcularFrameRecord],
    geometries: Sequence[FrameGeometry],
    stall_spans: Sequence[StallSpanSpec],
    cfg: RecoveryConfig,
) -> tuple[list[DonorCandidate], dict[str, int]]:
    """Build same-take binocular donor pool with separate open-purity and transitional gates."""
    excluded_targets: set[int] = set()
    for sp in stall_spans:
        for fi in range(sp.effective_start, sp.effective_end + 1):
            excluded_targets.add(fi)

    # Clip-relative median open-eye sharpness baseline (resolution & exposure invariant)
    open_sharp_samples: list[float] = []
    for rec, geom in zip(records, geometries, strict=True):
        if rec.frame_index in excluded_targets or rec.cor_stall_corrected:
            continue
        if (
            rec.raw_mean_closure is not None
            and rec.raw_mean_closure <= cfg.open_closure_max
            and not rec.raw_left_iris_smeared
            and not rec.raw_right_iris_smeared
            and not rec.raw_left_iris_occluded
            and not rec.raw_right_iris_occluded
        ):
            sh = _mean_eye_sharpness(geom)
            if sh is not None and sh > 0.0:
                open_sharp_samples.append(sh)
    median_open_sharp = float(np.median(open_sharp_samples)) if open_sharp_samples else 0.0

    donors: list[DonorCandidate] = []
    stats = {
        "total_frames": len(records),
        "eligible_open_donors": 0,
        "eligible_transitional_donors": 0,
        "excluded_stall_or_target": 0,
        "excluded_untrusted_geometry": 0,
        "excluded_directed_or_expressive": 0,
        "excluded_closed": 0,
        "excluded_open_impure": 0,
        "excluded_asymmetric": 0,
    }

    for rec, geom in zip(records, geometries, strict=True):
        fi = rec.frame_index
        if fi in excluded_targets or rec.cor_stall_corrected:
            stats["excluded_stall_or_target"] += 1
            continue
        if (
            not geom.trusted
            or rec.tracking_confidence < cfg.min_donor_tracking_confidence
            or rec.lid_edge_confidence < cfg.min_donor_lid_edge_confidence
            or rec.head_pose is None
        ):
            stats["excluded_untrusted_geometry"] += 1
            continue
        if is_directed_closure_frame(rec) or is_expressive_closure_frame(rec, cfg):
            stats["excluded_directed_or_expressive"] += 1
            continue
        if (
            rec.raw_mean_closure is None
            or rec.raw_left_closure is None
            or rec.raw_right_closure is None
            or rec.raw_mean_closure >= cfg.transitional_closure_max
        ):
            stats["excluded_closed"] += 1
            continue

        cl = rec.raw_mean_closure
        asym = abs(rec.raw_left_closure - rec.raw_right_closure)
        smeared = rec.raw_left_iris_smeared or rec.raw_right_iris_smeared
        occluded = rec.raw_left_iris_occluded or rec.raw_right_iris_occluded
        sh = _mean_eye_sharpness(geom)
        sharp_ratio = (
            float(sh / median_open_sharp)
            if (sh is not None and median_open_sharp > 1e-6)
            else 1.0
        )

        # Open binocular donor tier: strict purity (un-smeared, unoccluded, accepted gaze, crisp)
        is_open_tier = cl <= cfg.open_closure_max
        if is_open_tier:
            open_pure = (
                not smeared
                and not occluded
                and rec.gaze_observation_accepted
                and min(rec.left_open_iris_confidence, rec.right_open_iris_confidence)
                >= cfg.min_donor_open_iris_confidence
                and sharp_ratio >= cfg.min_open_donor_sharpness_ratio
            )
            if asym > cfg.max_open_lid_asymmetry:
                stats["excluded_asymmetric"] += 1
                continue
            if open_pure:
                donors.append(
                    DonorCandidate(
                        frame_index=fi,
                        role=DONOR_ROLE_OPEN_BINOCULAR,
                        raw_closure=cl,
                        raw_left_closure=rec.raw_left_closure,
                        raw_right_closure=rec.raw_right_closure,
                        observed_lid_phase=rec.raw_observed_lid_phase,
                        gaze_yaw_deg=math.degrees(rec.cor_version_yaw_rad),
                        gaze_pitch_deg=math.degrees(rec.cor_version_pitch_rad),
                        gaze_accepted=rec.gaze_observation_accepted,
                        open_iris_confidence=rec.open_iris_confidence,
                        lid_edge_confidence=rec.lid_edge_confidence,
                        iris_smeared=smeared,
                        iris_occluded=occluded,
                        iris_texture_flicker=rec.iris_texture_flicker,
                        sharpness_ratio=sharp_ratio,
                        raw_aperture_norm=rec.raw_mean_aperture_norm,
                    )
                )
                stats["eligible_open_donors"] += 1
                continue
            # If slightly transitional (e.g. 0.12..0.16) and reopening, allow into transitional tier;
            # otherwise reject impure open frame (e.g. smeared pre-blink frames like 252-253).
            if cl < cfg.transitional_closure_min:
                stats["excluded_open_impure"] += 1
                continue

        # Transitional donor tier (real blinking mid-reopening / partial closure)
        if asym > cfg.max_transitional_lid_asymmetry:
            stats["excluded_asymmetric"] += 1
            continue
        donors.append(
            DonorCandidate(
                frame_index=fi,
                role=DONOR_ROLE_TRANSITIONAL_REOPENING,
                raw_closure=cl,
                raw_left_closure=rec.raw_left_closure,
                raw_right_closure=rec.raw_right_closure,
                observed_lid_phase=rec.raw_observed_lid_phase,
                gaze_yaw_deg=math.degrees(rec.cor_version_yaw_rad),
                gaze_pitch_deg=math.degrees(rec.cor_version_pitch_rad),
                gaze_accepted=rec.gaze_observation_accepted,
                open_iris_confidence=rec.open_iris_confidence,
                lid_edge_confidence=rec.lid_edge_confidence,
                iris_smeared=smeared,
                iris_occluded=occluded,
                iris_texture_flicker=rec.iris_texture_flicker,
                sharpness_ratio=sharp_ratio,
                raw_aperture_norm=rec.raw_mean_aperture_norm,
            )
        )
        stats["eligible_transitional_donors"] += 1

    return donors, stats


def _delta_e_lab(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def assess_pair_match(
    target_spec: StallTargetFrame,
    target_rec: OcularFrameRecord,
    target_geom: FrameGeometry,
    donor: DonorCandidate,
    donor_rec: OcularFrameRecord,
    donor_geom: FrameGeometry,
    cfg: RecoveryConfig,
) -> PairMatchAssessment:
    """Evaluate pose, blink phase, gaze, expression, lighting, and stable-anchor geometry."""
    ti = target_spec.frame_index
    di = donor.frame_index
    target_is_open_plateau = (
        target_spec.target_lid_phase == "open" and target_spec.target_closure <= 0.10
    )

    def _reject(
        reason: str,
        *,
        pose_w: float = 0.0,
        dy: float = 0.0,
        dp: float = 0.0,
        dr: float = 0.0,
        cl_err: float = 0.0,
        gaze_err: float = 0.0,
        expr_err: float = 0.0,
        lab_de: float = 0.0,
        ring_mae: float = 0.0,
        ring_ncc: float = 1.0,
        anc_norm: float = 0.0,
        canth_norm: float = 0.0,
        anc_px: float = 0.0,
    ) -> PairMatchAssessment:
        return PairMatchAssessment(
            target_frame=ti,
            donor_frame=di,
            donor_role=donor.role,
            eligible=False,
            rejection_reason=reason,
            unary_cost=float("inf"),
            confidence=0.0,
            pose_weighted_deg=pose_w,
            pose_yaw_diff_deg=dy,
            pose_pitch_diff_deg=dp,
            pose_roll_diff_deg=dr,
            closure_error=cl_err,
            gaze_error_deg=gaze_err,
            expression_error=expr_err,
            lighting_lab_delta_e=lab_de,
            ring_luma_mae=ring_mae,
            ring_ncc_01=ring_ncc,
            anchor_residual_norm=anc_norm,
            canthus_residual_norm=canth_norm,
            anchor_residual_px=anc_px,
            anchor_fit=None,
        )

    # 1. Blink phase & closure compatibility
    cl_err = abs(donor.raw_closure - target_spec.target_closure)
    if target_is_open_plateau:
        if donor.role != DONOR_ROLE_OPEN_BINOCULAR or cl_err > cfg.max_open_closure_error:
            return _reject(REASON_CLOSURE_PHASE_MISMATCH, cl_err=cl_err)
    else:
        if cl_err > cfg.max_transitional_closure_error:
            return _reject(REASON_CLOSURE_PHASE_MISMATCH, cl_err=cl_err)
        # Never jump straight to wide-open donor when target is still heavily closed (>= 0.50)
        if target_spec.target_closure >= 0.50 and donor.raw_closure < 0.25:
            return _reject(REASON_CLOSURE_PHASE_MISMATCH, cl_err=cl_err)

    # 2. Head pose match
    if target_rec.head_pose is None or donor_rec.head_pose is None:
        return _reject(REASON_POSE_MISMATCH, cl_err=cl_err)
    dy = abs(donor_rec.head_pose.yaw_deg - target_rec.head_pose.yaw_deg)
    dp = abs(donor_rec.head_pose.pitch_deg - target_rec.head_pose.pitch_deg)
    dr = abs(donor_rec.head_pose.roll_deg - target_rec.head_pose.roll_deg)
    pose_w = math.sqrt((1.4 * dy) ** 2 + (1.0 * dp) ** 2 + (0.7 * dr) ** 2)
    if (
        dy > cfg.max_pose_yaw_diff_deg
        or dp > cfg.max_pose_pitch_diff_deg
        or dr > cfg.max_pose_roll_diff_deg
        or pose_w > cfg.max_pose_weighted_deg
    ):
        return _reject(
            REASON_POSE_MISMATCH, pose_w=pose_w, dy=dy, dp=dp, dr=dr, cl_err=cl_err
        )

    # 3. Coherent gaze match
    gaze_err = math.hypot(
        donor.gaze_yaw_deg - target_spec.target_gaze_yaw_deg,
        donor.gaze_pitch_deg - target_spec.target_gaze_pitch_deg,
    )
    if target_spec.gaze_grounded:
        gaze_limit = (
            cfg.max_open_gaze_diff_deg
            if target_is_open_plateau
            else cfg.max_transitional_gaze_diff_deg
        )
        # Only enforce hard gaze bound on transitional frames if donor iris is not occluded
        if (target_is_open_plateau or not donor.iris_occluded) and gaze_err > gaze_limit:
            return _reject(
                REASON_GAZE_MISMATCH,
                pose_w=pose_w,
                dy=dy,
                dp=dp,
                dr=dr,
                cl_err=cl_err,
                gaze_err=gaze_err,
            )

    # 4. Upper-face expression compatibility (brow height, cheek proximity, expressive score)
    t_exp = target_geom.expression
    d_exp = donor_geom.expression
    if t_exp is None or d_exp is None:
        return _reject(REASON_UNTRUSTED_TARGET_GEOMETRY)
    brow_diff = 0.5 * (
        abs(d_exp.brow_height_left_norm - t_exp.brow_height_left_norm)
        + abs(d_exp.brow_height_right_norm - t_exp.brow_height_right_norm)
    )
    cheek_diff = 0.5 * (
        abs(d_exp.cheek_dist_left_norm - t_exp.cheek_dist_left_norm)
        + abs(d_exp.cheek_dist_right_norm - t_exp.cheek_dist_right_norm)
    )
    escore_diff = abs(d_exp.expressive_closure_score - t_exp.expressive_closure_score)
    mouth_diff = 0.0
    if t_exp.mouth_width_norm is not None and d_exp.mouth_width_norm is not None:
        mouth_diff = 0.25 * abs(d_exp.mouth_width_norm - t_exp.mouth_width_norm)
    expr_err = brow_diff + cheek_diff + 0.15 * escore_diff + mouth_diff
    if (
        brow_diff > cfg.max_brow_height_diff_norm
        or cheek_diff > cfg.max_cheek_dist_diff_norm
        or escore_diff > cfg.max_expr_score_diff
    ):
        return _reject(
            REASON_EXPRESSION_MISMATCH,
            pose_w=pose_w,
            dy=dy,
            dp=dp,
            dr=dr,
            cl_err=cl_err,
            gaze_err=gaze_err,
            expr_err=expr_err,
        )

    # 5. Lighting & non-lid periocular skin ring compatibility
    t_lt = target_geom.lighting
    d_lt = donor_geom.lighting
    if t_lt is None or d_lt is None:
        return _reject(REASON_LIGHTING_MISMATCH)
    lab_de = 0.5 * (
        _delta_e_lab(d_lt.left_ring_lab, t_lt.left_ring_lab)
        + _delta_e_lab(d_lt.right_ring_lab, t_lt.right_ring_lab)
    )
    grad_diff = abs(d_lt.lr_luma_diff - t_lt.lr_luma_diff) + 0.6 * abs(
        d_lt.tb_luma_diff - t_lt.tb_luma_diff
    )
    ring_mae, ring_ncc = compute_ring_thumbnail_similarity(d_lt, t_lt)
    if lab_de > cfg.max_ring_lab_delta_e or ring_mae > cfg.max_ring_luma_diff:
        return _reject(
            REASON_LIGHTING_MISMATCH,
            pose_w=pose_w,
            dy=dy,
            dp=dp,
            dr=dr,
            cl_err=cl_err,
            gaze_err=gaze_err,
            expr_err=expr_err,
            lab_de=lab_de,
            ring_mae=ring_mae,
            ring_ncc=ring_ncc,
        )

    # 6. Stable-anchor periocular geometry fit (donor -> target)
    anc_fit = fit_donor_to_target_geometry(donor_geom, target_geom, cfg)
    if not anc_fit.valid:
        return _reject(
            REASON_ANCHOR_GEOMETRY_ERROR,
            pose_w=pose_w,
            dy=dy,
            dp=dp,
            dr=dr,
            cl_err=cl_err,
            gaze_err=gaze_err,
            expr_err=expr_err,
            lab_de=lab_de,
            ring_mae=ring_mae,
            ring_ncc=ring_ncc,
            anc_norm=anc_fit.skull_residual_norm,
            canth_norm=anc_fit.canthus_residual_norm,
            anc_px=anc_fit.skull_residual_px,
        )

    # Phase-direction bonus/penalty (strongly prefer genuine reopening during stall recovery)
    phase_pen = 0.0
    if not target_is_open_plateau and target_spec.target_closure >= 0.15:
        if donor.observed_lid_phase == "reopening":
            phase_pen = 0.0
        elif donor.observed_lid_phase == "open":
            phase_pen = 0.35
        elif donor.observed_lid_phase == "closed":
            phase_pen = 0.45
        else:
            # "closing" motion goes opposite to reopening
            phase_pen = 1.0

    # Gaze cost softly attenuated on occluded high-closure reopening frames
    gaze_eff = gaze_err if (target_is_open_plateau or not donor.iris_occluded) else 0.35 * gaze_err
    if not target_spec.gaze_grounded:
        gaze_eff = 0.15 * gaze_err

    # Donor quality penalty (prefer sharp, low-flicker, high-confidence donors)
    qual_pen = (
        max(0.0, 1.0 - min(1.0, donor.sharpness_ratio))
        + (0.35 if donor.iris_smeared else 0.0)
        + 0.06 * min(5.0, max(0.0, donor.iris_texture_flicker))
        + 0.25 * max(0.0, 1.0 - donor.lid_edge_confidence)
    )

    # Mild temporal proximity preference within the take
    time_pen = cfg.weight_temporal_proximity * abs(di - ti)

    unary_cost = (
        cfg.weight_pose * pose_w
        + cfg.weight_closure * cl_err
        + cfg.weight_gaze * gaze_eff
        + cfg.weight_expression * expr_err
        + cfg.weight_lighting * (lab_de + 0.5 * grad_diff)
        + cfg.weight_ring_ncc * (1.0 - ring_ncc)
        + cfg.weight_anchor_geom * (anc_fit.skull_residual_norm + 0.5 * anc_fit.canthus_residual_norm)
        + cfg.weight_phase_mismatch * phase_pen
        + cfg.weight_donor_quality * qual_pen
        + time_pen
    )

    # Interpretable normalized confidence in [0, 1] from worst-normalized component scores
    s_pose = max(0.0, 1.0 - pose_w / max(1e-6, cfg.max_pose_weighted_deg))
    s_cl = max(
        0.0,
        1.0
        - cl_err
        / max(
            1e-6,
            cfg.max_open_closure_error if target_is_open_plateau else cfg.max_transitional_closure_error,
        ),
    )
    gaze_den = (
        cfg.max_open_gaze_diff_deg if target_is_open_plateau else cfg.max_transitional_gaze_diff_deg
    )
    s_gaze = (
        max(0.0, 1.0 - gaze_eff / max(1e-6, gaze_den))
        if target_spec.gaze_grounded
        else 0.80
    )
    s_expr = max(0.0, 1.0 - (brow_diff / cfg.max_brow_height_diff_norm + cheek_diff / cfg.max_cheek_dist_diff_norm) * 0.5)
    s_light = max(
        0.0,
        1.0 - 0.5 * (lab_de / cfg.max_ring_lab_delta_e + ring_mae / cfg.max_ring_luma_diff),
    )
    s_geom = max(
        0.0,
        1.0
        - 0.5
        * (
            anc_fit.skull_residual_norm / cfg.max_anchor_residual_norm
            + anc_fit.canthus_residual_norm / cfg.max_canthus_residual_norm
        ),
    )
    s_qual = float(
        np.clip(
            0.5 * min(1.0, donor.sharpness_ratio)
            + 0.5 * donor.lid_edge_confidence
            - (0.08 if donor.iris_smeared else 0.0),
            0.0,
            1.0,
        )
    )

    weighted_conf = (
        0.24 * s_pose
        + 0.22 * s_cl
        + 0.16 * s_gaze
        + 0.10 * s_expr
        + 0.12 * s_light
        + 0.10 * s_geom
        + 0.06 * s_qual
    )
    # Softly couple with minimum critical factor so one severe weakness pulls confidence down
    min_critical = min(s_pose, s_cl, s_light, s_geom)
    confidence = float(np.clip(0.75 * weighted_conf + 0.25 * min_critical, 0.0, 1.0))

    return PairMatchAssessment(
        target_frame=ti,
        donor_frame=di,
        donor_role=donor.role,
        eligible=True,
        rejection_reason=None,
        unary_cost=float(unary_cost),
        confidence=confidence,
        pose_weighted_deg=pose_w,
        pose_yaw_diff_deg=dy,
        pose_pitch_diff_deg=dp,
        pose_roll_diff_deg=dr,
        closure_error=cl_err,
        gaze_error_deg=gaze_err,
        expression_error=expr_err,
        lighting_lab_delta_e=lab_de,
        ring_luma_mae=ring_mae,
        ring_ncc_01=ring_ncc,
        anchor_residual_norm=anc_fit.skull_residual_norm,
        canthus_residual_norm=anc_fit.canthus_residual_norm,
        anchor_residual_px=anc_fit.skull_residual_px,
        anchor_fit=anc_fit,
    )


def _donor_segments_and_jumps(donor_ids: Sequence[int]) -> tuple[tuple[tuple[int, int], ...], int]:
    """Group donor IDs into forward contiguous runs (step in {0, +1, +2}) and count jumps/reversals."""
    if not donor_ids:
        return (), 0
    segs: list[list[int]] = [[int(donor_ids[0]), int(donor_ids[0])]]
    jumps = 0
    for prev_d, cur_d in zip(donor_ids[:-1], donor_ids[1:], strict=True):
        step = int(cur_d) - int(prev_d)
        if step in (0, 1, 2):
            segs[-1][1] = int(cur_d)
        else:
            jumps += 1
            segs.append([int(cur_d), int(cur_d)])
    return tuple((s[0], s[1]) for s in segs), jumps


def _transition_cost(
    prev_donor: DonorCandidate,
    cur_donor: DonorCandidate,
    prev_target: StallTargetFrame,
    cur_target: StallTargetFrame,
    prev_geom: FrameGeometry,
    cur_geom: FrameGeometry,
    cfg: RecoveryConfig,
) -> float:
    """Pairwise trajectory transition cost strongly preferring one unbroken forward donor sequence."""
    # Enforce monotonic reopening: when target closure is decreasing, donor must not re-close
    if cur_target.target_closure < prev_target.target_closure - 0.05:
        if cur_donor.raw_closure > prev_donor.raw_closure + cfg.reopen_monotonicity_slack:
            return float("inf")

    step = cur_donor.frame_index - prev_donor.frame_index
    reopening_step = (
        prev_target.target_closure > 0.12 or cur_target.target_closure > 0.12
    )

    if step == 1:
        # Gold standard: consecutive real forward frames from the same take
        return cfg.step_contiguous_cost
    if step == 2:
        return cfg.step_skip1_cost
    if step == 0:
        # Holding a frame during active lid opening creates a stutter; penalize strongly on ramp
        return cfg.step_hold_cost + (1.0 if reopening_step else 0.0)

    # Any backward step (ping-pong) or non-contiguous jump incurs a high jump penalty
    gaze_jump = math.hypot(
        cur_donor.gaze_yaw_deg - prev_donor.gaze_yaw_deg,
        cur_donor.gaze_pitch_deg - prev_donor.gaze_pitch_deg,
    )
    lab_jump = 0.0
    if prev_geom.lighting is not None and cur_geom.lighting is not None:
        lab_jump = _delta_e_lab(
            prev_geom.lighting.mean_ring_lab, cur_geom.lighting.mean_ring_lab
        )
    cl_jump_extra = 0.0
    if abs(cur_donor.raw_closure - prev_donor.raw_closure) > 0.45:
        cl_jump_extra = 1.5
    reverse_extra = 1.0 if step < 0 else 0.0
    return (
        cfg.jump_base_penalty
        + reverse_extra
        + cfg.jump_gaze_weight * gaze_jump
        + cfg.jump_lighting_weight * lab_jump
        + cl_jump_extra
    )


def _apply_seam_to_pair_assessment(
    base: PairMatchAssessment,
    seam: PairSeamAssessment,
    cfg: RecoveryConfig,
) -> PairMatchAssessment:
    """Incorporate actual per-eye harmonized seam MAE/p95 & brow/cheek checks into pair score."""
    el = seam.eyes.get("image_left")
    er = seam.eyes.get("image_right")
    seam_fields = {
        "seam_left_mae_u8": None if el is None else el.seam_ring_mae_u8,
        "seam_left_p95_u8": None if el is None else el.seam_ring_p95_u8,
        "seam_right_mae_u8": None if er is None else er.seam_ring_mae_u8,
        "seam_right_p95_u8": None if er is None else er.seam_ring_p95_u8,
        "seam_max_mae_u8": seam.max_seam_ring_mae_u8,
        "seam_max_p95_u8": seam.max_seam_ring_p95_u8,
        "seam_worst_eye": seam.worst_eye,
    }
    if not seam.eligible:
        return PairMatchAssessment(
            target_frame=base.target_frame,
            donor_frame=base.donor_frame,
            donor_role=base.donor_role,
            eligible=False,
            rejection_reason=seam.rejection_reason or REASON_SEAM_PHOTOMETRIC_MISMATCH,
            unary_cost=float("inf"),
            confidence=0.0,
            pose_weighted_deg=base.pose_weighted_deg,
            pose_yaw_diff_deg=base.pose_yaw_diff_deg,
            pose_pitch_diff_deg=base.pose_pitch_diff_deg,
            pose_roll_diff_deg=base.pose_roll_diff_deg,
            closure_error=base.closure_error,
            gaze_error_deg=base.gaze_error_deg,
            expression_error=base.expression_error,
            lighting_lab_delta_e=base.lighting_lab_delta_e,
            ring_luma_mae=base.ring_luma_mae,
            ring_ncc_01=base.ring_ncc_01,
            anchor_residual_norm=base.anchor_residual_norm,
            canthus_residual_norm=base.canthus_residual_norm,
            anchor_residual_px=base.anchor_residual_px,
            anchor_fit=base.anchor_fit,
            **seam_fields,
        )

    mae_ratio = seam.max_seam_ring_mae_u8 / max(1e-6, cfg.max_seam_ring_mae_u8)
    p95_ratio = seam.max_seam_ring_p95_u8 / max(1e-6, cfg.max_seam_ring_p95_u8)
    # Dimensionless ratio curve: gentle tie-breaker when clean (<45% of limit) so noise never
    # fragments a clean 0-jump run, rising strongly when approaching the strict seam cliff.
    mae_excess = max(0.0, mae_ratio - 0.45)
    p95_excess = max(0.0, p95_ratio - 0.45)
    seam_cost = (
        cfg.weight_seam_mae * (0.20 * mae_ratio + 2.5 * mae_excess + 5.0 * (mae_excess**2))
        + cfg.weight_seam_p95 * (0.20 * p95_ratio + 2.5 * p95_excess + 5.0 * (p95_excess**2))
    )
    s_seam = max(0.0, 1.0 - 0.5 * (mae_ratio + p95_ratio))
    updated_conf = float(np.clip(0.88 * base.confidence + 0.12 * s_seam, 0.0, 1.0))

    return PairMatchAssessment(
        target_frame=base.target_frame,
        donor_frame=base.donor_frame,
        donor_role=base.donor_role,
        eligible=True,
        rejection_reason=None,
        unary_cost=float(base.unary_cost + seam_cost),
        confidence=updated_conf,
        pose_weighted_deg=base.pose_weighted_deg,
        pose_yaw_diff_deg=base.pose_yaw_diff_deg,
        pose_pitch_diff_deg=base.pose_pitch_diff_deg,
        pose_roll_diff_deg=base.pose_roll_diff_deg,
        closure_error=base.closure_error,
        gaze_error_deg=base.gaze_error_deg,
        expression_error=base.expression_error,
        lighting_lab_delta_e=base.lighting_lab_delta_e,
        ring_luma_mae=base.ring_luma_mae,
        ring_ncc_01=base.ring_ncc_01,
        anchor_residual_norm=base.anchor_residual_norm,
        canthus_residual_norm=base.canthus_residual_norm,
        anchor_residual_px=base.anchor_residual_px,
        anchor_fit=base.anchor_fit,
        **seam_fields,
    )


def _rejected_excluded_pair(ti: int, donor: DonorCandidate) -> PairMatchAssessment:
    return PairMatchAssessment(
        target_frame=ti,
        donor_frame=donor.frame_index,
        donor_role=donor.role,
        eligible=False,
        rejection_reason=None,
        unary_cost=float("inf"),
        confidence=0.0,
        pose_weighted_deg=0.0,
        pose_yaw_diff_deg=0.0,
        pose_pitch_diff_deg=0.0,
        pose_roll_diff_deg=0.0,
        closure_error=0.0,
        gaze_error_deg=0.0,
        expression_error=0.0,
        lighting_lab_delta_e=0.0,
        ring_luma_mae=0.0,
        ring_ncc_01=1.0,
        anchor_residual_norm=0.0,
        canthus_residual_norm=0.0,
        anchor_residual_px=0.0,
        anchor_fit=None,
    )


def _violation_ratio(seam: PairSeamAssessment, cfg: RecoveryConfig) -> float:
    return max(
        seam.max_seam_ring_mae_u8 / max(1e-6, cfg.max_seam_ring_mae_u8),
        seam.max_seam_ring_p95_u8 / max(1e-6, cfg.max_seam_ring_p95_u8),
    )


def plan_stall_trajectory(
    spec: StallSpanSpec,
    records: Sequence[OcularFrameRecord],
    geometries: Sequence[FrameGeometry],
    donors: Sequence[DonorCandidate],
    cfg: RecoveryConfig,
    *,
    target_rgb: Mapping[int, np.ndarray | RgbPatch] | None = None,
    donor_rgb: Mapping[int, np.ndarray | RgbPatch] | None = None,
    seam_cache: dict[tuple[int, int], PairSeamAssessment] | None = None,
    excluded_pairs: set[tuple[int, int]] | None = None,
) -> StallPlan:
    """Solve smooth single-trajectory binocular donor plan for one stall span (fail-closed)."""
    n_steps = len(spec.frames)
    if n_steps == 0:
        return StallPlan(spec=spec, accepted=False, refusal_reasons=(REASON_NO_VALID_DONORS,))

    # Gate 1: Target frames in this stall span must have trustworthy tracking & control confidence
    target_refusals: list[str] = []
    for tf in spec.frames:
        rec = records[tf.frame_index]
        geom = geometries[tf.frame_index]
        if not geom.trusted:
            if REASON_UNTRUSTED_TARGET_GEOMETRY not in target_refusals:
                target_refusals.append(REASON_UNTRUSTED_TARGET_GEOMETRY)
        if (
            rec.tracking_confidence < cfg.min_target_tracking_confidence
            or rec.lid_control_confidence < cfg.min_target_lid_control_confidence
        ):
            if REASON_LOW_TARGET_CONFIDENCE not in target_refusals:
                target_refusals.append(REASON_LOW_TARGET_CONFIDENCE)
    if target_refusals:
        return StallPlan(spec=spec, accepted=False, refusal_reasons=tuple(target_refusals))

    if not donors:
        return StallPlan(spec=spec, accepted=False, refusal_reasons=(REASON_NO_VALID_DONORS,))

    n_donors = len(donors)
    assessments: list[list[PairMatchAssessment]] = []
    rej_hist: dict[str, int] = {}
    infeasible_steps: list[int] = []
    infeasible_seam_entries: list[dict[str, Any]] = []
    infeasible_worst_mae: SeamDiagnosticSample | None = None
    infeasible_worst_p95: SeamDiagnosticSample | None = None

    use_seam = (
        cfg.seam_aware_donor_selection and target_rgb is not None and donor_rgb is not None
    )
    local_seam_cache = seam_cache if seam_cache is not None else {}
    donor_id_to_idx = {d.frame_index: j for j, d in enumerate(donors)}
    prev_shortlisted_donor_ids: set[int] = set()

    for k, tf in enumerate(spec.frames):
        ti = tf.frame_index
        t_rec = records[ti]
        t_geom = geometries[ti]
        row: list[PairMatchAssessment] = []
        base_eligible: list[int] = []

        for j, d in enumerate(donors):
            if excluded_pairs is not None and (ti, d.frame_index) in excluded_pairs:
                row.append(_rejected_excluded_pair(ti, d))
                continue
            a = assess_pair_match(
                tf,
                t_rec,
                t_geom,
                d,
                records[d.frame_index],
                geometries[d.frame_index],
                cfg,
            )
            row.append(a)
            if a.eligible:
                base_eligible.append(j)
            elif a.rejection_reason is not None:
                rej_hist[a.rejection_reason] = rej_hist.get(a.rejection_reason, 0) + 1

        step_rejected_seams: list[PairSeamAssessment] = []
        if use_seam and base_eligible and ti in target_rgb:
            # Select bounded shortlist while preserving contiguous forward runs
            if len(base_eligible) <= cfg.seam_eval_max_per_frame:
                shortlist = list(base_eligible)
            else:
                sorted_elig = sorted(base_eligible, key=lambda idx: row[idx].unary_cost)
                chosen_set: list[int] = sorted_elig[: cfg.seam_eval_top_k_per_frame]
                seen_j = set(chosen_set)
                # Preserve contiguous +1/+2 forward continuations from previous step's shortlist
                for prev_d_id in prev_shortlisted_donor_ids:
                    for step_off in (1, 2):
                        cand_j = donor_id_to_idx.get(prev_d_id + step_off)
                        if (
                            cand_j is not None
                            and cand_j not in seen_j
                            and row[cand_j].eligible
                            and len(chosen_set) < cfg.seam_eval_max_per_frame
                        ):
                            chosen_set.append(cand_j)
                            seen_j.add(cand_j)
                shortlist = chosen_set
                for j_el in base_eligible:
                    if j_el not in seen_j:
                        row[j_el] = _rejected_excluded_pair(ti, donors[j_el])

            prev_shortlisted_donor_ids = set()
            t_img = target_rgb[ti]
            for j in shortlist:
                di = donors[j].frame_index
                if di not in donor_rgb:
                    continue
                cache_key = (ti, di)
                seam_res = local_seam_cache.get(cache_key)
                if seam_res is None:
                    a_base = row[j]
                    assert a_base.anchor_fit is not None
                    seam_res = evaluate_pair_seam(
                        ti,
                        di,
                        donor_rgb[di],
                        t_img,
                        geometries[di],
                        t_geom,
                        a_base.anchor_fit,
                        cfg,
                    )
                    local_seam_cache[cache_key] = seam_res
                updated = _apply_seam_to_pair_assessment(row[j], seam_res, cfg)
                row[j] = updated
                if updated.eligible:
                    prev_shortlisted_donor_ids.add(di)
                else:
                    if updated.rejection_reason is not None:
                        rej_hist[updated.rejection_reason] = (
                            rej_hist.get(updated.rejection_reason, 0) + 1
                        )
                    step_rejected_seams.append(seam_res)
        else:
            prev_shortlisted_donor_ids = {donors[j].frame_index for j in base_eligible}

        any_ok = any(a.eligible for a in row)
        assessments.append(row)
        if not any_ok:
            infeasible_steps.append(k)
            if step_rejected_seams:
                # Record best-achievable (smallest-violation) donor seam error for diagnostics
                best_rej = min(step_rejected_seams, key=lambda s: _violation_ratio(s, cfg))
                infeasible_seam_entries.append(
                    {
                        "frame_index": ti,
                        "best_donor_frame": best_rej.donor_frame,
                        "rejection_reason": best_rej.rejection_reason,
                        "worst_eye": best_rej.worst_eye,
                        "seam_ring_mae_u8": round(float(best_rej.max_seam_ring_mae_u8), 3),
                        "seam_ring_p95_u8": round(float(best_rej.max_seam_ring_p95_u8), 3),
                        "evaluated_donors": len(step_rejected_seams),
                    }
                )
                if best_rej.worst_mae_sample is not None and (
                    infeasible_worst_mae is None
                    or best_rej.worst_mae_sample.seam_ring_mae_u8
                    > infeasible_worst_mae.seam_ring_mae_u8
                ):
                    infeasible_worst_mae = best_rej.worst_mae_sample
                if best_rej.worst_p95_sample is not None and (
                    infeasible_worst_p95 is None
                    or best_rej.worst_p95_sample.seam_ring_p95_u8
                    > infeasible_worst_p95.seam_ring_p95_u8
                ):
                    infeasible_worst_p95 = best_rej.worst_p95_sample

    if infeasible_steps:
        dominant = sorted(rej_hist.items(), key=lambda kv: (-kv[1], kv[0]))
        reasons = [REASON_NO_VALID_DONORS]
        # Surface explicit seam or brow/cheek refusal if seam evaluation eliminated candidates
        seam_reasons_present = [
            e["rejection_reason"]
            for e in infeasible_seam_entries
            if e.get("rejection_reason") in (REASON_SEAM_PHOTOMETRIC_MISMATCH, REASON_BROW_CHEEK_INTRUSION, REASON_EMPTY_MASK)
        ]
        if seam_reasons_present:
            reasons.extend(seam_reasons_present)
        elif dominant:
            reasons.append(dominant[0][0])
        return StallPlan(
            spec=spec,
            accepted=False,
            refusal_reasons=tuple(dict.fromkeys(reasons)),
            rejection_histogram=rej_hist,
            max_seam_ring_mae_u8=(
                0.0 if infeasible_worst_mae is None else infeasible_worst_mae.seam_ring_mae_u8
            ),
            max_seam_ring_p95_u8=(
                0.0 if infeasible_worst_p95 is None else infeasible_worst_p95.seam_ring_p95_u8
            ),
            worst_seam_mae=infeasible_worst_mae,
            worst_seam_p95=infeasible_worst_p95,
            infeasible_seam_steps=tuple(infeasible_seam_entries),
        )

    # Exit boundary reference (first stable naturally reopened return frame) for seamless return
    exit_idx = (
        spec.exit_return_frame
        if spec.exit_return_frame is not None
        else spec.post_stall_open_frame
    )
    exit_rec = records[exit_idx] if exit_idx is not None else None
    exit_geom = geometries[exit_idx] if exit_idx is not None else None
    next_exit_rec = (
        records[exit_idx + 1]
        if (
            exit_idx is not None
            and exit_idx + 1 < len(records)
            and not is_protected_or_new_blink_frame(records[exit_idx + 1], cfg)
        )
        else None
    )

    def _exit_boundary_cost(
        prev_d: DonorCandidate,
        cur_d: DonorCandidate,
    ) -> tuple[float, float | None, float | None, float | None, float | None]:
        if exit_rec is None or exit_geom is None:
            return 0.0, None, None, None, None
        g_delta = math.hypot(
            cur_d.gaze_yaw_deg - math.degrees(exit_rec.cor_version_yaw_rad),
            cur_d.gaze_pitch_deg - math.degrees(exit_rec.cor_version_pitch_rad),
        )
        lab_delta = 0.0
        dg = geometries[cur_d.frame_index]
        if dg.lighting is not None and exit_geom.lighting is not None:
            lab_delta = _delta_e_lab(dg.lighting.mean_ring_lab, exit_geom.lighting.mean_ring_lab)
        cost = cfg.weight_exit_continuity * (0.45 * g_delta + 0.08 * lab_delta)

        cl_delta: float | None = None
        ap_delta_norm: float | None = None
        vel_mismatch: float | None = None

        if exit_rec.raw_mean_closure is not None:
            exit_cl = float(exit_rec.raw_mean_closure)
            cl_delta = exit_cl - cur_d.raw_closure
            # Asymmetric penalty: positive cl_delta means donor is MORE open than return frame -> secondary dip!
            cl_pos_cost = abs(cl_delta) + 1.5 * max(0.0, cl_delta)
            cost += cfg.weight_exit_closure * cl_pos_cost

            v_in_cl = cur_d.raw_closure - prev_d.raw_closure
            v_handoff_cl = exit_cl - cur_d.raw_closure
            v_out_cl = (
                float(next_exit_rec.raw_mean_closure) - exit_cl
                if (next_exit_rec is not None and next_exit_rec.raw_mean_closure is not None)
                else 0.0
            )
            vel_cl_err = abs(v_handoff_cl - v_in_cl) + abs(v_out_cl - v_handoff_cl)
            vel_ap_err = 0.0

            if exit_rec.raw_mean_aperture_norm is not None and cur_d.raw_aperture_norm is not None:
                exit_ap = float(exit_rec.raw_mean_aperture_norm)
                ap_scale = max(exit_ap, 0.05)
                ap_delta_norm = (exit_ap - cur_d.raw_aperture_norm) / ap_scale
                # Negative ap_delta_norm means donor aperture is WIDER than return frame -> secondary dip!
                ap_pos_cost = abs(ap_delta_norm) + 1.5 * max(0.0, -ap_delta_norm)
                cost += cfg.weight_exit_aperture * ap_pos_cost

                if prev_d.raw_aperture_norm is not None:
                    v_in_ap = (cur_d.raw_aperture_norm - prev_d.raw_aperture_norm) / ap_scale
                    v_handoff_ap = (exit_ap - cur_d.raw_aperture_norm) / ap_scale
                    v_out_ap = (
                        (float(next_exit_rec.raw_mean_aperture_norm) - exit_ap) / ap_scale
                        if (
                            next_exit_rec is not None
                            and next_exit_rec.raw_mean_aperture_norm is not None
                        )
                        else 0.0
                    )
                    vel_ap_err = 0.5 * (
                        abs(v_handoff_ap - v_in_ap) + abs(v_out_ap - v_handoff_ap)
                    )

            vel_mismatch = vel_cl_err + vel_ap_err
            cost += cfg.weight_exit_velocity * vel_mismatch

        return cost, g_delta, cl_delta, ap_delta_norm, vel_mismatch

    # Viterbi DP over (k, j) with exact exit aperture & velocity continuity folded into k == n_steps - 1
    dp = np.full((n_steps, n_donors), np.inf, dtype=np.float64)
    back = np.full((n_steps, n_donors), -1, dtype=np.int32)
    exit_metrics_by_last: dict[int, tuple[float | None, float | None, float | None, float | None]] = {}

    for j in range(n_donors):
        if assessments[0][j].eligible:
            if n_steps == 1:
                ec, eg, ecl, eap, evel = _exit_boundary_cost(donors[j], donors[j])
                dp[0, j] = assessments[0][j].unary_cost + ec
                exit_metrics_by_last[j] = (eg, ecl, eap, evel)
            else:
                dp[0, j] = assessments[0][j].unary_cost

    for k in range(1, n_steps):
        prev_tf = spec.frames[k - 1]
        cur_tf = spec.frames[k]
        is_last = k == n_steps - 1
        valid_prev = [p for p in range(n_donors) if math.isfinite(dp[k - 1, p])]
        if not valid_prev:
            break
        for j in range(n_donors):
            a_cur = assessments[k][j]
            if not a_cur.eligible:
                continue
            cur_d = donors[j]
            cur_dg = geometries[cur_d.frame_index]
            best_val = float("inf")
            best_p = -1
            best_exit_m: tuple[float | None, float | None, float | None, float | None] = (
                None,
                None,
                None,
                None,
            )
            for p in valid_prev:
                prev_d = donors[p]
                tc = _transition_cost(
                    prev_d,
                    cur_d,
                    prev_tf,
                    cur_tf,
                    geometries[prev_d.frame_index],
                    cur_dg,
                    cfg,
                )
                if not math.isfinite(tc):
                    continue
                cand_val = float(dp[k - 1, p]) + tc + a_cur.unary_cost
                if is_last:
                    ec, eg, ecl, eap, evel = _exit_boundary_cost(prev_d, cur_d)
                    cand_val += ec
                    if cand_val < best_val:
                        best_val = cand_val
                        best_p = p
                        best_exit_m = (eg, ecl, eap, evel)
                elif cand_val < best_val:
                    best_val = cand_val
                    best_p = p
            dp[k, j] = best_val
            back[k, j] = best_p
            if is_last and best_p >= 0:
                exit_metrics_by_last[j] = best_exit_m

    # Pick minimum-cost terminal state (exit boundary cost already included!)
    best_last_j = -1
    best_total = float("inf")
    for j in range(n_donors):
        if math.isfinite(dp[n_steps - 1, j]) and float(dp[n_steps - 1, j]) < best_total:
            best_total = float(dp[n_steps - 1, j])
            best_last_j = j

    if best_last_j < 0 or not math.isfinite(best_total):
        return StallPlan(
            spec=spec,
            accepted=False,
            refusal_reasons=(REASON_NO_VALID_DONORS, REASON_CLOSURE_PHASE_MISMATCH),
            rejection_histogram=rej_hist,
        )

    best_exit_gaze, best_exit_cl, best_exit_ap, best_exit_vel = exit_metrics_by_last.get(
        best_last_j, (None, None, None, None)
    )

    # Backtrack optimal smooth trajectory
    chosen_idx = [0] * n_steps
    chosen_idx[n_steps - 1] = best_last_j
    for k in range(n_steps - 1, 0, -1):
        chosen_idx[k - 1] = int(back[k, chosen_idx[k]])

    planned_frames: list[PlannedStallFrame] = []
    plan_max_mae = 0.0
    plan_max_p95 = 0.0
    plan_worst_mae: SeamDiagnosticSample | None = None
    plan_worst_p95: SeamDiagnosticSample | None = None

    for k, j in enumerate(chosen_idx):
        pf = PlannedStallFrame(
            target_spec=spec.frames[k],
            donor=donors[j],
            match=assessments[k][j],
        )
        planned_frames.append(pf)
        s_cached = local_seam_cache.get((pf.target_spec.frame_index, pf.donor.frame_index))
        if s_cached is not None:
            if s_cached.worst_mae_sample is not None and (
                plan_worst_mae is None or s_cached.max_seam_ring_mae_u8 > plan_max_mae
            ):
                plan_max_mae = s_cached.max_seam_ring_mae_u8
                plan_worst_mae = s_cached.worst_mae_sample
            if s_cached.worst_p95_sample is not None and (
                plan_worst_p95 is None or s_cached.max_seam_ring_p95_u8 > plan_max_p95
            ):
                plan_max_p95 = s_cached.max_seam_ring_p95_u8
                plan_worst_p95 = s_cached.worst_p95_sample

    donor_ids = tuple(pf.donor.frame_index for pf in planned_frames)
    segments, num_jumps = _donor_segments_and_jumps(donor_ids)
    confs = [pf.match.confidence for pf in planned_frames]
    min_conf = float(min(confs))
    mean_conf = float(sum(confs) / len(confs))
    max_pose = float(max(pf.match.pose_weighted_deg for pf in planned_frames))
    max_gaze = float(max(pf.match.gaze_error_deg for pf in planned_frames))
    max_cl = float(max(pf.match.closure_error for pf in planned_frames))
    max_anc_px = float(max(pf.match.anchor_residual_px for pf in planned_frames))

    # Gate 2: Span-level fail-closed confidence & trajectory smoothness gates
    refusal_reasons: list[str] = []
    if min_conf < cfg.min_frame_confidence:
        refusal_reasons.append(REASON_LOW_FRAME_CONFIDENCE)
    if mean_conf < cfg.min_span_confidence:
        refusal_reasons.append(REASON_LOW_SPAN_CONFIDENCE)
    if num_jumps > cfg.max_trajectory_jumps:
        refusal_reasons.append(REASON_TRAJECTORY_FRAGMENTED)

    return StallPlan(
        spec=spec,
        accepted=(len(refusal_reasons) == 0),
        refusal_reasons=tuple(refusal_reasons),
        rejection_histogram=rej_hist,
        frames=tuple(planned_frames),
        donor_ids=donor_ids,
        donor_segments=segments,
        num_jumps=num_jumps,
        min_confidence=min_conf,
        mean_confidence=mean_conf,
        max_pose_error_deg=max_pose,
        max_gaze_error_deg=max_gaze,
        max_closure_error=max_cl,
        max_anchor_residual_px=max_anc_px,
        exit_gaze_delta_deg=best_exit_gaze,
        exit_closure_delta=best_exit_cl,
        exit_aperture_delta_norm=best_exit_ap,
        exit_velocity_mismatch=best_exit_vel,
        max_seam_ring_mae_u8=plan_max_mae,
        max_seam_ring_p95_u8=plan_max_p95,
        worst_seam_mae=plan_worst_mae,
        worst_seam_p95=plan_worst_p95,
    )


def plan_all_stalls(
    records: Sequence[OcularFrameRecord],
    geometries: Sequence[FrameGeometry],
    stall_spans: Sequence[StallSpanSpec],
    cfg: RecoveryConfig,
    *,
    target_rgb: Mapping[int, np.ndarray | RgbPatch] | None = None,
    donor_rgb: Mapping[int, np.ndarray | RgbPatch] | None = None,
) -> tuple[list[StallPlan], list[DonorCandidate], dict[str, int]]:
    """Build donor pool once and solve fail-closed smooth trajectories for every detected stall."""
    donors, pool_stats = build_donor_pool(records, geometries, stall_spans, cfg)
    plans = [
        plan_stall_trajectory(
            sp,
            records,
            geometries,
            donors,
            cfg,
            target_rgb=target_rgb,
            donor_rgb=donor_rgb,
        )
        for sp in stall_spans
    ]
    return plans, donors, pool_stats
