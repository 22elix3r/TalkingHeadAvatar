"""Selective eye defect measurement, occlusion/confidence gating, and temporal onset/exit scheduling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .calibration import (
    compute_diffuse_shading,
    compute_lid_shadow,
    sample_polar_albedo,
)
from .contracts import (
    EYE_SIDES,
    REASON_DEFECT_APPEARANCE_DIVERGENCE,
    REASON_DEFECT_CONTRAST_LOSS,
    REASON_DEFECT_GAZE_INSTABILITY,
    REASON_DEFECT_IRIS_BLUR,
    REASON_PASSIVE_BASELINE,
    REASON_PASSTHROUGH_CLOSED,
    REASON_PASSTHROUGH_CONTROL_DISABLED,
    REASON_PASSTHROUGH_EMPTY_ROI,
    REASON_PASSTHROUGH_EXTERNAL_OCCLUDED,
    REASON_PASSTHROUGH_LOW_GAZE_CONFIDENCE,
    REASON_PASSTHROUGH_LOW_POSE_CONFIDENCE,
    REASON_PASSTHROUGH_MIXED,
    REASON_PASSTHROUGH_NARROWING_LID,
    REASON_PASSTHROUGH_NO_GLOBE_HIT,
    REASON_PASSTHROUGH_OCCLUDED,
    REASON_PASSTHROUGH_UNTRUSTED_GEOMETRY,
    REASON_PASSTHROUGH_UNTRUSTED_LID,
    REASON_RETAINED_CLEAN,
    REASON_TEMPORAL_BILATERAL_COUPLE,
    REASON_TEMPORAL_HYSTERESIS_HOLD,
    STATUS_REPAIRED_SELECTIVE,
    STATUS_REPAIRED_SELECTIVE_TRANSITION,
    BinocularCalibration,
    CameraIntrinsics,
    CorrectionConfig,
    EyeSurfaceModel,
    FrameObservation,
    GazeControlFrame,
    GazeState,
)
from .gaze import BinocularGazeFit
from .geometry import (
    ApertureEvaluation,
    EyelidApertureSpline,
    binocular_eye_angles,
    gaze_direction_head,
    linear_to_srgb,
    listing_rotation_from_gaze,
    pixel_rays_cam,
    ray_sphere_intersect,
    uint8_srgb_to_linear,
)


def _smoothstep(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    u = float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def _smoothstep_inv(x: float, hi: float, lo: float) -> float:
    """Return 0 when x >= hi and 1 when x <= lo with cubic smoothstep in between."""
    if hi <= lo:
        return 1.0 if x <= lo else 0.0
    u = float(np.clip((hi - x) / (hi - lo), 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


@dataclass(frozen=True)
class EyeRoiPatch:
    """Compact cropped RGB eye ROI extracted during Pass 1 for low-memory defect assessment."""

    side: str
    x0: int
    y0: int
    rgb_u8: np.ndarray  # (H_roi, W_roi, 3) uint8


def extract_frame_eye_patches(
    rgb_u8: np.ndarray,
    obs: FrameObservation,
    *,
    pad_px: int = 4,
) -> dict[str, EyeRoiPatch]:
    """Extract small integer-bounded RGB patches around each observed eye aperture."""
    if not obs.eyes:
        return {}
    h, w = rgb_u8.shape[:2]
    patches: dict[str, EyeRoiPatch] = {}
    for side in EYE_SIDES:
        eo = obs.eyes.get(side)
        if eo is None:
            continue
        spline = EyelidApertureSpline(eo.upper_lid_xy, eo.lower_lid_xy)
        x0, y0, x1, y1 = spline.bounding_box(w, h, pad_px=pad_px)
        if x1 > x0 and y1 > y0:
            patches[side] = EyeRoiPatch(
                side=side,
                x0=x0,
                y0=y0,
                rgb_u8=rgb_u8[y0:y1, x0:x1].copy(),
            )
    return patches


def compute_occlusion_visibility(
    src_roi_lin: np.ndarray,
    ap_eval: ApertureEvaluation,
    eye_model: EyeSurfaceModel,
    config: CorrectionConfig,
) -> tuple[np.ndarray, float]:
    """Compute per-pixel visibility mask (1 = visible eye surface, 0 = genuine occluder).

    Respects:
      1. Out-of-gamut foreign occluders (hair strands, hands, bright/colored objects,
         glasses rims) whose linear RGB falls outside the calibrated eye surface +
         neutral specular highlight envelope.
      2. Thin boundary-adjacent dark upper eyelash overhang immediately on the lid rim.

    Designed NOT to reject smeared irises inside the open aperture (smeared irises stay
    within the calibrated sclera/iris/shadow color envelope).
    """
    inside = ap_eval.inside_mask & (ap_eval.alpha > 0.01)
    vis = np.ones(ap_eval.alpha.shape, dtype=np.float32)
    if not config.enable_occlusion_protection or not np.any(inside):
        return vis, 0.0

    gamut_min = np.maximum(
        0.0, eye_model.eye_gamut_min_linear - config.occlusion_gamut_margin
    )
    gamut_max = np.minimum(
        1.0, eye_model.eye_gamut_max_linear + config.occlusion_gamut_margin
    )
    max_c = np.max(src_roi_lin, axis=-1)
    min_c = np.min(src_roi_lin, axis=-1)
    sat = (max_c - min_c) / np.maximum(max_c, 1e-3)
    is_neutral_specular = (max_c > gamut_max.mean()) & (sat < 0.25)

    below = np.maximum(0.0, gamut_min[None, None, :] - src_roi_lin)
    above = np.maximum(0.0, src_roi_lin - gamut_max[None, None, :])
    out_dist = np.linalg.norm(below + above, axis=-1)
    out_dist = np.where(is_neutral_specular, 0.0, out_dist)

    foreign_chroma = (sat > 0.58) & (max_c > 0.14)
    occluder_raw = inside & ((out_dist > 0.14) | foreign_chroma)

    if np.any(occluder_raw):
        occ_u8 = occluder_raw.astype(np.uint8)
        kernel = np.ones((2, 2), dtype=np.uint8)
        opened = cv2.morphologyEx(occ_u8, cv2.MORPH_OPEN, kernel)
        occ_mask = opened > 0
        if np.any(occ_mask):
            occ_soft = cv2.GaussianBlur(occ_mask.astype(np.float32), (3, 3), 0.75)
            vis *= np.clip(1.0 - 1.35 * occ_soft, 0.0, 1.0)
            occ_frac = float(np.sum(occ_mask & inside)) / max(1, int(np.sum(inside)))
        else:
            occ_frac = 0.0
    else:
        occ_frac = 0.0

    luma = (
        0.2126 * src_roi_lin[..., 0]
        + 0.7152 * src_roi_lin[..., 1]
        + 0.0722 * src_roi_lin[..., 2]
    )
    near_upper = inside & (ap_eval.dist_upper_px < 1.6) & (luma < 0.035)
    if np.any(near_upper):
        vis = np.where(near_upper, vis * 0.35, vis)

    return vis.astype(np.float32), float(occ_frac)


@dataclass(frozen=True)
class EyeBaselineStats:
    """Clean open-eye reference statistics for one eye across a clip (or calibrated fallback)."""

    sharpness_med: float
    contrast_med: float
    mae_med_u8: float
    mae_mad_u8: float
    ncc_med: float
    glint_excess_linear: float
    glint_max_luma_linear: float
    clean_frame_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sharpness_med": float(self.sharpness_med),
            "contrast_med": float(self.contrast_med),
            "mae_med_u8": float(self.mae_med_u8),
            "mae_mad_u8": float(self.mae_mad_u8),
            "ncc_med": float(self.ncc_med),
            "glint_excess_linear": float(self.glint_excess_linear),
            "glint_max_luma_linear": float(self.glint_max_luma_linear),
            "clean_frame_count": int(self.clean_frame_count),
        }


@dataclass(frozen=True)
class ClipDefectBaseline:
    """Per-eye clean baseline stats used to normalize measured defects & calibrate glints."""

    eyes: dict[str, EyeBaselineStats]
    used_clip_baseline: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "used_clip_baseline": bool(self.used_clip_baseline),
            "eyes": {side: self.eyes[side].to_dict() for side in EYE_SIDES},
        }


@dataclass(frozen=True)
class _RawEyeMeasure:
    """Intermediate unnormalized per-eye measurement prior to clip-baseline scoring."""

    side: str
    eligible: bool
    protection_reason: str | None
    baseline_candidate: bool
    aperture_px: float
    aperture_norm: float
    ap_drop_prev: float
    ap_vel_prev: float
    ap_drop_next: float
    external_occlusion_fraction: float
    raw_sharpness_ratio: float
    raw_contrast_ratio: float
    iris_appearance_mae_u8: float
    iris_appearance_ncc: float
    gaze_deviation_deg: float
    disparity_deg: float
    iris_shape_anomaly: float
    glint_excess_linear: float
    glint_max_luma_linear: float
    aperture_gate: float


@dataclass(frozen=True)
class EyeDefectMeasurement:
    """Baseline-normalized measured defect metrics and reason codes for one eye."""

    side: str
    eligible: bool
    protection_reason: str | None
    defect_score: float
    pixel_defect_score: float
    geom_defect_score: float
    iris_sharpness_ratio: float
    iris_contrast_ratio: float
    iris_appearance_mae_u8: float
    iris_appearance_ncc: float
    gaze_deviation_deg: float
    disparity_deg: float
    iris_shape_anomaly: float
    external_occlusion_fraction: float
    aperture_gate: float
    glint_ceiling_linear: float
    glint_max_luma_linear: float
    defect_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "eligible": bool(self.eligible),
            "protection_reason": self.protection_reason,
            "defect_score": float(self.defect_score),
            "pixel_defect_score": float(self.pixel_defect_score),
            "geom_defect_score": float(self.geom_defect_score),
            "iris_sharpness_ratio": float(self.iris_sharpness_ratio),
            "iris_contrast_ratio": float(self.iris_contrast_ratio),
            "iris_appearance_mae_u8": float(self.iris_appearance_mae_u8),
            "iris_appearance_ncc": float(self.iris_appearance_ncc),
            "gaze_deviation_deg": float(self.gaze_deviation_deg),
            "disparity_deg": float(self.disparity_deg),
            "iris_shape_anomaly": float(self.iris_shape_anomaly),
            "external_occlusion_fraction": float(self.external_occlusion_fraction),
            "aperture_gate": float(self.aperture_gate),
            "glint_ceiling_linear": float(self.glint_ceiling_linear),
            "glint_max_luma_linear": float(self.glint_max_luma_linear),
            "defect_reasons": list(self.defect_reasons),
        }


@dataclass(frozen=True)
class EyeRepairPlan:
    """Scheduled selective repair decision, temporal weight, glint gate, and reasons for one eye."""

    side: str
    active: bool
    is_transition: bool
    temporal_repair_weight: float
    glint_weight: float
    status: str
    reason_codes: tuple[str, ...]
    measurement: EyeDefectMeasurement


@dataclass(frozen=True)
class FrameRepairPlan:
    """Scheduled per-frame selective repair plan across both eyes."""

    frame_index: int
    active: bool
    status: str
    reason_codes: tuple[str, ...]
    eyes: dict[str, EyeRepairPlan]


def _default_eye_baseline(
    side: str,
    calibration: BinocularCalibration,
) -> EyeBaselineStats:
    em = calibration.eyes[side]
    lighting = calibration.lighting
    if lighting.clip_glint_peak_linear is not None and side in lighting.clip_glint_peak_linear:
        g_exc = float(lighting.clip_glint_peak_linear[side])
    elif lighting.catchlights_detected and lighting.catchlights:
        # Scale by eye's relative luminance compared to brighter eye when clip profile absent
        l_scl = float(np.mean(calibration.eyes["image_left"].sclera_color_linear))
        r_scl = float(np.mean(calibration.eyes["image_right"].sclera_color_linear))
        rel = float(np.mean(em.sclera_color_linear)) / max(1e-4, max(l_scl, r_scl))
        g_exc = float(lighting.catchlights[0].strength) * float(np.clip(rel, 0.35, 1.0))
    else:
        g_exc = 0.0

    if (
        lighting.clip_glint_max_luma_linear is not None
        and side in lighting.clip_glint_max_luma_linear
    ):
        g_max = float(lighting.clip_glint_max_luma_linear[side])
    else:
        iris_luma = float(np.dot(em.iris_color_linear, [0.2126, 0.7152, 0.0722]))
        scl_luma = float(np.dot(em.sclera_color_linear, [0.2126, 0.7152, 0.0722]))
        g_max = float(np.clip(max(scl_luma, iris_luma + g_exc), 0.05, 0.85))

    return EyeBaselineStats(
        sharpness_med=0.92,
        contrast_med=0.92,
        mae_med_u8=11.5,
        mae_mad_u8=3.2,
        ncc_med=0.86,
        glint_excess_linear=g_exc,
        glint_max_luma_linear=g_max,
        clean_frame_count=0,
    )


def _measure_raw_eye(
    side: str,
    patch: EyeRoiPatch | None,
    obs: FrameObservation,
    raw_fit: BinocularGazeFit,
    applied_gaze: GazeState,
    calibration: BinocularCalibration,
    intrinsics: CameraIntrinsics,
    config: CorrectionConfig,
    *,
    external_control: GazeControlFrame | None,
    correction_enabled: bool,
    ap_drop_prev: float,
    ap_vel_prev: float,
    ap_drop_next: float,
) -> _RawEyeMeasure:
    eo = obs.eyes.get(side)
    ap_px = 0.0 if eo is None else float(eo.aperture_px)
    ap_norm = 0.0 if eo is None else float(eo.aperture_norm)

    def _ineligible(reason: str, occ_frac: float = 0.0) -> _RawEyeMeasure:
        return _RawEyeMeasure(
            side=side,
            eligible=False,
            protection_reason=reason,
            baseline_candidate=False,
            aperture_px=ap_px,
            aperture_norm=ap_norm,
            ap_drop_prev=ap_drop_prev,
            ap_vel_prev=ap_vel_prev,
            ap_drop_next=ap_drop_next,
            external_occlusion_fraction=occ_frac,
            raw_sharpness_ratio=1.0,
            raw_contrast_ratio=1.0,
            iris_appearance_mae_u8=0.0,
            iris_appearance_ncc=1.0,
            gaze_deviation_deg=0.0,
            disparity_deg=float(raw_fit.disparity_deg),
            iris_shape_anomaly=0.0,
            glint_excess_linear=0.0,
            glint_max_luma_linear=0.0,
            aperture_gate=0.0,
        )

    if config.mode == "passive":
        return _ineligible(REASON_PASSIVE_BASELINE)
    if not correction_enabled:
        return _ineligible(REASON_PASSTHROUGH_CONTROL_DISABLED)
    if not obs.geometry_trusted or obs.head_pose is None or eo is None:
        return _ineligible(REASON_PASSTHROUGH_UNTRUSTED_GEOMETRY)

    ext_occ_flag = (
        external_control.image_left_occluded
        if (external_control is not None and side == "image_left")
        else (
            external_control.image_right_occluded
            if (external_control is not None and side == "image_right")
            else None
        )
    )
    if ext_occ_flag is True:
        return _ineligible(REASON_PASSTHROUGH_EXTERNAL_OCCLUDED, occ_frac=1.0)

    if eo.lid_edge_confidence < config.min_lid_edge_confidence:
        return _ineligible(REASON_PASSTHROUGH_UNTRUSTED_LID)

    if (
        eo.aperture_px < config.min_render_aperture_px
        or eo.aperture_norm < config.min_render_aperture_norm
    ):
        return _ineligible(REASON_PASSTHROUGH_CLOSED)

    # Narrowing / rapid-transition lid protection gate (prevents lingering repair or reflections
    # on closing lids like frame 254 or rapidly reopening post-blink lids).
    is_narrow = (
        eo.aperture_px < config.selective_min_aperture_px
        or eo.aperture_norm < config.selective_min_aperture_norm
        or (
            ap_vel_prev > config.selective_narrowing_vel_threshold
            and eo.aperture_norm < config.selective_narrowing_aperture_ceiling
        )
        or (
            (not config.causal)
            and ap_drop_next > 1.5 * config.selective_narrowing_vel_threshold
            and eo.aperture_norm < 0.24
        )
    )
    if is_narrow:
        return _ineligible(REASON_PASSTHROUGH_NARROWING_LID)

    # Stabilized gaze & pose confidence protection
    if (
        applied_gaze.source == "neutral_fallback"
        or applied_gaze.confidence < config.selective_min_gaze_confidence
    ):
        return _ineligible(REASON_PASSTHROUGH_LOW_GAZE_CONFIDENCE)

    pose = obs.head_pose
    if (
        pose.canthus_reproj_error_px
        > config.selective_max_canthus_reproj_span_ratio
        * max(1.0, obs.outer_canthus_span_px)
    ):
        return _ineligible(REASON_PASSTHROUGH_LOW_POSE_CONFIDENCE)

    if patch is None or patch.rgb_u8.size == 0:
        return _ineligible(REASON_PASSTHROUGH_EMPTY_ROI)

    em = calibration.eyes[side]
    h_roi, w_roi = patch.rgb_u8.shape[:2]
    spline = EyelidApertureSpline(eo.upper_lid_xy, eo.lower_lid_xy)
    uu, vv = np.meshgrid(
        np.arange(patch.x0, patch.x0 + w_roi, dtype=np.float64) + 0.5,
        np.arange(patch.y0, patch.y0 + h_roi, dtype=np.float64) + 0.5,
    )
    ap_eval = spline.evaluate_grid(
        uu,
        vv,
        inset_px=config.lid_inset_px,
        feather_px=config.edge_feather_px,
    )
    src_roi_lin = uint8_srgb_to_linear(patch.rgb_u8)

    # Foreign occluder protection BEFORE computing appearance metrics
    occ_vis, occ_frac = compute_occlusion_visibility(src_roi_lin, ap_eval, em, config)
    if occ_frac > config.selective_max_external_occlusion_fraction:
        return _ineligible(REASON_PASSTHROUGH_OCCLUDED, occ_frac=occ_frac)

    # Fast 1x1 calibrated diffuse-only 3D sphere reference at stabilized gaze
    c_cam = pose.head_to_cam(em.center_head_m)
    ang_map = binocular_eye_angles(
        applied_gaze.yaw_deg, applied_gaze.pitch_deg, applied_gaze.vergence_deg
    )
    eye_yaw, eye_pitch = ang_map[side]
    r_eye = listing_rotation_from_gaze(gaze_direction_head(eye_yaw, eye_pitch))
    r_cam_from_eye = pose.r_cam_from_head @ r_eye
    r_eye_from_cam = r_cam_from_eye.T

    rays = pixel_rays_cam(
        uu, vv, intrinsics.focal_px, intrinsics.cx_px, intrinsics.cy_px
    )
    hit, _, n_cam, _ = ray_sphere_intersect(rays, c_cam, em.eyeball_radius_m)
    valid_eye = ap_eval.inside_mask & (ap_eval.alpha > 0.25) & hit & (occ_vis > 0.70)
    if int(np.sum(valid_eye)) < 12:
        return _ineligible(REASON_PASSTHROUGH_NO_GLOBE_HIT, occ_frac=occ_frac)

    q_eye = np.einsum("ij,...j->...i", r_eye_from_cam, n_cam)
    theta = np.arccos(np.clip(q_eye[..., 2], -1.0, 1.0))

    # Evaluate diffuse calibrated appearance strictly on hit pixels
    ref_diff_lin = np.zeros_like(src_roi_lin)
    vy, vx = np.nonzero(hit & ap_eval.inside_mask)
    albedo = sample_polar_albedo(
        em.albedo_polar_linear, em.max_theta_rad, q_eye[vy, vx]
    )
    diff_sh = compute_diffuse_shading(n_cam[vy, vx], calibration.lighting)
    sub_ap = ApertureEvaluation(
        inside_mask=ap_eval.inside_mask[vy, vx],
        alpha=ap_eval.alpha[vy, vx],
        dist_upper_px=ap_eval.dist_upper_px[vy, vx],
        dist_lower_px=ap_eval.dist_lower_px[vy, vx],
        local_aperture_px=ap_eval.local_aperture_px[vy, vx],
        s_norm=ap_eval.s_norm[vy, vx],
    )
    lid_sh = compute_lid_shadow(
        sub_ap,
        calibration.lighting,
        eye_width_px=eo.eye_width_px,
        closure_factor=0.0,
        shadow_scale=config.lid_shadow_scale,
    )
    gain_vec = calibration.lighting.clip_photometric_gain_rgb.astype(np.float32)
    ref_diff_lin[vy, vx] = np.clip(
        albedo * (diff_sh * lid_sh)[:, None] * gain_vec[None, :], 0.0, 1.0
    )

    iris_zone = valid_eye & (theta <= 1.28 * em.iris_half_angle_rad)
    iris_core = valid_eye & (theta <= 0.94 * em.iris_half_angle_rad)
    sclera_zone = valid_eye & (theta >= 1.18 * em.iris_half_angle_rad)
    if int(np.sum(iris_zone)) < 8:
        iris_zone = valid_eye

    src_luma = (
        0.2126 * src_roi_lin[..., 0]
        + 0.7152 * src_roi_lin[..., 1]
        + 0.0722 * src_roi_lin[..., 2]
    )
    ref_luma = (
        0.2126 * ref_diff_lin[..., 0]
        + 0.7152 * ref_diff_lin[..., 1]
        + 0.0722 * ref_diff_lin[..., 2]
    )

    # Measure source corneal glint telemetry and exclude specular pixels from diffuse defect scoring
    max_c = np.max(src_roi_lin, axis=-1)
    min_c = np.min(src_roi_lin, axis=-1)
    sat = (max_c - min_c) / np.maximum(max_c, 1e-4)
    ksize = max(3, int(round(max(2.0, eo.iris_radius_px) * 0.65)) | 1)
    local_bg = cv2.GaussianBlur(src_luma, (ksize, ksize), 0.0)
    iris_med_luma = (
        float(np.median(src_luma[iris_core]))
        if int(np.sum(iris_core)) >= 4
        else float(np.median(src_luma[iris_zone]))
    )
    cornea_hl = (
        iris_core
        & ((src_luma - iris_med_luma) > 0.06)
        & ((src_luma - local_bg) > 0.03)
        & (sat < 0.48)
    )
    if np.any(cornea_hl):
        glint_excess = float(np.percentile(src_luma[cornea_hl] - iris_med_luma, 90))
        glint_max_luma = float(np.percentile(src_luma[cornea_hl], 95))
    else:
        glint_excess = 0.0
        glint_max_luma = (
            float(np.percentile(src_luma[iris_core], 95))
            if int(np.sum(iris_core)) >= 4
            else float(np.percentile(src_luma[iris_zone], 95))
        )

    spec_raw = (
        valid_eye
        & ((src_luma > max(0.20, iris_med_luma + 0.14)) | cornea_hl)
        & ((src_luma - local_bg) > 0.035)
        & (sat < 0.45)
    )
    if np.any(spec_raw):
        spec_excl = cv2.dilate(
            spec_raw.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1
        ).astype(bool)
    else:
        spec_excl = np.zeros_like(valid_eye, dtype=bool)

    iris_nospec = iris_zone & (~spec_excl)
    if int(np.sum(iris_nospec)) < 6:
        iris_nospec = iris_zone
    sclera_nospec = sclera_zone & (~spec_excl)
    core_nospec = iris_core & (~spec_excl)

    # Local sclera exposure alignment so mild global lighting drift doesn't trigger false defects
    if int(np.sum(sclera_nospec)) >= 8:
        local_gain = float(
            np.clip(
                float(np.median(src_luma[sclera_nospec]))
                / max(0.03, float(np.median(ref_luma[sclera_nospec]))),
                0.72,
                1.38,
            )
        )
    else:
        local_gain = 1.0

    ref_aligned_lin = np.clip(ref_diff_lin * local_gain, 0.0, 1.0)
    ref_aligned_luma = np.clip(ref_luma * local_gain, 0.0, 1.0)

    # Compute perceptual sRGB luminance sharpness, contrast, diffuse MAE & NCC
    src_y = linear_to_srgb(src_luma)
    ref_y = linear_to_srgb(ref_aligned_luma)
    src_gx = cv2.Sobel(src_y, cv2.CV_32F, 1, 0, ksize=3)
    src_gy = cv2.Sobel(src_y, cv2.CV_32F, 0, 1, ksize=3)
    src_gmag = np.hypot(src_gx, src_gy)
    ref_gx = cv2.Sobel(ref_y, cv2.CV_32F, 1, 0, ksize=3)
    ref_gy = cv2.Sobel(ref_y, cv2.CV_32F, 0, 1, ksize=3)
    ref_gmag = np.hypot(ref_gx, ref_gy)

    src_sharp = float(np.percentile(src_gmag[iris_nospec], 80))
    ref_sharp = float(np.percentile(ref_gmag[iris_nospec], 80))
    raw_sharp_ratio = float(src_sharp / max(1e-4, ref_sharp))

    if int(np.sum(sclera_nospec)) >= 6 and int(np.sum(core_nospec)) >= 6:
        src_con = max(
            0.0,
            float(np.percentile(src_y[sclera_nospec], 80))
            - float(np.percentile(src_y[core_nospec], 25)),
        )
        ref_con = max(
            0.04,
            float(np.percentile(ref_y[sclera_nospec], 80))
            - float(np.percentile(ref_y[core_nospec], 25)),
        )
    else:
        src_con = max(
            0.0,
            float(np.percentile(src_y[iris_nospec], 90))
            - float(np.percentile(src_y[iris_nospec], 15)),
        )
        ref_con = max(
            0.04,
            float(np.percentile(ref_y[iris_nospec], 90))
            - float(np.percentile(ref_y[iris_nospec], 15)),
        )
    raw_contrast_ratio = float(src_con / ref_con)

    src_srgb_255 = linear_to_srgb(src_roi_lin) * 255.0
    ref_srgb_255 = linear_to_srgb(ref_aligned_lin) * 255.0
    iris_mae_u8 = float(
        np.mean(np.abs(src_srgb_255[iris_nospec] - ref_srgb_255[iris_nospec]))
    )

    sy_v = src_y[iris_nospec]
    ry_v = ref_y[iris_nospec]
    sy_c = sy_v - float(np.mean(sy_v))
    ry_c = ry_v - float(np.mean(ry_v))
    denom = float(np.linalg.norm(sy_c) * np.linalg.norm(ry_c))
    iris_ncc = float(np.clip(float(np.dot(sy_c, ry_c)) / denom, -1.0, 1.0)) if denom > 1e-6 else 1.0

    # Geometric corroboration metrics
    if raw_fit.valid:
        gaze_dev = float(
            math.hypot(
                applied_gaze.yaw_deg - raw_fit.yaw_deg,
                applied_gaze.pitch_deg - raw_fit.pitch_deg,
            )
        )
    else:
        gaze_dev = 0.0

    expected_iris_px = (
        intrinsics.focal_px
        * (em.eyeball_radius_m * math.sin(em.iris_half_angle_rad))
        / max(0.1, float(c_cam[2] - em.eyeball_radius_m))
    )
    scale_err = abs(eo.iris_radius_px - expected_iris_px) / max(1.5, expected_iris_px)
    aspect_pen = float(np.clip((0.72 - eo.iris_aspect_ratio) / 0.24, 0.0, 1.0))
    scale_pen = float(np.clip((scale_err - 0.24) / 0.30, 0.0, 1.0))
    iris_shape_anomaly = float(np.clip(max(aspect_pen, scale_pen), 0.0, 1.0))

    # Smooth aperture openness factor above selective narrowing-lid cutoff
    w_px = _smoothstep(
        eo.aperture_px, config.selective_min_aperture_px, config.selective_full_aperture_px
    )
    w_norm = _smoothstep(
        eo.aperture_norm,
        config.selective_min_aperture_norm,
        config.selective_full_aperture_norm,
    )
    aperture_gate = float(min(w_px, w_norm))

    baseline_cand = (
        eo.aperture_norm >= 0.26
        and eo.open_iris_confidence >= 0.60
        and raw_fit.valid
        and gaze_dev < 2.2
        and raw_fit.disparity_deg < 3.0
        and ap_drop_prev <= config.smear_aperture_drop_vel_threshold
        and ap_drop_next <= config.smear_aperture_drop_vel_threshold
        and occ_frac < 0.05
        and iris_shape_anomaly < 0.15
    )

    return _RawEyeMeasure(
        side=side,
        eligible=True,
        protection_reason=None,
        baseline_candidate=baseline_cand,
        aperture_px=ap_px,
        aperture_norm=ap_norm,
        ap_drop_prev=ap_drop_prev,
        ap_vel_prev=ap_vel_prev,
        ap_drop_next=ap_drop_next,
        external_occlusion_fraction=occ_frac,
        raw_sharpness_ratio=raw_sharp_ratio,
        raw_contrast_ratio=raw_contrast_ratio,
        iris_appearance_mae_u8=iris_mae_u8,
        iris_appearance_ncc=iris_ncc,
        gaze_deviation_deg=gaze_dev,
        disparity_deg=float(raw_fit.disparity_deg),
        iris_shape_anomaly=iris_shape_anomaly,
        glint_excess_linear=glint_excess,
        glint_max_luma_linear=glint_max_luma,
        aperture_gate=aperture_gate,
    )


def _compute_eye_baseline_from_samples(
    side: str,
    samples: Sequence[_RawEyeMeasure],
    calibration: BinocularCalibration,
    config: CorrectionConfig,
) -> tuple[EyeBaselineStats, bool]:
    default = _default_eye_baseline(side, calibration)
    n_clean = len(samples)
    if n_clean == 0:
        return default, False

    sharps = np.array([m.raw_sharpness_ratio for m in samples], dtype=np.float64)
    cons = np.array([m.raw_contrast_ratio for m in samples], dtype=np.float64)
    maes = np.array([m.iris_appearance_mae_u8 for m in samples], dtype=np.float64)
    nccs = np.array([m.iris_appearance_ncc for m in samples], dtype=np.float64)
    g_excs = np.array([m.glint_excess_linear for m in samples], dtype=np.float64)
    g_maxs = np.array([m.glint_max_luma_linear for m in samples], dtype=np.float64)

    # Blend smoothly with calibrated defaults when fewer than min_clean_baseline_frames exist
    blend = min(1.0, float(n_clean) / float(max(1, config.selective_min_clean_baseline_frames)))
    sharp_med = float(np.clip(np.median(sharps), 0.40, 1.35))
    con_med = float(np.clip(np.median(cons), 0.40, 1.35))
    mae_med = float(np.median(maes))
    mae_mad = float(1.4826 * np.median(np.abs(maes - mae_med))) if n_clean >= 3 else default.mae_mad_u8
    ncc_med = float(np.clip(np.median(nccs), 0.50, 0.99))
    g_exc_med = float(np.clip(np.median(g_excs), 0.0, 0.65))
    g_max_med = float(np.clip(np.median(g_maxs), 0.04, 0.85))

    stats = EyeBaselineStats(
        sharpness_med=blend * sharp_med + (1.0 - blend) * default.sharpness_med,
        contrast_med=blend * con_med + (1.0 - blend) * default.contrast_med,
        mae_med_u8=blend * mae_med + (1.0 - blend) * default.mae_med_u8,
        mae_mad_u8=max(1.5, blend * mae_mad + (1.0 - blend) * default.mae_mad_u8),
        ncc_med=blend * ncc_med + (1.0 - blend) * default.ncc_med,
        glint_excess_linear=g_exc_med,
        glint_max_luma_linear=g_max_med,
        clean_frame_count=n_clean,
    )
    return stats, n_clean >= config.selective_min_clean_baseline_frames


def _score_raw_eye_against_baseline(
    raw: _RawEyeMeasure,
    base: EyeBaselineStats,
    calibration: BinocularCalibration,
) -> EyeDefectMeasurement:
    # Effective calibrated glint ceiling: never exceed either clip clean-open glint OR calibration profile
    glint_ceil = base.glint_excess_linear
    glint_max_l = base.glint_max_luma_linear
    lit = calibration.lighting
    if lit.clip_glint_peak_linear is not None and raw.side in lit.clip_glint_peak_linear:
        if base.clean_frame_count > 0:
            glint_ceil = min(glint_ceil, float(lit.clip_glint_peak_linear[raw.side]))
        else:
            glint_ceil = float(lit.clip_glint_peak_linear[raw.side])
    if lit.clip_glint_max_luma_linear is not None and raw.side in lit.clip_glint_max_luma_linear:
        if base.clean_frame_count > 0:
            glint_max_l = min(glint_max_l, float(lit.clip_glint_max_luma_linear[raw.side]))
        else:
            glint_max_l = float(lit.clip_glint_max_luma_linear[raw.side])

    if not raw.eligible:
        return EyeDefectMeasurement(
            side=raw.side,
            eligible=False,
            protection_reason=raw.protection_reason,
            defect_score=0.0,
            pixel_defect_score=0.0,
            geom_defect_score=0.0,
            iris_sharpness_ratio=1.0,
            iris_contrast_ratio=1.0,
            iris_appearance_mae_u8=0.0,
            iris_appearance_ncc=1.0,
            gaze_deviation_deg=0.0,
            disparity_deg=raw.disparity_deg,
            iris_shape_anomaly=0.0,
            external_occlusion_fraction=raw.external_occlusion_fraction,
            aperture_gate=0.0,
            glint_ceiling_linear=glint_ceil,
            glint_max_luma_linear=glint_max_l,
            defect_reasons=(),
        )

    rel_sharp = float(raw.raw_sharpness_ratio / max(0.25, base.sharpness_med))
    rel_con = float(raw.raw_contrast_ratio / max(0.25, base.contrast_med))

    blur_score = _smoothstep_inv(rel_sharp, hi=0.80, lo=0.46)
    contrast_score = _smoothstep_inv(rel_con, hi=0.80, lo=0.44)

    mae_excess = max(0.0, raw.iris_appearance_mae_u8 - base.mae_med_u8)
    mae_scale = max(3.2, 1.55 * base.mae_mad_u8)
    mae_score = _smoothstep(mae_excess, lo=1.35 * mae_scale, hi=3.4 * mae_scale)
    ncc_drop = max(0.0, base.ncc_med - raw.iris_appearance_ncc)
    ncc_score = _smoothstep(ncc_drop, lo=0.14, hi=0.42)
    appearance_score = float(
        np.clip(
            max(mae_score, ncc_score, 0.55 * mae_score + 0.55 * ncc_score), 0.0, 1.0
        )
    )

    gaze_dev_score = _smoothstep(raw.gaze_deviation_deg, lo=2.5, hi=7.0)
    disp_score = _smoothstep(raw.disparity_deg, lo=3.2, hi=7.5)
    shape_score = float(np.clip(raw.iris_shape_anomaly, 0.0, 1.0))
    geom_score = float(np.clip(max(gaze_dev_score, 0.75 * disp_score, shape_score), 0.0, 1.0))

    pixel_score = float(
        np.clip(
            max(
                blur_score,
                contrast_score,
                appearance_score,
                0.45 * blur_score + 0.35 * contrast_score + 0.45 * appearance_score,
            ),
            0.0,
            1.0,
        )
    )

    # Require genuine pixel-level defect evidence so noisy landmark jitter alone never
    # triggers repair on visually sharp, clean open eyes.
    if pixel_score < 0.14:
        defect_score = 0.5 * pixel_score
    else:
        defect_score = float(
            np.clip(max(pixel_score, 0.72 * pixel_score + 0.38 * geom_score), 0.0, 1.0)
        )

    reasons: list[str] = []
    if blur_score >= 0.30:
        reasons.append(REASON_DEFECT_IRIS_BLUR)
    if contrast_score >= 0.30:
        reasons.append(REASON_DEFECT_CONTRAST_LOSS)
    if appearance_score >= 0.30:
        reasons.append(REASON_DEFECT_APPEARANCE_DIVERGENCE)
    if geom_score >= 0.30 and pixel_score >= 0.14:
        reasons.append(REASON_DEFECT_GAZE_INSTABILITY)

    return EyeDefectMeasurement(
        side=raw.side,
        eligible=True,
        protection_reason=None,
        defect_score=defect_score,
        pixel_defect_score=pixel_score,
        geom_defect_score=geom_score,
        iris_sharpness_ratio=rel_sharp,
        iris_contrast_ratio=rel_con,
        iris_appearance_mae_u8=raw.iris_appearance_mae_u8,
        iris_appearance_ncc=raw.iris_appearance_ncc,
        gaze_deviation_deg=raw.gaze_deviation_deg,
        disparity_deg=raw.disparity_deg,
        iris_shape_anomaly=raw.iris_shape_anomaly,
        external_occlusion_fraction=raw.external_occlusion_fraction,
        aperture_gate=raw.aperture_gate,
        glint_ceiling_linear=glint_ceil,
        glint_max_luma_linear=glint_max_l,
        defect_reasons=tuple(reasons),
    )


def assess_sequence_defects(
    patches_by_frame: Sequence[Mapping[str, EyeRoiPatch]],
    observations: Sequence[FrameObservation],
    raw_fits: Sequence[BinocularGazeFit],
    applied_gazes: Sequence[GazeState],
    correction_enabled_flags: Sequence[bool],
    calibration: BinocularCalibration,
    intrinsics: CameraIntrinsics,
    config: CorrectionConfig,
    *,
    external_controls: Mapping[int, GazeControlFrame] | None = None,
) -> tuple[list[dict[str, EyeDefectMeasurement]], ClipDefectBaseline]:
    """Measure per-frame, per-eye defects normalized against the clip's clean open-eye baseline.

    In ``config.causal=True`` mode, baseline statistics only consume frames ``<= t`` so future
    frames never influence earlier defect scores.
    """
    n = len(observations)
    if n == 0:
        default_base = ClipDefectBaseline(
            eyes={s: _default_eye_baseline(s, calibration) for s in EYE_SIDES},
            used_clip_baseline=False,
        )
        return [], default_base

    # Per-eye aperture timeline for narrowing-lid velocity checks
    ap_norm_arr: dict[str, np.ndarray] = {
        s: np.array(
            [
                float(o.eyes[s].aperture_norm) if s in o.eyes else 0.0
                for o in observations
            ],
            dtype=np.float64,
        )
        for s in EYE_SIDES
    }

    raw_per_frame: list[dict[str, _RawEyeMeasure]] = []
    for i in range(n):
        ext = None if external_controls is None else external_controls.get(i)
        frame_raw: dict[str, _RawEyeMeasure] = {}
        for side in EYE_SIDES:
            ap_cur = float(ap_norm_arr[side][i])
            ap_prev = float(ap_norm_arr[side][i - 1]) if i > 0 else ap_cur
            ap_drop_prev = max(0.0, ap_prev - ap_cur)
            ap_vel_prev = abs(ap_prev - ap_cur)
            ap_drop_next = (
                max(0.0, ap_cur - float(ap_norm_arr[side][i + 1]))
                if (not config.causal and i + 1 < n)
                else 0.0
            )
            frame_raw[side] = _measure_raw_eye(
                side,
                patches_by_frame[i].get(side),
                observations[i],
                raw_fits[i],
                applied_gazes[i],
                calibration,
                intrinsics,
                config,
                external_control=ext,
                correction_enabled=correction_enabled_flags[i],
                ap_drop_prev=ap_drop_prev,
                ap_vel_prev=ap_vel_prev,
                ap_drop_next=ap_drop_next,
            )
        raw_per_frame.append(frame_raw)

    measurements: list[dict[str, EyeDefectMeasurement]] = []
    if config.causal:
        # Strictly causal running clean baseline
        clean_hist: dict[str, list[_RawEyeMeasure]] = {s: [] for s in EYE_SIDES}
        last_base_eyes: dict[str, EyeBaselineStats] = {
            s: _default_eye_baseline(s, calibration) for s in EYE_SIDES
        }
        used_any = False
        for i in range(n):
            frame_m: dict[str, EyeDefectMeasurement] = {}
            for side in EYE_SIDES:
                raw_m = raw_per_frame[i][side]
                if raw_m.baseline_candidate:
                    clean_hist[side].append(raw_m)
                base_s, used_s = _compute_eye_baseline_from_samples(
                    side, clean_hist[side], calibration, config
                )
                last_base_eyes[side] = base_s
                used_any = used_any or used_s
                frame_m[side] = _score_raw_eye_against_baseline(raw_m, base_s, calibration)
            measurements.append(frame_m)
        return measurements, ClipDefectBaseline(
            eyes=last_base_eyes, used_clip_baseline=used_any
        )

    # Offline clip-wide clean open-eye baseline
    base_eyes: dict[str, EyeBaselineStats] = {}
    used_any = False
    for side in EYE_SIDES:
        clean_samples = [
            raw_per_frame[i][side]
            for i in range(n)
            if raw_per_frame[i][side].baseline_candidate
        ]
        # Exclude top-10% extreme MAE outliers from clean baseline so an undetected mild defect
        # cannot contaminate the clip median/MAD.
        if len(clean_samples) >= 8:
            maes = np.array([m.iris_appearance_mae_u8 for m in clean_samples], dtype=np.float64)
            cap = float(np.percentile(maes, 88))
            clean_samples = [m for m in clean_samples if m.iris_appearance_mae_u8 <= cap]
        b_stats, used_s = _compute_eye_baseline_from_samples(
            side, clean_samples, calibration, config
        )
        base_eyes[side] = b_stats
        used_any = used_any or used_s

    for i in range(n):
        measurements.append(
            {
                side: _score_raw_eye_against_baseline(
                    raw_per_frame[i][side], base_eyes[side], calibration
                )
                for side in EYE_SIDES
            }
        )

    return measurements, ClipDefectBaseline(
        eyes=base_eyes, used_clip_baseline=used_any
    )


def _compute_glint_weight(
    eye_obs_ap_norm: float,
    ap_drop_prev: float,
    ap_drop_next: float,
    aperture_gate: float,
    measurement: EyeDefectMeasurement,
    calibration: BinocularCalibration,
    config: CorrectionConfig,
) -> float:
    """Calibrated corneal glint gate: zero when lids narrow or clip/source has no glint."""
    if not config.enable_catchlights:
        return 0.0
    if not calibration.lighting.catchlights_detected or not calibration.lighting.catchlights:
        return 0.0
    if measurement.glint_ceiling_linear < 0.025:
        return 0.0
    ap_gate = _smoothstep(
        eye_obs_ap_norm,
        config.selective_glint_min_aperture_norm,
        config.selective_glint_full_aperture_norm,
    )
    # Actual lid closure onto this frame suppresses upper-cornea catchlights;
    # impending drop only dampens gently if lids have already started lowering.
    close_vel = ap_drop_prev
    if eye_obs_ap_norm < 0.28:
        close_vel = max(close_vel, 0.5 * ap_drop_next)
    vel_gate = _smoothstep_inv(close_vel, hi=0.095, lo=0.035)
    return float(np.clip(ap_gate * aperture_gate * vel_gate, 0.0, 1.0))


def schedule_selective_repair(
    measurements: Sequence[Mapping[str, EyeDefectMeasurement]],
    observations: Sequence[FrameObservation],
    calibration: BinocularCalibration,
    config: CorrectionConfig,
) -> list[FrameRepairPlan]:
    """Schedule stable selective repair onset/exit with hysteresis, anti-chatter, and hard protection.

    Guarantees:
      - Ineligible / protected eyes (closed, narrowing lid, low confidence, occluded, untrusted)
        always receive ``temporal_repair_weight == 0.0`` and ``glint_weight == 0.0``.
      - Clean frames outside active defect spans receive exact ``temporal_repair_weight == 0.0``
        (bit-for-bit untouched before encoding).
      - Dual-threshold hysteresis prevents threshold chatter; smooth onset/exit ramps prevent
        step pops; ``config.causal=True`` depends strictly on frames ``<= t``.
    """
    n = len(measurements)
    if n == 0:
        return []

    theta_on = float(config.selective_onset_threshold)
    theta_off = float(config.selective_exit_threshold)
    theta_full = float(config.selective_full_defect_score)
    spike_thresh = float(config.selective_single_frame_spike_threshold)

    ap_norm_arr: dict[str, np.ndarray] = {
        s: np.array(
            [
                float(o.eyes[s].aperture_norm) if s in o.eyes else 0.0
                for o in observations
            ],
            dtype=np.float64,
        )
        for s in EYE_SIDES
    }

    active_by_side: dict[str, np.ndarray] = {}
    hyst_hold_by_side: dict[str, np.ndarray] = {}
    bilateral_coupled_by_side: dict[str, np.ndarray] = {
        s: np.zeros(n, dtype=bool) for s in EYE_SIDES
    }

    for side in EYE_SIDES:
        elig = np.array([measurements[i][side].eligible for i in range(n)], dtype=bool)
        scores = np.array(
            [measurements[i][side].defect_score for i in range(n)], dtype=np.float64
        )

        # Forward hysteresis pass (strictly causal)
        fwd = np.zeros(n, dtype=bool)
        state = False
        for i in range(n):
            if not elig[i]:
                state = False
            elif not state:
                if scores[i] >= theta_on:
                    state = True
            else:
                if scores[i] < theta_off:
                    state = False
            fwd[i] = state

        if config.causal:
            active = fwd
        else:
            # Backward hysteresis pass gives symmetric onset leading into a confirmed defect peak
            bwd = np.zeros(n, dtype=bool)
            state = False
            for i in range(n - 1, -1, -1):
                if not elig[i]:
                    state = False
                elif not state:
                    if scores[i] >= theta_on:
                        state = True
                else:
                    if scores[i] < theta_off:
                        state = False
                bwd[i] = state

            active = fwd | bwd

            # Bridge isolated 1-frame mild dips inside an active defect span
            if config.selective_bridge_single_frame_gap and n >= 3:
                bridged = active.copy()
                for i in range(1, n - 1):
                    if (
                        (not active[i])
                        and active[i - 1]
                        and active[i + 1]
                        and elig[i]
                        and scores[i] >= 0.55 * theta_off
                    ):
                        bridged[i] = True
                active = bridged

            # Suppress isolated 1-frame weak borderline spikes to prevent flicker
            pruned = active.copy()
            for i in range(n):
                if not active[i]:
                    continue
                prev_on = active[i - 1] if i > 0 else False
                next_on = active[i + 1] if i + 1 < n else False
                if (not prev_on) and (not next_on) and scores[i] < spike_thresh:
                    pruned[i] = False
            active = pruned

        active_by_side[side] = active
        hyst_hold_by_side[side] = active & (scores < theta_on)

    # Optional bilateral coupling: when one eye is active on a binocular smear and the
    # contralateral eligible eye is already above exit threshold, activate both coherently.
    if config.selective_bilateral_coupling:
        l_act = active_by_side["image_left"].copy()
        r_act = active_by_side["image_right"].copy()
        for i in range(n):
            ml = measurements[i]["image_left"]
            mr = measurements[i]["image_right"]
            if l_act[i] and (not r_act[i]) and mr.eligible and mr.defect_score >= theta_off:
                r_act[i] = True
                bilateral_coupled_by_side["image_right"][i] = True
            elif r_act[i] and (not l_act[i]) and ml.eligible and ml.defect_score >= theta_off:
                l_act[i] = True
                bilateral_coupled_by_side["image_left"][i] = True
        active_by_side["image_left"] = l_act
        active_by_side["image_right"] = r_act

    # Convert active spans to smooth, rate-limited temporal weights (strictly 0 outside active!)
    weights_by_side: dict[str, np.ndarray] = {}
    for side in EYE_SIDES:
        active = active_by_side[side]
        scores = np.array(
            [measurements[i][side].defect_score for i in range(n)], dtype=np.float64
        )
        ap_gates = np.array(
            [measurements[i][side].aperture_gate for i in range(n)], dtype=np.float64
        )

        # Target weight inside active spans proportional to defect severity & aperture openness
        w_target = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if active[i]:
                sev_w = _smoothstep(scores[i], 0.50 * theta_off, theta_full)
                # Ensure active frames carry a minimum meaningful blend proportional to severity
                w_target[i] = float(np.clip(max(0.18, sev_w) * ap_gates[i], 0.0, 1.0))

        # Slew-rate limit within active spans without ever bleeding non-zero weight onto clean frames
        w_smooth = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if not active[i]:
                w_smooth[i] = 0.0
                continue
            prev_w = w_smooth[i - 1] if i > 0 else 0.0
            if (i == 0 or not active[i - 1]) and scores[i] >= config.selective_severe_onset_score:
                # Sudden severe chunk-boundary smear (e.g. frame 252) gets prompt strong onset
                w_smooth[i] = w_target[i]
            elif w_target[i] > prev_w:
                w_smooth[i] = min(w_target[i], prev_w + config.selective_max_weight_step_up)
            else:
                w_smooth[i] = max(w_target[i], prev_w - config.selective_max_weight_step_down)

        if not config.causal:
            # Backward slew check inside active spans only (smooth exit without bleeding outside)
            for i in range(n - 2, -1, -1):
                if active[i] and active[i + 1]:
                    if w_smooth[i] > w_smooth[i + 1] + config.selective_max_weight_step_down:
                        w_smooth[i] = min(
                            w_smooth[i],
                            0.5 * (w_smooth[i] + w_smooth[i + 1] + config.selective_max_weight_step_down),
                        )

        weights_by_side[side] = np.where(active, np.clip(w_smooth, 0.0, 1.0), 0.0)

    # Assemble typed FrameRepairPlans with explicit status & reason codes
    plans: list[FrameRepairPlan] = []
    for i in range(n):
        eye_plans: dict[str, EyeRepairPlan] = {}
        frame_reasons: list[str] = []
        for side in EYE_SIDES:
            m = measurements[i][side]
            w_t = float(weights_by_side[side][i])
            is_act = bool(active_by_side[side][i]) and w_t > 1e-4

            if not m.eligible:
                status = m.protection_reason or REASON_PASSTHROUGH_UNTRUSTED_GEOMETRY
                codes = (status,)
                g_w = 0.0
                is_trans = False
            elif not is_act:
                status = REASON_RETAINED_CLEAN
                codes = (REASON_RETAINED_CLEAN,)
                g_w = 0.0
                is_trans = False
            else:
                is_trans = w_t < 0.72
                status = (
                    STATUS_REPAIRED_SELECTIVE_TRANSITION
                    if is_trans
                    else STATUS_REPAIRED_SELECTIVE
                )
                code_list = list(m.defect_reasons)
                if hyst_hold_by_side[side][i]:
                    code_list.append(REASON_TEMPORAL_HYSTERESIS_HOLD)
                if bilateral_coupled_by_side[side][i]:
                    code_list.append(REASON_TEMPORAL_BILATERAL_COUPLE)
                if not code_list:
                    code_list.append(REASON_DEFECT_APPEARANCE_DIVERGENCE)
                codes = tuple(dict.fromkeys(code_list))

                ap_cur = float(ap_norm_arr[side][i])
                ap_drop_prev = (
                    max(0.0, float(ap_norm_arr[side][i - 1]) - ap_cur) if i > 0 else 0.0
                )
                ap_drop_next = (
                    max(0.0, ap_cur - float(ap_norm_arr[side][i + 1]))
                    if (not config.causal and i + 1 < n)
                    else 0.0
                )
                g_w = _compute_glint_weight(
                    ap_cur,
                    ap_drop_prev,
                    ap_drop_next,
                    m.aperture_gate,
                    m,
                    calibration,
                    config,
                )

            eye_plans[side] = EyeRepairPlan(
                side=side,
                active=is_act,
                is_transition=is_trans,
                temporal_repair_weight=w_t if is_act else 0.0,
                glint_weight=g_w,
                status=status,
                reason_codes=codes,
                measurement=m,
            )
            for c in codes:
                if c not in frame_reasons:
                    frame_reasons.append(c)

        any_act = any(ep.active for ep in eye_plans.values())
        if any_act:
            act_statuses = {ep.status for ep in eye_plans.values() if ep.active}
            frame_status = (
                STATUS_REPAIRED_SELECTIVE
                if STATUS_REPAIRED_SELECTIVE in act_statuses
                else STATUS_REPAIRED_SELECTIVE_TRANSITION
            )
        else:
            st_list = [ep.status for ep in eye_plans.values()]
            frame_status = st_list[0] if len(set(st_list)) == 1 else REASON_PASSTHROUGH_MIXED

        plans.append(
            FrameRepairPlan(
                frame_index=observations[i].frame_index,
                active=any_act,
                status=frame_status,
                reason_codes=tuple(frame_reasons),
                eyes=eye_plans,
            )
        )

    return plans


def build_single_frame_selective_plan(
    rgb_u8: np.ndarray,
    obs: FrameObservation,
    raw_fit: BinocularGazeFit,
    applied_gaze: GazeState,
    calibration: BinocularCalibration,
    intrinsics: CameraIntrinsics,
    config: CorrectionConfig,
    *,
    external_control: GazeControlFrame | None = None,
    correction_enabled: bool = True,
) -> FrameRepairPlan:
    """Convenience single-frame selective assessment when ``render_frame_eye_correction`` is called directly."""
    patches = extract_frame_eye_patches(rgb_u8, obs)
    ext_map = None if external_control is None else {0: external_control}
    # Use a single-element causal evaluation so single-frame spike pruning does not drop a lone smeared frame
    single_cfg = CorrectionConfig(
        **{
            **config.__dict__,
            "causal": True,
        }
    )
    measurements, _ = assess_sequence_defects(
        [patches],
        [obs],
        [raw_fit],
        [applied_gaze],
        [correction_enabled],
        calibration,
        intrinsics,
        single_cfg,
        external_controls=ext_map,
    )
    plans = schedule_selective_repair(measurements, [obs], calibration, single_cfg)
    return plans[0]
