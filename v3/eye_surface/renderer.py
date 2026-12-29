"""Physically-based linear-light 3D binocular eyeball renderer with selective narrow residual and strict outside-eye invariance."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import (
    compute_diffuse_shading,
    compute_lid_shadow,
    sample_polar_albedo,
)
from .contracts import (
    EYE_SIDES,
    REASON_PASSIVE_BASELINE,
    REASON_PASSTHROUGH_CLOSED,
    REASON_PASSTHROUGH_CONTROL_DISABLED,
    REASON_PASSTHROUGH_EMPTY_ROI,
    REASON_PASSTHROUGH_EXTERNAL_OCCLUDED,
    REASON_PASSTHROUGH_MIXED,
    REASON_PASSTHROUGH_NO_GLOBE_HIT,
    REASON_PASSTHROUGH_OCCLUDED,
    REASON_PASSTHROUGH_UNTRUSTED_GEOMETRY,
    REASON_PASSTHROUGH_UNTRUSTED_LID,
    REASON_PASSTHROUGH_ZERO_RESIDUAL,
    STATUS_APPLIED,
    STATUS_ATTENUATED_NEAR_CLOSED,
    STATUS_REPAIRED_SELECTIVE,
    STATUS_REPAIRED_SELECTIVE_TRANSITION,
    BinocularCalibration,
    CameraIntrinsics,
    CorrectionConfig,
    EyeObservation,
    EyeSurfaceModel,
    FrameObservation,
    GazeControlFrame,
    GazeState,
    LightingCalibration,
)
from .gaze import BinocularGazeFit, fit_joint_binocular_gaze
from .geometry import (
    ApertureEvaluation,
    EyelidApertureSpline,
    binocular_eye_angles,
    corneal_dome_normal_eye,
    gaze_direction_head,
    linear_to_uint8_srgb,
    listing_rotation_from_gaze,
    pixel_rays_cam,
    ray_sphere_intersect,
    uint8_srgb_to_linear,
)
from .selective import (
    FrameRepairPlan,
    build_single_frame_selective_plan,
    compute_occlusion_visibility,
)

# Backwards-compatible internal alias
_compute_occlusion_visibility = compute_occlusion_visibility


@dataclass
class PhotometricAdaptationState:
    """Smooth bounded linear-RGB exposure/white-balance state anchored to visible sclera."""

    gain_rgb: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float64))
    initialized: bool = False


@dataclass(frozen=True)
class EyeRenderDiagnostic:
    """Per-eye rendering status, confidence, occlusion, defect telemetry, and pixel delta metrics."""

    side: str
    status: str
    applied: bool
    render_weight: float
    aperture_px: float
    aperture_norm: float
    aperture_span_norm: float
    lid_edge_confidence: float
    open_iris_confidence: float
    external_occlusion_fraction: float
    modified_pixels: int
    mean_abs_diff_u8: float
    max_abs_diff_u8: int
    reason_codes: tuple[str, ...] = ()
    defect_score: float = 0.0
    iris_sharpness_ratio: float = 1.0
    iris_contrast_ratio: float = 1.0
    iris_appearance_mae_u8: float = 0.0
    iris_appearance_ncc: float = 1.0
    gaze_deviation_deg: float = 0.0
    temporal_repair_weight: float = 0.0
    glint_weight: float = 0.0
    glint_max_boost_u8: int = 0
    residual_area_fraction: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "side": self.side,
            "status": self.status,
            "applied": self.applied,
            "render_weight": float(self.render_weight),
            "aperture_px": float(self.aperture_px),
            "aperture_norm": float(self.aperture_norm),
            "aperture_span_norm": float(self.aperture_span_norm),
            "lid_edge_confidence": float(self.lid_edge_confidence),
            "open_iris_confidence": float(self.open_iris_confidence),
            "external_occlusion_fraction": float(self.external_occlusion_fraction),
            "modified_pixels": int(self.modified_pixels),
            "mean_abs_diff_u8": float(self.mean_abs_diff_u8),
            "max_abs_diff_u8": int(self.max_abs_diff_u8),
            "reason_codes": list(self.reason_codes),
            "defect_score": float(self.defect_score),
            "iris_sharpness_ratio": float(self.iris_sharpness_ratio),
            "iris_contrast_ratio": float(self.iris_contrast_ratio),
            "iris_appearance_mae_u8": float(self.iris_appearance_mae_u8),
            "iris_appearance_ncc": float(self.iris_appearance_ncc),
            "gaze_deviation_deg": float(self.gaze_deviation_deg),
            "temporal_repair_weight": float(self.temporal_repair_weight),
            "glint_weight": float(self.glint_weight),
            "glint_max_boost_u8": int(self.glint_max_boost_u8),
            "residual_area_fraction": float(self.residual_area_fraction),
        }


@dataclass(frozen=True)
class FrameRenderResult:
    """Rendered RGB frame plus strict pre-encode outside-eye invariance and selective diagnostics."""

    rgb_u8: np.ndarray
    eye_mask: np.ndarray  # bool (H, W) pixels eligible for modification
    applied: bool
    status: str
    eyes: dict[str, EyeRenderDiagnostic]
    outside_eye_changed_pixels: int
    outside_eye_max_abs_diff: int
    inside_eye_changed_pixels: int
    inside_eye_mean_abs_diff: float
    inside_eye_max_abs_diff: int
    exact_passthrough_pre_encode: bool = False
    reason_codes: tuple[str, ...] = ()
    frame_defect_score: float = 0.0
    temporal_repair_weight: float = 0.0


def _smoothstep_scalar(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    u = float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def _render_single_eye_roi(
    src_roi_lin: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    eye_obs: EyeObservation,
    eye_model: EyeSurfaceModel,
    eye_yaw_deg: float,
    eye_pitch_deg: float,
    r_cam_from_head: np.ndarray,
    t_cam_from_head: np.ndarray,
    intrinsics: CameraIntrinsics,
    lighting: LightingCalibration,
    config: CorrectionConfig,
    photometric_gain_rgb: np.ndarray,
    closure_factor: float,
    *,
    selective_mode: bool = False,
    glint_weight_scale: float = 1.0,
    glint_ceiling_linear: float | None = None,
    glint_max_luma_linear: float | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    ApertureEvaluation,
    np.ndarray | None,
]:
    """Ray-trace one 3D eyeball over its integer ROI with supersampling in linear RGB.

    Returns
    ``(rendered_roi_lin, diffuse_roi_lin, hit_coverage, mean_theta_rad, ap_eval, sclera_sample_ratio_or_None)``.
    """
    h_roi = y1 - y0
    w_roi = x1 - x0
    spline = EyelidApertureSpline(eye_obs.upper_lid_xy, eye_obs.lower_lid_xy)
    uu_pix, vv_pix = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64) + 0.5,
        np.arange(y0, y1, dtype=np.float64) + 0.5,
    )
    ap_eval_pix = spline.evaluate_grid(
        uu_pix,
        vv_pix,
        inset_px=config.lid_inset_px,
        feather_px=config.edge_feather_px,
    )

    c_cam = r_cam_from_head @ eye_model.center_head_m + t_cam_from_head
    r_eye = listing_rotation_from_gaze(gaze_direction_head(eye_yaw_deg, eye_pitch_deg))
    r_cam_from_eye = r_cam_from_head @ r_eye
    r_eye_from_cam = r_cam_from_eye.T

    ss = int(config.supersample)
    sub_offsets = (np.arange(ss, dtype=np.float64) + 0.5) / ss
    inv_ss2 = 1.0 / float(ss * ss)

    accum_rgb = np.zeros((h_roi, w_roi, 3), dtype=np.float32)
    accum_diffuse = np.zeros((h_roi, w_roi, 3), dtype=np.float32)
    accum_hit = np.zeros((h_roi, w_roi), dtype=np.float32)
    accum_theta = np.zeros((h_roi, w_roi), dtype=np.float32)

    active_pix = ap_eval_pix.alpha > 0.0
    if not np.any(active_pix):
        return accum_rgb, accum_diffuse, accum_hit, accum_theta, ap_eval_pix, None

    ys_idx, xs_idx = np.nonzero(active_pix)
    base_u = xs_idx.astype(np.float64) + float(x0)
    base_v = ys_idx.astype(np.float64) + float(y0)
    gain_vec = (lighting.clip_photometric_gain_rgb * photometric_gain_rgb).astype(
        np.float32
    )

    # Aperture-coupled specular attenuation so reflections vanish into narrowing lids
    ap_glint_gate = _smoothstep_scalar(
        eye_obs.aperture_norm,
        config.selective_glint_min_aperture_norm if selective_mode else 0.17,
        config.selective_glint_full_aperture_norm if selective_mode else 0.27,
    )
    closure_glint_vis = float((1.0 - np.clip(closure_factor, 0.0, 1.0)) ** 2)
    eff_glint_gate = float(
        np.clip(glint_weight_scale * ap_glint_gate * closure_glint_vis, 0.0, 1.0)
    )

    # Select calibrated catchlight lobes (never allow legacy broad fill lobes in selective mode)
    active_lobes = []
    if (
        config.enable_catchlights
        and lighting.catchlights
        and lighting.catchlights_detected
        and eff_glint_gate > 1e-4
    ):
        for lobe in lighting.catchlights:
            if selective_mode and lobe.shininess < 100.0:
                continue
            eff_str = float(lobe.strength * config.catchlight_strength_scale)
            if selective_mode:
                if glint_ceiling_linear is not None:
                    eff_str = min(
                        eff_str,
                        float(glint_ceiling_linear) * float(config.selective_glint_max_scale),
                    )
                else:
                    eff_str *= float(config.selective_glint_max_scale)
            if eff_str > 1e-4:
                active_lobes.append((lobe, eff_str))

    # Track rendered vs observed clean sclera ratio for smooth photometric adaptation
    sclera_obs_acc = []
    sclera_ren_acc = []

    for oy in sub_offsets:
        for ox in sub_offsets:
            u_s = base_u + ox
            v_s = base_v + oy
            rays = pixel_rays_cam(
                u_s, v_s, intrinsics.focal_px, intrinsics.cx_px, intrinsics.cy_px
            )
            hit, _, n_sphere_cam, _ = ray_sphere_intersect(
                rays, c_cam, eye_model.eyeball_radius_m
            )
            if not np.any(hit):
                continue

            sub_y = ys_idx[hit]
            sub_x = xs_idx[hit]
            n_hit_cam = n_sphere_cam[hit]
            q_eye = n_hit_cam @ r_eye_from_cam.T
            theta = np.arccos(np.clip(q_eye[:, 2], -1.0, 1.0))

            # 1. Stable canonical spherical polar albedo
            albedo = sample_polar_albedo(
                eye_model.albedo_polar_linear,
                eye_model.max_theta_rad,
                q_eye,
            )

            # 2. Diffuse lighting + upper-lid & corner shadow
            diff_sh = compute_diffuse_shading(n_hit_cam, lighting)
            sub_ap = ApertureEvaluation(
                inside_mask=ap_eval_pix.inside_mask[sub_y, sub_x],
                alpha=ap_eval_pix.alpha[sub_y, sub_x],
                dist_upper_px=ap_eval_pix.dist_upper_px[sub_y, sub_x],
                dist_lower_px=ap_eval_pix.dist_lower_px[sub_y, sub_x],
                local_aperture_px=ap_eval_pix.local_aperture_px[sub_y, sub_x],
                s_norm=ap_eval_pix.s_norm[sub_y, sub_x],
            )
            lid_sh = compute_lid_shadow(
                sub_ap,
                lighting,
                eye_width_px=eye_obs.eye_width_px,
                closure_factor=closure_factor,
                shadow_scale=config.lid_shadow_scale,
            )
            lit_diffuse = np.clip(
                albedo * (diff_sh * lid_sh)[:, None] * gain_vec[None, :],
                0.0,
                1.0,
            )

            # 3. Calibrated 3D corneal dome specular catchlights (no glassy Fresnel blowup,
            # confined to anterior cornea, extinguished by narrowing upper lid)
            spec_total = np.zeros_like(lit_diffuse)
            if active_lobes:
                n_cornea_eye = corneal_dome_normal_eye(
                    q_eye,
                    eye_model.iris_half_angle_rad,
                    eye_model.cornea_curvature_ratio,
                )
                n_cornea_cam = n_cornea_eye @ r_cam_from_eye.T
                v_cam = -rays[hit]
                # Restrict corneal specular cleanly to the anterior cornea (avoids glossy sclera)
                t_c0 = 0.88 * eye_model.iris_half_angle_rad
                t_c1 = 1.12 * eye_model.iris_half_angle_rad
                u_c = np.clip((theta - t_c0) / max(1e-5, t_c1 - t_c0), 0.0, 1.0)
                cornea_mask = (1.0 - u_c * u_c * (3.0 - 2.0 * u_c)).astype(np.float32)

                scale_ref = max(0.5, float(eye_obs.eye_width_px) / 40.0)
                upper_vis = np.clip(
                    (sub_ap.dist_upper_px - 0.9 * scale_ref) / (2.6 * scale_ref),
                    0.0,
                    1.0,
                ).astype(np.float32)
                lid_vis = upper_vis * cornea_mask * eff_glint_gate

                for lobe, eff_str in active_lobes:
                    h_vec = lobe.direction_cam[None, :] + v_cam
                    h_vec /= np.maximum(
                        1e-8, np.linalg.norm(h_vec, axis=-1, keepdims=True)
                    )
                    ndoth = np.clip(
                        np.einsum("ij,ij->i", n_cornea_cam, h_vec), 0.0, 1.0
                    )
                    lobe_i = (
                        eff_str
                        * np.power(ndoth, float(lobe.shininess)).astype(np.float32)
                        * lid_vis
                    )
                    spec_total += (
                        lobe_i[:, None] * lobe.color_linear.astype(np.float32)[None, :]
                    )

                # In selective mode, enforce strict calibrated corneal luminance ceiling so
                # synthetic catchlights never create bright dots exceeding the clip's clean glints.
                if selective_mode and glint_max_luma_linear is not None:
                    diff_luma = (
                        0.2126 * lit_diffuse[:, 0]
                        + 0.7152 * lit_diffuse[:, 1]
                        + 0.0722 * lit_diffuse[:, 2]
                    )
                    spec_luma = (
                        0.2126 * spec_total[:, 0]
                        + 0.7152 * spec_total[:, 1]
                        + 0.0722 * spec_total[:, 2]
                    )
                    headroom = np.maximum(0.0, float(glint_max_luma_linear) - diff_luma)
                    scale_cap = np.where(
                        spec_luma > 1e-6,
                        np.minimum(1.0, headroom / np.maximum(spec_luma, 1e-6)),
                        1.0,
                    ).astype(np.float32)
                    spec_total *= scale_cap[:, None]

            sample_lin = np.clip(lit_diffuse + spec_total, 0.0, 1.0)
            accum_rgb[sub_y, sub_x] += sample_lin * inv_ss2
            accum_diffuse[sub_y, sub_x] += lit_diffuse * inv_ss2
            accum_hit[sub_y, sub_x] += inv_ss2
            accum_theta[sub_y, sub_x] += theta.astype(np.float32) * inv_ss2

            # Collect sclera photometric anchors on the first subpixel pass
            if (
                ox == sub_offsets[0]
                and oy == sub_offsets[0]
                and eye_obs.open_iris_confidence > 0.60
            ):
                scl_m = (
                    (theta > eye_model.iris_half_angle_rad * 1.18)
                    & (sub_ap.dist_upper_px > 2.0)
                    & (sub_ap.alpha > 0.65)
                )
                if np.any(scl_m):
                    obs_scl = src_roi_lin[sub_y[scl_m], sub_x[scl_m]]
                    ren_scl = (
                        albedo[scl_m]
                        * (diff_sh[scl_m] * lid_sh[scl_m])[:, None]
                        * lighting.clip_photometric_gain_rgb.astype(np.float32)[None, :]
                    )
                    luma_obs = (
                        0.2126 * obs_scl[:, 0]
                        + 0.7152 * obs_scl[:, 1]
                        + 0.0722 * obs_scl[:, 2]
                    )
                    non_spec = luma_obs < float(np.percentile(luma_obs, 85))
                    if np.any(non_spec):
                        sclera_obs_acc.append(obs_scl[non_spec])
                        sclera_ren_acc.append(ren_scl[non_spec])

    # Normalize accumulated RGB and theta by hit fraction for partial-hit edge pixels
    inv_hit = np.where(accum_hit > 1e-4, 1.0 / np.maximum(accum_hit, 1e-4), 0.0).astype(
        np.float32
    )
    rendered = (accum_rgb * inv_hit[..., None]).astype(np.float32)
    diffuse = (accum_diffuse * inv_hit[..., None]).astype(np.float32)
    mean_theta = np.where(accum_hit > 1e-4, accum_theta * inv_hit, np.pi).astype(
        np.float32
    )

    ratio_est: np.ndarray | None = None
    if sclera_obs_acc and sclera_ren_acc:
        obs_cat = np.concatenate(sclera_obs_acc, axis=0)
        ren_cat = np.concatenate(sclera_ren_acc, axis=0)
        if obs_cat.shape[0] >= 8:
            med_obs = np.median(obs_cat, axis=0).astype(np.float64)
            med_ren = np.median(ren_cat, axis=0).astype(np.float64)
            ratio_est = np.clip(
                med_obs / np.maximum(0.04, med_ren),
                config.photometric_gain_min,
                config.photometric_gain_max,
            )

    return rendered, diffuse, accum_hit, mean_theta, ap_eval_pix, ratio_est


def _build_selective_spatial_mask(
    src_roi_lin: np.ndarray,
    diffuse_lin: np.ndarray,
    mean_theta: np.ndarray,
    hit_cov: np.ndarray,
    eye_model: EyeSurfaceModel,
    config: CorrectionConfig,
) -> np.ndarray:
    """Construct narrow spatial residual support centered on the iris/limbus + measured bleed only.

    Peripheral sclera and canthal corners stay strictly 0.0 so clean eye regions remain untouched.
    """
    t_inner = float(config.selective_iris_support_scale) * eye_model.iris_half_angle_rad
    t_outer = float(config.selective_iris_feather_scale) * eye_model.iris_half_angle_rad
    t_bleed = float(config.selective_bleed_max_scale) * eye_model.iris_half_angle_rad

    u_iris = np.clip((mean_theta - t_inner) / max(1e-4, t_outer - t_inner), 0.0, 1.0)
    iris_support = (1.0 - u_iris * u_iris * (3.0 - 2.0 * u_iris)).astype(np.float32)

    # Allow narrow perilimbal bleed cleanup ONLY where smoothed local pixel residual exceeds noise floor
    err_lin = np.mean(np.abs(src_roi_lin - diffuse_lin), axis=-1).astype(np.float32)
    err_smooth = cv2.GaussianBlur(err_lin, (3, 3), 0.8)
    bleed_u = np.clip(
        (err_smooth - float(config.selective_bleed_err_floor_linear)) / 0.08,
        0.0,
        1.0,
    ).astype(np.float32)
    u_bleed = np.clip((mean_theta - t_outer) / max(1e-4, t_bleed - t_outer), 0.0, 1.0)
    bleed_env = (1.0 - u_bleed * u_bleed * (3.0 - 2.0 * u_bleed)).astype(np.float32)

    spatial = np.maximum(iris_support, 0.75 * bleed_u * bleed_env)
    spatial = np.where((hit_cov > 1e-4) & (mean_theta <= t_bleed), spatial, 0.0)
    return spatial.astype(np.float32)


def _render_selective_frame(
    rgb_u8: np.ndarray,
    obs: FrameObservation,
    gaze: GazeState,
    calibration: BinocularCalibration,
    intrinsics: CameraIntrinsics,
    cfg: CorrectionConfig,
    *,
    external_control: GazeControlFrame | None,
    correction_enabled: bool,
    photometric_state: PhotometricAdaptationState | None,
    repair_plan: FrameRepairPlan | None,
    raw_fit: BinocularGazeFit | None,
) -> FrameRenderResult:
    """Render selective narrow-residual eye repair retaining good/protected frames bit-for-bit."""
    h, w = rgb_u8.shape[:2]
    plan = repair_plan
    if plan is None:
        rf = (
            raw_fit
            if raw_fit is not None
            else fit_joint_binocular_gaze(obs, calibration, intrinsics, cfg)
        )
        plan = build_single_frame_selective_plan(
            rgb_u8,
            obs,
            rf,
            gaze,
            calibration,
            intrinsics,
            cfg,
            external_control=external_control,
            correction_enabled=correction_enabled,
        )

    out_u8 = rgb_u8.copy()
    union_eye_mask = np.zeros((h, w), dtype=bool)
    p_state = (
        photometric_state
        if photometric_state is not None
        else PhotometricAdaptationState()
    )
    eye_diags: dict[str, EyeRenderDiagnostic] = {}
    new_ratios: list[np.ndarray] = []

    pose = obs.head_pose
    ang_map = binocular_eye_angles(gaze.yaw_deg, gaze.pitch_deg, gaze.vergence_deg)

    for side in EYE_SIDES:
        ep = plan.eyes[side]
        m = ep.measurement
        eo = obs.eyes.get(side)
        em = calibration.eyes[side]

        def _retained_diag(status: str, codes: tuple[str, ...]) -> EyeRenderDiagnostic:
            return EyeRenderDiagnostic(
                side=side,
                status=status,
                applied=False,
                render_weight=0.0,
                aperture_px=0.0 if eo is None else eo.aperture_px,
                aperture_norm=0.0 if eo is None else eo.aperture_norm,
                aperture_span_norm=0.0 if eo is None else eo.aperture_span_norm,
                lid_edge_confidence=0.0 if eo is None else eo.lid_edge_confidence,
                open_iris_confidence=0.0 if eo is None else eo.open_iris_confidence,
                external_occlusion_fraction=m.external_occlusion_fraction,
                modified_pixels=0,
                mean_abs_diff_u8=0.0,
                max_abs_diff_u8=0,
                reason_codes=codes,
                defect_score=m.defect_score,
                iris_sharpness_ratio=m.iris_sharpness_ratio,
                iris_contrast_ratio=m.iris_contrast_ratio,
                iris_appearance_mae_u8=m.iris_appearance_mae_u8,
                iris_appearance_ncc=m.iris_appearance_ncc,
                gaze_deviation_deg=m.gaze_deviation_deg,
                temporal_repair_weight=0.0,
                glint_weight=0.0,
                glint_max_boost_u8=0,
                residual_area_fraction=0.0,
            )

        if (
            (not ep.active)
            or ep.temporal_repair_weight <= 1e-4
            or pose is None
            or eo is None
        ):
            eye_diags[side] = _retained_diag(ep.status, ep.reason_codes)
            continue

        spline = EyelidApertureSpline(eo.upper_lid_xy, eo.lower_lid_xy)
        x0, y0, x1, y1 = spline.bounding_box(w, h, pad_px=2)
        if x1 <= x0 or y1 <= y0:
            eye_diags[side] = _retained_diag(
                REASON_PASSTHROUGH_EMPTY_ROI, (REASON_PASSTHROUGH_EMPTY_ROI,)
            )
            continue

        src_roi_u8 = rgb_u8[y0:y1, x0:x1]
        src_roi_lin = uint8_srgb_to_linear(src_roi_u8)
        eye_yaw, eye_pitch = ang_map[side]
        closure_factor = float(np.clip(1.0 - m.aperture_gate, 0.0, 1.0))

        rendered_lin, diffuse_lin, hit_cov, mean_theta, ap_eval, ratio_est = (
            _render_single_eye_roi(
                src_roi_lin,
                x0,
                y0,
                x1,
                y1,
                eo,
                em,
                eye_yaw,
                eye_pitch,
                pose.r_cam_from_head,
                pose.t_cam_from_head,
                intrinsics,
                calibration.lighting,
                cfg,
                (
                    p_state.gain_rgb
                    if cfg.enable_photometric_adaptation
                    else np.ones(3, dtype=np.float64)
                ),
                closure_factor,
                selective_mode=True,
                glint_weight_scale=ep.glint_weight,
                glint_ceiling_linear=m.glint_ceiling_linear,
                glint_max_luma_linear=m.glint_max_luma_linear,
            )
        )
        if ratio_est is not None:
            new_ratios.append(ratio_est)

        occ_vis, occ_frac = compute_occlusion_visibility(src_roi_lin, ap_eval, em, cfg)
        if occ_frac > cfg.selective_max_external_occlusion_fraction:
            eye_diags[side] = _retained_diag(
                REASON_PASSTHROUGH_OCCLUDED, (REASON_PASSTHROUGH_OCCLUDED,)
            )
            continue

        spatial_mask = _build_selective_spatial_mask(
            src_roi_lin, diffuse_lin, mean_theta, hit_cov, em, cfg
        )
        alpha = (
            ep.temporal_repair_weight
            * float(cfg.selective_residual_max_blend)
            * spatial_mask
            * ap_eval.alpha
            * hit_cov
            * occ_vis
        ).astype(np.float32)
        alpha = np.where(ap_eval.inside_mask, np.clip(alpha, 0.0, 1.0), 0.0)
        write_mask = alpha > 1e-3

        if not np.any(write_mask):
            eye_diags[side] = _retained_diag(
                REASON_PASSTHROUGH_ZERO_RESIDUAL, (REASON_PASSTHROUGH_ZERO_RESIDUAL,)
            )
            continue

        # Asymmetric-bounded residual: restores smeared dark pupil/iris/limbal depth cleanly
        # while capping positive brightening so glossy halos & bright dots cannot appear.
        max_pos = float(cfg.selective_residual_max_pos_delta_linear)
        max_neg = float(cfg.selective_residual_max_neg_delta_linear)
        delta_lin = np.clip(rendered_lin - src_roi_lin, -max_neg, max_pos)
        delta_diff_lin = np.clip(diffuse_lin - src_roi_lin, -max_neg, max_pos)

        comp_lin = np.clip(src_roi_lin + alpha[..., None] * delta_lin, 0.0, 1.0)
        comp_diff_lin = np.clip(src_roi_lin + alpha[..., None] * delta_diff_lin, 0.0, 1.0)

        # Enforce strict source-calibrated specular ceiling inside the cornea so glints
        # never exceed the calibrated clean-clip maximum or existing source brightness.
        if ep.glint_weight > 0.0:
            src_luma = (
                0.2126 * src_roi_lin[..., 0]
                + 0.7152 * src_roi_lin[..., 1]
                + 0.0722 * src_roi_lin[..., 2]
            )
            comp_luma = (
                0.2126 * comp_lin[..., 0]
                + 0.7152 * comp_lin[..., 1]
                + 0.0722 * comp_lin[..., 2]
            )
            diff_luma = (
                0.2126 * comp_diff_lin[..., 0]
                + 0.7152 * comp_diff_lin[..., 1]
                + 0.0722 * comp_diff_lin[..., 2]
            )
            cornea_cap = np.maximum(
                np.maximum(src_luma, diff_luma), float(m.glint_max_luma_linear)
            )
            in_cornea = mean_theta <= 1.15 * em.iris_half_angle_rad
            excess_mask = in_cornea & (comp_luma > cornea_cap + 1e-6)
            if np.any(excess_mask):
                spec_only = np.maximum(0.0, comp_lin - comp_diff_lin)
                spec_l = np.maximum(1e-6, comp_luma - diff_luma)
                keep_scale = np.clip(
                    (cornea_cap - diff_luma) / spec_l, 0.0, 1.0
                ).astype(np.float32)
                comp_lin = np.where(
                    excess_mask[..., None],
                    np.clip(comp_diff_lin + spec_only * keep_scale[..., None], 0.0, 1.0),
                    comp_lin,
                )

        comp_u8 = linear_to_uint8_srgb(comp_lin)
        comp_diff_u8 = linear_to_uint8_srgb(comp_diff_lin)

        # Write strictly inside write_mask; check actual pixel changes
        roi_out = out_u8[y0:y1, x0:x1]
        roi_out[write_mask] = comp_u8[write_mask]
        union_eye_mask[y0:y1, x0:x1] |= write_mask

        diff_roi = np.abs(
            roi_out[write_mask].astype(np.int16) - src_roi_u8[write_mask].astype(np.int16)
        )
        glint_boost = (
            comp_u8[write_mask].astype(np.int16) - comp_diff_u8[write_mask].astype(np.int16)
        )
        glint_max_boost = int(max(0, int(np.max(glint_boost)))) if glint_boost.size else 0
        inside_ap_px = max(1, int(np.sum(ap_eval.inside_mask)))
        actual_mod_px = int(np.sum(np.max(diff_roi, axis=-1) > 0))
        res_area_frac = float(np.sum(write_mask)) / float(inside_ap_px)

        eye_diags[side] = EyeRenderDiagnostic(
            side=side,
            status=ep.status,
            applied=actual_mod_px > 0,
            render_weight=float(ep.temporal_repair_weight * cfg.selective_residual_max_blend),
            aperture_px=eo.aperture_px,
            aperture_norm=eo.aperture_norm,
            aperture_span_norm=eo.aperture_span_norm,
            lid_edge_confidence=eo.lid_edge_confidence,
            open_iris_confidence=eo.open_iris_confidence,
            external_occlusion_fraction=occ_frac,
            modified_pixels=actual_mod_px,
            mean_abs_diff_u8=float(np.mean(diff_roi)) if diff_roi.size else 0.0,
            max_abs_diff_u8=int(np.max(diff_roi)) if diff_roi.size else 0,
            reason_codes=ep.reason_codes,
            defect_score=m.defect_score,
            iris_sharpness_ratio=m.iris_sharpness_ratio,
            iris_contrast_ratio=m.iris_contrast_ratio,
            iris_appearance_mae_u8=m.iris_appearance_mae_u8,
            iris_appearance_ncc=m.iris_appearance_ncc,
            gaze_deviation_deg=m.gaze_deviation_deg,
            temporal_repair_weight=ep.temporal_repair_weight,
            glint_weight=ep.glint_weight,
            glint_max_boost_u8=glint_max_boost,
            residual_area_fraction=res_area_frac,
        )

    if cfg.enable_photometric_adaptation and new_ratios:
        mean_ratio = np.mean(np.stack(new_ratios, axis=0), axis=0)
        if not p_state.initialized:
            p_state.gain_rgb = mean_ratio.copy()
            p_state.initialized = True
        else:
            a = float(cfg.photometric_ema_alpha)
            p_state.gain_rgb = np.clip(
                a * mean_ratio + (1.0 - a) * p_state.gain_rgb,
                cfg.photometric_gain_min,
                cfg.photometric_gain_max,
            )

    # Strict pre-encode outside-eye & exact-passthrough invariance verification
    abs_diff_all = np.abs(out_u8.astype(np.int16) - rgb_u8.astype(np.int16))
    outside_mask = ~union_eye_mask
    if np.any(outside_mask):
        out_diff_px = np.max(abs_diff_all[outside_mask], axis=-1)
        outside_changed = int(np.sum(out_diff_px > 0))
        outside_max = int(np.max(out_diff_px))
    else:
        outside_changed = 0
        outside_max = 0

    if np.any(union_eye_mask):
        in_diff = abs_diff_all[union_eye_mask]
        inside_changed = int(np.sum(np.max(in_diff, axis=-1) > 0))
        inside_mean = float(np.mean(in_diff))
        inside_max = int(np.max(in_diff))
    else:
        inside_changed = 0
        inside_mean = 0.0
        inside_max = 0

    applied_any = any(d.applied for d in eye_diags.values())
    if applied_any:
        statuses = {d.status for d in eye_diags.values() if d.applied}
        frame_status = (
            STATUS_REPAIRED_SELECTIVE
            if STATUS_REPAIRED_SELECTIVE in statuses
            else STATUS_REPAIRED_SELECTIVE_TRANSITION
        )
    else:
        statuses = [d.status for d in eye_diags.values()]
        frame_status = (
            statuses[0] if len(set(statuses)) == 1 else REASON_PASSTHROUGH_MIXED
        )

    frame_reasons: list[str] = []
    for side in EYE_SIDES:
        for rc in eye_diags[side].reason_codes:
            if rc not in frame_reasons:
                frame_reasons.append(rc)

    exact_passthrough = (
        (not applied_any) and (inside_changed == 0) and (outside_changed == 0)
    )
    frame_defect = max(eye_diags[s].defect_score for s in EYE_SIDES)
    frame_temp_w = max(eye_diags[s].temporal_repair_weight for s in EYE_SIDES)

    return FrameRenderResult(
        rgb_u8=out_u8,
        eye_mask=union_eye_mask,
        applied=applied_any,
        status=frame_status,
        eyes=eye_diags,
        outside_eye_changed_pixels=outside_changed,
        outside_eye_max_abs_diff=outside_max,
        inside_eye_changed_pixels=inside_changed,
        inside_eye_mean_abs_diff=inside_mean,
        inside_eye_max_abs_diff=inside_max,
        exact_passthrough_pre_encode=exact_passthrough,
        reason_codes=tuple(frame_reasons),
        frame_defect_score=float(frame_defect),
        temporal_repair_weight=float(frame_temp_w),
    )


def render_frame_eye_correction(
    rgb_u8: np.ndarray,
    obs: FrameObservation,
    gaze: GazeState,
    calibration: BinocularCalibration,
    intrinsics: CameraIntrinsics,
    *,
    config: CorrectionConfig | None = None,
    external_control: GazeControlFrame | None = None,
    correction_enabled: bool = True,
    photometric_state: PhotometricAdaptationState | None = None,
    repair_plan: FrameRepairPlan | None = None,
    raw_fit: BinocularGazeFit | None = None,
) -> FrameRenderResult:
    """Render 3D binocular appearance correction strictly inside visible lid apertures.

    Guarantees:
      - ``mode == "passive"`` or ``not correction_enabled`` or untrusted geometry returns
        an exact bit-for-bit copy of ``rgb_u8`` (fail closed).
      - ``mode == "selective"`` retains clean and protected frames bit-for-bit unchanged
        before encoding and applies a narrow, source-glint-calibrated residual strictly over
        measured open-eye defects.
      - Every pixel outside the trusted eye aperture masks is untouched bit-for-bit
        (``outside_eye_changed_pixels == 0`` verified pre-encode).
      - Closed lids and genuine occluders are respected without fabricating closed eyelids.
    """
    cfg = config or CorrectionConfig()
    if cfg.mode == "selective":
        return _render_selective_frame(
            rgb_u8,
            obs,
            gaze,
            calibration,
            intrinsics,
            cfg,
            external_control=external_control,
            correction_enabled=correction_enabled,
            photometric_state=photometric_state,
            repair_plan=repair_plan,
            raw_fit=raw_fit,
        )

    h, w = rgb_u8.shape[:2]
    empty_mask = np.zeros((h, w), dtype=bool)

    def _passthrough(status: str) -> FrameRenderResult:
        eye_diags: dict[str, EyeRenderDiagnostic] = {}
        for side in EYE_SIDES:
            eo = obs.eyes.get(side)
            eye_diags[side] = EyeRenderDiagnostic(
                side=side,
                status=status,
                applied=False,
                render_weight=0.0,
                aperture_px=0.0 if eo is None else eo.aperture_px,
                aperture_norm=0.0 if eo is None else eo.aperture_norm,
                aperture_span_norm=0.0 if eo is None else eo.aperture_span_norm,
                lid_edge_confidence=0.0 if eo is None else eo.lid_edge_confidence,
                open_iris_confidence=0.0 if eo is None else eo.open_iris_confidence,
                external_occlusion_fraction=0.0,
                modified_pixels=0,
                mean_abs_diff_u8=0.0,
                max_abs_diff_u8=0,
                reason_codes=(status,),
            )
        return FrameRenderResult(
            rgb_u8=rgb_u8.copy(),
            eye_mask=empty_mask,
            applied=False,
            status=status,
            eyes=eye_diags,
            outside_eye_changed_pixels=0,
            outside_eye_max_abs_diff=0,
            inside_eye_changed_pixels=0,
            inside_eye_mean_abs_diff=0.0,
            inside_eye_max_abs_diff=0,
            exact_passthrough_pre_encode=True,
            reason_codes=(status,),
        )

    if cfg.mode == "passive":
        return _passthrough(REASON_PASSIVE_BASELINE)
    if not correction_enabled:
        return _passthrough(REASON_PASSTHROUGH_CONTROL_DISABLED)
    if not obs.geometry_trusted or obs.head_pose is None:
        return _passthrough(REASON_PASSTHROUGH_UNTRUSTED_GEOMETRY)

    pose = obs.head_pose
    out_u8 = rgb_u8.copy()
    union_eye_mask = np.zeros((h, w), dtype=bool)
    ang_map = binocular_eye_angles(gaze.yaw_deg, gaze.pitch_deg, gaze.vergence_deg)

    p_state = (
        photometric_state
        if photometric_state is not None
        else PhotometricAdaptationState()
    )
    eye_diags: dict[str, EyeRenderDiagnostic] = {}
    new_ratios: list[np.ndarray] = []

    for side in EYE_SIDES:
        eo = obs.eyes[side]
        em = calibration.eyes[side]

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
            eye_diags[side] = EyeRenderDiagnostic(
                side=side,
                status=REASON_PASSTHROUGH_EXTERNAL_OCCLUDED,
                applied=False,
                render_weight=0.0,
                aperture_px=eo.aperture_px,
                aperture_norm=eo.aperture_norm,
                aperture_span_norm=eo.aperture_span_norm,
                lid_edge_confidence=eo.lid_edge_confidence,
                open_iris_confidence=eo.open_iris_confidence,
                external_occlusion_fraction=1.0,
                modified_pixels=0,
                mean_abs_diff_u8=0.0,
                max_abs_diff_u8=0,
                reason_codes=(REASON_PASSTHROUGH_EXTERNAL_OCCLUDED,),
            )
            continue

        if eo.lid_edge_confidence < cfg.min_lid_edge_confidence:
            eye_diags[side] = EyeRenderDiagnostic(
                side=side,
                status=REASON_PASSTHROUGH_UNTRUSTED_LID,
                applied=False,
                render_weight=0.0,
                aperture_px=eo.aperture_px,
                aperture_norm=eo.aperture_norm,
                aperture_span_norm=eo.aperture_span_norm,
                lid_edge_confidence=eo.lid_edge_confidence,
                open_iris_confidence=eo.open_iris_confidence,
                external_occlusion_fraction=0.0,
                modified_pixels=0,
                mean_abs_diff_u8=0.0,
                max_abs_diff_u8=0,
                reason_codes=(REASON_PASSTHROUGH_UNTRUSTED_LID,),
            )
            continue

        if (
            eo.aperture_px < cfg.min_render_aperture_px
            or eo.aperture_norm < cfg.min_render_aperture_norm
        ):
            eye_diags[side] = EyeRenderDiagnostic(
                side=side,
                status=REASON_PASSTHROUGH_CLOSED,
                applied=False,
                render_weight=0.0,
                aperture_px=eo.aperture_px,
                aperture_norm=eo.aperture_norm,
                aperture_span_norm=eo.aperture_span_norm,
                lid_edge_confidence=eo.lid_edge_confidence,
                open_iris_confidence=eo.open_iris_confidence,
                external_occlusion_fraction=0.0,
                modified_pixels=0,
                mean_abs_diff_u8=0.0,
                max_abs_diff_u8=0,
                reason_codes=(REASON_PASSTHROUGH_CLOSED,),
            )
            continue

        w_px = float(
            np.clip(
                (eo.aperture_px - cfg.min_render_aperture_px)
                / max(0.5, cfg.full_render_aperture_px - cfg.min_render_aperture_px),
                0.0,
                1.0,
            )
        )
        w_norm = float(
            np.clip(
                (eo.aperture_norm - cfg.min_render_aperture_norm)
                / max(0.02, cfg.full_render_aperture_norm - cfg.min_render_aperture_norm),
                0.0,
                1.0,
            )
        )
        render_weight = float(min(w_px, w_norm))
        render_weight = render_weight * render_weight * (3.0 - 2.0 * render_weight)
        closure_factor = float(np.clip(1.0 - render_weight, 0.0, 1.0))

        spline = EyelidApertureSpline(eo.upper_lid_xy, eo.lower_lid_xy)
        x0, y0, x1, y1 = spline.bounding_box(w, h, pad_px=2)
        if x1 <= x0 or y1 <= y0:
            eye_diags[side] = EyeRenderDiagnostic(
                side=side,
                status=REASON_PASSTHROUGH_EMPTY_ROI,
                applied=False,
                render_weight=0.0,
                aperture_px=eo.aperture_px,
                aperture_norm=eo.aperture_norm,
                aperture_span_norm=eo.aperture_span_norm,
                lid_edge_confidence=eo.lid_edge_confidence,
                open_iris_confidence=eo.open_iris_confidence,
                external_occlusion_fraction=0.0,
                modified_pixels=0,
                mean_abs_diff_u8=0.0,
                max_abs_diff_u8=0,
                reason_codes=(REASON_PASSTHROUGH_EMPTY_ROI,),
            )
            continue

        src_roi_u8 = rgb_u8[y0:y1, x0:x1]
        src_roi_lin = uint8_srgb_to_linear(src_roi_u8)

        eye_yaw, eye_pitch = ang_map[side]
        rendered_lin, diffuse_lin, hit_cov, _, ap_eval, ratio_est = (
            _render_single_eye_roi(
                src_roi_lin,
                x0,
                y0,
                x1,
                y1,
                eo,
                em,
                eye_yaw,
                eye_pitch,
                pose.r_cam_from_head,
                pose.t_cam_from_head,
                intrinsics,
                calibration.lighting,
                cfg,
                (
                    p_state.gain_rgb
                    if cfg.enable_photometric_adaptation
                    else np.ones(3, dtype=np.float64)
                ),
                closure_factor,
                selective_mode=False,
            )
        )
        if ratio_est is not None:
            new_ratios.append(ratio_est)

        occ_vis, occ_frac = compute_occlusion_visibility(src_roi_lin, ap_eval, em, cfg)
        if occ_frac > cfg.max_external_occlusion_fraction:
            eye_diags[side] = EyeRenderDiagnostic(
                side=side,
                status=REASON_PASSTHROUGH_OCCLUDED,
                applied=False,
                render_weight=0.0,
                aperture_px=eo.aperture_px,
                aperture_norm=eo.aperture_norm,
                aperture_span_norm=eo.aperture_span_norm,
                lid_edge_confidence=eo.lid_edge_confidence,
                open_iris_confidence=eo.open_iris_confidence,
                external_occlusion_fraction=occ_frac,
                modified_pixels=0,
                mean_abs_diff_u8=0.0,
                max_abs_diff_u8=0,
                reason_codes=(REASON_PASSTHROUGH_OCCLUDED,),
            )
            continue

        alpha = (render_weight * ap_eval.alpha * hit_cov * occ_vis).astype(np.float32)
        alpha = np.where(ap_eval.inside_mask, np.clip(alpha, 0.0, 1.0), 0.0)
        write_mask = alpha > 1e-4

        if not np.any(write_mask):
            eye_diags[side] = EyeRenderDiagnostic(
                side=side,
                status=REASON_PASSTHROUGH_NO_GLOBE_HIT,
                applied=False,
                render_weight=render_weight,
                aperture_px=eo.aperture_px,
                aperture_norm=eo.aperture_norm,
                aperture_span_norm=eo.aperture_span_norm,
                lid_edge_confidence=eo.lid_edge_confidence,
                open_iris_confidence=eo.open_iris_confidence,
                external_occlusion_fraction=occ_frac,
                modified_pixels=0,
                mean_abs_diff_u8=0.0,
                max_abs_diff_u8=0,
                reason_codes=(REASON_PASSTHROUGH_NO_GLOBE_HIT,),
            )
            continue

        comp_lin = alpha[..., None] * rendered_lin + (1.0 - alpha[..., None]) * src_roi_lin
        comp_diff_lin = (
            alpha[..., None] * diffuse_lin + (1.0 - alpha[..., None]) * src_roi_lin
        )
        comp_u8 = linear_to_uint8_srgb(comp_lin)
        comp_diff_u8 = linear_to_uint8_srgb(comp_diff_lin)

        roi_out = out_u8[y0:y1, x0:x1]
        roi_out[write_mask] = comp_u8[write_mask]
        union_eye_mask[y0:y1, x0:x1] |= write_mask

        diff_roi = np.abs(
            roi_out[write_mask].astype(np.int16) - src_roi_u8[write_mask].astype(np.int16)
        )
        glint_boost = (
            comp_u8[write_mask].astype(np.int16) - comp_diff_u8[write_mask].astype(np.int16)
        )
        glint_max_boost = int(max(0, int(np.max(glint_boost)))) if glint_boost.size else 0
        eye_status = (
            STATUS_APPLIED if render_weight >= 0.99 else STATUS_ATTENUATED_NEAR_CLOSED
        )
        inside_ap_px = max(1, int(np.sum(ap_eval.inside_mask)))
        ap_glint_w = _smoothstep_scalar(eo.aperture_norm, 0.17, 0.27) * (
            (1.0 - closure_factor) ** 2
        )
        eye_diags[side] = EyeRenderDiagnostic(
            side=side,
            status=eye_status,
            applied=True,
            render_weight=render_weight,
            aperture_px=eo.aperture_px,
            aperture_norm=eo.aperture_norm,
            aperture_span_norm=eo.aperture_span_norm,
            lid_edge_confidence=eo.lid_edge_confidence,
            open_iris_confidence=eo.open_iris_confidence,
            external_occlusion_fraction=occ_frac,
            modified_pixels=int(np.sum(write_mask)),
            mean_abs_diff_u8=float(np.mean(diff_roi)),
            max_abs_diff_u8=int(np.max(diff_roi)),
            reason_codes=(eye_status,),
            temporal_repair_weight=render_weight,
            glint_weight=float(ap_glint_w if cfg.enable_catchlights else 0.0),
            glint_max_boost_u8=glint_max_boost,
            residual_area_fraction=float(np.sum(write_mask)) / float(inside_ap_px),
        )

    if cfg.enable_photometric_adaptation and new_ratios:
        mean_ratio = np.mean(np.stack(new_ratios, axis=0), axis=0)
        if not p_state.initialized:
            p_state.gain_rgb = mean_ratio.copy()
            p_state.initialized = True
        else:
            a = float(cfg.photometric_ema_alpha)
            p_state.gain_rgb = np.clip(
                a * mean_ratio + (1.0 - a) * p_state.gain_rgb,
                cfg.photometric_gain_min,
                cfg.photometric_gain_max,
            )

    abs_diff_all = np.abs(out_u8.astype(np.int16) - rgb_u8.astype(np.int16))
    outside_mask = ~union_eye_mask
    if np.any(outside_mask):
        out_diff_px = np.max(abs_diff_all[outside_mask], axis=-1)
        outside_changed = int(np.sum(out_diff_px > 0))
        outside_max = int(np.max(out_diff_px))
    else:
        outside_changed = 0
        outside_max = 0

    if np.any(union_eye_mask):
        in_diff = abs_diff_all[union_eye_mask]
        inside_changed = int(np.sum(np.max(in_diff, axis=-1) > 0))
        inside_mean = float(np.mean(in_diff))
        inside_max = int(np.max(in_diff))
    else:
        inside_changed = 0
        inside_mean = 0.0
        inside_max = 0

    applied_any = any(d.applied for d in eye_diags.values())
    if applied_any:
        statuses = {d.status for d in eye_diags.values() if d.applied}
        frame_status = (
            STATUS_APPLIED if STATUS_APPLIED in statuses else STATUS_ATTENUATED_NEAR_CLOSED
        )
    else:
        statuses = [d.status for d in eye_diags.values()]
        frame_status = (
            statuses[0] if len(set(statuses)) == 1 else REASON_PASSTHROUGH_MIXED
        )

    frame_reasons: list[str] = []
    for side in EYE_SIDES:
        for rc in eye_diags[side].reason_codes:
            if rc not in frame_reasons:
                frame_reasons.append(rc)

    exact_passthrough = (
        (not applied_any) and (inside_changed == 0) and (outside_changed == 0)
    )
    return FrameRenderResult(
        rgb_u8=out_u8,
        eye_mask=union_eye_mask,
        applied=applied_any,
        status=frame_status,
        eyes=eye_diags,
        outside_eye_changed_pixels=outside_changed,
        outside_eye_max_abs_diff=outside_max,
        inside_eye_changed_pixels=inside_changed,
        inside_eye_mean_abs_diff=inside_mean,
        inside_eye_max_abs_diff=inside_max,
        exact_passthrough_pre_encode=exact_passthrough,
        reason_codes=tuple(frame_reasons),
        frame_defect_score=0.0,
        temporal_repair_weight=max(eye_diags[s].temporal_repair_weight for s in EYE_SIDES),
    )
