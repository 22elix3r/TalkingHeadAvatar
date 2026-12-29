"""Physically-based linear-light 3D binocular eyeball renderer with strict outside-eye invariance."""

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


@dataclass
class PhotometricAdaptationState:
    """Smooth bounded linear-RGB exposure/white-balance state anchored to visible sclera."""

    gain_rgb: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float64))
    initialized: bool = False


@dataclass(frozen=True)
class EyeRenderDiagnostic:
    """Per-eye rendering status, confidence, occlusion, and pixel delta metrics."""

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
        }


@dataclass(frozen=True)
class FrameRenderResult:
    """Rendered RGB frame plus strict pre-encode outside-eye invariance metrics."""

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


def _compute_occlusion_visibility(
    src_roi_lin: np.ndarray,
    ap_eval: ApertureEvaluation,
    eye_model: EyeSurfaceModel,
    config: CorrectionConfig,
) -> tuple[np.ndarray, float]:
    """Compute per-pixel visibility mask (1 = visible eye surface, 0 = genuine occluder).

    Respects:
      1. Out-of-gamut foreign occluders (e.g. hair strands, hands, bright/colored objects,
         glasses rims) whose linear RGB falls well outside the calibrated eye surface +
         specular highlight envelope.
      2. Thin boundary-adjacent lid skin / eyelash overhang immediately next to the lid rim.

    Specifically designed NOT to reject smeared irises inside the open aperture (smeared
    irises stay within the calibrated sclera/iris/shadow color envelope).
    """
    inside = ap_eval.inside_mask & (ap_eval.alpha > 0.01)
    vis = np.ones(ap_eval.alpha.shape, dtype=np.float32)
    if not config.enable_occlusion_protection or not np.any(inside):
        return vis, 0.0

    # Eye gamut envelope: covers dark pupil/shadow up to bright neutral sclera + catchlights
    # An external occluder with strongly foreign chroma (e.g., saturated color object,
    # non-eye dark band, or bright non-white occluder) exceeds the chroma/value bounds.
    gamut_min = np.maximum(0.0, eye_model.eye_gamut_min_linear - config.occlusion_gamut_margin)
    gamut_max = np.minimum(1.0, eye_model.eye_gamut_max_linear + config.occlusion_gamut_margin)
    # Allow crisp neutral specular highlights (near achromatic high-luminance pixels)
    max_c = np.max(src_roi_lin, axis=-1)
    min_c = np.min(src_roi_lin, axis=-1)
    sat = (max_c - min_c) / np.maximum(max_c, 1e-3)
    is_neutral_specular = (max_c > gamut_max.mean()) & (sat < 0.25)

    below = np.maximum(0.0, gamut_min[None, None, :] - src_roi_lin)
    above = np.maximum(0.0, src_roi_lin - gamut_max[None, None, :])
    out_dist = np.linalg.norm(below + above, axis=-1)
    out_dist = np.where(is_neutral_specular, 0.0, out_dist)

    # Also check chromatic deviation from the achromatic + iris-hue plane:
    # Real sclera is near-neutral; real iris has low-to-moderate saturation.
    # High saturation (> 0.58) with moderate/high brightness is a strong foreign-object cue.
    foreign_chroma = (sat > 0.58) & (max_c > 0.14)
    occluder_raw = inside & ((out_dist > 0.14) | foreign_chroma)

    # Remove isolated 1-pixel noise via morphological opening, then softly dilate 1 px
    if np.any(occluder_raw):
        occ_u8 = occluder_raw.astype(np.uint8)
        kernel = np.ones((2, 2), dtype=np.uint8)
        opened = cv2.morphologyEx(occ_u8, cv2.MORPH_OPEN, kernel)
        # Keep larger connected occluders or border-connected patches
        occ_mask = opened > 0
        if np.any(occ_mask):
            occ_soft = cv2.GaussianBlur(occ_mask.astype(np.float32), (3, 3), 0.75)
            vis *= np.clip(1.0 - 1.35 * occ_soft, 0.0, 1.0)
            occ_frac = float(np.sum(occ_mask & inside)) / max(1, int(np.sum(inside)))
        else:
            occ_frac = 0.0
    else:
        occ_frac = 0.0

    # Gentle boundary-only protection for dark upper eyelash fringe right on the upper lid rim
    luma = (
        0.2126 * src_roi_lin[..., 0]
        + 0.7152 * src_roi_lin[..., 1]
        + 0.0722 * src_roi_lin[..., 2]
    )
    near_upper = inside & (ap_eval.dist_upper_px < 1.6) & (luma < 0.035)
    if np.any(near_upper):
        vis = np.where(near_upper, vis * 0.35, vis)

    return vis.astype(np.float32), float(occ_frac)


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Ray-trace one 3D eyeball over its integer ROI with supersampling in linear RGB.

    Returns ``(rendered_roi_lin, hit_coverage, ap_eval, sclera_sample_ratio_or_None)``.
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
    accum_hit = np.zeros((h_roi, w_roi), dtype=np.float32)

    active_pix = ap_eval_pix.alpha > 0.0
    if not np.any(active_pix):
        return accum_rgb, accum_hit, ap_eval_pix, None

    ys_idx, xs_idx = np.nonzero(active_pix)
    base_u = xs_idx.astype(np.float64) + float(x0)
    base_v = ys_idx.astype(np.float64) + float(y0)
    gain_vec = (lighting.clip_photometric_gain_rgb * photometric_gain_rgb).astype(
        np.float32
    )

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
            lit_diffuse = albedo * (diff_sh * lid_sh)[:, None] * gain_vec[None, :]

            # 3. 3D corneal dome specular catchlights (camera-space fixed room lights)
            spec_total = np.zeros_like(lit_diffuse)
            if config.enable_catchlights and lighting.catchlights:
                n_cornea_eye = corneal_dome_normal_eye(
                    q_eye,
                    eye_model.iris_half_angle_rad,
                    eye_model.cornea_curvature_ratio,
                )
                n_cornea_cam = n_cornea_eye @ r_cam_from_eye.T
                v_cam = -rays[hit]
                ndotv = np.clip(np.einsum("ij,ij->i", n_cornea_cam, v_cam), 0.0, 1.0)
                # Normalized wet tear-film Fresnel: 1.0 at frontal incidence, rising toward grazing
                fresnel = (1.0 + 1.2 * np.power(1.0 - ndotv, 4.0)).astype(np.float32)
                # Upper lid overhang softly blocks overhead specular right near upper margin
                scale_ref = max(0.5, float(eye_obs.eye_width_px) / 40.0)
                lid_vis = np.clip(
                    (sub_ap.dist_upper_px - 0.5 * scale_ref) / (2.2 * scale_ref),
                    0.0,
                    1.0,
                ).astype(np.float32)
                for lobe in lighting.catchlights:
                    h_vec = lobe.direction_cam[None, :] + v_cam
                    h_vec /= np.maximum(
                        1e-8, np.linalg.norm(h_vec, axis=-1, keepdims=True)
                    )
                    ndoth = np.clip(
                        np.einsum("ij,ij->i", n_cornea_cam, h_vec), 0.0, 1.0
                    )
                    lobe_i = (
                        float(lobe.strength * config.catchlight_strength_scale)
                        * np.power(ndoth, float(lobe.shininess)).astype(np.float32)
                        * fresnel
                        * lid_vis
                    )
                    spec_total += (
                        lobe_i[:, None] * lobe.color_linear.astype(np.float32)[None, :]
                    )

            sample_lin = np.clip(lit_diffuse + spec_total, 0.0, 1.0)
            accum_rgb[sub_y, sub_x] += sample_lin * inv_ss2
            accum_hit[sub_y, sub_x] += inv_ss2

            # Collect sclera photometric anchors on the first subpixel pass
            if ox == sub_offsets[0] and oy == sub_offsets[0] and eye_obs.open_iris_confidence > 0.60:
                theta = np.arccos(np.clip(q_eye[:, 2], -1.0, 1.0))
                scl_m = (
                    (theta > eye_model.iris_half_angle_rad * 1.18)
                    & (sub_ap.dist_upper_px > 2.0)
                    & (sub_ap.alpha > 0.65)
                )
                if np.any(scl_m):
                    obs_scl = src_roi_lin[sub_y[scl_m], sub_x[scl_m]]
                    ren_scl = (albedo[scl_m] * (diff_sh[scl_m] * lid_sh[scl_m])[:, None] * lighting.clip_photometric_gain_rgb.astype(np.float32)[None, :])
                    # Exclude specular highlights from photometric gain measurement
                    luma_obs = 0.2126 * obs_scl[:, 0] + 0.7152 * obs_scl[:, 1] + 0.0722 * obs_scl[:, 2]
                    non_spec = luma_obs < float(np.percentile(luma_obs, 85))
                    if np.any(non_spec):
                        sclera_obs_acc.append(obs_scl[non_spec])
                        sclera_ren_acc.append(ren_scl[non_spec])

    # Normalize accumulated RGB by hit fraction for partial-hit edge pixels
    rendered = np.where(
        accum_hit[..., None] > 1e-4,
        accum_rgb / np.maximum(accum_hit[..., None], 1e-4),
        0.0,
    ).astype(np.float32)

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

    return rendered, accum_hit, ap_eval_pix, ratio_est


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
) -> FrameRenderResult:
    """Render 3D binocular appearance correction strictly inside visible lid apertures.

    Guarantees:
      - ``mode == "passive"`` or ``not correction_enabled`` or untrusted geometry returns
        an exact bit-for-bit copy of ``rgb_u8`` (fail closed).
      - Every pixel outside the trusted eye aperture masks is untouched bit-for-bit
        (``outside_eye_changed_pixels == 0`` verified pre-encode).
      - Closed lids and genuine occluders are respected without fabricating closed eyelids.
    """
    cfg = config or CorrectionConfig()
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
        )

    if cfg.mode == "passive":
        return _passthrough("passive_baseline")
    if not correction_enabled:
        return _passthrough("passthrough_control_disabled")
    if not obs.geometry_trusted or obs.head_pose is None:
        return _passthrough("passthrough_untrusted_geometry")

    pose = obs.head_pose
    out_u8 = rgb_u8.copy()
    union_eye_mask = np.zeros((h, w), dtype=bool)
    ang_map = binocular_eye_angles(gaze.yaw_deg, gaze.pitch_deg, gaze.vergence_deg)

    p_state = photometric_state if photometric_state is not None else PhotometricAdaptationState()
    eye_diags: dict[str, EyeRenderDiagnostic] = {}
    new_ratios: list[np.ndarray] = []

    for side in EYE_SIDES:
        eo = obs.eyes[side]
        em = calibration.eyes[side]

        # Explicit external per-eye occlusion flag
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
                status="passthrough_external_occluded",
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
            )
            continue

        if eo.lid_edge_confidence < cfg.min_lid_edge_confidence:
            eye_diags[side] = EyeRenderDiagnostic(
                side=side,
                status="passthrough_untrusted_lid",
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
            )
            continue

        # Closed / slit-closed eyelid gate: do not reconstruct closed eyelids
        if (
            eo.aperture_px < cfg.min_render_aperture_px
            or eo.aperture_norm < cfg.min_render_aperture_norm
        ):
            eye_diags[side] = EyeRenderDiagnostic(
                side=side,
                status="passthrough_closed",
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
                status="passthrough_empty_roi",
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
            )
            continue

        src_roi_u8 = rgb_u8[y0:y1, x0:x1]
        src_roi_lin = uint8_srgb_to_linear(src_roi_u8)

        eye_yaw, eye_pitch = ang_map[side]
        rendered_lin, hit_cov, ap_eval, ratio_est = _render_single_eye_roi(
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
            p_state.gain_rgb if cfg.enable_photometric_adaptation else np.ones(3, dtype=np.float64),
            closure_factor,
        )
        if ratio_est is not None:
            new_ratios.append(ratio_est)

        occ_vis, occ_frac = _compute_occlusion_visibility(
            src_roi_lin, ap_eval, em, cfg
        )
        if occ_frac > cfg.max_external_occlusion_fraction:
            eye_diags[side] = EyeRenderDiagnostic(
                side=side,
                status="passthrough_occluded",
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
            )
            continue

        # Final compositing alpha is strictly zero outside the eyelid spline polygon
        alpha = (
            render_weight * ap_eval.alpha * hit_cov * occ_vis
        ).astype(np.float32)
        alpha = np.where(ap_eval.inside_mask, np.clip(alpha, 0.0, 1.0), 0.0)
        write_mask = alpha > 1e-4

        if not np.any(write_mask):
            eye_diags[side] = EyeRenderDiagnostic(
                side=side,
                status="passthrough_no_globe_hit",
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
            )
            continue

        comp_lin = (
            alpha[..., None] * rendered_lin + (1.0 - alpha[..., None]) * src_roi_lin
        )
        comp_u8 = linear_to_uint8_srgb(comp_lin)

        # Write ONLY pixels inside write_mask; leave every other pixel untouched bit-for-bit
        roi_out = out_u8[y0:y1, x0:x1]
        roi_out[write_mask] = comp_u8[write_mask]
        union_eye_mask[y0:y1, x0:x1] |= write_mask

        diff_roi = np.abs(
            roi_out[write_mask].astype(np.int16) - src_roi_u8[write_mask].astype(np.int16)
        )
        eye_status = "applied" if render_weight >= 0.99 else "attenuated_near_closed"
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
        )

    # Update smooth photometric exposure state from clean high-confidence sclera anchors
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

    # Strict pre-encode outside-eye invariance check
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
        frame_status = "applied" if "applied" in statuses else "attenuated_near_closed"
    else:
        statuses = [d.status for d in eye_diags.values()]
        frame_status = statuses[0] if len(set(statuses)) == 1 else "passthrough_mixed"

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
    )
