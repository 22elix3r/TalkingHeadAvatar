"""Neutral master-720.png and high-confidence open-eye 3D binocular calibration."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares

from .contracts import (
    ANATOMICAL_CORNEA_CURVATURE_RATIO,
    ANATOMICAL_EYEBALL_DEPTH_BEHIND_CANTHUS_MID_M,
    ANATOMICAL_EYEBALL_RADIUS_M,
    ANATOMICAL_IRIS_HALF_ANGLE_RAD,
    ANATOMICAL_OUTER_CANTHUS_SPAN_M,
    CHARACTER_ID,
    CHARACTER_REVISION,
    DEFAULT_CHARACTER_MANIFEST_PATH,
    DEFAULT_NEUTRAL_PORTRAIT_PATH,
    EXPECTED_NEUTRAL_PORTRAIT_SHA256,
    EYE_SIDES,
    RIGID_ANCHOR_CANONICAL_XYZ,
    RIGID_ANCHOR_INDICES,
    SCHEMA_VERSION,
    AssetVerificationError,
    BinocularCalibration,
    CalibrationError,
    CameraIntrinsics,
    CorrectionConfig,
    EyeSurfaceModel,
    FrameObservation,
    LightLobe,
    LightingCalibration,
    sha256_file,
)
from .geometry import (
    ApertureEvaluation,
    EyelidApertureSpline,
    angles_from_gaze_direction_head,
    binocular_eye_angles,
    corneal_dome_normal_eye,
    gaze_direction_head,
    listing_rotation_from_gaze,
    pixel_rays_cam,
    project_points_cam,
    ray_sphere_intersect,
    uint8_srgb_to_linear,
)
from .tracking import FaceTracker, observe_frame


@dataclass(frozen=True)
class OpenCalibrationFrame:
    """High-confidence open-eye clip frame retained for multi-frame joint calibration."""

    frame_index: int
    rgb_u8: np.ndarray
    observation: FrameObservation
    quality_score: float


def verify_and_load_neutral_portrait(
    portrait_path: Path = DEFAULT_NEUTRAL_PORTRAIT_PATH,
    *,
    manifest_path: Path = DEFAULT_CHARACTER_MANIFEST_PATH,
    verify_hash: bool = True,
    expected_sha256: str | None = None,
) -> tuple[np.ndarray, str]:
    """Load the approved neutral portrait (RGB uint8) and verify its SHA-256."""
    path = Path(portrait_path)
    if not path.is_file():
        raise AssetVerificationError(f"Neutral portrait not found: {path}")
    digest = sha256_file(path)

    if verify_hash:
        target_sha = expected_sha256
        if target_sha is None:
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                target_sha = manifest["character_pack"]["assets"]["source_portrait"][
                    "sha256"
                ]
            else:
                target_sha = EXPECTED_NEUTRAL_PORTRAIT_SHA256
        if digest != target_sha:
            raise AssetVerificationError(
                f"Neutral portrait SHA-256 mismatch for {path}: "
                f"expected {target_sha}, got {digest}"
            )

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise AssetVerificationError(f"Failed to decode neutral portrait image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, digest


def compute_diffuse_shading(
    normals_cam: np.ndarray,
    lighting: LightingCalibration,
) -> np.ndarray:
    """Lambertian + hemisphere ambient shading on curved eyeball surface in camera space."""
    ndotl = np.maximum(
        0.0, np.einsum("...i,i->...", normals_cam, lighting.diffuse_direction_cam)
    )
    return (lighting.ambient_weight + lighting.diffuse_weight * ndotl).astype(np.float32)


def compute_lid_shadow(
    ap_eval: ApertureEvaluation,
    lighting: LightingCalibration,
    *,
    eye_width_px: float | None = None,
    closure_factor: float = 0.0,
    shadow_scale: float = 1.0,
) -> np.ndarray:
    """Physically motivated upper-lid overhang shadow and canthal corner ambient occlusion.

    Scales decay distance with ``eye_width_px`` when provided so 720p calibration
    and 512p rendering maintain exact anatomical scale invariance.
    """
    dist_up = np.maximum(0.0, ap_eval.dist_upper_px.astype(np.float32))
    scale_ref = (
        max(0.5, float(eye_width_px) / 40.0)
        if eye_width_px is not None
        else 1.0
    )
    decay = max(1.0, float(lighting.upper_lid_shadow_decay_px) * scale_ref)
    eff_upper = float(
        np.clip(
            lighting.upper_lid_shadow_strength
            * float(shadow_scale)
            * (1.0 + 0.45 * float(np.clip(closure_factor, 0.0, 1.0))),
            0.0,
            0.72,
        )
    )
    corner_dist = np.minimum(ap_eval.s_norm, 1.0 - ap_eval.s_norm).astype(np.float32)
    corner_ao = float(lighting.corner_ao_strength * shadow_scale) * np.exp(
        -corner_dist / 0.12
    )
    shadow = 1.0 - eff_upper * np.exp(-dist_up / decay) - corner_ao
    return np.clip(shadow, 0.28, 1.0).astype(np.float32)


def sample_polar_albedo(
    albedo_polar: np.ndarray,
    max_theta_rad: float,
    q_eye: np.ndarray,
) -> np.ndarray:
    """Bilinearly sample canonical spherical polar albedo ``(n_theta, n_phi, 3)`` on the 3D sphere."""
    n_theta, n_phi, _ = albedo_polar.shape
    qz = np.clip(q_eye[..., 2], -1.0, 1.0)
    theta = np.arccos(qz)
    phi = np.arctan2(q_eye[..., 1], q_eye[..., 0])

    ft = np.clip(theta / max(1e-6, float(max_theta_rad)), 0.0, 1.0) * (n_theta - 1)
    fp = ((phi + math.pi) / (2.0 * math.pi)) * n_phi

    t0 = np.floor(ft).astype(np.int32)
    t1 = np.minimum(t0 + 1, n_theta - 1)
    wt = (ft - t0).astype(np.float32)[..., None]

    p0 = np.floor(fp).astype(np.int32) % n_phi
    p1 = (p0 + 1) % n_phi
    wp = (fp - np.floor(fp)).astype(np.float32)[..., None]

    c00 = albedo_polar[t0, p0]
    c01 = albedo_polar[t0, p1]
    c10 = albedo_polar[t1, p0]
    c11 = albedo_polar[t1, p1]

    c0 = c00 * (1.0 - wp) + c01 * wp
    c1 = c10 * (1.0 - wp) + c11 * wp
    return (c0 * (1.0 - wt) + c1 * wt).astype(np.float32)


def build_character_rigid_template(
    neutral_obs: FrameObservation,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Refine canonical rigid skull template along neutral camera rays to match this character.

    Preserves the anatomically symmetric 3D depth relief of the skull/orbital anchors
    while matching the approved character's exact 2D canthus and nasal proportions.
    """
    if not neutral_obs.geometry_trusted or neutral_obs.head_pose is None or neutral_obs.landmarks_2d is None:
        raise CalibrationError(
            f"Neutral portrait failed geometry trust: {neutral_obs.trust_failure_reasons}"
        )
    pose = neutral_obs.head_pose
    lms = neutral_obs.landmarks_2d
    canon = RIGID_ANCHOR_CANONICAL_XYZ.copy()
    pts_cam_canon = pose.head_to_cam(canon)

    char_template = np.zeros_like(canon)
    for idx, lm_id in enumerate(RIGID_ANCHOR_INDICES):
        u, v = float(lms[lm_id, 0]), float(lms[lm_id, 1])
        z_c = float(pts_cam_canon[idx, 2])
        p_cam = np.array(
            [
                (u - intrinsics.cx_px) * z_c / intrinsics.focal_px,
                (v - intrinsics.cy_px) * z_c / intrinsics.focal_px,
                z_c,
            ],
            dtype=np.float64,
        )
        p_head = pose.cam_to_head(p_cam)
        # Blend 85% character ray-aligned XY with canonical depth relief for stability
        char_template[idx] = np.array(
            [
                0.85 * p_head[0] + 0.15 * canon[idx, 0],
                0.85 * p_head[1] + 0.15 * canon[idx, 1],
                canon[idx, 2],
            ],
            dtype=np.float64,
        )
    return char_template


def _initial_eyeball_geometry(
    rigid_template_3d: np.ndarray,
    neutral_obs: FrameObservation,
    intrinsics: CameraIntrinsics,
) -> tuple[dict[str, np.ndarray], float, float]:
    """Initialize bilateral 3D eyeball centers, eyeball radius, and iris angular half-angle."""
    # Canthi in rigid_template_3d are indices 0 (outer L), 1 (inner L), 2 (inner R), 3 (outer R)
    outer_l = rigid_template_3d[0]
    inner_l = rigid_template_3d[1]
    inner_r = rigid_template_3d[2]
    outer_r = rigid_template_3d[3]

    span_m = float(np.linalg.norm(outer_r - outer_l))
    scale = span_m / ANATOMICAL_OUTER_CANTHUS_SPAN_M
    eyeball_radius_m = float(
        np.clip(ANATOMICAL_EYEBALL_RADIUS_M * scale, 0.0105, 0.0138)
    )
    depth_behind = ANATOMICAL_EYEBALL_DEPTH_BEHIND_CANTHUS_MID_M * scale

    mid_l = 0.5 * (outer_l + inner_l)
    mid_r = 0.5 * (outer_r + inner_r)
    centers = {
        "image_left": np.array(
            [mid_l[0], mid_l[1], mid_l[2] - depth_behind], dtype=np.float64
        ),
        "image_right": np.array(
            [mid_r[0], mid_r[1], mid_r[2] - depth_behind], dtype=np.float64
        ),
    }

    # Estimate iris angular half-angle from neutral portrait iris radii
    assert neutral_obs.head_pose is not None
    pose = neutral_obs.head_pose
    theta_ests = []
    for side in EYE_SIDES:
        c_cam = pose.head_to_cam(centers[side])
        z_iris = max(0.15, float(c_cam[2] - eyeball_radius_m * 0.90))
        r_iris_m = neutral_obs.eyes[side].iris_radius_px * z_iris / intrinsics.focal_px
        ratio = float(np.clip(r_iris_m / eyeball_radius_m, 0.36, 0.58))
        theta_ests.append(math.asin(ratio))
    iris_half_angle = float(
        np.clip(
            0.5 * float(np.mean(theta_ests)) + 0.5 * ANATOMICAL_IRIS_HALF_ANGLE_RAD,
            0.40,
            0.60,
        )
    )
    return centers, eyeball_radius_m, iris_half_angle


def select_open_calibration_frames(
    candidates: Sequence[tuple[int, np.ndarray, FrameObservation]],
    config: CorrectionConfig,
    *,
    all_observations: Sequence[FrameObservation] | None = None,
) -> list[OpenCalibrationFrame]:
    """Filter and temporally stratify the cleanest high-confidence open-eye frames from a clip."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda x: x[0])

    # Build aperture map from the full observation timeline when available so frames
    # immediately adjacent to a blink drop are rejected even if dropped frames were skipped.
    ap_by_frame: dict[int, float] = {}
    if all_observations is not None:
        for o in all_observations:
            if o.eyes:
                ap_by_frame[o.frame_index] = 0.5 * (
                    o.eyes["image_left"].aperture_norm
                    + o.eyes["image_right"].aperture_norm
                )
    for f_idx, _, obs in ordered:
        if obs.eyes and f_idx not in ap_by_frame:
            ap_by_frame[f_idx] = 0.5 * (
                obs.eyes["image_left"].aperture_norm
                + obs.eyes["image_right"].aperture_norm
            )

    scored: list[OpenCalibrationFrame] = []
    # Precompute iris normalized horizontal/vertical offset timeline when full sequence exists
    iris_rel_by_frame: dict[int, tuple[float, float]] = {}
    if all_observations is not None:
        for o in all_observations:
            if o.geometry_trusted and o.eyes:
                rels = []
                for side in EYE_SIDES:
                    eo = o.eyes[side]
                    mid_c = 0.5 * (eo.canthus_left_xy + eo.canthus_right_xy)
                    w_e = max(1.0, eo.eye_width_px)
                    rels.append(
                        (
                            float((eo.iris_center_xy[0] - mid_c[0]) / w_e),
                            float((eo.iris_center_xy[1] - mid_c[1]) / w_e),
                        )
                    )
                iris_rel_by_frame[o.frame_index] = (
                    0.5 * (rels[0][0] + rels[1][0]),
                    0.5 * (rels[0][1] + rels[1][1]),
                )

    raw_candidates: list[tuple[int, np.ndarray, FrameObservation, float, float]] = []
    for frame_idx, rgb, obs in ordered:
        if not obs.geometry_trusted or obs.head_pose is None:
            continue
        el = obs.eyes["image_left"]
        er = obs.eyes["image_right"]
        min_ap = min(el.aperture_norm, er.aperture_norm)
        min_iris_conf = min(el.open_iris_confidence, er.open_iris_confidence)
        min_aspect = min(el.iris_aspect_ratio, er.iris_aspect_ratio)
        if (
            min_ap < config.min_calibration_aperture_norm
            or min_iris_conf < config.min_calibration_iris_confidence
            or min_aspect < 0.68
        ):
            continue
        # Reject frames adjacent to sharp aperture drop (blink onset / smear!)
        cur_ap = ap_by_frame.get(frame_idx, min_ap)
        local_vel = 0.0
        if (frame_idx - 1) in ap_by_frame:
            local_vel = max(local_vel, abs(cur_ap - ap_by_frame[frame_idx - 1]))
        if (frame_idx + 1) in ap_by_frame:
            local_vel = max(local_vel, abs(ap_by_frame[frame_idx + 1] - cur_ap))
        if local_vel > config.smear_aperture_drop_vel_threshold:
            continue

        # In a full sequence, also reject a frame 2 frames before a sharp closure drop
        # if its iris position jumped abruptly relative to the previous frame (pre-blink smear
        # like b_77_512 frame 252).
        if (
            all_observations is not None
            and (frame_idx + 1) in ap_by_frame
            and (frame_idx + 2) in ap_by_frame
        ):
            next_drop = ap_by_frame[frame_idx + 1] - ap_by_frame[frame_idx + 2]
            if next_drop > config.smear_aperture_drop_vel_threshold:
                cur_rel = iris_rel_by_frame.get(frame_idx)
                prev_rel = iris_rel_by_frame.get(frame_idx - 1)
                if cur_rel is not None and prev_rel is not None:
                    rel_jump = math.hypot(
                        cur_rel[0] - prev_rel[0], cur_rel[1] - prev_rel[1]
                    )
                    if rel_jump > 0.045:
                        continue

        # Measure interior iris gradient sharpness to avoid smeared open-eye calibration frames
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(gx, gy)
        h_img, w_img = gray.shape
        sharp_vals = []
        for side in EYE_SIDES:
            eo = obs.eyes[side]
            rad = max(2.0, float(eo.iris_radius_px) * 1.25)
            x0 = max(0, int(math.floor(eo.iris_center_xy[0] - rad)))
            y0 = max(0, int(math.floor(eo.iris_center_xy[1] - rad)))
            x1 = min(w_img, int(math.ceil(eo.iris_center_xy[0] + rad)) + 1)
            y1 = min(h_img, int(math.ceil(eo.iris_center_xy[1] + rad)) + 1)
            if x1 > x0 and y1 > y0:
                sharp_vals.append(float(np.percentile(gmag[y0:y1, x0:x1], 80)))
        iris_sharp = float(np.mean(sharp_vals)) if sharp_vals else 0.0

        reproj_penalty = 1.0 / (1.0 + obs.head_pose.canthus_reproj_error_px)
        score = float(min_iris_conf * min_aspect * min_ap * reproj_penalty)
        raw_candidates.append((frame_idx, rgb, obs, score, iris_sharp))

    if raw_candidates:
        med_sharp = float(np.median([c[4] for c in raw_candidates]))
        for frame_idx, rgb, obs, score, iris_sharp in raw_candidates:
            if len(raw_candidates) >= 4 and med_sharp > 1e-4 and iris_sharp < 0.72 * med_sharp:
                continue
            scored.append(
                OpenCalibrationFrame(
                    frame_index=frame_idx,
                    rgb_u8=rgb,
                    observation=obs,
                    quality_score=score * (0.5 + 0.5 * min(1.5, iris_sharp / max(1e-4, med_sharp))),
                )
            )

    if len(scored) <= config.max_calibration_frames:
        return scored

    # Stratified selection across time bins to cover head-pose & gaze variety
    scored_by_time = sorted(scored, key=lambda x: x.frame_index)
    bins = np.array_split(
        np.arange(len(scored_by_time)), config.max_calibration_frames
    )
    selected: list[OpenCalibrationFrame] = []
    for b in bins:
        if len(b) == 0:
            continue
        best = max((scored_by_time[int(i)] for i in b), key=lambda x: x.quality_score)
        selected.append(best)
    return selected


def _refine_joint_binocular_geometry(
    init_centers: dict[str, np.ndarray],
    init_radius_m: float,
    init_iris_half_angle: float,
    neutral_obs: FrameObservation,
    neutral_intrinsics: CameraIntrinsics,
    open_frames: Sequence[OpenCalibrationFrame],
    clip_intrinsics: CameraIntrinsics | None,
    config: CorrectionConfig,
) -> tuple[
    dict[str, np.ndarray],
    float,
    float,
    tuple[float, float],
    dict[str, float],
]:
    """Jointly optimize bilateral 3D eyeball centers, radius, iris angle, and per-frame gaze."""
    # Bundle neutral frame (index 0) + selected open clip frames
    obs_list: list[tuple[FrameObservation, CameraIntrinsics, float]] = [
        (neutral_obs, neutral_intrinsics, 2.5)  # strong anchor weight on approved neutral portrait
    ]
    if clip_intrinsics is not None:
        for cf in open_frames:
            obs_list.append((cf.observation, clip_intrinsics, 1.0))

    n_frames = len(obs_list)
    c_l0 = init_centers["image_left"].copy()
    c_r0 = init_centers["image_right"].copy()

    # Parameters:
    # [0] dx_sym (half-IPD delta), [1] dy_sym, [2] dz_sym,
    # [3] dx_asym, [4] dy_asym, [5] dz_asym,
    # [6] d_radius_m, [7] d_iris_angle_rad,
    # [8 + 2*k], [8 + 2*k + 1] = (yaw_deg_k, pitch_deg_k) for frame k
    n_geom = 8
    x0 = np.zeros(n_geom + 2 * n_frames, dtype=np.float64)
    lower = np.empty_like(x0)
    upper = np.empty_like(x0)

    lower[:8] = np.array(
        [-0.0040, -0.0040, -0.0045, -0.0015, -0.0015, -0.0015, -0.0015, -0.09],
        dtype=np.float64,
    )
    upper[:8] = np.array(
        [0.0040, 0.0040, 0.0045, 0.0015, 0.0015, 0.0015, 0.0015, 0.09],
        dtype=np.float64,
    )
    for k in range(n_frames):
        lower[n_geom + 2 * k] = -config.max_gaze_yaw_deg
        upper[n_geom + 2 * k] = config.max_gaze_yaw_deg
        lower[n_geom + 2 * k + 1] = -config.max_gaze_pitch_deg
        upper[n_geom + 2 * k + 1] = config.max_gaze_pitch_deg

    # Initialize per-frame gaze from initial sphere ray intersections
    for k, (obs, intr, _) in enumerate(obs_list):
        assert obs.head_pose is not None
        pose = obs.head_pose
        yaws = []
        pitches = []
        for side, c0 in (("image_left", c_l0), ("image_right", c_r0)):
            c_cam = pose.head_to_cam(c0)
            ray = pixel_rays_cam(
                np.array([obs.eyes[side].iris_center_xy[0]]),
                np.array([obs.eyes[side].iris_center_xy[1]]),
                intr.focal_px,
                intr.cx_px,
                intr.cy_px,
            )[0]
            hit, _, n_cam, _ = ray_sphere_intersect(ray[None, :], c_cam, init_radius_m)
            if bool(hit[0]):
                y_e, p_e = angles_from_gaze_direction_head(
                    pose.r_cam_from_head.T @ n_cam[0]
                )
                yaws.append(y_e)
                pitches.append(p_e)
        if yaws:
            x0[n_geom + 2 * k] = float(
                np.clip(
                    np.mean(yaws), -config.max_gaze_yaw_deg + 1.0, config.max_gaze_yaw_deg - 1.0
                )
            )
            x0[n_geom + 2 * k + 1] = float(
                np.clip(
                    np.mean(pitches),
                    -config.max_gaze_pitch_deg + 1.0,
                    config.max_gaze_pitch_deg - 1.0,
                )
            )

    def unpack_geom(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        cl = c_l0 + np.array([-p[0] + p[3], p[1] + p[4], p[2] + p[5]], dtype=np.float64)
        cr = c_r0 + np.array([p[0] + p[3], p[1] - p[4], p[2] - p[5]], dtype=np.float64)
        rad = float(np.clip(init_radius_m + p[6], 0.0102, 0.0140))
        th = float(np.clip(init_iris_half_angle + p[7], 0.38, 0.62))
        return cl, cr, rad, th

    def residuals(p: np.ndarray) -> np.ndarray:
        cl, cr, rad, th = unpack_geom(p)
        res: list[float] = []
        sin_th = math.sin(th)
        for k, (obs, intr, w_frame) in enumerate(obs_list):
            assert obs.head_pose is not None
            pose = obs.head_pose
            sw = math.sqrt(w_frame)
            ang = binocular_eye_angles(
                float(p[n_geom + 2 * k]),
                float(p[n_geom + 2 * k + 1]),
                config.default_vergence_deg,
            )
            for side, c_h in (("image_left", cl), ("image_right", cr)):
                c_cam = pose.head_to_cam(c_h)
                g_h = gaze_direction_head(*ang[side])
                g_cam = pose.r_cam_from_head @ g_h
                iris_pt_cam = c_cam + rad * g_cam
                proj = project_points_cam(
                    iris_pt_cam, intr.focal_px, intr.cx_px, intr.cy_px
                )
                err = (proj - obs.eyes[side].iris_center_xy) * sw
                res.extend([float(err[0]), float(err[1])])
                # Match projected iris radius (foreshortened mildly by cosine of view angle)
                pred_r_px = (
                    intr.focal_px
                    * (rad * sin_th)
                    / max(0.1, float(iris_pt_cam[2]))
                )
                res.append(0.65 * sw * (pred_r_px - obs.eyes[side].iris_radius_px))

        # Anatomical prior regularization (in pixel-equivalent units)
        reg_scales = np.array(
            [0.0020, 0.0020, 0.0020, 0.0007, 0.0007, 0.0007, 0.0008, 0.045],
            dtype=np.float64,
        )
        res.extend(((p[:8] / reg_scales) * 1.2).tolist())
        return np.array(res, dtype=np.float64)

    def center_reproj_rmse(p: np.ndarray) -> float:
        cl, cr, rad, _ = unpack_geom(p)
        sq = []
        for k, (obs, intr, _) in enumerate(obs_list):
            assert obs.head_pose is not None
            pose = obs.head_pose
            ang = binocular_eye_angles(
                float(p[n_geom + 2 * k]),
                float(p[n_geom + 2 * k + 1]),
                config.default_vergence_deg,
            )
            for side, c_h in (("image_left", cl), ("image_right", cr)):
                c_cam = pose.head_to_cam(c_h)
                g_h = gaze_direction_head(*ang[side])
                iris_pt_cam = c_cam + rad * (pose.r_cam_from_head @ g_h)
                proj = project_points_cam(
                    iris_pt_cam, intr.focal_px, intr.cx_px, intr.cy_px
                )
                sq.append(float(np.sum((proj - obs.eyes[side].iris_center_xy) ** 2)))
        return float(math.sqrt(float(np.mean(sq)))) if sq else 0.0

    pre_rmse = center_reproj_rmse(x0)
    opt = least_squares(
        residuals,
        x0,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=80,
    )
    sol = opt.x if np.isfinite(opt.x).all() else x0
    post_rmse = center_reproj_rmse(sol)
    cl_fin, cr_fin, rad_fin, th_fin = unpack_geom(sol)

    neutral_gaze = (float(sol[n_geom]), float(sol[n_geom + 1]))
    metrics = {
        "calibration_open_frames_used": int(len(open_frames)),
        "iris_reproj_rmse_before_px": float(pre_rmse),
        "iris_reproj_rmse_after_px": float(post_rmse),
        "calibrated_eyeball_radius_mm": float(rad_fin * 1000.0),
        "calibrated_iris_half_angle_deg": float(math.degrees(th_fin)),
        "calibrated_ipd_mm": float(np.linalg.norm(cr_fin - cl_fin) * 1000.0),
    }
    return (
        {"image_left": cl_fin, "image_right": cr_fin},
        rad_fin,
        th_fin,
        neutral_gaze,
        metrics,
    )


def _detect_catchlights_and_lighting(
    neutral_linear: np.ndarray,
    neutral_obs: FrameObservation,
    intrinsics: CameraIntrinsics,
    centers_head: dict[str, np.ndarray],
    radius_m: float,
    iris_half_angle_rad: float,
    neutral_gaze_deg: tuple[float, float],
    config: CorrectionConfig,
) -> tuple[LightingCalibration, dict[str, np.ndarray]]:
    """Estimate camera-space corneal catchlight lobes, diffuse key light, and catchlight masks."""
    assert neutral_obs.head_pose is not None
    pose = neutral_obs.head_pose
    h, w = neutral_linear.shape[:2]
    ang_map = binocular_eye_angles(
        neutral_gaze_deg[0], neutral_gaze_deg[1], config.default_vergence_deg
    )

    catchlight_dirs: list[np.ndarray] = []
    catchlight_colors: list[np.ndarray] = []
    catchlight_strengths: list[float] = []
    catchlight_widths: list[float] = []
    catchlight_masks_full: dict[str, np.ndarray] = {}

    # Track horizontal luminance slope across sclera to infer side daylight direction
    sclera_x_samples: list[float] = []
    sclera_luma_samples: list[float] = []

    for side in EYE_SIDES:
        eo = neutral_obs.eyes[side]
        spline = EyelidApertureSpline(eo.upper_lid_xy, eo.lower_lid_xy)
        x0, y0, x1, y1 = spline.bounding_box(w, h, pad_px=2)
        roi_mask = np.zeros((h, w), dtype=bool)
        if x1 <= x0 or y1 <= y0:
            catchlight_masks_full[side] = roi_mask
            continue

        uu, vv = np.meshgrid(
            np.arange(x0, x1, dtype=np.float64) + 0.5,
            np.arange(y0, y1, dtype=np.float64) + 0.5,
        )
        ap_eval = spline.evaluate_grid(uu, vv, inset_px=0.5, feather_px=0.8)
        inside = ap_eval.inside_mask & (ap_eval.alpha > 0.2)
        roi_lin = neutral_linear[y0:y1, x0:x1]
        luma = (
            0.2126 * roi_lin[..., 0]
            + 0.7152 * roi_lin[..., 1]
            + 0.0722 * roi_lin[..., 2]
        )

        # Ray-intersect eyeball sphere in ROI
        c_cam = pose.head_to_cam(centers_head[side])
        rays = pixel_rays_cam(uu, vv, intrinsics.focal_px, intrinsics.cx_px, intrinsics.cy_px)
        hit, _, n_sphere_cam, _ = ray_sphere_intersect(rays, c_cam, radius_m)
        r_eye = listing_rotation_from_gaze(gaze_direction_head(*ang_map[side]))
        q_eye = np.einsum("ij,...j->...i", r_eye.T @ pose.r_cam_from_head.T, n_sphere_cam)
        theta = np.arccos(np.clip(q_eye[..., 2], -1.0, 1.0))

        valid_eye = inside & hit
        if np.any(valid_eye):
            # Separate corneal/iris interior from bright sclera so the dark-iris/bright-sclera
            # limbal boundary is never mistaken for a specular catchlight.
            cornea_region = valid_eye & (theta < iris_half_angle_rad * 0.94)
            sclera_region = valid_eye & (theta > iris_half_angle_rad * 1.12)
            iris_med = (
                float(np.median(luma[cornea_region]))
                if np.any(cornea_region)
                else 0.10
            )
            sclera_med = (
                float(np.median(luma[sclera_region]))
                if np.any(sclera_region)
                else 0.50
            )

            ksize = max(3, int(round(eo.iris_radius_px * 0.65)) | 1)
            local_bg = cv2.GaussianBlur(luma, (ksize, ksize), 0.0)
            max_c = np.max(roi_lin, axis=-1)
            min_c = np.min(roi_lin, axis=-1)
            sat = (max_c - min_c) / np.maximum(max_c, 1e-4)

            # Corneal catchlights sit inside the limbus well above diffuse iris luminance,
            # or on the sclera clearly brighter than diffuse sclera.
            spec_cornea = (
                cornea_region
                & (luma > max(0.20, iris_med + 0.14))
                & ((luma - local_bg) > 0.05)
                & (sat < 0.45)
            )
            spec_sclera = (
                sclera_region
                & (luma > sclera_med + 0.18)
                & ((luma - local_bg) > 0.08)
                & (sat < 0.30)
            )
            spec_roi = spec_cornea | spec_sclera
            if np.any(spec_roi):
                # Dilate catchlight mask slightly by 1 px for clean albedo de-spotting
                spec_dilated = cv2.dilate(
                    spec_roi.astype(np.uint8),
                    np.ones((3, 3), dtype=np.uint8),
                    iterations=1,
                ).astype(bool)
                roi_mask[y0:y1, x0:x1] = spec_dilated

                # Weight heavily toward the brightest specular peak(s) for accurate reflection dir
                excess_l = np.where(
                    spec_roi,
                    np.maximum(0.0, luma - np.where(spec_cornea, iris_med, sclera_med)),
                    0.0,
                )
                weights = excess_l * excess_l
                w_total = float(np.sum(weights))
                if w_total > 1e-6:
                    n_cornea_eye = corneal_dome_normal_eye(
                        q_eye, iris_half_angle_rad, ANATOMICAL_CORNEA_CURVATURE_RATIO
                    )
                    n_cornea_cam = np.einsum(
                        "ij,...j->...i",
                        pose.r_cam_from_head @ r_eye,
                        n_cornea_eye,
                    )
                    n_mean = np.sum(n_cornea_cam * weights[..., None], axis=(0, 1)) / w_total
                    n_mean /= max(1e-8, float(np.linalg.norm(n_mean)))
                    v_mean = np.sum((-rays) * weights[..., None], axis=(0, 1)) / w_total
                    v_mean /= max(1e-8, float(np.linalg.norm(v_mean)))
                    l_spec = 2.0 * float(np.dot(n_mean, v_mean)) * n_mean - v_mean
                    l_spec /= max(1e-8, float(np.linalg.norm(l_spec)))
                    # Ensure light sits in front of face (-Z_c)
                    if l_spec[2] < -0.15:
                        catchlight_dirs.append(l_spec)
                        peak_rgb = np.percentile(roi_lin[spec_roi], 90, axis=0)
                        bg_mask = cornea_region & (~spec_dilated)
                        bg_rgb = (
                            np.median(roi_lin[bg_mask], axis=0)
                            if np.any(bg_mask)
                            else np.zeros(3)
                        )
                        spec_excess = np.clip(peak_rgb - bg_rgb, 0.03, 1.0)
                        peak_val = float(np.max(spec_excess))
                        catchlight_colors.append(spec_excess / max(1e-4, peak_val))
                        # Calibrate conservatively to observed source peak without artificial inflation
                        catchlight_strengths.append(float(np.clip(peak_val, 0.08, 0.58)))
                        area_px = float(np.sum(spec_roi))
                        catchlight_widths.append(area_px)

            # Collect clean sclera samples for side-light estimation
            sclera_mask = (
                valid_eye
                & (~roi_mask[y0:y1, x0:x1])
                & (theta > iris_half_angle_rad * 1.15)
                & (ap_eval.dist_upper_px > 2.0)
            )
            if np.any(sclera_mask):
                sclera_x_samples.extend(n_sphere_cam[sclera_mask, 0].tolist())
                sclera_luma_samples.extend(luma[sclera_mask].tolist())

        catchlight_masks_full[side] = roi_mask

    # Build primary catchlight lobe strictly from actually detected source reflections
    # (never invent synthetic secondary fill lobes or bright dots when absent).
    catchlights_detected = bool(catchlight_dirs)
    if catchlight_dirs:
        l_dir = np.mean(np.stack(catchlight_dirs, axis=0), axis=0)
        l_dir /= max(1e-8, float(np.linalg.norm(l_dir)))
        l_col = np.mean(np.stack(catchlight_colors, axis=0), axis=0)
        l_col = np.clip(l_col / max(1e-4, float(np.max(l_col))), 0.84, 1.0)
        strength = float(np.mean(catchlight_strengths))
        mean_area = float(np.mean(catchlight_widths))
        # Crisp, localized corneal reflection (higher shininess floor avoids glassy haze)
        shininess = float(np.clip(440.0 / max(1.0, math.sqrt(mean_area)), 180.0, 360.0))
        primary_lobe = LightLobe(
            direction_cam=l_dir,
            color_linear=l_col,
            shininess=shininess,
            strength=strength,
        )
        catchlights: tuple[LightLobe, ...] = (primary_lobe,)
        diff_x = float(l_dir[0])
    else:
        catchlights = ()
        diff_x = -0.34

    # Estimate diffuse key light direction from sclera horizontal gradient + catchlight direction
    if len(sclera_x_samples) >= 16:
        sx = np.asarray(sclera_x_samples, dtype=np.float64)
        sl = np.asarray(sclera_luma_samples, dtype=np.float64)
        if float(np.std(sx)) > 0.05:
            slope = float(np.cov(sx, sl)[0, 1] / (np.var(sx) + 1e-6))
            est_x = float(np.clip(slope * 1.4, -0.65, 0.65))
            diff_x = 0.5 * diff_x + 0.5 * est_x
    diffuse_dir = np.array([diff_x, -0.40, -0.84], dtype=np.float64)
    diffuse_dir /= max(1e-8, float(np.linalg.norm(diffuse_dir)))

    lighting = LightingCalibration(
        diffuse_direction_cam=diffuse_dir,
        ambient_weight=0.68,
        diffuse_weight=0.35,
        upper_lid_shadow_strength=0.34,
        upper_lid_shadow_decay_px=2.6,
        corner_ao_strength=0.14,
        catchlights=catchlights,
        clip_photometric_gain_rgb=np.ones(3, dtype=np.float64),
        catchlights_detected=catchlights_detected,
    )
    return lighting, catchlight_masks_full


def _complete_polar_albedo_radial(
    albedo_sum: np.ndarray,
    weight_sum: np.ndarray,
    iris_half_angle_rad: float,
    max_theta_rad: float,
    *,
    peer_ring_profile: np.ndarray | None = None,
    peer_ring_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Complete unobserved spherical polar cells cleanly using radial iris/sclera structure.

    Because human iris anatomy is radially concentric (pupil -> collarette -> radial stroma ->
    limbal ring -> sclera), filling lid-occluded or catchlight-masked polar cells along their
    exact radial ring ``theta`` preserves iris identity and limbal crispness without 2D smearing.
    """
    n_theta, n_phi, _ = albedo_sum.shape
    thetas = np.linspace(0.0, max_theta_rad, n_theta, dtype=np.float64)
    observed = weight_sum > 1e-4

    raw_albedo = np.zeros((n_theta, n_phi, 3), dtype=np.float32)
    raw_albedo[observed] = albedo_sum[observed] / weight_sum[observed, None]

    # Compute per-ring robust profile
    ring_profile = np.zeros((n_theta, 3), dtype=np.float32)
    ring_has_obs = np.zeros(n_theta, dtype=bool)
    for ti in range(n_theta):
        mask_t = observed[ti]
        if np.any(mask_t):
            ring_profile[ti] = np.median(raw_albedo[ti, mask_t], axis=0)
            ring_has_obs[ti] = True
        elif (
            peer_ring_profile is not None
            and peer_ring_weight is not None
            and peer_ring_weight[ti] > 1e-4
        ):
            ring_profile[ti] = peer_ring_profile[ti]
            ring_has_obs[ti] = True

    # Identify median sclera & iris colors from observed regions
    iris_band = (thetas > 0.25 * iris_half_angle_rad) & (thetas < 0.92 * iris_half_angle_rad)
    sclera_band = thetas > 1.15 * iris_half_angle_rad

    obs_iris = raw_albedo[iris_band][:, :, :][observed[iris_band]]
    obs_sclera = raw_albedo[sclera_band][:, :, :][observed[sclera_band]]
    iris_color = (
        np.median(obs_iris, axis=0).astype(np.float64)
        if obs_iris.size >= 3
        else np.array([0.08, 0.05, 0.03], dtype=np.float64)
    )
    sclera_color = (
        np.median(obs_sclera, axis=0).astype(np.float64)
        if obs_sclera.size >= 3
        else np.array([0.52, 0.49, 0.46], dtype=np.float64)
    )

    # Interpolate any completely unobserved radial rings
    valid_t_idx = np.flatnonzero(ring_has_obs)
    if valid_t_idx.size == 0:
        for ti in range(n_theta):
            ring_profile[ti] = (
                iris_color if thetas[ti] <= iris_half_angle_rad else sclera_color
            )
    else:
        for ti in range(n_theta):
            if ring_has_obs[ti]:
                continue
            if thetas[ti] > iris_half_angle_rad * 1.15:
                # Far sclera -> smoothly converge to sclera color
                nearest = int(valid_t_idx[np.argmin(np.abs(valid_t_idx - ti))])
                dist_frac = min(1.0, abs(ti - nearest) / max(4.0, 0.15 * n_theta))
                ring_profile[ti] = (
                    (1.0 - dist_frac) * ring_profile[nearest]
                    + dist_frac * sclera_color.astype(np.float32)
                )
            else:
                for ch in range(3):
                    ring_profile[ti, ch] = float(
                        np.interp(ti, valid_t_idx, ring_profile[valid_t_idx, ch])
                    )

    # Complete each radial ring azimuthally: blend nearest observed azimuths + ring profile
    completed = raw_albedo.copy()
    phi_idx = np.arange(n_phi, dtype=np.int32)
    for ti in range(n_theta):
        obs_phi = np.flatnonzero(observed[ti])
        if obs_phi.size == 0:
            completed[ti, :] = ring_profile[ti]
            continue
        if obs_phi.size == n_phi:
            continue
        # Periodic angular interpolation along phi
        ext_phi = np.concatenate([obs_phi - n_phi, obs_phi, obs_phi + n_phi])
        interp_ring = np.zeros((n_phi, 3), dtype=np.float32)
        for ch in range(3):
            vals = raw_albedo[ti, obs_phi, ch]
            ext_vals = np.concatenate([vals, vals, vals])
            interp_ring[:, ch] = np.interp(phi_idx, ext_phi, ext_vals)
        # Angular distance to nearest observed bin
        dist_bins = np.min(
            np.abs(phi_idx[:, None] - ext_phi[None, :]), axis=1
        ).astype(np.float32)
        # Close to observed boundary -> follow angular interp; deep in occluded top -> blend toward ring median
        ring_blend = np.clip((dist_bins - 2.0) / max(6.0, 0.18 * n_phi), 0.0, 0.70)[:, None]
        filled = (1.0 - ring_blend) * interp_ring + ring_blend * ring_profile[ti][None, :]
        missing = ~observed[ti]
        completed[ti, missing] = filled[missing]

    # Very light angular smoothing on unobserved regions to remove binning noise without blurring observed iris
    padded = np.concatenate([completed[:, -2:, :], completed, completed[:, :2, :]], axis=1)
    smooth = (
        0.15 * padded[:, :-4, :]
        + 0.20 * padded[:, 1:-3, :]
        + 0.30 * padded[:, 2:-2, :]
        + 0.20 * padded[:, 3:-1, :]
        + 0.15 * padded[:, 4:, :]
    )
    completed = np.where(observed[:, :, None], completed, smooth)
    completed = np.clip(completed, 0.0, 1.0).astype(np.float32)
    coverage = np.clip(weight_sum / np.maximum(1.0, np.percentile(weight_sum[observed], 75) if np.any(observed) else 1.0), 0.0, 1.0).astype(np.float32)
    return completed, coverage, sclera_color, iris_color


def _extract_polar_albedos(
    neutral_linear: np.ndarray,
    neutral_obs: FrameObservation,
    intrinsics: CameraIntrinsics,
    centers_head: dict[str, np.ndarray],
    radius_m: float,
    iris_half_angle_rad: float,
    neutral_gaze_deg: tuple[float, float],
    lighting: LightingCalibration,
    catchlight_masks: dict[str, np.ndarray],
    config: CorrectionConfig,
) -> dict[str, EyeSurfaceModel]:
    """Back-project neutral portrait visible eye pixels onto calibrated 3D eyeballs in polar space."""
    assert neutral_obs.head_pose is not None
    pose = neutral_obs.head_pose
    h, w = neutral_linear.shape[:2]
    n_theta = int(config.polar_n_theta)
    n_phi = int(config.polar_n_phi)
    max_theta_rad = math.radians(float(config.polar_max_theta_deg))
    ang_map = binocular_eye_angles(
        neutral_gaze_deg[0], neutral_gaze_deg[1], config.default_vergence_deg
    )

    albedo_sums: dict[str, np.ndarray] = {}
    weight_sums: dict[str, np.ndarray] = {}
    observed_gamut_samples: dict[str, list[np.ndarray]] = {}

    ss = 3  # 3x3 subpixel sampling during calibration for crisp polar bins
    sub_offsets = (np.arange(ss, dtype=np.float64) + 0.5) / ss

    for side in EYE_SIDES:
        eo = neutral_obs.eyes[side]
        spline = EyelidApertureSpline(eo.upper_lid_xy, eo.lower_lid_xy)
        x0, y0, x1, y1 = spline.bounding_box(w, h, pad_px=2)
        a_sum = np.zeros((n_theta, n_phi, 3), dtype=np.float64)
        w_sum = np.zeros((n_theta, n_phi), dtype=np.float64)
        gamut_list: list[np.ndarray] = []

        if x1 > x0 and y1 > y0:
            c_cam = pose.head_to_cam(centers_head[side])
            r_eye = listing_rotation_from_gaze(gaze_direction_head(*ang_map[side]))
            r_eye_from_cam = r_eye.T @ pose.r_cam_from_head.T

            # Bilinear interpolation over neutral_linear via cv2.remap or integer + subpixel grid
            ys_base = np.arange(y0, y1, dtype=np.float64)
            xs_base = np.arange(x0, x1, dtype=np.float64)
            roi_spec = catchlight_masks[side][y0:y1, x0:x1]

            for oy in sub_offsets:
                for ox in sub_offsets:
                    uu, vv = np.meshgrid(xs_base + ox, ys_base + oy)
                    # Stay cleanly inside neutral lid margin so lashes/skin don't leak into iris/sclera
                    ap_eval = spline.evaluate_grid(uu, vv, inset_px=0.9, feather_px=1.0)
                    valid = (ap_eval.alpha > 0.15) & (~roi_spec)
                    if not np.any(valid):
                        continue

                    rays = pixel_rays_cam(
                        uu[valid],
                        vv[valid],
                        intrinsics.focal_px,
                        intrinsics.cx_px,
                        intrinsics.cy_px,
                    )
                    hit, _, n_cam, _ = ray_sphere_intersect(rays, c_cam, radius_m)
                    if not np.any(hit):
                        continue

                    # Sample neutral image smoothly at subpixel coordinates
                    map_x = uu[valid][hit].astype(np.float32) - 0.5
                    map_y = vv[valid][hit].astype(np.float32) - 0.5
                    sampled_lin = cv2.remap(
                        neutral_linear,
                        map_x.reshape(-1, 1),
                        map_y.reshape(-1, 1),
                        interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    ).reshape(-1, 3)

                    # De-light using exact forward diffuse & lid shadow factors
                    diff_sh = compute_diffuse_shading(n_cam[hit], lighting)
                    sub_ap = ApertureEvaluation(
                        inside_mask=ap_eval.inside_mask[valid][hit],
                        alpha=ap_eval.alpha[valid][hit],
                        dist_upper_px=ap_eval.dist_upper_px[valid][hit],
                        dist_lower_px=ap_eval.dist_lower_px[valid][hit],
                        local_aperture_px=ap_eval.local_aperture_px[valid][hit],
                        s_norm=ap_eval.s_norm[valid][hit],
                    )
                    lid_sh = compute_lid_shadow(
                        sub_ap,
                        lighting,
                        eye_width_px=eo.eye_width_px,
                        closure_factor=0.0,
                    )
                    total_sh = np.maximum(0.32, diff_sh * lid_sh)
                    albedo_lin = np.clip(sampled_lin / total_sh[:, None], 0.0, 1.0)

                    q_eye = n_cam[hit] @ r_eye_from_cam.T
                    theta = np.arccos(np.clip(q_eye[:, 2], -1.0, 1.0))
                    phi = np.arctan2(q_eye[:, 1], q_eye[:, 0])
                    in_range = theta <= max_theta_rad
                    if not np.any(in_range):
                        continue

                    theta = theta[in_range]
                    phi = phi[in_range]
                    albedo_lin = albedo_lin[in_range]
                    w_sample = (
                        ap_eval.alpha[valid][hit][in_range].astype(np.float64)
                        * np.clip(total_sh[in_range].astype(np.float64), 0.35, 1.0)
                    )
                    gamut_list.append(sampled_lin[in_range])

                    ft = (theta / max_theta_rad) * (n_theta - 1)
                    fp = ((phi + math.pi) / (2.0 * math.pi)) * n_phi
                    t0 = np.floor(ft).astype(np.int32)
                    t1 = np.minimum(t0 + 1, n_theta - 1)
                    dt = ft - t0
                    p0 = np.floor(fp).astype(np.int32) % n_phi
                    p1 = (p0 + 1) % n_phi
                    dp = fp - np.floor(fp)

                    for ti_arr, wt_arr in ((t0, 1.0 - dt), (t1, dt)):
                        for pi_arr, wp_arr in ((p0, 1.0 - dp), (p1, dp)):
                            ww = w_sample * wt_arr * wp_arr
                            np.add.at(w_sum, (ti_arr, pi_arr), ww)
                            for ch in range(3):
                                np.add.at(
                                    a_sum[:, :, ch],
                                    (ti_arr, pi_arr),
                                    ww * albedo_lin[:, ch],
                                )

        albedo_sums[side] = a_sum
        weight_sums[side] = w_sum
        observed_gamut_samples[side] = gamut_list

    # First compute per-eye radial profiles so sparse rings on one eye can borrow from the other
    ring_profiles: dict[str, np.ndarray] = {}
    ring_weights: dict[str, np.ndarray] = {}
    for side in EYE_SIDES:
        obs_m = weight_sums[side] > 1e-4
        prof = np.zeros((n_theta, 3), dtype=np.float32)
        for ti in range(n_theta):
            if np.any(obs_m[ti]):
                vals = albedo_sums[side][ti, obs_m[ti]] / weight_sums[side][ti, obs_m[ti], None]
                prof[ti] = np.median(vals, axis=0)
        ring_profiles[side] = prof
        ring_weights[side] = np.sum(weight_sums[side], axis=1)

    eye_models: dict[str, EyeSurfaceModel] = {}
    for side in EYE_SIDES:
        peer = "image_right" if side == "image_left" else "image_left"
        completed, cov, sclera_col, iris_col = _complete_polar_albedo_radial(
            albedo_sums[side],
            weight_sums[side],
            iris_half_angle_rad,
            max_theta_rad,
            peer_ring_profile=ring_profiles[peer],
            peer_ring_weight=ring_weights[peer],
        )
        if observed_gamut_samples[side]:
            all_obs = np.concatenate(observed_gamut_samples[side], axis=0)
            g_min = np.percentile(all_obs, 2, axis=0).astype(np.float64)
            g_max = np.percentile(all_obs, 98, axis=0).astype(np.float64)
        else:
            g_min = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            g_max = np.maximum(sclera_col * 1.25, 0.6)

        y_e, p_e = ang_map[side]
        eye_models[side] = EyeSurfaceModel(
            side=side,
            center_head_m=centers_head[side].copy(),
            eyeball_radius_m=float(radius_m),
            iris_half_angle_rad=float(iris_half_angle_rad),
            cornea_curvature_ratio=ANATOMICAL_CORNEA_CURVATURE_RATIO,
            max_theta_rad=float(max_theta_rad),
            albedo_polar_linear=completed,
            coverage_polar=cov,
            sclera_color_linear=sclera_col,
            iris_color_linear=iris_col,
            eye_gamut_min_linear=g_min,
            eye_gamut_max_linear=g_max,
            neutral_gaze_yaw_deg=float(y_e),
            neutral_gaze_pitch_deg=float(p_e),
        )
    return eye_models


def _estimate_clip_photometric_gain(
    open_frames: Sequence[OpenCalibrationFrame],
    eye_models: dict[str, EyeSurfaceModel],
    lighting: LightingCalibration,
    clip_intrinsics: CameraIntrinsics | None,
) -> np.ndarray:
    """Anchor neutral-derived eye appearance to the clip's open-eye sclera white balance."""
    if not open_frames or clip_intrinsics is None:
        return np.ones(3, dtype=np.float64)

    obs_samples: list[np.ndarray] = []
    pred_samples: list[np.ndarray] = []
    for cf in open_frames:
        obs = cf.observation
        if not obs.geometry_trusted or obs.head_pose is None:
            continue
        pose = obs.head_pose
        lin = uint8_srgb_to_linear(cf.rgb_u8)
        h, w = lin.shape[:2]
        for side in EYE_SIDES:
            eo = obs.eyes[side]
            em = eye_models[side]
            spline = EyelidApertureSpline(eo.upper_lid_xy, eo.lower_lid_xy)
            x0, y0, x1, y1 = spline.bounding_box(w, h, pad_px=1)
            if x1 <= x0 or y1 <= y0:
                continue
            uu, vv = np.meshgrid(
                np.arange(x0, x1, dtype=np.float64) + 0.5,
                np.arange(y0, y1, dtype=np.float64) + 0.5,
            )
            ap_eval = spline.evaluate_grid(uu, vv, inset_px=1.0, feather_px=1.0)
            dist_iris = np.hypot(
                uu - eo.iris_center_xy[0], vv - eo.iris_center_xy[1]
            )
            sclera_m = (
                (ap_eval.alpha > 0.4)
                & (dist_iris > 1.20 * eo.iris_radius_px)
                & (ap_eval.dist_upper_px > 2.0)
            )
            if not np.any(sclera_m):
                continue
            c_cam = pose.head_to_cam(em.center_head_m)
            rays = pixel_rays_cam(
                uu[sclera_m],
                vv[sclera_m],
                clip_intrinsics.focal_px,
                clip_intrinsics.cx_px,
                clip_intrinsics.cy_px,
            )
            hit, _, n_cam, _ = ray_sphere_intersect(rays, c_cam, em.eyeball_radius_m)
            if not np.any(hit):
                continue
            obs_lin = lin[y0:y1, x0:x1][sclera_m][hit]
            luma = 0.2126 * obs_lin[:, 0] + 0.7152 * obs_lin[:, 1] + 0.0722 * obs_lin[:, 2]
            keep = luma < float(np.percentile(luma, 88))
            if not np.any(keep):
                continue
            diff_sh = compute_diffuse_shading(n_cam[hit][keep], lighting)
            sub_ap = ApertureEvaluation(
                inside_mask=ap_eval.inside_mask[sclera_m][hit][keep],
                alpha=ap_eval.alpha[sclera_m][hit][keep],
                dist_upper_px=ap_eval.dist_upper_px[sclera_m][hit][keep],
                dist_lower_px=ap_eval.dist_lower_px[sclera_m][hit][keep],
                local_aperture_px=ap_eval.local_aperture_px[sclera_m][hit][keep],
                s_norm=ap_eval.s_norm[sclera_m][hit][keep],
            )
            lid_sh = compute_lid_shadow(
                sub_ap, lighting, eye_width_px=eo.eye_width_px, closure_factor=0.0
            )
            pred_lin = (
                em.sclera_color_linear.astype(np.float32)[None, :]
                * (diff_sh * lid_sh)[:, None]
            )
            obs_samples.append(obs_lin[keep])
            pred_samples.append(pred_lin)

    if not obs_samples:
        return np.ones(3, dtype=np.float64)

    clip_med = np.median(np.concatenate(obs_samples, axis=0), axis=0).astype(np.float64)
    pred_med = np.median(np.concatenate(pred_samples, axis=0), axis=0).astype(np.float64)
    ratio = clip_med / np.maximum(0.04, pred_med)
    return np.clip(ratio, 0.78, 1.32)


def _estimate_clip_glint_profile(
    open_frames: Sequence[OpenCalibrationFrame],
    eye_models: dict[str, EyeSurfaceModel],
    clip_intrinsics: CameraIntrinsics | None,
) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    """Measure per-eye clean-frame corneal specular excess & max linear luminance in the clip.

    Anchors selective repair catchlight ceilings directly to the actual source clip's glints
    so shaded eyes or soft/matte clips never receive artificial bright white dots.
    """
    if not open_frames or clip_intrinsics is None:
        return None, None

    peak_excess_by_side: dict[str, list[float]] = {s: [] for s in EYE_SIDES}
    max_luma_by_side: dict[str, list[float]] = {s: [] for s in EYE_SIDES}

    for cf in open_frames:
        obs = cf.observation
        if not obs.geometry_trusted or obs.head_pose is None:
            continue
        lin = uint8_srgb_to_linear(cf.rgb_u8)
        h, w = lin.shape[:2]
        for side in EYE_SIDES:
            eo = obs.eyes[side]
            spline = EyelidApertureSpline(eo.upper_lid_xy, eo.lower_lid_xy)
            x0, y0, x1, y1 = spline.bounding_box(w, h, pad_px=1)
            if x1 <= x0 or y1 <= y0:
                continue
            uu, vv = np.meshgrid(
                np.arange(x0, x1, dtype=np.float64) + 0.5,
                np.arange(y0, y1, dtype=np.float64) + 0.5,
            )
            ap_eval = spline.evaluate_grid(uu, vv, inset_px=0.5, feather_px=0.8)
            dist_iris = np.hypot(
                uu - eo.iris_center_xy[0], vv - eo.iris_center_xy[1]
            )
            cornea_m = (
                ap_eval.inside_mask
                & (ap_eval.alpha > 0.25)
                & (dist_iris <= 0.92 * max(2.0, eo.iris_radius_px))
            )
            if int(np.sum(cornea_m)) < 6:
                continue
            roi_lin = lin[y0:y1, x0:x1]
            luma = (
                0.2126 * roi_lin[..., 0]
                + 0.7152 * roi_lin[..., 1]
                + 0.0722 * roi_lin[..., 2]
            )
            max_c = np.max(roi_lin, axis=-1)
            min_c = np.min(roi_lin, axis=-1)
            sat = (max_c - min_c) / np.maximum(max_c, 1e-4)
            ksize = max(3, int(round(eo.iris_radius_px * 0.65)) | 1)
            local_bg = cv2.GaussianBlur(luma, (ksize, ksize), 0.0)

            iris_med = float(np.median(luma[cornea_m]))
            hl_mask = (
                cornea_m
                & ((luma - iris_med) > 0.06)
                & ((luma - local_bg) > 0.03)
                & (sat < 0.48)
            )
            if np.any(hl_mask):
                excess = float(np.percentile(luma[hl_mask] - iris_med, 90))
                max_l = float(np.percentile(luma[hl_mask], 95))
            else:
                excess = 0.0
                max_l = float(np.percentile(luma[cornea_m], 95))
            peak_excess_by_side[side].append(float(np.clip(excess, 0.0, 0.65)))
            max_luma_by_side[side].append(float(np.clip(max_l, 0.02, 0.85)))

    if not any(peak_excess_by_side.values()):
        return None, None

    peak_out: dict[str, float] = {}
    max_out: dict[str, float] = {}
    for side in EYE_SIDES:
        if peak_excess_by_side[side]:
            peak_out[side] = float(np.median(peak_excess_by_side[side]))
            max_out[side] = float(np.median(max_luma_by_side[side]))
        else:
            peer = "image_right" if side == "image_left" else "image_left"
            peak_out[side] = (
                float(np.median(peak_excess_by_side[peer]))
                if peak_excess_by_side[peer]
                else 0.0
            )
            max_out[side] = (
                float(np.median(max_luma_by_side[peer]))
                if max_luma_by_side[peer]
                else float(np.mean(eye_models[side].sclera_color_linear))
            )
    return peak_out, max_out


def calibrate_binocular_model(
    neutral_rgb_u8: np.ndarray,
    tracker: FaceTracker,
    *,
    config: CorrectionConfig | None = None,
    open_clip_candidates: Sequence[tuple[int, np.ndarray, FrameObservation]] | None = None,
    all_clip_observations: Sequence[FrameObservation] | None = None,
    clip_intrinsics: CameraIntrinsics | None = None,
    neutral_portrait_path: str | None = None,
    neutral_portrait_sha256: str | None = None,
    character_id: str = CHARACTER_ID,
    character_revision: str = CHARACTER_REVISION,
) -> BinocularCalibration:
    """Calibrate camera-relative 3D eyeball geometry, canonical polar albedo, and lighting.

    Uses the approved neutral portrait (e.g. ``master-720.png``) as the primary appearance
    and skull-geometry anchor, optionally refined jointly with high-confidence open-eye
    frames from the target clip.
    """
    cfg = config or CorrectionConfig()
    cfg.validate()
    nh, nw = neutral_rgb_u8.shape[:2]
    neutral_intrinsics = CameraIntrinsics.from_image_size(
        nw, nh, focal_length_factor=cfg.focal_length_factor
    )

    # Pass 1: Detect neutral landmarks and build character-specific rigid skull template
    neutral_obs_raw = observe_frame(
        -1,
        neutral_rgb_u8,
        tracker,
        neutral_intrinsics,
        config=cfg,
    )
    if not neutral_obs_raw.geometry_trusted or neutral_obs_raw.head_pose is None:
        raise CalibrationError(
            f"Neutral portrait failed initial geometry trust: {neutral_obs_raw.trust_failure_reasons}"
        )
    for side in EYE_SIDES:
        eo = neutral_obs_raw.eyes[side]
        if eo.aperture_norm < 0.16 or eo.open_iris_confidence < 0.40:
            raise CalibrationError(
                f"Neutral portrait {side} is not sufficiently open/clear for calibration "
                f"(aperture_norm={eo.aperture_norm:.3f}, open_iris_confidence={eo.open_iris_confidence:.3f})"
            )

    rigid_template_3d = build_character_rigid_template(
        neutral_obs_raw, neutral_intrinsics
    )
    # Re-solve neutral pose against the character-specific rigid template
    neutral_obs = observe_frame(
        -1,
        neutral_rgb_u8,
        tracker,
        neutral_intrinsics,
        rigid_template_3d=rigid_template_3d,
        prev_pose=neutral_obs_raw.head_pose,
        config=cfg,
    )
    if not neutral_obs.geometry_trusted or neutral_obs.head_pose is None:
        raise CalibrationError(
            f"Neutral portrait failed character-template PnP: {neutral_obs.trust_failure_reasons}"
        )

    # Pass 2: Initialize and jointly optimize bilateral 3D eyeball geometry
    init_centers, init_radius_m, init_iris_angle = _initial_eyeball_geometry(
        rigid_template_3d, neutral_obs, neutral_intrinsics
    )

    selected_open: list[OpenCalibrationFrame] = []
    if open_clip_candidates:
        # Re-observe candidate frames with the character-specific rigid template so poses match
        reobserved: list[tuple[int, np.ndarray, FrameObservation]] = []
        for f_idx, rgb_c, obs_c in open_clip_candidates:
            ch, cw = rgb_c.shape[:2]
            c_intr = clip_intrinsics or CameraIntrinsics.from_image_size(
                cw, ch, focal_length_factor=cfg.focal_length_factor
            )
            if obs_c.landmarks_2d is not None:
                # Re-solve PnP against character template without re-running MediaPipe
                from .tracking import solve_rigid_skull_pnp

                pose_c = solve_rigid_skull_pnp(
                    obs_c.landmarks_2d,
                    c_intr,
                    rigid_template_3d=rigid_template_3d,
                    mp_transform_4x4=obs_c.mp_transform_4x4,
                    prev_pose=obs_c.head_pose,
                )
                if pose_c is not None:
                    obs_c = FrameObservation(
                        frame_index=obs_c.frame_index,
                        width=obs_c.width,
                        height=obs_c.height,
                        face_detected=obs_c.face_detected,
                        geometry_trusted=obs_c.geometry_trusted,
                        trust_failure_reasons=obs_c.trust_failure_reasons,
                        head_pose=pose_c,
                        eyes=obs_c.eyes,
                        landmarks_2d=obs_c.landmarks_2d,
                        mp_transform_4x4=obs_c.mp_transform_4x4,
                        outer_canthus_span_px=obs_c.outer_canthus_span_px,
                    )
            reobserved.append((f_idx, rgb_c, obs_c))
        selected_open = select_open_calibration_frames(
            reobserved, cfg, all_observations=all_clip_observations
        )

    eff_clip_intr = clip_intrinsics
    if eff_clip_intr is None and selected_open:
        ch, cw = selected_open[0].rgb_u8.shape[:2]
        eff_clip_intr = CameraIntrinsics.from_image_size(
            cw, ch, focal_length_factor=cfg.focal_length_factor
        )

    centers_head, radius_m, iris_half_angle, neutral_gaze, geom_metrics = (
        _refine_joint_binocular_geometry(
            init_centers,
            init_radius_m,
            init_iris_angle,
            neutral_obs,
            neutral_intrinsics,
            selected_open,
            eff_clip_intr,
            cfg,
        )
    )

    # Pass 3: Lighting & corneal catchlight calibration + polar albedo extraction
    neutral_linear = uint8_srgb_to_linear(neutral_rgb_u8)
    lighting, catchlight_masks = _detect_catchlights_and_lighting(
        neutral_linear,
        neutral_obs,
        neutral_intrinsics,
        centers_head,
        radius_m,
        iris_half_angle,
        neutral_gaze,
        cfg,
    )
    eye_models = _extract_polar_albedos(
        neutral_linear,
        neutral_obs,
        neutral_intrinsics,
        centers_head,
        radius_m,
        iris_half_angle,
        neutral_gaze,
        lighting,
        catchlight_masks,
        cfg,
    )

    # Pass 4: Photometric clip anchoring against open clip sclera + clip glint ceiling
    clip_gain = _estimate_clip_photometric_gain(
        selected_open, eye_models, lighting, eff_clip_intr
    )
    clip_glint_peak, clip_glint_max_luma = _estimate_clip_glint_profile(
        selected_open, eye_models, eff_clip_intr
    )
    lighting = LightingCalibration(
        diffuse_direction_cam=lighting.diffuse_direction_cam,
        ambient_weight=lighting.ambient_weight,
        diffuse_weight=lighting.diffuse_weight,
        upper_lid_shadow_strength=lighting.upper_lid_shadow_strength,
        upper_lid_shadow_decay_px=lighting.upper_lid_shadow_decay_px,
        corner_ao_strength=lighting.corner_ao_strength,
        catchlights=lighting.catchlights,
        clip_photometric_gain_rgb=clip_gain,
        catchlights_detected=lighting.catchlights_detected,
        clip_glint_peak_linear=clip_glint_peak,
        clip_glint_max_luma_linear=clip_glint_max_luma,
    )

    metrics: dict[str, Any] = {
        **geom_metrics,
        "neutral_image_shape_hw": [int(nh), int(nw)],
        "neutral_canthus_reproj_error_px": float(
            neutral_obs.head_pose.canthus_reproj_error_px
        ),
        "neutral_gaze_yaw_deg": float(neutral_gaze[0]),
        "neutral_gaze_pitch_deg": float(neutral_gaze[1]),
        "selected_open_frame_indices": [cf.frame_index for cf in selected_open],
        "clip_photometric_gain_rgb": [float(x) for x in clip_gain],
        "catchlight_lobes_detected": len(lighting.catchlights),
        "catchlights_detected": bool(lighting.catchlights_detected),
        "clip_glint_peak_linear": clip_glint_peak,
        "clip_glint_max_luma_linear": clip_glint_max_luma,
    }

    return BinocularCalibration(
        schema_version=SCHEMA_VERSION,
        character_id=character_id,
        character_revision=character_revision,
        focal_length_factor=float(cfg.focal_length_factor),
        neutral_portrait_path=neutral_portrait_path,
        neutral_portrait_sha256=neutral_portrait_sha256,
        landmarker_sha256=tracker.landmarker_sha256,
        rigid_template_3d=rigid_template_3d,
        eyes=eye_models,
        lighting=lighting,
        calibration_metrics=metrics,
    )
