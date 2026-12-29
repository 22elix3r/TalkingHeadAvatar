"""Joint binocular 3D gaze fitting, saccade-preserving blink stabilization, and external gaze control."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares

from .contracts import (
    EYE_SIDES,
    BinocularCalibration,
    CameraIntrinsics,
    ControlSchemaError,
    CorrectionConfig,
    FrameObservation,
    GazeControlFrame,
    GazeState,
)
from .geometry import (
    angles_from_gaze_direction_head,
    binocular_eye_angles,
    fixation_target_from_binocular_angles,
    gaze_angles_from_fixation_target,
    gaze_direction_head,
    pixel_rays_cam,
    project_points_cam,
    ray_sphere_intersect,
)


@dataclass(frozen=True)
class BinocularGazeFit:
    """Raw single-frame joint binocular 3D gaze fit from tracked MediaPipe canthi, pose, and irises."""

    frame_index: int
    valid: bool
    yaw_deg: float
    pitch_deg: float
    vergence_deg: float
    confidence: float
    disparity_deg: float
    reproj_error_px: float
    per_eye_raw_yaw_deg: dict[str, float]
    per_eye_raw_pitch_deg: dict[str, float]
    per_eye_confidence: dict[str, float]
    fixation_target_head_m: tuple[float, float, float] | None


def _monocular_ray_gaze(
    iris_xy: np.ndarray,
    center_cam: np.ndarray,
    radius_m: float,
    r_cam_from_head: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> tuple[bool, float, float]:
    """Back-project a 2D iris center onto the 3D eyeball sphere to obtain head-local gaze angles."""
    ray = pixel_rays_cam(
        np.array([iris_xy[0]]),
        np.array([iris_xy[1]]),
        intrinsics.focal_px,
        intrinsics.cx_px,
        intrinsics.cy_px,
    )[0]
    hit, _, normal_cam, _ = ray_sphere_intersect(ray[None, :], center_cam, radius_m)
    if not bool(hit[0]):
        # Closest point on sphere silhouette toward the ray
        proj_t = max(0.05, float(np.dot(ray, center_cam)))
        closest = ray * proj_t - center_cam
        n_len = float(np.linalg.norm(closest))
        if n_len < 1e-8:
            return False, 0.0, 0.0
        g_cam = closest / n_len
        # Ensure normal points forward toward camera (-Z_c)
        if g_cam[2] > 0.0:
            g_cam = np.array([g_cam[0], g_cam[1], -abs(g_cam[2])], dtype=np.float64)
            g_cam /= max(1e-8, float(np.linalg.norm(g_cam)))
        g_head = r_cam_from_head.T @ g_cam
        yaw, pitch = angles_from_gaze_direction_head(g_head)
        return False, yaw, pitch
    g_head = r_cam_from_head.T @ normal_cam[0]
    yaw, pitch = angles_from_gaze_direction_head(g_head)
    return True, yaw, pitch


def fit_joint_binocular_gaze(
    obs: FrameObservation,
    calibration: BinocularCalibration,
    intrinsics: CameraIntrinsics,
    config: CorrectionConfig | None = None,
) -> BinocularGazeFit:
    """Fit conjugate ``(yaw, pitch)`` and inward ``vergence`` jointly across both 3D eyeballs."""
    cfg = config or CorrectionConfig()
    if not obs.geometry_trusted or obs.head_pose is None:
        return BinocularGazeFit(
            frame_index=obs.frame_index,
            valid=False,
            yaw_deg=0.0,
            pitch_deg=0.0,
            vergence_deg=cfg.default_vergence_deg,
            confidence=0.0,
            disparity_deg=0.0,
            reproj_error_px=0.0,
            per_eye_raw_yaw_deg={},
            per_eye_raw_pitch_deg={},
            per_eye_confidence={},
            fixation_target_head_m=None,
        )

    pose = obs.head_pose
    centers_cam: dict[str, np.ndarray] = {}
    radii_m: dict[str, float] = {}
    raw_yaws: dict[str, float] = {}
    raw_pitches: dict[str, float] = {}
    eye_weights: dict[str, float] = {}
    hit_flags: dict[str, bool] = {}

    for side in EYE_SIDES:
        em = calibration.eyes[side]
        eo = obs.eyes[side]
        c_cam = pose.head_to_cam(em.center_head_m)
        centers_cam[side] = c_cam
        radii_m[side] = em.eyeball_radius_m

        # Check projected iris scale against calibrated 3D angular iris radius
        expected_iris_px = (
            intrinsics.focal_px
            * (em.eyeball_radius_m * math.sin(em.iris_half_angle_rad))
            / max(0.1, float(c_cam[2] - em.eyeball_radius_m))
        )
        scale_err = abs(eo.iris_radius_px - expected_iris_px) / max(1.5, expected_iris_px)
        scale_consistency = float(np.exp(-0.5 * (scale_err / 0.35) ** 2))

        hit, yaw_e, pitch_e = _monocular_ray_gaze(
            eo.iris_center_xy,
            c_cam,
            em.eyeball_radius_m,
            pose.r_cam_from_head,
            intrinsics,
        )
        hit_flags[side] = hit
        raw_yaws[side] = float(np.clip(yaw_e, -cfg.max_gaze_yaw_deg, cfg.max_gaze_yaw_deg))
        raw_pitches[side] = float(
            np.clip(pitch_e, -cfg.max_gaze_pitch_deg, cfg.max_gaze_pitch_deg)
        )
        hit_factor = 1.0 if hit else 0.25
        eye_weights[side] = float(
            np.clip(eo.open_iris_confidence * scale_consistency * hit_factor, 0.0, 1.0)
        )

    w_l = eye_weights["image_left"]
    w_r = eye_weights["image_right"]
    w_sum = w_l + w_r
    if w_sum < 1e-4:
        return BinocularGazeFit(
            frame_index=obs.frame_index,
            valid=False,
            yaw_deg=0.0,
            pitch_deg=0.0,
            vergence_deg=cfg.default_vergence_deg,
            confidence=0.0,
            disparity_deg=0.0,
            reproj_error_px=0.0,
            per_eye_raw_yaw_deg=raw_yaws,
            per_eye_raw_pitch_deg=raw_pitches,
            per_eye_confidence=eye_weights,
            fixation_target_head_m=None,
        )

    # Initial weighted estimate
    v_init = float(
        np.clip(
            raw_yaws["image_left"] - raw_yaws["image_right"]
            if (w_l > 0.2 and w_r > 0.2)
            else cfg.default_vergence_deg,
            cfg.min_vergence_deg,
            cfg.max_vergence_deg,
        )
    )
    yaw_init = (
        w_l * (raw_yaws["image_left"] - 0.5 * v_init)
        + w_r * (raw_yaws["image_right"] + 0.5 * v_init)
    ) / w_sum
    pitch_init = (
        w_l * raw_pitches["image_left"] + w_r * raw_pitches["image_right"]
    ) / w_sum

    # Joint 2D reprojection optimization over (yaw_deg, pitch_deg, vergence_deg)
    # with gentle vergence prior when one eye has low confidence.
    w_prior_v = 0.35 + 1.2 * (1.0 - min(w_l, w_r))

    def residuals(x: np.ndarray) -> np.ndarray:
        yaw_d, pitch_d, verg_d = float(x[0]), float(x[1]), float(x[2])
        ang_map = binocular_eye_angles(yaw_d, pitch_d, verg_d)
        res = []
        for side in EYE_SIDES:
            sw = math.sqrt(max(1e-4, eye_weights[side]))
            y_e, p_e = ang_map[side]
            g_h = gaze_direction_head(y_e, p_e)
            iris_pt_cam = centers_cam[side] + radii_m[side] * (
                pose.r_cam_from_head @ g_h
            )
            proj_xy = project_points_cam(
                iris_pt_cam, intrinsics.focal_px, intrinsics.cx_px, intrinsics.cy_px
            )
            diff = (proj_xy - obs.eyes[side].iris_center_xy) * sw
            res.extend([float(diff[0]), float(diff[1])])
        res.append(w_prior_v * (verg_d - cfg.default_vergence_deg) * 0.25)
        return np.array(res, dtype=np.float64)

    lower = np.array(
        [-cfg.max_gaze_yaw_deg, -cfg.max_gaze_pitch_deg, cfg.min_vergence_deg],
        dtype=np.float64,
    )
    upper = np.array(
        [cfg.max_gaze_yaw_deg, cfg.max_gaze_pitch_deg, cfg.max_vergence_deg],
        dtype=np.float64,
    )
    x0 = np.clip(
        np.array([yaw_init, pitch_init, v_init], dtype=np.float64),
        lower + 1e-6,
        upper - 1e-6,
    )
    opt = least_squares(residuals, x0, bounds=(lower, upper), max_nfev=35)
    yaw_sol, pitch_sol, verg_sol = (
        (float(opt.x[0]), float(opt.x[1]), float(opt.x[2]))
        if np.isfinite(opt.x).all()
        else (float(x0[0]), float(x0[1]), float(x0[2]))
    )

    # Compute final binocular 2D iris reprojection error and inter-eye disparity
    ang_sol = binocular_eye_angles(yaw_sol, pitch_sol, verg_sol)
    reproj_errs = []
    for side in EYE_SIDES:
        y_e, p_e = ang_sol[side]
        g_h = gaze_direction_head(y_e, p_e)
        iris_pt_cam = centers_cam[side] + radii_m[side] * (pose.r_cam_from_head @ g_h)
        proj_xy = project_points_cam(
            iris_pt_cam, intrinsics.focal_px, intrinsics.cx_px, intrinsics.cy_px
        )
        reproj_errs.append(float(np.linalg.norm(proj_xy - obs.eyes[side].iris_center_xy)))
    weighted_reproj = (
        w_l * reproj_errs[0] + w_r * reproj_errs[1]
    ) / w_sum

    # Vertical and excess horizontal binocular disparity
    v_disp = abs(raw_pitches["image_left"] - raw_pitches["image_right"])
    raw_verg = raw_yaws["image_left"] - raw_yaws["image_right"]
    h_disp = max(0.0, cfg.min_vergence_deg - raw_verg, raw_verg - cfg.max_vergence_deg)
    disparity_deg = float(math.hypot(v_disp, h_disp))

    # Joint confidence rewards binocular agreement and small 2D reprojection error
    base_conf = 0.5 * (w_l + w_r) if (w_l > 0.15 and w_r > 0.15) else 0.75 * max(w_l, w_r)
    disp_factor = (
        float(np.exp(-0.5 * (disparity_deg / 8.0) ** 2))
        if (w_l > 0.25 and w_r > 0.25)
        else 0.85
    )
    reproj_factor = float(
        np.exp(-0.5 * (weighted_reproj / max(2.0, 0.04 * obs.outer_canthus_span_px)) ** 2)
    )
    joint_conf = float(np.clip(base_conf * disp_factor * reproj_factor, 0.0, 1.0))

    target_head = fixation_target_from_binocular_angles(
        yaw_sol,
        pitch_sol,
        verg_sol,
        calibration.eyes["image_left"].center_head_m,
        calibration.eyes["image_right"].center_head_m,
    )

    return BinocularGazeFit(
        frame_index=obs.frame_index,
        valid=True,
        yaw_deg=yaw_sol,
        pitch_deg=pitch_sol,
        vergence_deg=verg_sol,
        confidence=joint_conf,
        disparity_deg=disparity_deg,
        reproj_error_px=float(weighted_reproj),
        per_eye_raw_yaw_deg=raw_yaws,
        per_eye_raw_pitch_deg=raw_pitches,
        per_eye_confidence=eye_weights,
        fixation_target_head_m=target_head,
    )


def _mean_aperture_norm(obs: FrameObservation) -> float:
    if not obs.eyes:
        return 0.0
    return 0.5 * (
        obs.eyes["image_left"].aperture_norm + obs.eyes["image_right"].aperture_norm
    )


def stabilize_gaze_sequence(
    fits: Sequence[BinocularGazeFit],
    observations: Sequence[FrameObservation],
    calibration: BinocularCalibration,
    config: CorrectionConfig | None = None,
) -> list[GazeState]:
    """Confidence-weighted, saccade-preserving, blink-bridging gaze stabilization in head space.

    Key behaviors:
      - Rejects pre-blink smear frames (rapid aperture closure onset or low iris confidence)
        so smeared irises near blinks do not pull or jitter the 3D eyeball.
      - Preserves genuine open-eye saccades without temporal smearing (corroborated jumps
        above ``saccade_threshold_deg`` reset the filter immediately).
      - Bridges blinks/occlusions cleanly: in offline mode (``causal=False``), holds
        pre-blink fixation during visible closing frames, transitions smoothly across the
        minimum-aperture closed apex if gaze shifted during the blink, and avoids sliding
        through a partially open smear.
    """
    cfg = config or CorrectionConfig()
    n = len(fits)
    if n == 0:
        return []
    if len(observations) != n:
        raise ValueError("fits and observations must have identical length.")

    c_l = calibration.eyes["image_left"].center_head_m
    c_r = calibration.eyes["image_right"].center_head_m
    neutral_yaw = 0.5 * (
        calibration.eyes["image_left"].neutral_gaze_yaw_deg
        + calibration.eyes["image_right"].neutral_gaze_yaw_deg
    )
    neutral_pitch = 0.5 * (
        calibration.eyes["image_left"].neutral_gaze_pitch_deg
        + calibration.eyes["image_right"].neutral_gaze_pitch_deg
    )

    apertures = np.array([_mean_aperture_norm(o) for o in observations], dtype=np.float64)
    # Detect rapid lid-closure onset (pre-blink smear risk like b_77_512 frames 252-253)
    ap_drop_vel = np.zeros(n, dtype=np.float64)
    if n >= 2:
        # Backward drop: aperture shrank sharply since t-1
        ap_drop_vel[1:] = np.maximum(0.0, apertures[:-1] - apertures[1:])
        if not cfg.causal:
            # Forward drop: aperture is about to collapse on t+1 (pre-blink onset)
            fwd_drop = np.maximum(0.0, apertures[:-1] - apertures[1:])
            ap_drop_vel[:-1] = np.maximum(ap_drop_vel[:-1], 0.85 * fwd_drop)

    trusted = np.zeros(n, dtype=bool)
    eff_conf = np.zeros(n, dtype=np.float64)
    for i, (fit, obs) in enumerate(zip(fits, observations, strict=True)):
        if not (obs.geometry_trusted and fit.valid):
            continue
        # Penalize rapid closure onset (pre-blink / blink entry smear)
        closure_penalty = 1.0
        if ap_drop_vel[i] > cfg.smear_aperture_drop_vel_threshold:
            excess = (ap_drop_vel[i] - cfg.smear_aperture_drop_vel_threshold) / max(
                0.02, cfg.smear_aperture_drop_vel_threshold
            )
            closure_penalty = float(np.exp(-1.4 * excess))
        c_val = float(fit.confidence * closure_penalty)
        eff_conf[i] = c_val
        if c_val >= cfg.min_gaze_trust_confidence:
            trusted[i] = True

    # Reject isolated 1-frame open-eye spikes and uncorroborated jumps immediately
    # entering an untrusted/blink interval (e.g., pre-blink smear drift like b_77_512 frame 252).
    if not cfg.causal and n >= 3:
        for i in range(1, n - 1):
            if trusted[i] and trusted[i - 1] and trusted[i + 1]:
                d_prev = math.hypot(
                    fits[i].yaw_deg - fits[i - 1].yaw_deg,
                    fits[i].pitch_deg - fits[i - 1].pitch_deg,
                )
                d_next = math.hypot(
                    fits[i].yaw_deg - fits[i + 1].yaw_deg,
                    fits[i].pitch_deg - fits[i + 1].pitch_deg,
                )
                d_neighbors = math.hypot(
                    fits[i + 1].yaw_deg - fits[i - 1].yaw_deg,
                    fits[i + 1].pitch_deg - fits[i - 1].pitch_deg,
                )
                if (
                    d_prev > cfg.saccade_threshold_deg
                    and d_next > cfg.saccade_threshold_deg
                    and d_neighbors < 0.5 * min(d_prev, d_next)
                ):
                    trusted[i] = False
                    eff_conf[i] *= 0.25

        # Walk backward so a 1-2 frame pre-blink uncorroborated drift chain right before
        # a blink/untrusted span (e.g. frame 252 -> 253 -> 254 -> 255) bridges from the
        # last stable open fixation instead of locking onto the pre-blink smear jump.
        for i in range(n - 2, 0, -1):
            if trusted[i] and trusted[i - 1] and (not trusted[i + 1]):
                d_prev = math.hypot(
                    fits[i].yaw_deg - fits[i - 1].yaw_deg,
                    fits[i].pitch_deg - fits[i - 1].pitch_deg,
                )
                if d_prev >= cfg.saccade_threshold_deg:
                    next_corroborates = (
                        fits[i + 1].valid
                        and fits[i + 1].disparity_deg < 3.0
                        and math.hypot(
                            fits[i + 1].yaw_deg - fits[i].yaw_deg,
                            fits[i + 1].pitch_deg - fits[i].pitch_deg,
                        )
                        < 0.5 * cfg.saccade_threshold_deg
                    )
                    if not next_corroborates:
                        trusted[i] = False
                        eff_conf[i] *= 0.25

    # Pass 1: Smooth strictly over trusted frames with saccade-preserving reset
    smooth_yaw = np.full(n, neutral_yaw, dtype=np.float64)
    smooth_pitch = np.full(n, neutral_pitch, dtype=np.float64)
    smooth_verg = np.full(n, cfg.default_vergence_deg, dtype=np.float64)
    sources = ["neutral_fallback"] * n

    last_t: int | None = None
    for i in range(n):
        if not trusted[i]:
            continue
        f = fits[i]
        if last_t is None:
            smooth_yaw[i] = f.yaw_deg
            smooth_pitch[i] = f.pitch_deg
            smooth_verg[i] = f.vergence_deg
        else:
            jump = math.hypot(
                f.yaw_deg - smooth_yaw[last_t], f.pitch_deg - smooth_pitch[last_t]
            )
            gap_len = i - last_t
            if jump >= cfg.saccade_threshold_deg or gap_len > 2:
                # Preserve saccade or fresh post-blink fixation immediately
                smooth_yaw[i] = f.yaw_deg
                smooth_pitch[i] = f.pitch_deg
                smooth_verg[i] = f.vergence_deg
            else:
                alpha = float(np.clip(cfg.gaze_ema_alpha * eff_conf[i], 0.15, 0.90))
                smooth_yaw[i] = alpha * f.yaw_deg + (1.0 - alpha) * smooth_yaw[last_t]
                smooth_pitch[i] = (
                    alpha * f.pitch_deg + (1.0 - alpha) * smooth_pitch[last_t]
                )
                smooth_verg[i] = (
                    alpha * f.vergence_deg + (1.0 - alpha) * smooth_verg[last_t]
                )
        sources[i] = "analytic_fit"
        last_t = i

    # Pass 2: Bridge untrusted / blink / smear intervals
    trusted_indices = np.flatnonzero(trusted)
    if trusted_indices.size == 0:
        # No trusted gaze frames at all -> stay at calibrated neutral
        return [
            GazeState(
                yaw_deg=float(neutral_yaw),
                pitch_deg=float(neutral_pitch),
                vergence_deg=float(cfg.default_vergence_deg),
                confidence=0.0,
                source="neutral_fallback",
                fixation_target_head_m=fixation_target_from_binocular_angles(
                    neutral_yaw, neutral_pitch, cfg.default_vergence_deg, c_l, c_r
                ),
                disparity_deg=fits[i].disparity_deg,
                reproj_error_px=fits[i].reproj_error_px,
            )
            for i in range(n)
        ]

    if cfg.causal:
        # Strictly causal: hold last trusted gaze forward; before first trusted frame, neutral
        cur_y, cur_p, cur_v = neutral_yaw, neutral_pitch, cfg.default_vergence_deg
        has_seen = False
        for i in range(n):
            if trusted[i]:
                cur_y, cur_p, cur_v = smooth_yaw[i], smooth_pitch[i], smooth_verg[i]
                has_seen = True
            else:
                smooth_yaw[i], smooth_pitch[i], smooth_verg[i] = cur_y, cur_p, cur_v
                sources[i] = "analytic_bridged" if has_seen else "neutral_fallback"
    else:
        # Leading untrusted prefix: hold first trusted gaze
        first_t = int(trusted_indices[0])
        for i in range(0, first_t):
            smooth_yaw[i] = smooth_yaw[first_t]
            smooth_pitch[i] = smooth_pitch[first_t]
            smooth_verg[i] = smooth_verg[first_t]
            sources[i] = "analytic_bridged"

        # Trailing untrusted suffix: hold last trusted gaze
        last_trusted = int(trusted_indices[-1])
        for i in range(last_trusted + 1, n):
            smooth_yaw[i] = smooth_yaw[last_trusted]
            smooth_pitch[i] = smooth_pitch[last_trusted]
            smooth_verg[i] = smooth_verg[last_trusted]
            sources[i] = "analytic_bridged"

        # Interior gaps between consecutive trusted frames [t0, t1]
        for idx_k in range(len(trusted_indices) - 1):
            t0 = int(trusted_indices[idx_k])
            t1 = int(trusted_indices[idx_k + 1])
            if t1 - t0 <= 1:
                continue
            gap_slice = apertures[t0 + 1 : t1]
            min_ap = float(np.min(gap_slice))
            apex_rel = int(np.argmin(gap_slice))
            apex_idx = t0 + 1 + apex_rel
            is_blink_gap = min_ap < cfg.full_render_aperture_norm

            if is_blink_gap:
                # Hold pre-blink gaze through closing phase (including pre-blink smear
                # frames like 252-253!), switch at the closed apex, hold post-blink gaze
                # as lids reopen.
                for i in range(t0 + 1, t1):
                    if i < apex_idx:
                        w = 0.0
                    elif i == apex_idx:
                        w = 0.5
                    else:
                        w = 1.0
                    smooth_yaw[i] = (1.0 - w) * smooth_yaw[t0] + w * smooth_yaw[t1]
                    smooth_pitch[i] = (1.0 - w) * smooth_pitch[t0] + w * smooth_pitch[t1]
                    smooth_verg[i] = (1.0 - w) * smooth_verg[t0] + w * smooth_verg[t1]
                    sources[i] = "analytic_bridged"
            else:
                # Open-eye brief tracking glitch/smear -> smooth cubic Hermite bridge
                span = float(t1 - t0)
                for i in range(t0 + 1, t1):
                    u = (i - t0) / span
                    w = u * u * (3.0 - 2.0 * u)
                    smooth_yaw[i] = (1.0 - w) * smooth_yaw[t0] + w * smooth_yaw[t1]
                    smooth_pitch[i] = (1.0 - w) * smooth_pitch[t0] + w * smooth_pitch[t1]
                    smooth_verg[i] = (1.0 - w) * smooth_verg[t0] + w * smooth_verg[t1]
                    sources[i] = "analytic_bridged"

    results: list[GazeState] = []
    for i in range(n):
        y = float(np.clip(smooth_yaw[i], -cfg.max_gaze_yaw_deg, cfg.max_gaze_yaw_deg))
        p = float(np.clip(smooth_pitch[i], -cfg.max_gaze_pitch_deg, cfg.max_gaze_pitch_deg))
        v = float(np.clip(smooth_verg[i], cfg.min_vergence_deg, cfg.max_vergence_deg))
        # Bridged frames retain moderate positive state confidence from their anchors
        conf = float(eff_conf[i]) if trusted[i] else (0.5 if sources[i] == "analytic_bridged" else 0.0)
        results.append(
            GazeState(
                yaw_deg=y,
                pitch_deg=p,
                vergence_deg=v,
                confidence=conf,
                source=sources[i],
                fixation_target_head_m=fixation_target_from_binocular_angles(
                    y, p, v, c_l, c_r
                ),
                disparity_deg=fits[i].disparity_deg,
                reproj_error_px=fits[i].reproj_error_px,
            )
        )
    return results


def load_gaze_track(path: Path) -> dict[int, GazeControlFrame]:
    """Load an external per-frame gaze and confidence track from JSON or JSONL.

    Supported formats:
      - JSONL: one ``GazeControlFrame`` JSON object per non-empty line.
      - JSON object: ``{"schema_version": 1, "frames": [ ... ]}``
      - JSON list: ``[ {...}, ... ]``
    """
    p = Path(path)
    if not p.is_file():
        raise ControlSchemaError(f"Gaze control track not found: {p}")
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return {}

    records: list[Mapping[str, Any]]
    if p.suffix.lower() == ".jsonl":
        records = [
            json.loads(line) for line in text.splitlines() if line.strip()
        ]
    else:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            records = parsed
        elif isinstance(parsed, dict) and "frames" in parsed:
            if not isinstance(parsed["frames"], list):
                raise ControlSchemaError("'frames' field must be a list.")
            records = parsed["frames"]
        else:
            raise ControlSchemaError(
                "JSON gaze track must be a list or an object with a 'frames' list."
            )

    out: dict[int, GazeControlFrame] = {}
    for rec in records:
        if not isinstance(rec, Mapping):
            raise ControlSchemaError("Each gaze track entry must be a JSON object.")
        frame = GazeControlFrame.from_dict(rec)
        if frame.frame_index in out:
            raise ControlSchemaError(
                f"Duplicate frame_index {frame.frame_index} in gaze track {p}"
            )
        out[frame.frame_index] = frame
    return out


def resolve_frame_gaze(
    obs: FrameObservation,
    analytic_gaze: GazeState,
    external_control: GazeControlFrame | None,
    calibration: BinocularCalibration,
    config: CorrectionConfig | None = None,
) -> tuple[GazeState, bool]:
    """Resolve the active 3D binocular gaze state and whether rendering is enabled for this frame.

    Returns ``(resolved_gaze_state, correction_enabled)``.
    """
    cfg = config or CorrectionConfig()
    if cfg.mode == "passive":
        return analytic_gaze, False
    if cfg.mode == "analytic":
        return analytic_gaze, True
    if external_control is None:
        return analytic_gaze, True

    external_control.validate()
    if not external_control.enable_correction:
        return analytic_gaze, False

    c_l = calibration.eyes["image_left"].center_head_m
    c_r = calibration.eyes["image_right"].center_head_m

    # Extract explicit target angles from either 3D fixation target or angular command
    ext_yaw: float | None = None
    ext_pitch: float | None = None
    ext_verg: float = float(external_control.vergence_deg)

    if external_control.fixation_target_head_m is not None:
        ext_yaw, ext_pitch, ext_verg = gaze_angles_from_fixation_target(
            np.asarray(external_control.fixation_target_head_m, dtype=np.float64),
            c_l,
            c_r,
        )
    elif external_control.fixation_target_cam_m is not None and obs.head_pose is not None:
        target_head = obs.head_pose.cam_to_head(
            np.asarray(external_control.fixation_target_cam_m, dtype=np.float64)
        )
        ext_yaw, ext_pitch, ext_verg = gaze_angles_from_fixation_target(
            target_head, c_l, c_r
        )
    elif external_control.yaw_deg is not None and external_control.pitch_deg is not None:
        ext_yaw = float(external_control.yaw_deg)
        ext_pitch = float(external_control.pitch_deg)

    if ext_yaw is None or ext_pitch is None:
        # Control frame supplied occlusion/confidence flags only -> keep analytic gaze
        if (
            cfg.external_fallback_policy == "passthrough_below_threshold"
            and external_control.confidence < cfg.min_external_confidence
        ):
            return analytic_gaze, False
        return analytic_gaze, True

    ext_yaw = float(np.clip(ext_yaw, -cfg.max_gaze_yaw_deg, cfg.max_gaze_yaw_deg))
    ext_pitch = float(np.clip(ext_pitch, -cfg.max_gaze_pitch_deg, cfg.max_gaze_pitch_deg))
    ext_verg = float(np.clip(ext_verg, cfg.min_vergence_deg, cfg.max_vergence_deg))
    conf = float(external_control.confidence)

    if conf < cfg.min_external_confidence:
        if cfg.external_fallback_policy == "passthrough_below_threshold":
            return analytic_gaze, False
        if conf <= 1e-6:
            return analytic_gaze, True

    if conf >= 0.999 or cfg.external_fallback_policy == "passthrough_below_threshold":
        return (
            GazeState(
                yaw_deg=ext_yaw,
                pitch_deg=ext_pitch,
                vergence_deg=ext_verg,
                confidence=conf,
                source="external",
                fixation_target_head_m=fixation_target_from_binocular_angles(
                    ext_yaw, ext_pitch, ext_verg, c_l, c_r
                ),
                disparity_deg=0.0,
                reproj_error_px=0.0,
            ),
            True,
        )

    # Smoothly blend explicit external gaze with analytic gaze by external confidence
    yaw_b = conf * ext_yaw + (1.0 - conf) * analytic_gaze.yaw_deg
    pitch_b = conf * ext_pitch + (1.0 - conf) * analytic_gaze.pitch_deg
    verg_b = conf * ext_verg + (1.0 - conf) * analytic_gaze.vergence_deg
    return (
        GazeState(
            yaw_deg=float(yaw_b),
            pitch_deg=float(pitch_b),
            vergence_deg=float(verg_b),
            confidence=max(conf, analytic_gaze.confidence),
            source="external_blended",
            fixation_target_head_m=fixation_target_from_binocular_angles(
                yaw_b, pitch_b, verg_b, c_l, c_r
            ),
            disparity_deg=analytic_gaze.disparity_deg,
            reproj_error_px=analytic_gaze.reproj_error_px,
        ),
        True,
    )
