"""Automated Stage-2 Visual Gate Evaluator (G1–G4 Metrics, 100% Pure CPU).

Evaluates renderer outputs (5x5 candidate grids or MP4 renders) against a reference
source still and clean room plate on the four objective Stage-2 visual gates:
  - G1 Micro-Texture Preservation: neutral cheek & eye ROI Laplacian variance >= 75% of source.
  - G2 Specular / Corneal Catchlight Mobility: iris-disk glint centroid tracking vs pose
       (R^2 >= 0.90, explicitly detecting static SH0 dead glints).
  - G3 Oral & Eyelid Anatomy: bright teeth (>140 luminance fraction >= 0.20 on open/smile),
       bilabial contact gap (<= 0.005 eye span on /p b m/), blink duration (<= 350 ms) &
       lid-smear Laplacian collapse detection.
  - G4 Background & Collar Boundary Integrity: outer-wall halo MAE (<= 1.0 gray level vs
       room plate) and collar seam discontinuity check.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .contracts import VIDEO_FPS, ControlSequence76D
from .landmarker import (
    DEFAULT_LANDMARKER_PATH,
    LM_CHIN,
    LM_INNER_MOUTH_RING,
    LM_LEFT_CHEEK_OUTER,
    LM_LEFT_EYE_OUTER,
    LM_LEFT_IRIS_CENTER,
    LM_LEFT_IRIS_RING,
    LM_LEFT_LID_BOT,
    LM_LEFT_LID_TOP,
    LM_MOUTH_LEFT,
    LM_MOUTH_RIGHT,
    LM_RIGHT_CHEEK_OUTER,
    LM_RIGHT_EYE_OUTER,
    LM_RIGHT_IRIS_CENTER,
    LM_RIGHT_IRIS_RING,
    LM_RIGHT_LID_BOT,
    LM_RIGHT_LID_TOP,
    FaceAnalyzer,
    FaceObservation,
    MediaPipeCPUFaceAnalyzer,
    composite_rgba_linear,
    read_image_rgb,
)

# Hard Stage-2 Gate Thresholds (docs/v3/convergence/APPEARANCE.md §9.2 & DECISION.md §4)
G1_MIN_RETENTION_PCT = 75.0
G1_KILL_RETENTION_PCT = 55.0
G2_MIN_R2 = 0.90
G2_MIN_EYE_R2 = 0.80
G2_MIN_IRIS_SHIFT_SPAN = 0.08
G2_MIN_GLINT_EXCESS = 30.0
G3_MIN_TEETH_GT140_FRAC = 0.20
G3_MAX_BILABIAL_GAP_NORM = 0.005
G3_MAX_BLINK_DURATION_MS = 350.0
G3_MIN_BLINK_LAP_RATIO = 0.35
G4_MAX_WALL_HALO_MAE = 1.0
G4_MAX_COLLAR_SEAM_EXCESS = 12.0

GRID_YAWS_DEG: tuple[int, ...] = (-12, -6, 0, 6, 12)


@dataclass
class G1MicroTextureResult:
    passed: bool
    kill_triggered: bool
    source_cheek_lap_var: float
    candidate_cheek_lap_var: float
    cheek_retention_pct: float
    source_eye_lap_var: float
    candidate_eye_lap_var: float
    eye_retention_pct: float
    matched_canthus_span_px: float
    failure_reasons: list[str] = field(default_factory=list)


@dataclass
class G2CatchlightResult:
    passed: bool
    static_sh0_glint_detected: bool
    left_r2: float
    right_r2: float
    mean_r2: float
    left_shift_span_iris_r: float
    right_shift_span_iris_r: float
    left_slope_per_deg: float
    right_slope_per_deg: float
    yaw_span_deg: float
    samples_used: int
    glint_p995_neutral: float | None = None
    glint_p995_turned: float | None = None
    glint_excess_mean: float | None = None
    source_glint_excess: float | None = None
    failure_reasons: list[str] = field(default_factory=list)


@dataclass
class G3OralEyelidResult:
    passed: bool
    teeth_gt140_frac: float | None
    teeth_frames_evaluated: int
    teeth_passed: bool | None
    bilabial_gap_norm_median: float | None
    bilabial_gap_norm_max: float | None
    bilabial_frames_evaluated: int
    bilabial_passed: bool | None
    max_blink_duration_ms: float | None
    blink_events_detected: int
    blink_duration_passed: bool | None
    blink_eye_lap_ratio: float | None
    blink_smear_detected: bool
    failure_reasons: list[str] = field(default_factory=list)


@dataclass
class G4BackgroundCollarResult:
    passed: bool
    outer_wall_halo_mae: float | None
    outer_wall_bias_rgb: list[float] | None
    outer_wall_temporal_std: float | None
    wall_passed: bool | None
    collar_seam_step_candidate: float | None
    collar_seam_step_source: float | None
    collar_seam_excess: float | None
    collar_seam_detected: bool
    failure_reasons: list[str] = field(default_factory=list)


@dataclass
class VisualGateReport:
    candidate_name: str
    input_kind: str  # "grid_5x5" | "video_mp4"
    input_path: str
    source_still_path: str
    room_plate_path: str | None
    overall_g1_g4_passed: bool
    g1_micro_texture: G1MicroTextureResult
    g2_catchlight_mobility: G2CatchlightResult
    g3_oral_eyelid: G3OralEyelidResult
    g4_background_collar: G4BackgroundCollarResult
    frames_analyzed: int
    detection_failures: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Low-Level ROI & Physics Measurement Primitives
# ---------------------------------------------------------------------------


def _scale_to_canthus(
    rgb: np.ndarray,
    obs: FaceObservation,
    target_canthus_px: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Downscale image & 2D landmarks cleanly (never upscale) to match face scale."""
    src_span = max(obs.outer_canthus_span_2d, 1.0)
    scale = min(1.0, target_canthus_px / src_span)
    if scale < 0.995:
        h, w = rgb.shape[:2]
        nh = max(16, int(round(h * scale)))
        nw = max(16, int(round(w * scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        pts = obs.landmarks_2d * scale
        return resized, pts, src_span * scale
    return rgb, obs.landmarks_2d, src_span


def measure_cheek_and_eye_laplacian(
    rgb: np.ndarray,
    pts_2d: np.ndarray,
    canthus_span_px: float,
) -> tuple[float, float]:
    """Compute landmark-grounded neutral cheek and bilateral eye ROI Laplacian variances."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    span = max(canthus_span_px, 10.0)

    # Left & right cheek boxes (clean malar skin between lower lid, outer cheek, mouth corner)
    lc = 0.35 * pts_2d[LM_LEFT_LID_BOT] + 0.35 * pts_2d[LM_LEFT_CHEEK_OUTER] + 0.30 * pts_2d[LM_MOUTH_LEFT]
    rc = 0.35 * pts_2d[LM_RIGHT_LID_BOT] + 0.35 * pts_2d[LM_RIGHT_CHEEK_OUTER] + 0.30 * pts_2d[LM_MOUTH_RIGHT]
    chw = max(6, int(round(0.20 * span)))
    chh = max(6, int(round(0.18 * span)))

    cheek_vars: list[float] = []
    for c in (lc, rc):
        x0, x1 = max(0, int(round(c[0] - chw))), min(w, int(round(c[0] + chw)))
        y0, y1 = max(0, int(round(c[1] - chh))), min(h, int(round(c[1] + chh)))
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            cheek_vars.append(float(cv2.Laplacian(gray[y0:y1, x0:x1], cv2.CV_32F).var()))

    # Bilateral eye strip spanning both outer canthi and lids
    ex0 = max(0, int(round(min(pts_2d[LM_LEFT_EYE_OUTER, 0], pts_2d[LM_RIGHT_EYE_OUTER, 0]) - 0.10 * span)))
    ex1 = min(w, int(round(max(pts_2d[LM_LEFT_EYE_OUTER, 0], pts_2d[LM_RIGHT_EYE_OUTER, 0]) + 0.10 * span)))
    ey_mid = 0.5 * (
        float(pts_2d[[LM_LEFT_LID_TOP, LM_LEFT_LID_BOT], 1].mean())
        + float(pts_2d[[LM_RIGHT_LID_TOP, LM_RIGHT_LID_BOT], 1].mean())
    )
    ehh = max(8, int(round(0.16 * span)))
    ey0, ey1 = max(0, int(round(ey_mid - ehh))), min(h, int(round(ey_mid + ehh)))
    eye_var = (
        float(cv2.Laplacian(gray[ey0:ey1, ex0:ex1], cv2.CV_32F).var())
        if (ex1 - ex0 >= 10 and ey1 - ey0 >= 8)
        else 0.0
    )

    cheek_var = float(np.mean(cheek_vars)) if cheek_vars else 0.0
    return cheek_var, eye_var


def measure_iris_corneal_glint(
    rgb: np.ndarray,
    obs: FaceObservation,
) -> dict[str, float]:
    """Track corneal catchlight centroid strictly inside left & right iris disks (excluding sclera).

    Uses MediaPipe's exact iris center (468, 473) and perimeter rings (469..472, 474..477)
    masked to r <= 0.85 * iris_radius so white sclera never contaminates the glint centroid.
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    pts = obs.landmarks_2d

    out: dict[str, float] = {}
    for side, c_idx, ring in (
        ("left", LM_LEFT_IRIS_CENTER, LM_LEFT_IRIS_RING),
        ("right", LM_RIGHT_IRIS_CENTER, LM_RIGHT_IRIS_RING),
    ):
        ic = pts[c_idx]
        rad = float(np.mean([np.linalg.norm(pts[i] - ic) for i in ring]))
        r_in = max(3.0, 0.85 * rad)
        x0 = max(0, int(math.floor(ic[0] - r_in)))
        x1 = min(w, int(math.ceil(ic[0] + r_in)) + 1)
        y0 = max(0, int(math.floor(ic[1] - r_in)))
        y1 = min(h, int(math.ceil(ic[1] + r_in)) + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            out[f"{side}_dx"] = 0.0
            out[f"{side}_dy"] = 0.0
            out[f"{side}_p995"] = 0.0
            out[f"{side}_excess"] = 0.0
            continue

        yy, xx = np.mgrid[y0:y1, x0:x1]
        disk = ((xx - ic[0]) ** 2 + (yy - ic[1]) ** 2) <= (r_in**2)
        vals = gray[y0:y1, x0:x1][disk]
        xs = xx[disk]
        ys = yy[disk]
        if vals.size < 6:
            out[f"{side}_dx"] = 0.0
            out[f"{side}_dy"] = 0.0
            out[f"{side}_p995"] = 0.0
            out[f"{side}_excess"] = 0.0
            continue

        med = float(np.median(vals))
        p995 = float(np.percentile(vals, 99.5))
        vmax = float(vals.max())
        excess = float(vmax - med)
        # Weight only specular peak pixels well above iris stroma; clamp strictly below vmax so
        # saturated 252-255 studio catchlights never zero out their own weights.
        thr = min(
            max(med + 0.50 * excess, float(np.percentile(vals, 90.0))),
            vmax - max(5.0, 0.15 * excess),
        )
        thr = max(thr, med + 0.45 * excess)
        weights = np.clip(vals - thr, 0.0, None)
        wsum = float(weights.sum())
        if wsum > 1e-6 and excess >= 10.0:
            gx = float((xs * weights).sum() / wsum)
            gy = float((ys * weights).sum() / wsum)
            dx = (gx - float(ic[0])) / max(rad, 1e-6)
            dy = (gy - float(ic[1])) / max(rad, 1e-6)
        else:
            dx, dy = 0.0, 0.0

        out[f"{side}_dx"] = float(dx)
        out[f"{side}_dy"] = float(dy)
        out[f"{side}_p995"] = p995
        out[f"{side}_excess"] = excess
    return out


def _fit_glint_mobility(
    yaws: np.ndarray,
    dxs: np.ndarray,
) -> tuple[float, float, float]:
    """Fit OLS dx = a * yaw + b and return (r2, slope_per_deg, shift_span)."""
    if len(yaws) < 3 or float(np.std(yaws)) < 1.0:
        return 0.0, 0.0, 0.0
    span = float(dxs.max() - dxs.min())
    if float(np.std(dxs)) < 1e-6:
        return 0.0, 0.0, span
    slope, intercept = np.polyfit(yaws, dxs, 1)
    pred = slope * yaws + intercept
    ss_res = float(np.sum((dxs - pred) ** 2))
    ss_tot = float(np.sum((dxs - np.mean(dxs)) ** 2))
    r2 = float(max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12)))
    return r2, float(slope), span


def measure_inner_mouth_teeth_frac(rgb: np.ndarray, obs: FaceObservation) -> float:
    h, w = rgb.shape[:2]
    ring = np.rint(obs.landmarks_2d[list(LM_INNER_MOUTH_RING)]).astype(np.int32).reshape(-1, 1, 2)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [ring], 255)
    sel = mask > 0
    if int(sel.sum()) < 16:
        return 0.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float((gray[sel] > 140).mean())


def measure_collar_seam_step(rgb: np.ndarray, obs: FaceObservation) -> float | None:
    """Measure peak horizontal-band seam discontinuity across the neck-to-collar boundary.

    Detects hard horizontal compositing seams or sharp artificial lighting steps between
    a floating head crop and a frozen/misaligned shirt collar below the chin.
    """
    h, w = rgb.shape[:2]
    pts = obs.landmarks_2d
    chin = pts[LM_CHIN]
    span = max(obs.outer_canthus_span_2d, 10.0)
    cx = float(chin[0])
    y0 = int(round(float(chin[1]) + 0.12 * span))
    y1 = min(h - 2, int(round(float(chin[1]) + 0.85 * span)))
    x0 = max(0, int(round(cx - 0.55 * span)))
    x1 = min(w, int(round(cx + 0.55 * span)))
    if y1 - y0 < 12 or x1 - x0 < 16:
        return None
    gray = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Row-averaged profile suppresses vertical neck tendons while amplifying horizontal paste seams
    row_profile = gray.mean(axis=1)
    # Second-order local step (high-pass difference of 3-row vs adjacent 3-row bands)
    if row_profile.size < 8:
        return None
    kernel = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0], dtype=np.float32) / 3.0
    step_resp = np.abs(np.convolve(row_profile, kernel, mode="valid"))
    return float(step_resp.max()) if step_resp.size > 0 else 0.0


def measure_outer_wall_diff(
    frame_rgb: np.ndarray,
    plate_rgb: np.ndarray,
    obs: FaceObservation,
) -> tuple[float, list[float], float]:
    """Measure outer-wall halo MAE, signed RGB bias, and mean gray level on unmasked backdrop."""
    h, w = frame_rgb.shape[:2]
    plate = (
        cv2.resize(plate_rgb, (w, h), interpolation=cv2.INTER_AREA)
        if plate_rgb.shape[:2] != (h, w)
        else plate_rgb
    )
    pts = obs.landmarks_2d
    cx = float(pts[:, 0].mean())
    fw = max(float(pts[:, 0].max() - pts[:, 0].min()), obs.outer_canthus_span_2d * 1.4)

    mask = np.zeros((h, w), dtype=bool)
    y0, y1 = max(4, int(round(0.06 * h))), min(h - 4, int(round(0.55 * h)))
    xl = max(10, int(round(cx - 1.75 * fw)))
    xr = min(w - 10, int(round(cx + 1.75 * fw)))
    if xl > 14:
        mask[y0:y1, 10:xl] = True
    if w - 10 - xr > 14:
        mask[y0:y1, xr : w - 10] = True
    if int(mask.sum()) < 256:
        # 512x512 tight head crop fallback: upper-left and upper-right corners outside hair
        cw = max(16, int(round(0.14 * w)))
        ch = max(16, int(round(0.20 * h)))
        mask[4 : 4 + ch, 4 : 4 + cw] = True
        mask[4 : 4 + ch, w - 4 - cw : w - 4] = True

    diff = frame_rgb[mask].astype(np.float32) - plate[mask].astype(np.float32)
    mae = float(np.abs(diff).mean())
    bias = [float(x) for x in diff.mean(axis=0)]
    wall_gray_mean = float(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)[mask].mean())
    return mae, bias, wall_gray_mean


# ---------------------------------------------------------------------------
# Gate Assemblers (Shared by Both Grid & Video Evaluators)
# ---------------------------------------------------------------------------


def _build_g1(
    source_rgb: np.ndarray,
    source_obs: FaceObservation,
    cand_neutral_frames: Sequence[tuple[np.ndarray, FaceObservation]],
) -> G1MicroTextureResult:
    if not cand_neutral_frames:
        return G1MicroTextureResult(
            passed=False,
            kill_triggered=True,
            source_cheek_lap_var=0.0,
            candidate_cheek_lap_var=0.0,
            cheek_retention_pct=0.0,
            source_eye_lap_var=0.0,
            candidate_eye_lap_var=0.0,
            eye_retention_pct=0.0,
            matched_canthus_span_px=0.0,
            failure_reasons=["no_neutral_frames_available_for_g1"],
        )

    cand_spans = [obs.outer_canthus_span_2d for _, obs in cand_neutral_frames]
    target_span = min(source_obs.outer_canthus_span_2d, float(np.median(cand_spans)))

    s_rgb, s_pts, s_span = _scale_to_canthus(source_rgb, source_obs, target_span)
    src_cheek, src_eye = measure_cheek_and_eye_laplacian(s_rgb, s_pts, s_span)

    c_cheeks: list[float] = []
    c_eyes: list[float] = []
    for frgb, fobs in cand_neutral_frames:
        crgb, cpts, cspan = _scale_to_canthus(frgb, fobs, target_span)
        ck, ey = measure_cheek_and_eye_laplacian(crgb, cpts, cspan)
        c_cheeks.append(ck)
        c_eyes.append(ey)

    cand_cheek = float(np.median(c_cheeks))
    cand_eye = float(np.median(c_eyes))
    cheek_ret = (cand_cheek / max(src_cheek, 1e-6)) * 100.0
    eye_ret = (cand_eye / max(src_eye, 1e-6)) * 100.0

    failures: list[str] = []
    if cheek_ret < G1_MIN_RETENTION_PCT:
        failures.append(
            f"g1_cheek_microtexture_collapse ({cheek_ret:.1f}% < {G1_MIN_RETENTION_PCT:.0f}% of source)"
        )
    if eye_ret < G1_MIN_RETENTION_PCT:
        failures.append(
            f"g1_eye_sharpness_collapse ({eye_ret:.1f}% < {G1_MIN_RETENTION_PCT:.0f}% of source)"
        )
    kill = (cheek_ret < G1_KILL_RETENTION_PCT) or (eye_ret < G1_KILL_RETENTION_PCT)

    return G1MicroTextureResult(
        passed=len(failures) == 0,
        kill_triggered=kill,
        source_cheek_lap_var=round(src_cheek, 2),
        candidate_cheek_lap_var=round(cand_cheek, 2),
        cheek_retention_pct=round(cheek_ret, 2),
        source_eye_lap_var=round(src_eye, 2),
        candidate_eye_lap_var=round(cand_eye, 2),
        eye_retention_pct=round(eye_ret, 2),
        matched_canthus_span_px=round(target_span, 2),
        failure_reasons=failures,
    )


def _build_g2(
    source_rgb: np.ndarray,
    source_obs: FaceObservation,
    glint_samples: Sequence[tuple[float, dict[str, float]]],
) -> G2CatchlightResult:
    src_glint = measure_iris_corneal_glint(source_rgb, source_obs)
    src_excess = 0.5 * (src_glint["left_excess"] + src_glint["right_excess"])

    if len(glint_samples) < 3:
        return G2CatchlightResult(
            passed=False,
            static_sh0_glint_detected=True,
            left_r2=0.0,
            right_r2=0.0,
            mean_r2=0.0,
            left_shift_span_iris_r=0.0,
            right_shift_span_iris_r=0.0,
            left_slope_per_deg=0.0,
            right_slope_per_deg=0.0,
            yaw_span_deg=0.0,
            samples_used=len(glint_samples),
            source_glint_excess=round(src_excess, 2),
            failure_reasons=["insufficient_pose_samples_for_g2"],
        )

    yaws = np.array([s[0] for s in glint_samples], dtype=np.float64)
    l_dx = np.array([s[1]["left_dx"] for s in glint_samples], dtype=np.float64)
    r_dx = np.array([s[1]["right_dx"] for s in glint_samples], dtype=np.float64)
    l_ex = np.array([s[1]["left_excess"] for s in glint_samples], dtype=np.float64)
    r_ex = np.array([s[1]["right_excess"] for s in glint_samples], dtype=np.float64)
    p995s = np.array(
        [0.5 * (s[1]["left_p995"] + s[1]["right_p995"]) for s in glint_samples], dtype=np.float64
    )

    l_r2, l_slope, l_span = _fit_glint_mobility(yaws, l_dx)
    r_r2, r_slope, r_span = _fit_glint_mobility(yaws, r_dx)
    mean_r2 = 0.5 * (l_r2 + r_r2)
    yaw_span = float(yaws.max() - yaws.min())
    ex_mean = float(0.5 * (l_ex.mean() + r_ex.mean()))

    idx_neutral = int(np.argmin(np.abs(yaws)))
    idx_turned = int(np.argmax(np.abs(yaws)))
    p995_neutral = float(p995s[idx_neutral])
    p995_turned = float(p995s[idx_turned])

    failures: list[str] = []
    if yaw_span < 6.0:
        failures.append(f"g2_insufficient_yaw_sweep ({yaw_span:.1f} deg < 6.0 deg)")
    if mean_r2 < G2_MIN_R2 or min(l_r2, r_r2) < G2_MIN_EYE_R2:
        failures.append(
            f"g2_static_sh0_glint_low_r2 (mean_R2={mean_r2:.3f}, L={l_r2:.3f}, R={r_r2:.3f} < {G2_MIN_R2:.2f})"
        )
    if max(l_span, r_span) < G2_MIN_IRIS_SHIFT_SPAN:
        failures.append(
            f"g2_static_glint_zero_shift (L_span={l_span:.3f}, R_span={r_span:.3f} < {G2_MIN_IRIS_SHIFT_SPAN:.2f} iris_r)"
        )
    if l_slope * r_slope < 0.0 and min(abs(l_slope), abs(r_slope)) > 0.002:
        failures.append(
            f"g2_inconsistent_bilateral_glint_direction (L_slope={l_slope:+.4f}, R_slope={r_slope:+.4f})"
        )
    if ex_mean < G2_MIN_GLINT_EXCESS:
        failures.append(
            f"g2_missing_or_chalky_catchlight (mean_excess={ex_mean:.1f} < {G2_MIN_GLINT_EXCESS:.1f})"
        )

    static_sh0 = bool(
        mean_r2 < G2_MIN_R2
        or min(l_r2, r_r2) < G2_MIN_EYE_R2
        or max(l_span, r_span) < G2_MIN_IRIS_SHIFT_SPAN
    )

    return G2CatchlightResult(
        passed=len(failures) == 0,
        static_sh0_glint_detected=static_sh0,
        left_r2=round(l_r2, 4),
        right_r2=round(r_r2, 4),
        mean_r2=round(mean_r2, 4),
        left_shift_span_iris_r=round(l_span, 4),
        right_shift_span_iris_r=round(r_span, 4),
        left_slope_per_deg=round(l_slope, 5),
        right_slope_per_deg=round(r_slope, 5),
        yaw_span_deg=round(yaw_span, 2),
        samples_used=len(glint_samples),
        glint_p995_neutral=round(p995_neutral, 2),
        glint_p995_turned=round(p995_turned, 2),
        glint_excess_mean=round(ex_mean, 2),
        source_glint_excess=round(src_excess, 2),
        failure_reasons=failures,
    )


# ---------------------------------------------------------------------------
# Public Evaluators: 5x5 Candidate Grid & Video MP4 Clip
# ---------------------------------------------------------------------------


def evaluate_grid_visual_gates(
    grid_dir: Path,
    *,
    source_still_path: Path,
    room_plate_path: Path | None = None,
    candidate_name: str | None = None,
    crop_center_xy: tuple[int, int] = (640, 293),
    crop_size: int = 512,
    analyzer: FaceAnalyzer | None = None,
    landmarker_path: Path = DEFAULT_LANDMARKER_PATH,
) -> VisualGateReport:
    """Evaluate G1–G4 on a 5x5 Phase-A/Stage-2 candidate grid directory."""
    gdir = Path(grid_dir)
    if (gdir / "grid").is_dir():
        gdir = gdir / "grid"
    cname = candidate_name or gdir.parent.name

    src_full, _ = read_image_rgb(source_still_path)
    plate_full: np.ndarray | None = None
    plate_crop: np.ndarray | None = None
    if room_plate_path is not None and room_plate_path.is_file():
        plate_full, _ = read_image_rgb(room_plate_path)
        if plate_full.shape[:2] == (720, 1280):
            x0 = max(0, crop_center_xy[0] - crop_size // 2)
            y0 = max(0, crop_center_xy[1] - crop_size // 2)
            plate_crop = plate_full[y0 : y0 + crop_size, x0 : x0 + crop_size]
        else:
            plate_crop = cv2.resize(plate_full, (crop_size, crop_size), interpolation=cv2.INTER_AREA)

    # Crop source still to matching 512^2 region if source is 720p
    if src_full.shape[:2] == (720, 1280):
        x0 = max(0, crop_center_xy[0] - crop_size // 2)
        y0 = max(0, crop_center_xy[1] - crop_size // 2)
        source_rgb = src_full[y0 : y0 + crop_size, x0 : x0 + crop_size]
    else:
        source_rgb = src_full

    own_analyzer = analyzer is None
    active: FaceAnalyzer = (
        MediaPipeCPUFaceAnalyzer(model_path=landmarker_path) if own_analyzer else analyzer  # type: ignore[assignment]
    )

    try:
        src_obs = active.detect(source_rgb)
        if src_obs is None:
            raise ValueError(f"No face detected in source still: {source_still_path}")

        def _load_cell(expr: str, yaw: int) -> tuple[np.ndarray, FaceObservation | None]:
            p = gdir / expr / f"yaw_{yaw:+03d}.png"
            raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise FileNotFoundError(f"Missing grid cell: {p}")
            if raw.ndim == 3 and raw.shape[2] == 4:
                rgba = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)
                bg = (
                    plate_crop
                    if plate_crop is not None
                    else np.full((rgba.shape[0], rgba.shape[1], 3), 136, dtype=np.uint8)
                )
                rgb = composite_rgba_linear(rgba, bg)
            else:
                rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
            return rgb, active.detect(rgb)

        frames_analyzed = 0
        det_failures = 0

        # Neutral yaw sweep (G1, G2, G4)
        neutral_center: list[tuple[np.ndarray, FaceObservation]] = []
        glint_samples: list[tuple[float, dict[str, float]]] = []
        wall_maes: list[float] = []
        wall_biases: list[list[float]] = []
        wall_grays: list[float] = []
        collar_steps: list[float] = []
        neutral_eye_lap = 0.0

        for yaw in GRID_YAWS_DEG:
            cell_path = gdir / "neutral" / f"yaw_{yaw:+03d}.png"
            if not cell_path.is_file():
                continue
            rgb, obs = _load_cell("neutral", yaw)
            frames_analyzed += 1
            if obs is None:
                det_failures += 1
                continue
            glint_samples.append((obs.yaw_deg, measure_iris_corneal_glint(rgb, obs)))
            if yaw == 0:
                neutral_center.append((rgb, obs))
                _, neutral_eye_lap = measure_cheek_and_eye_laplacian(
                    rgb, obs.landmarks_2d, obs.outer_canthus_span_2d
                )
            if plate_crop is not None:
                mae, bias, wgray = measure_outer_wall_diff(rgb, plate_crop, obs)
                wall_maes.append(mae)
                wall_biases.append(bias)
                wall_grays.append(wgray)
            cstep = measure_collar_seam_step(rgb, obs)
            if cstep is not None:
                collar_steps.append(cstep)

        g1 = _build_g1(source_rgb, src_obs, neutral_center)
        g2 = _build_g2(source_rgb, src_obs, glint_samples)

        # G3: open teeth, bilabial seal, blink laplacian smear check
        teeth_vals: list[float] = []
        for yaw in (-6, 0, 6):
            p = gdir / "open" / f"yaw_{yaw:+03d}.png"
            if not p.is_file():
                continue
            rgb, obs = _load_cell("open", yaw)
            frames_analyzed += 1
            if obs is None:
                det_failures += 1
                continue
            teeth_vals.append(measure_inner_mouth_teeth_frac(rgb, obs))

        seal_gaps: list[float] = []
        for yaw in (-6, 0, 6):
            p = gdir / "seal" / f"yaw_{yaw:+03d}.png"
            if not p.is_file():
                continue
            rgb, obs = _load_cell("seal", yaw)
            frames_analyzed += 1
            if obs is None:
                det_failures += 1
                continue
            seal_gaps.append(obs.lip_gap_norm)

        blink_lap_ratio: float | None = None
        p_blink = gdir / "blink" / "yaw_+00.png"
        if p_blink.is_file():
            rgb_b, obs_b = _load_cell("blink", 0)
            frames_analyzed += 1
            if obs_b is None:
                det_failures += 1
            elif neutral_eye_lap > 1e-6:
                _, b_eye_lap = measure_cheek_and_eye_laplacian(
                    rgb_b, obs_b.landmarks_2d, obs_b.outer_canthus_span_2d
                )
                blink_lap_ratio = b_eye_lap / neutral_eye_lap

        g3_failures: list[str] = []
        teeth_mean = float(np.mean(teeth_vals)) if teeth_vals else None
        teeth_ok = (teeth_mean >= G3_MIN_TEETH_GT140_FRAC) if teeth_mean is not None else None
        if teeth_ok is False:
            g3_failures.append(
                f"g3_teeth_visibility_low ({teeth_mean:.3f} < {G3_MIN_TEETH_GT140_FRAC:.2f})"
            )

        seal_med = float(np.median(seal_gaps)) if seal_gaps else None
        seal_max = float(np.max(seal_gaps)) if seal_gaps else None
        seal_ok = (seal_med <= G3_MAX_BILABIAL_GAP_NORM) if seal_med is not None else None
        if seal_ok is False:
            g3_failures.append(
                f"g3_bilabial_gap_open (median={seal_med:.4f} > {G3_MAX_BILABIAL_GAP_NORM:.3f})"
            )

        blink_smear = bool(blink_lap_ratio is not None and blink_lap_ratio < G3_MIN_BLINK_LAP_RATIO)
        if blink_smear:
            g3_failures.append(
                f"g3_blink_lid_smear_collapse (blink_eye_lap_ratio={blink_lap_ratio:.3f} < {G3_MIN_BLINK_LAP_RATIO:.2f})"
            )

        g3 = G3OralEyelidResult(
            passed=len(g3_failures) == 0,
            teeth_gt140_frac=round(teeth_mean, 4) if teeth_mean is not None else None,
            teeth_frames_evaluated=len(teeth_vals),
            teeth_passed=teeth_ok,
            bilabial_gap_norm_median=round(seal_med, 5) if seal_med is not None else None,
            bilabial_gap_norm_max=round(seal_max, 5) if seal_max is not None else None,
            bilabial_frames_evaluated=len(seal_gaps),
            bilabial_passed=seal_ok,
            max_blink_duration_ms=None,
            blink_events_detected=0,
            blink_duration_passed=None,
            blink_eye_lap_ratio=round(blink_lap_ratio, 4) if blink_lap_ratio is not None else None,
            blink_smear_detected=blink_smear,
            failure_reasons=g3_failures,
        )

        # G4: wall halo & collar seam
        g4_failures: list[str] = []
        wall_mae = float(np.mean(wall_maes)) if wall_maes else None
        wall_bias = (
            [round(float(v), 3) for v in np.mean(np.asarray(wall_biases), axis=0)]
            if wall_biases
            else None
        )
        wall_std = float(np.std(wall_grays)) if len(wall_grays) >= 2 else None
        wall_ok = (wall_mae <= G4_MAX_WALL_HALO_MAE) if wall_mae is not None else None
        if wall_ok is False:
            g4_failures.append(
                f"g4_outer_wall_halo_exceeded (mae={wall_mae:.3f} > {G4_MAX_WALL_HALO_MAE:.1f})"
            )

        src_cstep = measure_collar_seam_step(source_rgb, src_obs)
        cand_cstep = float(np.max(collar_steps)) if collar_steps else None
        c_excess = (
            max(0.0, cand_cstep - src_cstep)
            if (cand_cstep is not None and src_cstep is not None)
            else None
        )
        collar_seam = bool(c_excess is not None and c_excess > G4_MAX_COLLAR_SEAM_EXCESS)
        if collar_seam:
            g4_failures.append(
                f"g4_collar_seam_discontinuity (excess={c_excess:.2f} > {G4_MAX_COLLAR_SEAM_EXCESS:.1f})"
            )

        g4 = G4BackgroundCollarResult(
            passed=len(g4_failures) == 0,
            outer_wall_halo_mae=round(wall_mae, 3) if wall_mae is not None else None,
            outer_wall_bias_rgb=wall_bias,
            outer_wall_temporal_std=round(wall_std, 3) if wall_std is not None else None,
            wall_passed=wall_ok,
            collar_seam_step_candidate=round(cand_cstep, 2) if cand_cstep is not None else None,
            collar_seam_step_source=round(src_cstep, 2) if src_cstep is not None else None,
            collar_seam_excess=round(c_excess, 2) if c_excess is not None else None,
            collar_seam_detected=collar_seam,
            failure_reasons=g4_failures,
        )

        overall = bool(g1.passed and g2.passed and g3.passed and g4.passed)
        return VisualGateReport(
            candidate_name=cname,
            input_kind="grid_5x5",
            input_path=str(grid_dir),
            source_still_path=str(source_still_path),
            room_plate_path=str(room_plate_path) if room_plate_path is not None else None,
            overall_g1_g4_passed=overall,
            g1_micro_texture=g1,
            g2_catchlight_mobility=g2,
            g3_oral_eyelid=g3,
            g4_background_collar=g4,
            frames_analyzed=frames_analyzed,
            detection_failures=det_failures,
        )
    finally:
        if own_analyzer and isinstance(active, MediaPipeCPUFaceAnalyzer):
            active.close()


def evaluate_video_visual_gates(
    video_path: Path,
    *,
    source_still_path: Path,
    room_plate_path: Path | None = None,
    oracle_sequence: ControlSequence76D | None = None,
    candidate_name: str | None = None,
    sample_stride: int = 1,
    analyzer: FaceAnalyzer | None = None,
    landmarker_path: Path = DEFAULT_LANDMARKER_PATH,
) -> VisualGateReport:
    """Evaluate G1–G4 on an encoded MP4 video render (with optional Oracle 76-D beat schedule)."""
    vpath = Path(video_path)
    if not vpath.is_file():
        raise FileNotFoundError(f"Video not found: {vpath}")
    cname = candidate_name or vpath.parent.name

    source_rgb, _ = read_image_rgb(source_still_path)
    plate_rgb: np.ndarray | None = None
    if room_plate_path is not None and room_plate_path.is_file():
        plate_rgb, _ = read_image_rgb(room_plate_path)

    own_analyzer = analyzer is None
    active: FaceAnalyzer = (
        MediaPipeCPUFaceAnalyzer(model_path=landmarker_path) if own_analyzer else analyzer  # type: ignore[assignment]
    )

    try:
        src_obs = active.detect(source_rgb)
        if src_obs is None:
            raise ValueError(f"No face detected in source still: {source_still_path}")

        cap = cv2.VideoCapture(str(vpath))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or VIDEO_FPS)
        if fps <= 1.0:
            fps = float(VIDEO_FPS)

        neutral_frames: list[tuple[np.ndarray, FaceObservation]] = []
        glint_samples: list[tuple[float, dict[str, float]]] = []
        teeth_vals: list[float] = []
        seal_gaps: list[float] = []
        lid_series: list[tuple[int, float, float]] = []  # (frame_idx, lid_mean, eye_lap)
        wall_maes: list[float] = []
        wall_biases: list[list[float]] = []
        wall_grays: list[float] = []
        collar_steps: list[float] = []

        frames_analyzed = 0
        det_failures = 0
        fidx = 0

        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if fidx % max(1, sample_stride) != 0:
                    fidx += 1
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                obs = active.detect(rgb)
                frames_analyzed += 1
                if obs is None:
                    det_failures += 1
                    fidx += 1
                    continue

                ctrl = (
                    oracle_sequence.frames[fidx]
                    if (oracle_sequence is not None and fidx < len(oracle_sequence.frames))
                    else None
                )

                # Neutral frames for G1
                is_neutral = (
                    (ctrl is not None and ctrl.beat_tag == "c0_neutral_stillness")
                    or (
                        ctrl is None
                        and abs(obs.yaw_deg) <= 4.0
                        and abs(obs.roll_deg) <= 3.0
                        and obs.lip_gap_norm <= 0.03
                        and obs.lid_mean_norm >= 0.07
                    )
                )
                if is_neutral and len(neutral_frames) < 12:
                    neutral_frames.append((rgb, obs))

                # Open-eye frames for G2 glint mobility
                if obs.lid_mean_norm >= 0.065:
                    glint_samples.append((obs.yaw_deg, measure_iris_corneal_glint(rgb, obs)))

                # Open-mouth / smile teeth frames for G3
                is_open_teeth = (
                    (
                        ctrl is not None
                        and ctrl.beat_tag in ("c1_duchenne_smile_teeth", "c1_wide_vowel_a")
                        and obs.lip_gap_norm >= 0.04
                    )
                    or (ctrl is None and obs.lip_gap_norm >= 0.08)
                )
                if is_open_teeth:
                    teeth_vals.append(measure_inner_mouth_teeth_frac(rgb, obs))

                # Bilabial seal frames for G3
                if ctrl is not None and float(ctrl.oral_interior[2]) >= 0.80:
                    seal_gaps.append(obs.lip_gap_norm)
                elif ctrl is None and obs.lip_gap_norm <= 0.012:
                    seal_gaps.append(obs.lip_gap_norm)

                # Eyelid aperture + eye Laplacian for blink duration & smear check
                _, eye_lap = measure_cheek_and_eye_laplacian(
                    rgb, obs.landmarks_2d, obs.outer_canthus_span_2d
                )
                lid_series.append((fidx, obs.lid_mean_norm, eye_lap))

                # G4 wall & collar checks (sampled evenly to stay fast on CPU)
                if fidx % max(1, sample_stride * 3) == 0:
                    if plate_rgb is not None:
                        mae, bias, wgray = measure_outer_wall_diff(rgb, plate_rgb, obs)
                        wall_maes.append(mae)
                        wall_biases.append(bias)
                        wall_grays.append(wgray)
                    cstep = measure_collar_seam_step(rgb, obs)
                    if cstep is not None:
                        collar_steps.append(cstep)

                fidx += 1
        finally:
            cap.release()

        # Fallback neutral frame if no strictly frontal neutral frame occurred
        if not neutral_frames and frames_analyzed > det_failures:
            cap2 = cv2.VideoCapture(str(vpath))
            ok, bgr0 = cap2.read()
            cap2.release()
            if ok:
                rgb0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2RGB)
                obs0 = active.detect(rgb0)
                if obs0 is not None:
                    neutral_frames.append((rgb0, obs0))

        g1 = _build_g1(source_rgb, src_obs, neutral_frames)
        g2 = _build_g2(source_rgb, src_obs, glint_samples)

        # Blink run & smear analysis (personal baseline < 45% of lid_p75)
        max_blink_ms: float | None = None
        blink_events = 0
        blink_lap_ratio: float | None = None
        if lid_series:
            lids = np.array([x[1] for x in lid_series], dtype=np.float64)
            laps = np.array([x[2] for x in lid_series], dtype=np.float64)
            lid_p75 = float(np.percentile(lids, 75.0))
            closed_mask = lids < (0.45 * lid_p75)
            open_laps = laps[~closed_mask]
            closed_laps = laps[closed_mask]
            if open_laps.size > 0 and closed_laps.size > 0:
                blink_lap_ratio = float(np.median(closed_laps) / max(float(np.median(open_laps)), 1e-6))

            cur_run = 0
            max_run = 0
            for is_c in closed_mask:
                if is_c:
                    cur_run += 1
                else:
                    if cur_run > 0:
                        blink_events += 1
                        max_run = max(max_run, cur_run)
                        cur_run = 0
            if cur_run > 0:
                blink_events += 1
                max_run = max(max_run, cur_run)
            max_blink_ms = (max_run * max(1, sample_stride) / fps) * 1000.0

        g3_failures: list[str] = []
        teeth_mean = float(np.mean(teeth_vals)) if teeth_vals else None
        teeth_ok = (teeth_mean >= G3_MIN_TEETH_GT140_FRAC) if teeth_mean is not None else None
        if teeth_ok is False:
            g3_failures.append(
                f"g3_teeth_visibility_low ({teeth_mean:.3f} < {G3_MIN_TEETH_GT140_FRAC:.2f})"
            )

        seal_med = float(np.median(seal_gaps)) if seal_gaps else None
        seal_max = float(np.max(seal_gaps)) if seal_gaps else None
        seal_ok = (seal_med <= G3_MAX_BILABIAL_GAP_NORM) if seal_med is not None else None
        if seal_ok is False:
            g3_failures.append(
                f"g3_bilabial_gap_open (median={seal_med:.4f} > {G3_MAX_BILABIAL_GAP_NORM:.3f})"
            )

        blink_dur_ok = (
            (max_blink_ms <= G3_MAX_BLINK_DURATION_MS) if max_blink_ms is not None else None
        )
        if blink_dur_ok is False:
            g3_failures.append(
                f"g3_blink_stall_exceeded ({max_blink_ms:.1f} ms > {G3_MAX_BLINK_DURATION_MS:.0f} ms)"
            )

        blink_smear = bool(blink_lap_ratio is not None and blink_lap_ratio < G3_MIN_BLINK_LAP_RATIO)
        if blink_smear:
            g3_failures.append(
                f"g3_blink_lid_smear_collapse (blink_eye_lap_ratio={blink_lap_ratio:.3f} < {G3_MIN_BLINK_LAP_RATIO:.2f})"
            )

        g3 = G3OralEyelidResult(
            passed=len(g3_failures) == 0,
            teeth_gt140_frac=round(teeth_mean, 4) if teeth_mean is not None else None,
            teeth_frames_evaluated=len(teeth_vals),
            teeth_passed=teeth_ok,
            bilabial_gap_norm_median=round(seal_med, 5) if seal_med is not None else None,
            bilabial_gap_norm_max=round(seal_max, 5) if seal_max is not None else None,
            bilabial_frames_evaluated=len(seal_gaps),
            bilabial_passed=seal_ok,
            max_blink_duration_ms=round(max_blink_ms, 1) if max_blink_ms is not None else None,
            blink_events_detected=blink_events,
            blink_duration_passed=blink_dur_ok,
            blink_eye_lap_ratio=round(blink_lap_ratio, 4) if blink_lap_ratio is not None else None,
            blink_smear_detected=blink_smear,
            failure_reasons=g3_failures,
        )

        g4_failures: list[str] = []
        wall_mae = float(np.mean(wall_maes)) if wall_maes else None
        wall_bias = (
            [round(float(v), 3) for v in np.mean(np.asarray(wall_biases), axis=0)]
            if wall_biases
            else None
        )
        wall_std = float(np.std(wall_grays)) if len(wall_grays) >= 2 else None
        wall_ok = (wall_mae <= G4_MAX_WALL_HALO_MAE) if wall_mae is not None else None
        if wall_ok is False:
            g4_failures.append(
                f"g4_outer_wall_halo_exceeded (mae={wall_mae:.3f} > {G4_MAX_WALL_HALO_MAE:.1f})"
            )

        src_cstep = measure_collar_seam_step(source_rgb, src_obs)
        cand_cstep = float(np.percentile(collar_steps, 95.0)) if collar_steps else None
        c_excess = (
            max(0.0, cand_cstep - src_cstep)
            if (cand_cstep is not None and src_cstep is not None)
            else None
        )
        collar_seam = bool(c_excess is not None and c_excess > G4_MAX_COLLAR_SEAM_EXCESS)
        if collar_seam:
            g4_failures.append(
                f"g4_collar_seam_discontinuity (excess={c_excess:.2f} > {G4_MAX_COLLAR_SEAM_EXCESS:.1f})"
            )

        g4 = G4BackgroundCollarResult(
            passed=len(g4_failures) == 0,
            outer_wall_halo_mae=round(wall_mae, 3) if wall_mae is not None else None,
            outer_wall_bias_rgb=wall_bias,
            outer_wall_temporal_std=round(wall_std, 3) if wall_std is not None else None,
            wall_passed=wall_ok,
            collar_seam_step_candidate=round(cand_cstep, 2) if cand_cstep is not None else None,
            collar_seam_step_source=round(src_cstep, 2) if src_cstep is not None else None,
            collar_seam_excess=round(c_excess, 2) if c_excess is not None else None,
            collar_seam_detected=collar_seam,
            failure_reasons=g4_failures,
        )

        overall = bool(g1.passed and g2.passed and g3.passed and g4.passed)
        return VisualGateReport(
            candidate_name=cname,
            input_kind="video_mp4",
            input_path=str(vpath),
            source_still_path=str(source_still_path),
            room_plate_path=str(room_plate_path) if room_plate_path is not None else None,
            overall_g1_g4_passed=overall,
            g1_micro_texture=g1,
            g2_catchlight_mobility=g2,
            g3_oral_eyelid=g3,
            g4_background_collar=g4,
            frames_analyzed=frames_analyzed,
            detection_failures=det_failures,
        )
    finally:
        if own_analyzer and isinstance(active, MediaPipeCPUFaceAnalyzer):
            active.close()


def render_visual_gates_markdown(reports: Sequence[VisualGateReport]) -> str:
    """Render concise Markdown summary of Stage-2 G1–G4 visual gate evaluations."""
    lines: list[str] = [
        "# Stage-2 Visual Gate Evaluation Report (`G1–G4`)",
        "",
        "| Candidate | Kind | Overall | G1 Cheek / Eye Ret (%) | G2 Catchlight R² (SH0 Static?) | G3 Teeth>140 / Seal Gap / Blink Ratio | G4 Wall MAE / Collar Seam |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in reports:
        g1 = r.g1_micro_texture
        g2 = r.g2_catchlight_mobility
        g3 = r.g3_oral_eyelid
        g4 = r.g4_background_collar
        g1_s = f"{'PASS' if g1.passed else 'FAIL'} ({g1.cheek_retention_pct:.1f}% / {g1.eye_retention_pct:.1f}%)"
        g2_s = f"{'PASS' if g2.passed else 'FAIL'} (R²={g2.mean_r2:.3f}, static={g2.static_sh0_glint_detected})"
        g3_s = f"{'PASS' if g3.passed else 'FAIL'} ({g3.teeth_gt140_frac} / {g3.bilabial_gap_norm_median} / {g3.blink_eye_lap_ratio})"
        g4_s = f"{'PASS' if g4.passed else 'FAIL'} ({g4.outer_wall_halo_mae} / seam={g4.collar_seam_detected})"
        ov = "**PASS**" if r.overall_g1_g4_passed else "**FAIL**"
        lines.append(f"| `{r.candidate_name}` | `{r.input_kind}` | {ov} | {g1_s} | {g2_s} | {g3_s} | {g4_s} |")

    lines.append("")
    for r in reports:
        all_fail = (
            r.g1_micro_texture.failure_reasons
            + r.g2_catchlight_mobility.failure_reasons
            + r.g3_oral_eyelid.failure_reasons
            + r.g4_background_collar.failure_reasons
        )
        lines.append(f"## `{r.candidate_name}` (`{r.input_path}`)")
        if not all_fail:
            lines.append("- All G1–G4 gates **PASSED**.")
        else:
            for f in all_fail:
                lines.append(f"- `{f}`")
        lines.append("")
    return "\n".join(lines)
