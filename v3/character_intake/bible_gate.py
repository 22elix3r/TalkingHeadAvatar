"""Automated Photo Bible Consistency Gate (V3.5 Stage 1D — P1.1).

Audits any incoming set of fictional adult stills plus optional clean room plate on
100% pure CPU (MediaPipe Face Landmarker 0.10.33, OpenCV, NumPy, SciPy) and classifies
the pack into Regime 0 (<=1 passing still), Regime 1 (3-5 neutral multi-view or partial),
or Regime 2 (>=12 consistent multi-view + multi-expression stills).

CLI:
    python3 -m v3.character_intake.bible_gate <pack_dir> --out-dir <out>
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .landmarker import (
    BONY_MEDIAL_ANCHORS,
    CANONICAL_OUTER_CANTHUS_MM,
    DEFAULT_LANDMARKER_PATH,
    LM_FOREHEAD_MID,
    LM_FOREHEAD_TOP,
    LM_INNER_MOUTH_RING,
    LM_LEFT_CHEEK_OUTER,
    LM_LEFT_LID_BOT,
    LM_MOUTH_LEFT,
    LM_MOUTH_RIGHT,
    LM_NOSE_BRIDGE,
    LM_RIGHT_CHEEK_OUTER,
    LM_RIGHT_LID_BOT,
    RIGID_CRANIAL_ANCHORS,
    FaceAnalyzer,
    FaceObservation,
    MediaPipeCPUFaceAnalyzer,
    ciede2000,
    read_image_rgb,
    rgb_u8_to_cie_lab,
    sha256_file,
    umeyama_procrustes,
)

# Hard P1.1 Gate Thresholds (docs/v3/convergence/PERFORMANCE_DATA.md §5 & §8)
MAX_SHAPE_RESIDUAL_MM = 1.5
MAX_EYE_SPAN_FOCAL_DRIFT_PCT = 2.0
MAX_SKIN_DELTA_E = 4.0
MAX_PLATE_EXPOSURE_BIAS_GRAY = 1.0
MAX_HAIRLINE_SHIFT_FRAC = 0.045
MAX_DENTAL_ARCH_SPREAD_REL = 0.12
DUPLICATE_CORR_THRESHOLD = 0.992

SUPPORTED_IMAGE_SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})

ALL_COVERAGE_STATES: tuple[str, ...] = (
    "neutral_frontal",
    "yaw_left",
    "yaw_right",
    "pitch_up",
    "pitch_down",
    "open_smile_teeth",
    "wide_vowel_a",
    "rounded_u",
    "bilabial_seal",
    "closed_blink",
    "brow_raise",
    "brow_furrow",
    "asymmetric_listen",
    "room_plate",
)

REGIME_2_REQUIRED_STATES: tuple[str, ...] = (
    "neutral_frontal",
    "yaw_left",
    "yaw_right",
    "open_smile_teeth",
    "closed_blink",
)

REGIME_2_OPTIONAL_EXPRESSION_POOL: tuple[str, ...] = (
    "wide_vowel_a",
    "rounded_u",
    "bilabial_seal",
    "brow_raise",
    "brow_furrow",
    "asymmetric_listen",
)

# Independent expression blendshapes used to detect Kramer (2026) hyper-prototypical saturation
KRAMER_SATURATION_GROUPS: dict[str, tuple[str, ...]] = {
    "smile": ("mouthSmileLeft", "mouthSmileRight"),
    "jaw": ("jawOpen",),
    "brow_up": ("browInnerUp", "browOuterUpLeft", "browOuterUpRight"),
    "brow_down": ("browDownLeft", "browDownRight"),
    "cheek": ("cheekSquintLeft", "cheekSquintRight"),
    "nose": ("noseSneerLeft", "noseSneerRight"),
    "mouth_stretch": ("mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight"),
}


@dataclass
class StillAuditRecord:
    """Complete per-still P1.1 audit record."""

    filename: str
    path: str
    sha256: str
    width: int
    height: int
    role: str  # "character" | "room_plate" | "alpha_matte" | "duplicate" | "rejected"
    passed_character_gate: bool
    failure_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    duplicate_of: str | None = None

    # Pose & basic geometry
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None
    outer_canthus_span_px: float | None = None
    face_height_px: float | None = None
    lip_gap_norm: float | None = None
    mouth_width_norm: float | None = None
    lid_mean_norm: float | None = None

    # P1.1 Identity & geometric consistency
    shape_residual_mm: float | None = None
    eye_span_drift_pct: float | None = None
    focal_scale_drift_pct: float | None = None
    hairline_ratio: float | None = None
    hairline_shift_frac: float | None = None
    dental_arch_width_norm: float | None = None
    teeth_gt140_frac: float | None = None

    # P1.1 Photometric & room-plate consistency
    skin_lab_mean: list[float] | None = None
    skin_delta_e_vs_anchor: float | None = None
    skin_delta_e_max_pairwise: float | None = None
    skin_delta_e76_vs_anchor: float | None = None
    plate_bias_rgb: list[float] | None = None
    plate_bias_gray: float | None = None
    plate_wall_mae: float | None = None
    plate_consistent: bool | None = None

    # Coverage & anti-Kramer caricature
    coverage_states: list[str] = field(default_factory=list)
    kramer_caricature_flag: bool = False
    kramer_saturated_groups: int = 0
    kramer_peak_au: float | None = None
    cheek_lap_var_norm: float | None = None
    skin_texture_anomaly: str | None = None


@dataclass
class RoomPlateAudit:
    """Audit summary for the optional clean room backdrop plate."""

    present: bool
    path: str | None = None
    sha256: str | None = None
    width: int | None = None
    height: int | None = None
    faces_detected: int = 0
    plate_clean: bool = False
    alpha_matte_used: bool = False
    compared_stills: int = 0
    max_abs_gray_bias: float | None = None
    max_abs_channel_bias: float | None = None
    max_wall_mae: float | None = None
    mean_bias_rgb: list[float] | None = None
    exposure_consistent: bool | None = None
    failure_reasons: list[str] = field(default_factory=list)


@dataclass
class BibleGateReport:
    """Structured Photo Bible Consistency Gate (P1.1) output."""

    schema_version: int
    generated_at_utc: str
    pack_dir: str
    regime: str  # "Regime 0" | "Regime 1" | "Regime 2"
    regime_code: int  # 0 | 1 | 2
    branch_decision: str
    overall_ready_for_stage2: bool
    anchor_still: str | None
    total_images_scanned: int
    unique_character_stills: int
    passed_character_stills: int
    rejected_character_stills: int
    duplicate_stills: int
    thresholds: dict[str, float]
    observed_coverage_states: list[str]
    missing_coverage_states: list[str]
    room_plate_audit: RoomPlateAudit
    max_pairwise_skin_delta_e: float | None
    dental_arch_width_spread_rel: float | None
    passed_stills: list[StillAuditRecord]
    rejected_stills: list[StillAuditRecord]
    other_files: list[StillAuditRecord]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Feature Extraction Helpers (100% Pure CPU)
# ---------------------------------------------------------------------------


def _polygon_mask(shape_hw: tuple[int, int], pts_xy: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape_hw, dtype=np.uint8)
    poly = np.rint(pts_xy).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [poly], 255)
    return mask > 0


def measure_inner_mouth_teeth(rgb: np.ndarray, obs: FaceObservation) -> tuple[float, float | None]:
    """Measure bright dental pixel fraction (Y > 140) and upper dental arch width (normalized).

    Returns (teeth_gt140_frac, dental_arch_width_norm or None if teeth are not clearly visible).
    """
    h, w = rgb.shape[:2]
    pts = obs.landmarks_2d
    ring = pts[list(LM_INNER_MOUTH_RING)]
    mask = _polygon_mask((h, w), ring)
    n_pix = int(mask.sum())
    if n_pix < 16 or obs.lip_gap_norm < 0.025:
        return 0.0, None

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    vals = gray[mask]
    bright_mask = mask & (gray > 140)
    frac = float((vals > 140).mean())

    arch_width_norm: float | None = None
    if frac >= 0.10 and int(bright_mask.sum()) >= 12:
        # Restrict to upper 65% of inner mouth bounding box to isolate upper dental arch
        ys, xs = np.where(bright_mask)
        y_min = float(ring[:, 1].min())
        y_max = float(ring[:, 1].max())
        y_cut = y_min + 0.68 * max(y_max - y_min, 1.0)
        upper_xs = xs[ys <= y_cut]
        if upper_xs.size >= 8:
            span_px = float(np.percentile(upper_xs, 95) - np.percentile(upper_xs, 5))
            arch_width_norm = span_px / max(obs.outer_canthus_span_2d, 1e-6)
    return frac, arch_width_norm


def sample_neutral_skin_lab(rgb: np.ndarray, obs: FaceObservation) -> tuple[np.ndarray | None, float | None]:
    """Sample forehead + left/right cheek skin patches in CIE-Lab (trimmed for highlights/shadows).

    Also computes scale-normalized cheek Laplacian variance (at canonical 90 px outer-canthus span)
    to detect waxy/plastic over-smoothed skin or oversharpened ringing anomalies.
    """
    h, w = rgb.shape[:2]
    pts = obs.landmarks_2d
    span = max(obs.outer_canthus_span_2d, 1.0)

    # Three clean anatomical skin centers (forehead center, left cheek, right cheek)
    fh_c = 0.5 * (pts[LM_FOREHEAD_MID] + pts[LM_NOSE_BRIDGE])
    fh_c = np.array([fh_c[0], pts[LM_FOREHEAD_MID, 1] + 0.08 * span], dtype=np.float64)
    lc_c = 0.35 * pts[LM_LEFT_LID_BOT] + 0.30 * pts[LM_LEFT_CHEEK_OUTER] + 0.35 * pts[LM_MOUTH_LEFT]
    rc_c = 0.35 * pts[LM_RIGHT_LID_BOT] + 0.30 * pts[LM_RIGHT_CHEEK_OUTER] + 0.35 * pts[LM_MOUTH_RIGHT]

    half_w = max(4, int(round(0.14 * span)))
    half_h = max(4, int(round(0.11 * span)))

    # On larger yaw turns, keep only the camera-facing cheek + forehead to avoid foreshortened shadows
    centers: list[tuple[str, np.ndarray]] = [("forehead", fh_c)]
    if obs.yaw_deg >= -12.0:
        centers.append(("left_cheek", lc_c))
    if obs.yaw_deg <= 12.0:
        centers.append(("right_cheek", rc_c))

    lab_pixels: list[np.ndarray] = []
    cheek_lap_vars: list[float] = []

    # Scale image once to canonical 90 px canthus span (downscale only if larger; never upscale)
    scale = min(1.0, 90.0 / span)
    if scale < 0.99:
        rgb_norm = cv2.resize(
            rgb,
            (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        rgb_norm = rgb
    gray_norm = cv2.cvtColor(rgb_norm, cv2.COLOR_RGB2GRAY).astype(np.float32)

    for name, c in centers:
        x0 = max(0, int(round(c[0] - half_w)))
        x1 = min(w, int(round(c[0] + half_w)))
        y0 = max(0, int(round(c[1] - half_h)))
        y1 = min(h, int(round(c[1] + half_h)))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        patch = rgb[y0:y1, x0:x1]
        lab = rgb_u8_to_cie_lab(patch).reshape(-1, 3)
        # Trim top 15% specular highlights and bottom 15% deep shadows in L*
        L = lab[:, 0]
        lo, hi = np.percentile(L, [15.0, 85.0])
        keep = (L >= lo) & (L <= hi)
        if int(keep.sum()) >= 8:
            lab_pixels.append(lab[keep])
        else:
            lab_pixels.append(lab)

        if name != "forehead":
            nx0 = max(0, int(round(x0 * scale)))
            nx1 = min(gray_norm.shape[1], int(round(x1 * scale)))
            ny0 = max(0, int(round(y0 * scale)))
            ny1 = min(gray_norm.shape[0], int(round(y1 * scale)))
            if nx1 - nx0 >= 6 and ny1 - ny0 >= 6:
                cpatch = gray_norm[ny0:ny1, nx0:nx1]
                cheek_lap_vars.append(float(cv2.Laplacian(cpatch, cv2.CV_32F).var()))

    if not lab_pixels:
        return None, None
    all_lab = np.concatenate(lab_pixels, axis=0)
    median_lab = np.median(all_lab, axis=0)
    lap_norm = float(np.mean(cheek_lap_vars)) if cheek_lap_vars else None
    return median_lab, lap_norm


def measure_hairline_ratio(
    rgb: np.ndarray,
    obs: FaceObservation,
    skin_lab: np.ndarray | None,
) -> float | None:
    """Estimate vertical hairline-to-nasion distance normalized by face height on frontal stills.

    Walks upward from the mid-forehead skin anchor along a narrow vertical midline strip and
    locates the first sustained color jump (> 14 CIE76 ΔE from forehead skin) indicating the
    hairline transition. Returns None if image is non-frontal or crown is cropped.
    """
    if abs(obs.yaw_deg) > 12.0 or abs(obs.pitch_deg) > 10.0:
        return None
    if skin_lab is None:
        return None
    h, w = rgb.shape[:2]
    pts = obs.landmarks_2d
    cx = int(round(float(pts[LM_FOREHEAD_TOP, 0])))
    y_start = int(round(float(pts[LM_FOREHEAD_MID, 1])))
    y_nasion = float(pts[LM_NOSE_BRIDGE, 1])
    face_h = max(obs.face_height_px, 1.0)
    strip_hw = max(3, int(round(0.05 * obs.outer_canthus_span_2d)))

    x0 = max(0, cx - strip_hw)
    x1 = min(w, cx + strip_hw + 1)
    if x1 - x0 < 3 or y_start < 12:
        return None

    strip_rgb = rgb[: y_start + 1, x0:x1]
    strip_lab = rgb_u8_to_cie_lab(strip_rgb).mean(axis=1)  # (y_start+1, 3)
    dists = np.linalg.norm(strip_lab - skin_lab[None, :], axis=1)

    # Require 4 consecutive rows above ΔE threshold to ignore single freckles/strands
    run = 0
    hairline_y: int | None = None
    for y in range(y_start, 2, -1):
        if dists[y] > 14.0:
            run += 1
            if run >= 4:
                hairline_y = y + 3
                break
        else:
            run = 0
    if hairline_y is None or hairline_y <= 5:
        return None
    return float((y_nasion - float(hairline_y)) / face_h)


def compare_wall_against_plate(
    still_rgb: np.ndarray,
    plate_rgb: np.ndarray,
    obs: FaceObservation,
    alpha_matte: np.ndarray | None = None,
) -> tuple[list[float], float, float, int]:
    """Compare unmasked wall/backdrop regions of a still against the clean empty room plate.

    Uses the eroded background of `alpha_matte` when provided; otherwise automatically isolates
    safe outer-wall strips well clear of head, hair, and shoulders using detected face geometry.

    Returns (bias_rgb [R, G, B], mean_gray_bias, wall_mae, pixel_count).
    """
    h, w = still_rgb.shape[:2]
    if plate_rgb.shape[:2] != (h, w):
        plate = cv2.resize(plate_rgb, (w, h), interpolation=cv2.INTER_AREA)
    else:
        plate = plate_rgb

    mask: np.ndarray
    if alpha_matte is not None and alpha_matte.shape[:2] == (h, w):
        bg = (alpha_matte < 0.02).astype(np.uint8)
        # Erode away from subject hair/collar fringes by 17 px
        bg = cv2.erode(bg, np.ones((17, 17), np.uint8))
        mask = bg > 0
    else:
        mask = np.zeros((h, w), dtype=bool)
        pts = obs.landmarks_2d
        cx = float(pts[:, 0].mean())
        fw = max(float(pts[:, 0].max() - pts[:, 0].min()), obs.outer_canthus_span_2d * 1.4)
        y_top = max(4, int(round(0.05 * h)))
        y_bot = min(h - 4, int(round(0.60 * h)))
        x_left = max(10, int(round(cx - 1.8 * fw)))
        x_right = min(w - 10, int(round(cx + 1.8 * fw)))
        if x_left > 14:
            mask[y_top:y_bot, 10:x_left] = True
        if w - 10 - x_right > 14:
            mask[y_top:y_bot, x_right : w - 10] = True
        # Fallback to top corners if tight portrait crop leaves narrow side strips
        if int(mask.sum()) < 500:
            cw = max(16, int(round(0.14 * w)))
            ch = max(16, int(round(0.18 * h)))
            mask[4 : 4 + ch, 4 : 4 + cw] = True
            mask[4 : 4 + ch, w - 4 - cw : w - 4] = True

    if int(mask.sum()) < 64:
        return [0.0, 0.0, 0.0], 0.0, 0.0, 0

    diff = still_rgb[mask].astype(np.float32) - plate[mask].astype(np.float32)
    # Trim extreme 2% outlier pixels (e.g. stray hair tip in heuristic mode)
    l1 = np.abs(diff).mean(axis=1)
    cutoff = float(np.percentile(l1, 98.0))
    keep = l1 <= max(cutoff, 1.0)
    d_clean = diff[keep] if int(keep.sum()) >= 32 else diff

    bias_rgb = [float(x) for x in d_clean.mean(axis=0)]
    still_gray = cv2.cvtColor(still_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    plate_gray = cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gdiff = still_gray[mask] - plate_gray[mask]
    gdiff_clean = gdiff[keep] if int(keep.sum()) >= 32 else gdiff
    mean_gray_bias = float(gdiff_clean.mean())
    wall_mae = float(np.abs(d_clean).mean())
    return bias_rgb, mean_gray_bias, wall_mae, int(d_clean.shape[0])


def classify_coverage_states(
    obs: FaceObservation,
    teeth_gt140_frac: float,
) -> list[str]:
    """Classify observed anatomical & pose coverage states for a character still."""
    bs = obs.blendshapes
    states: list[str] = []

    yaw = obs.yaw_deg
    pitch = obs.pitch_deg
    roll = obs.roll_deg
    lip_gap = obs.lip_gap_norm
    lid_mean = obs.lid_mean_norm

    blink_l = bs.get("eyeBlinkLeft", 0.0)
    blink_r = bs.get("eyeBlinkRight", 0.0)
    smile_l = bs.get("mouthSmileLeft", 0.0)
    smile_r = bs.get("mouthSmileRight", 0.0)
    smile_max = max(smile_l, smile_r)
    smile_min = min(smile_l, smile_r)
    jaw_open = bs.get("jawOpen", 0.0)
    pucker = bs.get("mouthPucker", 0.0)
    funnel = bs.get("mouthFunnel", 0.0)
    press = max(bs.get("mouthPressLeft", 0.0), bs.get("mouthPressRight", 0.0))
    mouth_close = bs.get("mouthClose", 0.0)
    lip_roll = max(bs.get("mouthRollLower", 0.0), bs.get("mouthRollUpper", 0.0))
    brow_in = bs.get("browInnerUp", 0.0)
    brow_out_l = bs.get("browOuterUpLeft", 0.0)
    brow_out_r = bs.get("browOuterUpRight", 0.0)
    brow_down = max(bs.get("browDownLeft", 0.0), bs.get("browDownRight", 0.0))

    # Pose coverage (target ±15..25° yaw, detect from ±10° onward)
    if yaw <= -10.0:
        states.append("yaw_left")
    elif yaw >= 10.0:
        states.append("yaw_right")

    if pitch <= -7.0:
        states.append("pitch_up")
    elif pitch >= 7.0:
        states.append("pitch_down")

    # Closed blink
    is_blink = (blink_l >= 0.50 and blink_r >= 0.50) or (lid_mean <= 0.045)
    if is_blink:
        states.append("closed_blink")

    # Open smile with visible teeth (explicitly checking teeth > 140 luminance!)
    if smile_max >= 0.35 and lip_gap >= 0.035 and teeth_gt140_frac >= 0.12:
        states.append("open_smile_teeth")

    # Wide vowel /a/
    if (jaw_open >= 0.28 or lip_gap >= 0.11) and pucker < 0.35:
        states.append("wide_vowel_a")

    # Rounded /u/
    if pucker >= 0.32 or (funnel >= 0.32 and obs.mouth_width_norm < 0.52):
        states.append("rounded_u")

    # Active bilabial seal (distinct from resting neutral)
    if lip_gap <= 0.015 and (press >= 0.18 or mouth_close >= 0.22 or lip_roll >= 0.18):
        states.append("bilabial_seal")

    # Upper face expressions
    if brow_in >= 0.32 or max(brow_out_l, brow_out_r) >= 0.32:
        states.append("brow_raise")
    if brow_down >= 0.32:
        states.append("brow_furrow")

    # Asymmetric attentive listening (wry half-smile, asymmetric brow, or tilted closed-mouth listen)
    if (
        abs(smile_l - smile_r) >= 0.18
        or abs(brow_out_l - brow_out_r) >= 0.18
        or obs.brow_asym_norm >= 0.018
        or (abs(roll) >= 6.0 and lip_gap <= 0.035 and smile_min < 0.35)
    ):
        states.append("asymmetric_listen")

    # Neutral frontal anchor (allows gentle resting closed-lip warmth up to smile < 0.65
    # as long as lips stay closed, teeth are hidden, and smile is symmetric)
    if (
        abs(yaw) <= 7.0
        and abs(pitch) <= 7.0
        and lip_gap <= 0.035
        and teeth_gt140_frac < 0.08
        and not is_blink
        and smile_max < 0.65
        and abs(smile_l - smile_r) < 0.18
        and jaw_open < 0.20
        and brow_in < 0.30
        and brow_down < 0.30
        and pucker < 0.30
    ):
        states.append("neutral_frontal")

    return states


def check_kramer_caricature(
    obs: FaceObservation,
    cheek_lap_var_norm: float | None,
) -> tuple[bool, int, float, str | None, list[str]]:
    """Detect Kramer et al. (2026) hyper-prototypical caricature & plastic/oversharpened skin.

    Returns (flagged, saturated_group_count, peak_au, skin_texture_anomaly, reasons).
    """
    bs = obs.blendshapes
    reasons: list[str] = []

    group_peaks: dict[str, float] = {}
    for gname, keys in KRAMER_SATURATION_GROUPS.items():
        vals = [bs.get(k, 0.0) for k in keys]
        group_peaks[gname] = max(vals) if vals else 0.0

    saturated_groups = sum(1 for v in group_peaks.values() if v >= 0.85)
    high_groups = sum(1 for v in group_peaks.values() if v >= 0.72)
    peak_au = max(group_peaks.values()) if group_peaks else 0.0

    # 1. Simultaneous hyper-prototypical FAU saturation across >=3 independent groups
    if saturated_groups >= 3:
        reasons.append(
            f"kramer_caricature_fau_saturation ({saturated_groups} independent AU groups >= 0.85, peak={peak_au:.2f})"
        )
    elif peak_au >= 0.95 and high_groups >= 3:
        reasons.append(
            f"kramer_caricature_extreme_peak (peak={peak_au:.2f} with {high_groups} co-saturated groups >= 0.72)"
        )

    # 2. Cartoonish hyper-symmetry under simultaneous extreme smile + brow saturation
    smile_l, smile_r = bs.get("mouthSmileLeft", 0.0), bs.get("mouthSmileRight", 0.0)
    brow_l, brow_r = bs.get("browOuterUpLeft", 0.0), bs.get("browOuterUpRight", 0.0)
    if (
        min(smile_l, smile_r) >= 0.86
        and abs(smile_l - smile_r) < 0.015
        and min(brow_l, brow_r) >= 0.75
        and abs(brow_l - brow_r) < 0.015
    ):
        reasons.append("kramer_caricature_hyper_symmetric_extremes")

    # 3. Synthetic plastic/airbrushed or violently oversharpened skin texture anomaly
    # Calibrated at canonical 90 px canthus scale (master-720 cheek_lap_norm ~ 45-120;
    # airbrushed plastic skin drops < 8.0; extreme oversharpened ringing exceeds > 2200.0).
    texture_anomaly: str | None = None
    if cheek_lap_var_norm is not None:
        if cheek_lap_var_norm < 8.0:
            texture_anomaly = "plastic_airbrushed_skin"
            reasons.append(
                f"kramer_plastic_skin_anomaly (norm cheek lap_var={cheek_lap_var_norm:.1f} < 8.0)"
            )
        elif cheek_lap_var_norm > 2200.0:
            texture_anomaly = "oversharpened_synthetic_ringing"
            reasons.append(
                f"kramer_oversharpened_skin_anomaly (norm cheek lap_var={cheek_lap_var_norm:.1f} > 2200.0)"
            )

    return bool(reasons), saturated_groups, float(peak_au), texture_anomaly, reasons


def _thumbnail_signature(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
    small -= small.mean()
    norm = float(np.linalg.norm(small))
    return small / max(norm, 1e-12)


def _is_same_photo_duplicate(entry_a: Mapping[str, Any], entry_b: Mapping[str, Any]) -> bool:
    """Detect rescaled copies of the exact same single photograph (not locked-camera pose/expr views)."""
    corr = float(np.dot(entry_a["sig"], entry_b["sig"]))
    if corr < DUPLICATE_CORR_THRESHOLD:
        return False
    obs_a: FaceObservation = entry_a["obs"]
    obs_b: FaceObservation = entry_b["obs"]
    if (
        abs(obs_a.yaw_deg - obs_b.yaw_deg) > 1.0
        or abs(obs_a.pitch_deg - obs_b.pitch_deg) > 1.0
        or abs(obs_a.roll_deg - obs_b.roll_deg) > 1.0
    ):
        return False
    if (
        abs(obs_a.lip_gap_norm - obs_b.lip_gap_norm) > 0.008
        or abs(obs_a.lid_mean_norm - obs_b.lid_mean_norm) > 0.015
    ):
        return False
    all_keys = set(obs_a.blendshapes) | set(obs_b.blendshapes)
    if all_keys:
        max_bs_diff = max(
            abs(obs_a.blendshapes.get(k, 0.0) - obs_b.blendshapes.get(k, 0.0)) for k in all_keys
        )
        if max_bs_diff > 0.06:
            return False
    # Confirm pixel-level equivalence at the smaller image's native resolution (exact test for
    # a rescaled copy, preserving high-frequency skin texture & hairline differences).
    ga_full = cv2.cvtColor(entry_a["rgb"], cv2.COLOR_RGB2GRAY)
    gb_full = cv2.cvtColor(entry_b["rgb"], cv2.COLOR_RGB2GRAY)
    th = min(ga_full.shape[0], gb_full.shape[0])
    tw = min(ga_full.shape[1], gb_full.shape[1])
    g_a = (
        cv2.resize(ga_full, (tw, th), interpolation=cv2.INTER_AREA)
        if ga_full.shape != (th, tw)
        else ga_full
    )
    g_b = (
        cv2.resize(gb_full, (tw, th), interpolation=cv2.INTER_AREA)
        if gb_full.shape != (th, tw)
        else gb_full
    )
    abs_diff = np.abs(g_a.astype(np.float32) - g_b.astype(np.float32))
    if float(abs_diff.mean()) >= 2.0 or float(np.percentile(abs_diff, 99.5)) >= 10.0:
        return False
    # Check rigid landmark constellation similarity (mm)
    sa = CANONICAL_OUTER_CANTHUS_MM / max(obs_a.outer_canthus_span_3d, 1e-6)
    sb = CANONICAL_OUTER_CANTHUS_MM / max(obs_b.outer_canthus_span_3d, 1e-6)
    rms, sc, _, _ = umeyama_procrustes(
        obs_a.landmarks_3d[list(RIGID_CRANIAL_ANCHORS)] * sa,
        obs_b.landmarks_3d[list(RIGID_CRANIAL_ANCHORS)] * sb,
        with_scale=True,
    )
    return rms < 0.6 and abs(sc - 1.0) < 0.015


def _is_alpha_matte_name(path: Path) -> bool:
    stem = path.stem.lower()
    return any(tok in stem for tok in ("alpha", "matte", "mask", "trimap"))


def _is_plate_name(path: Path) -> bool:
    stem = path.stem.lower()
    return any(tok in stem for tok in ("plate", "backdrop", "background", "room_bg", "empty_room"))


# ---------------------------------------------------------------------------
# Main Photo Bible Consistency Gate Engine
# ---------------------------------------------------------------------------


def audit_photo_bible(
    pack_dir: Path,
    *,
    analyzer: FaceAnalyzer | None = None,
    landmarker_path: Path = DEFAULT_LANDMARKER_PATH,
    explicit_files: Sequence[Path] | None = None,
    explicit_plate: Path | None = None,
    explicit_alpha: Path | None = None,
    deduplicate: bool = True,
) -> BibleGateReport:
    """Run the full P1.1 Photo Bible Consistency Gate on a directory or list of stills."""
    pack_path = Path(pack_dir)
    if explicit_files is not None:
        candidate_paths = sorted(Path(p) for p in explicit_files)
    else:
        if not pack_path.is_dir():
            raise FileNotFoundError(f"Pack directory not found: {pack_path}")
        candidate_paths = sorted(
            p
            for p in pack_path.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        )

    own_analyzer = analyzer is None
    active_analyzer: FaceAnalyzer = (
        MediaPipeCPUFaceAnalyzer(model_path=landmarker_path) if own_analyzer else analyzer  # type: ignore[assignment]
    )

    try:
        return _run_audit_with_analyzer(
            pack_path=pack_path,
            candidate_paths=candidate_paths,
            analyzer=active_analyzer,
            explicit_plate=explicit_plate,
            explicit_alpha=explicit_alpha,
            deduplicate=deduplicate,
        )
    finally:
        if own_analyzer and isinstance(active_analyzer, MediaPipeCPUFaceAnalyzer):
            active_analyzer.close()


def _run_audit_with_analyzer(
    *,
    pack_path: Path,
    candidate_paths: list[Path],
    analyzer: FaceAnalyzer,
    explicit_plate: Path | None,
    explicit_alpha: Path | None,
    deduplicate: bool,
) -> BibleGateReport:
    plate_candidates: list[tuple[Path, np.ndarray, str]] = []
    alpha_matte_path: Path | None = explicit_alpha
    alpha_matte_arr: np.ndarray | None = None
    char_entries: list[dict[str, Any]] = []
    other_records: list[StillAuditRecord] = []

    if explicit_plate is not None and explicit_plate.is_file():
        prgb, _ = read_image_rgb(explicit_plate)
        plate_candidates.append((explicit_plate, prgb, sha256_file(explicit_plate)))

    for p in candidate_paths:
        if explicit_plate is not None and p.resolve() == explicit_plate.resolve():
            continue
        if explicit_alpha is not None and p.resolve() == explicit_alpha.resolve():
            continue

        if _is_alpha_matte_name(p):
            raw_a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if raw_a is not None and raw_a.ndim == 2:
                if alpha_matte_path is None:
                    alpha_matte_path = p
                    alpha_matte_arr = raw_a.astype(np.float32) / (
                        65535.0 if raw_a.dtype == np.uint16 else 255.0
                    )
                other_records.append(
                    StillAuditRecord(
                        filename=p.name,
                        path=str(p),
                        sha256=sha256_file(p),
                        width=int(raw_a.shape[1]),
                        height=int(raw_a.shape[0]),
                        role="alpha_matte",
                        passed_character_gate=False,
                    )
                )
                continue

        rgb, alpha = read_image_rgb(p)
        digest = sha256_file(p)
        obs = analyzer.detect(rgb)

        if obs is None:
            if _is_plate_name(p) or explicit_plate is None:
                plate_candidates.append((p, rgb, digest))
            else:
                other_records.append(
                    StillAuditRecord(
                        filename=p.name,
                        path=str(p),
                        sha256=digest,
                        width=int(rgb.shape[1]),
                        height=int(rgb.shape[0]),
                        role="rejected",
                        passed_character_gate=False,
                        failure_reasons=["no_face_detected"],
                    )
                )
            continue

        if _is_plate_name(p):
            # A file explicitly named plate contained a face!
            plate_candidates.append((p, rgb, digest))
            other_records.append(
                StillAuditRecord(
                    filename=p.name,
                    path=str(p),
                    sha256=digest,
                    width=int(rgb.shape[1]),
                    height=int(rgb.shape[0]),
                    role="room_plate",
                    passed_character_gate=False,
                    failure_reasons=["room_plate_contains_face"],
                )
            )
            continue

        char_entries.append(
            {
                "path": p,
                "rgb": rgb,
                "alpha": alpha,
                "sha256": digest,
                "obs": obs,
                "sig": _thumbnail_signature(rgb),
            }
        )

    # Load explicit alpha if provided
    if explicit_alpha is not None and explicit_alpha.is_file() and alpha_matte_arr is None:
        raw_a = cv2.imread(str(explicit_alpha), cv2.IMREAD_UNCHANGED)
        if raw_a is not None:
            if raw_a.ndim == 3:
                raw_a = raw_a[:, :, 0]
            alpha_matte_arr = raw_a.astype(np.float32) / (
                65535.0 if raw_a.dtype == np.uint16 else 255.0
            )

    # Choose canonical room plate (prefer explicit, then 1280x720 match to stills, then first clean plate)
    selected_plate: tuple[Path, np.ndarray, str] | None = None
    if plate_candidates:
        if explicit_plate is not None:
            selected_plate = plate_candidates[0]
        else:
            # Prefer plate matching target 1280x720 or matching primary character resolution
            target_shapes = {(e["rgb"].shape[0], e["rgb"].shape[1]) for e in char_entries}
            ranked = sorted(
                plate_candidates,
                key=lambda item: (
                    0 if (item[1].shape[0], item[1].shape[1]) == (720, 1280) else 1,
                    0 if (item[1].shape[0], item[1].shape[1]) in target_shapes else 1,
                    item[0].name,
                ),
            )
            selected_plate = ranked[0]
            for extra_p, extra_rgb, extra_sha in ranked[1:]:
                other_records.append(
                    StillAuditRecord(
                        filename=extra_p.name,
                        path=str(extra_p),
                        sha256=extra_sha,
                        width=int(extra_rgb.shape[1]),
                        height=int(extra_rgb.shape[0]),
                        role="duplicate",
                        passed_character_gate=False,
                        duplicate_of=selected_plate[0].name,
                        warnings=["additional_room_plate_copy_ignored"],
                    )
                )

    # Deduplicate rescaled copies of the exact same still (e.g., master.png + master-720.png)
    # Prefer 1280x720 match to selected plate, then higher resolution, then lexicographic name.
    plate_shape = (
        (selected_plate[1].shape[0], selected_plate[1].shape[1])
        if selected_plate is not None
        else (720, 1280)
    )
    char_entries.sort(
        key=lambda e: (
            0 if (e["rgb"].shape[0], e["rgb"].shape[1]) == plate_shape else 1,
            -int(e["rgb"].shape[0] * e["rgb"].shape[1]),
            e["path"].name,
        )
    )

    unique_entries: list[dict[str, Any]] = []
    duplicate_records: list[StillAuditRecord] = []
    for entry in char_entries:
        dup_parent: str | None = None
        if deduplicate:
            for kept in unique_entries:
                if _is_same_photo_duplicate(entry, kept):
                    dup_parent = kept["path"].name
                    break
        if dup_parent is not None:
            duplicate_records.append(
                StillAuditRecord(
                    filename=entry["path"].name,
                    path=str(entry["path"]),
                    sha256=entry["sha256"],
                    width=int(entry["rgb"].shape[1]),
                    height=int(entry["rgb"].shape[0]),
                    role="duplicate",
                    passed_character_gate=False,
                    duplicate_of=dup_parent,
                    failure_reasons=[f"duplicate_of:{dup_parent}"],
                )
            )
        else:
            unique_entries.append(entry)

    # Extract per-still local features (teeth, skin Lab, hairline, coverage, Kramer check)
    for entry in unique_entries:
        obs: FaceObservation = entry["obs"]
        rgb: np.ndarray = entry["rgb"]
        teeth_frac, arch_w = measure_inner_mouth_teeth(rgb, obs)
        skin_lab, cheek_lap_norm = sample_neutral_skin_lab(rgb, obs)
        hairline_ratio = measure_hairline_ratio(rgb, obs, skin_lab)
        cov = classify_coverage_states(obs, teeth_frac)
        k_flag, k_groups, k_peak, tex_anom, k_reasons = check_kramer_caricature(
            obs, cheek_lap_norm
        )
        entry.update(
            {
                "teeth_frac": teeth_frac,
                "arch_w": arch_w,
                "skin_lab": skin_lab,
                "cheek_lap_norm": cheek_lap_norm,
                "hairline_ratio": hairline_ratio,
                "coverage": cov,
                "kramer_flag": k_flag,
                "kramer_groups": k_groups,
                "kramer_peak": k_peak,
                "tex_anom": tex_anom,
                "kramer_reasons": k_reasons,
            }
        )

    # Select robust consensus anchor still (prefer non-caricature neutral_frontal medoid with
    # minimal median pairwise cranial Procrustes residual + skin ΔE so a single defective still
    # can never hijack the pack reference).
    anchor_entry: dict[str, Any] | None = None
    if len(unique_entries) == 1:
        anchor_entry = unique_entries[0]
    elif len(unique_entries) > 1:
        n_u_anc = len(unique_entries)
        rigids = [
            e["obs"].landmarks_3d[list(RIGID_CRANIAL_ANCHORS)]
            * (CANONICAL_OUTER_CANTHUS_MM / max(e["obs"].outer_canthus_span_3d, 1e-6))
            for e in unique_entries
        ]
        pair_cost = np.zeros((n_u_anc, n_u_anc), dtype=np.float64)
        for i in range(n_u_anc):
            for j in range(i + 1, n_u_anc):
                rms_ij, sc_ij, _, _ = umeyama_procrustes(rigids[i], rigids[j], with_scale=True)
                de_ij = (
                    ciede2000(unique_entries[i]["skin_lab"], unique_entries[j]["skin_lab"])
                    if (unique_entries[i]["skin_lab"] is not None and unique_entries[j]["skin_lab"] is not None)
                    else 0.0
                )
                c_ij = rms_ij + 30.0 * abs(sc_ij - 1.0) + 0.25 * de_ij
                pair_cost[i, j] = c_ij
                pair_cost[j, i] = c_ij

        def _anchor_rank(idx_e: tuple[int, dict[str, Any]]) -> tuple[int, int, float, float]:
            i, e = idx_e
            obs: FaceObservation = e["obs"]
            kram = 1 if e["kramer_flag"] else 0
            is_nf = 0 if "neutral_frontal" in e["coverage"] else 1
            med_cost = float(np.median(pair_cost[i]))
            pose_score = abs(obs.yaw_deg) + abs(obs.pitch_deg) + 100.0 * obs.lip_gap_norm
            return (kram, is_nf, round(med_cost, 2), pose_score)

        _, anchor_entry = min(enumerate(unique_entries), key=_anchor_rank)

    # Compute cross-still references from anchor (Procrustes 3D cranial shape, focal proxy, skin, hairline)
    anchor_rigid_mm: np.ndarray | None = None
    anchor_medial_mm: np.ndarray | None = None
    anchor_focal: float | None = None
    anchor_skin_lab: np.ndarray | None = None
    anchor_hairline: float | None = None

    if anchor_entry is not None:
        aobs: FaceObservation = anchor_entry["obs"]
        a_scale_mm = CANONICAL_OUTER_CANTHUS_MM / max(aobs.outer_canthus_span_3d, 1e-6)
        anchor_rigid_mm = aobs.landmarks_3d[list(RIGID_CRANIAL_ANCHORS)] * a_scale_mm
        anchor_medial_mm = aobs.landmarks_3d[list(BONY_MEDIAL_ANCHORS)] * a_scale_mm
        anchor_focal = aobs.focal_proxy
        anchor_skin_lab = anchor_entry["skin_lab"]
        anchor_hairline = anchor_entry["hairline_ratio"]

    # Pairwise CIE-Lab ΔE matrix across all unique character stills
    n_u = len(unique_entries)
    de_matrix = np.zeros((n_u, n_u), dtype=np.float64)
    for i in range(n_u):
        li = unique_entries[i]["skin_lab"]
        if li is None:
            continue
        for j in range(i + 1, n_u):
            lj = unique_entries[j]["skin_lab"]
            if lj is None:
                continue
            d = ciede2000(li, lj)
            de_matrix[i, j] = d
            de_matrix[j, i] = d

    # Cross-still upper dental arch width median (for dental width consistency check)
    dental_widths = [
        float(e["arch_w"]) for e in unique_entries if e["arch_w"] is not None
    ]
    dental_median = float(np.median(dental_widths)) if len(dental_widths) >= 2 else None
    dental_spread_rel: float | None = None
    if len(dental_widths) >= 2 and dental_median is not None and dental_median > 1e-6:
        dental_spread_rel = float((max(dental_widths) - min(dental_widths)) / dental_median)

    # Frontal hairline median fallback if anchor had cropped crown
    if anchor_hairline is None:
        hl_vals = [float(e["hairline_ratio"]) for e in unique_entries if e["hairline_ratio"] is not None]
        if hl_vals:
            anchor_hairline = float(np.median(hl_vals))

    # Room plate verification & per-still wall comparison
    plate_audit = RoomPlateAudit(present=selected_plate is not None)
    plate_rgb_arr: np.ndarray | None = None
    if selected_plate is not None:
        p_path, plate_rgb_arr, p_sha = selected_plate
        p_obs = analyzer.detect(plate_rgb_arr)
        plate_audit.path = str(p_path)
        plate_audit.sha256 = p_sha
        plate_audit.width = int(plate_rgb_arr.shape[1])
        plate_audit.height = int(plate_rgb_arr.shape[0])
        plate_audit.faces_detected = 0 if p_obs is None else 1
        plate_audit.plate_clean = p_obs is None
        if not plate_audit.plate_clean:
            plate_audit.failure_reasons.append("room_plate_contains_face")
            plate_audit.exposure_consistent = False
        other_records.append(
            StillAuditRecord(
                filename=p_path.name,
                path=str(p_path),
                sha256=p_sha,
                width=int(plate_rgb_arr.shape[1]),
                height=int(plate_rgb_arr.shape[0]),
                role="room_plate",
                passed_character_gate=False,
                coverage_states=["room_plate"] if plate_audit.plate_clean else [],
                failure_reasons=[] if plate_audit.plate_clean else ["room_plate_contains_face"],
            )
        )

    # Score every unique character still against P1.1 gates
    passed_records: list[StillAuditRecord] = []
    rejected_records: list[StillAuditRecord] = []
    plate_biases_rgb: list[list[float]] = []
    plate_biases_gray: list[float] = []
    plate_maes: list[float] = []

    for idx, entry in enumerate(unique_entries):
        obs = entry["obs"]
        rgb = entry["rgb"]
        failures: list[str] = []
        warnings: list[str] = []
        is_blink = "closed_blink" in entry["coverage"]

        # 1. Rigid Procrustes cranial shape residual (mm) & eye-spacing / focal drift (%)
        shape_rms_mm: float | None = None
        eye_span_drift_pct: float | None = None
        focal_drift_pct: float | None = None

        if anchor_rigid_mm is not None and anchor_medial_mm is not None:
            cand_scale_mm = CANONICAL_OUTER_CANTHUS_MM / max(obs.outer_canthus_span_3d, 1e-6)
            cand_rigid_mm = obs.landmarks_3d[list(RIGID_CRANIAL_ANCHORS)] * cand_scale_mm
            rms_full, sc_full, _, _ = umeyama_procrustes(
                cand_rigid_mm, anchor_rigid_mm, with_scale=True
            )
            if is_blink:
                # During tight eyelid closure, orbicularis pulls lateral canthi ~1-2% inward;
                # use bony medial orbital + nasal bridge anchors for eye/cranial scale consistency.
                cand_med_mm = obs.landmarks_3d[list(BONY_MEDIAL_ANCHORS)] * (
                    anchor_entry["obs"].inner_canthus_span_3d
                    / max(obs.inner_canthus_span_3d, 1e-6)
                    * (CANONICAL_OUTER_CANTHUS_MM / max(anchor_entry["obs"].outer_canthus_span_3d, 1e-6))
                )
                rms_med, sc_med, _, _ = umeyama_procrustes(
                    cand_med_mm, anchor_medial_mm, with_scale=True
                )
                shape_rms_mm = min(rms_full, rms_med)
                eye_span_drift_pct = abs(sc_med - 1.0) * 100.0
            else:
                shape_rms_mm = rms_full
                eye_span_drift_pct = abs(sc_full - 1.0) * 100.0

            if shape_rms_mm > MAX_SHAPE_RESIDUAL_MM:
                failures.append(
                    f"cranial_shape_residual_exceeded ({shape_rms_mm:.2f} mm > {MAX_SHAPE_RESIDUAL_MM:.1f} mm)"
                )
            if eye_span_drift_pct > MAX_EYE_SPAN_FOCAL_DRIFT_PCT:
                failures.append(
                    f"eye_spacing_scale_drift_exceeded ({eye_span_drift_pct:.2f}% > {MAX_EYE_SPAN_FOCAL_DRIFT_PCT:.1f}%)"
                )

            # Focal-length scale consistency across shots sharing camera framing / aspect ratio
            if anchor_focal is not None and obs.focal_proxy is not None:
                a_rgb = anchor_entry["rgb"]
                same_aspect = abs(
                    (rgb.shape[1] / max(rgb.shape[0], 1))
                    - (a_rgb.shape[1] / max(a_rgb.shape[0], 1))
                ) < 0.02
                if same_aspect and not is_blink:
                    focal_drift_pct = abs(obs.focal_proxy / anchor_focal - 1.0) * 100.0
                    if focal_drift_pct > MAX_EYE_SPAN_FOCAL_DRIFT_PCT:
                        failures.append(
                            f"focal_length_scale_drift_exceeded ({focal_drift_pct:.2f}% > {MAX_EYE_SPAN_FOCAL_DRIFT_PCT:.1f}%)"
                        )

        # 2. Neutral skin photometric ΔE (CIEDE2000 <= 4.0)
        de_anchor: float | None = None
        de76_anchor: float | None = None
        de_max_pair: float | None = None
        skin_lab = entry["skin_lab"]
        if skin_lab is not None and anchor_skin_lab is not None:
            de_anchor = ciede2000(skin_lab, anchor_skin_lab)
            de76_anchor = float(np.linalg.norm(skin_lab - anchor_skin_lab))
            de_max_pair = float(de_matrix[idx].max()) if n_u > 1 else 0.0
            if de_anchor > MAX_SKIN_DELTA_E:
                failures.append(
                    f"skin_photometric_delta_e_exceeded (dE00={de_anchor:.2f} > {MAX_SKIN_DELTA_E:.1f})"
                )

        # 3. Hairline vertical shift consistency (frontal stills)
        hl_shift: float | None = None
        if entry["hairline_ratio"] is not None and anchor_hairline is not None:
            hl_shift = abs(float(entry["hairline_ratio"]) - anchor_hairline)
            if hl_shift > MAX_HAIRLINE_SHIFT_FRAC:
                failures.append(
                    f"hairline_shift_detected (delta={hl_shift:.3f} > {MAX_HAIRLINE_SHIFT_FRAC:.3f} face_h)"
                )

        # 4. Upper dental arch width consistency
        if entry["arch_w"] is not None and dental_median is not None and dental_median > 1e-6:
            rel_dev = abs(float(entry["arch_w"]) - dental_median) / dental_median
            if rel_dev > MAX_DENTAL_ARCH_SPREAD_REL:
                failures.append(
                    f"dental_arch_width_inconsistent (dev={rel_dev * 100.0:.1f}% > {MAX_DENTAL_ARCH_SPREAD_REL * 100.0:.0f}%)"
                )

        # 5. Anti-Kramer caricature & synthetic skin anomaly
        if entry["kramer_flag"]:
            failures.extend(entry["kramer_reasons"])

        # 6. Room-plate wall exposure consistency check (> 1.0 gray level flagged explicitly)
        p_bias_rgb: list[float] | None = None
        p_bias_gray: float | None = None
        p_wall_mae: float | None = None
        p_consistent: bool | None = None
        if plate_rgb_arr is not None and plate_audit.plate_clean:
            use_alpha = (
                entry["alpha"]
                if entry["alpha"] is not None
                else (
                    alpha_matte_arr
                    if (alpha_matte_arr is not None and alpha_matte_arr.shape[:2] == rgb.shape[:2])
                    else None
                )
            )
            if use_alpha is not None:
                plate_audit.alpha_matte_used = True
            p_bias_rgb, p_bias_gray, p_wall_mae, n_wpx = compare_wall_against_plate(
                rgb, plate_rgb_arr, obs, alpha_matte=use_alpha
            )
            if n_wpx >= 64:
                plate_biases_rgb.append(p_bias_rgb)
                plate_biases_gray.append(p_bias_gray)
                plate_maes.append(p_wall_mae)
                max_ch_bias = max(abs(x) for x in p_bias_rgb)
                p_consistent = (
                    abs(p_bias_gray) <= MAX_PLATE_EXPOSURE_BIAS_GRAY
                    and max_ch_bias <= MAX_PLATE_EXPOSURE_BIAS_GRAY
                    and p_wall_mae <= MAX_PLATE_EXPOSURE_BIAS_GRAY
                )
                if not p_consistent:
                    warnings.append(
                        f"plate_exposure_mismatch (bias_rgb={[round(v, 2) for v in p_bias_rgb]}, "
                        f"gray_bias={p_bias_gray:+.2f}, wall_mae={p_wall_mae:.2f} > {MAX_PLATE_EXPOSURE_BIAS_GRAY:.1f})"
                    )

        passed = len(failures) == 0
        rec = StillAuditRecord(
            filename=entry["path"].name,
            path=str(entry["path"]),
            sha256=entry["sha256"],
            width=int(rgb.shape[1]),
            height=int(rgb.shape[0]),
            role="character",
            passed_character_gate=passed,
            failure_reasons=failures,
            warnings=warnings,
            yaw_deg=round(obs.yaw_deg, 2),
            pitch_deg=round(obs.pitch_deg, 2),
            roll_deg=round(obs.roll_deg, 2),
            outer_canthus_span_px=round(obs.outer_canthus_span_2d, 2),
            face_height_px=round(obs.face_height_px, 2),
            lip_gap_norm=round(obs.lip_gap_norm, 4),
            mouth_width_norm=round(obs.mouth_width_norm, 4),
            lid_mean_norm=round(obs.lid_mean_norm, 4),
            shape_residual_mm=round(shape_rms_mm, 3) if shape_rms_mm is not None else None,
            eye_span_drift_pct=round(eye_span_drift_pct, 3) if eye_span_drift_pct is not None else None,
            focal_scale_drift_pct=round(focal_drift_pct, 3) if focal_drift_pct is not None else None,
            hairline_ratio=round(float(entry["hairline_ratio"]), 4)
            if entry["hairline_ratio"] is not None
            else None,
            hairline_shift_frac=round(hl_shift, 4) if hl_shift is not None else None,
            dental_arch_width_norm=round(float(entry["arch_w"]), 4)
            if entry["arch_w"] is not None
            else None,
            teeth_gt140_frac=round(float(entry["teeth_frac"]), 4),
            skin_lab_mean=[round(float(x), 2) for x in skin_lab] if skin_lab is not None else None,
            skin_delta_e_vs_anchor=round(de_anchor, 3) if de_anchor is not None else None,
            skin_delta_e_max_pairwise=round(de_max_pair, 3) if de_max_pair is not None else None,
            skin_delta_e76_vs_anchor=round(de76_anchor, 3) if de76_anchor is not None else None,
            plate_bias_rgb=[round(v, 3) for v in p_bias_rgb] if p_bias_rgb is not None else None,
            plate_bias_gray=round(p_bias_gray, 3) if p_bias_gray is not None else None,
            plate_wall_mae=round(p_wall_mae, 3) if p_wall_mae is not None else None,
            plate_consistent=p_consistent,
            coverage_states=list(entry["coverage"]),
            kramer_caricature_flag=bool(entry["kramer_flag"]),
            kramer_saturated_groups=int(entry["kramer_groups"]),
            kramer_peak_au=round(float(entry["kramer_peak"]), 3),
            cheek_lap_var_norm=round(float(entry["cheek_lap_norm"]), 2)
            if entry["cheek_lap_norm"] is not None
            else None,
            skin_texture_anomaly=entry["tex_anom"],
        )
        if passed:
            passed_records.append(rec)
        else:
            rejected_records.append(rec)

    # Finalize room-plate summary
    if plate_biases_rgb:
        plate_audit.compared_stills = len(plate_biases_rgb)
        mean_rgb = np.mean(np.asarray(plate_biases_rgb, dtype=np.float64), axis=0)
        max_abs_gray = float(max(abs(v) for v in plate_biases_gray))
        max_abs_ch = float(max(abs(x) for row in plate_biases_rgb for x in row))
        max_mae = float(max(plate_maes))
        plate_audit.mean_bias_rgb = [round(float(v), 3) for v in mean_rgb]
        plate_audit.max_abs_gray_bias = round(max_abs_gray, 3)
        plate_audit.max_abs_channel_bias = round(max_abs_ch, 3)
        plate_audit.max_wall_mae = round(max_mae, 3)
        plate_audit.exposure_consistent = (
            max_abs_gray <= MAX_PLATE_EXPOSURE_BIAS_GRAY
            and max_abs_ch <= MAX_PLATE_EXPOSURE_BIAS_GRAY
            and max_mae <= MAX_PLATE_EXPOSURE_BIAS_GRAY
        )
        if not plate_audit.exposure_consistent:
            plate_audit.failure_reasons.append(
                f"plate_exposure_bias_exceeded (mean_rgb={[round(float(v), 2) for v in mean_rgb]}, "
                f"max_abs_gray={max_abs_gray:.2f}, max_wall_mae={max_mae:.2f} > {MAX_PLATE_EXPOSURE_BIAS_GRAY:.1f} gray levels)"
            )
    elif plate_audit.present and plate_audit.plate_clean:
        plate_audit.exposure_consistent = None

    # Pairwise max skin ΔE across passing stills
    passed_indices = [
        i for i, e in enumerate(unique_entries) if any(r.filename == e["path"].name for r in passed_records)
    ]
    max_pair_de: float | None = None
    if len(passed_indices) >= 2:
        sub = de_matrix[np.ix_(passed_indices, passed_indices)]
        max_pair_de = round(float(sub.max()), 3)
    elif len(passed_indices) == 1:
        max_pair_de = 0.0

    # Aggregate coverage states across passing stills + clean room plate
    observed_set: set[str] = set()
    for r in passed_records:
        observed_set.update(r.coverage_states)
    if plate_audit.present and plate_audit.plate_clean:
        observed_set.add("room_plate")
    observed_states = [s for s in ALL_COVERAGE_STATES if s in observed_set]
    missing_states = [s for s in ALL_COVERAGE_STATES if s not in observed_set]

    # Regime 0 / 1 / 2 Classification
    n_pass = len(passed_records)
    has_regime2_core = all(s in observed_set for s in REGIME_2_REQUIRED_STATES)
    n_opt_expr = sum(1 for s in REGIME_2_OPTIONAL_EXPRESSION_POOL if s in observed_set)

    if n_pass <= 1:
        regime = "Regime 0"
        regime_code = 0
        branch_decision = (
            "NO-GO (Regime 0: <=1 passing character still). Single closed-lip still cannot "
            "establish teeth, closed eyelids, dynamic creases, or ±12° ear parallax. Halt "
            "appearance parity claim and request a curated 12-24 still Character Bible + "
            "exposure-matched empty room plate."
        )
    elif n_pass >= 12 and has_regime2_core and n_opt_expr >= 2:
        regime = "Regime 2"
        regime_code = 2
        if plate_audit.present and plate_audit.exposure_consistent is False:
            branch_decision = (
                "CONDITIONAL PASS (Regime 2 stills passed, BLOCKED by room-plate exposure "
                "mismatch > 1.0 gray level). Re-match clean room plate exposure to unmasked "
                "still walls before Stage 2 bake-off."
            )
        elif not plate_audit.present:
            branch_decision = (
                "CONDITIONAL PASS (Regime 2 stills passed, missing clean empty room plate). "
                "Supply an exposure-matched empty room plate before Stage 2 bake-off."
            )
        else:
            branch_decision = (
                "GO (Regime 2: >=12 consistent multi-view + multi-expression stills + "
                "exposure-matched clean room plate). Cleared to enter Stage 2 Oracle-Motion "
                "bake-off (MS-UV3DGS-Dyadic vs MSSR-Avatar vs FLEX-1 A0)."
            )
    else:
        regime = "Regime 1"
        regime_code = 1
        missing_core = [s for s in REGIME_2_REQUIRED_STATES if s not in observed_set]
        if n_pass < 12:
            detail = f"{n_pass} passing stills (<12 required for Regime 2)"
        else:
            detail = (
                f"{n_pass} passing stills, but missing required Regime 2 expression/view "
                f"coverage: {missing_core}"
            )
        branch_decision = (
            f"PARTIAL (Regime 1: {detail}). Suitable for multi-view neutral 3DGS + optional "
            "anatomical dental arch only; dynamic creases/teeth/eyelids remain unverified until "
            "missing Character Bible coverage states are supplied."
        )

    overall_ready = bool(
        regime_code == 2
        and plate_audit.present
        and plate_audit.plate_clean
        and plate_audit.exposure_consistent is True
    )

    return BibleGateReport(
        schema_version=1,
        generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        pack_dir=str(pack_path),
        regime=regime,
        regime_code=regime_code,
        branch_decision=branch_decision,
        overall_ready_for_stage2=overall_ready,
        anchor_still=anchor_entry["path"].name if anchor_entry is not None else None,
        total_images_scanned=len(candidate_paths),
        unique_character_stills=len(unique_entries),
        passed_character_stills=len(passed_records),
        rejected_character_stills=len(rejected_records),
        duplicate_stills=len(duplicate_records),
        thresholds={
            "max_shape_residual_mm": MAX_SHAPE_RESIDUAL_MM,
            "max_eye_span_focal_drift_pct": MAX_EYE_SPAN_FOCAL_DRIFT_PCT,
            "max_skin_delta_e": MAX_SKIN_DELTA_E,
            "max_plate_exposure_bias_gray": MAX_PLATE_EXPOSURE_BIAS_GRAY,
            "max_hairline_shift_frac": MAX_HAIRLINE_SHIFT_FRAC,
            "max_dental_arch_spread_rel": MAX_DENTAL_ARCH_SPREAD_REL,
        },
        observed_coverage_states=observed_states,
        missing_coverage_states=missing_states,
        room_plate_audit=plate_audit,
        max_pairwise_skin_delta_e=max_pair_de,
        dental_arch_width_spread_rel=round(dental_spread_rel, 4)
        if dental_spread_rel is not None
        else None,
        passed_stills=passed_records,
        rejected_stills=rejected_records,
        other_files=duplicate_records + other_records,
    )


def render_bible_report_markdown(report: BibleGateReport) -> str:
    """Render human-readable P1.1 REPORT.md from a BibleGateReport."""
    lines: list[str] = [
        "# Photo Bible Consistency Gate Report (`P1.1`)",
        "",
        f"- **Generated (UTC):** `{report.generated_at_utc}`",
        f"- **Pack Directory:** `{report.pack_dir}`",
        f"- **Classification:** **`{report.regime}`** (`overall_ready_for_stage2={report.overall_ready_for_stage2}`)",
        f"- **Anchor Still:** `{report.anchor_still}`",
        f"- **Counts:** `{report.passed_character_stills}` passed / `{report.rejected_character_stills}` rejected / `{report.duplicate_stills}` duplicate(s) (`{report.total_images_scanned}` files scanned)",
        f"- **Max Pairwise Neutral Skin ΔE (CIEDE2000):** `{report.max_pairwise_skin_delta_e}` (gate `<= {report.thresholds['max_skin_delta_e']}`)",
        f"- **Upper Dental Arch Relative Spread:** `{report.dental_arch_width_spread_rel}` (gate `<= {report.thresholds['max_dental_arch_spread_rel']}`)",
        "",
        "## Branch Decision",
        "",
        f"> {report.branch_decision}",
        "",
        "## Room Plate Audit",
        "",
    ]
    pa = report.room_plate_audit
    if not pa.present:
        lines.append("- **Room plate:** **MISSING** (no empty backdrop image detected).")
    else:
        status = "PASS" if (pa.plate_clean and pa.exposure_consistent is True) else "FAIL"
        lines.extend(
            [
                f"- **Status:** **`{status}`** (`{pa.path}`)",
                f"- **Dimensions:** `{pa.width}x{pa.height}`, faces detected: `{pa.faces_detected}`, alpha matte used: `{pa.alpha_matte_used}`",
                f"- **Wall Mean Signed Bias RGB (still - plate):** `{pa.mean_bias_rgb}`",
                f"- **Max |Gray Bias|:** `{pa.max_abs_gray_bias}` gray levels (gate `<= {report.thresholds['max_plate_exposure_bias_gray']}`)",
                f"- **Max Wall MAE:** `{pa.max_wall_mae}` gray levels (gate `<= {report.thresholds['max_plate_exposure_bias_gray']}`)",
            ]
        )
        if pa.failure_reasons:
            lines.append("- **Plate Failure Reasons:**")
            for reason in pa.failure_reasons:
                lines.append(f"  - `{reason}`")

    lines.extend(["", "## Surface Coverage Checklist", ""])
    obs_set = set(report.observed_coverage_states)
    lines.append("| Coverage State | Status |")
    lines.append("|---|---|")
    for st in ALL_COVERAGE_STATES:
        mark = "OBSERVED" if st in obs_set else "MISSING"
        lines.append(f"| `{st}` | **{mark}** |")

    lines.extend(["", "## Passed Character Stills", ""])
    if not report.passed_stills:
        lines.append("_None._")
    else:
        lines.append(
            "| File | Yaw/Pitch/Roll (°) | Shape RMS (mm) | Eye/Focal Drift (%) | Skin ΔE00 | Teeth>140 | Plate Bias (gray) | Coverage | Warnings |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|---|")
        for r in report.passed_stills:
            pose = f"{r.yaw_deg:+.1f}/{r.pitch_deg:+.1f}/{r.roll_deg:+.1f}"
            drift = f"{r.eye_span_drift_pct} / {r.focal_scale_drift_pct}"
            cov = ", ".join(r.coverage_states) if r.coverage_states else "—"
            warn = "; ".join(r.warnings) if r.warnings else "—"
            lines.append(
                f"| `{r.filename}` | {pose} | {r.shape_residual_mm} | {drift} | "
                f"{r.skin_delta_e_vs_anchor} | {r.teeth_gt140_frac} | {r.plate_bias_gray} | {cov} | {warn} |"
            )

    lines.extend(["", "## Rejected Character Stills", ""])
    if not report.rejected_stills:
        lines.append("_None._")
    else:
        lines.append("| File | Yaw/Pitch/Roll (°) | Shape RMS (mm) | Eye/Focal Drift (%) | Skin ΔE00 | Failure Reasons |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for r in report.rejected_stills:
            pose = (
                f"{r.yaw_deg:+.1f}/{r.pitch_deg:+.1f}/{r.roll_deg:+.1f}"
                if r.yaw_deg is not None
                else "N/A"
            )
            drift = f"{r.eye_span_drift_pct} / {r.focal_scale_drift_pct}"
            reasons = "; ".join(r.failure_reasons)
            lines.append(
                f"| `{r.filename}` | {pose} | {r.shape_residual_mm} | {drift} | "
                f"{r.skin_delta_e_vs_anchor} | `{reasons}` |"
            )

    if report.other_files:
        lines.extend(["", "## Other Scanned Files (Room Plate / Alpha Matte / Duplicates)", ""])
        for r in report.other_files:
            extra = f" (duplicate of `{r.duplicate_of}`)" if r.duplicate_of else ""
            reasons = f" — `{'; '.join(r.failure_reasons)}`" if r.failure_reasons else ""
            lines.append(f"- `{r.filename}`: role=`{r.role}`, `{r.width}x{r.height}`{extra}{reasons}")

    lines.append("")
    return "\n".join(lines)


def write_bible_report(report: BibleGateReport, out_dir: Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "bible_report.json"
    md_path = out / "REPORT.md"
    json_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_bible_report_markdown(report), encoding="utf-8")
    return json_path, md_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="V3.5 Stage 1D Automated Photo Bible Consistency Gate (P1.1, pure CPU)."
    )
    parser.add_argument("pack_dir", type=Path, help="Directory containing candidate character stills (+ optional room plate).")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for bible_report.json and REPORT.md.")
    parser.add_argument("--plate", type=Path, default=None, help="Optional explicit path to empty room plate image.")
    parser.add_argument("--alpha", type=Path, default=None, help="Optional explicit path to subject alpha matte.")
    parser.add_argument(
        "--files",
        type=Path,
        nargs="*",
        default=None,
        help="Optional explicit list of still image paths instead of scanning all images in pack_dir.",
    )
    parser.add_argument(
        "--landmarker",
        type=Path,
        default=DEFAULT_LANDMARKER_PATH,
        help="Path to verified MediaPipe face_landmarker.task model.",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Disable automatic rescaled-duplicate detection.",
    )
    args = parser.parse_args(argv)

    report = audit_photo_bible(
        args.pack_dir,
        landmarker_path=args.landmarker,
        explicit_files=args.files,
        explicit_plate=args.plate,
        explicit_alpha=args.alpha,
        deduplicate=not args.no_dedup,
    )
    json_path, md_path = write_bible_report(report, args.out_dir)
    print(
        f"[bible_gate] {report.regime} | passed={report.passed_character_stills} "
        f"rejected={report.rejected_character_stills} duplicates={report.duplicate_stills} | "
        f"plate_consistent={report.room_plate_audit.exposure_consistent} | "
        f"report={json_path} md={md_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
