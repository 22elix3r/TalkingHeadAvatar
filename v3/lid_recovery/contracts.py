"""Typed contracts, constants, landmark topologies, and configuration for V3 offline lid recovery."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from v3 import REPO_ROOT

SCHEMA_VERSION: int = 1
PACKAGE_REVISION: str = "v3-lid-recovery-donor-v2"
EXPECTED_OCULAR_SCHEMA_VERSION: int = 1
EXPECTED_OCULAR_CADENCE_HZ: int = 25
PRESENTATION_RATE_HZ: int = 48_000
NATIVE_TICK_48K: int = PRESENTATION_RATE_HZ // EXPECTED_OCULAR_CADENCE_HZ  # 1,920 samples

DEFAULT_LANDMARKER_PATH: Path = (
    REPO_ROOT / "v3/.local/r1/portrait-tools/face_landmarker.task"
)
EXPECTED_LANDMARKER_SHA256: str = (
    "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
)

EYE_SIDES: tuple[str, str] = ("image_left", "image_right")

# Frame-level status codes
STATUS_RECONSTRUCTED_CORE: str = "reconstructed_stall_core"
STATUS_RECONSTRUCTED_SETTLE: str = "reconstructed_post_stall_settle"
STATUS_RETAINED_UNAFFECTED: str = "retained_unaffected"
STATUS_RETAINED_UNFLAGGED_BLINK: str = "retained_unflagged_blink"
STATUS_PROTECTED_DIRECTED: str = "protected_directed_closure"
STATUS_PROTECTED_EXPRESSIVE: str = "protected_expressive_closure"
STATUS_REFUSED_STALL: str = "refused_stall_passthrough"

# Structured refusal / diagnostic reason codes
REASON_UNTRUSTED_TARGET_GEOMETRY: str = "refused_untrusted_target_geometry"
REASON_LOW_TARGET_CONFIDENCE: str = "refused_low_target_confidence"
REASON_NO_VALID_DONORS: str = "refused_no_valid_donors"
REASON_POSE_MISMATCH: str = "refused_pose_mismatch"
REASON_GAZE_MISMATCH: str = "refused_gaze_mismatch"
REASON_CLOSURE_PHASE_MISMATCH: str = "refused_closure_phase_mismatch"
REASON_EXPRESSION_MISMATCH: str = "refused_expression_mismatch"
REASON_LIGHTING_MISMATCH: str = "refused_lighting_mismatch"
REASON_ANCHOR_GEOMETRY_ERROR: str = "refused_anchor_geometry_error"
REASON_LOW_FRAME_CONFIDENCE: str = "refused_low_frame_confidence"
REASON_LOW_SPAN_CONFIDENCE: str = "refused_low_span_confidence"
REASON_TRAJECTORY_FRAGMENTED: str = "refused_trajectory_fragmented"
REASON_BROW_CHEEK_INTRUSION: str = "refused_brow_cheek_intrusion"
REASON_SEAM_PHOTOMETRIC_MISMATCH: str = "refused_seam_photometric_mismatch"
REASON_EMPTY_MASK: str = "refused_empty_periocular_mask"

# Donor role labels
DONOR_ROLE_TRANSITIONAL_REOPENING: str = "transitional_reopening"
DONOR_ROLE_OPEN_BINOCULAR: str = "open_binocular"


class LidRecoveryError(RuntimeError):
    """Base error for the experimental offline eyelid recovery pipeline."""


class TraceSchemaError(LidRecoveryError):
    """Raised when an input ocular_25hz.jsonl trace violates expected schema or numeric bounds."""


class AlignmentError(LidRecoveryError):
    """Raised when video, ocular trace, and optional run.json fail strict alignment checks."""


class AssetVerificationError(LidRecoveryError):
    """Raised when a pinned local MediaPipe landmarker asset is missing or fails SHA-256."""


@dataclass(frozen=True)
class EyeTopology:
    """MediaPipe 478-landmark topology for one eye plus adjacent brow/cheek protection bounds.

    Both ``upper_lid`` and ``lower_lid`` are ordered strictly left-to-right in image coordinates.
    """

    side: str
    anatomical_side: str
    outer_canthus: int
    inner_canthus: int
    leftmost_canthus: int
    rightmost_canthus: int
    upper_lid: tuple[int, ...]
    lower_lid: tuple[int, ...]
    iris_center: int
    iris_ring: tuple[int, int, int, int]
    brow_upper: tuple[int, ...]
    brow_lower: tuple[int, ...]
    brow_primary: tuple[int, int, int]
    cheek_anchor: int


EYE_TOPOLOGIES: dict[str, EyeTopology] = {
    "image_left": EyeTopology(
        side="image_left",
        anatomical_side="right",
        outer_canthus=33,
        inner_canthus=133,
        leftmost_canthus=33,
        rightmost_canthus=133,
        upper_lid=(33, 246, 161, 160, 159, 158, 157, 173, 133),
        lower_lid=(33, 7, 163, 144, 145, 153, 154, 155, 133),
        iris_center=468,
        iris_ring=(469, 470, 471, 472),
        brow_upper=(70, 63, 105, 66, 107),
        brow_lower=(46, 53, 52, 65, 55),
        brow_primary=(70, 105, 107),
        cheek_anchor=118,
    ),
    "image_right": EyeTopology(
        side="image_right",
        anatomical_side="left",
        outer_canthus=263,
        inner_canthus=362,
        leftmost_canthus=362,
        rightmost_canthus=263,
        upper_lid=(362, 398, 384, 385, 386, 387, 388, 466, 263),
        lower_lid=(362, 382, 381, 380, 374, 373, 390, 249, 263),
        iris_center=473,
        iris_ring=(474, 475, 476, 477),
        brow_upper=(336, 296, 334, 293, 300),
        brow_lower=(285, 295, 282, 283, 276),
        brow_primary=(336, 334, 300),
        cheek_anchor=347,
    ),
}

# Stable bony / upper-face rigid anchors OUTSIDE moving lids, brows, cheeks, and jaw.
# Each entry is (landmark_index, irls_weight).
RIGID_ORBITAL_ANCHORS: tuple[tuple[int, float], ...] = (
    (33, 3.5),   # image-left outer canthus
    (133, 3.5),  # image-left inner canthus
    (362, 3.5),  # image-right inner canthus
    (263, 3.5),  # image-right outer canthus
    (168, 2.0),  # glabella / nasal bridge
    (6, 1.8),    # upper nasal dorsum
    (197, 1.4),  # mid nasal dorsum
    (5, 1.0),    # lower nasal dorsum
    (1, 0.7),    # nose tip (lower weight)
    (10, 0.5),   # forehead center
    (234, 0.4),  # image-left temple
    (454, 0.4),  # image-right temple
)

RIGID_ANCHOR_INDICES: tuple[int, ...] = tuple(idx for idx, _ in RIGID_ORBITAL_ANCHORS)
RIGID_ANCHOR_WEIGHTS: np.ndarray = np.array(
    [w for _, w in RIGID_ORBITAL_ANCHORS], dtype=np.float64
)
CANTHUS_ANCHOR_SLICE: slice = slice(0, 4)

# Auxiliary expression context landmarks (NEVER used for orbital warp fitting!)
MP_NOSE_BRIDGE: int = 168
MP_NOSE_DORSUM_UPPER: int = 6
MP_MOUTH_LEFT_IMG: int = 61
MP_MOUTH_RIGHT_IMG: int = 291
MP_LIP_UPPER: int = 13
MP_LIP_LOWER: int = 14


@dataclass(frozen=True)
class RecoveryConfig:
    """Typed thresholds and controls for fail-closed same-take donor eyelid recovery."""

    # Protection & target selection (strictly trace-driven; zero hardcoded frame indices)
    expressive_protect_threshold: float = 0.50
    min_reopen_delta: float = 0.15
    near_closed_closure_threshold: float = 0.65
    settle_post_stall_reopening: bool = True
    adaptive_post_stall_settle: bool = True
    max_post_stall_settle_frames: int = 5
    post_stall_settle_min_raw_closure: float = 0.15
    settle_stable_closure_max: float = 0.06
    settle_stable_closure_vel_max: float = 0.025
    settle_reclose_abort_delta: float = 0.02
    settle_plateau_lookahead_drop: float = 0.015

    # Tracking & target confidence gates
    min_target_tracking_confidence: float = 0.70
    min_target_lid_control_confidence: float = 0.50
    min_donor_tracking_confidence: float = 0.80
    min_donor_lid_edge_confidence: float = 0.70
    min_donor_open_iris_confidence: float = 0.35
    border_margin_px: float = 4.0
    min_canthus_span_px: float = 24.0

    # Donor pool eligibility bounds
    open_closure_max: float = 0.16
    transitional_closure_min: float = 0.12
    transitional_closure_max: float = 0.88
    max_open_lid_asymmetry: float = 0.16
    max_transitional_lid_asymmetry: float = 0.28
    min_open_donor_sharpness_ratio: float = 0.62

    # Hard fail-closed per-frame match rejection bounds
    max_pose_yaw_diff_deg: float = 6.5
    max_pose_pitch_diff_deg: float = 6.5
    max_pose_roll_diff_deg: float = 6.0
    max_pose_weighted_deg: float = 8.0
    max_open_gaze_diff_deg: float = 6.5
    max_transitional_gaze_diff_deg: float = 9.0
    max_open_closure_error: float = 0.16
    max_transitional_closure_error: float = 0.30
    max_brow_height_diff_norm: float = 0.055
    max_cheek_dist_diff_norm: float = 0.065
    max_expr_score_diff: float = 0.40
    max_ring_lab_delta_e: float = 16.0
    max_ring_luma_diff: float = 14.0
    max_anchor_residual_norm: float = 0.036  # fraction of outer canthus span (~3.2 px at 90 px span)
    max_canthus_residual_norm: float = 0.032
    max_core_anchor_residual_norm: float = 0.075  # max residual across the 6 core canthus+nasal-bridge anchors
    min_eye_scale_ratio: float = 0.82
    max_eye_scale_ratio: float = 1.22
    min_eye_anisotropy: float = 0.84
    max_eye_anisotropy: float = 1.18
    max_eye_shear: float = 0.18

    # Smooth trajectory DP penalties (strongly prefers 1 unbroken forward donor sequence)
    weight_pose: float = 1.0
    weight_closure: float = 6.0
    weight_gaze: float = 0.60
    weight_expression: float = 4.0
    weight_lighting: float = 0.18
    weight_ring_ncc: float = 2.0
    weight_anchor_geom: float = 18.0
    weight_phase_mismatch: float = 0.90
    weight_donor_quality: float = 0.45
    weight_temporal_proximity: float = 0.0025
    weight_exit_continuity: float = 0.70
    weight_exit_closure: float = 8.0
    weight_exit_aperture: float = 4.5
    weight_exit_velocity: float = 4.0

    # Seam-aware donor selection & bounded alternate coherent trajectory retries
    seam_aware_donor_selection: bool = True
    seam_eval_top_k_per_frame: int = 128
    seam_eval_max_per_frame: int = 256
    weight_seam_mae: float = 1.20
    weight_seam_p95: float = 1.20
    max_trajectory_retries: int = 5
    smooth_gain_per_segment: bool = True

    step_contiguous_cost: float = 0.0
    step_skip1_cost: float = 0.45
    step_hold_cost: float = 1.20
    jump_base_penalty: float = 5.50
    jump_gaze_weight: float = 0.45
    jump_lighting_weight: float = 0.12
    reopen_monotonicity_slack: float = 0.07

    # Span-level fail-closed refusal gates
    min_frame_confidence: float = 0.42
    min_span_confidence: float = 0.52
    max_trajectory_jumps: int = 1

    # Periocular mask, brow/cheek protection, & compositing
    min_aperture_inside_safe_fraction: float = 0.96
    max_photometric_gain: float = 1.38
    min_photometric_gain: float = 0.72
    max_seam_ring_mae_u8: float = 14.5
    max_seam_ring_p95_u8: float = 32.0
    max_harmonic_delta_linear: float = 0.065
    temporal_gain_smooth_sigma: float = 1.0
    verify_asset_hashes: bool = True

    def __post_init__(self) -> None:
        if not (0.0 < self.expressive_protect_threshold <= 1.0):
            raise ValueError("expressive_protect_threshold must be in (0, 1]")
        if not (0.0 <= self.min_reopen_delta <= 1.0):
            raise ValueError("min_reopen_delta must be in [0, 1]")
        if self.max_post_stall_settle_frames < 0:
            raise ValueError("max_post_stall_settle_frames must be >= 0")
        if not (0.0 <= self.settle_stable_closure_max <= 1.0):
            raise ValueError("settle_stable_closure_max must be in [0, 1]")
        if self.settle_stable_closure_vel_max < 0.0:
            raise ValueError("settle_stable_closure_vel_max must be >= 0")
        if self.settle_reclose_abort_delta < 0.0:
            raise ValueError("settle_reclose_abort_delta must be >= 0")
        if self.settle_plateau_lookahead_drop < 0.0:
            raise ValueError("settle_plateau_lookahead_drop must be >= 0")
        if not (0.0 <= self.min_frame_confidence <= 1.0):
            raise ValueError("min_frame_confidence must be in [0, 1]")
        if not (0.0 <= self.min_span_confidence <= 1.0):
            raise ValueError("min_span_confidence must be in [0, 1]")
        if self.max_trajectory_jumps < 0:
            raise ValueError("max_trajectory_jumps must be >= 0")
        if self.max_trajectory_retries < 0:
            raise ValueError("max_trajectory_retries must be >= 0")
        if self.seam_eval_top_k_per_frame < 1 or self.seam_eval_max_per_frame < 1:
            raise ValueError("seam_eval_top_k_per_frame and seam_eval_max_per_frame must be >= 1")
        if self.max_seam_ring_mae_u8 <= 0.0 or self.max_seam_ring_p95_u8 <= 0.0:
            raise ValueError("max_seam_ring_mae_u8 and max_seam_ring_p95_u8 must be > 0")

    @classmethod
    def baseline_v1(cls, **overrides: Any) -> RecoveryConfig:
        """Reproduce the exact 8034053 v1 baseline configuration (with optional explicit overrides)."""
        base: dict[str, Any] = {
            "adaptive_post_stall_settle": False,
            "max_post_stall_settle_frames": 2,
            "weight_exit_closure": 0.0,
            "weight_exit_aperture": 0.0,
            "weight_exit_velocity": 0.0,
            "seam_aware_donor_selection": False,
            "max_trajectory_retries": 0,
            "smooth_gain_per_segment": False,
        }
        base.update(overrides)
        return cls(**base)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a local file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TraceSchemaError(f"{name} must be a finite number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise TraceSchemaError(f"{name} must be finite, got {value!r}")
    return out


def require_exact_int(value: Any, name: str, *, non_negative: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TraceSchemaError(f"{name} must be an exact int, got {type(value).__name__}")
    if non_negative and value < 0:
        raise TraceSchemaError(f"{name} must be >= 0, got {value}")
    return value


def to_jsonable(obj: Any) -> Any:
    """Convert numpy scalars/arrays, Paths, and dataclasses into strict JSON-serializable objects."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not math.isfinite(v):
            raise LidRecoveryError(f"Refusing to serialize non-finite float: {v!r}")
        return v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def write_json(path: Path, payload: Any) -> None:
    """Atomically write canonical UTF-8 JSON rejecting NaN/Infinity."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_jsonable(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(dest)


@dataclass(frozen=True)
class HeadPoseDeg:
    """Head pose in V3 signed Euler degrees (yaw+ subject-left/cam-right, pitch+ down, roll+ CW)."""

    yaw_deg: float
    pitch_deg: float
    roll_deg: float

    def to_dict(self) -> dict[str, float]:
        return {
            "yaw_deg": float(self.yaw_deg),
            "pitch_deg": float(self.pitch_deg),
            "roll_deg": float(self.roll_deg),
        }


@dataclass(frozen=True)
class OcularFrameRecord:
    """Validated native 25 Hz record parsed directly from v3.ocular's ocular_25hz.jsonl."""

    line_number: int
    frame_index: int
    sequence: int
    epoch: int
    monotonic_ns: int
    first_sample_48k: int
    end_sample_48k: int
    valid_samples_48k: int
    group_index: int
    group_frame_offset: int
    is_group_boundary: bool
    discontinuity: bool
    outcome: str
    run: str
    session: str
    character_revision: str
    trace_kind: str
    head_pose: HeadPoseDeg | None

    # Raw observed lid & iris signals
    raw_left_closure: float | None
    raw_right_closure: float | None
    raw_mean_closure: float | None
    raw_left_aperture_norm: float | None
    raw_right_aperture_norm: float | None
    raw_mean_aperture_norm: float | None
    raw_observed_lid_phase: str
    raw_expressive_closure_score: float
    raw_left_iris_occluded: bool
    raw_right_iris_occluded: bool
    raw_left_iris_smeared: bool
    raw_right_iris_smeared: bool
    raw_version_yaw_rad: float | None
    raw_version_pitch_rad: float | None

    # Corrected controller targets
    cor_left_closure: float
    cor_right_closure: float
    cor_mean_closure: float
    cor_left_closure_vel_s: float
    cor_right_closure_vel_s: float
    cor_lid_phase: str
    cor_closure_classification: str
    cor_closed_dwell_ms: float
    cor_stall_corrected: bool
    cor_version_yaw_rad: float
    cor_version_pitch_rad: float
    cor_vergence_rad: float
    cor_gaze_phase: str
    cor_gaze_held_through_occlusion: bool

    # Separated confidences
    tracking_confidence: float
    left_lid_edge_confidence: float
    right_lid_edge_confidence: float
    lid_edge_confidence: float
    left_open_iris_confidence: float
    right_open_iris_confidence: float
    open_iris_confidence: float
    iris_texture_flicker: float
    binocular_disconjugacy_rad: float
    gaze_observation_accepted: bool
    lid_control_confidence: float
    gaze_control_confidence: float

    # Directives
    active_directive_id: str | None
    directed_sustained_closure: bool


@dataclass(frozen=True)
class StallTargetFrame:
    """One target frame inside an identified stall span needing donor visibility recovery."""

    frame_index: int
    role: str  # "stall_core" | "post_stall_settle"
    target_closure: float
    target_left_closure: float
    target_right_closure: float
    raw_closure: float
    target_lid_phase: str
    target_gaze_yaw_deg: float
    target_gaze_pitch_deg: float
    gaze_grounded: bool


@dataclass(frozen=True)
class StallSpanSpec:
    """Contiguous stall span detected purely from the native ocular trace (no hardcoded indices)."""

    stall_id: int
    core_start: int
    core_end: int
    effective_start: int
    effective_end: int
    frames: tuple[StallTargetFrame, ...] = field(default_factory=tuple)
    pre_blink_open_frame: int | None = None
    post_stall_open_frame: int | None = None
    exit_return_frame: int | None = None
