"""Typed contracts, constants, coordinate conventions, and JSONL helpers for V3 ocular dynamics.

Coordinate and sign conventions (aligned with ``v3/character/manifest.json`` and ``v3/flex1``):
  - Head-local 3D right-handed frame (meters, origin at midpoint between eyeball centers):
      +X: subject's anatomical left / camera-right  (yaw_positive = subject_left_camera_right)
      +Y: upward / superior
      +Z: forward toward camera / anterior
  - Anatomical eyes:
      left_eye  : subject's anatomical left  (+X = +ipd_m/2, image-right, MP 362/263/386/374/473)
      right_eye : subject's anatomical right (-X = -ipd_m/2, image-left,  MP  33/133/159/145/468)
  - Gaze angles in head-local coordinates (radians):
      yaw_rad   : rotation around +Y; positive = looking toward +X (subject-left / camera-right)
      pitch_rad : rotation around +X; positive = looking downward toward -Y (chin-down sign)
      vergence_rad : right_eye_yaw_rad - left_eye_yaw_rad >= 0 (positive = convergence)
  - Eyelid closure (dimensionless):
      0.0 = neutral open aperture, 1.0 = fully closed lids.
  - Presentation clock:
      Integer 48,000 Hz samples, half-open intervals [first_sample_48k, end_sample_48k).
      Native Pro cadence: 25 Hz = 1,920 samples/frame.
      Target render cadence: 30 Hz = 1,600 samples/frame.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from v3 import REPO_ROOT

OCULAR_SCHEMA_VERSION: int = 1
OCULAR_BASIS_REVISION: str = "v3-ocular-binocular-v1"
DEFAULT_CHARACTER_REVISION: str = "banana01-gemini-v1"

PRESENTATION_RATE_HZ: int = 48000
NATIVE_FPS_25: int = 25
NATIVE_TICK_48K: int = PRESENTATION_RATE_HZ // NATIVE_FPS_25  # 1,920 exact samples
RENDER_FPS_30: int = 30
RENDER_TICK_48K: int = PRESENTATION_RATE_HZ // RENDER_FPS_30  # 1,600 exact samples
DEFAULT_PRO_GROUP_FRAMES: int = 28

DEFAULT_LANDMARKER_PATH: Path = (
    REPO_ROOT / "v3/.local/r1/portrait-tools/face_landmarker.task"
)
LANDMARKER_EXPECTED_SHA256: str = (
    "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
)

# MediaPipe FaceLandmarker 478-landmark indices (anatomical subject-frame naming).
# Subject's anatomical LEFT eye (head-local +X, image-right):
MP_LEFT_EYE_INNER: int = 362
MP_LEFT_EYE_OUTER: int = 263
MP_LEFT_LID_UPPER: tuple[int, int, int] = (385, 386, 387)
MP_LEFT_LID_LOWER: tuple[int, int, int] = (380, 374, 373)
MP_LEFT_LID_CENTER_TOP: int = 386
MP_LEFT_LID_CENTER_BOT: int = 374
MP_LEFT_EYE_CONTOUR: tuple[int, ...] = (
    362,
    398,
    384,
    385,
    386,
    387,
    388,
    466,
    263,
    249,
    390,
    373,
    374,
    380,
    381,
    382,
)
MP_LEFT_IRIS_CENTER: int = 473
MP_LEFT_IRIS_RING: tuple[int, int, int, int] = (474, 475, 476, 477)
MP_LEFT_BROW: tuple[int, int, int] = (336, 334, 300)
MP_LEFT_CHEEK: int = 347

# Subject's anatomical RIGHT eye (head-local -X, image-left):
MP_RIGHT_EYE_OUTER: int = 33
MP_RIGHT_EYE_INNER: int = 133
MP_RIGHT_LID_UPPER: tuple[int, int, int] = (160, 159, 158)
MP_RIGHT_LID_LOWER: tuple[int, int, int] = (144, 145, 153)
MP_RIGHT_LID_CENTER_TOP: int = 159
MP_RIGHT_LID_CENTER_BOT: int = 145
MP_RIGHT_EYE_CONTOUR: tuple[int, ...] = (
    33,
    246,
    161,
    160,
    159,
    158,
    157,
    173,
    133,
    155,
    154,
    153,
    145,
    144,
    163,
    7,
)
MP_RIGHT_IRIS_CENTER: int = 468
MP_RIGHT_IRIS_RING: tuple[int, int, int, int] = (469, 470, 471, 472)
MP_RIGHT_BROW: tuple[int, int, int] = (70, 105, 107)
MP_RIGHT_CHEEK: int = 118

# Auxiliary facial anchors for head/expression context:
MP_NOSE_TIP: int = 1
MP_NOSE_BRIDGE: int = 168
MP_FOREHEAD: int = 10
MP_CHIN: int = 152
MP_MOUTH_RIGHT: int = 61  # image-left / subject-right
MP_MOUTH_LEFT: int = 291  # image-right / subject-left


class OcularContractError(ValueError):
    """Raised when an ocular contract, revision, interval, or numeric bound is violated."""


class LidPhase(str, Enum):
    """Explicit physical phase of the bilateral eyelid state machine."""

    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"
    REOPENING = "reopening"
    SUSTAINED_EXPRESSIVE = "sustained_expressive"
    STALL_RECOVERY = "stall_recovery"
    TRACKING_LOSS_HOLD = "tracking_loss_hold"


class GazePhase(str, Enum):
    """Explicit physical phase of the binocular gaze controller."""

    FIXATION = "fixation"
    SACCADE = "saccade"
    SMOOTH_PURSUIT = "smooth_pursuit"
    OCCLUDED_HOLD = "occluded_hold"
    REOPEN_REACQUIRE = "reopen_reacquire"
    TRACKING_LOSS = "tracking_loss"


class ClosureClassification(str, Enum):
    """Semantic classification separating spontaneous blinks, expressive holds, and stalls."""

    NONE = "none"
    SPONTANEOUS_BLINK = "spontaneous_blink"
    OBSERVED_EXPRESSIVE = "observed_expressive"
    DIRECTED_SUSTAINED = "directed_sustained"
    FALSE_STALL = "false_stall"


def _require_exact_int(value: Any, name: str, *, non_negative: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise OcularContractError(f"{name} must be an exact int, got {type(value).__name__}")
    if non_negative and value < 0:
        raise OcularContractError(f"{name} must be >= 0, got {value}")
    return value


def _require_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OcularContractError(f"{name} must be a finite number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise OcularContractError(f"{name} must be finite, got {value!r}")
    return out


def _require_unit_interval(value: Any, name: str) -> float:
    out = _require_finite(value, name)
    if out < 0.0 or out > 1.0:
        raise OcularContractError(f"{name} must be within [0.0, 1.0], got {out}")
    return out


def _reject_nonfinite_json(token: str) -> Any:
    raise OcularContractError(f"Non-finite JSON constant rejected: {token}")


@dataclass(frozen=True)
class OcularGeometryConfig:
    """Anatomical head-local eyeball & socket parameters (SI meters and radians)."""

    ipd_m: float = 0.0640
    canthus_span_m: float = 0.0912
    palpebral_width_m: float = 0.0273
    eyeball_radius_m: float = 0.0120
    eyeball_setback_m: float = 0.0040
    eyeball_x_offset_m: float = 0.0
    eyeball_y_offset_m: float = 0.0
    iris_radius_m: float = 0.00585
    pupil_radius_m: float = 0.00255
    default_fixation_distance_m: float = 0.85
    min_vergence_rad: float = 0.008  # ~0.46 deg (far fixation ~8 m)
    max_vergence_rad: float = 0.140  # ~8.02 deg (near conversational ~0.46 m)
    max_gaze_yaw_rad: float = math.radians(32.0)
    max_gaze_pitch_rad: float = math.radians(24.0)

    def __post_init__(self) -> None:
        for attr in (
            "ipd_m",
            "canthus_span_m",
            "palpebral_width_m",
            "eyeball_radius_m",
            "iris_radius_m",
            "pupil_radius_m",
            "default_fixation_distance_m",
            "max_gaze_yaw_rad",
            "max_gaze_pitch_rad",
        ):
            val = _require_finite(getattr(self, attr), attr)
            if val <= 0.0:
                raise OcularContractError(f"{attr} must be > 0, got {val}")
        _require_finite(self.eyeball_setback_m, "eyeball_setback_m")
        _require_finite(self.eyeball_x_offset_m, "eyeball_x_offset_m")
        _require_finite(self.eyeball_y_offset_m, "eyeball_y_offset_m")
        min_v = _require_finite(self.min_vergence_rad, "min_vergence_rad")
        max_v = _require_finite(self.max_vergence_rad, "max_vergence_rad")
        if min_v < 0.0 or max_v <= min_v:
            raise OcularContractError(
                f"Require 0 <= min_vergence_rad < max_vergence_rad, got ({min_v}, {max_v})"
            )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class ObserverConfig:
    """Thresholds for landmark-based lid/iris confidence, occlusion gating, and causal calibration."""

    geometry: OcularGeometryConfig = field(default_factory=OcularGeometryConfig)
    default_open_aperture_norm: float = 0.105
    closed_aperture_norm: float = 0.016
    near_closed_aperture_norm: float = 0.045
    min_pupil_visible_for_gaze: float = 0.55
    min_aperture_norm_for_gaze: float = 0.048
    min_open_iris_confidence: float = 0.35
    max_vertical_disconjugacy_rad: float = math.radians(5.5)
    max_observed_vergence_error_rad: float = math.radians(7.0)
    iris_ring_scale_tolerance: float = 0.38
    iris_ring_aspect_tolerance: float = 0.42
    smear_sharpness_ratio_floor: float = 0.55
    texture_flicker_spike_threshold: float = 2.6
    border_margin_px: float = 6.0
    # Causal robust binocular anatomical-origin calibration (never relaxes disconjugacy gates)
    enable_causal_binocular_calibration: bool = True
    min_calibration_frames: int = 5
    max_calibration_samples: int = 60
    max_calibration_vergence_mad_rad: float = math.radians(3.5)
    max_calibration_vertical_mad_rad: float = math.radians(2.5)
    max_calibration_vertical_candidate_rad: float = math.radians(8.0)
    max_calibration_x_offset_m: float = 0.0040
    max_calibration_y_asym_m: float = 0.0025
    max_auto_calibration_confidence: float = 0.88
    calibration_min_aperture_factor: float = 1.4
    calibration_min_pupil_visible: float = 0.85
    calibration_max_head_angle_deg: float = 15.0


@dataclass(frozen=True)
class ControllerConfig:
    """Parameters for the causal streaming binocular lid + gaze controller."""

    geometry: OcularGeometryConfig = field(default_factory=OcularGeometryConfig)
    # Eyelid thresholds & physiology
    default_open_aperture_norm: float = 0.105
    closed_aperture_norm: float = 0.016
    near_closed_closure: float = 0.65
    blink_onset_closure: float = 0.28
    blink_onset_vel_s: float = 3.2
    blink_downstroke_vel_s: float = 13.5
    blink_reopen_vel_s: float = 8.2
    lid_max_accel_s2: float = 180.0
    max_spontaneous_closed_dwell_ms: float = 160.0
    max_observed_expressive_ms: float = 2400.0
    expressive_closure_threshold: float = 0.58
    stall_release_closure: float = 0.35
    stall_refractory_ms: float = 220.0
    upper_lid_gaze_pitch_gain: float = 0.22
    min_lid_edge_confidence: float = 0.35
    # Gaze & saccade physiology (anti-smearing, occlusion-safe)
    min_gaze_iris_confidence: float = 0.40
    high_gaze_iris_confidence: float = 0.72
    pre_blink_closure_guard: float = 0.34
    pre_blink_vel_guard_s: float = 2.4
    fixation_deadband_rad: float = math.radians(0.45)
    fixation_micro_track_rate_s: float = 4.0
    saccade_trigger_amp_rad: float = math.radians(2.6)
    saccade_trigger_vel_rad_s: float = math.radians(48.0)
    saccade_min_duration_ms: float = 32.0
    saccade_max_duration_ms: float = 88.0
    saccade_main_seq_slope_ms_per_rad: float = 140.0
    smooth_pursuit_min_vel_rad_s: float = math.radians(5.0)
    smooth_pursuit_max_vel_rad_s: float = math.radians(38.0)
    smooth_pursuit_gain: float = 0.65
    vergence_track_rate_s: float = 5.5
    max_vergence_vel_rad_s: float = math.radians(28.0)
    occlusion_vel_damping_s: float = 10.0
    reopen_confirm_frames: int = 2
    boundary_confirm_amp_rad: float = math.radians(2.0)
    # Tracking loss & conservative confidence decay
    min_tracking_confidence: float = 0.30
    tracking_loss_relax_delay_ms: float = 1200.0
    tracking_loss_relax_rate_s: float = 0.8
    occlusion_conf_decay_rate_s: float = 0.35
    short_occlusion_conf_hold_ms: float = 350.0
    prolonged_unobserved_conf_decay_rate_s: float = 1.25
    stall_expressive_release_frames: int = 2
    # Causal open-aperture baseline adaptation
    open_baseline_adapt_rate: float = 0.04


@dataclass(frozen=True)
class HeadPoseV3:
    """Head orientation in V3 signed Euler degrees (yaw+ left/cam-right, pitch+ down, roll+ CW)."""

    yaw_deg: float
    pitch_deg: float
    roll_deg: float

    def __post_init__(self) -> None:
        _require_finite(self.yaw_deg, "yaw_deg")
        _require_finite(self.pitch_deg, "pitch_deg")
        _require_finite(self.roll_deg, "roll_deg")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HeadPoseV3:
        return cls(
            yaw_deg=float(data["yaw_deg"]),
            pitch_deg=float(data["pitch_deg"]),
            roll_deg=float(data["roll_deg"]),
        )


@dataclass(frozen=True)
class OcularDirective:
    """Explicit control directive (e.g., directed sustained closure or fixation override).

    Attributes:
        directive_id: Unique identifier for provenance logging.
        epoch: Session epoch that issued this directive.
        speech_coupled: If True, cancelled immediately on ``cancel_speech`` for a new epoch.
            If False (default for listener/nonverbal acting), survives speech cancellation.
        sustained_closure: Request an explicit expressive/voluntary sustained lid closure.
        target_closure: Desired lid closure in [0, 1] when ``sustained_closure`` is True.
        start_sample_48k: Optional inclusive start on the 48 kHz timeline.
        end_sample_48k: Optional exclusive end on the 48 kHz timeline (None = active until cleared).
        fixation_point_head_m: Optional explicit 3D head-local fixation override (meters).
        trigger_blink: Optional one-shot voluntary blink request at start_sample_48k.
        reason: Human-readable annotation (e.g., ``"directed_pensive_closure"``).
    """

    directive_id: str
    epoch: int = 0
    speech_coupled: bool = False
    sustained_closure: bool = False
    target_closure: float = 0.96
    start_sample_48k: int | None = None
    end_sample_48k: int | None = None
    fixation_point_head_m: tuple[float, float, float] | None = None
    trigger_blink: bool = False
    reason: str = "directed"

    def __post_init__(self) -> None:
        if not isinstance(self.directive_id, str) or not self.directive_id.strip():
            raise OcularContractError("directive_id must be a non-empty string")
        _require_exact_int(self.epoch, "epoch", non_negative=True)
        _require_unit_interval(self.target_closure, "target_closure")
        if self.start_sample_48k is not None:
            _require_exact_int(self.start_sample_48k, "start_sample_48k", non_negative=True)
        if self.end_sample_48k is not None:
            _require_exact_int(self.end_sample_48k, "end_sample_48k", non_negative=True)
        if (
            self.start_sample_48k is not None
            and self.end_sample_48k is not None
            and self.end_sample_48k < self.start_sample_48k
        ):
            raise OcularContractError(
                f"Directive end_sample_48k ({self.end_sample_48k}) < start_sample_48k ({self.start_sample_48k})"
            )
        if self.fixation_point_head_m is not None:
            if len(self.fixation_point_head_m) != 3:
                raise OcularContractError("fixation_point_head_m must be a 3-tuple")
            x, y, z = (_require_finite(v, "fixation_point_head_m") for v in self.fixation_point_head_m)
            if z <= 0.05:
                raise OcularContractError(
                    f"fixation_point_head_m.z must be > 0.05 m in front of head, got {z}"
                )
            object.__setattr__(self, "fixation_point_head_m", (x, y, z))

    def is_active_at(self, sample_48k: int) -> bool:
        if self.start_sample_48k is not None and sample_48k < self.start_sample_48k:
            return False
        if self.end_sample_48k is not None and sample_48k >= self.end_sample_48k:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if self.fixation_point_head_m is not None:
            out["fixation_point_head_m"] = list(self.fixation_point_head_m)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OcularDirective:
        fix = data.get("fixation_point_head_m")
        return cls(
            directive_id=str(data["directive_id"]),
            epoch=int(data.get("epoch", 0)),
            speech_coupled=bool(data.get("speech_coupled", False)),
            sustained_closure=bool(data.get("sustained_closure", False)),
            target_closure=float(data.get("target_closure", 0.96)),
            start_sample_48k=(
                None if data.get("start_sample_48k") is None else int(data["start_sample_48k"])
            ),
            end_sample_48k=(
                None if data.get("end_sample_48k") is None else int(data["end_sample_48k"])
            ),
            fixation_point_head_m=(
                None if fix is None else (float(fix[0]), float(fix[1]), float(fix[2]))
            ),
            trigger_blink=bool(data.get("trigger_blink", False)),
            reason=str(data.get("reason", "directed")),
        )


@dataclass(frozen=True)
class EyeObservation:
    """Single-eye observation extracted in head-local coordinates with separated confidences."""

    aperture_norm: float | None  # lid gap divided by outer canthus span (33-263)
    eye_aspect_ratio: float | None  # lid gap divided by eye palpebral width
    lid_closure_raw: float | None  # mapped [0=open, 1=closed] using observer open reference
    lid_edge_confidence: float  # [0, 1] reliability of upper/lower lid boundary
    pupil_visible_fraction: float  # [0, 1] geometric fraction of pupil exposed between lids
    iris_visible_fraction: float  # [0, 1] geometric fraction of iris disk exposed between lids
    open_iris_confidence: float  # [0, 1] reliability of unoccluded, un-smeared iris estimate
    occluded_iris_confidence: float  # [0, 1] evidence that iris/pupil is occluded by lids
    iris_occluded: bool  # True => gaze angles MUST be None and ignored by controller
    iris_smeared: bool  # True => texture sharpness drop or ring distortion detected
    gaze_yaw_rad: float | None  # Head-local yaw (+X subject-left/cam-right); None when occluded/lost
    gaze_pitch_rad: float | None  # Head-local pitch (+down); None when occluded/lost
    iris_ring_distortion: float = 0.0  # >= 0 dimensionless distortion from expected circle
    iris_sharpness_ratio: float | None = None  # ratio vs causal healthy baseline (RGB mode)
    iris_texture_flicker: float = 0.0  # >= 0 high-freq temporal photometric flicker (RGB mode)

    def __post_init__(self) -> None:
        _require_unit_interval(self.lid_edge_confidence, "lid_edge_confidence")
        _require_unit_interval(self.pupil_visible_fraction, "pupil_visible_fraction")
        _require_unit_interval(self.iris_visible_fraction, "iris_visible_fraction")
        _require_unit_interval(self.open_iris_confidence, "open_iris_confidence")
        _require_unit_interval(self.occluded_iris_confidence, "occluded_iris_confidence")
        _require_finite(self.iris_ring_distortion, "iris_ring_distortion")
        _require_finite(self.iris_texture_flicker, "iris_texture_flicker")
        if self.iris_occluded and (
            self.gaze_yaw_rad is not None or self.gaze_pitch_rad is not None
        ):
            raise OcularContractError(
                "Occluded pupil observation must not emit iris gaze angles (must be None)"
            )
        if self.gaze_yaw_rad is not None:
            _require_finite(self.gaze_yaw_rad, "gaze_yaw_rad")
        if self.gaze_pitch_rad is not None:
            _require_finite(self.gaze_pitch_rad, "gaze_pitch_rad")
        if self.aperture_norm is not None:
            _require_finite(self.aperture_norm, "aperture_norm")
        if self.eye_aspect_ratio is not None:
            _require_finite(self.eye_aspect_ratio, "eye_aspect_ratio")
        if self.lid_closure_raw is not None:
            _require_unit_interval(self.lid_closure_raw, "lid_closure_raw")
        if self.iris_sharpness_ratio is not None:
            _require_finite(self.iris_sharpness_ratio, "iris_sharpness_ratio")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EyeObservation:
        return cls(**dict(data))

    @classmethod
    def lost(cls) -> EyeObservation:
        return cls(
            aperture_norm=None,
            eye_aspect_ratio=None,
            lid_closure_raw=None,
            lid_edge_confidence=0.0,
            pupil_visible_fraction=0.0,
            iris_visible_fraction=0.0,
            open_iris_confidence=0.0,
            occluded_iris_confidence=0.0,
            iris_occluded=True,
            iris_smeared=False,
            gaze_yaw_rad=None,
            gaze_pitch_rad=None,
            iris_ring_distortion=0.0,
            iris_sharpness_ratio=None,
            iris_texture_flicker=0.0,
        )


@dataclass(frozen=True)
class OcularObservation:
    """One timestamped binocular observation (native frame or synthetic sensor input)."""

    frame_index: int
    first_sample_48k: int
    end_sample_48k: int
    epoch: int = 0
    turn: str = "0"
    group_index: int = 0
    group_frame_offset: int = 0
    is_group_boundary: bool = False
    discontinuity: bool = False
    detected: bool = True
    tracking_confidence: float = 1.0
    failure_reason: str | None = None
    head_pose_v3: HeadPoseV3 | None = None
    left_eye: EyeObservation = field(default_factory=EyeObservation.lost)
    right_eye: EyeObservation = field(default_factory=EyeObservation.lost)
    binocular_disconjugacy_rad: float = 0.0
    expressive_closure_score: float = 0.0
    cheek_squint_cue: float = 0.0
    brow_engagement_cue: float = 0.0
    observed_lid_phase: LidPhase = LidPhase.OPEN
    valid_samples_48k: int | None = None
    monotonic_ns: int = 0

    def __post_init__(self) -> None:
        _require_exact_int(self.frame_index, "frame_index", non_negative=True)
        _require_exact_int(self.first_sample_48k, "first_sample_48k", non_negative=True)
        _require_exact_int(self.end_sample_48k, "end_sample_48k", non_negative=True)
        if self.end_sample_48k <= self.first_sample_48k:
            raise OcularContractError(
                f"Require end_sample_48k > first_sample_48k, got [{self.first_sample_48k}, {self.end_sample_48k})"
            )
        _require_exact_int(self.epoch, "epoch", non_negative=True)
        _require_exact_int(self.group_index, "group_index", non_negative=True)
        _require_exact_int(self.group_frame_offset, "group_frame_offset", non_negative=True)
        _require_exact_int(self.monotonic_ns, "monotonic_ns", non_negative=True)
        _require_unit_interval(self.tracking_confidence, "tracking_confidence")
        _require_finite(self.binocular_disconjugacy_rad, "binocular_disconjugacy_rad")
        _require_unit_interval(self.expressive_closure_score, "expressive_closure_score")
        _require_unit_interval(self.cheek_squint_cue, "cheek_squint_cue")
        _require_unit_interval(self.brow_engagement_cue, "brow_engagement_cue")
        span = self.end_sample_48k - self.first_sample_48k
        if self.valid_samples_48k is None:
            object.__setattr__(self, "valid_samples_48k", span)
        else:
            valid = _require_exact_int(
                self.valid_samples_48k, "valid_samples_48k", non_negative=True
            )
            if valid > span:
                raise OcularContractError(
                    f"valid_samples_48k ({valid}) exceeds span ({span})"
                )
        if isinstance(self.observed_lid_phase, str):
            object.__setattr__(self, "observed_lid_phase", LidPhase(self.observed_lid_phase))

    @property
    def center_sample_48k(self) -> int:
        return (self.first_sample_48k + self.end_sample_48k) // 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "first_sample_48k": self.first_sample_48k,
            "end_sample_48k": self.end_sample_48k,
            "valid_samples_48k": self.valid_samples_48k,
            "epoch": self.epoch,
            "turn": self.turn,
            "group_index": self.group_index,
            "group_frame_offset": self.group_frame_offset,
            "is_group_boundary": self.is_group_boundary,
            "discontinuity": self.discontinuity,
            "detected": self.detected,
            "tracking_confidence": self.tracking_confidence,
            "failure_reason": self.failure_reason,
            "head_pose_v3": None if self.head_pose_v3 is None else self.head_pose_v3.to_dict(),
            "left_eye": self.left_eye.to_dict(),
            "right_eye": self.right_eye.to_dict(),
            "binocular_disconjugacy_rad": self.binocular_disconjugacy_rad,
            "expressive_closure_score": self.expressive_closure_score,
            "cheek_squint_cue": self.cheek_squint_cue,
            "brow_engagement_cue": self.brow_engagement_cue,
            "observed_lid_phase": self.observed_lid_phase.value,
            "monotonic_ns": self.monotonic_ns,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OcularObservation:
        hp = data.get("head_pose_v3")
        return cls(
            frame_index=int(data["frame_index"]),
            first_sample_48k=int(data["first_sample_48k"]),
            end_sample_48k=int(data["end_sample_48k"]),
            valid_samples_48k=(
                None if data.get("valid_samples_48k") is None else int(data["valid_samples_48k"])
            ),
            epoch=int(data.get("epoch", 0)),
            turn=str(data.get("turn", "0")),
            group_index=int(data.get("group_index", 0)),
            group_frame_offset=int(data.get("group_frame_offset", 0)),
            is_group_boundary=bool(data.get("is_group_boundary", False)),
            discontinuity=bool(data.get("discontinuity", False)),
            detected=bool(data.get("detected", True)),
            tracking_confidence=float(data.get("tracking_confidence", 1.0)),
            failure_reason=data.get("failure_reason"),
            head_pose_v3=None if hp is None else HeadPoseV3.from_dict(hp),
            left_eye=EyeObservation.from_dict(data["left_eye"]),
            right_eye=EyeObservation.from_dict(data["right_eye"]),
            binocular_disconjugacy_rad=float(data.get("binocular_disconjugacy_rad", 0.0)),
            expressive_closure_score=float(data.get("expressive_closure_score", 0.0)),
            cheek_squint_cue=float(data.get("cheek_squint_cue", 0.0)),
            brow_engagement_cue=float(data.get("brow_engagement_cue", 0.0)),
            observed_lid_phase=LidPhase(data.get("observed_lid_phase", "open")),
            monotonic_ns=int(data.get("monotonic_ns", 0)),
        )


@dataclass(frozen=True)
class OcularConfidence:
    """Explicitly separated per-sample confidences and anomaly indicators.

    Semantics (all confidence values in ``[0.0, 1.0]``):
      - ``tracking_confidence``: overall single-face landmark and border/pose validity (``0.0``
        on tracking loss or multi-face failure).
      - ``*_lid_edge_confidence``: upper/lower eyelid boundary geometry reliability; stays high
        during clean blinks and smeared-iris frames.
      - ``*_open_iris_confidence``: reliability of an unoccluded, un-smeared, binocularly
        conjugate open-iris gaze estimate. Forced to ``0.0`` when pupil is occluded; penalized by
        ring distortion, RGB blur/flicker, binocular disconjugacy, and conservative uncertainty
        when unsupervised binocular origin calibration is active (strictly ``< 1.0``).
      - ``*_occluded_iris_confidence``: positive evidence that eyelids occlude the iris/pupil.
      - ``iris_texture_flicker``: dimensionless high-frequency exposed-iris temporal instability
        ratio (``>= 0``), kept separate from lid closure duration.
      - ``binocular_disconjugacy_rad``: binocular angular mismatch ``hypot(v_disp, vg_excess)``
        in radians evaluated after applying the active anatomical/calibrated eyeball origin.
      - ``gaze_observation_accepted``: ``True`` iff the controller ingested an open-iris gaze
        measurement on this sample.
      - ``lid_control_confidence``: confidence in emitted corrected eyelid controls (``0.0``
        before any valid lid observation unless an explicit closure directive is active; decays
        toward ``0.0`` during prolonged lid tracking loss).
      - ``gaze_control_confidence``: confidence in emitted corrected binocular gaze controls
        (``0.0`` before the first accepted gaze observation unless an explicit fixation directive
        is active; uses conservative binocular ``min`` or monocular ``0.65x`` scaling when
        accepted; decays gently during short blinks and steadily toward ``0.0`` with no
        artificial floor during prolonged occlusion, persistent smear, or tracking loss).
    """

    tracking_confidence: float
    left_lid_edge_confidence: float
    right_lid_edge_confidence: float
    lid_edge_confidence: float
    left_open_iris_confidence: float
    right_open_iris_confidence: float
    open_iris_confidence: float
    left_occluded_iris_confidence: float
    right_occluded_iris_confidence: float
    occluded_iris_confidence: float
    iris_texture_flicker: float
    binocular_disconjugacy_rad: float
    gaze_observation_accepted: bool
    lid_control_confidence: float
    gaze_control_confidence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OcularConfidence:
        return cls(**dict(data))


@dataclass(frozen=True)
class RawOcularState:
    """Raw observed eye signals for direct raw-vs-corrected comparison."""

    left_lid_closure: float | None
    right_lid_closure: float | None
    mean_lid_closure: float | None
    left_aperture_norm: float | None
    right_aperture_norm: float | None
    mean_aperture_norm: float | None
    left_pupil_visible_fraction: float
    right_pupil_visible_fraction: float
    left_iris_occluded: bool
    right_iris_occluded: bool
    left_iris_smeared: bool
    right_iris_smeared: bool
    observed_lid_phase: LidPhase
    expressive_closure_score: float
    left_gaze_yaw_rad: float | None
    left_gaze_pitch_rad: float | None
    right_gaze_yaw_rad: float | None
    right_gaze_pitch_rad: float | None
    version_yaw_rad: float | None
    version_pitch_rad: float | None
    vergence_rad: float | None

    def __post_init__(self) -> None:
        if isinstance(self.observed_lid_phase, str):
            object.__setattr__(self, "observed_lid_phase", LidPhase(self.observed_lid_phase))

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["observed_lid_phase"] = self.observed_lid_phase.value
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RawOcularState:
        return cls(**dict(data))


@dataclass(frozen=True)
class CorrectedOcularControls:
    """Typed binocular eye controls suitable for a future 3D head/eye renderer."""

    # Eyelid kinematics (dimensionless closure [0=open, 1=closed] and velocity 1/s)
    left_lid_closure: float
    right_lid_closure: float
    left_lid_closure_vel_s: float
    right_lid_closure_vel_s: float
    left_upper_lid_gaze_coupled: float
    right_upper_lid_gaze_coupled: float
    lid_phase: LidPhase
    closure_classification: ClosureClassification
    closed_dwell_ms: float
    stall_corrected: bool
    # Binocular head-local version + small vergence (radians and rad/s)
    version_yaw_rad: float
    version_pitch_rad: float
    vergence_rad: float
    version_yaw_vel_rad_s: float
    version_pitch_vel_rad_s: float
    vergence_vel_rad_s: float
    # Per-eye head-local angles derived from the exact shared 3D fixation point
    left_gaze_yaw_rad: float
    left_gaze_pitch_rad: float
    right_gaze_yaw_rad: float
    right_gaze_pitch_rad: float
    # 3D unit rays, shared 3D fixation point (head-local meters), and Zhou 6D eye rotations
    left_gaze_vec_head: tuple[float, float, float]
    right_gaze_vec_head: tuple[float, float, float]
    fixation_point_head_m: tuple[float, float, float]
    fixation_distance_m: float
    left_eye_rot_6d: tuple[float, float, float, float, float, float]
    right_eye_rot_6d: tuple[float, float, float, float, float, float]
    # Gaze kinematics & state flags
    gaze_phase: GazePhase
    saccade_active: bool
    gaze_held_through_occlusion: bool

    def __post_init__(self) -> None:
        if isinstance(self.lid_phase, str):
            object.__setattr__(self, "lid_phase", LidPhase(self.lid_phase))
        if isinstance(self.closure_classification, str):
            object.__setattr__(
                self, "closure_classification", ClosureClassification(self.closure_classification)
            )
        if isinstance(self.gaze_phase, str):
            object.__setattr__(self, "gaze_phase", GazePhase(self.gaze_phase))
        _require_unit_interval(self.left_lid_closure, "left_lid_closure")
        _require_unit_interval(self.right_lid_closure, "right_lid_closure")
        _require_unit_interval(self.left_upper_lid_gaze_coupled, "left_upper_lid_gaze_coupled")
        _require_unit_interval(self.right_upper_lid_gaze_coupled, "right_upper_lid_gaze_coupled")
        _require_finite(self.vergence_rad, "vergence_rad")
        if self.vergence_rad < 0.0:
            raise OcularContractError(f"vergence_rad must be >= 0, got {self.vergence_rad}")
        _require_finite(self.fixation_distance_m, "fixation_distance_m")
        if self.fixation_distance_m <= 0.0:
            raise OcularContractError(
                f"fixation_distance_m must be > 0, got {self.fixation_distance_m}"
            )
        for name, expected_len in (
            ("left_gaze_vec_head", 3),
            ("right_gaze_vec_head", 3),
            ("fixation_point_head_m", 3),
            ("left_eye_rot_6d", 6),
            ("right_eye_rot_6d", 6),
        ):
            vals = tuple(_require_finite(v, name) for v in getattr(self, name))
            if len(vals) != expected_len:
                raise OcularContractError(f"{name} must have length {expected_len}, got {len(vals)}")
            object.__setattr__(self, name, vals)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["lid_phase"] = self.lid_phase.value
        out["closure_classification"] = self.closure_classification.value
        out["gaze_phase"] = self.gaze_phase.value
        for k in (
            "left_gaze_vec_head",
            "right_gaze_vec_head",
            "fixation_point_head_m",
            "left_eye_rot_6d",
            "right_eye_rot_6d",
        ):
            out[k] = list(out[k])
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CorrectedOcularControls:
        d = dict(data)
        for k in (
            "left_gaze_vec_head",
            "right_gaze_vec_head",
            "fixation_point_head_m",
            "left_eye_rot_6d",
            "right_eye_rot_6d",
        ):
            d[k] = tuple(float(v) for v in d[k])
        return cls(**d)


@dataclass(frozen=True)
class ResampleProvenance:
    """Explicit 25 Hz -> 30 Hz resampling lineage on the 48 kHz integer clock."""

    source_frame_left: int
    source_frame_right: int
    source_sample_start_48k: int
    source_sample_end_48k: int
    source_rate_hz: int
    interpolation_alpha: float
    interpolation_method: str

    def __post_init__(self) -> None:
        _require_exact_int(self.source_frame_left, "source_frame_left", non_negative=True)
        _require_exact_int(self.source_frame_right, "source_frame_right", non_negative=True)
        _require_exact_int(self.source_sample_start_48k, "source_sample_start_48k", non_negative=True)
        _require_exact_int(self.source_sample_end_48k, "source_sample_end_48k", non_negative=True)
        _require_exact_int(self.source_rate_hz, "source_rate_hz", non_negative=True)
        _require_unit_interval(self.interpolation_alpha, "interpolation_alpha")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ResampleProvenance:
        return cls(**dict(data))


@dataclass(frozen=True)
class OcularSample:
    """Complete typed per-sample output combining metadata, confidence, raw, and corrected controls."""

    schema_version: int
    run: str
    session: str
    turn: str
    epoch: int
    sequence: int
    frame_index: int
    cadence_hz: int
    sample_rate_hz: int
    first_sample_48k: int
    end_sample_48k: int
    center_sample_48k: int
    valid_samples_48k: int
    group_index: int
    group_frame_offset: int
    is_group_boundary: bool
    character_revision: str
    basis_revision: str
    source_basis_revision: str
    trace_kind: str
    outcome: str
    discontinuity: bool
    monotonic_ns: int
    head_pose_v3: HeadPoseV3 | None
    confidence: OcularConfidence
    raw: RawOcularState
    corrected: CorrectedOcularControls
    active_directive_id: str | None = None
    directed_sustained_closure: bool = False
    epoch_transition: bool = False
    resample: ResampleProvenance | None = None

    def __post_init__(self) -> None:
        _require_exact_int(self.schema_version, "schema_version", non_negative=True)
        if self.schema_version != OCULAR_SCHEMA_VERSION:
            raise OcularContractError(
                f"Expected schema_version {OCULAR_SCHEMA_VERSION}, got {self.schema_version}"
            )
        _require_exact_int(self.epoch, "epoch", non_negative=True)
        _require_exact_int(self.sequence, "sequence", non_negative=True)
        _require_exact_int(self.frame_index, "frame_index", non_negative=True)
        _require_exact_int(self.cadence_hz, "cadence_hz", non_negative=True)
        _require_exact_int(self.sample_rate_hz, "sample_rate_hz", non_negative=True)
        _require_exact_int(self.first_sample_48k, "first_sample_48k", non_negative=True)
        _require_exact_int(self.end_sample_48k, "end_sample_48k", non_negative=True)
        _require_exact_int(self.center_sample_48k, "center_sample_48k", non_negative=True)
        _require_exact_int(self.valid_samples_48k, "valid_samples_48k", non_negative=True)
        if self.end_sample_48k <= self.first_sample_48k:
            raise OcularContractError(
                f"Invalid sample interval [{self.first_sample_48k}, {self.end_sample_48k})"
            )
        if self.valid_samples_48k > self.end_sample_48k - self.first_sample_48k:
            raise OcularContractError("valid_samples_48k exceeds interval length")
        if self.trace_kind not in ("synthetic", "measured"):
            raise OcularContractError(f"Invalid trace_kind {self.trace_kind!r}")
        if not self.character_revision.strip() or not self.basis_revision.strip():
            raise OcularContractError("character_revision and basis_revision are mandatory")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run": self.run,
            "session": self.session,
            "turn": self.turn,
            "epoch": self.epoch,
            "sequence": self.sequence,
            "frame_index": self.frame_index,
            "cadence_hz": self.cadence_hz,
            "sample_rate_hz": self.sample_rate_hz,
            "first_sample_48k": self.first_sample_48k,
            "end_sample_48k": self.end_sample_48k,
            "center_sample_48k": self.center_sample_48k,
            "valid_samples_48k": self.valid_samples_48k,
            "group_index": self.group_index,
            "group_frame_offset": self.group_frame_offset,
            "is_group_boundary": self.is_group_boundary,
            "character_revision": self.character_revision,
            "basis_revision": self.basis_revision,
            "source_basis_revision": self.source_basis_revision,
            "trace_kind": self.trace_kind,
            "outcome": self.outcome,
            "discontinuity": self.discontinuity,
            "monotonic_ns": self.monotonic_ns,
            "head_pose_v3": None if self.head_pose_v3 is None else self.head_pose_v3.to_dict(),
            "confidence": self.confidence.to_dict(),
            "raw": self.raw.to_dict(),
            "corrected": self.corrected.to_dict(),
            "active_directive_id": self.active_directive_id,
            "directed_sustained_closure": self.directed_sustained_closure,
            "epoch_transition": self.epoch_transition,
            "resample": None if self.resample is None else self.resample.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OcularSample:
        hp = data.get("head_pose_v3")
        rs = data.get("resample")
        return cls(
            schema_version=int(data["schema_version"]),
            run=str(data["run"]),
            session=str(data["session"]),
            turn=str(data["turn"]),
            epoch=int(data["epoch"]),
            sequence=int(data["sequence"]),
            frame_index=int(data["frame_index"]),
            cadence_hz=int(data["cadence_hz"]),
            sample_rate_hz=int(data["sample_rate_hz"]),
            first_sample_48k=int(data["first_sample_48k"]),
            end_sample_48k=int(data["end_sample_48k"]),
            center_sample_48k=int(data["center_sample_48k"]),
            valid_samples_48k=int(data["valid_samples_48k"]),
            group_index=int(data["group_index"]),
            group_frame_offset=int(data["group_frame_offset"]),
            is_group_boundary=bool(data["is_group_boundary"]),
            character_revision=str(data["character_revision"]),
            basis_revision=str(data["basis_revision"]),
            source_basis_revision=str(data["source_basis_revision"]),
            trace_kind=str(data["trace_kind"]),
            outcome=str(data["outcome"]),
            discontinuity=bool(data["discontinuity"]),
            monotonic_ns=int(data["monotonic_ns"]),
            head_pose_v3=None if hp is None else HeadPoseV3.from_dict(hp),
            confidence=OcularConfidence.from_dict(data["confidence"]),
            raw=RawOcularState.from_dict(data["raw"]),
            corrected=CorrectedOcularControls.from_dict(data["corrected"]),
            active_directive_id=data.get("active_directive_id"),
            directed_sustained_closure=bool(data.get("directed_sustained_closure", False)),
            epoch_transition=bool(data.get("epoch_transition", False)),
            resample=None if rs is None else ResampleProvenance.from_dict(rs),
        )


def write_ocular_jsonl(items: Sequence[OcularSample | OcularObservation], path: Path) -> None:
    """Write typed ocular records to JSONL rejecting any NaN/Inf values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            line = json.dumps(item.to_dict(), sort_keys=True, allow_nan=False)
            fh.write(line + "\n")


def read_ocular_samples_jsonl(path: Path) -> list[OcularSample]:
    """Read and strictly parse ``OcularSample`` JSONL."""
    out: list[OcularSample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped, parse_constant=_reject_nonfinite_json)
            out.append(OcularSample.from_dict(raw))
    return out


def read_observations_jsonl(path: Path) -> list[OcularObservation]:
    """Read and strictly parse ``OcularObservation`` JSONL."""
    out: list[OcularObservation] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped, parse_constant=_reject_nonfinite_json)
            out.append(OcularObservation.from_dict(raw))
    return out
