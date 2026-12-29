"""Frozen wire contracts and strict validation types for the v3.ocular -> v3.eye_surface bridge.

All wire definitions are verified against repository commit ``e755b40`` without importing
mutable internals from either ``v3.ocular`` or ``v3.eye_surface`` at runtime.

Verified coordinate, sign, unit, and eye-naming correspondences (commit e755b40):
  - Head-local 3D axis directions match identically in both modules:
      +X = camera-right / subject anatomical left
      +Y = upward / superior
      +Z = forward toward camera / anterior
  - Head-local 3D origins DO NOT MATCH:
      v3.ocular      origin = midpoint between eyeball centers (0, 0, 0).
      v3.eye_surface origin = rigid skull/nose template origin (calibrated eyeball centers
                              sit around (+/-0.0325, +0.0213, +0.0223) m).
    Therefore this bridge MUST emit translation-invariant head-local angles
    (yaw_deg, pitch_deg, vergence_deg) and leave fixation_target_head_m=None and
    fixation_target_cam_m=None.
  - Head-local gaze angle equations match identically (rad -> deg, zero sign flips):
      g_head = [cos(pitch)*sin(yaw), -sin(pitch), cos(pitch)*cos(yaw)]
      yaw > 0   looks camera-right (+X)
      pitch > 0 looks downward (-Y)
      vergence >= 0 is symmetric inward convergence (anatomical right yaw - left yaw
                  == image_left yaw - image_right yaw)
  - Per-eye side naming is swapped between anatomical (ocular) and image-side (eye_surface):
      v3.ocular right_eye (MP 33/133/468, -X) <-> v3.eye_surface image_left
      v3.ocular left_eye  (MP 362/263/473, +X) <-> v3.eye_surface image_right
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import math
from typing import Any, Mapping

BRIDGE_SCHEMA_VERSION: int = 1
CONTRACT_COMMIT_REF: str = "e755b40"

# Frozen v3.ocular 25 Hz wire constants (commit e755b40)
OCULAR_SCHEMA_VERSION: int = 1
OCULAR_BASIS_REVISION: str = "v3-ocular-binocular-v1"
OCULAR_SAMPLE_RATE_HZ: int = 48_000
OCULAR_CADENCE_HZ_25: int = 25
OCULAR_TICK_48K_25HZ: int = OCULAR_SAMPLE_RATE_HZ // OCULAR_CADENCE_HZ_25  # 1,920 exact samples

VALID_TRACE_KINDS: frozenset[str] = frozenset({"measured", "synthetic"})
VALID_OUTCOMES: frozenset[str] = frozenset({"ok", "rejected_stale_epoch"})
VALID_LID_PHASES: frozenset[str] = frozenset(
    {
        "open",
        "closing",
        "closed",
        "reopening",
        "sustained_expressive",
        "stall_recovery",
        "tracking_loss_hold",
    }
)
VALID_CLOSURE_CLASSIFICATIONS: frozenset[str] = frozenset(
    {
        "none",
        "spontaneous_blink",
        "observed_expressive",
        "directed_sustained",
        "false_stall",
    }
)
VALID_GAZE_PHASES: frozenset[str] = frozenset(
    {
        "fixation",
        "saccade",
        "smooth_pursuit",
        "occluded_hold",
        "reopen_reacquire",
        "tracking_loss",
    }
)

# Frozen v3.eye_surface external control wire constants (commit e755b40)
EYE_SURFACE_DEFAULT_VERGENCE_DEG: float = 1.5
EYE_SURFACE_MAX_SCHEMA_VERGENCE_DEG: float = 20.0
EYE_SURFACE_RUNTIME_MAX_YAW_DEG: float = 32.0
EYE_SURFACE_RUNTIME_MAX_PITCH_DEG: float = 24.0
EYE_SURFACE_RUNTIME_MAX_VERGENCE_DEG: float = 8.0

# Default bridge gating constants
DEFAULT_MIN_ACCEPTED_GAZE_FRAMES: int = 1
DEFAULT_MIN_ACCEPTED_GAZE_FRACTION: float = 0.0
DEFAULT_MIN_FRAME_CONFIDENCE: float = 0.20
DEFAULT_MAX_HOLD_MS: float = 1000.0
DEFAULT_HOLD_DECAY_RATE_S: float = 0.35
DEFAULT_MAX_ABS_YAW_DEG: float = 45.0
DEFAULT_MAX_ABS_PITCH_DEG: float = 35.0
TRACKING_LOSS_RELAX_GUARD_MS: float = 1000.0


class EyeBridgeError(ValueError):
    """Base fail-closed error raised whenever ocular-to-eye_surface conversion is impossible."""

    error_code: str = "bridge_error"


class TrackSchemaError(EyeBridgeError):
    """Raised when input JSONL violates the frozen v3.ocular OcularSample wire schema."""

    error_code: str = "track_schema_error"


class FrameAlignmentError(EyeBridgeError):
    """Raised when cadence, 48 kHz sample intervals, contiguity, or frame counts fail alignment."""

    error_code: str = "frame_alignment_error"


class UngroundedTrackError(EyeBridgeError):
    """Raised when a track has insufficient grounded gaze anchors (e.g. all-rejected B77)."""

    error_code: str = "ungrounded_track_error"


class ConversionContractError(EyeBridgeError):
    """Raised when per-sample kinematics, confidences, or output GazeControlFrame invariants fail."""

    error_code: str = "conversion_contract_error"


class OcclusionPolicy(str, Enum):
    """Policy mapping v3.ocular per-eye occlusion signals to v3.eye_surface per-eye flags."""

    # Fail-closed default: map raw right/left_iris_occluded (lid pupil occlusion or landmark loss)
    # to image_left/image_right_occluded=True (None when unoccluded so eye_surface still runs its
    # own gamut-based foreign-object detector).
    PUPIL_OCCLUDED = "pupil_occluded"
    # Opt-in: only assert image_*_occluded=True on single-eye landmark loss, deferring lid closure
    # attenuation to v3.eye_surface's own eyelid spline aperture ramp.
    LOST_ONLY = "lost_only"


def require_exact_int(
    value: Any,
    name: str,
    *,
    non_negative: bool = False,
    error_cls: type[EyeBridgeError] = TrackSchemaError,
) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise error_cls(f"{name} must be an exact int, got {type(value).__name__}: {value!r}")
    if non_negative and value < 0:
        raise error_cls(f"{name} must be >= 0, got {value}")
    return value


def require_exact_bool(
    value: Any,
    name: str,
    *,
    error_cls: type[EyeBridgeError] = TrackSchemaError,
) -> bool:
    if not isinstance(value, bool):
        raise error_cls(f"{name} must be a bool, got {type(value).__name__}: {value!r}")
    return value


def require_nonempty_str(
    value: Any,
    name: str,
    *,
    error_cls: type[EyeBridgeError] = TrackSchemaError,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise error_cls(f"{name} must be a non-empty string, got {value!r}")
    return value


def require_finite_float(
    value: Any,
    name: str,
    *,
    error_cls: type[EyeBridgeError] = TrackSchemaError,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise error_cls(f"{name} must be a finite number, got {type(value).__name__}: {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise error_cls(f"{name} must be finite, got {value!r}")
    return out


def require_unit_float(
    value: Any,
    name: str,
    *,
    error_cls: type[EyeBridgeError] = TrackSchemaError,
) -> float:
    out = require_finite_float(value, name, error_cls=error_cls)
    if out < 0.0 or out > 1.0:
        raise error_cls(f"{name} must be in [0.0, 1.0], got {out}")
    return out


def require_opt_finite_float(
    value: Any,
    name: str,
    *,
    error_cls: type[EyeBridgeError] = TrackSchemaError,
) -> float | None:
    if value is None:
        return None
    return require_finite_float(value, name, error_cls=error_cls)


def require_finite_tuple(
    value: Any,
    name: str,
    expected_len: int,
    *,
    error_cls: type[EyeBridgeError] = TrackSchemaError,
) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != expected_len:
        raise error_cls(f"{name} must be a sequence of length {expected_len}, got {value!r}")
    return tuple(require_finite_float(v, f"{name}[{i}]", error_cls=error_cls) for i, v in enumerate(value))


def _require_mapping(
    data: Mapping[str, Any],
    key: str,
    ctx: str,
) -> Mapping[str, Any]:
    if key not in data:
        raise TrackSchemaError(f"{ctx}: missing required field {key!r}")
    val = data[key]
    if not isinstance(val, Mapping):
        raise TrackSchemaError(f"{ctx}: field {key!r} must be an object, got {type(val).__name__}")
    return val


def _require_key(data: Mapping[str, Any], key: str, ctx: str) -> Any:
    if key not in data:
        raise TrackSchemaError(f"{ctx}: missing required field {key!r}")
    return data[key]


@dataclass(frozen=True)
class BridgeConfig:
    """Strict conversion and fail-closed gating configuration."""

    min_accepted_gaze_frames: int = DEFAULT_MIN_ACCEPTED_GAZE_FRAMES
    min_accepted_gaze_fraction: float = DEFAULT_MIN_ACCEPTED_GAZE_FRACTION
    min_frame_confidence: float = DEFAULT_MIN_FRAME_CONFIDENCE
    max_hold_ms: float = DEFAULT_MAX_HOLD_MS
    hold_decay_rate_s: float = DEFAULT_HOLD_DECAY_RATE_S
    max_abs_yaw_deg: float = DEFAULT_MAX_ABS_YAW_DEG
    max_abs_pitch_deg: float = DEFAULT_MAX_ABS_PITCH_DEG
    occlusion_policy: OcclusionPolicy = OcclusionPolicy.PUPIL_OCCLUDED
    allow_directive_only: bool = True
    expected_frames: int | None = None
    expected_character_revision: str | None = None
    expected_padded_samples_48k: int | None = None

    def validate(self) -> None:
        require_exact_int(
            self.min_accepted_gaze_frames,
            "min_accepted_gaze_frames",
            non_negative=False,
            error_cls=ConversionContractError,
        )
        if self.min_accepted_gaze_frames < 1:
            raise ConversionContractError(
                f"min_accepted_gaze_frames must be >= 1, got {self.min_accepted_gaze_frames}"
            )
        require_unit_float(
            self.min_accepted_gaze_fraction,
            "min_accepted_gaze_fraction",
            error_cls=ConversionContractError,
        )
        require_unit_float(
            self.min_frame_confidence,
            "min_frame_confidence",
            error_cls=ConversionContractError,
        )
        max_hold = require_finite_float(
            self.max_hold_ms, "max_hold_ms", error_cls=ConversionContractError
        )
        if max_hold < 0.0:
            raise ConversionContractError(f"max_hold_ms must be >= 0, got {max_hold}")
        decay = require_finite_float(
            self.hold_decay_rate_s, "hold_decay_rate_s", error_cls=ConversionContractError
        )
        if decay < 0.0:
            raise ConversionContractError(f"hold_decay_rate_s must be >= 0, got {decay}")
        max_y = require_finite_float(
            self.max_abs_yaw_deg, "max_abs_yaw_deg", error_cls=ConversionContractError
        )
        max_p = require_finite_float(
            self.max_abs_pitch_deg, "max_abs_pitch_deg", error_cls=ConversionContractError
        )
        if max_y <= 0.0 or max_y > 85.0:
            raise ConversionContractError(f"max_abs_yaw_deg must be in (0, 85], got {max_y}")
        if max_p <= 0.0 or max_p > 75.0:
            raise ConversionContractError(f"max_abs_pitch_deg must be in (0, 75], got {max_p}")
        if not isinstance(self.occlusion_policy, OcclusionPolicy):
            raise ConversionContractError(
                f"occlusion_policy must be OcclusionPolicy, got {self.occlusion_policy!r}"
            )
        require_exact_bool(
            self.allow_directive_only,
            "allow_directive_only",
            error_cls=ConversionContractError,
        )
        if self.expected_frames is not None:
            ef = require_exact_int(
                self.expected_frames,
                "expected_frames",
                non_negative=False,
                error_cls=ConversionContractError,
            )
            if ef < 1:
                raise ConversionContractError(f"expected_frames must be >= 1, got {ef}")
        if self.expected_character_revision is not None:
            require_nonempty_str(
                self.expected_character_revision,
                "expected_character_revision",
                error_cls=ConversionContractError,
            )
        if self.expected_padded_samples_48k is not None:
            pad = require_exact_int(
                self.expected_padded_samples_48k,
                "expected_padded_samples_48k",
                non_negative=True,
                error_cls=ConversionContractError,
            )
            if pad >= OCULAR_TICK_48K_25HZ:
                raise ConversionContractError(
                    f"expected_padded_samples_48k ({pad}) must be < {OCULAR_TICK_48K_25HZ}"
                )

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["occlusion_policy"] = (
            self.occlusion_policy.value
            if isinstance(self.occlusion_policy, OcclusionPolicy)
            else str(self.occlusion_policy)
        )
        return out


@dataclass(frozen=True)
class OcularRecord:
    """Strictly validated wire representation of one v3.ocular OcularSample JSONL record."""

    line_number: int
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
    active_directive_id: str | None
    directed_sustained_closure: bool
    epoch_transition: bool
    # Confidence fields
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
    # Raw fields
    raw_left_aperture_norm: float | None
    raw_right_aperture_norm: float | None
    raw_mean_aperture_norm: float | None
    raw_left_iris_occluded: bool
    raw_right_iris_occluded: bool
    raw_left_iris_smeared: bool
    raw_right_iris_smeared: bool
    raw_left_gaze_yaw_rad: float | None
    raw_left_gaze_pitch_rad: float | None
    raw_right_gaze_yaw_rad: float | None
    raw_right_gaze_pitch_rad: float | None
    raw_observed_lid_phase: str
    # Corrected control fields
    lid_phase: str
    closure_classification: str
    stall_corrected: bool
    version_yaw_rad: float
    version_pitch_rad: float
    vergence_rad: float
    left_gaze_yaw_rad: float
    left_gaze_pitch_rad: float
    right_gaze_yaw_rad: float
    right_gaze_pitch_rad: float
    left_gaze_vec_head: tuple[float, float, float]
    right_gaze_vec_head: tuple[float, float, float]
    fixation_point_head_m: tuple[float, float, float]
    fixation_distance_m: float
    gaze_phase: str
    saccade_active: bool
    gaze_held_through_occlusion: bool

    @classmethod
    def from_wire_dict(cls, data: Mapping[str, Any], *, line_number: int) -> "OcularRecord":
        ctx = f"line {line_number}"
        if not isinstance(data, Mapping):
            raise TrackSchemaError(f"{ctx}: expected JSON object, got {type(data).__name__}")

        schema_version = require_exact_int(
            _require_key(data, "schema_version", ctx), f"{ctx}.schema_version", non_negative=True
        )
        if schema_version != OCULAR_SCHEMA_VERSION:
            raise TrackSchemaError(
                f"{ctx}: unsupported ocular schema_version {schema_version} (expected {OCULAR_SCHEMA_VERSION})"
            )

        run = require_nonempty_str(_require_key(data, "run", ctx), f"{ctx}.run")
        session = require_nonempty_str(_require_key(data, "session", ctx), f"{ctx}.session")
        turn = require_nonempty_str(_require_key(data, "turn", ctx), f"{ctx}.turn")
        epoch = require_exact_int(_require_key(data, "epoch", ctx), f"{ctx}.epoch", non_negative=True)
        sequence = require_exact_int(_require_key(data, "sequence", ctx), f"{ctx}.sequence", non_negative=True)
        frame_index = require_exact_int(
            _require_key(data, "frame_index", ctx), f"{ctx}.frame_index", non_negative=True
        )
        cadence_hz = require_exact_int(
            _require_key(data, "cadence_hz", ctx), f"{ctx}.cadence_hz", non_negative=True
        )
        sample_rate_hz = require_exact_int(
            _require_key(data, "sample_rate_hz", ctx), f"{ctx}.sample_rate_hz", non_negative=True
        )
        first_sample = require_exact_int(
            _require_key(data, "first_sample_48k", ctx), f"{ctx}.first_sample_48k", non_negative=True
        )
        end_sample = require_exact_int(
            _require_key(data, "end_sample_48k", ctx), f"{ctx}.end_sample_48k", non_negative=True
        )
        center_sample = require_exact_int(
            _require_key(data, "center_sample_48k", ctx), f"{ctx}.center_sample_48k", non_negative=True
        )
        valid_samples = require_exact_int(
            _require_key(data, "valid_samples_48k", ctx), f"{ctx}.valid_samples_48k", non_negative=True
        )
        group_index = require_exact_int(
            _require_key(data, "group_index", ctx), f"{ctx}.group_index", non_negative=True
        )
        group_frame_offset = require_exact_int(
            _require_key(data, "group_frame_offset", ctx), f"{ctx}.group_frame_offset", non_negative=True
        )
        is_group_boundary = require_exact_bool(
            _require_key(data, "is_group_boundary", ctx), f"{ctx}.is_group_boundary"
        )
        character_revision = require_nonempty_str(
            _require_key(data, "character_revision", ctx), f"{ctx}.character_revision"
        )
        basis_revision = require_nonempty_str(
            _require_key(data, "basis_revision", ctx), f"{ctx}.basis_revision"
        )
        if basis_revision != OCULAR_BASIS_REVISION:
            raise TrackSchemaError(
                f"{ctx}: unsupported ocular basis_revision {basis_revision!r} "
                f"(expected {OCULAR_BASIS_REVISION!r})"
            )
        source_basis_revision = require_nonempty_str(
            _require_key(data, "source_basis_revision", ctx), f"{ctx}.source_basis_revision"
        )
        trace_kind = require_nonempty_str(_require_key(data, "trace_kind", ctx), f"{ctx}.trace_kind")
        if trace_kind not in VALID_TRACE_KINDS:
            raise TrackSchemaError(f"{ctx}: invalid trace_kind {trace_kind!r}")
        outcome = require_nonempty_str(_require_key(data, "outcome", ctx), f"{ctx}.outcome")
        if outcome not in VALID_OUTCOMES:
            raise TrackSchemaError(f"{ctx}: unsupported outcome {outcome!r}")
        discontinuity = require_exact_bool(_require_key(data, "discontinuity", ctx), f"{ctx}.discontinuity")
        monotonic_ns = require_exact_int(
            _require_key(data, "monotonic_ns", ctx), f"{ctx}.monotonic_ns", non_negative=True
        )

        # Reject resampled or non-25Hz tracks immediately
        resample_val = data.get("resample")
        if resample_val is not None:
            raise FrameAlignmentError(
                f"{ctx}: resampled ocular track rejected (expected native 25 Hz with resample=null)"
            )
        if cadence_hz != OCULAR_CADENCE_HZ_25:
            raise FrameAlignmentError(
                f"{ctx}: expected native 25 Hz ocular track (cadence_hz=25), got cadence_hz={cadence_hz}"
            )
        if sample_rate_hz != OCULAR_SAMPLE_RATE_HZ:
            raise FrameAlignmentError(
                f"{ctx}: expected sample_rate_hz={OCULAR_SAMPLE_RATE_HZ}, got {sample_rate_hz}"
            )
        if end_sample - first_sample != OCULAR_TICK_48K_25HZ:
            raise FrameAlignmentError(
                f"{ctx}: expected 25 Hz 48 kHz tick of {OCULAR_TICK_48K_25HZ} samples, "
                f"got [{first_sample}, {end_sample}) ({end_sample - first_sample} samples)"
            )
        expected_center = (first_sample + end_sample) // 2
        if center_sample != expected_center:
            raise FrameAlignmentError(
                f"{ctx}: center_sample_48k ({center_sample}) != interval midpoint ({expected_center})"
            )
        if valid_samples <= 0 or valid_samples > OCULAR_TICK_48K_25HZ:
            raise FrameAlignmentError(
                f"{ctx}: valid_samples_48k ({valid_samples}) must be in [1, {OCULAR_TICK_48K_25HZ}]"
            )

        # Optional head_pose_v3 validation when present
        hp = data.get("head_pose_v3")
        if hp is not None:
            if not isinstance(hp, Mapping):
                raise TrackSchemaError(f"{ctx}.head_pose_v3 must be null or object")
            for k in ("yaw_deg", "pitch_deg", "roll_deg"):
                require_finite_float(_require_key(hp, k, f"{ctx}.head_pose_v3"), f"{ctx}.head_pose_v3.{k}")

        active_dir_raw = data.get("active_directive_id")
        if active_dir_raw is not None:
            active_dir_id: str | None = require_nonempty_str(
                active_dir_raw, f"{ctx}.active_directive_id"
            )
        else:
            active_dir_id = None
        directed_sustained_closure = require_exact_bool(
            data.get("directed_sustained_closure", False), f"{ctx}.directed_sustained_closure"
        )
        epoch_transition = require_exact_bool(
            data.get("epoch_transition", False), f"{ctx}.epoch_transition"
        )

        # Validate confidence block
        conf = _require_mapping(data, "confidence", ctx)
        cctx = f"{ctx}.confidence"
        tracking_conf = require_unit_float(_require_key(conf, "tracking_confidence", cctx), f"{cctx}.tracking_confidence")
        l_lid_conf = require_unit_float(_require_key(conf, "left_lid_edge_confidence", cctx), f"{cctx}.left_lid_edge_confidence")
        r_lid_conf = require_unit_float(_require_key(conf, "right_lid_edge_confidence", cctx), f"{cctx}.right_lid_edge_confidence")
        lid_conf = require_unit_float(_require_key(conf, "lid_edge_confidence", cctx), f"{cctx}.lid_edge_confidence")
        l_open_conf = require_unit_float(_require_key(conf, "left_open_iris_confidence", cctx), f"{cctx}.left_open_iris_confidence")
        r_open_conf = require_unit_float(_require_key(conf, "right_open_iris_confidence", cctx), f"{cctx}.right_open_iris_confidence")
        open_conf = require_unit_float(_require_key(conf, "open_iris_confidence", cctx), f"{cctx}.open_iris_confidence")
        l_occ_conf = require_unit_float(_require_key(conf, "left_occluded_iris_confidence", cctx), f"{cctx}.left_occluded_iris_confidence")
        r_occ_conf = require_unit_float(_require_key(conf, "right_occluded_iris_confidence", cctx), f"{cctx}.right_occluded_iris_confidence")
        occ_conf = require_unit_float(_require_key(conf, "occluded_iris_confidence", cctx), f"{cctx}.occluded_iris_confidence")
        flicker = require_finite_float(_require_key(conf, "iris_texture_flicker", cctx), f"{cctx}.iris_texture_flicker")
        if flicker < 0.0:
            raise TrackSchemaError(f"{cctx}.iris_texture_flicker must be >= 0, got {flicker}")
        disconj = require_finite_float(_require_key(conf, "binocular_disconjugacy_rad", cctx), f"{cctx}.binocular_disconjugacy_rad")
        if disconj < 0.0:
            raise TrackSchemaError(f"{cctx}.binocular_disconjugacy_rad must be >= 0, got {disconj}")
        gaze_obs_accepted = require_exact_bool(
            _require_key(conf, "gaze_observation_accepted", cctx), f"{cctx}.gaze_observation_accepted"
        )
        lid_ctrl_conf = require_unit_float(_require_key(conf, "lid_control_confidence", cctx), f"{cctx}.lid_control_confidence")
        gaze_ctrl_conf = require_unit_float(_require_key(conf, "gaze_control_confidence", cctx), f"{cctx}.gaze_control_confidence")

        # Validate raw block
        raw = _require_mapping(data, "raw", ctx)
        rctx = f"{ctx}.raw"
        raw_l_ap = require_opt_finite_float(_require_key(raw, "left_aperture_norm", rctx), f"{rctx}.left_aperture_norm")
        raw_r_ap = require_opt_finite_float(_require_key(raw, "right_aperture_norm", rctx), f"{rctx}.right_aperture_norm")
        raw_m_ap = require_opt_finite_float(_require_key(raw, "mean_aperture_norm", rctx), f"{rctx}.mean_aperture_norm")
        for ap_name, ap_val in (
            ("left_aperture_norm", raw_l_ap),
            ("right_aperture_norm", raw_r_ap),
            ("mean_aperture_norm", raw_m_ap),
        ):
            if ap_val is not None and ap_val < 0.0:
                raise TrackSchemaError(f"{rctx}.{ap_name} must be >= 0, got {ap_val}")
        for cl_name in ("left_lid_closure", "right_lid_closure", "mean_lid_closure"):
            cl_val = require_opt_finite_float(_require_key(raw, cl_name, rctx), f"{rctx}.{cl_name}")
            if cl_val is not None and (cl_val < 0.0 or cl_val > 1.0):
                raise TrackSchemaError(f"{rctx}.{cl_name} must be in [0, 1], got {cl_val}")
        require_unit_float(_require_key(raw, "left_pupil_visible_fraction", rctx), f"{rctx}.left_pupil_visible_fraction")
        require_unit_float(_require_key(raw, "right_pupil_visible_fraction", rctx), f"{rctx}.right_pupil_visible_fraction")
        require_unit_float(_require_key(raw, "expressive_closure_score", rctx), f"{rctx}.expressive_closure_score")

        raw_l_occ = require_exact_bool(_require_key(raw, "left_iris_occluded", rctx), f"{rctx}.left_iris_occluded")
        raw_r_occ = require_exact_bool(_require_key(raw, "right_iris_occluded", rctx), f"{rctx}.right_iris_occluded")
        raw_l_smear = require_exact_bool(_require_key(raw, "left_iris_smeared", rctx), f"{rctx}.left_iris_smeared")
        raw_r_smear = require_exact_bool(_require_key(raw, "right_iris_smeared", rctx), f"{rctx}.right_iris_smeared")
        raw_l_yaw = require_opt_finite_float(_require_key(raw, "left_gaze_yaw_rad", rctx), f"{rctx}.left_gaze_yaw_rad")
        raw_l_pitch = require_opt_finite_float(_require_key(raw, "left_gaze_pitch_rad", rctx), f"{rctx}.left_gaze_pitch_rad")
        raw_r_yaw = require_opt_finite_float(_require_key(raw, "right_gaze_yaw_rad", rctx), f"{rctx}.right_gaze_yaw_rad")
        raw_r_pitch = require_opt_finite_float(_require_key(raw, "right_gaze_pitch_rad", rctx), f"{rctx}.right_gaze_pitch_rad")
        require_opt_finite_float(_require_key(raw, "version_yaw_rad", rctx), f"{rctx}.version_yaw_rad")
        require_opt_finite_float(_require_key(raw, "version_pitch_rad", rctx), f"{rctx}.version_pitch_rad")
        require_opt_finite_float(_require_key(raw, "vergence_rad", rctx), f"{rctx}.vergence_rad")

        # Enforce v3.ocular's occluded-pupil non-emission invariant
        if raw_l_occ and (raw_l_yaw is not None or raw_l_pitch is not None):
            raise TrackSchemaError(
                f"{rctx}: left_iris_occluded=True must not emit raw left gaze angles"
            )
        if raw_r_occ and (raw_r_yaw is not None or raw_r_pitch is not None):
            raise TrackSchemaError(
                f"{rctx}: right_iris_occluded=True must not emit raw right gaze angles"
            )

        raw_lid_phase = require_nonempty_str(_require_key(raw, "observed_lid_phase", rctx), f"{rctx}.observed_lid_phase")
        if raw_lid_phase not in VALID_LID_PHASES:
            raise TrackSchemaError(f"{rctx}: invalid observed_lid_phase {raw_lid_phase!r}")

        # Validate corrected block
        cor = _require_mapping(data, "corrected", ctx)
        kctx = f"{ctx}.corrected"
        require_unit_float(_require_key(cor, "left_lid_closure", kctx), f"{kctx}.left_lid_closure")
        require_unit_float(_require_key(cor, "right_lid_closure", kctx), f"{kctx}.right_lid_closure")
        require_finite_float(_require_key(cor, "left_lid_closure_vel_s", kctx), f"{kctx}.left_lid_closure_vel_s")
        require_finite_float(_require_key(cor, "right_lid_closure_vel_s", kctx), f"{kctx}.right_lid_closure_vel_s")
        require_unit_float(_require_key(cor, "left_upper_lid_gaze_coupled", kctx), f"{kctx}.left_upper_lid_gaze_coupled")
        require_unit_float(_require_key(cor, "right_upper_lid_gaze_coupled", kctx), f"{kctx}.right_upper_lid_gaze_coupled")

        lid_phase = require_nonempty_str(_require_key(cor, "lid_phase", kctx), f"{kctx}.lid_phase")
        if lid_phase not in VALID_LID_PHASES:
            raise TrackSchemaError(f"{kctx}: invalid lid_phase {lid_phase!r}")
        closure_cls = require_nonempty_str(
            _require_key(cor, "closure_classification", kctx), f"{kctx}.closure_classification"
        )
        if closure_cls not in VALID_CLOSURE_CLASSIFICATIONS:
            raise TrackSchemaError(f"{kctx}: invalid closure_classification {closure_cls!r}")
        closed_dwell = require_finite_float(_require_key(cor, "closed_dwell_ms", kctx), f"{kctx}.closed_dwell_ms")
        if closed_dwell < 0.0:
            raise TrackSchemaError(f"{kctx}.closed_dwell_ms must be >= 0, got {closed_dwell}")
        stall_corrected = require_exact_bool(_require_key(cor, "stall_corrected", kctx), f"{kctx}.stall_corrected")

        version_yaw_rad = require_finite_float(_require_key(cor, "version_yaw_rad", kctx), f"{kctx}.version_yaw_rad")
        version_pitch_rad = require_finite_float(_require_key(cor, "version_pitch_rad", kctx), f"{kctx}.version_pitch_rad")
        vergence_rad = require_finite_float(_require_key(cor, "vergence_rad", kctx), f"{kctx}.vergence_rad")
        if vergence_rad < 0.0:
            raise TrackSchemaError(f"{kctx}.vergence_rad must be >= 0, got {vergence_rad}")
        require_finite_float(_require_key(cor, "version_yaw_vel_rad_s", kctx), f"{kctx}.version_yaw_vel_rad_s")
        require_finite_float(_require_key(cor, "version_pitch_vel_rad_s", kctx), f"{kctx}.version_pitch_vel_rad_s")
        require_finite_float(_require_key(cor, "vergence_vel_rad_s", kctx), f"{kctx}.vergence_vel_rad_s")

        left_yaw_rad = require_finite_float(_require_key(cor, "left_gaze_yaw_rad", kctx), f"{kctx}.left_gaze_yaw_rad")
        left_pitch_rad = require_finite_float(_require_key(cor, "left_gaze_pitch_rad", kctx), f"{kctx}.left_gaze_pitch_rad")
        right_yaw_rad = require_finite_float(_require_key(cor, "right_gaze_yaw_rad", kctx), f"{kctx}.right_gaze_yaw_rad")
        right_pitch_rad = require_finite_float(_require_key(cor, "right_gaze_pitch_rad", kctx), f"{kctx}.right_gaze_pitch_rad")

        l_vec = require_finite_tuple(_require_key(cor, "left_gaze_vec_head", kctx), f"{kctx}.left_gaze_vec_head", 3)
        r_vec = require_finite_tuple(_require_key(cor, "right_gaze_vec_head", kctx), f"{kctx}.right_gaze_vec_head", 3)
        fix_pt = require_finite_tuple(_require_key(cor, "fixation_point_head_m", kctx), f"{kctx}.fixation_point_head_m", 3)
        fix_dist = require_finite_float(_require_key(cor, "fixation_distance_m", kctx), f"{kctx}.fixation_distance_m")
        if fix_dist <= 0.0:
            raise TrackSchemaError(f"{kctx}.fixation_distance_m must be > 0, got {fix_dist}")
        require_finite_tuple(_require_key(cor, "left_eye_rot_6d", kctx), f"{kctx}.left_eye_rot_6d", 6)
        require_finite_tuple(_require_key(cor, "right_eye_rot_6d", kctx), f"{kctx}.right_eye_rot_6d", 6)

        gaze_phase = require_nonempty_str(_require_key(cor, "gaze_phase", kctx), f"{kctx}.gaze_phase")
        if gaze_phase not in VALID_GAZE_PHASES:
            raise TrackSchemaError(f"{kctx}: invalid gaze_phase {gaze_phase!r}")
        saccade_active = require_exact_bool(_require_key(cor, "saccade_active", kctx), f"{kctx}.saccade_active")
        gaze_held = require_exact_bool(
            _require_key(cor, "gaze_held_through_occlusion", kctx),
            f"{kctx}.gaze_held_through_occlusion",
        )

        return cls(
            line_number=line_number,
            schema_version=schema_version,
            run=run,
            session=session,
            turn=turn,
            epoch=epoch,
            sequence=sequence,
            frame_index=frame_index,
            cadence_hz=cadence_hz,
            sample_rate_hz=sample_rate_hz,
            first_sample_48k=first_sample,
            end_sample_48k=end_sample,
            center_sample_48k=center_sample,
            valid_samples_48k=valid_samples,
            group_index=group_index,
            group_frame_offset=group_frame_offset,
            is_group_boundary=is_group_boundary,
            character_revision=character_revision,
            basis_revision=basis_revision,
            source_basis_revision=source_basis_revision,
            trace_kind=trace_kind,
            outcome=outcome,
            discontinuity=discontinuity,
            monotonic_ns=monotonic_ns,
            active_directive_id=active_dir_id,
            directed_sustained_closure=directed_sustained_closure,
            epoch_transition=epoch_transition,
            tracking_confidence=tracking_conf,
            left_lid_edge_confidence=l_lid_conf,
            right_lid_edge_confidence=r_lid_conf,
            lid_edge_confidence=lid_conf,
            left_open_iris_confidence=l_open_conf,
            right_open_iris_confidence=r_open_conf,
            open_iris_confidence=open_conf,
            left_occluded_iris_confidence=l_occ_conf,
            right_occluded_iris_confidence=r_occ_conf,
            occluded_iris_confidence=occ_conf,
            iris_texture_flicker=flicker,
            binocular_disconjugacy_rad=disconj,
            gaze_observation_accepted=gaze_obs_accepted,
            lid_control_confidence=lid_ctrl_conf,
            gaze_control_confidence=gaze_ctrl_conf,
            raw_left_aperture_norm=raw_l_ap,
            raw_right_aperture_norm=raw_r_ap,
            raw_mean_aperture_norm=raw_m_ap,
            raw_left_iris_occluded=raw_l_occ,
            raw_right_iris_occluded=raw_r_occ,
            raw_left_iris_smeared=raw_l_smear,
            raw_right_iris_smeared=raw_r_smear,
            raw_left_gaze_yaw_rad=raw_l_yaw,
            raw_left_gaze_pitch_rad=raw_l_pitch,
            raw_right_gaze_yaw_rad=raw_r_yaw,
            raw_right_gaze_pitch_rad=raw_r_pitch,
            raw_observed_lid_phase=raw_lid_phase,
            lid_phase=lid_phase,
            closure_classification=closure_cls,
            stall_corrected=stall_corrected,
            version_yaw_rad=version_yaw_rad,
            version_pitch_rad=version_pitch_rad,
            vergence_rad=vergence_rad,
            left_gaze_yaw_rad=left_yaw_rad,
            left_gaze_pitch_rad=left_pitch_rad,
            right_gaze_yaw_rad=right_yaw_rad,
            right_gaze_pitch_rad=right_pitch_rad,
            left_gaze_vec_head=(l_vec[0], l_vec[1], l_vec[2]),
            right_gaze_vec_head=(r_vec[0], r_vec[1], r_vec[2]),
            fixation_point_head_m=(fix_pt[0], fix_pt[1], fix_pt[2]),
            fixation_distance_m=fix_dist,
            gaze_phase=gaze_phase,
            saccade_active=saccade_active,
            gaze_held_through_occlusion=gaze_held,
        )


@dataclass(frozen=True)
class ExternalGazeRecord:
    """Exact wire representation of v3.eye_surface.contracts.GazeControlFrame at e755b40."""

    frame_index: int
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    vergence_deg: float = EYE_SURFACE_DEFAULT_VERGENCE_DEG
    confidence: float = 0.0
    fixation_target_head_m: tuple[float, float, float] | None = None
    fixation_target_cam_m: tuple[float, float, float] | None = None
    image_left_occluded: bool | None = None
    image_right_occluded: bool | None = None
    enable_correction: bool = False

    def validate(self) -> None:
        require_exact_int(
            self.frame_index,
            "frame_index",
            non_negative=True,
            error_cls=ConversionContractError,
        )
        require_unit_float(
            self.confidence,
            "confidence",
            error_cls=ConversionContractError,
        )
        verg = require_finite_float(
            self.vergence_deg,
            "vergence_deg",
            error_cls=ConversionContractError,
        )
        if verg < 0.0 or verg > EYE_SURFACE_MAX_SCHEMA_VERGENCE_DEG:
            raise ConversionContractError(
                f"frame {self.frame_index}: vergence_deg must be in [0.0, "
                f"{EYE_SURFACE_MAX_SCHEMA_VERGENCE_DEG}], got {verg}"
            )
        has_angles = self.yaw_deg is not None or self.pitch_deg is not None
        if has_angles and (self.yaw_deg is None or self.pitch_deg is None):
            raise ConversionContractError(
                f"frame {self.frame_index}: both yaw_deg and pitch_deg must be set or both None"
            )
        if has_angles:
            assert self.yaw_deg is not None and self.pitch_deg is not None
            require_finite_float(self.yaw_deg, "yaw_deg", error_cls=ConversionContractError)
            require_finite_float(self.pitch_deg, "pitch_deg", error_cls=ConversionContractError)
        if self.fixation_target_head_m is not None:
            raise ConversionContractError(
                f"frame {self.frame_index}: fixation_target_head_m must be None due to "
                "head-local origin mismatch between v3.ocular and v3.eye_surface"
            )
        if self.fixation_target_cam_m is not None:
            raise ConversionContractError(
                f"frame {self.frame_index}: fixation_target_cam_m must be None"
            )
        if self.image_left_occluded is not None and not isinstance(self.image_left_occluded, bool):
            raise ConversionContractError("image_left_occluded must be bool or None")
        if self.image_right_occluded is not None and not isinstance(self.image_right_occluded, bool):
            raise ConversionContractError("image_right_occluded must be bool or None")
        require_exact_bool(
            self.enable_correction,
            "enable_correction",
            error_cls=ConversionContractError,
        )
        if self.enable_correction and not has_angles:
            raise ConversionContractError(
                f"frame {self.frame_index}: enable_correction=True without explicit yaw_deg/pitch_deg "
                "would silently fall back to analytic gaze under v3.eye_surface analytic_blend"
            )

    def to_wire_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "frame_index": self.frame_index,
            "yaw_deg": self.yaw_deg,
            "pitch_deg": self.pitch_deg,
            "vergence_deg": self.vergence_deg,
            "confidence": self.confidence,
            "fixation_target_head_m": None,
            "fixation_target_cam_m": None,
            "image_left_occluded": self.image_left_occluded,
            "image_right_occluded": self.image_right_occluded,
            "enable_correction": self.enable_correction,
        }


@dataclass(frozen=True)
class BridgeReport:
    """Structured provenance, alignment, gating, and loss diagnostics for one bridge run."""

    schema_version: int
    contract_commit_ref: str
    status: str  # "ok" or "rejected"
    error_code: str | None
    error_message: str | None
    input_path: str | None
    input_sha256: str | None
    output_path: str | None
    output_sha256: str | None
    config: dict[str, Any]
    source_metadata: dict[str, Any]
    counts: dict[str, int]
    confidence_stats: dict[str, float | None]
    angle_bounds_stats: dict[str, Any]
    dropped_controls: dict[str, int]
    limitations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
