"""Typed contracts, error hierarchy, timing records, and replaceable protocols for v3.live_render.

This module is strictly CPU-safe and never imports PyTorch, CUDA, or OpenCV.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from v3.portrait.contracts import (
    ALL_CONTROL_NAMES,
    MOVING_REGION_SIZE,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    RevisionMismatchError,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
    VIDEO_FPS,
    ControlState,
)

DEFAULT_JPEG_QUALITY = 85
DEFAULT_HISTORY_LIMIT = 18_000  # 10 minutes at 30 fps in bounded RAM (no per-frame disk I/O)
TARGET_RENDER_ENCODE_P95_MS = 25.0
FRAME_PERIOD_MS = 1000.0 / float(VIDEO_FPS)


class LiveRenderError(RuntimeError):
    """Base error for the v3.live_render subsystem."""


class AssetValidationError(LiveRenderError):
    """Missing, corrupted, unvetted, or incompatible character, model, or calibration assets."""


class LiveRevisionMismatchError(AssetValidationError, RevisionMismatchError):
    """Fatal error when character_revision or basis_revision disagrees with loaded assets."""


class UnsupportedControlError(LiveRenderError, ValueError):
    """Unsupported control key, invalid ControlState type, or non-finite control/pose value."""


class TimelineError(LiveRenderError, ValueError):
    """Invalid epoch or 48 kHz sample PTS alignment/ordering."""


class StaleEpochError(TimelineError):
    """Rejected render request targeting an epoch older than the active rendered epoch."""


class RendererLifecycleError(LiveRenderError):
    """Invalid renderer lifecycle transition (e.g., render before start, render/start after close)."""


class EncodeError(LiveRenderError):
    """Frame encoding failure or invalid/incomplete encoded JPEG payload."""


def is_exact_int(value: Any) -> bool:
    """Return True iff `value` is an exact integer (excluding booleans)."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value: Any) -> bool:
    """Return True iff `value` is a finite int/float (excluding booleans)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def distribution_stats_ms(values_ns: Sequence[int]) -> dict[str, float | int | None]:
    """Compute latency distribution summary in milliseconds from nanosecond samples."""
    count = len(values_ns)
    if count == 0:
        return {
            "count": 0,
            "min": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
            "mean": None,
        }
    arr = np.asarray(values_ns, dtype=np.float64) / 1e6
    return {
        "count": count,
        "min": round(float(np.min(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
    }


def distribution_stats_int(values: Sequence[int]) -> dict[str, float | int | None]:
    """Compute distribution summary for integer counts/byte sizes."""
    count = len(values)
    if count == 0:
        return {
            "count": 0,
            "min": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
            "mean": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": count,
        "min": int(np.min(arr)),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "p99": round(float(np.percentile(arr, 99)), 1),
        "max": int(np.max(arr)),
        "mean": round(float(np.mean(arr)), 1),
    }


@dataclass(frozen=True)
class BackendMetadata:
    """Immutable metadata describing an initialized persistent character render backend."""

    backend_name: str
    character_id: str
    character_revision: str
    basis_revision: str
    evidence_class: str
    synthetic_or_measured: str  # "measured" | "synthetic"
    device: str
    output_width: int = OUTPUT_WIDTH
    output_height: int = OUTPUT_HEIGHT
    moving_region_size: int = MOVING_REGION_SIZE
    supported_controls: frozenset[str] = field(default_factory=lambda: frozenset(ALL_CONTROL_NAMES))
    compiled_active: bool = False
    compositor_cuda: bool = False
    extract_feature_calls: int = 1
    manifest_path: str | None = None
    calibration_path: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.backend_name or not isinstance(self.backend_name, str):
            raise ValueError("backend_name must be a non-empty string")
        if not self.character_revision or not isinstance(self.character_revision, str):
            raise ValueError("character_revision must be a non-empty string")
        if not self.basis_revision or not isinstance(self.basis_revision, str):
            raise ValueError("basis_revision must be a non-empty string")
        if self.synthetic_or_measured not in {"measured", "synthetic"}:
            raise ValueError(
                f"synthetic_or_measured must be 'measured' or 'synthetic', got {self.synthetic_or_measured!r}"
            )
        if not is_exact_int(self.output_width) or self.output_width <= 0:
            raise ValueError(f"output_width must be positive int, got {self.output_width!r}")
        if not is_exact_int(self.output_height) or self.output_height <= 0:
            raise ValueError(f"output_height must be positive int, got {self.output_height!r}")
        if not is_exact_int(self.moving_region_size) or self.moving_region_size <= 0:
            raise ValueError(f"moving_region_size must be positive int, got {self.moving_region_size!r}")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["supported_controls"] = sorted(self.supported_controls)
        return payload


@dataclass(frozen=True)
class BackendFrame:
    """Completed full-shot RGB frame plus backend-level render/compose timings."""

    rgb_frame: np.ndarray  # (H, W, 3) uint8 RGB
    render_model_ns: int
    compose_ns: int
    render_total_ns: int
    applied_pose_deg: tuple[float, float, float]
    surface_idx: int = 0
    seam_l1_linear: float = 0.0
    background_restoration_l1_u8: float = 0.0

    def __post_init__(self) -> None:
        for field_name in ("render_model_ns", "compose_ns", "render_total_ns"):
            val = getattr(self, field_name)
            if not is_exact_int(val) or val < 0:
                raise ValueError(f"BackendFrame.{field_name} must be a non-negative int, got {val!r}")
        if (
            not isinstance(self.applied_pose_deg, tuple)
            or len(self.applied_pose_deg) != 3
            or not all(is_finite_number(x) for x in self.applied_pose_deg)
        ):
            raise ValueError(
                f"BackendFrame.applied_pose_deg must be a 3-tuple of finite numbers, got {self.applied_pose_deg!r}"
            )


@dataclass(frozen=True)
class FrameTiming:
    """Per-frame completed render and encode timing telemetry (no raw image data)."""

    seq: int
    epoch: int
    turn: int
    pts: int
    end_sample: int
    epoch_frame_index: int
    epoch_reset: bool
    pts_gap_samples: int
    render_start_monotonic_ns: int
    render_done_monotonic_ns: int
    encode_done_monotonic_ns: int
    render_model_ns: int
    compose_ns: int
    render_ns: int
    encode_ns: int
    total_ns: int
    jpeg_bytes: int
    jpeg_sha256_prefix: str
    distinct_from_previous: bool
    applied_pose_deg: tuple[float, float, float]
    surface_idx: int
    seam_l1_linear: float
    background_restoration_l1_u8: float
    character_revision: str
    basis_revision: str
    evidence_class: str
    synthetic_or_measured: str
    thread_id: int

    @property
    def render_ms(self) -> float:
        return self.render_ns / 1e6

    @property
    def encode_ms(self) -> float:
        return self.encode_ns / 1e6

    @property
    def total_ms(self) -> float:
        return self.total_ns / 1e6

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RenderBackend(Protocol):
    """Replaceable single-character persistent full-shot render backend contract."""

    def start(self) -> BackendMetadata:
        """Load and cache static assets/weights and warm up the backend once."""
        ...

    def render_frame(self, *, state: ControlState, pts: int, epoch: int) -> BackendFrame:
        """Render one completed full-shot RGB frame from a normalized ControlState."""
        ...

    def close(self) -> None:
        """Release model, compositor, and GPU surface resources idempotently."""
        ...

    def memory_stats_mib(self) -> dict[str, float]:
        """Return current/peak backend memory stats in MiB without mutating state."""
        ...


class FrameEncoder(Protocol):
    """Replaceable frame encoder contract (JPEG local measurement transport by default)."""

    encoding: str
    quality: int
    backend_name: str

    def encode(self, rgb_frame: np.ndarray) -> bytes:
        """Encode one completed RGB uint8 full-shot frame into complete payload bytes."""
        ...


def validate_and_normalize_control_state(
    state: Any,
    *,
    metadata: BackendMetadata,
    pts: int,
    epoch: int,
) -> ControlState:
    """Validate `state` strictly against V3 control & revision contracts and bind revisions.

    - Rejects non-ControlState values, unknown control keys, unsupported non-zero canonical
      controls, non-finite numbers, booleans, negative breath amplitude, invalid turn, and
      non-empty revision mismatches.
    - Empty `character_revision` or `basis_revision` (e.g., from an independent continuous
      motion driver) binds cleanly to the loaded backend revisions.
    - Propagates authoritative `epoch` and `frame_id = pts // SAMPLES_PER_FRAME`.
    """
    if not isinstance(state, ControlState):
        raise UnsupportedControlError(
            f"state must be a v3.portrait.contracts.ControlState instance, got {type(state).__name__}"
        )

    for attr_name in ("yaw_deg", "pitch_deg", "roll_deg", "breath_phase_rad", "breath_amplitude"):
        val = getattr(state, attr_name)
        if not is_finite_number(val):
            raise UnsupportedControlError(
                f"ControlState.{attr_name} must be a finite number, got {val!r}"
            )
    if float(state.breath_amplitude) < 0.0:
        raise UnsupportedControlError(
            f"ControlState.breath_amplitude must be >= 0.0, got {state.breath_amplitude!r}"
        )

    if not is_exact_int(state.turn) or state.turn < 0:
        raise UnsupportedControlError(
            f"ControlState.turn must be a non-negative integer, got {state.turn!r}"
        )
    if not isinstance(state.label, str):
        raise UnsupportedControlError(
            f"ControlState.label must be a str, got {type(state.label).__name__}"
        )

    if not isinstance(state.character_revision, str):
        raise UnsupportedControlError(
            f"ControlState.character_revision must be a str, got {type(state.character_revision).__name__}"
        )
    if not isinstance(state.basis_revision, str):
        raise UnsupportedControlError(
            f"ControlState.basis_revision must be a str, got {type(state.basis_revision).__name__}"
        )
    if state.character_revision and state.character_revision != metadata.character_revision:
        raise LiveRevisionMismatchError(
            f"ControlState character_revision {state.character_revision!r} != loaded "
            f"{metadata.character_revision!r}"
        )
    if state.basis_revision and state.basis_revision != metadata.basis_revision:
        raise LiveRevisionMismatchError(
            f"ControlState basis_revision {state.basis_revision!r} != loaded "
            f"{metadata.basis_revision!r}"
        )

    if not isinstance(state.controls, Mapping):
        raise UnsupportedControlError(
            f"ControlState.controls must be a mapping, got {type(state.controls).__name__}"
        )

    canonical_controls = frozenset(ALL_CONTROL_NAMES)
    supported = metadata.supported_controls
    unknown_keys: list[str] = []
    unsupported_active_keys: list[str] = []
    parsed_controls: dict[str, float] = {}

    for key, raw_val in state.controls.items():
        if not isinstance(key, str):
            raise UnsupportedControlError(
                f"ControlState.controls keys must be strings, got {key!r}"
            )
        if not is_finite_number(raw_val):
            raise UnsupportedControlError(
                f"Control {key!r} must be a finite number, got {raw_val!r}"
            )
        fval = float(raw_val)
        if key not in canonical_controls and key not in supported:
            unknown_keys.append(key)
        elif key not in supported:
            if abs(fval) > 0.0:
                unsupported_active_keys.append(key)
        else:
            parsed_controls[key] = fval

    if unknown_keys:
        raise UnsupportedControlError(
            f"Unsupported control key(s): {sorted(unknown_keys)}; "
            f"supported controls: {sorted(supported)}"
        )
    if unsupported_active_keys:
        raise UnsupportedControlError(
            f"Control(s) not supported by backend {metadata.backend_name!r}: "
            f"{sorted(unsupported_active_keys)}; supported controls: {sorted(supported)}"
        )

    normalized_controls = {k: parsed_controls.get(k, 0.0) for k in sorted(supported)}

    return ControlState(
        yaw_deg=float(state.yaw_deg),
        pitch_deg=float(state.pitch_deg),
        roll_deg=float(state.roll_deg),
        controls=normalized_controls,
        breath_phase_rad=float(state.breath_phase_rad),
        breath_amplitude=float(state.breath_amplitude),
        character_revision=metadata.character_revision,
        basis_revision=metadata.basis_revision,
        epoch=epoch,
        turn=state.turn,
        frame_id=pts // SAMPLES_PER_FRAME,
        label=state.label,
    )


__all__ = [
    "ALL_CONTROL_NAMES",
    "AssetValidationError",
    "BackendFrame",
    "BackendMetadata",
    "ControlState",
    "DEFAULT_HISTORY_LIMIT",
    "DEFAULT_JPEG_QUALITY",
    "EncodeError",
    "FRAME_PERIOD_MS",
    "FrameEncoder",
    "FrameTiming",
    "LiveRenderError",
    "LiveRevisionMismatchError",
    "MOVING_REGION_SIZE",
    "OUTPUT_HEIGHT",
    "OUTPUT_WIDTH",
    "RenderBackend",
    "RendererLifecycleError",
    "SAMPLE_RATE_HZ",
    "SAMPLES_PER_FRAME",
    "StaleEpochError",
    "TARGET_RENDER_ENCODE_P95_MS",
    "TimelineError",
    "UnsupportedControlError",
    "VIDEO_FPS",
    "distribution_stats_int",
    "distribution_stats_ms",
    "is_exact_int",
    "is_finite_number",
    "validate_and_normalize_control_state",
]
