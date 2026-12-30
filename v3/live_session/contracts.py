"""Binding contracts, configuration, protocols, and errors for v3.live_session.

Matches the shared interfaces frozen in docs/v3/LIVE_SLICE.md at commit ed829ef
using Python 3.11+ standard library only so imports remain CPU-safe.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol, TypedDict, runtime_checkable

# Canonical V3 presentation timeline constants (48 kHz audio, 30 Hz video ticks).
SAMPLE_RATE_HZ: int = 48_000
VIDEO_FPS: int = 30
SAMPLES_PER_TICK: int = SAMPLE_RATE_HZ // VIDEO_FPS  # 1,600 exact samples per tick
BYTES_PER_SAMPLE: int = 2  # mono signed 16-bit little-endian PCM
BYTES_PER_TICK: int = SAMPLES_PER_TICK * BYTES_PER_SAMPLE  # 3,200 bytes per tick

SILENCE_TICK_PCM: bytes = b"\x00" * BYTES_PER_TICK

# Default buffering and transport limits (V3_ONE_AVATAR_PLAN.md §3.1, FEASIBILITY.md §7).
# Collapsed from legacy 2x30,720 (1,280 ms) double-buffering into ONE bounded 160-320 ms
# prepared queue with <=40 ms (1,920 samples) irreversible sender exposure cap.
DEFAULT_MAX_UNACKED_TICKS: int = 6  # 200 ms receiver/playback window limit
DEFAULT_MAX_PCM_QUEUE_SAMPLES: int = 15_360  # 320 ms prepared PCM cap at 48 kHz (collapsed from 30,720)
DEFAULT_MAX_IRREVERSIBLE_SENDER_SAMPLES: int = 1_920  # 40 ms irreversible sender exposure cap at 48 kHz
DEFAULT_STARTUP_LEAD_SAMPLES: int = SAMPLES_PER_TICK  # 1 complete tick before speech onset
DEFAULT_MAX_MOTION_SNAPSHOTS: int = 16
DEFAULT_SHUTDOWN_TIMEOUT_S: float = 5.0
DEFAULT_CANCEL_RETRY_INTERVAL_S: float = 0.025

VALID_TRACE_KINDS: frozenset[str] = frozenset({"measured", "synthetic"})


class SessionError(RuntimeError):
    """Base error raised by v3.live_session."""


class SessionStateError(SessionError):
    """Raised when an operation is invalid for the current session lifecycle state."""


class SessionClosedError(SessionStateError):
    """Raised when an operation is attempted on a closed session."""


class ProviderError(SessionError):
    """Base error for failures originating in an injected voice, motion, or render provider."""

    def __init__(
        self,
        message: str,
        *,
        stage: str,
        epoch: int | None = None,
        pts: int | None = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.epoch = epoch
        self.pts = pts


class VoiceProviderError(ProviderError):
    """Raised when the voice provider fails or violates the 48 kHz s16le PCM contract."""

    def __init__(
        self,
        message: str,
        *,
        epoch: int | None = None,
        pts: int | None = None,
    ) -> None:
        super().__init__(message, stage="voice", epoch=epoch, pts=pts)


class MotionProviderError(ProviderError):
    """Raised when the motion provider fails during step, snapshot, restore, or interrupt."""

    def __init__(
        self,
        message: str,
        *,
        epoch: int | None = None,
        pts: int | None = None,
    ) -> None:
        super().__init__(message, stage="motion", epoch=epoch, pts=pts)


class RendererProviderError(ProviderError):
    """Raised when the renderer provider fails or returns invalid frame bytes."""

    def __init__(
        self,
        message: str,
        *,
        epoch: int | None = None,
        pts: int | None = None,
    ) -> None:
        super().__init__(message, stage="renderer", epoch=epoch, pts=pts)


class RevisionMismatchError(MotionProviderError):
    """Fatal error when a ControlState carries mismatched character or basis revisions."""


class SessionPacket(TypedDict):
    """Exact packet shape returned by Session.pull(*, timeout)."""

    epoch: int
    pts: int
    pcm: bytes
    jpeg: bytes
    listening: bool
    valid_samples: int


@runtime_checkable
class VoiceProvider(Protocol):
    """Binding interface for v3.live_voice.Voice."""

    def start(self) -> None: ...

    def stream(self, *, text: str, epoch: int) -> Iterator[bytes]: ...

    def cancel(self, *, epoch: int) -> None: ...

    def close(self) -> None: ...


@runtime_checkable
class MotionProvider(Protocol):
    """Binding interface for v3.live_motion.Motion."""

    def step(self, *, pts: int, pcm: bytes, listening: bool) -> Any: ...

    def interrupt(self) -> None: ...

    def snapshot(self) -> Any: ...

    def restore(self, state: Any) -> None: ...


@runtime_checkable
class RendererProvider(Protocol):
    """Binding interface for v3.live_render.Renderer."""

    def start(self) -> None: ...

    def render(self, *, state: Any, pts: int, epoch: int) -> bytes: ...

    def close(self) -> None: ...


def validate_providers(*, voice: Any, motion: Any, renderer: Any) -> None:
    """Explicitly validate injected providers without substituting test doubles."""
    if voice is None:
        raise TypeError("voice provider is required and cannot be None")
    if motion is None:
        raise TypeError("motion provider is required and cannot be None")
    if renderer is None:
        raise TypeError("renderer provider is required and cannot be None")

    for name, obj, required in (
        ("voice", voice, ("start", "stream", "cancel", "close")),
        ("motion", motion, ("step", "interrupt", "snapshot", "restore")),
        ("renderer", renderer, ("start", "render", "close")),
    ):
        missing = [attr for attr in required if not callable(getattr(obj, attr, None))]
        if missing:
            raise TypeError(
                f"{name} provider is missing required callable method(s): {', '.join(missing)}"
            )


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


@dataclass(frozen=True)
class SessionConfig:
    """Runtime scheduling, buffering, shutdown, and trace configuration for Session."""

    max_unacked_ticks: int = DEFAULT_MAX_UNACKED_TICKS
    max_pcm_queue_samples: int = DEFAULT_MAX_PCM_QUEUE_SAMPLES
    max_irreversible_sender_samples: int = DEFAULT_MAX_IRREVERSIBLE_SENDER_SAMPLES
    max_output_queue_samples: int | None = None
    startup_lead_samples: int = DEFAULT_STARTUP_LEAD_SAMPLES
    max_motion_snapshots: int | None = None
    # None uses exact rational 1/30 s pacing; float >= 0 overrides tick period (e.g. fast CPU tests).
    tick_period_s: float | None = None
    max_catchup_ticks: int = 1
    enable_drift_servo: bool = True
    drift_servo_target_lead_samples: float | None = None
    drift_servo_max_ppm: float = 500.0
    shutdown_timeout_s: float = DEFAULT_SHUTDOWN_TIMEOUT_S
    cancel_retry_interval_s: float = DEFAULT_CANCEL_RETRY_INTERVAL_S
    # Optional R0-compatible trace output and telemetry callback (never logs raw text/PCM/JPEG).
    trace_path: Path | str | None = None
    trace_kind: str = "measured"
    run_id: str = "live-session"
    session_id: str = "session-0"
    clock_id: str = "presentation-48k"
    expected_character_revision: str | None = None
    expected_basis_revision: str | None = None
    on_event: Callable[[dict[str, Any]], None] | None = None

    def __post_init__(self) -> None:
        if not _is_exact_int(self.max_unacked_ticks) or self.max_unacked_ticks < 1:
            raise ValueError(f"max_unacked_ticks must be an int >= 1, got {self.max_unacked_ticks!r}")
        if (
            not _is_exact_int(self.max_pcm_queue_samples)
            or self.max_pcm_queue_samples < SAMPLES_PER_TICK
        ):
            raise ValueError(
                f"max_pcm_queue_samples must be an int >= {SAMPLES_PER_TICK}, "
                f"got {self.max_pcm_queue_samples!r}"
            )
        if (
            not _is_exact_int(self.max_irreversible_sender_samples)
            or self.max_irreversible_sender_samples < 1
        ):
            raise ValueError(
                "max_irreversible_sender_samples must be an int >= 1, "
                f"got {self.max_irreversible_sender_samples!r}"
            )
        if not _is_finite_real(self.drift_servo_max_ppm) or float(self.drift_servo_max_ppm) <= 0.0:
            raise ValueError(
                f"drift_servo_max_ppm must be finite > 0, got {self.drift_servo_max_ppm!r}"
            )
        if self.max_output_queue_samples is not None:
            if (
                not _is_exact_int(self.max_output_queue_samples)
                or self.max_output_queue_samples < SAMPLES_PER_TICK
            ):
                raise ValueError(
                    f"max_output_queue_samples must be an int >= {SAMPLES_PER_TICK}, "
                    f"got {self.max_output_queue_samples!r}"
                )
        if (
            not _is_exact_int(self.startup_lead_samples)
            or self.startup_lead_samples < SAMPLES_PER_TICK
            or self.startup_lead_samples > self.max_pcm_queue_samples
        ):
            raise ValueError(
                f"startup_lead_samples must be in [{SAMPLES_PER_TICK}, {self.max_pcm_queue_samples}], "
                f"got {self.startup_lead_samples!r}"
            )
        if self.max_motion_snapshots is not None:
            if (
                not _is_exact_int(self.max_motion_snapshots)
                or self.max_motion_snapshots < self.max_unacked_ticks
            ):
                raise ValueError(
                    f"max_motion_snapshots must be None or an int >= max_unacked_ticks "
                    f"({self.max_unacked_ticks}), got {self.max_motion_snapshots!r}"
                )
        if self.tick_period_s is not None:
            if not _is_finite_real(self.tick_period_s) or float(self.tick_period_s) < 0.0:
                raise ValueError(
                    f"tick_period_s must be None or a finite number >= 0, got {self.tick_period_s!r}"
                )
        if not _is_exact_int(self.max_catchup_ticks) or self.max_catchup_ticks < 0:
            raise ValueError(
                f"max_catchup_ticks must be an int >= 0, got {self.max_catchup_ticks!r}"
            )
        if not _is_finite_real(self.shutdown_timeout_s) or float(self.shutdown_timeout_s) <= 0.0:
            raise ValueError(
                f"shutdown_timeout_s must be a finite number > 0, got {self.shutdown_timeout_s!r}"
            )
        if (
            not _is_finite_real(self.cancel_retry_interval_s)
            or float(self.cancel_retry_interval_s) <= 0.0
        ):
            raise ValueError(
                "cancel_retry_interval_s must be a finite number > 0, "
                f"got {self.cancel_retry_interval_s!r}"
            )
        if self.trace_kind not in VALID_TRACE_KINDS:
            raise ValueError(
                f"trace_kind must be one of {sorted(VALID_TRACE_KINDS)}, got {self.trace_kind!r}"
            )
        for field_name in ("run_id", "session_id", "clock_id"):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if self.on_event is not None and not callable(self.on_event):
            raise TypeError("on_event must be callable or None")

    @property
    def effective_output_queue_ticks(self) -> int:
        if self.max_output_queue_samples is None:
            return self.max_unacked_ticks
        return max(1, self.max_output_queue_samples // SAMPLES_PER_TICK)

    @property
    def effective_max_motion_snapshots(self) -> int:
        if self.max_motion_snapshots is not None:
            return self.max_motion_snapshots
        return max(DEFAULT_MAX_MOTION_SNAPSHOTS, self.max_unacked_ticks + 4)
