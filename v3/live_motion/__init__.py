"""Causal incremental PCM-to-ControlState live motion driver for V3 live slice.

Exports `Motion` per `docs/v3/LIVE_SLICE.md`, along with typed configuration,
snapshot, diagnostic evidence, and explicit heuristic-limitation metadata.
All imports are CPU-safe with zero global mutable state.
"""

from __future__ import annotations

from .contracts import (
    DEFAULT_CONTROL_BOUNDS,
    DRIVER_CAPABILITIES,
    TICK_BYTES,
    TICK_SAMPLES,
    AcousticEvidence,
    AffectState,
    DriverCapabilities,
    LiveMotionError,
    MotionConfig,
    MotionSnapshot,
)
from .driver import Motion

__all__ = [
    "AcousticEvidence",
    "AffectState",
    "DEFAULT_CONTROL_BOUNDS",
    "DRIVER_CAPABILITIES",
    "DriverCapabilities",
    "LiveMotionError",
    "Motion",
    "MotionConfig",
    "MotionSnapshot",
    "TICK_BYTES",
    "TICK_SAMPLES",
]
