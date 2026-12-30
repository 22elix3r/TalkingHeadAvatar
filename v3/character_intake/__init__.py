"""V3.5 Stage 1D Character Intake: Photo Bible Consistency Gate (P1.1) & Oracle-Motion Harness (C0/C1/C2).

Strictly pure-CPU package (MediaPipe CPU/llvmpipe, OpenCV, NumPy, SciPy).
Zero GPU usage, zero Nora reuse, deterministic contracts and verification reports.
"""

from __future__ import annotations

from .contracts import (
    CONTROL_DIM_76D,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
    VIDEO_FPS,
    ControlContractError,
    ControlFrame76D,
    ControlSequence76D,
    adapt_76d_to_flex1,
    adapt_76d_to_liveportrait,
    adapt_76d_to_uika,
)

__all__ = [
    "CONTROL_DIM_76D",
    "SAMPLE_RATE_HZ",
    "SAMPLES_PER_FRAME",
    "VIDEO_FPS",
    "ControlContractError",
    "ControlFrame76D",
    "ControlSequence76D",
    "adapt_76d_to_flex1",
    "adapt_76d_to_liveportrait",
    "adapt_76d_to_uika",
]
