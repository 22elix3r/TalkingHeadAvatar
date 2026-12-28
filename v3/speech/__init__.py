"""V3 R2 speech contracts, incremental text feeder, dots STTS adapter, and probe."""

from __future__ import annotations

from v3.speech.contracts import (
    AUDIO_FRAME_SAMPLES_10MS,
    PRESENTATION_SAMPLE_RATE,
    VIDEO_FRAME_SAMPLES_30HZ,
    AudioSpan,
    ChunkKind,
    JsonlTraceWriter,
    SpeechOnsetDetector,
    StatefulResampler,
    TimelineClock,
    TraceEvent,
    TraceKind,
    compute_useful_speech_horizons,
)
from v3.speech.text_stream import IncrementalTextFeeder, TextCommitResult

__all__ = [
    "AUDIO_FRAME_SAMPLES_10MS",
    "PRESENTATION_SAMPLE_RATE",
    "VIDEO_FRAME_SAMPLES_30HZ",
    "AudioSpan",
    "ChunkKind",
    "IncrementalTextFeeder",
    "JsonlTraceWriter",
    "SpeechOnsetDetector",
    "StatefulResampler",
    "TextCommitResult",
    "TimelineClock",
    "TraceEvent",
    "TraceKind",
    "compute_useful_speech_horizons",
]
