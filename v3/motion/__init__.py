"""V3 R1 voiced diagnostic and R3 timing/alignment/coarticulation foundation.

Scope & boundaries:
- Narrow, reversible offline voiced diagnostic built on the vetted R1 portrait
  renderer, WholeShotCompositor, calibrated basis, and 48 kHz integer clock.
- Uses offline waveform-verified phonetic alignment with explicit anticipatory
  coarticulation (uses future audio; NOT a live streaming driver).
- Does NOT claim final voice selection, live causal retrieval, or R3 closure
  benchmark scores (which require independent human visual annotations on held-out
  utterances per docs/v3/TRIALS.md).
"""

from .acoustic import (
    AAC_FRAME_SAMPLES,
    HOP_SAMPLES_10MS,
    MUX_GRID_SAMPLES,
    WINDOW_SAMPLES_25MS,
    AcousticTrack,
    PaddedTimelineAudio,
    WavMetadata,
    extract_acoustic_track,
    load_wav_48k_mono,
    pad_pcm_to_timeline_grid,
    write_wav_48k_mono,
)
from .alignment import (
    ARTICULATION_S14_RELATIVE_PATH,
    ARTICULATION_S14_SHA256,
    ARTICULATION_S14_TRANSCRIPT,
    AlignmentMetadata,
    AlignmentVerificationReport,
    PhonemeAlignment,
    PhonemeSegment,
    SegmentAcousticCheck,
    WordSpan,
    build_articulation_s14_alignment,
)
from .articulator import (
    ArticulationConfig,
    CoarticulatedTimelineResult,
    build_voiced_pilot_timeline,
)

__all__ = [
    "AAC_FRAME_SAMPLES",
    "ARTICULATION_S14_RELATIVE_PATH",
    "ARTICULATION_S14_SHA256",
    "ARTICULATION_S14_TRANSCRIPT",
    "AcousticTrack",
    "AlignmentMetadata",
    "AlignmentVerificationReport",
    "ArticulationConfig",
    "CoarticulatedTimelineResult",
    "HOP_SAMPLES_10MS",
    "MUX_GRID_SAMPLES",
    "PaddedTimelineAudio",
    "PhonemeAlignment",
    "PhonemeSegment",
    "SegmentAcousticCheck",
    "WINDOW_SAMPLES_25MS",
    "WavMetadata",
    "WordSpan",
    "build_articulation_s14_alignment",
    "build_voiced_pilot_timeline",
    "extract_acoustic_track",
    "load_wav_48k_mono",
    "pad_pcm_to_timeline_grid",
    "write_wav_48k_mono",
]
