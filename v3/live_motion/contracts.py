"""Typed contracts, constants, bounds, and explicit limitation metadata for v3.live_motion."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

from v3.portrait.contracts import (
    ALL_CONTROL_NAMES,
    KinematicLimits,
    PoseBounds,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
    VIDEO_FPS,
)

# Exact 48 kHz integer tick geometry per docs/v3/LIVE_SLICE.md.
TICK_SAMPLES: int = SAMPLES_PER_FRAME  # 1,600 mono samples per 30 Hz tick
SAMPLE_WIDTH_BYTES: int = 2  # signed 16-bit little-endian PCM
TICK_BYTES: int = TICK_SAMPLES * SAMPLE_WIDTH_BYTES  # 3,200 bytes per tick
TICK_DT_S: float = 1.0 / float(VIDEO_FPS)  # 1/30 s

# Strictly causal sub-frame analysis geometry (0 samples of future lookahead).
SUBFRAMES_PER_TICK: int = 4
SUBFRAME_HOP_SAMPLES: int = TICK_SAMPLES // SUBFRAMES_PER_TICK  # 400 samples (8.333 ms)
INTERNAL_HZ: int = VIDEO_FPS * SUBFRAMES_PER_TICK  # 120 Hz internal articulator integration
SUBFRAME_DT_S: float = 1.0 / float(INTERNAL_HZ)
ANALYSIS_WINDOW_SAMPLES: int = 1200  # 25 ms @ 48 kHz
FFT_SIZE: int = 2048  # 23.4375 Hz/bin @ 48 kHz; exact linear autocorrelation up to lag 848
HISTORY_BUFFER_SAMPLES: int = 11_520  # 240 ms causal audio ring buffer (covers >160 ms history + 25 ms window)

SNAPSHOT_SCHEMA_VERSION: int = 1

# Safe per-control bounds matching v3/portrait/calibrate.py CONTROL_SPECS and R1 calibration.
DEFAULT_CONTROL_BOUNDS: dict[str, tuple[float, float]] = {
    "jaw": (0.0, 1.0),
    "seal": (0.0, 1.0),
    "spread": (-0.6, 1.0),
    "round": (0.0, 1.0),
    "labiodental": (0.0, 1.0),
    "cheek": (0.0, 1.0),
    "blink_l": (0.0, 1.0),
    "blink_r": (0.0, 1.0),
    "squint": (0.0, 1.0),
    "brow_raise": (-0.5, 1.0),
    "brow_furrow": (0.0, 1.0),
    "gaze_x": (-0.85, 0.85),
    "gaze_y": (-0.85, 0.85),
}


class LiveMotionError(ValueError):
    """Raised on invalid v3.live_motion inputs, clock violations, or incompatible snapshots."""


@dataclass(frozen=True)
class DriverCapabilities:
    """Explicit provenance and heuristic-limitation declaration for v3.live_motion."""

    driver_id: str = "v3-live-motion-causal-acoustic-heuristic-v1"
    schema_version: int = 1
    sample_rate_hz: int = SAMPLE_RATE_HZ
    video_fps: int = VIDEO_FPS
    tick_samples: int = TICK_SAMPLES
    future_lookahead_samples: int = 0
    future_lookahead_ms: float = 0.0
    analysis_window_ms: float = 25.0
    subframe_hop_ms: float = SUBFRAME_HOP_SAMPLES * 1000.0 / float(SAMPLE_RATE_HZ)
    history_window_ms: float = HISTORY_BUFFER_SAMPLES * 1000.0 / float(SAMPLE_RATE_HZ)
    uses_offline_alignment: bool = False
    uses_donor_motion: bool = False
    uses_trained_viseme_model: bool = False
    qualifies_r3_closure_gate: bool = False
    limitations: tuple[str, ...] = (
        "Strictly causal zero-lookahead heuristic baseline: cannot perform true anticipatory "
        "lip pre-closure before utterance-initial bilabials (/p, b, m/) or pre-rounding before "
        "unheard future vowels because 0 ms of future PCM or text is observed.",
        "Causal spectral/formant features distinguish broad articulation classes (open vs spread "
        "vs rounded vowels, sibilant vs broadband fricatives, voiced nasal murmurs, intra-speech "
        "stop occlusions), but cannot reliably separate acoustically confusable place-of-articulation "
        "pairs such as /m/ vs /n/ vs /ng/, /p, b/ vs /t, d, k, g/, or /f, v/ vs /th, dh, h/ without "
        "a trained streaming viseme model or R3 phonetic/retrieval index.",
        "Acoustic prominence and pitch slope provide heuristic phrase-level brow/cheek/head emphasis, "
        "not semantic intent, conversational affect, or listener turn-taking semantics.",
        "Gaze aversions, blinks, posture drift, and breathing are autonomous non-periodic physical "
        "models without camera-based user gaze tracking or live caller-audio listening cues.",
        "Control amplitudes target R1 LivePortrait ControlState bounds and priorities; perceptual "
        "lip-sync, closure F1 >= 0.90, and visual naturalness remain open gates requiring real "
        "rendered evaluation per docs/v3/TRIALS.md.",
    )


DRIVER_CAPABILITIES: DriverCapabilities = DriverCapabilities()


def validate_control_bounds(
    bounds: Mapping[str, tuple[float, float]] | None,
) -> dict[str, tuple[float, float]]:
    """Return a validated copy of per-control (min, max) bounds covering all 13 controls."""
    if bounds is None:
        return dict(DEFAULT_CONTROL_BOUNDS)
    resolved: dict[str, tuple[float, float]] = {}
    for name in ALL_CONTROL_NAMES:
        raw = bounds.get(name, DEFAULT_CONTROL_BOUNDS[name])
        if len(raw) != 2:
            raise LiveMotionError(f"Control bound for {name!r} must be a 2-tuple (lo, hi).")
        lo, hi = float(raw[0]), float(raw[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise LiveMotionError(f"Invalid control bound for {name!r}: ({lo}, {hi})")
        resolved[name] = (lo, hi)
    return resolved


@dataclass(frozen=True)
class AffectState:
    """Channel B (30 Hz) persistent conversational affect target (survives phonetic interrupts)."""

    cheek: float | None = None
    spread_affect: float | None = None
    brow_raise: float | None = None
    squint_boost: float = 0.0


@dataclass(frozen=True)
class MotionConfig:
    """Bounded configuration for the causal v3.live_motion driver."""

    seed: int = 20261229
    character_revision: str = ""
    basis_revision: str = ""
    pose_bounds: PoseBounds = field(default_factory=PoseBounds)
    kinematic_limits: KinematicLimits = field(default_factory=KinematicLimits)
    control_bounds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_CONTROL_BOUNDS)
    )

    # Acoustic & speech activity parameters
    noise_floor_init_db: float = -58.0
    speech_peak_init_db: float = -18.0
    speech_vad_on_snr_db: float = 10.5
    speech_vad_off_snr_db: float = 6.5
    min_speech_abs_db: float = -46.0

    # Articulation amplitudes (restrained conversational defaults calibrated for R1 LivePortrait)
    max_jaw_target: float = 0.74
    max_seal_target: float = 0.92
    max_spread_target: float = 0.62
    max_round_target: float = 0.64
    max_labiodental_target: float = 0.72
    rest_seal_level: float = 0.22
    rest_spread_level: float = 0.02

    # Coarticulation / mechanical inertia time constants (seconds)
    jaw_attack_tau_s: float = 0.042
    jaw_release_tau_s: float = 0.062
    seal_attack_tau_s: float = 0.024
    seal_release_tau_s: float = 0.032
    spread_attack_tau_s: float = 0.048
    spread_release_tau_s: float = 0.064
    round_attack_tau_s: float = 0.052
    round_release_tau_s: float = 0.088
    labio_attack_tau_s: float = 0.030
    labio_release_tau_s: float = 0.040
    interrupt_settle_tau_s: float = 0.038
    interrupt_jaw_max_vel_per_s: float = 3.52

    # Prosody & Channel B persistent affect bounds
    max_brow_raise: float = 0.38
    max_brow_furrow: float = 0.20
    max_cheek: float = 0.30
    rest_cheek_max: float = 0.12
    max_affect_cheek: float = 0.85
    max_affect_spread: float = 0.70
    affect_attack_tau_s: float = 0.14
    affect_smile_decay_tau_s: float = 0.185
    accent_refractory_min_s: float = 0.85
    accent_refractory_max_s: float = 1.55

    # Ocular physiology (binocular fixation + blinks)
    ipd_m: float = 0.064
    fixation_distance_m: float = 0.85
    blink_close_s: float = 0.072
    blink_closed_dwell_s: float = 0.038
    blink_reopen_s: float = 0.125
    blink_ibi_min_s: float = 1.8
    blink_ibi_max_s: float = 6.2
    blink_ibi_mean_s: float = 3.6
    max_gaze_x_target: float = 0.48
    max_gaze_y_target: float = 0.24

    # Head posture & breathing bounds (soft-limited inside PoseBounds: ±12/±7/±14 deg default)
    idle_yaw_span_deg: float = 3.8
    idle_pitch_span_deg: float = 2.0
    idle_roll_span_deg: float = 3.2
    speech_yaw_span_deg: float = 6.5
    speech_pitch_span_deg: float = 3.0
    speech_roll_span_deg: float = 5.5
    breath_rate_hz_mean: float = 0.225
    breath_rate_hz_min: float = 0.175
    breath_rate_hz_max: float = 0.275

    def __post_init__(self) -> None:
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise LiveMotionError(f"seed must be an int, got {type(self.seed).__name__}")
        validated = validate_control_bounds(self.control_bounds)
        object.__setattr__(self, "control_bounds", validated)
        if self.ipd_m <= 0.0 or self.fixation_distance_m <= 0.1:
            raise LiveMotionError("Invalid ocular geometry parameters.")
        if self.blink_ibi_min_s <= 0.3 or self.blink_ibi_max_s <= self.blink_ibi_min_s:
            raise LiveMotionError("Invalid blink inter-blink interval bounds.")


@dataclass(frozen=True)
class AcousticEvidence:
    """Causal per-tick acoustic/spectral evidence summary (no raw PCM retained)."""

    rms_db: float
    noise_floor_db: float
    speech_level: float
    voicing: float
    f0_hz: float
    f0_semitones: float
    f1_centroid_hz: float
    f2_centroid_hz: float
    spectral_tilt_db: float
    fric_flatness: float
    zcr: float
    flux_pos: float
    vowel_openness: float
    vowel_spread: float
    vowel_round: float
    nasal_bilabial: float
    stop_occlusion: float
    labiodental_fric: float
    sibilant_fric: float
    vocalic_prominence: float
    speech_active: bool
    listening_gated: bool


@dataclass(frozen=True)
class MotionSnapshot:
    """Independent, immutable snapshot of complete v3.live_motion internal state.

    Restoring this snapshot rewinds all acoustic, phonetic, prosodic, ocular,
    posture, breathing, RNG, and kinematic governor state to the exact moment
    it was captured without aliasing mutable state.
    """

    schema_version: int
    driver_id: str
    continuous_tick: int
    epoch: int
    turn: int
    last_pts: int | None
    payload: tuple[tuple[str, Any], ...]

    def to_summary(self) -> dict[str, Any]:
        """Return lightweight metadata describing this snapshot (no raw audio)."""
        return {
            "schema_version": self.schema_version,
            "driver_id": self.driver_id,
            "continuous_tick": self.continuous_tick,
            "epoch": self.epoch,
            "turn": self.turn,
            "last_pts": self.last_pts,
        }
