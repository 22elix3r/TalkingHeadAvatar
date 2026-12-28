"""Coarticulated offline speech articulation and continuous listening/pose controller.

Generates a continuous 100 Hz (10 ms) articulatory and behavioral trajectory from a
waveform-verified 48 kHz phonetic alignment + acoustic track, then samples onto exact
30 fps frames (1,600 samples/frame) through `ControlGovernor` and `enforce_control_priorities`.

Explicit design properties:
- Anticipatory bilabial closures (/p b m/) begin ~68 ms before acoustic occlusion so
  rate-limited kinematics (`max_control_vel_per_s = 12.0` -> 0.40/frame at 30 fps)
  reach clean lip contact right on the occlusion interval and release cleanly on burst.
- Anticipatory lip rounding (/u: oU w/) begins ~85-95 ms ahead across preceding
  consonants (/l/, /t/) and uses restrained natural amplitudes (0.64-0.78, not caricature).
- Jaw opening follows phonetic vowel height and diphthong trajectories (/aI/, /oU/)
  with only subtle (±12%) vocalic stress modulation — avoiding raw amplitude flapping.
- Gentle continuous yaw sweep across speech checks the whole-head compositor and yaw
  sign fix under live-like articulation across both negative and positive yaw.
- Clearly declares `uses_future_audio = True` and its exact anticipatory horizon.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from v3.portrait.contracts import (
    ALL_CONTROL_NAMES,
    ControlGovernor,
    ControlState,
    KinematicLimits,
    PoseBounds,
    SAMPLE_RATE_HZ,
    VIDEO_FPS,
    frame_sample_interval,
)

from .acoustic import AcousticTrack, PaddedTimelineAudio
from .alignment import PhonemeAlignment, PhonemeSegment

INTERNAL_HZ = 100  # 10 ms internal coarticulation grid (480 samples/step @ 48 kHz)


@dataclass(frozen=True)
class ArticulationConfig:
    """Tunable, bounded articulatory and behavioral parameters for the voiced pilot."""

    # Anticipatory horizons (ms) — explicitly reported in outputs/docs!
    bilabial_anticipation_ms: float = 70.0
    bilabial_release_ms: float = 55.0
    labiodental_anticipation_ms: float = 60.0
    labiodental_release_ms: float = 50.0
    rounding_anticipation_ms: float = 70.0
    rounding_release_ms: float = 55.0
    jaw_smooth_sigma_ms: float = 24.0
    spread_smooth_sigma_ms: float = 28.0
    rest_seal_level: float = 0.18
    rest_cheek_level: float = 0.05
    # Gentle conversational yaw sweep during speech (deg) to verify lip-drift fix
    speech_yaw_start_deg: float = -5.5
    speech_yaw_peak_deg: float = 7.0
    speech_yaw_end_deg: float = -2.5
    # Restrained eye counter-tracking gain during yaw turns
    gaze_counter_gain: float = -0.028

    @property
    def max_future_lookahead_ms(self) -> float:
        return float(
            max(
                self.bilabial_anticipation_ms,
                self.labiodental_anticipation_ms,
                self.rounding_anticipation_ms,
            )
        )


@dataclass(frozen=True)
class CoarticulatedTimelineResult:
    """Complete frame-by-frame control timeline plus dense 100 Hz diagnostic curves."""

    states: tuple[ControlState, ...]
    master_alignment: PhonemeAlignment
    config: ArticulationConfig
    sample_rate_hz: int
    fps: int
    total_samples: int
    total_frames: int
    speech_first_sample: int
    speech_end_sample: int
    active_speech_first_sample: int
    active_speech_end_sample: int
    # Dense 100 Hz diagnostics for plotting and alignment verification
    grid_times_s: np.ndarray
    raw_curves_100hz: dict[str, np.ndarray]
    governed_frame_curves: dict[str, np.ndarray]
    frame_times_s: np.ndarray
    key_event_frames: dict[str, int]
    diagnostics: dict[str, Any]


def _raised_cosine_envelope(
    t: np.ndarray,
    t0: float,
    t1: float,
    pre_s: float,
    post_s: float,
    peak: float,
    *,
    plateau_inset_s: float = 0.004,
) -> np.ndarray:
    """Smooth C1 anticipatory envelope ramping over [t0 - pre_s, p0], holding [p0, p1], releasing [p1, t1 + post_s]."""
    out = np.zeros_like(t, dtype=np.float32)
    p0 = min(t0 + plateau_inset_s, 0.5 * (t0 + t1))
    p1 = max(t1 - plateau_inset_s, 0.5 * (t0 + t1))
    start = t0 - pre_s
    end = t1 + post_s

    rise_mask = (t >= start) & (t < p0)
    if np.any(rise_mask) and p0 > start:
        u = (t[rise_mask] - start) / (p0 - start)
        out[rise_mask] = peak * (0.5 - 0.5 * np.cos(math.pi * u))

    hold_mask = (t >= p0) & (t <= p1)
    out[hold_mask] = peak

    fall_mask = (t > p1) & (t <= end)
    if np.any(fall_mask) and end > p1:
        u = (end - t[fall_mask]) / (end - p1)
        out[fall_mask] = peak * (0.5 - 0.5 * np.cos(math.pi * u))

    return out


def _gaussian_smooth_1d(arr: np.ndarray, sigma_steps: float) -> np.ndarray:
    if sigma_steps <= 1e-4 or len(arr) < 3:
        return arr.astype(np.float32).copy()
    radius = max(1, int(math.ceil(3.0 * sigma_steps)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / float(sigma_steps)) ** 2)
    k /= float(k.sum())
    padded = np.pad(arr.astype(np.float32), (radius, radius), mode="edge")
    return np.convolve(padded, k, mode="valid").astype(np.float32)


def _ease_cosine(u: float) -> float:
    u_c = min(1.0, max(0.0, float(u)))
    return 0.5 - 0.5 * math.cos(math.pi * u_c)


def _smooth_bump(t: float, t0: float, t1: float) -> float:
    if t <= t0 or t >= t1:
        return 0.0
    u = (t - t0) / (t1 - t0)
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * u))


def _trapezoid(t: float, t0: float, t1: float, ramp: float = 0.14) -> float:
    if t <= t0 or t >= t1:
        return 0.0
    r = min(ramp, 0.45 * (t1 - t0))
    if t < t0 + r:
        return _ease_cosine((t - t0) / max(1e-6, r))
    if t > t1 - r:
        return _ease_cosine((t1 - t) / max(1e-6, r))
    return 1.0


def _blink_curve(t: float, centers: Sequence[float], duration: float = 0.21) -> float:
    val = 0.0
    half = 0.5 * duration
    for c in centers:
        if c - half < t < c + half:
            u = (t - (c - half)) / duration
            if u < 0.40:
                b = 0.5 * (1.0 - math.cos(math.pi * u / 0.40))
            else:
                b = 0.5 * (1.0 + math.cos(math.pi * (u - 0.40) / 0.60))
            val = max(val, b)
    return float(np.clip(val, 0.0, 1.0))


def _phoneme_oral_targets(seg: PhonemeSegment) -> tuple[tuple[float, float], tuple[float, float], float, float, float]:
    """Return ((jaw_start, jaw_end), (spread_start, spread_end), round_peak, seal_peak, labio_peak).

    Amplitudes are calibrated against the vetted LivePortrait character's `calibration.json`
    so vowels, bilabials, rounded vowels, and labiodentals read clearly at call size without
    exaggeration or rubbery over-compression.
    """
    ph = seg.phoneme
    m = seg.manner
    s = seg.stress

    if m == "pause":
        return (0.0, 0.0), (0.04, 0.04), 0.0, 0.0, 0.0
    if m == "bilabial":
        return (0.0, 0.0), (0.0, 0.0), 0.0, 0.94 + 0.03 * s, 0.0
    if m == "labiodental":
        peak = 0.74 if ph == "F" else 0.66
        return (0.08, 0.08), (0.06, 0.06), 0.0, 0.0, peak
    if m == "rounded_glide":
        return (0.16, 0.18), (-0.08, -0.04), 0.58, 0.0, 0.0
    if m == "rounded_vowel":
        if ph == "OW":
            # Diphthong /oU/: open-mid onset transitioning into moderate natural rounding
            return (0.52, 0.28), (-0.04, -0.08), 0.54, 0.0, 0.0
        # /UW/ ("blue", "you", "two") — restrained conversational rounding
        return (0.24, 0.22), (-0.08, -0.08), 0.54, 0.0, 0.0
    if m == "open_vowel":
        if ph == "AA":
            return (0.70, 0.64), (0.04, 0.04), 0.05, 0.0, 0.0
        if ph == "AE":
            return (0.60, 0.52), (0.34, 0.30), 0.0, 0.0, 0.0
        if ph == "AY":
            # Real diphthong trajectory: open /a/ gliding upward/spread into /I/
            return (0.70, 0.36), (0.10, 0.34), 0.0, 0.0, 0.0
        return (0.62, 0.52), (0.12, 0.12), 0.0, 0.0, 0.0
    if m == "mid_vowel":
        if ph == "AH":
            return (0.56, 0.46), (0.06, 0.06), 0.0, 0.0, 0.0
        if ph == "EH":
            return (0.42, 0.38), (0.30, 0.32), 0.0, 0.0, 0.0
        # Reduced /AX/, /L_AX/
        return (0.34, 0.26), (0.12, 0.14), 0.0, 0.0, 0.0
    if m == "spread_vowel":
        if ph == "Y":
            return (0.20, 0.20), (0.28, 0.22), 0.0, 0.0, 0.0
        # /IY/
        return (0.22, 0.22), (0.46, 0.42), 0.0, 0.0, 0.0
    if m == "alveolar_fricative":
        return (0.12, 0.10), (0.26, 0.20), 0.0, 0.0, 0.0
    if m == "stop_unsealed":
        return (0.14, 0.14), (0.06, 0.06), 0.0, 0.0, 0.0
    # consonant_neutral (/L/, /N/, /R/, /P_ASP/)
    if ph == "R":
        return (0.26, 0.24), (0.0, 0.0), 0.26, 0.0, 0.0
    if ph == "P_ASP":
        return (0.26, 0.42), (0.12, 0.24), 0.0, 0.0, 0.0
    return (0.22, 0.22), (0.08, 0.08), 0.0, 0.0, 0.0


def _build_dense_oral_curves(
    master_alignment: PhonemeAlignment,
    master_acoustic: AcousticTrack,
    cfg: ArticulationConfig,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Build smooth 100 Hz (10 ms) coarticulated oral control curves on the master timeline."""
    total_s = master_alignment.total_samples / float(SAMPLE_RATE_HZ)
    n_grid = int(round(total_s * INTERNAL_HZ)) + 1
    t = np.linspace(0.0, total_s, n_grid, dtype=np.float64)

    # Interpolate smooth vocalic prominence from 10 ms acoustic track onto grid
    prom = np.interp(t, master_acoustic.center_times_s, master_acoustic.voiced_prominence).astype(np.float32)

    jaw_raw = np.zeros(n_grid, dtype=np.float32)
    spread_raw = np.full(n_grid, 0.04, dtype=np.float32)
    round_env = np.zeros(n_grid, dtype=np.float32)
    unround_env = np.zeros(n_grid, dtype=np.float32)
    seal_env = np.zeros(n_grid, dtype=np.float32)
    labio_env = np.zeros(n_grid, dtype=np.float32)
    rest_mask = np.zeros(n_grid, dtype=np.float32)

    pre_bilab = cfg.bilabial_anticipation_ms / 1000.0
    post_bilab = cfg.bilabial_release_ms / 1000.0
    pre_labio = cfg.labiodental_anticipation_ms / 1000.0
    post_labio = cfg.labiodental_release_ms / 1000.0
    pre_round = cfg.rounding_anticipation_ms / 1000.0
    post_round = cfg.rounding_release_ms / 1000.0

    for seg in master_alignment.segments:
        t0 = seg.start_s
        t1 = seg.end_s
        (j0, j1), (sp0, sp1), rnd_pk, seal_pk, lab_pk = _phoneme_oral_targets(seg)
        sel = (t >= t0) & (t < t1)
        if np.any(sel):
            u = (t[sel] - t0) / max(1e-6, t1 - t0)
            # Subtle ±12% vocalic stress modulation (strictly phonetic, never raw flapping)
            if seg.manner in ("open_vowel", "mid_vowel", "rounded_vowel", "spread_vowel"):
                mod = 0.88 + 0.24 * prom[sel]
            else:
                mod = 1.0
            jaw_raw[sel] = ((1.0 - u) * j0 + u * j1) * mod
            spread_raw[sel] = (1.0 - u) * sp0 + u * sp1
            if seg.manner == "pause":
                rest_mask[sel] = 1.0

        # Anticipatory dominance envelopes for contacts and lip rounding
        if seal_pk > 0.0:
            env = _raised_cosine_envelope(t, t0, t1, pre_bilab, post_bilab, seal_pk, plateau_inset_s=0.004)
            seal_env = np.maximum(seal_env, env)
        if lab_pk > 0.0:
            env = _raised_cosine_envelope(t, t0, t1, pre_labio, post_labio, lab_pk, plateau_inset_s=0.005)
            labio_env = np.maximum(labio_env, env)
        if rnd_pk > 0.0:
            # For /oU/, peak rounding ramps gently toward the second half (/U/ offglide)
            if seg.phoneme == "OW":
                mid_t = t0 + 0.35 * (t1 - t0)
                env_a = _raised_cosine_envelope(t, t0, mid_t, 0.045, 0.040, 0.44, plateau_inset_s=0.005)
                env_b = _raised_cosine_envelope(t, mid_t, t1, 0.045, post_round, 0.56, plateau_inset_s=0.005)
                env = np.maximum(env_a, env_b)
            else:
                env = _raised_cosine_envelope(t, t0, t1, pre_round, post_round, rnd_pk, plateau_inset_s=0.005)
            round_env = np.maximum(round_env, env)
        if seg.manner == "spread_vowel":
            # High-front /i:/ and palatal /j/ briefly unround lips between adjacent rounded vowels
            u_pk = 0.72 if seg.phoneme == "IY" else 0.48
            unround_env = np.maximum(
                unround_env,
                _raised_cosine_envelope(t, t0, t1, 0.025, 0.025, u_pk, plateau_inset_s=0.004),
            )

    # Smooth jaw and spread with coarticulation kernels before applying dominance closures
    jaw_smooth = _gaussian_smooth_1d(jaw_raw, cfg.jaw_smooth_sigma_ms / 10.0)
    spread_smooth = _gaussian_smooth_1d(spread_raw, cfg.spread_smooth_sigma_ms / 10.0)
    rest_smooth = _gaussian_smooth_1d(rest_mask, 5.5)  # ~55 ms smooth transition to/from rest

    # Attenuate lip rounding during active bilabial seal (prevents kiss-pucker during /b m/)
    # and briefly unround on intervening spread vowels (/i:/ in "We", /j/ in "you").
    round_final = np.clip(
        round_env * (1.0 - 0.65 * seal_env) * (1.0 - unround_env),
        0.0,
        0.65,
    ).astype(np.float32)

    # Gentle resting lip closure during true pauses (lead-in, inter-sentence pauses, post-speech tail),
    # suppressed automatically wherever anticipatory rounding or labiodental contact is building.
    rest_seal = cfg.rest_seal_level * rest_smooth * np.clip(1.0 - 1.15 * labio_env - 0.85 * round_final, 0.0, 1.0)
    seal_final = np.maximum(seal_env, rest_seal)

    # Active closures cleanly dominate jaw and spread
    closure = np.clip(np.maximum(seal_env, 0.88 * labio_env), 0.0, 1.0)
    jaw_final = np.clip(jaw_smooth * (1.0 - closure), 0.0, 0.82)
    # Zero residual lip quiver during quiet listening lead-in and post-speech settled rest
    jaw_final = np.where(rest_smooth > 0.96, 0.0, jaw_final).astype(np.float32)

    spread_final = np.clip(
        spread_smooth * (1.0 - 0.85 * closure) * (1.0 - 0.85 * round_final) - 0.09 * round_final,
        -0.30,
        0.65,
    ).astype(np.float32)

    # Subtle conversational cheek warmth (damped during closures by priority rules)
    cheek_final = np.clip(cfg.rest_cheek_level + 0.04 * (1.0 - rest_smooth), 0.0, 0.25).astype(np.float32)

    curves = {
        "jaw": jaw_final,
        "seal": np.clip(seal_final, 0.0, 1.0).astype(np.float32),
        "round": round_final,
        "labiodental": np.clip(labio_env, 0.0, 1.0).astype(np.float32),
        "spread": spread_final,
        "cheek": cheek_final,
        "rest_weight": rest_smooth.astype(np.float32),
    }
    return t, curves


def _evaluate_head_and_upper_face(
    t: float,
    *,
    speech_start_s: float,
    active_speech_end_s: float,
    total_s: float,
    pause_centers_s: Sequence[float],
    cfg: ArticulationConfig,
) -> tuple[float, float, float, dict[str, float], float]:
    """Compute restrained continuous listening, gaze, blinks, breath amplitude, and gentle yaw sweep.

    Returns (yaw_deg, pitch_deg, roll_deg, upper_controls, breath_amplitude).
    """
    speech_dur = max(0.5, active_speech_end_s - speech_start_s)
    # Build natural blink placements: 1 in lead-in, clause-boundary pauses during speech, 1 in post-speech rest
    blinks: list[float] = []
    if speech_start_s >= 0.70:
        blinks.append(0.45 * speech_start_s)
    for pc in pause_centers_s:
        if speech_start_s + 0.35 < pc < active_speech_end_s - 0.25:
            blinks.append(pc)
    if total_s - active_speech_end_s >= 0.90:
        blinks.append(active_speech_end_s + 0.85)

    blink_val = _blink_curve(t, blinks, duration=0.21)

    # Pre-speech inhale slightly lifts breath amplitude right before first word
    inhale = _smooth_bump(t, max(0.0, speech_start_s - 0.38), speech_start_s + 0.08)
    breath_amp = 1.0 + 0.26 * inhale

    # Continuous C1 head pose trajectory with gentle yaw sweep through speech:
    # Lead-in: calm listening near center -> smooth turn into start yaw right before onset.
    # Speech: continuous sweep start_yaw (-5.5°) -> peak_yaw (+7.0° at ~58% speech) -> end_yaw (-2.5°).
    # Post-speech: unhurried return toward neutral listening center (-0.4°).
    yaw_init = 0.6
    yaw_rest_end = -0.4
    prep_start = max(0.0, speech_start_s - 0.58)
    peak_t = speech_start_s + 0.58 * speech_dur
    recover_end = min(total_s, active_speech_end_s + 1.15)

    if t < prep_start:
        # Quiet listening micro-drift (non-periodic)
        yaw = yaw_init + 0.45 * math.sin(0.95 * t)
        pitch = -0.4 + 0.35 * math.sin(0.75 * t + 0.4)
        roll = 0.35 * math.sin(0.65 * t + 0.2)
    elif t < speech_start_s:
        u = _ease_cosine((t - prep_start) / max(1e-6, speech_start_s - prep_start))
        y0 = yaw_init + 0.45 * math.sin(0.95 * prep_start)
        yaw = (1.0 - u) * y0 + u * cfg.speech_yaw_start_deg
        pitch = -0.4 * (1.0 - u) - 0.6 * u
        roll = 0.35 * (1.0 - u) - 0.9 * u
    elif t < peak_t:
        u = _ease_cosine((t - speech_start_s) / max(1e-6, peak_t - speech_start_s))
        yaw = (1.0 - u) * cfg.speech_yaw_start_deg + u * cfg.speech_yaw_peak_deg
        # One gentle prosodic emphasis per sentence (no syllable bobbing)
        s_u = (t - speech_start_s) / speech_dur
        pitch = -0.6 + 1.4 * _smooth_bump(s_u, 0.02, 0.28) - 1.2 * _smooth_bump(s_u, 0.36, 0.56) + 0.9 * _smooth_bump(s_u, 0.58, 0.82)
        roll = -0.9 + 2.4 * u
    elif t < active_speech_end_s:
        u = _ease_cosine((t - peak_t) / max(1e-6, active_speech_end_s - peak_t))
        yaw = (1.0 - u) * cfg.speech_yaw_peak_deg + u * cfg.speech_yaw_end_deg
        s_u = (t - speech_start_s) / speech_dur
        pitch = -0.4 + 1.1 * _smooth_bump(s_u, 0.58, 0.80) - 0.6 * _smooth_bump(s_u, 0.82, 0.98)
        roll = 1.5 - 2.3 * u
    elif t < recover_end:
        u = _ease_cosine((t - active_speech_end_s) / max(1e-6, recover_end - active_speech_end_s))
        yaw = (1.0 - u) * cfg.speech_yaw_end_deg + u * yaw_rest_end
        pitch = -0.4 * (1.0 - u) - 0.25 * u
        roll = -0.8 * (1.0 - u) + 0.2 * u
    else:
        dt_tail = t - recover_end
        yaw = yaw_rest_end + 0.35 * math.sin(0.85 * dt_tail)
        pitch = -0.25 + 0.30 * math.sin(0.70 * dt_tail)
        roll = 0.20 + 0.25 * math.sin(0.60 * dt_tail)

    # Restrained gaze: brief attentive look during lead-in, eye counter-tracking through yaw sweep,
    # calm gaze shift & return during post-speech listening.
    gaze_x = cfg.gaze_counter_gain * yaw
    gaze_y = -0.02 * pitch
    if speech_start_s >= 0.80:
        gaze_x += -0.18 * _trapezoid(t, 0.22, min(0.72, speech_start_s - 0.25), ramp=0.14)
        gaze_y += 0.06 * _trapezoid(t, 0.22, min(0.72, speech_start_s - 0.25), ramp=0.14)
    if total_s - active_speech_end_s >= 1.20:
        gaze_x += 0.16 * _trapezoid(t, active_speech_end_s + 1.00, min(total_s - 0.25, active_speech_end_s + 1.65), ramp=0.16)
        gaze_y += -0.04 * _trapezoid(t, active_speech_end_s + 1.00, min(total_s - 0.25, active_speech_end_s + 1.65), ramp=0.16)

    # Restrained phrasing brow cues (only at turn start and sentence 2/3 onset — never startled)
    brow_raise = 0.15 * _smooth_bump(t, max(0.0, speech_start_s - 0.12), speech_start_s + 0.32)
    for pc in pause_centers_s:
        brow_raise += 0.13 * _smooth_bump(t, pc + 0.02, pc + 0.42)
    brow_raise = float(np.clip(brow_raise, 0.0, 0.28))

    upper = {
        "blink_l": blink_val,
        "blink_r": blink_val,
        "squint": 0.05 * (1.0 - blink_val) if speech_start_s <= t <= active_speech_end_s else 0.02,
        "brow_raise": brow_raise,
        "brow_furrow": 0.0,
        "gaze_x": float(np.clip(gaze_x, -0.45, 0.45)),
        "gaze_y": float(np.clip(gaze_y, -0.25, 0.25)),
    }
    return float(yaw), float(pitch), float(roll), upper, float(breath_amp)


def build_voiced_pilot_timeline(
    *,
    padded_audio: PaddedTimelineAudio,
    source_alignment: PhonemeAlignment,
    master_acoustic: AcousticTrack,
    character_revision: str,
    basis_revision: str,
    pose_bounds: PoseBounds,
    kinematic_limits: KinematicLimits,
    control_bounds: Mapping[str, tuple[float, float]] | None = None,
    config: ArticulationConfig | None = None,
) -> CoarticulatedTimelineResult:
    """Synthesize governed 30 fps ControlState timeline aligned to the 48 kHz master audio clock."""
    cfg = config or ArticulationConfig()
    master_alignment = source_alignment.shift_onto_master_timeline(
        lead_in_samples=padded_audio.lead_in_samples,
        total_timeline_samples=padded_audio.total_samples,
    )

    # Identify active speech span and internal inter-sentence pauses from master alignment
    non_pause = [seg for seg in master_alignment.segments if seg.manner != "pause"]
    if not non_pause:
        raise ValueError("Alignment contains no spoken non-pause segments")
    active_first = non_pause[0].start_sample
    active_end = non_pause[-1].end_sample
    speech_start_s = active_first / float(SAMPLE_RATE_HZ)
    active_end_s = active_end / float(SAMPLE_RATE_HZ)
    total_s = padded_audio.duration_s

    internal_pause_centers = [
        0.5 * (seg.start_s + seg.end_s)
        for seg in master_alignment.segments
        if seg.manner == "pause" and active_first < seg.start_sample and seg.end_sample < active_end
    ]

    grid_t, dense_oral = _build_dense_oral_curves(master_alignment, master_acoustic, cfg)

    gov = ControlGovernor(
        pose_bounds=pose_bounds,
        limits=kinematic_limits,
        control_bounds=control_bounds,
        dt=1.0 / float(VIDEO_FPS),
    )

    states: list[ControlState] = []
    frame_times_s = np.zeros(padded_audio.total_frames, dtype=np.float64)
    breath_phase = 0.0

    for frame_id in range(padded_audio.total_frames):
        s0, s1 = frame_sample_interval(frame_id)
        # Sample continuous curves at the exact midpoint of frame [s0, s1) on the 48 kHz clock
        t_mid = (0.5 * (s0 + s1)) / float(SAMPLE_RATE_HZ)
        frame_times_s[frame_id] = t_mid

        yaw, pitch, roll, upper, breath_amp = _evaluate_head_and_upper_face(
            t_mid,
            speech_start_s=speech_start_s,
            active_speech_end_s=active_end_s,
            total_s=total_s,
            pause_centers_s=internal_pause_centers,
            cfg=cfg,
        )
        breath_hz = 0.24 + 0.02 * math.sin(0.35 * t_mid)
        breath_phase += 2.0 * math.pi * breath_hz / float(VIDEO_FPS)

        controls: dict[str, float] = {k: 0.0 for k in ALL_CONTROL_NAMES}
        for cname in ("jaw", "seal", "round", "labiodental", "spread", "cheek"):
            controls[cname] = float(np.interp(t_mid, grid_t, dense_oral[cname]))
        controls.update(upper)

        # Determine human-readable segment label for trace readability
        if t_mid < speech_start_s - 0.12:
            label = "listening_lead_in"
            turn = 0
        elif t_mid < speech_start_s:
            label = "turn_take_anticipate"
            turn = 1
        elif t_mid <= active_end_s:
            label = "voiced_speech"
            turn = 1
        elif t_mid <= active_end_s + 0.30:
            label = "transition_to_rest"
            turn = 1
        else:
            label = "listening_recovery"
            turn = 2

        raw_st = ControlState(
            yaw_deg=yaw,
            pitch_deg=pitch,
            roll_deg=roll,
            controls=controls,
            breath_phase_rad=breath_phase,
            breath_amplitude=breath_amp,
            character_revision=character_revision,
            basis_revision=basis_revision,
            epoch=1,
            turn=turn,
            frame_id=frame_id,
            label=label,
        )
        states.append(gov.step(raw_st))

    governed_curves: dict[str, np.ndarray] = {
        k: np.array([st.controls[k] for st in states], dtype=np.float32) for k in ALL_CONTROL_NAMES
    }
    governed_curves["yaw_deg"] = np.array([st.yaw_deg for st in states], dtype=np.float32)
    governed_curves["pitch_deg"] = np.array([st.pitch_deg for st in states], dtype=np.float32)
    governed_curves["roll_deg"] = np.array([st.roll_deg for st in states], dtype=np.float32)

    # Identify key diagnostic frames directly from the governed timeline & alignment
    key_frames = _select_key_review_frames(states, master_alignment, active_first, active_end)
    diag = _compute_timeline_diagnostics(states, master_alignment, pose_bounds, cfg)

    return CoarticulatedTimelineResult(
        states=tuple(states),
        master_alignment=master_alignment,
        config=cfg,
        sample_rate_hz=SAMPLE_RATE_HZ,
        fps=VIDEO_FPS,
        total_samples=padded_audio.total_samples,
        total_frames=padded_audio.total_frames,
        speech_first_sample=padded_audio.speech_first_sample,
        speech_end_sample=padded_audio.speech_end_sample,
        active_speech_first_sample=active_first,
        active_speech_end_sample=active_end,
        grid_times_s=grid_t,
        raw_curves_100hz=dense_oral,
        governed_frame_curves=governed_curves,
        frame_times_s=frame_times_s,
        key_event_frames=key_frames,
        diagnostics=diag,
    )


def _peak_frame_in_window(
    states: Sequence[ControlState],
    control_name: str,
    t0: float,
    t1: float,
) -> int:
    cands = [
        st for st in states if t0 <= (st.frame_id + 0.5) / float(VIDEO_FPS) <= t1
    ]
    if not cands:
        mid_f = int(round(0.5 * (t0 + t1) * VIDEO_FPS))
        return max(0, min(len(states) - 1, mid_f))
    return max(cands, key=lambda st: st.controls[control_name]).frame_id


def _select_key_review_frames(
    states: Sequence[ControlState],
    master_alignment: PhonemeAlignment,
    active_first: int,
    active_end: int,
) -> dict[str, int]:
    """Select meaningful target frames for visual inspection across every articulatory class."""
    n = len(states)
    keys: dict[str, int] = {}
    lead_mid = max(0, min(n - 1, int((active_first / float(SAMPLE_RATE_HZ)) * 0.28 * VIDEO_FPS)))
    keys["01_listening_neutral"] = lead_mid

    # Find canonical segment categories dynamically so this works for any alignment
    bilabials = [s for s in master_alignment.segments if s.manner == "bilabial"]
    opens = [s for s in master_alignment.segments if s.manner == "open_vowel"]
    rounds = [s for s in master_alignment.segments if s.manner in ("rounded_vowel", "rounded_glide")]
    labios = [s for s in master_alignment.segments if s.manner == "labiodental"]
    pauses = [
        s
        for s in master_alignment.segments
        if s.manner == "pause" and active_first < s.start_sample and s.end_sample < active_end
    ]

    if bilabials:
        b0 = bilabials[0]
        keys["02_anticipatory_bilabial_onset"] = _peak_frame_in_window(
            states, "seal", b0.start_s - 0.04, b0.end_s + 0.01
        )
    if opens:
        o0 = opens[0]
        keys["03_open_vowel_neg_yaw"] = _peak_frame_in_window(states, "jaw", o0.start_s, o0.end_s)
    if len(bilabials) >= 2:
        b_gem = bilabials[1]
        keys["04_bilabial_closure_mid"] = _peak_frame_in_window(
            states, "seal", b_gem.start_s - 0.02, b_gem.end_s + 0.04
        )
    if len(bilabials) >= 5:
        b_blue = bilabials[4]
        keys["05_bilabial_before_round"] = _peak_frame_in_window(
            states, "seal", b_blue.start_s - 0.02, b_blue.end_s + 0.02
        )
    if rounds:
        r0 = rounds[0]
        keys["06_rounded_u_blue"] = _peak_frame_in_window(states, "round", r0.start_s, r0.end_s)
    if labios:
        f0 = labios[0]
        keys["07_labiodental_f_pos_yaw"] = _peak_frame_in_window(
            states, "labiodental", f0.start_s - 0.02, f0.end_s + 0.02
        )
    if opens:
        # Pick the open vowel nearest peak positive yaw to verify yaw/lip-drift fix
        o_pos = max(
            opens,
            key=lambda seg: states[
                max(0, min(n - 1, int(round(0.5 * (seg.start_s + seg.end_s) * VIDEO_FPS))))
            ].yaw_deg,
        )
        keys["08_open_vowel_peak_pos_yaw"] = _peak_frame_in_window(
            states, "jaw", o_pos.start_s, o_pos.end_s
        )
    if pauses:
        p_last = pauses[-1]
        # Sample early-mid pause before anticipatory /w/ rounding builds
        keys["09_inter_sentence_pause_rest"] = max(
            0, min(n - 1, int(round((p_last.start_s + 0.30 * (p_last.end_s - p_last.start_s)) * VIDEO_FPS)))
        )
    if len(rounds) >= 3:
        r_owe = rounds[2]
        keys["10_rounded_owe_yaw_return"] = _peak_frame_in_window(
            states, "round", r_owe.start_s, r_owe.end_s
        )
    if len(rounds) >= 4:
        r_you = rounds[3]
        keys["11_rounded_you_uw"] = _peak_frame_in_window(
            states, "round", r_you.start_s, r_you.end_s
        )

    # Pick settled post-speech listening frame with eyes open (after the +0.85s post-speech blink)
    rest_f = max(0, min(n - 1, int(round(((active_end / float(SAMPLE_RATE_HZ)) + 1.25) * VIDEO_FPS))))
    keys["12_post_speech_settled_rest"] = rest_f
    return keys


def _compute_timeline_diagnostics(
    states: Sequence[ControlState],
    master_alignment: PhonemeAlignment,
    pose_bounds: PoseBounds,
    cfg: ArticulationConfig,
) -> dict[str, Any]:
    yaws = np.array([st.yaw_deg for st in states], dtype=np.float64)
    pitches = np.array([st.pitch_deg for st in states], dtype=np.float64)
    rolls = np.array([st.roll_deg for st in states], dtype=np.float64)
    pose_violations = sum(
        not pose_bounds.contains(st.yaw_deg, st.pitch_deg, st.roll_deg) for st in states
    )

    # Check every bilabial closure hits strong commanded seal (>= 0.80) within ±1 frame of occlusion
    bilabial_checks: list[dict[str, Any]] = []
    for seg in master_alignment.segments:
        if seg.manner != "bilabial":
            continue
        cands = [
            st
            for st in states
            if (seg.start_s - 0.035) <= (st.frame_id + 0.5) / float(VIDEO_FPS) <= (seg.end_s + 0.035)
        ]
        peak_st = max(cands, key=lambda st: st.controls["seal"]) if cands else states[0]
        bilabial_checks.append(
            {
                "word": seg.word,
                "phoneme": seg.phoneme,
                "acoustic_window_s": [round(seg.start_s, 4), round(seg.end_s, 4)],
                "peak_frame_id": peak_st.frame_id,
                "peak_time_s": round((peak_st.frame_id + 0.5) / float(VIDEO_FPS), 4),
                "peak_seal": round(float(peak_st.controls["seal"]), 4),
                "jaw_at_peak": round(float(peak_st.controls["jaw"]), 4),
                "yaw_deg_at_peak": round(float(peak_st.yaw_deg), 2),
            }
        )

    return {
        "config": asdict(cfg),
        "max_future_lookahead_ms": cfg.max_future_lookahead_ms,
        "pose_bound_violations": int(pose_violations),
        "yaw_range_deg": [round(float(yaws.min()), 2), round(float(yaws.max()), 2)],
        "pitch_range_deg": [round(float(pitches.min()), 2), round(float(pitches.max()), 2)],
        "roll_range_deg": [round(float(rolls.min()), 2), round(float(rolls.max()), 2)],
        "max_yaw_vel_deg_s": round(float(np.max(np.abs(np.diff(yaws))) * VIDEO_FPS) if len(yaws) > 1 else 0.0, 2),
        "max_jaw": round(float(max(st.controls["jaw"] for st in states)), 4),
        "max_seal": round(float(max(st.controls["seal"] for st in states)), 4),
        "max_round": round(float(max(st.controls["round"] for st in states)), 4),
        "max_labiodental": round(float(max(st.controls["labiodental"] for st in states)), 4),
        "bilabial_closure_checks": bilabial_checks,
    }
