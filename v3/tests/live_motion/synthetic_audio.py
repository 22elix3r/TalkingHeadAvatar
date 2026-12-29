"""Deterministic synthetic 48 kHz mono int16 LE audio fixtures for CPU motion tests.

Strictly synthetic oscillator/filtered-noise test signals — never real voice recordings.
"""

from __future__ import annotations

import math
import numpy as np

from v3.live_motion import TICK_BYTES, TICK_SAMPLES
from v3.portrait.contracts import SAMPLE_RATE_HZ


def silence_tick() -> bytes:
    """One 33.33 ms (1,600-sample) tick of exact digital silence."""
    return b"\x00" * TICK_BYTES


def float32_to_pcm16_ticks(signal: np.ndarray) -> list[bytes]:
    """Slice a float32 [-1, 1] 48 kHz array into exact 1,600-sample int16 LE ticks."""
    arr = np.asarray(signal, dtype=np.float32).reshape(-1)
    pad = (-len(arr)) % TICK_SAMPLES
    if pad:
        arr = np.concatenate([arr, np.zeros(pad, dtype=np.float32)])
    i16 = np.clip(np.rint(arr * 32767.0), -32768, 32767).astype("<i2")
    ticks: list[bytes] = []
    for start in range(0, len(i16), TICK_SAMPLES):
        ticks.append(i16[start : start + TICK_SAMPLES].tobytes())
    return ticks


def _scale_to_rms(sig: np.ndarray, target_rms: float) -> np.ndarray:
    cur = float(np.sqrt(np.mean(sig.astype(np.float64) ** 2)))
    if cur < 1e-9:
        return np.zeros_like(sig, dtype=np.float32)
    return (sig * (target_rms / cur)).astype(np.float32)


def synth_formant_vowel(
    *,
    num_ticks: int,
    f0_hz: float,
    formants_hz: tuple[tuple[float, float], ...],
    target_rms: float = 0.16,
    f0_end_hz: float | None = None,
) -> np.ndarray:
    """Synthesize a voiced harmonic vowel with resonant formant weighting (synthetic test fixture).

    `formants_hz` is a sequence of `(center_hz, bandwidth_hz)` pairs.
    """
    n = num_ticks * TICK_SAMPLES
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE_HZ)
    if f0_end_hz is None or abs(f0_end_hz - f0_hz) < 1e-6:
        phase = 2.0 * math.pi * f0_hz * t
    else:
        # Linear pitch sweep for prosodic emphasis tests.
        slope = (f0_end_hz - f0_hz) / max(1e-6, n / float(SAMPLE_RATE_HZ))
        phase = 2.0 * math.pi * (f0_hz * t + 0.5 * slope * t * t)

    sig = np.zeros(n, dtype=np.float64)
    max_harm = int(min(30, 4200.0 // max(60.0, f0_hz)))
    for h in range(1, max_harm + 1):
        freq = h * (0.5 * (f0_hz + (f0_end_hz or f0_hz)))
        # Glottal spectral tilt (~1/h) shaped by formant resonators.
        gain = 0.18 / float(h)
        for fc, bw in formants_hz:
            gain += 1.0 / (1.0 + ((freq - fc) / max(25.0, bw)) ** 2)
        sig += gain * np.sin(h * phase)

    # Gentle 6 ms onset/offset fade to prevent artificial click artifacts.
    fade = min(288, n // 4)
    if fade > 1:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade))
        sig[:fade] *= ramp
        sig[-fade:] *= ramp[::-1]

    return _scale_to_rms(sig.astype(np.float32), target_rms)


def synth_open_aa(num_ticks: int, *, target_rms: float = 0.16, f0_hz: float = 155.0, f0_end_hz: float | None = None) -> np.ndarray:
    """Synthetic open vowel /a/ (high F1 ~740 Hz, mid-back F2 ~1150 Hz)."""
    return synth_formant_vowel(
        num_ticks=num_ticks,
        f0_hz=f0_hz,
        f0_end_hz=f0_end_hz,
        formants_hz=((740.0, 95.0), (1150.0, 120.0)),
        target_rms=target_rms,
    )


def synth_spread_iy(num_ticks: int, *, target_rms: float = 0.16, f0_hz: float = 160.0) -> np.ndarray:
    """Synthetic front spread vowel /i/ (low F1 ~300 Hz, high F2 ~2300 Hz)."""
    return synth_formant_vowel(
        num_ticks=num_ticks,
        f0_hz=f0_hz,
        formants_hz=((300.0, 65.0), (2300.0, 160.0)),
        target_rms=target_rms,
    )


def synth_round_uw(num_ticks: int, *, target_rms: float = 0.16, f0_hz: float = 150.0) -> np.ndarray:
    """Synthetic back rounded vowel /u/ (low F1 ~330 Hz, low F2 ~850 Hz, dark tilt)."""
    n = num_ticks * TICK_SAMPLES
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE_HZ)
    sig = (
        0.55 * np.sin(2.0 * math.pi * f0_hz * t)
        + 0.72 * np.sin(2.0 * math.pi * 320.0 * t)
        + 0.34 * np.sin(2.0 * math.pi * 840.0 * t)
    )
    return _scale_to_rms(sig.astype(np.float32), target_rms)


def synth_bilabial_nasal_m(num_ticks: int, *, target_rms: float = 0.032, f0_hz: float = 150.0) -> np.ndarray:
    """Synthetic bilabial nasal murmur /m/ (strong 150-290 Hz voice bar, heavily damped above 380 Hz)."""
    n = num_ticks * TICK_SAMPLES
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE_HZ)
    sig = 0.85 * np.sin(2.0 * math.pi * f0_hz * t) + 0.30 * np.sin(2.0 * math.pi * 270.0 * t)
    return _scale_to_rms(sig.astype(np.float32), target_rms)


def synth_labiodental_f(num_ticks: int, *, target_rms: float = 0.055, seed: int = 101) -> np.ndarray:
    """Synthetic diffuse broadband labiodental fricative /f/ (flat energy across 1.8-9.5 kHz)."""
    n = num_ticks * TICK_SAMPLES
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n)
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(SAMPLE_RATE_HZ))
    mask = ((freqs >= 1700.0) & (freqs <= 9600.0)).astype(np.float64)
    filtered = np.fft.irfft(spec * mask, n=n)
    return _scale_to_rms(filtered.astype(np.float32), target_rms)


def synth_sibilant_s(num_ticks: int, *, target_rms: float = 0.16, seed: int = 202) -> np.ndarray:
    """Synthetic peaked high-frequency sibilant /s/ (narrow peak 5.4-7.8 kHz)."""
    n = num_ticks * TICK_SAMPLES
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n)
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(SAMPLE_RATE_HZ))
    # Peaked sibilant resonance around 6.4 kHz (low spectral flatness, high ZCR).
    peak = np.exp(-0.5 * ((freqs - 6400.0) / 550.0) ** 2)
    filtered = np.fft.irfft(spec * peak, n=n)
    return _scale_to_rms(filtered.astype(np.float32), target_rms)
