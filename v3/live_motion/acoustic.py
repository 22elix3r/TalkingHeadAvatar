"""Strictly causal 48 kHz acoustic and spectral evidence extractor (0 ms lookahead).

Processes contiguous 1,600-sample (33.33 ms) mono PCM ticks into four causal
25 ms (1,200-sample) Hann-windowed sub-frames stepped every 400 samples (8.33 ms).
Every analyzed sample lies at or before the end of the current tick, preserving
exact prefix invariance.

Heuristic limitations are explicit:
- Zero future lookahead cannot anticipate upcoming unheard bilabials or rounding.
- Spectral/formant evidence separates broad acoustic classes (open/spread/rounded
  vowels, sibilant vs broadband fricatives, voiced nasal murmurs, intra-speech
  stop occlusions), not full phonetic place-of-articulation identity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from v3.portrait.contracts import SAMPLE_RATE_HZ

from .contracts import (
    ANALYSIS_WINDOW_SAMPLES,
    FFT_SIZE,
    HISTORY_BUFFER_SAMPLES,
    SUBFRAME_DT_S,
    SUBFRAME_HOP_SAMPLES,
    SUBFRAMES_PER_TICK,
    TICK_SAMPLES,
    AcousticEvidence,
    MotionConfig,
)


@dataclass(frozen=True)
class SubframeFeatures:
    """Causal acoustic/spectral evidence for one 8.33 ms sub-frame."""

    rms_db: float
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


def _clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else x)


def _ramp(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    return _clamp01((x - lo) / (hi - lo))


def _build_mel_filterbank(
    n_fft: int,
    sample_rate_hz: int,
    n_mels: int = 24,
    fmin: float = 80.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2, dtype=np.float64)
    hz_pts = mel_to_hz(mels)
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate_hz))
    fb = np.zeros((n_mels, len(fft_freqs)), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = float(hz_pts[m]), float(hz_pts[m + 1]), float(hz_pts[m + 2])
        up = (fft_freqs - f_left) / max(1e-6, f_center - f_left)
        down = (f_right - fft_freqs) / max(1e-6, f_right - f_center)
        tri = np.maximum(0.0, np.minimum(up, down))
        area = float(tri.sum())
        if area > 1e-8:
            tri /= area
        fb[m] = tri.astype(np.float32)
    return fb


def _smooth_band_mask(freqs: np.ndarray, f_lo: float, f_hi: float, taper: float = 20.0) -> np.ndarray:
    up = np.clip((freqs - (f_lo - taper)) / max(1e-6, taper), 0.0, 1.0)
    down = np.clip(((f_hi + taper) - freqs) / max(1e-6, taper), 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(math.pi * up)) * (0.5 - 0.5 * np.cos(math.pi * down))


class CausalAcousticAnalyzer:
    """Instance-owned causal spectral/formant/pitch/occlusion analyzer (zero global state)."""

    def __init__(self, config: MotionConfig) -> None:
        self._cfg = config

        # Precompute instance-owned immutable DSP tables.
        self._hann = np.hanning(ANALYSIS_WINDOW_SAMPLES).astype(np.float32)
        self._hann_energy = float(np.sum(self._hann.astype(np.float64) ** 2))
        self._freqs = np.fft.rfftfreq(FFT_SIZE, d=1.0 / float(SAMPLE_RATE_HZ)).astype(np.float64)
        self._mel_fb = _build_mel_filterbank(FFT_SIZE, SAMPLE_RATE_HZ, n_mels=24)

        # Frequency band masks over the 2048-point rfft grid (23.4375 Hz/bin).
        # F1_open stops at 820 Hz so back-vowel F2 (/u, oU/ at 840-1050 Hz) never masquerades as open F1.
        f = self._freqs
        self._m_speech_total = (f >= 65.0) & (f <= 10_000.0)
        self._m_low_murmur = (f >= 80.0) & (f < 310.0)
        self._m_f1_low = (f >= 240.0) & (f < 460.0)
        self._m_f1_high = (f >= 520.0) & (f < 820.0)
        self._m_f1_range = (f >= 240.0) & (f <= 830.0)
        self._m_f2_back = (f >= 780.0) & (f < 1420.0)
        self._m_f2_front = (f >= 1550.0) & (f <= 2900.0)
        self._m_f2_range = (f >= 780.0) & (f <= 2900.0)
        self._m_mid_vocalic = (f >= 380.0) & (f <= 2800.0)
        self._m_upper_than_murmur = (f >= 315.0) & (f <= 10_000.0)
        self._m_tilt_low = (f >= 220.0) & (f <= 1100.0)
        self._m_tilt_high = (f >= 1500.0) & (f <= 4500.0)
        self._m_mid_fric = (f >= 1800.0) & (f < 4500.0)
        self._m_high_sib = (f >= 4500.0) & (f <= 10_000.0)
        self._m_fric_flat = (f >= 1800.0) & (f <= 9500.0)
        self._m_voice_acf = _smooth_band_mask(f, 75.0, 1100.0, taper=25.0).astype(np.float64)

        # Mild pre-emphasis (+3 dB/octave power tilt) sharpens F2 without letting weak upper skirts swamp /u, oU/.
        self._pe_weight = np.clip(f / 500.0, 0.35, 8.0) ** 1.15

        # Pitch lag search range for 75-380 Hz at 48 kHz + Hann window ACF normalization.
        self._lag_min = int(SAMPLE_RATE_HZ // 380)  # 126
        self._lag_max = int(SAMPLE_RATE_HZ // 75)  # 640
        w_spec = np.abs(np.fft.rfft(self._hann.astype(np.float64), n=FFT_SIZE)) ** 2
        w_acf = np.fft.irfft(w_spec, n=FFT_SIZE)
        self._win_acf_norm = np.maximum(w_acf / max(1e-12, float(w_acf[0])), 0.30)

        # Mutable causal state (all captured in snapshot_state / restore_state).
        self._ring = np.zeros(HISTORY_BUFFER_SAMPLES, dtype=np.float32)
        self._prev_log_mel = np.full(24, -10.0, dtype=np.float32)
        self._noise_floor_db: float = float(config.noise_floor_init_db)
        self._speech_peak_db: float = float(config.speech_peak_init_db)
        self._vowel_mid_env_db: float = -65.0
        self._prev_mid_db: float = -80.0
        self._recent_vocalic_age_s: float = 10.0
        self._occlusion_elapsed_s: float = 0.0
        self._occlusion_armed: bool = False
        self._speech_active: bool = False
        self._f0_baseline_hz: float = 165.0
        self._f0_initialized: bool = False
        self._prominence_ema: float = 0.0

    def reset_for_interrupt(self) -> None:
        """Clear audio waveform history and short-term phonetic/occlusion trackers.

        Prevents cancelled speech from leaking into post-interrupt spectral windows
        or triggering spurious post-vowel stop closures on silence onset.
        """
        self._ring.fill(0.0)
        self._prev_log_mel.fill(-10.0)
        self._vowel_mid_env_db = -65.0
        self._prev_mid_db = -80.0
        self._recent_vocalic_age_s = 10.0
        self._occlusion_elapsed_s = 0.0
        self._occlusion_armed = False
        self._speech_active = False
        self._prominence_ema = 0.0

    def reset_epoch_audio_buffer(self) -> None:
        """Clear waveform history on an epoch-local pts=0 boundary without losing speaker baselines."""
        self._ring.fill(0.0)
        self._prev_log_mel.fill(-10.0)
        self._vowel_mid_env_db = -65.0
        self._prev_mid_db = -80.0
        self._recent_vocalic_age_s = 10.0
        self._occlusion_elapsed_s = 0.0
        self._occlusion_armed = False
        self._speech_active = False
        self._prominence_ema = 0.0

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "ring": self._ring.tobytes(),
            "prev_log_mel": self._prev_log_mel.tobytes(),
            "noise_floor_db": self._noise_floor_db,
            "speech_peak_db": self._speech_peak_db,
            "vowel_mid_env_db": self._vowel_mid_env_db,
            "prev_mid_db": self._prev_mid_db,
            "recent_vocalic_age_s": self._recent_vocalic_age_s,
            "occlusion_elapsed_s": self._occlusion_elapsed_s,
            "occlusion_armed": self._occlusion_armed,
            "speech_active": self._speech_active,
            "f0_baseline_hz": self._f0_baseline_hz,
            "f0_initialized": self._f0_initialized,
            "prominence_ema": self._prominence_ema,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        ring = np.frombuffer(state["ring"], dtype=np.float32)
        if ring.shape != (HISTORY_BUFFER_SAMPLES,):
            raise ValueError("Corrupted acoustic ring buffer in snapshot.")
        self._ring = ring.copy()
        mel = np.frombuffer(state["prev_log_mel"], dtype=np.float32)
        if mel.shape != (24,):
            raise ValueError("Corrupted mel history in snapshot.")
        self._prev_log_mel = mel.copy()
        self._noise_floor_db = float(state["noise_floor_db"])
        self._speech_peak_db = float(state["speech_peak_db"])
        self._vowel_mid_env_db = float(state["vowel_mid_env_db"])
        self._prev_mid_db = float(state["prev_mid_db"])
        self._recent_vocalic_age_s = float(state["recent_vocalic_age_s"])
        self._occlusion_elapsed_s = float(state["occlusion_elapsed_s"])
        self._occlusion_armed = bool(state["occlusion_armed"])
        self._speech_active = bool(state["speech_active"])
        self._f0_baseline_hz = float(state["f0_baseline_hz"])
        self._f0_initialized = bool(state["f0_initialized"])
        self._prominence_ema = float(state["prominence_ema"])

    def _silent_subframe(self) -> SubframeFeatures:
        return SubframeFeatures(
            rms_db=-96.0,
            speech_level=0.0,
            voicing=0.0,
            f0_hz=0.0,
            f0_semitones=0.0,
            f1_centroid_hz=0.0,
            f2_centroid_hz=0.0,
            spectral_tilt_db=0.0,
            fric_flatness=0.0,
            zcr=0.0,
            flux_pos=0.0,
            vowel_openness=0.0,
            vowel_spread=0.0,
            vowel_round=0.0,
            nasal_bilabial=0.0,
            stop_occlusion=0.0,
            labiodental_fric=0.0,
            sibilant_fric=0.0,
            vocalic_prominence=0.0,
            speech_active=False,
        )

    def analyze_tick(
        self,
        pcm_f32: np.ndarray,
        *,
        listening: bool,
    ) -> tuple[tuple[SubframeFeatures, ...], AcousticEvidence]:
        """Advance causal ring buffer by 1,600 samples and extract 4 sub-frames of evidence."""
        if pcm_f32.shape != (TICK_SAMPLES,):
            raise ValueError(f"Expected ({TICK_SAMPLES},) float32 PCM, got {pcm_f32.shape}")

        # Strictly gate out incoming/spurious PCM while listening.
        if listening:
            self._ring[:-TICK_SAMPLES] = self._ring[TICK_SAMPLES:]
            self._ring[-TICK_SAMPLES:] = 0.0
            self._prev_log_mel.fill(-10.0)
            self._vowel_mid_env_db = max(-80.0, self._vowel_mid_env_db - 12.0)
            self._prev_mid_db = -80.0
            self._recent_vocalic_age_s = min(10.0, self._recent_vocalic_age_s + SUBFRAMES_PER_TICK * SUBFRAME_DT_S)
            self._occlusion_elapsed_s = 0.0
            self._occlusion_armed = False
            self._speech_active = False
            self._prominence_ema *= 0.45
            silent = self._silent_subframe()
            ev = AcousticEvidence(
                rms_db=-96.0,
                noise_floor_db=self._noise_floor_db,
                speech_level=0.0,
                voicing=0.0,
                f0_hz=0.0,
                f0_semitones=0.0,
                f1_centroid_hz=0.0,
                f2_centroid_hz=0.0,
                spectral_tilt_db=0.0,
                fric_flatness=0.0,
                zcr=0.0,
                flux_pos=0.0,
                vowel_openness=0.0,
                vowel_spread=0.0,
                vowel_round=0.0,
                nasal_bilabial=0.0,
                stop_occlusion=0.0,
                labiodental_fric=0.0,
                sibilant_fric=0.0,
                vocalic_prominence=0.0,
                speech_active=False,
                listening_gated=True,
            )
            return (silent, silent, silent, silent), ev

        # Shift causal ring buffer and append new 1,600 samples.
        self._ring[:-TICK_SAMPLES] = self._ring[TICK_SAMPLES:]
        self._ring[-TICK_SAMPLES:] = pcm_f32

        # Extract 4 causal 25 ms windows ending at -1200, -800, -400, 0 relative to buffer end.
        n = HISTORY_BUFFER_SAMPLES
        frames = np.empty((SUBFRAMES_PER_TICK, ANALYSIS_WINDOW_SAMPLES), dtype=np.float32)
        for i in range(SUBFRAMES_PER_TICK):
            end_idx = n - (SUBFRAMES_PER_TICK - 1 - i) * SUBFRAME_HOP_SAMPLES
            start_idx = end_idx - ANALYSIS_WINDOW_SAMPLES
            frames[i] = self._ring[start_idx:end_idx]

        # Remove DC per sub-frame before spectral and autocorrelation analysis.
        frames_zm = frames - frames.mean(axis=1, keepdims=True)
        windowed = frames_zm * self._hann[None, :]
        spec_c = np.fft.rfft(windowed.astype(np.float64), n=FFT_SIZE, axis=1)
        power = (spec_c.real * spec_c.real) + (spec_c.imag * spec_c.imag)

        # Band-limited FFT autocorrelation for voicing & F0 (zero circular aliasing).
        acf_all = np.fft.irfft(power * self._m_voice_acf[None, :], n=FFT_SIZE, axis=1)

        # 24-band log-mel spectrum for causal spectral flux.
        mel_e = (power.astype(np.float32)) @ self._mel_fb.T
        log_mel = np.log10(np.maximum(mel_e, 1e-10))

        subframes: list[SubframeFeatures] = []
        for i in range(SUBFRAMES_PER_TICK):
            sf = self._analyze_one_subframe(frames_zm[i], power[i], acf_all[i], log_mel[i])
            subframes.append(sf)

        # Summarize tick evidence using causal averages/peaks over the 4 sub-frames.
        last = subframes[-1]
        ev = AcousticEvidence(
            rms_db=float(np.mean([s.rms_db for s in subframes])),
            noise_floor_db=float(self._noise_floor_db),
            speech_level=float(np.mean([s.speech_level for s in subframes])),
            voicing=float(np.mean([s.voicing for s in subframes])),
            f0_hz=float(last.f0_hz),
            f0_semitones=float(last.f0_semitones),
            f1_centroid_hz=float(np.mean([s.f1_centroid_hz for s in subframes])),
            f2_centroid_hz=float(np.mean([s.f2_centroid_hz for s in subframes])),
            spectral_tilt_db=float(np.mean([s.spectral_tilt_db for s in subframes])),
            fric_flatness=float(np.mean([s.fric_flatness for s in subframes])),
            zcr=float(np.mean([s.zcr for s in subframes])),
            flux_pos=float(np.max([s.flux_pos for s in subframes])),
            vowel_openness=float(np.mean([s.vowel_openness for s in subframes])),
            vowel_spread=float(np.mean([s.vowel_spread for s in subframes])),
            vowel_round=float(np.mean([s.vowel_round for s in subframes])),
            nasal_bilabial=float(np.max([s.nasal_bilabial for s in subframes])),
            stop_occlusion=float(np.max([s.stop_occlusion for s in subframes])),
            labiodental_fric=float(np.max([s.labiodental_fric for s in subframes])),
            sibilant_fric=float(np.mean([s.sibilant_fric for s in subframes])),
            vocalic_prominence=float(np.mean([s.vocalic_prominence for s in subframes])),
            speech_active=any(s.speech_active for s in subframes),
            listening_gated=False,
        )
        return tuple(subframes), ev

    def _analyze_one_subframe(
        self,
        seg: np.ndarray,
        power: np.ndarray,
        acf: np.ndarray,
        log_mel: np.ndarray,
    ) -> SubframeFeatures:
        cfg = self._cfg
        dt = SUBFRAME_DT_S

        energy = float(np.mean(seg * seg))
        rms = math.sqrt(energy + 1e-12)
        rms_db = max(-96.0, 20.0 * math.log10(rms + 1e-7))

        # Causal positive spectral flux across 24 log-mel bands.
        diff_mel = np.maximum(0.0, log_mel - self._prev_log_mel)
        flux_pos = float(np.mean(diff_mel))
        self._prev_log_mel = log_mel.copy()

        # Zero-crossing rate.
        zcr = float(np.mean((seg[:-1] * seg[1:]) < 0.0)) if len(seg) > 1 else 0.0

        # Causal noise floor & active speech peak tracking.
        if rms_db < self._noise_floor_db:
            self._noise_floor_db += 0.12 * (rms_db - self._noise_floor_db)
        elif not self._speech_active and rms_db < cfg.min_speech_abs_db:
            self._noise_floor_db += 0.004 * (rms_db - self._noise_floor_db)
        self._noise_floor_db = float(np.clip(self._noise_floor_db, -78.0, -48.0))

        snr_db = rms_db - self._noise_floor_db
        if self._speech_active:
            if rms_db < cfg.min_speech_abs_db - 4.0 or snr_db < cfg.speech_vad_off_snr_db:
                self._speech_active = False
        else:
            if rms_db >= cfg.min_speech_abs_db and snr_db >= cfg.speech_vad_on_snr_db:
                self._speech_active = True

        if self._speech_active:
            if rms_db > self._speech_peak_db:
                self._speech_peak_db += 0.18 * (rms_db - self._speech_peak_db)
            else:
                self._speech_peak_db += 0.002 * (rms_db - self._speech_peak_db)
        else:
            self._speech_peak_db += 0.0005 * (cfg.speech_peak_init_db - self._speech_peak_db)
        self._speech_peak_db = float(np.clip(self._speech_peak_db, -34.0, -3.0))

        # Normalized speech loudness relative to speaker level (avoids raw gain sensitivity).
        ref_floor = max(self._noise_floor_db + 6.0, self._speech_peak_db - 28.0)
        speech_level = _ramp(rms_db, ref_floor, self._speech_peak_db - 1.5)

        # Spectral band power ratios.
        p_tot = float(power[self._m_speech_total].sum()) + 1e-12
        low_murmur = float(power[self._m_low_murmur].sum()) / p_tot
        f1_low = float(power[self._m_f1_low].sum()) / p_tot
        f1_high = float(power[self._m_f1_high].sum()) / p_tot
        f2_back = float(power[self._m_f2_back].sum()) / p_tot
        f2_front = float(power[self._m_f2_front].sum()) / p_tot
        mid_fric = float(power[self._m_mid_fric].sum()) / p_tot
        high_sib = float(power[self._m_high_sib].sum()) / p_tot

        # Pre-emphasized spectrum for crisp formant/F2 separation.
        p_pe = power * self._pe_weight
        p_f1 = power[self._m_f1_range]
        f1_sum = float(p_f1.sum())
        if f1_sum > 1e-10:
            f1_centroid_hz = float(np.dot(p_f1, self._freqs[self._m_f1_range]) / f1_sum)
        else:
            f1_centroid_hz = 320.0

        p_f2 = p_pe[self._m_f2_range]
        f2_sum = float(p_f2.sum())
        if f2_sum > 1e-10:
            f2_centroid_hz = float(np.dot(p_f2, self._freqs[self._m_f2_range]) / f2_sum)
        else:
            f2_centroid_hz = 950.0

        # Spectral tilt between low-mid (220-1050 Hz) and upper-mid (1500-4500 Hz).
        p_tl = float(power[self._m_tilt_low].sum()) + 1e-12
        p_th = float(power[self._m_tilt_high].sum()) + 1e-12
        spectral_tilt_db = 10.0 * math.log10(p_th / p_tl)

        # High-band spectral flatness (Wiener entropy in 1.8-9.5 kHz):
        # high for broadband diffuse /f, v/, low for peaked narrowband /s, z/.
        p_ff = power[self._m_fric_flat]
        p_ff_mean = float(np.mean(p_ff))
        if p_ff_mean > 1e-12:
            geo_mean = math.exp(float(np.mean(np.log(p_ff + 1e-15))))
            fric_flatness = _clamp01(geo_mean / (p_ff_mean + 1e-15))
        else:
            fric_flatness = 0.0

        # Band-limited voicing & F0 estimation from normalized autocorrelation.
        voicing = 0.0
        f0_hz = 0.0
        f0_semitones = 0.0
        acf0 = float(acf[0])
        if rms_db > cfg.min_speech_abs_db - 4.0 and acf0 > 1e-10:
            search_raw = acf[self._lag_min : self._lag_max + 1]
            norm_slice = self._win_acf_norm[self._lag_min : self._lag_max + 1]
            corr = search_raw / (acf0 * norm_slice)
            best_rel = int(np.argmax(corr))
            peak_corr = _clamp01(float(corr[best_rel]))
            level_gate = _ramp(rms_db, cfg.min_speech_abs_db - 4.0, cfg.min_speech_abs_db + 10.0)
            # Suppress false voicing from pure high-frequency sibilant noise.
            noise_gate = 1.0 - 0.75 * _ramp(high_sib + mid_fric, 0.55, 0.90)
            voicing = _clamp01(peak_corr * level_gate * noise_gate)
            if voicing >= 0.34:
                lag = self._lag_min + best_rel
                if 0 < best_rel < len(corr) - 1:
                    c_m = float(corr[best_rel - 1])
                    c_0 = float(corr[best_rel])
                    c_p = float(corr[best_rel + 1])
                    denom = c_m - 2.0 * c_0 + c_p
                    offset = 0.5 * (c_m - c_p) / denom if abs(denom) > 1e-8 else 0.0
                    offset = float(np.clip(offset, -0.5, 0.5))
                else:
                    offset = 0.0
                f0_hz = float(SAMPLE_RATE_HZ) / max(1.0, float(lag) + offset)
                if not self._f0_initialized:
                    self._f0_baseline_hz = f0_hz
                    self._f0_initialized = True
                else:
                    self._f0_baseline_hz += 0.015 * (f0_hz - self._f0_baseline_hz)
                f0_semitones = 12.0 * math.log2(max(50.0, f0_hz) / max(50.0, self._f0_baseline_hz))
                f0_semitones = float(np.clip(f0_semitones, -10.0, 10.0))

        # Mid-band vocalic energy (380-2800 Hz) normalized to match rms_db dBFS scale.
        mid_power = (
            2.0
            * float(power[self._m_mid_vocalic].sum())
            / max(1e-12, float(FFT_SIZE) * self._hann_energy)
        )
        mid_db = max(-96.0, 10.0 * math.log10(mid_power + 1e-12))
        mid_drop_step_db = self._prev_mid_db - mid_db
        self._prev_mid_db = mid_db

        fric_total = mid_fric + high_sib
        vocalic_ratio = _clamp01(f1_low + f1_high + f2_back + f2_front - 0.8 * high_sib)
        is_vocalic_now = (
            self._speech_active
            and voicing >= 0.34
            and vocalic_ratio >= 0.38
            and (f1_low + f1_high + f2_back + f2_front) > 0.45
            and low_murmur < 0.80
        )

        if is_vocalic_now:
            if mid_db > self._vowel_mid_env_db:
                self._vowel_mid_env_db += 0.35 * (mid_db - self._vowel_mid_env_db)
            else:
                self._vowel_mid_env_db += 0.05 * (mid_db - self._vowel_mid_env_db)
            self._recent_vocalic_age_s = 0.0
            self._occlusion_elapsed_s = 0.0
            self._occlusion_armed = False
        else:
            self._recent_vocalic_age_s = min(10.0, self._recent_vocalic_age_s + dt)
            self._vowel_mid_env_db += 0.012 * (-65.0 - self._vowel_mid_env_db)

        # ---- Broad causal articulatory evidence scores in [0, 1] ----

        # 1. Sibilant fricative (/s, z/): peaked high-frequency energy (>4.5 kHz), low flatness.
        sib_dominance = _ramp(high_sib / max(1e-4, mid_fric + 0.08), 1.35, 3.2)
        sib_peaked = 1.0 - _ramp(fric_flatness, 0.22, 0.52)
        sibilant_fric = _clamp01(
            _ramp(high_sib, 0.30, 0.68)
            * (0.45 + 0.55 * sib_dominance)
            * (0.40 + 0.60 * sib_peaked)
            * _ramp(zcr, 0.14, 0.30)
            * (1.0 - 0.70 * voicing)
            * _ramp(rms_db, cfg.min_speech_abs_db - 2.0, cfg.min_speech_abs_db + 12.0)
        )

        # 2. Labiodental / diffuse broadband fricative (/f, v/):
        #    flat broadband energy across 1.8-9.5 kHz, low vocalic F1_high, not peaked sibilant.
        #    For voiced /v/, low voice bar (80-340 Hz) can co-occur with diffuse frication.
        broad_energy_gate = _ramp(fric_total, 0.22, 0.58) * _ramp(rms_db, cfg.min_speech_abs_db - 2.0, cfg.min_speech_abs_db + 10.0)
        flatness_cue = _ramp(fric_flatness, 0.24, 0.55)
        not_sibilant = 1.0 - 0.90 * sibilant_fric
        weak_open_vowel = 1.0 - _ramp(f1_high + f2_front, 0.28, 0.60)
        labiodental_fric = _clamp01(broad_energy_gate * flatness_cue * not_sibilant * weak_open_vowel)

        # 3. Voiced bilabial/nasal murmur (/m/ heuristic):
        #    strongly voiced, dominant 80-310 Hz energy, heavily damped above 315 Hz,
        #    attenuated in mid-vocalic band relative to vowel envelope or low-moderate loudness.
        upper_share = float(power[self._m_upper_than_murmur].sum()) / p_tot
        upper_damping = 1.0 - _ramp(upper_share, 0.14, 0.42)
        murmur_band_cue = _ramp(low_murmur, 0.62, 0.86) * upper_damping
        mid_atten_db = self._vowel_mid_env_db - mid_db
        murmur_level_cue = max(
            _ramp(mid_atten_db, 6.0, 14.0),
            1.0 - _ramp(rms_db, -28.0, -18.0),
        )
        nasal_bilabial = _clamp01(
            _ramp(voicing, 0.38, 0.72)
            * murmur_band_cue
            * (0.25 + 0.75 * murmur_level_cue)
            * _ramp(rms_db, cfg.min_speech_abs_db - 4.0, cfg.min_speech_abs_db + 6.0)
        )

        # 4. Intra-speech stop occlusion (/p, b/ heuristic):
        #    rapid drop out of recent vocalic speech into silence or low voice bar,
        #    excluding fricatives and bounded in duration so pauses relax to rest.
        if (
            not is_vocalic_now
            and fric_total < 0.28
            and self._recent_vocalic_age_s <= 0.15
            and (mid_atten_db >= 11.0 or mid_drop_step_db >= 6.5)
        ):
            self._occlusion_armed = True

        stop_occlusion = 0.0
        if self._occlusion_armed and not is_vocalic_now and fric_total < 0.28:
            self._occlusion_elapsed_s += dt
            if self._occlusion_elapsed_s <= 0.135:
                # Smoothly ramp in over first 25 ms, relax cleanly past 105 ms into rest pause.
                onset = _ramp(self._occlusion_elapsed_s, 0.0, 0.024)
                timeout_fade = 1.0 - _ramp(self._occlusion_elapsed_s, 0.095, 0.135)
                voice_bar_bonus = 0.15 * _ramp(low_murmur * voicing, 0.20, 0.60)
                stop_occlusion = _clamp01((0.82 * onset + voice_bar_bonus) * timeout_fade)
            else:
                self._occlusion_armed = False
        elif is_vocalic_now or fric_total >= 0.28:
            self._occlusion_armed = False
            self._occlusion_elapsed_s = 0.0

        # 5. Vowel articulation dimensions (strictly spectral/formant-weighted, NOT RMS-only!):
        #    Active only when speech has real vocalic support and is not nasal/fricative occluded.
        vocalic_gate = _clamp01(
            _ramp(voicing, 0.26, 0.64)
            * _ramp(speech_level, 0.12, 0.55)
            * (1.0 - 0.85 * sibilant_fric)
            * (1.0 - 0.80 * labiodental_fric)
            * (1.0 - 0.90 * nasal_bilabial)
        )

        # 5a. Openness (jaw): driven primarily by true F1 frequency (240-830 Hz) and F1_open
        #     share vs F1_low, with only mild loudness modulation so high vowels /i, u/ stay
        #     narrower than open /a, ae/ at identical RMS.
        f1_open_share = f1_high / max(1e-4, f1_low + f1_high)
        f1_open_cue = 0.55 * _ramp(f1_centroid_hz, 370.0, 710.0) + 0.45 * _ramp(f1_open_share, 0.18, 0.72)
        loud_mod = 0.65 + 0.35 * speech_level
        vowel_openness = _clamp01(vocalic_gate * (0.20 + 0.80 * f1_open_cue) * loud_mod)

        # 5b. Spread (/i, e, ae/): driven by high F2 centroid (>1500 Hz) and f2_front ratio.
        f2_front_share = f2_front / max(1e-4, f2_back + f2_front + f1_low * 0.4)
        f2_spread_cue = 0.52 * _ramp(f2_centroid_hz, 1450.0, 2200.0) + 0.48 * _ramp(f2_front_share, 0.25, 0.65)
        tilt_bright = _ramp(spectral_tilt_db, -14.0, -2.0)
        vowel_spread = _clamp01(vocalic_gate * f2_spread_cue * (0.55 + 0.45 * tilt_bright))

        # 5c. Rounding (/u, oU, w/): low-to-mid F1 (not wide open /a/), low F2 (<1250 Hz),
        #     dark negative spectral tilt, and full vocalic loudness (not quiet /m/ murmur).
        dark_tilt = 1.0 - _ramp(spectral_tilt_db, -18.0, -6.0)
        low_f2_cue = 1.0 - _ramp(f2_centroid_hz, 1020.0, 1460.0)
        front_absence = 1.0 - _ramp(f2_front_share, 0.10, 0.36)
        back_presence = _ramp(f1_low + f2_back, 0.28, 0.62)
        not_wide_open = 1.0 - 0.92 * _ramp(f1_centroid_hz, 520.0, 680.0)
        vowel_round = _clamp01(
            vocalic_gate
            * back_presence
            * front_absence
            * (0.45 * dark_tilt + 0.55 * low_f2_cue)
            * not_wide_open
        )

        # 6. Smooth vocalic prominence for prosody (phrase stress, NOT raw energy jitter).
        raw_prom = _clamp01(vocalic_gate * (0.55 * speech_level + 0.45 * vowel_openness))
        self._prominence_ema += 0.24 * (raw_prom - self._prominence_ema)

        return SubframeFeatures(
            rms_db=rms_db,
            speech_level=speech_level,
            voicing=voicing,
            f0_hz=f0_hz,
            f0_semitones=f0_semitones,
            f1_centroid_hz=f1_centroid_hz,
            f2_centroid_hz=f2_centroid_hz,
            spectral_tilt_db=spectral_tilt_db,
            fric_flatness=fric_flatness,
            zcr=zcr,
            flux_pos=flux_pos,
            vowel_openness=vowel_openness,
            vowel_spread=vowel_spread,
            vowel_round=vowel_round,
            nasal_bilabial=nasal_bilabial,
            stop_occlusion=stop_occlusion,
            labiodental_fric=labiodental_fric,
            sibilant_fric=sibilant_fric,
            vocalic_prominence=self._prominence_ema,
            speech_active=self._speech_active,
        )
