"""10 ms Host-Side Reference-Aware Residual Echo Gate (RA-REG) and Laughter Detector.

Strictly causal (`0 ms` future lookahead) at 16 kHz / 160 samples (10 ms):
  1. GCC-PHAT acoustic delay estimation between playout reference and mic capture (`0..48 ms`).
  2. Double-talk-protected delay-aligned NLMS linear echo canceller (`128` taps = `8 ms`).
  3. Vocal-band magnitude-squared coherence + nonlinear envelope correlation (catches
     harmonic loudspeaker distortion that browser AEC3 misses).
  4. Causal 50 Hz modulation-spectrum laughter detector (`3.5–7.5 Hz` vocal-burst rhythm)
     for `S18` shared amusement gating without false interruption.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from .contracts import MIC_SAMPLE_RATE_HZ, RAREG_FRAME_SAMPLES, RAREGOutput


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x <= lo else (hi if x >= hi else x)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _rms_db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    return 20.0 * math.log10(max(rms, 1e-6))


class ReferenceAwareEchoGate:
    """Causal 10 ms host-side Reference-Aware Residual Echo Gate (RA-REG)."""

    def __init__(
        self,
        *,
        sample_rate_hz: int = MIC_SAMPLE_RATE_HZ,
        frame_samples: int = RAREG_FRAME_SAMPLES,
        max_delay_samples: int = 768,  # 48 ms @ 16 kHz
        nlms_taps: int = 128,  # 8 ms adaptive filter around delay
        nlms_mu: float = 0.25,
        f0_ref_hz: float = 165.0,
    ) -> None:
        self._sr = int(sample_rate_hz)
        self._frame = int(frame_samples)
        self._max_delay = int(max_delay_samples)
        self._nlms_taps = int(nlms_taps)
        self._nlms_mu = float(nlms_mu)
        self._f0_ref_hz = float(f0_ref_hz)

        # Causal history rings (1024 samples = 64 ms for GCC-PHAT + NLMS, 2048 for coherence)
        self._ring_len = max(1024, self._max_delay + self._nlms_taps + self._frame)
        self._ref_ring = np.zeros(self._ring_len, dtype=np.float32)
        self._mic_ring = np.zeros(self._ring_len, dtype=np.float32)
        self._res_ring = np.zeros(self._ring_len, dtype=np.float32)

        # Delay tracker and NLMS weights
        self._est_delay: int = 0
        self._delay_confidence: float = 0.0
        self._weights = np.zeros(self._nlms_taps, dtype=np.float32)
        self._noise_floor_db: float = -56.0
        self._frame_count: int = 0

        # Smooth spectral coherence accumulators (129 bins for 256-pt rFFT)
        self._fft_n = 256
        self._hann = np.hanning(self._fft_n).astype(np.float32)
        freqs = np.fft.rfftfreq(self._fft_n, d=1.0 / float(self._sr))
        self._vocal_mask = (freqs >= 300.0) & (freqs <= 3400.0)
        self._s_mm = np.full(self._fft_n // 2 + 1, 1e-8, dtype=np.float32)
        self._s_rr = np.full(self._fft_n // 2 + 1, 1e-8, dtype=np.float32)
        self._s_mr = np.zeros(self._fft_n // 2 + 1, dtype=np.complex64)

        # 100 Hz short-time energy envelope ring (1.2 s = 120 frames) for laughter modulation
        self._env_len = 120
        self._env_ring = np.zeros(self._env_len, dtype=np.float32)
        self._zcr_ring = np.zeros(self._env_len, dtype=np.float32)
        self._mod_freqs = np.fft.rfftfreq(self._env_len, d=self._frame / float(self._sr))
        self._laugh_band = (self._mod_freqs >= 3.5) & (self._mod_freqs <= 7.5)
        self._speech_mod_band = (self._mod_freqs >= 0.8) & (self._mod_freqs <= 12.0)

        # Smooth states
        self._p_echo_ema: float = 0.0
        self._p_dt_ema: float = 0.0
        self._p_laugh_ema: float = 0.0
        self._last_f0_st: float = 0.0

    def reset(self) -> None:
        self._ref_ring.fill(0.0)
        self._mic_ring.fill(0.0)
        self._res_ring.fill(0.0)
        self._est_delay = 0
        self._delay_confidence = 0.0
        self._weights.fill(0.0)
        self._noise_floor_db = -56.0
        self._frame_count = 0
        self._s_mm.fill(1e-8)
        self._s_rr.fill(1e-8)
        self._s_mr.fill(0.0)
        self._env_ring.fill(0.0)
        self._zcr_ring.fill(0.0)
        self._p_echo_ema = 0.0
        self._p_dt_ema = 0.0
        self._p_laugh_ema = 0.0
        self._last_f0_st = 0.0

    def _estimate_delay_gcc_phat(self) -> tuple[int, float]:
        """Causal GCC-PHAT delay estimator over the last 1024 samples."""
        n = 1024
        mic_seg = self._mic_ring[-n:]
        ref_seg = self._ref_ring[-n:]
        nfft = 2048
        M = np.fft.rfft(mic_seg, n=nfft)
        R = np.fft.rfft(ref_seg, n=nfft)
        cross = M * np.conj(R)
        denom = np.abs(cross) + 1e-8
        gcc = np.fft.irfft(cross / denom, n=nfft)
        # Positive causal lags: mic[t] correlates with ref[t - lag]
        valid = gcc[: self._max_delay + 1]
        best_lag = int(np.argmax(valid))
        peak = float(valid[best_lag])
        med = float(np.median(np.abs(valid))) + 1e-6
        conf = _clamp((peak / med - 3.0) / 15.0, 0.0, 1.0)
        return best_lag, conf

    def _estimate_f0_semitones(self, seg: np.ndarray, rms_db: float) -> float:
        """Fast causal autocorrelation F0 estimate in semitones relative to f0_ref_hz."""
        if rms_db < -42.0:
            return self._last_f0_st * 0.85
        x = seg - float(np.mean(seg))
        energy = float(np.dot(x, x))
        if energy < 1e-7:
            return self._last_f0_st * 0.85
        # Pitch lags for 80..360 Hz at 16 kHz: 44..200 samples
        nfft = 512
        X = np.fft.rfft(x, n=nfft)
        ac = np.fft.irfft(X * np.conj(X), n=nfft)
        min_lag = max(20, int(self._sr / 360.0))
        max_lag = min(len(x) - 1, int(self._sr / 80.0))
        if max_lag <= min_lag:
            return self._last_f0_st
        search = ac[min_lag:max_lag]
        idx = int(np.argmax(search))
        peak_val = float(search[idx]) / (energy + 1e-9)
        if peak_val < 0.30:
            return self._last_f0_st * 0.90
        lag = min_lag + idx
        f0 = float(self._sr) / float(lag)
        st = 12.0 * math.log2(max(f0, 50.0) / self._f0_ref_hz)
        self._last_f0_st = 0.65 * self._last_f0_st + 0.35 * _clamp(st, -12.0, 12.0)
        return self._last_f0_st

    def _estimate_laughter_prob(self) -> float:
        """Causal 3.5–7.5 Hz modulation-spectrum laughter detector over last 1.2 s."""
        env = self._env_ring
        peak_env = float(np.max(env[-80:]))
        mean_env = float(np.mean(env[-80:]))
        if peak_env < 0.025 or mean_env < 0.005:
            return 0.0

        # Normalize envelope and analyze rhythmic vocal-burst modulation spectrum
        e_zm = env - float(np.mean(env))
        spec = np.abs(np.fft.rfft(e_zm * np.hanning(self._env_len))) ** 2
        laugh_e = float(np.sum(spec[self._laugh_band]))
        total_e = float(np.sum(spec[self._speech_mod_band])) + 1e-9
        mod_ratio = laugh_e / total_e

        # Count distinct modulation peaks (laughter physically requires >= 3 syllables
        # with deep inter-syllable valleys inside the active vocal span, not trailing silence)
        recent = env[-80:]
        hi_thr = 0.45 * peak_env
        lo_thr = 0.18 * peak_env
        in_burst = False
        burst_starts: list[int] = []
        burst_ends: list[int] = []
        for idx, v in enumerate(recent):
            if not in_burst and v >= hi_thr:
                in_burst = True
                burst_starts.append(idx)
            elif in_burst and v <= lo_thr:
                in_burst = False
                burst_ends.append(idx)
        if in_burst:
            burst_ends.append(len(recent) - 1)
        bursts = len(burst_starts)
        if bursts < 3:
            return 0.0

        # Inter-burst valley depth strictly between first and last burst (excludes silence padding)
        span = recent[burst_starts[0] : burst_ends[-1] + 1]
        valley_frac = float(np.mean(span < lo_thr)) if span.size > 0 else 0.0
        if valley_frac < 0.22:
            return 0.0

        # Rhythmic vocal burst cadence in 3.5–7.5 Hz must dominate speech modulation
        if mod_ratio < 0.42:
            return 0.0

        # Contrast ratio + rhythmicity inside active span
        span_mean = float(np.mean(span)) + 1e-6
        crest = float(np.max(span)) / span_mean
        raw_score = (
            4.2 * (mod_ratio - 0.45)
            + 0.85 * (min(bursts, 6) - 2.6)
            + 2.2 * (valley_frac - 0.25)
            + 0.45 * (min(crest, 4.5) - 1.5)
        )
        return _sigmoid(raw_score)

    def step(self, mic_16k: np.ndarray, ref_playout_16k: np.ndarray) -> RAREGOutput:
        """Process one exact 10 ms (160-sample @ 16 kHz) causal mic + playout reference chunk."""
        t0 = time.perf_counter()
        mic = np.asarray(mic_16k, dtype=np.float32).reshape(-1)
        ref = np.asarray(ref_playout_16k, dtype=np.float32).reshape(-1)
        if mic.size != self._frame or ref.size != self._frame:
            raise ValueError(
                f"RA-REG expects exact {self._frame}-sample 10 ms chunks, "
                f"got mic={mic.size}, ref={ref.size}"
            )

        # Shift causal rings
        n = self._frame
        self._mic_ring[:-n] = self._mic_ring[n:]
        self._mic_ring[-n:] = mic
        self._ref_ring[:-n] = self._ref_ring[n:]
        self._ref_ring[-n:] = ref
        self._frame_count += 1

        mic_db = _rms_db(mic)
        ref_db = _rms_db(ref)
        ref_active = ref_db > -45.0

        # 1. Periodic causal GCC-PHAT delay update when reference is active
        if ref_active and (self._frame_count % 4 == 0 or self._delay_confidence < 0.25):
            lag, conf = self._estimate_delay_gcc_phat()
            if conf > 0.25:
                if self._delay_confidence < 0.25:
                    self._est_delay = lag
                else:
                    self._est_delay = int(round(0.75 * self._est_delay + 0.25 * lag))
                self._delay_confidence = max(conf, 0.85 * self._delay_confidence)

        # Extract delay-aligned reference segment for NLMS and coherence
        delay = _clamp(self._est_delay, 0, self._max_delay)
        end_idx = self._ring_len - int(delay)
        start_idx = end_idx - self._fft_n
        ref_delayed_win = (
            self._ref_ring[start_idx:end_idx]
            if start_idx >= 0
            else np.zeros(self._fft_n, dtype=np.float32)
        )
        mic_win = self._mic_ring[-self._fft_n :]

        # 2. Spectral magnitude-squared coherence & nonlinear envelope correlation
        if ref_active:
            M = np.fft.rfft(mic_win * self._hann)
            R = np.fft.rfft(ref_delayed_win * self._hann)
            alpha_s = 0.35
            self._s_mm = (1.0 - alpha_s) * self._s_mm + alpha_s * (M.real**2 + M.imag**2)
            self._s_rr = (1.0 - alpha_s) * self._s_rr + alpha_s * (R.real**2 + R.imag**2)
            self._s_mr = (1.0 - alpha_s) * self._s_mr + alpha_s * (M * np.conj(R))
            msc = (np.abs(self._s_mr) ** 2) / (self._s_mm * self._s_rr + 1e-10)
            coherence = float(np.mean(msc[self._vocal_mask]))

            # Nonlinear speaker distortion check: envelope correlation between |mic| and |ref_delayed|
            # survives harmonic saturation (tanh/clipping) that drops linear coherence!
            env_m = np.abs(mic_win) - float(np.mean(np.abs(mic_win)))
            env_r = np.abs(ref_delayed_win) - float(np.mean(np.abs(ref_delayed_win)))
            env_corr = float(
                np.dot(env_m, env_r)
                / (math.sqrt(float(np.dot(env_m, env_m)) * float(np.dot(env_r, env_r))) + 1e-9)
            )
            env_corr = _clamp(env_corr, 0.0, 1.0)
        else:
            coherence = 0.0
            env_corr = 0.0

        # 3. Delay-aligned NLMS linear echo subtraction (freeze adaptation on strong double-talk)
        residual = np.empty(n, dtype=np.float32)
        taps = self._nlms_taps
        # Offset so filter taps center slightly ahead of estimated delay
        pre_pad = min(16, int(delay))
        adapt_ok = ref_active and (self._p_dt_ema < 0.55)
        w = self._weights
        ref_end_base = self._ring_len - n - int(delay) + pre_pad
        for i in range(n):
            idx_hi = ref_end_base + i + 1
            idx_lo = idx_hi - taps
            if idx_lo >= 0 and idx_hi <= self._ring_len:
                x_vec = self._ref_ring[idx_lo:idx_hi][::-1]
            else:
                x_vec = np.zeros(taps, dtype=np.float32)
            y_hat = float(np.dot(w, x_vec))
            err = float(mic[i]) - y_hat
            residual[i] = err
            if adapt_ok:
                norm = float(np.dot(x_vec, x_vec)) + 1e-4
                w += (self._nlms_mu / norm) * err * x_vec

        self._res_ring[:-n] = self._res_ring[n:]
        self._res_ring[-n:] = residual

        res_db = _rms_db(residual)
        erle_db = mic_db - res_db  # high when linear echo was cleanly cancelled

        # Track ambient noise floor during quiet non-reference periods
        if not ref_active and mic_db < self._noise_floor_db + 8.0:
            self._noise_floor_db = 0.96 * self._noise_floor_db + 0.04 * mic_db

        # 4. Compute p_echo and p_dt (double-talk probability)
        if not ref_active:
            p_echo = 0.0
            snr_db = mic_db - self._noise_floor_db
            p_dt = _sigmoid(0.32 * (snr_db - 10.0)) if mic_db > -44.0 else 0.0
            u_clean = mic.copy()
        else:
            # Combined echo indicator: high linear coherence, high nonlinear envelope corr,
            # or strong linear ERLE cancellation with quiet residual.
            echo_score = (
                4.2 * (coherence - 0.36)
                + 3.2 * (env_corr - 0.52)
                + 0.20 * (erle_db - 4.0)
                - 0.14 * max(0.0, res_db - (ref_db - 10.0))
            )
            p_echo = _sigmoid(echo_score)

            # Double-talk: residual carries strong vocal energy ABOVE expected nonlinear bleed
            # and coherence/envelope correlation drop below pure-echo regime.
            res_excess_db = res_db - max(self._noise_floor_db + 10.0, ref_db - 14.0)
            dt_score = (
                0.28 * res_excess_db
                + 3.8 * (0.55 - coherence)
                + 2.4 * (0.68 - env_corr)
                - 1.8 * max(0.0, p_echo - 0.65)
            )
            p_dt = _sigmoid(dt_score) if res_db > -42.0 else 0.0

            # Spectral/gain residual echo suppression gate when pure echo dominates
            gate_gain = 1.0 - 0.92 * p_echo * (1.0 - p_dt)
            u_clean = (residual * float(gate_gain)).astype(np.float32)

        self._p_echo_ema = 0.55 * self._p_echo_ema + 0.45 * p_echo
        self._p_dt_ema = 0.55 * self._p_dt_ema + 0.45 * p_dt

        # 5. Update 100 Hz clean envelope & causal laughter / inhale cues
        clean_rms = float(np.sqrt(np.mean(u_clean * u_clean) + 1e-12))
        clean_db = 20.0 * math.log10(max(clean_rms, 1e-6))
        zcr = float(np.mean(u_clean[:-1] * u_clean[1:] < 0.0))
        self._env_ring[:-1] = self._env_ring[1:]
        self._env_ring[-1] = clean_rms
        self._zcr_ring[:-1] = self._zcr_ring[1:]
        self._zcr_ring[-1] = zcr

        p_laugh_inst = self._estimate_laughter_prob()
        self._p_laugh_ema = 0.70 * self._p_laugh_ema + 0.30 * p_laugh_inst

        # Gentle inhale cue: quiet broadband breath noise (-44..-28 dBFS, high ZCR > 0.25)
        p_inhale = (
            _clamp((zcr - 0.22) / 0.25, 0.0, 1.0)
            if (-45.0 <= clean_db <= -26.0 and self._p_echo_ema < 0.40)
            else 0.0
        )
        f0_st = self._estimate_f0_semitones(self._res_ring[-320:] if ref_active else self._mic_ring[-320:], clean_db)

        service_ms = (time.perf_counter() - t0) * 1000.0
        return RAREGOutput(
            u_clean=u_clean,
            p_echo=float(self._p_echo_ema),
            p_dt=float(self._p_dt_ema),
            u_rms_db=float(clean_db),
            u_f0_st=float(f0_st),
            p_laugh=float(self._p_laugh_ema),
            p_inhale=float(p_inhale),
            est_delay_samples=int(self._est_delay),
            coherence=float(coherence),
            service_ms=float(service_ms),
        )

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "est_delay": self._est_delay,
            "delay_confidence": self._delay_confidence,
            "noise_floor_db": self._noise_floor_db,
            "p_echo_ema": self._p_echo_ema,
            "p_dt_ema": self._p_dt_ema,
            "p_laugh_ema": self._p_laugh_ema,
            "frame_count": self._frame_count,
        }
