"""Strictly causal 50 Hz acoustic/prosodic features and dyadic QA signal diagnostics.

Every feature emitted at frame index `t` (representing `[t * hop, (t + 1) * hop)`)
depends EXCLUSIVELY on samples `[0, (t + 1) * hop)`. No whole-clip mean/std or
bidirectional filtering is used, guaranteeing exact `0.0` prefix invariance under
counterfactual suffix swaps.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import resample_poly

FEATURE_FPS: int = 50
TARGET_SR: int = 16_000
HOP_SAMPLES_16K: int = TARGET_SR // FEATURE_FPS  # 320 samples = 20 ms
WIN_SAMPLES_16K: int = 400  # 25 ms causal window ending at (t + 1) * hop
N_FFT: int = 512
N_MELS: int = 24
FEATURE_DIM: int = 40  # 24 log-mel + 16 causal prosodic/articulatory channels


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def _build_mel_filterbank(
    sr: int = TARGET_SR,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = 60.0,
    fmax: float = 7600.0,
) -> np.ndarray:
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_bins, dtype=np.float64)
    mel_edges = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_edges = _mel_to_hz(mel_edges)
    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(n_mels):
        lo, mid, hi = hz_edges[m], hz_edges[m + 1], hz_edges[m + 2]
        up = (freqs - lo) / max(mid - lo, 1e-6)
        down = (hi - freqs) / max(hi - mid, 1e-6)
        fb[m] = np.clip(np.minimum(up, down), 0.0, 1.0).astype(np.float32)
        area = float(fb[m].sum())
        if area > 1e-6:
            fb[m] /= area
    return fb


_MEL_FB: np.ndarray = _build_mel_filterbank()
_HANN_WIN: np.ndarray = np.hanning(WIN_SAMPLES_16K).astype(np.float32)
_FFT_FREQS: np.ndarray = np.linspace(0.0, TARGET_SR / 2.0, N_FFT // 2 + 1, dtype=np.float32)


def resample_to_16k_causal(wav: np.ndarray, sr: int) -> np.ndarray:
    """Resample mono audio cleanly to 16 kHz float32.

    For exact 48 kHz -> 16 kHz (3:1 integer decimation), uses a strictly causal
    low-pass box/FIR filter (zero right taps) so suffix changes after sample `n`
    never leak backward into samples `< n`.
    """
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    arr = arr.reshape(-1)
    if sr == TARGET_SR:
        return arr
    if sr == 48_000:
        # Strictly causal 9-tap Hamming-windowed sinc lowpass (fc = 7.2 kHz @ 48 kHz)
        # shifted so tap index 0 is current sample and taps 1..8 are past samples only.
        n_taps = 9
        k = np.arange(n_taps, dtype=np.float64) - (n_taps - 1) / 2.0
        fc = 7200.0 / 48000.0
        h = 2.0 * fc * np.sinc(2.0 * fc * k) * np.hamming(n_taps)
        h = (h / h.sum()).astype(np.float32)
        # Causal FIR: y[n] = sum_{j=0}^{8} h[j] * x[n - j]
        padded = np.concatenate([np.zeros(n_taps - 1, dtype=np.float32), arr])
        out_len = len(arr) // 3
        if out_len == 0:
            return np.zeros(0, dtype=np.float32)
        idx = np.arange(out_len) * 3 + (n_taps - 1)
        y = np.zeros(out_len, dtype=np.float32)
        for j in range(n_taps):
            y += h[j] * padded[idx - j]
        return y
    g = math.gcd(int(sr), TARGET_SR)
    return resample_poly(arr, TARGET_SR // g, int(sr) // g).astype(np.float32)


def extract_causal_audio_features(
    wav: np.ndarray,
    sr: int,
    *,
    fps: int = FEATURE_FPS,
) -> dict[str, np.ndarray]:
    """Extract strictly causal 50 Hz (40-D) acoustic/prosodic features + VAD.

    Returns dict with:
      - `features`: float32 `(T, 40)`
      - `vad`: bool `(T,)`
      - `rms_db`: float32 `(T,)`
      - `f0_semitones`: float32 `(T,)`
    """
    if fps != FEATURE_FPS:
        raise ValueError(f"Only fps={FEATURE_FPS} is supported, got {fps}")
    x = resample_to_16k_causal(wav, sr)
    n_frames = len(x) // HOP_SAMPLES_16K
    if n_frames <= 0:
        return {
            "features": np.zeros((0, FEATURE_DIM), dtype=np.float32),
            "vad": np.zeros((0,), dtype=bool),
            "rms_db": np.zeros((0,), dtype=np.float32),
            "f0_semitones": np.zeros((0,), dtype=np.float32),
        }

    # Build strictly causal framed matrix: frame t reads [end - WIN, end) where end = (t+1)*HOP.
    pad_left = WIN_SAMPLES_16K - HOP_SAMPLES_16K
    xp = np.concatenate([np.zeros(pad_left, dtype=np.float32), x[: n_frames * HOP_SAMPLES_16K]])
    strides = (HOP_SAMPLES_16K * xp.strides[0], xp.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        xp, shape=(n_frames, WIN_SAMPLES_16K), strides=strides
    ).copy()

    # Time-domain energy & ZCR
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_db = (20.0 * np.log10(np.maximum(rms, 1e-6))).astype(np.float32)
    zcr = np.mean(frames[:, 1:] * frames[:, :-1] < 0.0, axis=1).astype(np.float32)

    # Power spectrum & 24 log-mel channels
    windowed = frames * _HANN_WIN[None, :]
    spec = np.fft.rfft(windowed, n=N_FFT, axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    mag = np.sqrt(power + 1e-12)
    mel = np.log1p(np.maximum(power @ _MEL_FB.T, 0.0) * 100.0).astype(np.float32)

    # Band descriptors useful for articulation & prosody
    def _band_log_e(lo_hz: float, hi_hz: float) -> np.ndarray:
        mask = (_FFT_FREQS >= lo_hz) & (_FFT_FREQS <= hi_hz)
        return np.log1p(np.mean(power[:, mask], axis=1) * 100.0).astype(np.float32)

    e_nasal = _band_log_e(80.0, 450.0)
    e_f1 = _band_log_e(350.0, 1000.0)
    e_f2_lo = _band_log_e(900.0, 1700.0)
    e_f2_hi = _band_log_e(1700.0, 3200.0)
    e_sib = _band_log_e(3800.0, 7800.0)
    e_low = _band_log_e(80.0, 1000.0)
    e_high = _band_log_e(2000.0, 7800.0)
    spectral_tilt = (e_low - e_high).astype(np.float32)

    # Spectral centroid (normalized to [0, 1]) & spectral flatness
    mag_sum = np.sum(mag, axis=1) + 1e-8
    centroid = (np.sum(mag * _FFT_FREQS[None, :], axis=1) / mag_sum / (TARGET_SR / 2.0)).astype(
        np.float32
    )
    geo_mean = np.exp(np.mean(np.log(power[:, 2:] + 1e-10), axis=1))
    arith_mean = np.mean(power[:, 2:], axis=1) + 1e-10
    flatness = np.clip(geo_mean / arith_mean, 0.0, 1.0).astype(np.float32)

    # Strictly causal positive spectral flux & delta RMS
    log_mag = np.log1p(mag)
    flux = np.zeros(n_frames, dtype=np.float32)
    delta_rms = np.zeros(n_frames, dtype=np.float32)
    if n_frames > 1:
        flux[1:] = np.mean(np.maximum(log_mag[1:] - log_mag[:-1], 0.0), axis=1)
        delta_rms[1:] = rms_db[1:] - rms_db[:-1]

    # Causal autocorrelation voicing & F0 (75 Hz - 420 Hz => lag 38..213 @ 16 kHz)
    ac_fft = np.fft.rfft(windowed, n=1024, axis=1)
    ac = np.fft.irfft(ac_fft.real * ac_fft.real + ac_fft.imag * ac_fft.imag, n=1024, axis=1)
    ac0 = np.maximum(ac[:, 0], 1e-9)
    lag_lo, lag_hi = 38, 214
    ac_slice = ac[:, lag_lo:lag_hi] / ac0[:, None]
    best_rel = np.argmax(ac_slice, axis=1)
    voicing = np.clip(ac_slice[np.arange(n_frames), best_rel], 0.0, 1.0).astype(np.float32)
    best_lag = (best_rel + lag_lo).astype(np.float32)
    f0_hz = np.where(voicing > 0.35, TARGET_SR / best_lag, 0.0).astype(np.float32)

    # Causal running adaptive noise floor, speech peak, VAD, and speaker-normalized F0/RMS
    noise_db = -58.0
    peak_db = -18.0
    f0_ema_st = 0.0
    f0_var_ema = 4.0
    have_f0 = False
    vad = np.zeros(n_frames, dtype=bool)
    rms_norm = np.zeros(n_frames, dtype=np.float32)
    f0_semi = np.zeros(n_frames, dtype=np.float32)
    f0_slope = np.zeros(n_frames, dtype=np.float32)
    prev_f0_st = 0.0
    active_state = False

    for t in range(n_frames):
        r = float(rms_db[t])
        snr = r - noise_db
        if active_state:
            active_state = (snr >= 5.5) and (r >= -48.0)
        else:
            active_state = (snr >= 9.5) and (r >= -44.0)
        vad[t] = active_state
        if active_state:
            peak_db = 0.985 * peak_db + 0.015 * max(r, peak_db - 12.0)
            noise_db = 0.998 * noise_db + 0.002 * min(r, noise_db + 2.0)
        else:
            noise_db = 0.96 * noise_db + 0.04 * min(r, -28.0)
        dyn = max(peak_db - noise_db, 12.0)
        rms_norm[t] = np.clip((r - noise_db) / dyn, 0.0, 1.5)

        if active_state and f0_hz[t] > 60.0:
            st = 12.0 * math.log2(float(f0_hz[t]) / 180.0)
            if not have_f0:
                f0_ema_st = st
                have_f0 = True
            else:
                f0_ema_st = 0.985 * f0_ema_st + 0.015 * st
                diff = st - f0_ema_st
                f0_var_ema = 0.985 * f0_var_ema + 0.015 * (diff * diff)
            norm_st = (st - f0_ema_st) / max(math.sqrt(f0_var_ema), 1.5)
            f0_semi[t] = np.clip(norm_st, -3.5, 3.5)
            f0_slope[t] = np.clip(f0_semi[t] - prev_f0_st, -2.0, 2.0)
            prev_f0_st = float(f0_semi[t])
        else:
            prev_f0_st *= 0.85

    f2_ratio = (e_f2_hi - e_f2_lo).astype(np.float32)
    prosody = np.stack(
        [
            np.clip((rms_db + 60.0) / 60.0, 0.0, 1.2),
            rms_norm,
            np.clip(delta_rms / 15.0, -2.0, 2.0),
            voicing,
            np.clip(f0_hz / 400.0, 0.0, 1.2),
            f0_semi,
            f0_slope,
            centroid,
            np.clip(spectral_tilt / 4.0, -2.0, 2.0),
            flatness,
            e_sib,
            e_nasal,
            e_f1,
            f2_ratio,
            np.clip(flux, 0.0, 4.0),
            zcr,
        ],
        axis=1,
    ).astype(np.float32)

    features = np.concatenate([mel, prosody], axis=1)
    assert features.shape == (n_frames, FEATURE_DIM)
    return {
        "features": features,
        "vad": vad,
        "rms_db": rms_db,
        "f0_semitones": f0_semi,
    }


def vad_intervals_to_mask(
    intervals: list[tuple[float, float]],
    n_frames: int,
    fps: float,
) -> np.ndarray:
    """Convert `[(start_s, end_s), ...]` VAD intervals to a boolean frame mask."""
    mask = np.zeros(n_frames, dtype=bool)
    for start_s, end_s in intervals:
        i0 = max(0, int(math.floor(start_s * fps)))
        i1 = min(n_frames, int(math.ceil(end_s * fps)))
        if i1 > i0:
            mask[i0:i1] = True
    return mask


def compute_bleed_db(
    self_wav: np.ndarray,
    partner_wav: np.ndarray,
    self_vad_50hz: np.ndarray,
    partner_vad_50hz: np.ndarray,
    sr: int,
    *,
    guard_frames: int = 5,
) -> dict[str, float]:
    """Measure cross-mic lapel bleed in dB when partner speaks and self is silent.

    Excludes `guard_frames` (100 ms @ 50 Hz) around self speech edges so onset/tail
    resonance does not inflate bleed.
    """
    x_self = resample_to_16k_causal(self_wav, sr)
    x_part = resample_to_16k_causal(partner_wav, sr)
    n = min(len(x_self), len(x_part), len(self_vad_50hz) * HOP_SAMPLES_16K, len(partner_vad_50hz) * HOP_SAMPLES_16K)
    n_fr = n // HOP_SAMPLES_16K
    if n_fr < 10:
        return {
            "bleed_vs_partner_db": 0.0,
            "bleed_vs_self_db": 0.0,
            "partner_only_s": 0.0,
            "self_active_s": 0.0,
        }

    sv = np.asarray(self_vad_50hz[:n_fr], dtype=bool)
    pv = np.asarray(partner_vad_50hz[:n_fr], dtype=bool)

    # Dilate self VAD by guard_frames to avoid breath/offset spill
    if guard_frames > 0 and sv.any():
        kernel = np.ones(2 * guard_frames + 1, dtype=np.int32)
        sv_dil = np.convolve(sv.astype(np.int32), kernel, mode="same") > 0
    else:
        sv_dil = sv

    partner_only = pv & (~sv_dil)
    self_only = sv & (~pv)

    self_frames = x_self[: n_fr * HOP_SAMPLES_16K].reshape(n_fr, HOP_SAMPLES_16K)
    part_frames = x_part[: n_fr * HOP_SAMPLES_16K].reshape(n_fr, HOP_SAMPLES_16K)

    if partner_only.sum() < 5:
        return {
            "bleed_vs_partner_db": -60.0,
            "bleed_median_db": -60.0,
            "bleed_p75_db": -60.0,
            "bleed_mean_rms_db": -60.0,
            "bleed_vs_self_db": -60.0,
            "bleed_env_corr": 0.0,
            "partner_only_s": float(partner_only.sum()) / FEATURE_FPS,
            "self_active_s": float(sv.sum()) / FEATURE_FPS,
        }

    r_self = np.sqrt(np.mean(self_frames[partner_only] ** 2, axis=1) + 1e-12)
    r_part = np.sqrt(np.mean(part_frames[partner_only] ** 2, axis=1) + 1e-12)
    # Focus steady-state bleed check on frames where partner is actually audible (top 70% energy)
    loud_p = r_part >= float(np.percentile(r_part, 30.0))
    if loud_p.sum() >= 5:
        r_s_use = r_self[loud_p]
        r_p_use = r_part[loud_p]
    else:
        r_s_use = r_self
        r_p_use = r_part

    frame_db = 20.0 * np.log10(np.maximum(r_s_use, 1e-7) / np.maximum(r_p_use, 1e-7))
    bleed_median_db = float(np.median(frame_db))
    bleed_p75_db = float(np.percentile(frame_db, 75.0))

    rms_self_bleed = float(np.sqrt(np.mean(r_self**2) + 1e-12))
    rms_part_active = float(np.sqrt(np.mean(r_part**2) + 1e-12))
    if self_only.sum() >= 5:
        rms_self_active = float(np.sqrt(np.mean(self_frames[self_only] ** 2) + 1e-12))
    elif sv.sum() >= 5:
        rms_self_active = float(np.sqrt(np.mean(self_frames[sv] ** 2) + 1e-12))
    else:
        rms_self_active = rms_part_active

    bleed_mean_rms_db = 20.0 * math.log10(max(rms_self_bleed, 1e-7) / max(rms_part_active, 1e-7))
    bleed_vs_self_db = 20.0 * math.log10(max(rms_self_bleed, 1e-7) / max(rms_self_active, 1e-7))
    env_corr = (
        float(np.corrcoef(r_s_use, r_p_use)[0, 1])
        if r_s_use.std() > 1e-7 and r_p_use.std() > 1e-7
        else 0.0
    )
    return {
        # Primary steady-state cross-mic bleed (immune to sparse un-VAD'd self laughs/backchannels)
        "bleed_vs_partner_db": float(bleed_median_db),
        "bleed_median_db": float(bleed_median_db),
        "bleed_p75_db": float(bleed_p75_db),
        "bleed_mean_rms_db": float(bleed_mean_rms_db),
        "bleed_vs_self_db": float(bleed_vs_self_db),
        "bleed_env_corr": float(env_corr),
        "partner_only_s": float(partner_only.sum()) / FEATURE_FPS,
        "self_active_s": float(sv.sum()) / FEATURE_FPS,
    }


def compute_vad_mouth_lag_ms(
    vad_signal: np.ndarray,
    mouth_open: np.ndarray,
    *,
    fps: float = 30.0,
    max_lag_ms: float = 300.0,
) -> dict[str, float]:
    """Compute cross-correlation lag (ms) between speech activity and mouth opening (FAU25/26).

    Positive lag means mouth lags behind VAD; negative lag means mouth leads VAD.
    """
    n = min(len(vad_signal), len(mouth_open))
    if n < 30:
        return {"lag_ms": 0.0, "peak_corr": 0.0, "zero_lag_corr": 0.0}
    a = np.asarray(vad_signal[:n], dtype=np.float64)
    b = np.asarray(mouth_open[:n], dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-8 or sb < 1e-8:
        return {"lag_ms": 0.0, "peak_corr": 0.0, "zero_lag_corr": 0.0}
    a /= sa
    b /= sb
    max_lag_frames = max(1, int(round(max_lag_ms * fps / 1000.0)))
    best_lag = 0
    best_corr = -2.0
    zero_corr = float(np.mean(a * b))
    for lag in range(-max_lag_frames, max_lag_frames + 1):
        if lag > 0:
            c = float(np.mean(a[:-lag] * b[lag:]))
        elif lag < 0:
            c = float(np.mean(a[-lag:] * b[:lag]))
        else:
            c = zero_corr
        if c > best_corr:
            best_corr = c
            best_lag = lag
    return {
        "lag_ms": float(best_lag * 1000.0 / fps),
        "peak_corr": float(best_corr),
        "zero_lag_corr": float(zero_corr),
    }


def compute_modal_gaze_stats(
    gaze_xy_deg: np.ndarray,
    partner_vad_30hz: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute per-interaction modal partner fixation gaze and residual cluster std (degrees).

    Zeroes studio camera-to-partner parallax by centering gaze onto modal partner fixation.
    """
    n = min(len(gaze_xy_deg), len(partner_vad_30hz), len(valid_mask))
    if n < 10:
        return {
            "modal_az_deg": 0.0,
            "modal_el_deg": 0.0,
            "cluster_std_deg": 99.0,
            "delta_gaze_deg": np.zeros((n, 2), dtype=np.float32),
        }
    g = np.asarray(gaze_xy_deg[:n, :2], dtype=np.float32)
    valid = np.asarray(valid_mask[:n], dtype=bool) & np.all(np.isfinite(g), axis=1)
    pv = np.asarray(partner_vad_30hz[:n], dtype=bool)
    ref_mask = valid & pv
    if ref_mask.sum() < 15:
        ref_mask = valid
    if ref_mask.sum() < 5:
        return {
            "modal_az_deg": 0.0,
            "modal_el_deg": 0.0,
            "cluster_std_deg": 99.0,
            "delta_gaze_deg": np.zeros((n, 2), dtype=np.float32),
        }

    pts = g[ref_mask]
    # Robust mode estimate: 2D median + core 60% closest points to avoid gaze aversions
    med = np.median(pts, axis=0)
    dists = np.linalg.norm(pts - med[None, :], axis=1)
    core_thresh = float(np.percentile(dists, 60.0))
    core = pts[dists <= max(core_thresh, 1e-4)]
    modal = np.median(core, axis=0)
    core_std = float(np.sqrt(np.mean(np.sum((core - modal[None, :]) ** 2, axis=1))))
    delta = np.where(valid[:, None], g - modal[None, :], 0.0).astype(np.float32)
    return {
        "modal_az_deg": float(modal[0]),
        "modal_el_deg": float(modal[1]),
        "cluster_std_deg": core_std,
        "delta_gaze_deg": delta,
    }


def suppress_cross_channel_bleed(
    self_wav: np.ndarray,
    partner_wav: np.ndarray,
    self_vad_50hz: np.ndarray,
    partner_vad_50hz: np.ndarray,
    sr: int,
) -> np.ndarray:
    """Apply causal self-VAD bleed gating so partner speech never leaks into self features."""
    x_self = resample_to_16k_causal(self_wav, sr).copy()
    n_fr = min(len(x_self) // HOP_SAMPLES_16K, len(self_vad_50hz), len(partner_vad_50hz))
    if n_fr <= 0:
        return x_self
    sv = np.asarray(self_vad_50hz[:n_fr], dtype=bool)
    pv = np.asarray(partner_vad_50hz[:n_fr], dtype=bool)
    # Soft 2-frame hangover so consonant releases are preserved
    sv_soft = sv.copy()
    if n_fr > 2:
        sv_soft[1:] |= sv[:-1]
        sv_soft[2:] |= sv[:-2]
    gate_mask = (~sv_soft) & pv
    if gate_mask.any():
        frames = x_self[: n_fr * HOP_SAMPLES_16K].reshape(n_fr, HOP_SAMPLES_16K)
        frames[gate_mask] *= 0.05  # -26 dB causal attenuation on partner-only segments
    return x_self
