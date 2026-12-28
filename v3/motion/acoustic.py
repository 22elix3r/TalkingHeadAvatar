"""48 kHz integer-sample audio I/O, exact timeline padding, and 10 ms acoustic analysis.

Matches V3_ONE_AVATAR_PLAN.md §1.4 & §3.1:
- Master presentation sample rate: 48,000 Hz (integer sample ranges [first_sample, end_sample)).
- Acoustic analysis grid: 25 ms windows (1,200 samples) stepped every 10 ms (480 samples).
- Video frame grid: 30 fps (1,600 samples/frame).
- Mux-aligned grid: lcm(1600, 1024) = 25,600 samples so both 30 fps video frames and
  1,024-sample AAC payload frames terminate on an exact shared boundary without
  resampling or trimming speech PCM.
"""

from __future__ import annotations

import hashlib
import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from v3.portrait.contracts import SAMPLE_RATE_HZ, SAMPLES_PER_FRAME

HOP_SAMPLES_10MS = 480  # 10 ms @ 48 kHz
WINDOW_SAMPLES_25MS = 1200  # 25 ms @ 48 kHz
AAC_FRAME_SAMPLES = 1024  # standard AAC-LC frame size
MUX_GRID_SAMPLES = math.lcm(SAMPLES_PER_FRAME, AAC_FRAME_SAMPLES)  # 25,600 samples (16 video frames)


@dataclass(frozen=True)
class WavMetadata:
    """Immutable metadata for a verified 48 kHz mono PCM_16 WAV file."""

    path: str
    sample_rate_hz: int
    channels: int
    sample_width_bytes: int
    num_samples: int
    duration_s: float
    sha256: str


@dataclass(frozen=True)
class PaddedTimelineAudio:
    """Source speech PCM embedded untouched on a 48 kHz integer master timeline."""

    pcm: np.ndarray  # float32 mono in [-1, 1], exact length == total_samples
    sample_rate_hz: int
    total_samples: int
    total_frames: int
    lead_in_samples: int
    speech_first_sample: int
    speech_end_sample: int
    tail_pad_samples: int
    source_meta: WavMetadata

    @property
    def duration_s(self) -> float:
        return self.total_samples / float(self.sample_rate_hz)


@dataclass(frozen=True)
class AcousticTrack:
    """Measured 10 ms acoustic features extracted directly from 48 kHz PCM."""

    sample_rate_hz: int
    hop_samples: int
    window_samples: int
    num_frames: int
    # Exact half-open sample interval [first_sample, end_sample) for each 10 ms step
    first_samples: np.ndarray  # int64 (T,)
    end_samples: np.ndarray    # int64 (T,)
    center_times_s: np.ndarray  # float64 (T,)
    rms_db: np.ndarray          # float32 (T,)
    zcr: np.ndarray             # float32 (T,)
    low_band_ratio: np.ndarray  # float32 (T,) 80-400 Hz (voice bar / nasal murmur)
    f1_band_ratio: np.ndarray   # float32 (T,) 300-900 Hz (vowel F1)
    f2_band_ratio: np.ndarray   # float32 (T,) 900-2800 Hz (vowel F2)
    fric_band_ratio: np.ndarray  # float32 (T,) 3000-10000 Hz (fricative / aspiration)
    voicing_score: np.ndarray   # float32 (T,) [0, 1]
    voiced_prominence: np.ndarray  # float32 (T,) [0, 1] smooth syllabic vowel energy
    log_mel_24: np.ndarray      # float32 (T, 24) normalized 24-band log-mel features for R3

    def slice_by_sample_interval(self, start_sample: int, end_sample: int) -> np.ndarray:
        """Return indices of 10 ms frames whose center falls in [start_sample, end_sample)."""
        centers = 0.5 * (self.first_samples + self.end_samples)
        return np.where((centers >= start_sample) & (centers < end_sample))[0]


def load_wav_48k_mono(path: Path) -> tuple[np.ndarray, WavMetadata]:
    """Load a mono 16-bit 48 kHz WAV file strictly without hidden resampling."""
    if not path.is_file():
        raise FileNotFoundError(f"Audio WAV file not found: {path}")
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    with wave.open(str(path), "rb") as wf:
        sr = int(wf.getframerate())
        ch = int(wf.getnchannels())
        sw = int(wf.getsampwidth())
        n = int(wf.getnframes())
        frames = wf.readframes(n)
    if sr != SAMPLE_RATE_HZ:
        raise ValueError(f"Expected {SAMPLE_RATE_HZ} Hz WAV, got {sr} Hz at {path}")
    if ch != 1:
        raise ValueError(f"Expected mono WAV (1 channel), got {ch} channels at {path}")
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got {sw} at {path}")
    if n <= 0:
        raise ValueError(f"Empty WAV file at {path}")

    pcm_i16 = np.frombuffer(frames, dtype="<i2")
    pcm = (pcm_i16.astype(np.float32) / 32768.0).copy()
    meta = WavMetadata(
        path=str(path),
        sample_rate_hz=sr,
        channels=ch,
        sample_width_bytes=sw,
        num_samples=n,
        duration_s=n / float(sr),
        sha256=digest,
    )
    return pcm, meta


def write_wav_48k_mono(path: Path, pcm: np.ndarray, sample_rate_hz: int = SAMPLE_RATE_HZ) -> WavMetadata:
    """Write mono float32 PCM [-1, 1] to exact 48 kHz 16-bit WAV and return verified metadata."""
    if sample_rate_hz != SAMPLE_RATE_HZ:
        raise ValueError(f"Expected {SAMPLE_RATE_HZ} Hz output rate, got {sample_rate_hz}")
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    # Preserve exact int16 roundtrip for values loaded via / 32768.0
    pcm_i16 = np.clip(np.rint(arr * 32768.0), -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate_hz)
        wf.writeframes(pcm_i16.tobytes())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return WavMetadata(
        path=str(path),
        sample_rate_hz=sample_rate_hz,
        channels=1,
        sample_width_bytes=2,
        num_samples=int(len(arr)),
        duration_s=len(arr) / float(sample_rate_hz),
        sha256=digest,
    )


def pad_pcm_to_timeline_grid(
    pcm: np.ndarray,
    source_meta: WavMetadata,
    *,
    lead_in_frames: int = 36,
    min_tail_frames: int = 45,
    align_to_mux_grid: bool = True,
) -> PaddedTimelineAudio:
    """Place untouched 48 kHz source PCM onto an exact frame-aligned 48 kHz master timeline.

    - `lead_in_frames` is converted to `lead_in_frames * 1600` leading digital-silence samples.
    - Trailing digital silence is at least `min_tail_frames * 1600` samples and rounded up
      to a multiple of `MUX_GRID_SAMPLES` (25,600 = lcm(1600, 1024)) when `align_to_mux_grid`
      is enabled, so 30 fps video frames and 1,024-sample AAC frames end cleanly together.
    - Source speech samples are copied bit-identically with zero resampling or gain alteration.
    """
    if lead_in_frames < 0 or min_tail_frames < 0:
        raise ValueError("lead_in_frames and min_tail_frames must be >= 0")
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if len(arr) != source_meta.num_samples:
        raise ValueError(
            f"PCM length {len(arr)} != source_meta.num_samples {source_meta.num_samples}"
        )

    lead_in_samples = int(lead_in_frames) * SAMPLES_PER_FRAME
    min_total = lead_in_samples + len(arr) + int(min_tail_frames) * SAMPLES_PER_FRAME
    quantum = MUX_GRID_SAMPLES if align_to_mux_grid else SAMPLES_PER_FRAME
    total_samples = int(math.ceil(min_total / float(quantum)) * quantum)
    total_frames = total_samples // SAMPLES_PER_FRAME
    speech_first = lead_in_samples
    speech_end = lead_in_samples + len(arr)
    tail_pad = total_samples - speech_end

    out = np.zeros(total_samples, dtype=np.float32)
    out[speech_first:speech_end] = arr

    return PaddedTimelineAudio(
        pcm=out,
        sample_rate_hz=SAMPLE_RATE_HZ,
        total_samples=total_samples,
        total_frames=total_frames,
        lead_in_samples=lead_in_samples,
        speech_first_sample=speech_first,
        speech_end_sample=speech_end,
        tail_pad_samples=tail_pad,
        source_meta=source_meta,
    )


def _build_mel_filterbank(
    n_fft: int,
    sample_rate_hz: int,
    n_mels: int = 24,
    fmin: float = 80.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Deterministic triangular mel filterbank without external audio dependencies."""

    def hz_to_mel(hz: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(np.array([fmin]))[0], hz_to_mel(np.array([fmax]))[0], n_mels + 2)
    hz_pts = mel_to_hz(mels)
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate_hz))
    fb = np.zeros((n_mels, len(fft_freqs)), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - f_left) / max(1e-6, f_center - f_left)
        down = (f_right - fft_freqs) / max(1e-6, f_right - f_center)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
        area = float(fb[m].sum())
        if area > 1e-8:
            fb[m] /= area
    return fb


def extract_acoustic_track(
    pcm: np.ndarray,
    *,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    hop_samples: int = HOP_SAMPLES_10MS,
    window_samples: int = WINDOW_SAMPLES_25MS,
) -> AcousticTrack:
    """Extract 10 ms acoustic features using 25 ms Hann windows over 48 kHz PCM."""
    if sample_rate_hz != SAMPLE_RATE_HZ:
        raise ValueError(f"Expected {SAMPLE_RATE_HZ} Hz PCM, got {sample_rate_hz} Hz")
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    n = len(arr)
    if n == 0:
        raise ValueError("Cannot extract acoustic track from empty PCM")

    num_frames = int(math.ceil(n / float(hop_samples)))
    half_win = window_samples // 2
    padded = np.pad(arr, (half_win, window_samples), mode="constant")
    hann = np.hanning(window_samples).astype(np.float32)
    n_fft = 2048
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate_hz))
    mel_fb = _build_mel_filterbank(n_fft, sample_rate_hz, n_mels=24)

    mask_low = (freqs >= 80.0) & (freqs < 400.0)
    mask_f1 = (freqs >= 300.0) & (freqs < 900.0)
    mask_f2 = (freqs >= 900.0) & (freqs < 2800.0)
    mask_fric = (freqs >= 3000.0) & (freqs < 10000.0)

    first_samples = np.arange(num_frames, dtype=np.int64) * hop_samples
    end_samples = np.minimum(n, first_samples + hop_samples)
    center_times_s = (first_samples + 0.5 * hop_samples) / float(sample_rate_hz)

    rms_db = np.zeros(num_frames, dtype=np.float32)
    zcr = np.zeros(num_frames, dtype=np.float32)
    low_ratio = np.zeros(num_frames, dtype=np.float32)
    f1_ratio = np.zeros(num_frames, dtype=np.float32)
    f2_ratio = np.zeros(num_frames, dtype=np.float32)
    fric_ratio = np.zeros(num_frames, dtype=np.float32)
    voicing = np.zeros(num_frames, dtype=np.float32)
    log_mel = np.zeros((num_frames, 24), dtype=np.float32)

    # Pitch lag bounds for voicing autocorrelation: 70 Hz to 350 Hz at 48 kHz
    lag_min = int(sample_rate_hz // 350)
    lag_max = int(sample_rate_hz // 70)

    for idx in range(num_frames):
        center = int(first_samples[idx]) + hop_samples // 2
        start = center  # because padded has `half_win` zeros prepended
        seg = padded[start : start + window_samples]
        energy = float(np.mean(seg * seg))
        rms = math.sqrt(energy + 1e-12)
        db = 20.0 * math.log10(rms + 1e-7)
        rms_db[idx] = db
        if len(seg) > 1:
            zcr[idx] = float(np.mean(seg[:-1] * seg[1:] < 0.0))

        spec = np.abs(np.fft.rfft(seg * hann, n=n_fft)) ** 2
        tot = float(spec.sum()) + 1e-12
        low_ratio[idx] = float(spec[mask_low].sum()) / tot
        f1_ratio[idx] = float(spec[mask_f1].sum()) / tot
        f2_ratio[idx] = float(spec[mask_f2].sum()) / tot
        fric_ratio[idx] = float(spec[mask_fric].sum()) / tot
        mel_e = mel_fb @ spec.astype(np.float32)
        log_mel[idx] = np.log10(np.maximum(mel_e, 1e-10))

        # Voicing score from periodic autocorrelation peak gated by acoustic level
        if db > -48.0 and energy > 1e-9:
            seg_zm = seg - float(np.mean(seg))
            ac_full = np.correlate(seg_zm, seg_zm, mode="full")
            ac0 = float(ac_full[window_samples - 1]) + 1e-12
            search = ac_full[window_samples - 1 + lag_min : window_samples - 1 + lag_max + 1]
            peak_corr = float(np.max(search)) / ac0 if len(search) > 0 else 0.0
            level_gate = float(np.clip((db + 48.0) / 14.0, 0.0, 1.0))
            voicing[idx] = float(np.clip(peak_corr, 0.0, 1.0) * level_gate)

    # Normalize log-mel across active frames (zero-mean unit-std per band, safe on silent clips)
    active = rms_db > -50.0
    if np.any(active):
        mu = log_mel[active].mean(axis=0, keepdims=True)
        sd = log_mel[active].std(axis=0, keepdims=True) + 1e-4
        log_mel = ((log_mel - mu) / sd).astype(np.float32)

    # Smooth voiced vowel prominence: weighted toward vocalic F1+F2 energy, never raw fricatives
    vocalic_weight = np.clip(f1_ratio + 0.8 * f2_ratio - 0.6 * fric_ratio, 0.0, 1.0)
    raw_prom = np.clip((rms_db + 42.0) / 26.0, 0.0, 1.0) * (0.35 + 0.65 * voicing) * np.clip(
        vocalic_weight * 1.6, 0.0, 1.0
    )
    # 50 ms symmetric triangular smoothing (5 frames @ 10 ms)
    k = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
    voiced_prominence = np.convolve(raw_prom.astype(np.float32), k, mode="same").astype(np.float32)

    return AcousticTrack(
        sample_rate_hz=sample_rate_hz,
        hop_samples=hop_samples,
        window_samples=window_samples,
        num_frames=num_frames,
        first_samples=first_samples,
        end_samples=end_samples,
        center_times_s=center_times_s,
        rms_db=rms_db,
        zcr=zcr,
        low_band_ratio=low_ratio,
        f1_band_ratio=f1_ratio,
        f2_band_ratio=f2_ratio,
        fric_band_ratio=fric_ratio,
        voicing_score=voicing,
        voiced_prominence=voiced_prominence,
        log_mel_24=log_mel,
    )
