"""Meaningful speech-onset detection and deterministic technical PCM control utilities.

Pure-NumPy / stdlib implementation matching v3.speech.contracts.SpeechOnsetDetector so
v3.live_bench requires neither scipy nor GPU packages at import or runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import wave

import numpy as np

from v3.live_bench.contracts import BYTES_PER_SAMPLE, SAMPLE_RATE_HZ


def samples_to_ms(samples: int, sample_rate: int = SAMPLE_RATE_HZ) -> float:
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    return (float(samples) * 1000.0) / float(sample_rate)


def ms_to_samples(ms: float, sample_rate: int = SAMPLE_RATE_HZ) -> int:
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    return int(round((float(ms) * float(sample_rate)) / 1000.0))


@dataclass(frozen=True)
class OnsetObservation:
    """Result of scanning one PCM chunk for sustained meaningful speech energy."""

    contains_meaningful_speech: bool
    onset_detected_in_chunk: bool
    onset_offset_in_chunk: int | None
    global_onset_sample: int | None
    chunk_rms: float
    chunk_peak: float
    chunk_rms_dbfs: float
    meaningful_samples_in_chunk: int
    initial_silence_samples_in_chunk: int


class SpeechOnsetDetector:
    """Stateful detector separating initial silence from sustained meaningful audio energy.

    Matches v3.speech.contracts.SpeechOnsetDetector defaults (10 ms DC-removed frames,
    RMS >= 0.01, peak >= 0.02 sustained for >= 20 ms). Non-destructive: scans incoming
    PCM without altering samples.

    Boundary caveat: energy-based onset detects non-silent speech signal in PCM only;
    it does not certify acoustic speaker audibility or perceptual word intelligibility.
    """

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE_HZ,
        frame_ms: float = 10.0,
        rms_threshold: float = 0.01,
        peak_threshold: float = 0.02,
        min_consecutive_ms: float = 20.0,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        self.sample_rate = int(sample_rate)
        self.frame_samples = max(1, ms_to_samples(frame_ms, self.sample_rate))
        self.rms_threshold = float(rms_threshold)
        self.peak_threshold = float(peak_threshold)
        self.min_consecutive_frames = max(
            1, int(math.ceil(float(min_consecutive_ms) / float(frame_ms)))
        )

        self._onset_sample: int | None = None
        self._total_samples_seen: int = 0
        self._pending_tail: np.ndarray = np.zeros(0, dtype=np.float32)
        self._consecutive_active_frames: int = 0
        self._candidate_onset_sample: int | None = None
        self._meaningful_samples_total: int = 0

    @property
    def onset_sample(self) -> int | None:
        return self._onset_sample

    @property
    def total_samples_seen(self) -> int:
        return self._total_samples_seen

    @property
    def initial_silence_samples(self) -> int:
        if self._onset_sample is None:
            return self._total_samples_seen
        return self._onset_sample

    @property
    def meaningful_speech_samples(self) -> int:
        return self._meaningful_samples_total

    def observe_pcm16le(
        self,
        pcm_bytes: bytes,
        *,
        valid_samples: int | None = None,
    ) -> OnsetObservation:
        """Scan mono signed 16-bit little-endian PCM bytes (counting only valid_samples)."""
        if not pcm_bytes:
            return self.observe_f32(np.zeros(0, dtype=np.float32), valid_samples=0)
        usable_bytes = (len(pcm_bytes) // BYTES_PER_SAMPLE) * BYTES_PER_SAMPLE
        if usable_bytes == 0:
            return self.observe_f32(np.zeros(0, dtype=np.float32), valid_samples=0)
        arr_i16 = np.frombuffer(pcm_bytes[:usable_bytes], dtype="<i2")
        arr_f32 = arr_i16.astype(np.float32) / 32768.0
        return self.observe_f32(arr_f32, valid_samples=valid_samples)

    def observe_f32(
        self,
        pcm: np.ndarray,
        *,
        valid_samples: int | None = None,
    ) -> OnsetObservation:
        """Observe one mono float32 PCM chunk and update stateful speech onset tracking."""
        arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
        n_valid = len(arr) if valid_samples is None else min(len(arr), max(0, int(valid_samples)))
        valid_pcm = arr[:n_valid]
        chunk_start = self._total_samples_seen

        if n_valid == 0:
            return OnsetObservation(
                contains_meaningful_speech=False,
                onset_detected_in_chunk=False,
                onset_offset_in_chunk=None,
                global_onset_sample=self._onset_sample,
                chunk_rms=0.0,
                chunk_peak=0.0,
                chunk_rms_dbfs=-120.0,
                meaningful_samples_in_chunk=0,
                initial_silence_samples_in_chunk=0,
            )

        centered = valid_pcm - float(np.mean(valid_pcm))
        chunk_rms = float(np.sqrt(np.mean(centered * centered)))
        chunk_peak = float(np.max(np.abs(centered)))
        chunk_rms_dbfs = 20.0 * math.log10(max(chunk_rms, 1e-6))

        if self._onset_sample is not None:
            self._total_samples_seen += n_valid
            self._meaningful_samples_total += n_valid
            return OnsetObservation(
                contains_meaningful_speech=True,
                onset_detected_in_chunk=False,
                onset_offset_in_chunk=0,
                global_onset_sample=self._onset_sample,
                chunk_rms=chunk_rms,
                chunk_peak=chunk_peak,
                chunk_rms_dbfs=chunk_rms_dbfs,
                meaningful_samples_in_chunk=n_valid,
                initial_silence_samples_in_chunk=0,
            )

        buf_start = chunk_start - len(self._pending_tail)
        buf = (
            np.concatenate([self._pending_tail, valid_pcm])
            if len(self._pending_tail) > 0
            else valid_pcm
        )
        n_frames = len(buf) // self.frame_samples
        onset_detected_now = False

        for frame_idx in range(n_frames):
            f_start = frame_idx * self.frame_samples
            frame = buf[f_start : f_start + self.frame_samples]
            frame_centered = frame - float(np.mean(frame))
            f_rms = float(np.sqrt(np.mean(frame_centered * frame_centered)))
            f_peak = float(np.max(np.abs(frame_centered)))
            if f_rms >= self.rms_threshold and f_peak >= self.peak_threshold:
                if self._consecutive_active_frames == 0:
                    self._candidate_onset_sample = max(0, buf_start + f_start)
                self._consecutive_active_frames += 1
                if self._consecutive_active_frames >= self.min_consecutive_frames:
                    self._onset_sample = (
                        self._candidate_onset_sample
                        if self._candidate_onset_sample is not None
                        else max(0, buf_start + f_start)
                    )
                    onset_detected_now = True
                    break
            else:
                self._consecutive_active_frames = 0
                self._candidate_onset_sample = None

        remainder_start = n_frames * self.frame_samples
        self._pending_tail = (
            np.zeros(0, dtype=np.float32)
            if self._onset_sample is not None
            else buf[remainder_start:].copy()
        )
        self._total_samples_seen += n_valid

        if self._onset_sample is None:
            return OnsetObservation(
                contains_meaningful_speech=False,
                onset_detected_in_chunk=False,
                onset_offset_in_chunk=None,
                global_onset_sample=None,
                chunk_rms=chunk_rms,
                chunk_peak=chunk_peak,
                chunk_rms_dbfs=chunk_rms_dbfs,
                meaningful_samples_in_chunk=0,
                initial_silence_samples_in_chunk=n_valid,
            )

        chunk_end = chunk_start + n_valid
        meaningful_in_chunk = max(0, chunk_end - max(chunk_start, self._onset_sample))
        silence_in_chunk = n_valid - meaningful_in_chunk
        self._meaningful_samples_total = max(0, self._total_samples_seen - self._onset_sample)
        offset_in_chunk = max(0, self._onset_sample - chunk_start)
        return OnsetObservation(
            contains_meaningful_speech=True,
            onset_detected_in_chunk=onset_detected_now,
            onset_offset_in_chunk=offset_in_chunk,
            global_onset_sample=self._onset_sample,
            chunk_rms=chunk_rms,
            chunk_peak=chunk_peak,
            chunk_rms_dbfs=chunk_rms_dbfs,
            meaningful_samples_in_chunk=meaningful_in_chunk,
            initial_silence_samples_in_chunk=silence_in_chunk,
        )


def generate_technical_control_pcm(
    *,
    duration_s: float = 2.6,
    seed: int = 42,
    sample_rate: int = SAMPLE_RATE_HZ,
    lead_silence_s: float = 0.06,
    tail_silence_s: float = 0.04,
) -> bytes:
    """Generate deterministic speech-like synthetic technical PCM (48 kHz mono s16le).

    Used ONLY for standalone technical replay control or CPU synthetic regression tests;
    never represents an approved human or character voice.
    """
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be positive, got {duration_s}")
    if lead_silence_s < 0.0 or tail_silence_s < 0.0:
        raise ValueError("lead_silence_s and tail_silence_s must be >= 0")

    total_samples = max(1, int(round(duration_s * sample_rate)))
    lead_samples = min(total_samples, int(round(lead_silence_s * sample_rate)))
    tail_samples = min(max(0, total_samples - lead_samples), int(round(tail_silence_s * sample_rate)))
    active_samples = max(0, total_samples - lead_samples - tail_samples)

    out = np.zeros(total_samples, dtype=np.float32)
    if active_samples > 0:
        rng = np.random.Generator(np.random.PCG64(int(seed)))
        t = np.arange(active_samples, dtype=np.float64) / float(sample_rate)

        # Syllable envelope with realistic pauses (~4 Hz syllables with brief consonant dips).
        syllable_rate = 3.8 + float(rng.uniform(-0.3, 0.3))
        phase0 = float(rng.uniform(0.0, math.pi))
        syll_env = np.clip(np.sin(2.0 * math.pi * syllable_rate * t + phase0), 0.0, 1.0) ** 0.75
        phrase_env = 0.65 + 0.35 * np.sin(2.0 * math.pi * 0.65 * t + 0.4)
        env = syll_env * np.clip(phrase_env, 0.25, 1.0)

        # Smooth fade-in/out to prevent clicks.
        fade = min(active_samples // 8, int(0.015 * sample_rate))
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float64)
            env[:fade] *= ramp
            env[-fade:] *= ramp[::-1]

        # Voiced harmonic carrier with gentle pitch contour + formant-weighted harmonics.
        f0 = 135.0 + 18.0 * np.sin(2.0 * math.pi * 1.1 * t)
        inst_phase = 2.0 * math.pi * np.cumsum(f0) / float(sample_rate)
        voiced = (
            0.45 * np.sin(inst_phase)
            + 0.32 * np.sin(3.0 * inst_phase + 0.3)
            + 0.22 * np.sin(5.0 * inst_phase + 0.7)
            + 0.12 * np.sin(9.0 * inst_phase + 1.1)
        )
        # Brief high-frequency fricative bursts at syllable transitions.
        fricative_mask = ((syll_env > 0.04) & (syll_env < 0.28)).astype(np.float64)
        noise = rng.normal(0.0, 0.18, size=active_samples)
        # Simple high-pass difference filter for fricative texture.
        hp_noise = np.diff(noise, prepend=0.0)

        sig = env * (0.42 * voiced) + fricative_mask * (0.28 * hp_noise)
        peak = float(np.max(np.abs(sig)))
        if peak > 1e-6:
            sig = sig * (0.55 / peak)
        out[lead_samples : lead_samples + active_samples] = sig.astype(np.float32)

    clipped = np.clip(out, -1.0, 1.0)
    return np.round(clipped * 32767.0).astype("<i2").tobytes()


def load_pcm16_wav_48k(path: Path | str) -> bytes:
    """Load and strictly validate a 48 kHz mono signed 16-bit PCM WAV file."""
    wav_path = Path(path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"Replay WAV file not found: {wav_path}")
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        if channels != 1 or sampwidth != BYTES_PER_SAMPLE or framerate != SAMPLE_RATE_HZ:
            raise ValueError(
                f"Replay WAV must be 48000 Hz mono 16-bit PCM, got "
                f"{framerate} Hz, {channels} ch, {sampwidth * 8}-bit in {wav_path.name}"
            )
        return wf.readframes(nframes)
