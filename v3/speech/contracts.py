"""Typed audio/event contracts, 48 kHz timeline, stateful resampler, and speech onset detection.

Follows V3_ONE_AVATAR_PLAN.md §3.1 and docs/v3/TRIALS.md:
- Single logical 48 kHz integer presentation timeline across silence, speech, EOF, and cancel.
- Half-open sample intervals [first_sample, end_sample) with explicit valid_samples and kind.
- Exact integer rational resampling with stateful overlap preservation and EOF flush.
- Non-destructive useful-speech vs initial-silence classification.
- Epoch fencing and JSONL event trace schema recording units, rates, revisions, and trace kind.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.signal import firwin, upfirdn

PRESENTATION_SAMPLE_RATE: int = 48_000
AUDIO_FRAME_SAMPLES_10MS: int = 480
VIDEO_FRAME_SAMPLES_30HZ: int = 1_600

ChunkKind = Literal[
    "speech",
    "initial_silence",
    "real_silence",
    "synthetic_silence",
    "padding",
    "tail",
    "eof",
    "starvation",
    "cancelled",
    "discontinuity",
]

TraceKind = Literal["synthetic_fixture", "measured_model"]


def monotonic_ns() -> int:
    """Return monotonic clock nanoseconds for event timestamps."""
    return time.monotonic_ns()


def samples_to_ms(samples: int, sample_rate: int = PRESENTATION_SAMPLE_RATE) -> float:
    """Convert integer sample count to milliseconds."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}.")
    return (float(samples) * 1000.0) / float(sample_rate)


def ms_to_samples(ms: float, sample_rate: int = PRESENTATION_SAMPLE_RATE) -> int:
    """Convert milliseconds to integer samples using exact rounding."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}.")
    return int(round((float(ms) * float(sample_rate)) / 1000.0))


@dataclass(frozen=True)
class AudioSpan:
    """One immutable media span mapped onto the 48 kHz presentation timeline."""

    session: str
    turn: str
    epoch: int
    sequence: int
    clock_id: str
    monotonic_ns: int
    first_sample: int
    end_sample: int
    sample_rate: int
    valid_samples: int
    kind: ChunkKind
    source_sample_start: int
    source_sample_end: int
    source_sample_rate: int
    pcm: np.ndarray
    is_useful_speech: bool = False
    useful_speech_offset_samples: int | None = None
    patch_index: int | None = None
    token_index: int | None = None
    from_finish: bool = False

    def __post_init__(self) -> None:
        if self.end_sample < self.first_sample:
            raise ValueError(
                f"Half-open interval invalid: [{self.first_sample}, {self.end_sample})."
            )
        if self.source_sample_end < self.source_sample_start:
            raise ValueError(
                f"Source interval invalid: [{self.source_sample_start}, {self.source_sample_end})."
            )
        span_len = self.end_sample - self.first_sample
        if self.pcm.ndim != 1 or self.pcm.dtype != np.float32:
            raise ValueError(
                f"pcm must be 1D float32, got shape={self.pcm.shape} dtype={self.pcm.dtype}."
            )
        if len(self.pcm) != span_len:
            raise ValueError(
                f"pcm length {len(self.pcm)} does not match interval length {span_len}."
            )
        if not (0 <= self.valid_samples <= span_len):
            raise ValueError(
                f"valid_samples={self.valid_samples} out of range [0, {span_len}]."
            )
        if self.sample_rate <= 0 or self.source_sample_rate <= 0:
            raise ValueError("sample rates must be positive.")

    @property
    def num_samples(self) -> int:
        return self.end_sample - self.first_sample

    @property
    def duration_ms(self) -> float:
        return samples_to_ms(self.num_samples, self.sample_rate)

    @property
    def valid_duration_ms(self) -> float:
        return samples_to_ms(self.valid_samples, self.sample_rate)


class TimelineClock:
    """Single logical 48 kHz presentation timeline with monotonic epoch fencing."""

    def __init__(
        self,
        *,
        clock_id: str = "presentation_48k",
        sample_rate: int = PRESENTATION_SAMPLE_RATE,
        initial_sample: int = 0,
        initial_epoch: int = 0,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}.")
        if initial_sample < 0:
            raise ValueError(f"initial_sample must be non-negative, got {initial_sample}.")
        if initial_epoch < 0:
            raise ValueError(f"initial_epoch must be non-negative, got {initial_epoch}.")
        self.clock_id = clock_id
        self.sample_rate = int(sample_rate)
        self._next_sample = int(initial_sample)
        self._active_epoch = int(initial_epoch)
        self._sequence = 0

    @property
    def next_sample(self) -> int:
        return self._next_sample

    @property
    def active_epoch(self) -> int:
        return self._active_epoch

    @property
    def sequence(self) -> int:
        return self._sequence

    def bump_epoch(self) -> int:
        """Advance to a strictly newer epoch; older epochs can never be reopened."""
        self._active_epoch += 1
        return self._active_epoch

    def is_epoch_current(self, epoch: int) -> bool:
        return int(epoch) == self._active_epoch

    def next_sequence(self) -> int:
        seq = self._sequence
        self._sequence += 1
        return seq

    def allocate_interval(self, num_samples: int) -> tuple[int, int]:
        """Allocate a contiguous half-open interval [first_sample, end_sample)."""
        count = int(num_samples)
        if count < 0:
            raise ValueError(f"num_samples must be non-negative, got {count}.")
        start = self._next_sample
        end = start + count
        self._next_sample = end
        return start, end

    def advance_silence(
        self,
        num_samples: int,
        *,
        session: str,
        turn: str,
        epoch: int | None = None,
        kind: ChunkKind = "synthetic_silence",
    ) -> AudioSpan:
        """Advance the timeline with silence while keeping sample accounting contiguous."""
        count = int(num_samples)
        if count < 0:
            raise ValueError(f"num_samples must be non-negative, got {count}.")
        first_sample, end_sample = self.allocate_interval(count)
        return AudioSpan(
            session=session,
            turn=turn,
            epoch=self._active_epoch if epoch is None else int(epoch),
            sequence=self.next_sequence(),
            clock_id=self.clock_id,
            monotonic_ns=monotonic_ns(),
            first_sample=first_sample,
            end_sample=end_sample,
            sample_rate=self.sample_rate,
            valid_samples=count,
            kind=kind,
            source_sample_start=0,
            source_sample_end=count,
            source_sample_rate=self.sample_rate,
            pcm=np.zeros(count, dtype=np.float32),
            is_useful_speech=False,
        )


class StatefulResampler:
    """Exact rational stateful audio resampler preserving boundary continuity and EOF flush.

    When source_rate == target_rate, operates as an exact 1:1 passthrough with zero delay.
    When source_rate != target_rate, implements exact linear-phase polyphase overlap-add
    resampling with integer ratio Fraction(target_rate, source_rate) = up / down.
    The chunked stream output matches whole-signal filtering to floating-point precision.
    """

    def __init__(
        self,
        source_rate: int,
        target_rate: int = PRESENTATION_SAMPLE_RATE,
        *,
        half_len_multiplier: int = 10,
        kaiser_beta: float = 5.0,
    ) -> None:
        if source_rate <= 0 or target_rate <= 0:
            raise ValueError(
                f"Rates must be positive: source={source_rate}, target={target_rate}."
            )
        self.source_rate = int(source_rate)
        self.target_rate = int(target_rate)
        ratio = Fraction(self.target_rate, self.source_rate)
        self.up: int = ratio.numerator
        self.down: int = ratio.denominator
        self.is_passthrough: bool = self.up == 1 and self.down == 1

        self._total_source_samples: int = 0
        self._total_emitted_samples: int = 0
        self._flushed: bool = False

        if self.is_passthrough:
            self._kernel = np.array([1.0], dtype=np.float64)
            self._half_len = 0
            self._overlap = np.zeros(0, dtype=np.float64)
            self._startup_discard_remaining = 0
            self._decim_phase = 0
        else:
            max_rate = max(self.up, self.down)
            self._half_len = int(half_len_multiplier * max_rate)
            num_taps = 2 * self._half_len + 1
            cutoff = 0.95 / float(max_rate)
            kernel = firwin(num_taps, cutoff, window=("kaiser", float(kaiser_beta)))
            kernel *= float(self.up) / float(np.sum(kernel))
            self._kernel = kernel.astype(np.float64, copy=False)
            self._overlap = np.zeros(2 * self._half_len, dtype=np.float64)
            self._startup_discard_remaining = self._half_len
            self._decim_phase = 0

    @property
    def total_source_samples(self) -> int:
        return self._total_source_samples

    @property
    def total_emitted_samples(self) -> int:
        return self._total_emitted_samples

    @property
    def expected_total_target_samples(self) -> int:
        """Exact rational mapped total output sample count for all source samples so far."""
        return (self._total_source_samples * self.up + self.down - 1) // self.down

    def map_source_to_target_sample(self, source_sample: int) -> int:
        """Map an integer source sample position to its exact rational target position."""
        return (int(source_sample) * self.up) // self.down

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Process one mono float32 chunk and return newly finalized target-rate samples."""
        if self._flushed:
            raise RuntimeError("StatefulResampler has already been flushed.")
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        n_in = len(arr)
        if n_in == 0:
            return np.zeros(0, dtype=np.float32)

        self._total_source_samples += n_in
        if self.is_passthrough:
            self._total_emitted_samples += n_in
            return np.ascontiguousarray(arr, dtype=np.float32)

        out = self._consume_upsampled_block(
            upfirdn(self._kernel, arr.astype(np.float64), up=self.up, down=1),
            n_ready=n_in * self.up,
        )
        self._total_emitted_samples += len(out)
        return out

    def flush(self) -> tuple[np.ndarray, int]:
        """Flush filter tail on normal EOF.

        Returns:
            (pcm, valid_samples): float32 tail samples and count of valid samples.
        """
        if self._flushed:
            raise RuntimeError("StatefulResampler flush() called more than once.")
        self._flushed = True
        if self.is_passthrough:
            return np.zeros(0, dtype=np.float32), 0

        expected_total = self.expected_total_target_samples
        remaining_needed = max(0, expected_total - self._total_emitted_samples)
        if remaining_needed == 0:
            return np.zeros(0, dtype=np.float32), 0

        # Drain the group delay (half_len upsampled samples) from the overlap tail.
        drain_block = self._overlap[: self._half_len]
        tail_out = self._decimate_upsampled(drain_block)

        if len(tail_out) > remaining_needed:
            tail_out = tail_out[:remaining_needed]
            valid_samples = remaining_needed
        elif len(tail_out) < remaining_needed:
            valid_samples = len(tail_out)
            pad = np.zeros(remaining_needed - len(tail_out), dtype=np.float32)
            tail_out = np.concatenate([tail_out, pad])
        else:
            valid_samples = len(tail_out)

        self._total_emitted_samples += len(tail_out)
        return np.ascontiguousarray(tail_out, dtype=np.float32), valid_samples

    def _consume_upsampled_block(
        self, conv_out: np.ndarray, *, n_ready: int
    ) -> np.ndarray:
        overlap_len = len(self._overlap)
        conv_out = conv_out.copy()
        conv_out[:overlap_len] += self._overlap
        ready_upsampled = conv_out[:n_ready]
        self._overlap = conv_out[n_ready : n_ready + overlap_len].copy()
        return self._decimate_upsampled(ready_upsampled)

    def _decimate_upsampled(self, upsampled: np.ndarray) -> np.ndarray:
        if len(upsampled) == 0:
            return np.zeros(0, dtype=np.float32)
        if self._startup_discard_remaining > 0:
            drop = min(self._startup_discard_remaining, len(upsampled))
            upsampled = upsampled[drop:]
            self._startup_discard_remaining -= drop
            if len(upsampled) == 0:
                return np.zeros(0, dtype=np.float32)

        start = self._decim_phase
        if start >= len(upsampled):
            self._decim_phase = start - len(upsampled)
            return np.zeros(0, dtype=np.float32)

        selected = upsampled[start :: self.down]
        last_taken = start + (len(selected) - 1) * self.down
        next_index = last_taken + self.down
        self._decim_phase = next_index - len(upsampled)
        return np.ascontiguousarray(selected, dtype=np.float32)


@dataclass
class OnsetObservation:
    """Result of scanning one PCM chunk for useful speech vs initial silence."""

    contains_useful_speech: bool
    onset_detected_in_chunk: bool
    onset_offset_in_chunk: int | None
    global_onset_sample: int | None
    chunk_rms: float
    chunk_peak: float
    chunk_rms_dbfs: float
    useful_samples_in_chunk: int
    initial_silence_samples_in_chunk: int


class SpeechOnsetDetector:
    """Stateful detector separating initial silence from useful speech without stripping audio.

    Evaluates short frames (default 10 ms) after DC removal, requiring sustained energy
    above both RMS and peak thresholds for `min_consecutive_ms` to avoid triggering on
    a single transient click or low-level vocoder noise floor.
    """

    def __init__(
        self,
        *,
        sample_rate: int = PRESENTATION_SAMPLE_RATE,
        frame_ms: float = 10.0,
        rms_threshold: float = 0.01,
        peak_threshold: float = 0.02,
        min_consecutive_ms: float = 20.0,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}.")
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
        self._useful_samples_total: int = 0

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
    def useful_speech_samples(self) -> int:
        return self._useful_samples_total

    def observe(self, pcm: np.ndarray, *, valid_samples: int | None = None) -> OnsetObservation:
        """Observe one PCM chunk (only counting valid_samples) and update speech onset state."""
        arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
        n_valid = len(arr) if valid_samples is None else min(len(arr), max(0, int(valid_samples)))
        valid_pcm = arr[:n_valid]
        chunk_start = self._total_samples_seen

        if n_valid == 0:
            return OnsetObservation(
                contains_useful_speech=False,
                onset_detected_in_chunk=False,
                onset_offset_in_chunk=None,
                global_onset_sample=self._onset_sample,
                chunk_rms=0.0,
                chunk_peak=0.0,
                chunk_rms_dbfs=-120.0,
                useful_samples_in_chunk=0,
                initial_silence_samples_in_chunk=0,
            )

        centered = valid_pcm - float(np.mean(valid_pcm))
        chunk_rms = float(np.sqrt(np.mean(centered * centered)))
        chunk_peak = float(np.max(np.abs(centered)))
        chunk_rms_dbfs = 20.0 * math.log10(max(chunk_rms, 1e-6))

        if self._onset_sample is not None:
            self._total_samples_seen += n_valid
            self._useful_samples_total += n_valid
            return OnsetObservation(
                contains_useful_speech=True,
                onset_detected_in_chunk=False,
                onset_offset_in_chunk=0,
                global_onset_sample=self._onset_sample,
                chunk_rms=chunk_rms,
                chunk_peak=chunk_peak,
                chunk_rms_dbfs=chunk_rms_dbfs,
                useful_samples_in_chunk=n_valid,
                initial_silence_samples_in_chunk=0,
            )

        # Scan frame-by-frame with carry-over tail so chunk boundaries never hide an onset.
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
                contains_useful_speech=False,
                onset_detected_in_chunk=False,
                onset_offset_in_chunk=None,
                global_onset_sample=None,
                chunk_rms=chunk_rms,
                chunk_peak=chunk_peak,
                chunk_rms_dbfs=chunk_rms_dbfs,
                useful_samples_in_chunk=0,
                initial_silence_samples_in_chunk=n_valid,
            )

        # Compute useful vs initial-silence split within this utterance & chunk.
        # Note: onset may have begun in a prior chunk's lookback frame; clamp chunk offset to >= 0.
        chunk_end = chunk_start + n_valid
        useful_in_chunk = max(0, chunk_end - max(chunk_start, self._onset_sample))
        silence_in_chunk = n_valid - useful_in_chunk
        # Total useful samples accumulated from onset_sample up to chunk_end.
        self._useful_samples_total = max(0, self._total_samples_seen - self._onset_sample)
        offset_in_chunk = max(0, self._onset_sample - chunk_start)
        return OnsetObservation(
            contains_useful_speech=True,
            onset_detected_in_chunk=onset_detected_now,
            onset_offset_in_chunk=offset_in_chunk,
            global_onset_sample=self._onset_sample,
            chunk_rms=chunk_rms,
            chunk_peak=chunk_peak,
            chunk_rms_dbfs=chunk_rms_dbfs,
            useful_samples_in_chunk=useful_in_chunk,
            initial_silence_samples_in_chunk=silence_in_chunk,
        )


def compute_useful_speech_horizons(
    chunk_records: list[dict[str, Any]],
    *,
    horizon_ms_targets: tuple[int, ...] = (80, 160, 300, 500),
    sample_rate: int = PRESENTATION_SAMPLE_RATE,
) -> dict[str, float | None]:
    """Compute wall-clock arrival times (ms from start_ns) for raw PCM and useful speech horizons."""
    result: dict[str, float | None] = {
        "first_pcm_ms": None,
        "first_useful_speech_ms": None,
    }
    for h_ms in horizon_ms_targets:
        result[f"raw_pcm_{h_ms}ms_arrival_ms"] = None
        result[f"useful_pcm_{h_ms}ms_arrival_ms"] = None

    for rec in chunk_records:
        elapsed_ms = float(rec["elapsed_ms"])
        cum_raw = int(rec["cumulative_valid_samples"])
        cum_useful = int(rec["cumulative_useful_samples"])
        if cum_raw > 0 and result["first_pcm_ms"] is None:
            result["first_pcm_ms"] = elapsed_ms
        if cum_useful > 0 and result["first_useful_speech_ms"] is None:
            result["first_useful_speech_ms"] = elapsed_ms
        for h_ms in horizon_ms_targets:
            target_samples = ms_to_samples(h_ms, sample_rate)
            if cum_raw >= target_samples and result[f"raw_pcm_{h_ms}ms_arrival_ms"] is None:
                result[f"raw_pcm_{h_ms}ms_arrival_ms"] = elapsed_ms
            if (
                cum_useful >= target_samples
                and result[f"useful_pcm_{h_ms}ms_arrival_ms"] is None
            ):
                result[f"useful_pcm_{h_ms}ms_arrival_ms"] = elapsed_ms
    return result


@dataclass
class TraceEvent:
    """Single JSONL trace row aligned with docs/v3/TRIALS.md schema."""

    run: str
    session: str
    turn: str
    epoch: int
    seq: int
    event: str
    clock_id: str
    monotonic_ns: int
    trace_kind: TraceKind
    source_sample_start: int | None = None
    source_sample_end: int | None = None
    first_sample: int | None = None
    end_sample: int | None = None
    rate_hz: int | None = None
    target_rate_hz: int = PRESENTATION_SAMPLE_RATE
    valid_samples: int | None = None
    kind: str | None = None
    media_pts: int | None = None
    frame_id: int | None = None
    capture_sample: int | None = None
    queue_age_ns: int | None = None
    service_ns: int | None = None
    uncertainty_ns: int | None = None
    outcome: str = "ok"
    units: str = "ns_samples_hz"
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JsonlTraceWriter:
    """Append-only JSONL trace writer recording provenance header and ordered events."""

    def __init__(self, path: Path | str, *, metadata: dict[str, Any] | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("w", encoding="utf-8")
        if metadata is not None:
            header = {"record_type": "run_header", **metadata}
            self._fp.write(json.dumps(header, ensure_ascii=False, sort_keys=True) + "\n")
            self._fp.flush()

    def write(self, event: TraceEvent) -> None:
        payload = {"record_type": "event", **event.to_dict()}
        self._fp.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        self._fp.flush()

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()

    def __enter__(self) -> "JsonlTraceWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
