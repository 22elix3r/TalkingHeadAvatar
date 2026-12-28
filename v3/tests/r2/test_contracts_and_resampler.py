"""Offline CPU contract tests for V3 48 kHz timeline, stateful resampler, and speech onset detection."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from v3.speech.contracts import (
    PRESENTATION_SAMPLE_RATE,
    AudioSpan,
    JsonlTraceWriter,
    SpeechOnsetDetector,
    StatefulResampler,
    TimelineClock,
    TraceEvent,
    compute_useful_speech_horizons,
)


def test_timeline_clock_monotonic_epochs_and_half_open_intervals() -> None:
    clock = TimelineClock(clock_id="presentation_48k", sample_rate=48_000)
    assert clock.next_sample == 0
    assert clock.active_epoch == 0

    e1 = clock.bump_epoch()
    assert e1 == 1
    assert clock.is_epoch_current(1)
    assert not clock.is_epoch_current(0)

    a0, a1 = clock.allocate_interval(3840)
    assert (a0, a1) == (0, 3840)

    sil = clock.advance_silence(480, session="s1", turn="t1")
    assert (sil.first_sample, sil.end_sample) == (3840, 4320)
    assert sil.valid_samples == 480
    assert sil.kind == "synthetic_silence"
    assert not sil.is_useful_speech

    e2 = clock.bump_epoch()
    assert e2 == 2
    assert not clock.is_epoch_current(e1)
    assert clock.next_sample == 4320


def test_audio_span_validation_rejects_inconsistent_bounds() -> None:
    pcm = np.zeros(480, dtype=np.float32)
    with pytest.raises(ValueError):
        AudioSpan(
            session="s",
            turn="t",
            epoch=1,
            sequence=0,
            clock_id="c",
            monotonic_ns=1,
            first_sample=100,
            end_sample=50,
            sample_rate=48_000,
            valid_samples=0,
            kind="speech",
            source_sample_start=0,
            source_sample_end=480,
            source_sample_rate=48_000,
            pcm=pcm,
        )
    with pytest.raises(ValueError):
        AudioSpan(
            session="s",
            turn="t",
            epoch=1,
            sequence=0,
            clock_id="c",
            monotonic_ns=1,
            first_sample=0,
            end_sample=480,
            sample_rate=48_000,
            valid_samples=481,
            kind="speech",
            source_sample_start=0,
            source_sample_end=480,
            source_sample_rate=48_000,
            pcm=pcm,
        )


def test_stateful_resampler_passthrough_48k_exact() -> None:
    rs = StatefulResampler(48_000, 48_000)
    assert rs.is_passthrough
    x = np.linspace(-0.5, 0.5, 1920, dtype=np.float32)
    y = rs.process(x)
    tail, tail_valid = rs.flush()
    assert np.array_equal(x, y)
    assert len(tail) == 0 and tail_valid == 0
    assert rs.total_emitted_samples == 1920
    with pytest.raises(RuntimeError):
        rs.flush()


@pytest.mark.parametrize(
    "source_rate,chunk_sizes",
    [
        (24_000, [137, 511, 1024, 333, 995]),
        (16_000, [1, 17, 320, 640, 222]),
        (44_100, [441, 1000, 777, 2192]),
    ],
)
def test_stateful_resampler_chunk_invariance_and_exact_sample_count(
    source_rate: int, chunk_sizes: list[int]
) -> None:
    total_src = sum(chunk_sizes)
    t = np.arange(total_src, dtype=np.float64) / float(source_rate)
    signal = (0.3 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)

    # Whole-signal reference through the same StatefulResampler
    rs_ref = StatefulResampler(source_rate, PRESENTATION_SAMPLE_RATE)
    ref_main = rs_ref.process(signal)
    ref_tail, ref_tail_valid = rs_ref.flush()
    ref_full = np.concatenate([ref_main, ref_tail])

    # Arbitrary chunked streaming
    rs_stream = StatefulResampler(source_rate, PRESENTATION_SAMPLE_RATE)
    pieces: list[np.ndarray] = []
    pos = 0
    for csize in chunk_sizes:
        pieces.append(rs_stream.process(signal[pos : pos + csize]))
        pos += csize
    st_tail, st_tail_valid = rs_stream.flush()
    pieces.append(st_tail)
    stream_full = np.concatenate(pieces)

    assert len(stream_full) == len(ref_full) == rs_stream.expected_total_target_samples
    assert st_tail_valid == ref_tail_valid
    assert np.max(np.abs(stream_full - ref_full)) < 1e-5

    # Verify interior frequency and amplitude fidelity away from edge transients
    interior = stream_full[480:-480]
    t_48k = (np.arange(len(stream_full), dtype=np.float64) / 48_000.0)[480:-480]
    expected_sine = (0.3 * np.sin(2.0 * math.pi * 440.0 * t_48k)).astype(np.float32)
    assert np.max(np.abs(interior - expected_sine)) < 0.02


def test_speech_onset_detector_separates_initial_silence_clicks_and_dc() -> None:
    det = SpeechOnsetDetector(sample_rate=48_000)

    # 160 ms of silence with small DC bias and a single-sample transient pop
    sil = np.full(7680, 0.05, dtype=np.float32)
    sil[1000] += 0.4  # single-sample click must NOT trigger useful speech
    obs0 = det.observe(sil)
    assert not obs0.contains_useful_speech
    assert obs0.global_onset_sample is None
    assert det.initial_silence_samples == 7680
    assert det.useful_speech_samples == 0

    # Next chunk: 40 ms silence followed by 120 ms real speech-like harmonic tone
    lead_sil = np.zeros(1920, dtype=np.float32)
    t = np.arange(5760, dtype=np.float64) / 48_000.0
    speech = (0.2 * np.sin(2.0 * math.pi * 260.0 * t)).astype(np.float32)
    chunk1 = np.concatenate([lead_sil, speech])
    obs1 = det.observe(chunk1)
    assert obs1.contains_useful_speech
    assert obs1.onset_detected_in_chunk
    assert det.onset_sample == 7680 + 1920
    assert det.initial_silence_samples == 9600
    assert det.useful_speech_samples == 5760


def test_compute_useful_speech_horizons_distinguishes_raw_and_useful() -> None:
    records = [
        {
            "elapsed_ms": 40.0,
            "cumulative_valid_samples": 3840,  # 80 ms initial silence
            "cumulative_useful_samples": 0,
        },
        {
            "elapsed_ms": 95.0,
            "cumulative_valid_samples": 11520,  # 240 ms raw, 80 ms useful
            "cumulative_useful_samples": 3840,
        },
        {
            "elapsed_ms": 150.0,
            "cumulative_valid_samples": 19200,  # 400 ms raw, 240 ms useful
            "cumulative_useful_samples": 11520,
        },
    ]
    h = compute_useful_speech_horizons(records)
    assert h["first_pcm_ms"] == 40.0
    assert h["first_useful_speech_ms"] == 95.0
    assert h["raw_pcm_80ms_arrival_ms"] == 40.0
    assert h["useful_pcm_80ms_arrival_ms"] == 95.0
    assert h["raw_pcm_160ms_arrival_ms"] == 95.0
    assert h["useful_pcm_160ms_arrival_ms"] == 150.0


def test_jsonl_trace_writer_emits_header_and_events(tmp_path: Path) -> None:
    trace_file = tmp_path / "trace.jsonl"
    with JsonlTraceWriter(trace_file, metadata={"trace_kind": "synthetic_fixture"}) as writer:
        writer.write(
            TraceEvent(
                run="r1",
                session="s1",
                turn="t1",
                epoch=1,
                seq=0,
                event="audio_span",
                clock_id="presentation_48k",
                monotonic_ns=123456,
                trace_kind="synthetic_fixture",
                first_sample=0,
                end_sample=3840,
                rate_hz=48_000,
                valid_samples=3840,
                kind="initial_silence",
            )
        )
    lines = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["record_type"] == "run_header"
    assert lines[0]["trace_kind"] == "synthetic_fixture"
    assert lines[1]["record_type"] == "event"
    assert lines[1]["first_sample"] == 0
    assert lines[1]["end_sample"] == 3840
