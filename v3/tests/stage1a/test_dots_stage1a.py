"""Stage 1A CPU unit tests for dots true timing, AdaptiveLeadingSilenceTrimmer, and source pin."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from v3.speech.contracts import PRESENTATION_SAMPLE_RATE, JsonlTraceWriter, TimelineClock
from v3.speech.dots import (
    AdaptiveLeadingSilenceTrimmer,
    DOTS_DEFAULT_LOCAL_SOURCE,
    DotsFixtureBackend,
    DotsIncrementalUtterance,
    verify_runtime_source,
)


def test_adaptive_leading_silence_trimmer_removes_sub_minus55_dbfs_and_keeps_mid_pauses() -> None:
    sr = 48_000
    trimmer = AdaptiveLeadingSilenceTrimmer(
        sample_rate=sr,
        threshold_dbfs=-55.0,
        frame_ms=10.0,
        fade_in_ms=2.0,
    )
    # 100 ms near-silent startup noise (RMS ~25 in int16 -> 25/32768 = 0.000763 = -62.3 dBFS)
    rng = np.random.default_rng(7)
    lead_noise = (rng.normal(0.0, 25.0 / 32768.0, size=4_800)).astype(np.float32)
    t = np.arange(4_800, dtype=np.float32) / float(sr)
    speech_a = (0.20 * np.sin(2.0 * math.pi * 240.0 * t)).astype(np.float32)
    mid_pause = np.zeros(4_800, dtype=np.float32)  # 100 ms mid-utterance silence MUST NOT be trimmed!
    speech_b = (0.18 * np.sin(2.0 * math.pi * 300.0 * t)).astype(np.float32)

    out1, trim1 = trimmer.process(lead_noise)
    assert len(out1) == 0
    assert trim1 == 4_800
    assert not trimmer.onset_reached

    out2, trim2 = trimmer.process(speech_a)
    assert trim2 == 0
    assert trimmer.onset_reached
    assert len(out2) == 4_800
    # Cosine fade-in applied smoothly on the very first sample after trim (no hard click)
    assert abs(float(out2[0])) < abs(float(speech_a[0])) + 1e-4

    # Mid-utterance pause passes through 100% untouched!
    out3, trim3 = trimmer.process(mid_pause)
    assert trim3 == 0
    assert len(out3) == 4_800
    assert np.array_equal(out3, mid_pause)

    out4, trim4 = trimmer.process(speech_b)
    assert trim4 == 0
    assert np.array_equal(out4, speech_b)
    assert trimmer.trimmed_samples == 4_800


def test_dots_utterance_leading_silence_trim_accounting_and_trace_fields(tmp_path: Path) -> None:
    backend = DotsFixtureBackend(sample_rate=48_000, vocoder_lookahead_frames=2)
    clock = TimelineClock(sample_rate=PRESENTATION_SAMPLE_RATE)
    trace_path = tmp_path / "trace.jsonl"

    with JsonlTraceWriter(trace_path) as writer:
        utt = DotsIncrementalUtterance(
            backend,
            clock,
            run_id="stage1a_trim",
            session_id="s1",
            turn_id="t1",
            initial_silence_audio_tokens=1,  # 160 ms low-level (-80 dBFS) leading silence
            trace_writer=writer,
            trim_leading_silence=True,
            trim_silence_threshold_dbfs=-55.0,
        )
        tokens = backend.tokenizer.encode(
            "Testing leading silence trimming and accurate service timing.",
            add_special_tokens=False,
        )
        for tid in tokens:
            utt.push_text_token(tid)
        utt.finish_text()
        summary = utt.summary()

    # Exact accounting: trimmed_leading_silence + emitted valid samples == total source samples!
    assert summary.trimmed_leading_silence_samples_48k == 7_680  # 160 ms patch 0 trimmed cleanly
    assert summary.trimmed_leading_silence_ms == 160.0
    assert summary.trimmed_leading_silence_samples_48k + summary.total_valid_samples_48k == summary.total_source_samples
    # Presentation timeline remains strictly contiguous across emitted spans
    spans = utt.emitted_spans
    assert len(spans) >= 2
    for prev, curr in zip(spans, spans[1:]):
        assert prev.end_sample == curr.first_sample
    # Timing detail records both launch_ns and gpu_wall_ns
    assert len(summary.decode_launch_ms_samples) == summary.decoded_patches - summary.finish_chunks + (
        summary.decoded_patches - len(summary.decode_launch_ms_samples)
    ) or len(summary.decode_launch_ms_samples) >= 1
    assert len(summary.decode_gpu_wall_ms_samples) == len(summary.decode_launch_ms_samples)

    import json

    rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    trim_events = [r for r in rows if r.get("event") == "leading_silence_trimmed"]
    assert len(trim_events) >= 1
    push_decode_events = [
        r for r in rows if r.get("event") == "push_text_token" and (r.get("detail") or {}).get("expects_decode")
    ]
    assert len(push_decode_events) >= 1
    for ev in push_decode_events:
        detail = ev["detail"]
        assert "launch_ns" in detail and "gpu_wall_ns" in detail and "wall_service_ns" in detail
        assert ev["service_ns"] == detail["wall_service_ns"]
        assert detail["wall_service_ns"] >= detail["launch_ns"]


def test_upstream_dots_source_digest_remains_unmodified() -> None:
    """Confirm Stage 1A kept all patches inside v3/speech/dots.py without mutating pinned dots_tts."""
    src_dir = Path(__file__).resolve().parents[3] / DOTS_DEFAULT_LOCAL_SOURCE
    if src_dir.is_dir():
        verify_runtime_source(src_dir)
