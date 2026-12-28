"""Tests for deterministic 48 kHz sample-clock replay, SourceRateMapper, and built-in fixtures."""

from __future__ import annotations

import random
import pytest

from v3.eval.fixtures import (
    FIXTURE_REGISTRY,
    evaluate_worked_interruption_pair,
    run_named_fixture,
)
from v3.eval.replay import (
    AdvanceToSample,
    PushEof,
    PushMotionReady,
    PushSourceAudio,
    ReplayConfig,
    SampleClockReplayEngine,
    SourceRateMapper,
    StartTurn,
)


@pytest.mark.parametrize("source_rate_hz", [16_000, 22_050, 24_000, 32_000, 44_100, 48_000])
@pytest.mark.parametrize("delay_samples", [0, 7, 32])
def test_source_rate_mapper_chunk_invariance(source_rate_hz: int, delay_samples: int) -> None:
    """Randomized/0-sample/1-sample chunking must match exact one-shot sample total."""
    total_src = source_rate_hz  # Exactly 1.0 second of audio -> must map to 48,000 samples!
    rng = random.Random(source_rate_hz + delay_samples)
    chunks: list[int] = [0, 1, 1, 0, 1]
    remaining = total_src - sum(chunks)
    while remaining > 0:
        step = min(remaining, rng.choice([0, 1, 2, 7, 31, 147, 512, 2048]))
        chunks.append(step)
        remaining -= step

    mapper = SourceRateMapper(
        source_rate_hz=source_rate_hz,
        target_rate_hz=48_000,
        presentation_anchor_sample=4_800,
        resampler_delay_samples=delay_samples,
    )
    prev_pres = 4_800
    for c in chunks:
        s0, s1, p0, p1 = mapper.push(c)
        assert s1 - s0 == c
        assert p0 == prev_pres
        assert p1 >= p0
        prev_pres = p1

    _, _, fp0, fp1 = mapper.flush_eof()
    assert fp0 == prev_pres
    assert fp1 == 4_800 + 48_000
    assert mapper.output_samples_emitted == 48_000

    with pytest.raises(RuntimeError):
        mapper.flush_eof()
    with pytest.raises(RuntimeError):
        mapper.push(1)


def test_deterministic_replay_is_byte_identical() -> None:
    events_a, summary_a, _ = run_named_fixture("worked_interruption_yield", seed=123)
    events_b, summary_b, _ = run_named_fixture("worked_interruption_yield", seed=123)
    assert [e.to_dict() for e in events_a] == [e.to_dict() for e in events_b]
    assert summary_a.to_dict() == summary_b.to_dict()


def test_cadence_480_1600_fixture() -> None:
    events, summary, _ = run_named_fixture("cadence_480_1600", seed=7)
    assert summary.ok is True
    assert summary.final_audio_sample == 48_000
    assert summary.final_video_sample == 48_000
    assert summary.audio_packets_emitted == 100  # 100 * 480 == 48,000
    assert summary.video_frames_emitted == 30  # 30 * 1600 == 48,000
    assert summary.valid_speech_samples_emitted == 15_360
    assert summary.padding_samples_emitted == 0
    assert summary.silence_samples_emitted == 48_000 - 15_360
    assert summary.eof_events == 1
    assert summary.safe_lead_min_samples is not None
    assert all(iv["lead_in_silence_samples"] == 4_800 for iv in summary.source_intervals)
    # Verify monotonic clock strictly non-decreasing
    monos = [e.monotonic_ns for e in events]
    assert all(b >= a for a, b in zip(monos, monos[1:]))


def test_source_mapping_fixture() -> None:
    _, summary, _ = run_named_fixture("source_mapping", seed=7)
    assert summary.ok is True
    # 16,000 (44.1k) + 9,600 (24k) + 9,600 (16k) = 35,200 valid speech samples
    assert summary.valid_speech_samples_emitted == 35_200
    # 16,000 % 480 == 160 -> right-padded by 320 samples on 44.1 kHz turn
    assert summary.padding_samples_emitted == 320
    assert summary.eof_events == 3
    rates_seen = {iv["source_rate_hz"] for iv in summary.source_intervals}
    assert rates_seen == {44_100, 24_000, 16_000}


def test_eof_and_short_tails_fixture() -> None:
    events, summary, _ = run_named_fixture("eof_and_short_tails", seed=7)
    assert summary.ok is True
    # 200 (short) + 109 (44.1k 100-sample tail) + 0 (empty) + 7,680 (starve turn) = 7,989 valid speech
    assert summary.valid_speech_samples_emitted == 200 + 109 + 7_680
    # 280 (short pad) + 371 (44.1k pad) = 651 tagged right-padding samples
    assert summary.padding_samples_emitted == 280 + 371
    assert summary.duplicate_eof_events == 1
    assert summary.starvation_events == 2
    assert summary.eof_events == 4
    # Confirm explicit padding tags carry valid_samples == 0
    pad_events = [e for e in events if e.kind == "padding"]
    assert len(pad_events) == 2
    assert all(e.valid_samples == 0 for e in pad_events)


def test_late_audio_after_starvation_marked_dropped() -> None:
    cfg = ReplayConfig(run_id="late-starve", session_id="s-starve")
    engine = SampleClockReplayEngine(cfg)
    summary = engine.run(
        [
            StartTurn(turn="t1", epoch=1, source_rate_hz=48_000, binding_id="b1"),
            PushSourceAudio(turn="t1", epoch=1, source_samples=7_680),
            PushMotionReady(turn="t1", epoch=1, start_sample=0, end_sample=19_200, character_revision="char-fixture-v1", basis_revision="basis-fixture-v1"),
            AdvanceToSample(9_600),  # 4 starved ticks beyond 7,680
            PushSourceAudio(turn="t1", epoch=1, source_samples=480),  # arrives strictly behind 9,600
            PushEof(turn="t1", epoch=1),
            AdvanceToSample(14_400),
        ]
    )
    assert summary.ok is True
    assert summary.starvation_events == 4
    dropped = [e for e in engine.events if e.outcome == "dropped"]
    assert len(dropped) == 1
    assert dropped[0].metadata is not None
    assert dropped[0].metadata["reason"] == "late_after_starvation"


def test_stale_epoch_and_retired_binding_rejection_fixture() -> None:
    _, summary, _ = run_named_fixture("stale_epoch_rejection", seed=7)
    assert summary.ok is True
    assert summary.final_epoch == 2
    assert summary.rejected_stale_events == 4
    assert summary.rejected_retired_binding_events == 2
    # Unconfirmed clause e1-c1 (presentation_end=19_200 > presented=8_640) must NOT enter history!
    assert summary.delivered_history == []


def test_discontinuity_and_drift_fixture() -> None:
    events, summary, _ = run_named_fixture("discontinuity_and_drift", seed=7)
    assert summary.ok is True
    assert summary.discontinuity_events == 1
    assert summary.rejected_stale_events == 1
    assert any(b["interpolation_allowed"] is False for b in summary.interpolation_barriers)
    # Verify +100 ppm drift mapping recorded on caller.capture events
    cap_events = [e for e in events if e.event == "caller.capture"]
    assert len(cap_events) == 2
    assert cap_events[0].metadata["mapped_presentation_ns"] == 1_005_000_000
    # 200 ms elapsed * +100 ppm = +20,000 ns drift
    assert cap_events[1].metadata["mapped_presentation_ns"] == 1_205_020_000


def test_worked_interruption_example_and_matched_control() -> None:
    _, yield_sum, _ = run_named_fixture("worked_interruption_yield", seed=42)
    _, keep_sum, _ = run_named_fixture("worked_interruption_keep_control", seed=42)

    assert yield_sum.ok is True
    assert keep_sum.ok is True

    pair = evaluate_worked_interruption_pair(yield_sum, keep_sum)
    assert pair["matched_pair_passed"] is True
    assert all(pair["checks"].values())

    # Exact Plan §3.2 numbers
    exp = yield_sum.interruption_exposures[0]
    assert exp["presented_sample"] == 96_000
    assert exp["sent_sample"] == 97_920
    assert exp["prepared_sample"] == 111_360
    assert exp["unsent_purged_samples"] == 13_440
    assert exp["receiver_suppressed_samples"] == 1_920

    # Negative check: if both branches kill the answer, matched-pair check MUST FAIL!
    bad_pair = evaluate_worked_interruption_pair(yield_sum, yield_sum)
    assert bad_pair["matched_pair_passed"] is False
    assert bad_pair["checks"]["keep_preserved_epoch"] is False
    assert bad_pair["checks"]["keep_delivers_tuesday"] is False


def test_revision_mismatch_is_fatal() -> None:
    events, summary, _ = run_named_fixture("revision_mismatch_fatal", seed=42)
    assert summary.ok is False
    assert summary.fatal_error is not None
    assert "revision mismatch" in summary.fatal_error.lower()
    assert summary.revision_mismatch_events == 1
    assert summary.validation["ok"] is True  # rejection event itself is schema-valid
    assert any(e.outcome == "rejected_revision_mismatch" for e in events)


def test_all_registered_fixtures_execute_cleanly() -> None:
    for name, spec in FIXTURE_REGISTRY.items():
        events, summary, _ = run_named_fixture(name, seed=99)
        assert len(events) > 0
        assert summary.validation["ok"] is True
        assert summary.ok == (not spec.expect_fatal)
