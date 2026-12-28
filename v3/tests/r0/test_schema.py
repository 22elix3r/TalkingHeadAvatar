"""Tests for V3 JSONL event schema, clock mapping, and stream-level invariant validation."""

from __future__ import annotations

from pathlib import Path
import pytest

from v3.eval.schema import (
    ClockMapping,
    TraceEvent,
    elapsed_mapped_ns,
    read_jsonl,
    validate_event_dict,
    validate_trace_events,
    write_jsonl,
)


def _base_audio_event(seq: int, first_s: int, end_s: int, mono_ns: int, **overrides: object) -> dict[str, object]:
    ev: dict[str, object] = {
        "schema_version": 1,
        "run": "r0-test",
        "session": "sess-1",
        "turn": "t1",
        "epoch": 1,
        "sequence": seq,
        "event": "audio.emit",
        "clock_id": "presentation-48k",
        "monotonic_ns": mono_ns,
        "trace_kind": "synthetic",
        "outcome": "ok",
        "first_sample": first_s,
        "end_sample": end_s,
        "sample_rate": 48_000,
        "valid_samples": end_s - first_s,
        "kind": "speech",
    }
    ev.update(overrides)
    return ev


def test_valid_trace_jsonl_roundtrip(tmp_path: Path) -> None:
    events = [
        TraceEvent.from_dict(_base_audio_event(1, 0, 480, 1_000_000_000)),
        TraceEvent.from_dict(_base_audio_event(2, 480, 960, 1_010_000_000)),
        TraceEvent(
            run="r0-test",
            session="sess-1",
            turn="t1",
            epoch=1,
            sequence=3,
            event="pose.update",
            clock_id="presentation-48k",
            monotonic_ns=1_015_000_000,
            trace_kind="synthetic",
            outcome="ok",
            first_sample=0,
            end_sample=1_600,
            sample_rate=48_000,
            valid_samples=1_600,
            kind="pose",
            character_revision="char-v1",
            basis_revision="basis-v1",
        ),
    ]
    out = tmp_path / "trace.jsonl"
    write_jsonl(events, out)
    loaded = read_jsonl(out)
    res = validate_trace_events(
        loaded,
        expected_character_revision="char-v1",
        expected_basis_revision="basis-v1",
    )
    assert res.ok is True
    assert res.event_count == 3
    assert res.issues == ()


def test_event_validation_rejects_bad_types_intervals_and_padding() -> None:
    # Bool disguised as int
    issues = validate_event_dict(_base_audio_event(1, 0, 480, 1_000, epoch=True))
    assert any(i.code == "invalid_nonneg_int" and i.field == "epoch" for i in issues)

    # Half-open interval reversed (end < first)
    issues = validate_event_dict(_base_audio_event(1, 960, 480, 1_000, valid_samples=0))
    assert any(i.code == "invalid_half_open_interval" for i in issues)

    # valid_samples > end_sample - first_sample
    issues = validate_event_dict(_base_audio_event(1, 0, 480, 1_000, valid_samples=481))
    assert any(i.code == "valid_samples_exceeds_interval" for i in issues)

    # Padding must have valid_samples == 0
    issues = validate_event_dict(_base_audio_event(1, 0, 480, 1_000, kind="padding", valid_samples=10))
    assert any(i.code == "padding_has_valid_samples" for i in issues)

    # Incomplete source mapping
    issues = validate_event_dict(_base_audio_event(1, 0, 480, 1_000, source_rate_hz=24_000))
    assert any(i.code == "incomplete_source_mapping" for i in issues)

    # Missing pose revision
    pose_ev = _base_audio_event(1, 0, 1_600, 1_000, event="pose.update", kind="pose")
    issues = validate_event_dict(pose_ev)
    codes = {i.code for i in issues}
    assert "missing_character_revision" in codes
    assert "missing_basis_revision" in codes

    # Fatal revision mismatch on accepted pose event
    pose_bad = _base_audio_event(
        1,
        0,
        1_600,
        1_000,
        event="pose.update",
        kind="pose",
        character_revision="char-v1",
        basis_revision="basis-wrong",
    )
    issues = validate_event_dict(
        pose_bad,
        expected_character_revision="char-v1",
        expected_basis_revision="basis-v1",
    )
    assert any(i.code == "fatal_basis_revision_mismatch" for i in issues)


def test_stream_validation_rejects_monotonic_sequence_epoch_binding_cadence_and_mixed_kind() -> None:
    # Non-monotonic clock + non-increasing sequence + audio gap
    bad_stream = [
        _base_audio_event(2, 0, 480, 2_000_000_000),
        _base_audio_event(2, 960, 1_440, 1_999_000_000),
    ]
    res = validate_trace_events(bad_stream)
    codes = {i.code for i in res.issues}
    assert res.ok is False
    assert "non_monotonic_clock" in codes
    assert "non_increasing_sequence" in codes
    assert "audio_emit_gap_or_overlap" in codes

    # Mixed synthetic & measured in same session
    mixed = [
        _base_audio_event(1, 0, 480, 1_000_000_000, trace_kind="synthetic"),
        _base_audio_event(2, 480, 960, 1_010_000_000, trace_kind="measured"),
    ]
    res_mixed = validate_trace_events(mixed)
    assert any(i.code == "mixed_trace_kind" for i in res_mixed.issues)

    # Accepted stale epoch and reused retired binding
    fencing_bad = [
        {
            "schema_version": 1,
            "run": "r",
            "session": "s",
            "turn": "t1",
            "epoch": 2,
            "sequence": 1,
            "event": "cancel.commit",
            "clock_id": "presentation-48k",
            "monotonic_ns": 1_000,
            "trace_kind": "synthetic",
            "outcome": "cancelled",
        },
        {
            "schema_version": 1,
            "run": "r",
            "session": "s",
            "turn": "t1",
            "epoch": 2,
            "sequence": 2,
            "event": "track.retire",
            "clock_id": "presentation-48k",
            "monotonic_ns": 2_000,
            "trace_kind": "synthetic",
            "outcome": "ok",
            "binding_id": "bind-old",
        },
        _base_audio_event(3, 0, 480, 3_000, run="r", session="s", epoch=1, binding_id="bind-old"),
    ]
    res_fence = validate_trace_events(fencing_bad)
    codes = {i.code for i in res_fence.issues}
    assert "stale_epoch_accepted" in codes
    assert "retired_binding_reused" in codes


def test_read_jsonl_rejects_nan_and_malformed_lines(tmp_path: Path) -> None:
    bad_nan = tmp_path / "nan.jsonl"
    bad_nan.write_text('{"schema_version": 1, "metadata": {"x": NaN}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite JSON"):
        read_jsonl(bad_nan)

    bad_arr = tmp_path / "arr.jsonl"
    bad_arr.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        read_jsonl(bad_arr)


def test_clock_mapping_drift_and_cross_clock_guard() -> None:
    # +100 ppm drift over 1 second (1_000_000_000 ns) = +100_000 ns drift
    mapping = ClockMapping(
        source_clock_id="caller-capture-16k",
        target_clock_id="presentation-48k",
        offset_ns=5_000_000,
        drift_ppm=100.0,
        uncertainty_ns=1_200_000,
        anchor_source_ns=10_000_000_000,
    )
    assert mapping.validate() == []
    mapped, unc = mapping.map_ns(11_000_000_000)
    assert mapped == 11_000_000_000 + 5_000_000 + 100_000
    assert unc == 1_200_000

    # Refuses cross-clock subtraction without mapping
    with pytest.raises(ValueError, match="unmapped cross-clock"):
        elapsed_mapped_ns("caller-capture-16k", 10_000_000_000, "presentation-48k", 11_000_000_000)

    # Succeeds with explicit mapping and returns uncertainty
    elapsed, err_unc = elapsed_mapped_ns(
        "caller-capture-16k",
        10_000_000_000,
        "presentation-48k",
        10_105_000_000,
        clock_mappings=[mapping],
    )
    assert elapsed == 100_000_000
    assert err_unc == 1_200_000
