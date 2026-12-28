"""Offline CPU end-to-end tests for v3.speech.probe CLI, trace schema, and audition outputs."""

from __future__ import annotations

import json
import wave
from pathlib import Path

from v3.speech.probe import main as probe_main


def test_probe_cli_fixture_full_suite_and_audition_bundle(tmp_path: Path) -> None:
    out_dir = tmp_path / "probe_run"
    rc = probe_main(
        [
            "--backend",
            "fixture",
            "--run-id",
            "offline_test_01",
            "--output-dir",
            str(out_dir),
            "--withhold-thresholds",
            "3,4,6,10",
            "--withhold-ms",
            "15",
            "--delayed-scale",
            "0",
            "--suite",
            "full",
        ]
    )
    assert rc == 0

    summary_path = out_dir / "summary.json"
    trace_path = out_dir / "trace.jsonl"
    manifest_path = out_dir / "audition" / "blind" / "audition_manifest.json"
    key_path = out_dir / "audition" / "unblinded_key.json"
    assert summary_path.is_file()
    assert trace_path.is_file()
    assert manifest_path.is_file()
    assert key_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["header"]["trace_kind"] == "synthetic_fixture"
    assert summary["voice_winner_claimed"] is False
    assert "approved_fictional_character_voice_prompt_and_transcript" in summary["missing_inputs"]
    assert "real_dots_model_weights_not_exercised_in_fixture_mode" in summary["missing_inputs"]

    # Check withheld continuation covers all 4 requested thresholds: 3, 4, 6, 10
    thresholds = [item["threshold_tokens"] for item in summary["withheld_continuation"]]
    assert thresholds == [3, 4, 6, 10]
    for item in summary["withheld_continuation"]:
        assert item["pcm_emitted_before_resume"] is True
        if item["threshold_tokens"] >= 4:
            assert item["useful_speech_emitted_before_resume"] is True

    # Check cold vs warm, delayed text, short replies, and cancel
    assert summary["cold_vs_warm"]["cold"]["cold_or_warm"] == "cold"
    assert summary["cold_vs_warm"]["warm"]["cold_or_warm"] == "warm"
    assert summary["delayed_utf8_numbers"]["prefix_stability_violations"] == 0
    assert len(summary["short_replies"]) == 4
    for sr in summary["short_replies"]:
        assert sr["summary"]["finish_text_calls"] == 1
        assert sr["summary"]["useful_speech_samples_48k"] > 0

    cancel = summary["cancel_and_clean_next"]
    assert cancel["finish_text_called_on_cancelled"] == 0
    assert cancel["zero_post_cancel_sink_leak"] is True
    assert cancel["stale_callback_accepted_on_cancelled"] is False
    assert cancel["stale_callback_accepted_during_next"] is False
    assert cancel["epoch_strictly_advanced"] is True
    assert cancel["timeline_contiguous_across_cancel"] is True

    from v3.eval.schema import read_jsonl, validate_trace_events

    canonical = read_jsonl(out_dir / "events.jsonl")
    assert validate_trace_events(canonical).ok
    cancel_event = next(r for r in canonical if r["event"] == "cancel.commit")
    assert cancel_event["epoch"] > cancel_event["metadata"]["cancelled_epoch"]
    assert any(r["event"] == "tts.chunk" for r in canonical)
    assert not any(r["event"] == "audio.emit" for r in canonical)

    # Verify JSONL trace schema
    rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["record_type"] == "run_header"
    assert rows[0]["trace_kind"] == "synthetic_fixture"
    events = [r for r in rows if r["record_type"] == "event"]
    assert len(events) > 20
    event_names = {e["event"] for e in events}
    assert {"utterance_start", "push_text_token", "audio_span", "first_useful_speech", "withhold_start", "withhold_resume", "eof", "cancelled", "stale_callback_rejected"}.issubset(event_names)

    # Verify audition manifest and 48 kHz mono WAVs
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["voice_winner_claimed"] is False
    assert manifest["blind_human_rating_status"] == "pending_independent_listeners"
    assert len(manifest["clips"]) >= 6
    assert "model_repo" not in manifest and "conditioning_mode" not in manifest
    for clip in manifest["clips"]:
        wav_p = manifest_path.parent / clip["wav_path"]
        assert wav_p.name == clip["blind_id"] + ".wav"
        assert wav_p.is_file()
        with wave.open(str(wav_p), "rb") as wf:
            assert wf.getframerate() == 48_000
            assert wf.getnchannels() == 1
            assert wf.getnframes() > 0


def test_probe_cli_fixture_with_24k_resampling(tmp_path: Path) -> None:
    out_dir = tmp_path / "probe_24k"
    rc = probe_main(
        [
            "--backend",
            "fixture",
            "--source-sample-rate",
            "24000",
            "--run-id",
            "offline_24k",
            "--output-dir",
            str(out_dir),
            "--withhold-thresholds",
            "3,6",
            "--withhold-ms",
            "10",
            "--delayed-scale",
            "0",
            "--suite",
            "quick",
            "--skip-audition",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["header"]["source_sample_rate_hz"] == 24_000
    assert summary["header"]["target_sample_rate_hz"] == 48_000
    warm = summary["cold_vs_warm"]["warm"]
    assert warm["total_valid_samples_48k"] == warm["total_source_samples"] * 2
