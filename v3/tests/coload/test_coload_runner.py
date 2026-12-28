"""Offline CPU end-to-end tests for v3.bench.coload CLI, alternating order, overlap, and trace validation."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from v3.bench.coload import main as coload_main
from v3.eval.schema import read_jsonl, validate_trace_events

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = REPO_ROOT / "v3/character/manifest.json"


def test_coload_real_mode_fails_closed_when_assets_missing(tmp_path: Path) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["vetted_by_human"] = False
    manifest["portrait_model"]["weights_source"]["local_root"] = str(tmp_path / "missing_weights")
    bad_manifest = tmp_path / "manifest.json"
    bad_manifest.write_text(json.dumps(manifest), encoding="utf-8")

    rc = coload_main(
        [
            "--manifest",
            str(bad_manifest),
            "--prompt-audio",
            str(tmp_path / "missing.wav"),
            "--out-dir",
            str(tmp_path / "out_fail"),
            "--repeats",
            "1",
            "--frames",
            "10",
        ]
    )
    assert rc == 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")
def test_coload_fixture_end_to_end_alternating_passes_overlap_and_validated_events(tmp_path: Path) -> None:
    out_dir = tmp_path / "coload_fixture_e2e"
    rc = coload_main(
        [
            "--fixture",
            "--run-id",
            "cpu-e2e-test",
            "--out-dir",
            str(out_dir),
            "--frames",
            "18",
            "--coload-max-frames",
            "90",
            "--encoder-warmup-frames",
            "2",
            "--tts-utterances",
            "2",
            "--delayed-scale",
            "0",
            "--inter-turn-pause-ms",
            "10",
            "--coload-tts-delay-ms",
            "50",
            "--fixture-tts-step-sleep-s",
            "0.015",
            "--repeats",
            "2",
            "--cooldown-s",
            "0",
            "--sample-interval-ms",
            "50",
        ]
    )
    assert rc == 0

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    # Synthetic fixture must NEVER claim a qualifying pass or measured GPU evidence
    assert summary["trace_kind"] == "synthetic"
    assert summary["qualifying_coload_pass"] is False
    assert "synthetic_cpu_fixture_run_no_real_gpu_liveportrait_nvenc_or_dots_measured" in summary["missing_evidence"]

    # Alternating order verified across 2 passes
    sched = summary["configuration"]["schedule"]
    assert [(s["pass"], s["condition"]) for s in sched] == [
        (1, "isolated_video"),
        (1, "isolated_tts"),
        (1, "coload"),
        (2, "coload"),
        (2, "isolated_tts"),
        (2, "isolated_video"),
    ]

    # All integrity checks pass
    assert summary["checks"]["all_canonical_events_validated"] is True
    assert summary["checks"]["all_coload_passes_had_actual_overlap"] is True
    assert summary["checks"]["all_video_frames_completed_at_encoder"] is True
    assert summary["checks"]["all_tts_timelines_contiguous"] is True

    # Verify each condition preserved raw traces and validated R0 events.jsonl
    coload_conds = [c for c in summary["conditions"] if c["condition"] == "coload"]
    assert len(coload_conds) == 2
    for cond in coload_conds:
        assert Path(cond["device_trace_jsonl"]).is_file()
        assert Path(cond["video"]["video_frames_jsonl"]).is_file()
        assert Path(cond["video"]["trace_jsonl"]).is_file()
        assert Path(cond["video"]["events_jsonl"]).is_file()
        assert Path(cond["tts"]["trace_jsonl"]).is_file()
        assert Path(cond["tts"]["events_jsonl"]).is_file()
        assert Path(cond["tts"]["tts_utterances_json"]).is_file()

        # Re-validate both canonical events.jsonl directly with R0 schema validator
        v_events = read_jsonl(Path(cond["video"]["events_jsonl"]))
        t_events = read_jsonl(Path(cond["tts"]["events_jsonl"]))
        assert validate_trace_events(v_events).ok
        assert validate_trace_events(t_events).ok
        assert v_events[0]["trace_kind"] == "synthetic"
        assert t_events[0]["trace_kind"] == "synthetic"

        # Verify actual overlap happened in wall time
        ov = cond["overlap"]
        assert ov["has_actual_overlap"] is True
        assert ov["window_overlap_ms"] > 0.0
        assert ov["active_compute_overlap_ms"] > 0.0
        assert ov["frames_overlapping_tts_utterance"] > 0

        # Verify pipe enqueue and completed encoder output are both recorded separately
        v_raw = read_jsonl(Path(cond["video"]["video_frames_jsonl"]))
        assert len(v_raw) >= 18
        for rec in v_raw:
            assert rec["pipe_enqueued_ns"] is not None
            assert rec["encode_done_ns"] is not None
            assert rec["encode_done_ns"] >= rec["pipe_write_start_ns"]
            assert rec["encoded_bytes"] > 0

    assert "pass_1" in summary["per_pass_comparisons"]
    assert "pass_2" in summary["per_pass_comparisons"]
