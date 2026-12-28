"""Offline CPU tests for 48 kHz sample clock, 45s timeline, interruption continuity & ceiling runner."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from v3.bench.ceiling import (
    CEILING_TOTAL_FRAMES,
    INTERRUPTION_FRAME_ID,
    build_45s_performance_timeline,
    generate_synthetic_audio_cue_wav,
    run_ceiling_experiment,
)
from v3.portrait.contracts import (
    EVIDENCE_FIXTURE_ANALYTIC,
    KinematicLimits,
    PoseBounds,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
    VIDEO_FPS,
    frame_sample_interval,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = REPO_ROOT / "v3/character/manifest.json"


def test_48khz_half_open_intervals_and_45s_timeline_contract(tmp_path: Path) -> None:
    assert SAMPLES_PER_FRAME == 1600
    assert CEILING_TOTAL_FRAMES == 1350
    for f in range(10):
        s0, s1 = frame_sample_interval(f)
        assert s1 - s0 == 1600
        if f > 0:
            prev0, prev1 = frame_sample_interval(f - 1)
            assert prev1 == s0

    pb = PoseBounds(-12.0, 12.0, -7.0, 7.0, -5.0, 5.0)
    lim = KinematicLimits()
    timeline = build_45s_performance_timeline(
        character_revision="rev-test",
        basis_revision="basis-test",
        pose_bounds=pb,
        kinematic_limits=lim,
    )
    assert len(timeline) == 1350

    # All frames strictly obey pose bounds
    for st in timeline:
        assert pb.contains(st.yaw_deg, st.pitch_deg, st.roll_deg)

    # 0-10s quiet listening: zero jaw opening, active blinks/gaze/breathing
    listening = timeline[: 10 * VIDEO_FPS]
    assert max(st.controls["jaw"] for st in listening) == 0.0
    assert max(st.controls["blink_l"] for st in listening) > 0.8
    assert max(abs(st.controls["gaze_x"]) for st in listening) > 0.35

    # 15-30s articulation showcase: bilabial seals, open vowels, rounded /u/, labiodental /f/
    artic = timeline[15 * VIDEO_FPS : 30 * VIDEO_FPS]
    assert max(st.controls["seal"] for st in artic) >= 0.9
    assert max(st.controls["jaw"] for st in artic) >= 0.8
    assert max(st.controls["round"] for st in artic) >= 0.9
    assert max(st.controls["labiodental"] for st in artic) >= 0.9

    # No step to the first yaw cue or rebound after it. Keep the full sweep.
    yaw = np.array([st.yaw_deg for st in timeline])
    assert yaw[450] == pytest.approx(-8)
    assert np.all(np.diff(yaw[450:556]) >= -1e-6)
    assert np.max(np.abs(np.diff(yaw[420:450]))) * VIDEO_FPS < 22
    assert yaw.min() <= -11.4 and yaw.max() >= 11.4
    assert np.all(np.diff(yaw[900:916]) >= -1e-6)

    # Interruption at frame 915: epoch increments 1 -> 2, smooth head pose, rapid oral settle
    pre = timeline[INTERRUPTION_FRAME_ID - 1]
    at_int = timeline[INTERRUPTION_FRAME_ID]
    after_200ms = timeline[INTERRUPTION_FRAME_ID + 6]
    assert pre.epoch == 1 and at_int.epoch == 2
    assert abs(at_int.yaw_deg - pre.yaw_deg) <= lim.max_yaw_vel_deg_s / VIDEO_FPS + 1e-5
    assert pre.controls["jaw"] > 0.5
    assert after_200ms.controls["jaw"] < 0.05

    # Synthetic 48 kHz cue audio exact length & interruption marker
    wav_path = tmp_path / "cue.wav"
    info = generate_synthetic_audio_cue_wav(timeline, wav_path)
    assert info["total_samples"] == 1350 * 1600
    assert info["sample_rate_hz"] == SAMPLE_RATE_HZ
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getframerate() == 48000
        assert wf.getnframes() == 2_160_000
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    # Interruption marker energy present right at sample 1,464,000
    int_s0 = INTERRUPTION_FRAME_ID * SAMPLES_PER_FRAME
    assert float(np.max(np.abs(pcm[int_s0 : int_s0 + 960]))) > 4000.0


def test_ceiling_runner_fails_without_vetted_portrait_and_runs_cleanly_in_fixture_mode(tmp_path: Path) -> None:
    # Force a missing pack even if the developer has installed a vetted one.
    manifest = json.loads(MANIFEST_PATH.read_text())
    manifest["vetted_by_human"] = False
    manifest["portrait_model"]["weights_source"]["local_root"] = str(tmp_path / "no_weights")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="V3 R1 preflight failed"):
        run_ceiling_experiment(
            manifest_path=manifest_path,
            repo_root=REPO_ROOT,
            out_dir=tmp_path / "should_fail",
            allow_synthetic_fixture=False,
            analytic_only=False,
            total_frames=30,
        )

    # 2. Offline analytic fixture run produces 5x5 grid, H.264 silent+voiced, raw vs H.264 panels, JSONL trace & report
    out_dir = tmp_path / "ceiling_offline"
    report = run_ceiling_experiment(
        manifest_path=manifest_path,
        repo_root=REPO_ROOT,
        out_dir=out_dir,
        allow_synthetic_fixture=True,
        analytic_only=True,
        device="cpu",
        total_frames=60,
        prefer_nvenc=False,
        skip_video_encode=False,
        run_oral_ablation=True,
    )
    assert report["evidence_class"] == EVIDENCE_FIXTURE_ANALYTIC
    assert report["qualifying_visual_pass"] is False
    assert report["gates"]["vetted_fictional_portrait_present"] == "OPEN_MISSING_VETTED_PORTRAIT"
    assert report["gates"]["human_visual_ceiling_review"] == "OPEN_REQUIRES_VETTED_PORTRAIT_AND_HUMAN_REVIEW"
    assert report["source_feature_cache"]["extract_feature_calls"] == 1
    assert report["geometry_and_stability"]["pose_bound_violations"] == 0
    assert report["artifacts"]["grid"]["num_cells"] == 25
    assert Path(report["artifacts"]["grid"]["grid_5x5_full720p"]).is_file()
    assert Path(report["artifacts"]["grid"]["grid_5x5_crops"]).is_file()
    assert Path(report["artifacts"]["grid"]["grid_bounds_and_f"]).is_file()
    assert Path(report["artifacts"]["oral_interior_ablation"]["path"]).is_file()
    assert report["artifacts"]["oral_interior_ablation"]["stats"]["seal_m"]["oral_on_alpha"] == 0.0
    assert report["artifacts"]["oral_interior_ablation"]["stats"]["open_a"]["oral_on_alpha"] > 0.5
    assert Path(report["artifacts"]["silent_mp4"]).is_file()
    assert Path(report["artifacts"]["voiced_cue_mp4"]).is_file()
    assert len(report["artifacts"]["compression_comparison"]["keyframes"]) >= 1

    from v3.eval.schema import read_jsonl, validate_trace_events

    events = read_jsonl(out_dir / "events.jsonl")
    assert validate_trace_events(events).ok
    assert len(events) == 60 and events[-1]["end_sample"] == 60 * 1600
    assert events[0]["trace_kind"] == "synthetic"
    assert report["timing_ms"]["producer_gap_count"] == 59
    assert report["timing_ms"]["presentation_deadlines_measured"] is False
    assert report["gates"]["weights_sha256_and_safe_load"] == "OPEN"

    # Verify JSONL trace schema compliance
    trace_lines = (out_dir / "trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(trace_lines) == 60
    first = json.loads(trace_lines[0])
    last = json.loads(trace_lines[-1])
    for req_field in (
        "run", "session", "turn", "epoch", "seq", "event", "clock_id", "monotonic_ns",
        "capture_sample", "source_sample_start", "source_sample_end", "rate_hz",
        "media_pts", "frame_id", "queue_age_ns", "service_ns", "uncertainty_ns", "outcome",
        "synthetic_or_measured", "evidence_class", "character_revision", "basis_revision", "units",
    ):
        assert req_field in first
    assert first["source_sample_start"] == 0
    assert first["source_sample_end"] == 1600
    assert last["source_sample_start"] == 59 * 1600
    assert last["source_sample_end"] == 60 * 1600
