"""End-to-end synthetic CPU pipeline & CLI regression tests (audio copy, invariants, dumps, refusals)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from v3.lid_recovery.cli import build_parser, main as cli_main
from v3.lid_recovery.contracts import (
    RecoveryConfig,
    STATUS_PROTECTED_DIRECTED,
    STATUS_PROTECTED_EXPRESSIVE,
    STATUS_RECONSTRUCTED_CORE,
    STATUS_RECONSTRUCTED_SETTLE,
    STATUS_REFUSED_STALL,
    STATUS_RETAINED_UNAFFECTED,
    STATUS_RETAINED_UNFLAGGED_BLINK,
)
from v3.lid_recovery.pipeline import inspect_run, run_lid_recovery

from .synthetic import (
    SyntheticClipFrame,
    SyntheticFaceTracker,
    make_b77_like_synthetic_clip,
    write_synthetic_mp4_and_trace,
)


def test_e2e_synthetic_recover_audio_invariants_timing_and_dumps(tmp_path: Path) -> None:
    """Full synthetic MP4+AAC run verifying blink timing reduction, audio hash, invariants, and dumps."""
    specs = make_b77_like_synthetic_clip()
    video_path, trace_path, run_json_path, _, detections = write_synthetic_mp4_and_trace(
        tmp_path / "src",
        specs,
        width=256,
        height=256,
        fps=25,
        with_audio=True,
        padded_samples=320,
    )
    out_dir = tmp_path / "out"
    out_mp4 = out_dir / "corrected.mp4"

    # 1. Dry-run plan_only first
    plan_summary = run_lid_recovery(
        video_path,
        trace_path,
        output_dir=tmp_path / "plan",
        run_json_path=run_json_path,
        config=RecoveryConfig(verify_asset_hashes=False),
        plan_only=True,
        tracker=SyntheticFaceTracker(detections),
    )
    assert plan_summary["mode"] == "plan_only"
    assert plan_summary["alignment"]["aligned_ok"] is True
    assert plan_summary["blink_timing_summary"]["stalls_detected"] == 1
    assert plan_summary["blink_timing_summary"]["stalls_reconstructed"] == 1
    assert not (tmp_path / "plan" / "corrected.mp4").exists()

    # 2. Full recovery with auto inspection dumps & contact sheet
    summary = run_lid_recovery(
        video_path,
        trace_path,
        output_video=out_mp4,
        output_dir=out_dir,
        run_json_path=run_json_path,
        config=RecoveryConfig(verify_asset_hashes=False),
        auto_dump_stalls=True,
        dump_contact_sheets=True,
        tracker=SyntheticFaceTracker(detections),
    )

    assert out_mp4.is_file()
    assert summary["alignment"]["aligned_ok"] is True
    assert summary["timebase_preserved_ok"] is True

    # Audio preserved bit-for-bit via -c:a copy
    audio = summary["audio_preservation"]
    assert audio["source_has_audio"] is True
    assert audio["output_has_audio"] is True
    assert audio["audio_codec_matched"] is True
    assert audio["audio_sample_rate_matched"] is True
    assert audio["audio_stream_hash_matched"] is True
    assert audio["source_audio_stream_sha256"] == audio["output_audio_stream_sha256"]

    # Strict pre-encode pixel invariants
    inv = summary["pre_encode_invariants"]
    assert inv["all_invariants_ok"] is True
    assert inv["outside_periocular_mask_changed_pixels_total"] == 0
    assert inv["brow_zone_changed_pixels_total"] == 0
    assert inv["cheek_zone_changed_pixels_total"] == 0
    assert inv["unaffected_frames_changed_pixels_total"] == 0
    assert inv["protected_frames_changed_pixels_total"] == 0
    assert inv["refused_frames_changed_pixels_total"] == 0

    # Spontaneous blink timing reduced from 600 ms (15 frames: 16..30) to 200 ms (5 frames: 16..20),
    # while the protected directed+expressive closures (37..46, 400 ms) remain untouched!
    bt = summary["blink_timing_summary"]
    assert bt["raw_longest_near_closed_run_ms"] == pytest.approx(600.0)
    assert bt["raw_longest_spontaneous_near_closed_run_ms"] == pytest.approx(600.0)
    assert bt["reconstructed_longest_spontaneous_near_closed_run_ms"] == pytest.approx(200.0)
    assert bt["protected_longest_expressive_or_directed_run_ms"] == pytest.approx(400.0)
    assert bt["stalls_detected"] == 1
    assert bt["stalls_reconstructed"] == 1
    assert bt["stalls_refused"] == 0
    assert bt["frames_reconstructed_core"] == 10
    assert bt["frames_reconstructed_settle"] == 1
    assert bt["frames_protected_directed"] == 5
    assert bt["frames_protected_expressive"] == 5
    assert bt["frames_retained_unflagged_blink"] >= 10

    # Smooth single contiguous donor trajectory selected with zero jumps
    stall0 = summary["stalls"][0]
    assert stall0["status"] == "reconstructed"
    assert stall0["num_jumps"] == 0
    assert stall0["donor_ids"][0] == 53
    assert stall0["min_confidence"] >= 0.50

    # Verify per-frame trace statuses & exact passthrough flags
    frame_rows = [
        json.loads(line)
        for line in Path(summary["frames_trace_jsonl"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(frame_rows) == len(specs)
    # Normal unflagged blink (8..12) untouched
    for fi in range(8, 13):
        assert frame_rows[fi]["status"] == STATUS_RETAINED_UNFLAGGED_BLINK
        assert frame_rows[fi]["exact_passthrough_pre_encode"] is True
    # Natural 200ms blink dwell before stall (16..20) untouched
    for fi in range(16, 21):
        assert frame_rows[fi]["status"] == STATUS_RETAINED_UNFLAGGED_BLINK
        assert frame_rows[fi]["exact_passthrough_pre_encode"] is True
    # Reconstructed stall core (21..30) + settle (31)
    for fi in range(21, 31):
        assert frame_rows[fi]["status"] == STATUS_RECONSTRUCTED_CORE
        assert frame_rows[fi]["donor_frame"] is not None
        assert frame_rows[fi]["outside_mask_changed_pixels"] == 0
        assert frame_rows[fi]["brow_zone_changed_pixels"] == 0
        assert frame_rows[fi]["cheek_zone_changed_pixels"] == 0
    assert frame_rows[31]["status"] == STATUS_RECONSTRUCTED_SETTLE
    # Directed (37..41) and expressive (42..46) closures strictly protected
    for fi in range(37, 42):
        assert frame_rows[fi]["status"] == STATUS_PROTECTED_DIRECTED
        assert frame_rows[fi]["exact_passthrough_pre_encode"] is True
    for fi in range(42, 47):
        assert frame_rows[fi]["status"] == STATUS_PROTECTED_EXPRESSIVE
        assert frame_rows[fi]["exact_passthrough_pre_encode"] is True
    # Unaffected open frames untouched
    assert frame_rows[0]["status"] == STATUS_RETAINED_UNAFFECTED
    assert frame_rows[0]["exact_passthrough_pre_encode"] is True

    # Inspection frame strips + contact sheet dumped
    assert len(summary["dumped_inspection_frames"]) == 15  # 19..33
    assert all(Path(p).is_file() for p in summary["dumped_inspection_frames"])
    assert len(summary["dumped_contact_sheets"]) == 1
    assert Path(summary["dumped_contact_sheets"][0]).is_file()

    # inspect_run & CLI inspect subcommand work cleanly
    inspected = inspect_run(out_dir)
    assert inspected["pre_encode_invariants"]["all_invariants_ok"] is True
    assert inspected["audio_preservation"]["audio_stream_hash_matched"] is True
    assert cli_main(["inspect", str(out_dir)]) == 0


def test_e2e_fail_closed_refusal_passes_through_unmodified(tmp_path: Path) -> None:
    """When all donors have mismatched pose, stall is refused cleanly with 0 changed pixels."""
    specs = [
        # 0..3: stall at yaw=0 deg
        SyntheticClipFrame(
            yaw_deg=0.0, pitch_deg=5.0, raw_closure=1.0, cor_closure=0.65,
            raw_lid_phase="closed", cor_lid_phase="stall_recovery",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        SyntheticClipFrame(
            yaw_deg=0.0, pitch_deg=5.0, raw_closure=1.0, cor_closure=0.30,
            raw_lid_phase="closed", cor_lid_phase="stall_recovery",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        SyntheticClipFrame(
            yaw_deg=0.0, pitch_deg=5.0, raw_closure=1.0, cor_closure=0.00,
            raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        # 3..5: open/reopening frames at wildly mismatched pose (yaw=+16 deg)
        SyntheticClipFrame(
            yaw_deg=16.0, pitch_deg=5.0, raw_closure=0.60, cor_closure=0.60,
            raw_lid_phase="reopening", cor_lid_phase="reopening",
            closure_classification="spontaneous_blink", iris_occluded=True,
        ),
        SyntheticClipFrame(
            yaw_deg=16.0, pitch_deg=5.0, raw_closure=0.25, cor_closure=0.25,
            raw_lid_phase="reopening", cor_lid_phase="reopening",
            closure_classification="spontaneous_blink",
        ),
        SyntheticClipFrame(yaw_deg=16.0, pitch_deg=5.0),
    ]
    video_path, trace_path, run_json_path, _, detections = write_synthetic_mp4_and_trace(
        tmp_path / "src", specs, width=192, height=192, fps=25, with_audio=False
    )
    out_dir = tmp_path / "out_refused"
    summary = run_lid_recovery(
        video_path,
        trace_path,
        output_video=out_dir / "corrected.mp4",
        output_dir=out_dir,
        run_json_path=run_json_path,
        config=RecoveryConfig(verify_asset_hashes=False),
        tracker=SyntheticFaceTracker(detections),
    )

    assert summary["blink_timing_summary"]["stalls_detected"] == 1
    assert summary["blink_timing_summary"]["stalls_reconstructed"] == 0
    assert summary["blink_timing_summary"]["stalls_refused"] == 1
    assert summary["blink_timing_summary"]["frames_refused"] == 3
    assert summary["pre_encode_invariants"]["all_invariants_ok"] is True
    assert summary["pre_encode_invariants"]["refused_frames_changed_pixels_total"] == 0
    assert summary["status_counts"].get(STATUS_REFUSED_STALL) == 3
    assert summary["stalls"][0]["status"] == "refused"
    assert len(summary["stalls"][0]["refusal_reasons"]) >= 1


def test_e2e_two_stalls_and_strict_no_settle_mode(tmp_path: Path) -> None:
    """Verify two-stall recovery (680 ms -> 200 ms) and --no-post-stall-settle strict boundary."""
    specs = make_b77_like_synthetic_clip()
    # Extend stall 0 by 2 frames (frames 16..32 = 17 closed frames = 680 ms) and add a 2nd stall
    extra_stall = [
        # 5 frames natural blink dwell before stall 1
        *[
            SyntheticClipFrame(
                raw_closure=1.0, cor_closure=1.0, raw_lid_phase="closed", cor_lid_phase="closed",
                closure_classification="spontaneous_blink", iris_occluded=True,
                gaze_observation_accepted=False,
            )
            for _ in range(5)
        ],
        # 5 frames of Stall 1 (0.71 -> 0.38 -> 0.06 -> 0.0 -> 0.0)
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.71, raw_lid_phase="closed", cor_lid_phase="stall_recovery",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
            gaze_observation_accepted=False,
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.38, raw_lid_phase="closed", cor_lid_phase="stall_recovery",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
            gaze_observation_accepted=False,
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.06, raw_lid_phase="closed", cor_lid_phase="stall_recovery",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
            gaze_observation_accepted=False,
        ),
        SyntheticClipFrame(
            raw_closure=0.88, cor_closure=0.00, raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
            gaze_observation_accepted=False,
        ),
        SyntheticClipFrame(
            raw_closure=0.58, cor_closure=0.00, raw_lid_phase="reopening", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
            gaze_observation_accepted=False,
        ),
        # Post-stall settle lag frame (MUST stay exact passthrough when settle_post_stall_reopening=False)
        SyntheticClipFrame(
            raw_closure=0.22, cor_closure=0.22, raw_lid_phase="reopening", cor_lid_phase="open",
            closure_classification="none", stall_corrected=False,
        ),
        SyntheticClipFrame(),
    ]
    # Insert 2 more stall_core frames into Stall 0 so raw closure is 17 frames = 680 ms
    specs_2 = specs[:30] + [specs[29], specs[29]] + specs[30:] + extra_stall
    video_path, trace_path, run_json_path, _, detections = write_synthetic_mp4_and_trace(
        tmp_path / "src", specs_2, width=192, height=192, fps=25, with_audio=True
    )
    out_dir = tmp_path / "out_2stalls"
    summary = run_lid_recovery(
        video_path,
        trace_path,
        output_video=out_dir / "corrected.mp4",
        output_dir=out_dir,
        run_json_path=run_json_path,
        config=RecoveryConfig(verify_asset_hashes=False, settle_post_stall_reopening=False),
        tracker=SyntheticFaceTracker(detections),
    )
    bt = summary["blink_timing_summary"]
    assert bt["stalls_detected"] == 2
    assert bt["stalls_reconstructed"] == 2
    assert bt["stalls_refused"] == 0
    assert bt["frames_reconstructed_settle"] == 0
    assert bt["raw_longest_spontaneous_near_closed_run_ms"] == pytest.approx(680.0)
    assert bt["reconstructed_longest_spontaneous_near_closed_run_ms"] == pytest.approx(200.0)
    assert summary["pre_encode_invariants"]["all_invariants_ok"] is True
    assert summary["audio_preservation"]["audio_stream_hash_matched"] is True


def test_e2e_zero_stall_clip_exact_passthrough(tmp_path: Path) -> None:
    """Clip with only normal blinks and protected closures passes every frame through unmodified."""
    specs = [
        SyntheticClipFrame(),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=1.0, raw_lid_phase="closed", cor_lid_phase="closed",
            closure_classification="spontaneous_blink", iris_occluded=True,
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.96, raw_lid_phase="closed", cor_lid_phase="sustained_expressive",
            closure_classification="directed_sustained", directed_sustained_closure=True, iris_occluded=True,
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.90, raw_lid_phase="closed", cor_lid_phase="sustained_expressive",
            closure_classification="observed_expressive", expressive_closure_score=0.75, iris_occluded=True,
        ),
        SyntheticClipFrame(),
    ]
    video_path, trace_path, run_json_path, _, detections = write_synthetic_mp4_and_trace(
        tmp_path / "src", specs, width=192, height=192, fps=25, with_audio=False
    )
    out_dir = tmp_path / "out_clean"
    summary = run_lid_recovery(
        video_path,
        trace_path,
        output_video=out_dir / "corrected.mp4",
        output_dir=out_dir,
        run_json_path=run_json_path,
        config=RecoveryConfig(verify_asset_hashes=False),
        tracker=SyntheticFaceTracker(detections),
    )
    assert summary["blink_timing_summary"]["stalls_detected"] == 0
    assert summary["blink_timing_summary"]["frames_reconstructed_total"] == 0
    assert summary["pre_encode_invariants"]["all_invariants_ok"] is True


def test_cli_parser_accepts_recover_plan_and_inspect() -> None:
    parser = build_parser()
    a1 = parser.parse_args(
        [
            "recover",
            "--input",
            "in.mp4",
            "--ocular-trace",
            "ocular_25hz.jsonl",
            "--output",
            "out.mp4",
            "--dump-frames",
            "auto",
            "--no-post-stall-settle",
        ]
    )
    assert a1.command == "recover"
    assert a1.no_post_stall_settle is True
    assert a1.dump_frames == "auto"

    a2 = parser.parse_args(
        [
            "plan",
            "--input",
            "in.mp4",
            "--ocular-trace",
            "ocular_25hz.jsonl",
            "--out-dir",
            "plan_dir",
        ]
    )
    assert a2.command == "plan"

    a3 = parser.parse_args(["inspect", "plan_dir"])
    assert a3.command == "inspect"
