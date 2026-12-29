"""End-to-end synthetic CPU tests for offline MP4 processing, timebase/audio preservation, diagnostics, and CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import correlate

from v3.eye_surface.cli import build_parser, main as cli_main
from v3.eye_surface.contracts import CorrectionConfig
from v3.eye_surface.pipeline import (
    inspect_diagnostics,
    probe_video_metadata,
    process_video_clip,
)
from v3.tests.eye_surface.synthetic import (
    SequentialSyntheticTracker,
    SyntheticFrameSpec,
    synthesize_frame,
    write_synthetic_mp4,
)


def _decode_audio_48k_mono(path: Path) -> np.ndarray:
    pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-f",
            "f32le",
            "-",
        ]
    )
    return np.frombuffer(pcm, dtype=np.float32)


def test_offline_video_pipeline_preserves_timebase_audio_and_invariants(
    tmp_path: Path,
) -> None:
    # Build synthetic neutral master-720.png (1280x720)
    neutral_rgb, neutral_det, _ = synthesize_frame(
        SyntheticFrameSpec(frame_tag=100), width=1280, height=720
    )
    neutral_path = tmp_path / "master-720.png"
    cv2.imwrite(str(neutral_path), cv2.cvtColor(neutral_rgb, cv2.COLOR_RGB2BGR))

    # Build a 10-frame 512x512 @ 25 fps clip with 48 kHz AAC audio covering:
    # open frames, 2 smeared pre-blink frames, 2 closed blink frames, 1 untrusted frame, and reopened frames.
    specs = [
        SyntheticFrameSpec(frame_tag=0, yaw_deg=-4.0, gaze_yaw_deg=4.0),
        SyntheticFrameSpec(frame_tag=1, yaw_deg=-2.0, gaze_yaw_deg=4.0),
        SyntheticFrameSpec(frame_tag=2, yaw_deg=0.0, gaze_yaw_deg=4.0),
        SyntheticFrameSpec(
            frame_tag=3,
            yaw_deg=1.0,
            gaze_yaw_deg=4.0,
            left_aperture_scale=0.65,
            right_aperture_scale=0.65,
            smear_irises=True,
        ),
        SyntheticFrameSpec(
            frame_tag=4,
            yaw_deg=1.5,
            gaze_yaw_deg=4.0,
            left_aperture_scale=0.45,
            right_aperture_scale=0.45,
            smear_irises=True,
        ),
        SyntheticFrameSpec(frame_tag=5, left_aperture_scale=0.04, right_aperture_scale=0.04),
        SyntheticFrameSpec(frame_tag=6, left_aperture_scale=0.04, right_aperture_scale=0.04),
        SyntheticFrameSpec(frame_tag=7, corrupt_mp_pose_deg=32.0),
        SyntheticFrameSpec(frame_tag=8, yaw_deg=3.0, gaze_yaw_deg=4.0),
        SyntheticFrameSpec(frame_tag=9, yaw_deg=4.0, gaze_yaw_deg=4.0),
    ]
    frames, dets = [], []
    for sp in specs:
        rgb, det, _ = synthesize_frame(sp, width=512, height=512)
        frames.append(rgb)
        dets.append(det)

    src_mp4 = write_synthetic_mp4(
        tmp_path / "source_25fps.mp4",
        frames,
        fps_num=25,
        fps_den=1,
        video_track_timescale=12800,
        include_audio=True,
        audio_sample_rate=48_000,
    )
    src_meta = probe_video_metadata(src_mp4)
    assert src_meta.width == 512 and src_meta.height == 512
    assert src_meta.r_frame_rate == "25/1"
    assert src_meta.video_track_timescale == 12800
    assert src_meta.has_audio is True

    # Run analytic mode with dumped inspection strips on smear/blink frames
    out_dir = tmp_path / "analytic_run"
    out_mp4 = out_dir / "corrected.mp4"
    tracker = SequentialSyntheticTracker(neutral_det, dets, neutral_shape_hw=(720, 1280))
    summary = process_video_clip(
        src_mp4,
        out_mp4,
        output_dir=out_dir,
        neutral_portrait_path=neutral_path,
        tracker=tracker,
        config=CorrectionConfig(mode="analytic", verify_asset_hashes=False),
        dump_frames=[3, 4, 5, 7],
    )

    assert out_mp4.is_file()
    assert summary["frames_processed"] == 10
    assert summary["frames_untrusted_geometry"] == 1
    assert summary["untrusted_frame_indices"] == [7]
    assert summary["pre_encode_outside_eye_invariant_ok"] is True
    assert summary["pre_encode_outside_eye_changed_pixels_total"] == 0
    assert summary["timebase_preserved_ok"] is True
    assert len(summary["dumped_inspection_frames"]) == 4
    for p_str in summary["dumped_inspection_frames"]:
        assert Path(p_str).is_file()

    # Verify exact source timebase, frame count, and zero-lag stream-copied audio
    out_meta = probe_video_metadata(out_mp4)
    assert out_meta.r_frame_rate == src_meta.r_frame_rate
    assert out_meta.video_track_timescale == src_meta.video_track_timescale
    assert out_meta.nb_frames_reported == 10
    assert out_meta.has_audio is True
    src_audio = _decode_audio_48k_mono(src_mp4)
    out_audio = _decode_audio_48k_mono(out_mp4)
    assert len(src_audio) == len(out_audio)
    lag = int(correlate(out_audio, src_audio).argmax() - len(src_audio) + 1)
    assert lag == 0
    assert np.allclose(out_audio, src_audio, atol=1e-5)

    # Verify per-frame trace has exact 48 kHz integer intervals (1920 samples per 25 Hz frame)
    lines = (out_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10
    recs = [json.loads(line) for line in lines]
    for i, r in enumerate(recs):
        assert r["first_sample_48k"] == i * 1920
        assert r["end_sample_48k"] == (i + 1) * 1920
        assert r["outside_eye_changed_pixels"] == 0
    assert recs[5]["render_status"] == "passthrough_closed"
    assert recs[7]["render_status"] == "passthrough_untrusted_geometry"

    # Verify inspect subcommand & helper work cleanly on diagnostics.json
    insp = inspect_diagnostics(out_dir)
    assert insp["pre_encode_outside_eye_invariant_ok"] is True
    assert insp["timebase_preserved_ok"] is True
    assert insp["frames_untrusted_geometry"] == 1
    assert cli_main(["inspect", str(out_dir)]) == 0

    # Verify passive baseline run using the saved calibration from analytic run
    passive_dir = tmp_path / "passive_run"
    passive_mp4 = passive_dir / "baseline.mp4"
    p_tracker = SequentialSyntheticTracker(neutral_det, dets, neutral_shape_hw=(720, 1280))
    p_summary = process_video_clip(
        src_mp4,
        passive_mp4,
        output_dir=passive_dir,
        calibration_path=out_dir / "calibration.json",
        tracker=p_tracker,
        config=CorrectionConfig(mode="passive", verify_asset_hashes=False),
    )
    assert p_summary["frames_applied"] == 0
    assert p_summary["mean_inside_eye_abs_diff_u8"] == 0.0
    assert p_summary["pre_encode_outside_eye_invariant_ok"] is True
    assert p_summary["timebase_preserved_ok"] is True


    # Verify external gaze track mode on the same MP4 reusing saved calibration
    ext_track = tmp_path / "external_gaze.jsonl"
    ext_track.write_text(
        "\n".join(
            json.dumps(
                {
                    "frame_index": i,
                    "yaw_deg": -7.5,
                    "pitch_deg": 2.0,
                    "vergence_deg": 1.8,
                    "confidence": 1.0,
                }
            )
            for i in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    ext_dir = tmp_path / "external_run"
    ext_mp4 = ext_dir / "external.mp4"
    e_tracker = SequentialSyntheticTracker(neutral_det, dets, neutral_shape_hw=(720, 1280))
    e_summary = process_video_clip(
        src_mp4,
        ext_mp4,
        output_dir=ext_dir,
        calibration_path=out_dir / "calibration.json",
        gaze_track_path=ext_track,
        tracker=e_tracker,
        config=CorrectionConfig(mode="external", verify_asset_hashes=False),
    )
    assert e_summary["pre_encode_outside_eye_invariant_ok"] is True
    assert e_summary["timebase_preserved_ok"] is True
    assert e_summary["frames_untrusted_geometry"] == 1
    e_recs = [
        json.loads(line)
        for line in (ext_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert e_recs[0]["applied_gaze"]["source"] == "external"
    assert abs(e_recs[0]["applied_gaze"]["yaw_deg"] - (-7.5)) < 1e-6
    assert e_recs[7]["render_status"] == "passthrough_untrusted_geometry"

    # Verify silent video clip (no audio stream) works cleanly without crashing
    silent_src = write_synthetic_mp4(
        tmp_path / "silent_30fps.mp4",
        frames[:3],
        fps_num=30,
        fps_den=1,
        video_track_timescale=15360,
        include_audio=False,
    )
    silent_dir = tmp_path / "silent_run"
    s_tracker = SequentialSyntheticTracker(
        neutral_det, dets[:3], neutral_shape_hw=(720, 1280)
    )
    s_summary = process_video_clip(
        silent_src,
        silent_dir / "out.mp4",
        output_dir=silent_dir,
        calibration_path=out_dir / "calibration.json",
        tracker=s_tracker,
        config=CorrectionConfig(mode="analytic", verify_asset_hashes=False),
    )
    assert s_summary["output_video"]["has_audio"] is False
    assert s_summary["output_video"]["r_frame_rate"] == "30/1"
    assert s_summary["output_video"]["video_track_timescale"] == 15360
    assert s_summary["timebase_preserved_ok"] is True
    assert s_summary["pre_encode_outside_eye_invariant_ok"] is True


def test_cli_parser_covers_all_subcommands() -> None:
    parser = build_parser()
    ns_cal = parser.parse_args(["calibrate", "--out", "/tmp/cal"])
    assert ns_cal.command == "calibrate"
    ns_cor = parser.parse_args(
        [
            "correct",
            "--input",
            "/tmp/in.mp4",
            "--output",
            "/tmp/out.mp4",
            "--mode",
            "external",
            "--gaze-track",
            "/tmp/gaze.jsonl",
            "--dump-frames",
            "59-61,252,253",
        ]
    )
    assert ns_cor.command == "correct"
    assert ns_cor.mode == "external"
    ns_ins = parser.parse_args(["inspect", "/tmp/run"])
    assert ns_ins.command == "inspect"
