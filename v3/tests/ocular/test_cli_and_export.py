"""Synthetic CPU unit tests for CLI export, R0 trace validation, Pro take loading, and directives."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from v3.eval.schema import read_jsonl as read_r0_jsonl, validate_trace_events
from v3.ocular.cli import main as cli_main
from v3.ocular.contracts import (
    DEFAULT_CHARACTER_REVISION,
    NATIVE_TICK_48K,
    OCULAR_BASIS_REVISION,
    OcularDirective,
    RENDER_TICK_48K,
    read_ocular_samples_jsonl,
    write_ocular_jsonl,
)
from v3.ocular.export import export_pro_take, load_pro_take_metadata
from v3.ocular.observer import OcularObserver, RawLandmarkFrame
from v3.ocular.resampler import resample_track_25_to_30
from v3.tests.ocular.test_controller import make_obs
from v3.tests.ocular.test_observer import _render_synthetic_eye_rgb, make_synthetic_landmarks


class _SyntheticVideoDetector:
    """Pure CPU mock LandmarkDetector implementing the LandmarkDetector protocol."""

    backend_name = "synthetic_test_detector"
    model_sha256 = "a" * 64

    def __init__(self, frames: list[RawLandmarkFrame]) -> None:
        self._frames = frames
        self._idx = 0

    def detect_rgb(self, rgb_u8: np.ndarray) -> RawLandmarkFrame:
        del rgb_u8
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame

    def close(self) -> None:
        return None


def test_cli_from_observations_exports_25hz_30hz_and_passes_r0_validation(tmp_path: Path) -> None:
    obs_path = tmp_path / "observations.jsonl"
    dir_path = tmp_path / "directives.json"
    out_dir = tmp_path / "out"

    # Build 35 synthetic observations:
    # - frames 0..4: open
    # - frames 5..21: 680 ms false stall (17 frames)
    # - frames 22..34: open with a speech cancellation at frame 26 and a directed sustained closure at 28..33
    obs = []
    for i in range(35):
        ep = 0 if i < 26 else 1
        cl = 0.84 if 5 <= i < 22 else 0.0
        obs.append(make_obs(i, closure=cl, yaw_deg=4.0, epoch=ep))
    # Insert one late stale-epoch observation right after the epoch-1 transition
    obs.insert(27, make_obs(26, closure=0.0, yaw_deg=-20.0, epoch=0))
    write_ocular_jsonl(obs, obs_path)

    directives_payload = {
        "directives": [
            OcularDirective(
                directive_id="directed_hold",
                epoch=1,
                speech_coupled=False,
                sustained_closure=True,
                target_closure=0.95,
                start_sample_48k=28 * NATIVE_TICK_48K,
                end_sample_48k=33 * NATIVE_TICK_48K,
                reason="directed_test_hold",
            ).to_dict()
        ],
        "cancellations": [
            {"cutoff_sample_48k": 26 * NATIVE_TICK_48K, "new_epoch": 1}
        ],
    }
    dir_path.write_text(json.dumps(directives_payload, indent=2), encoding="utf-8")

    rc = cli_main(
        [
            "--from-observations",
            str(obs_path),
            "--directives",
            str(dir_path),
            "--trace-kind",
            "synthetic",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    for fname in (
        "ocular_25hz.jsonl",
        "ocular_30hz.jsonl",
        "events_25hz.jsonl",
        "events_30hz.jsonl",
        "summary.json",
    ):
        assert (out_dir / fname).is_file(), f"Missing exported file {fname}"

    samples_25 = read_ocular_samples_jsonl(out_dir / "ocular_25hz.jsonl")
    samples_30 = read_ocular_samples_jsonl(out_dir / "ocular_30hz.jsonl")
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

    assert len(samples_25) == 36
    assert summary["counts"]["frames_25hz_accepted"] == 35
    assert summary["counts"]["frames_25hz_rejected_stale_epoch"] == 1
    assert summary["counts"]["frames_30hz"] == 42  # 35 * 1920 / 1600 = 42.0 exact
    assert len(samples_30) == 42
    assert summary["eyelids_raw_vs_corrected"]["false_stall_events"] == 1
    assert summary["eyelids_raw_vs_corrected"]["raw_longest_near_closed_run_ms"] == 680.0
    assert summary["eyelids_raw_vs_corrected"]["corrected_longest_spontaneous_near_closed_run_ms"] <= 240.0
    assert summary["eyelids_raw_vs_corrected"]["directed_sustained_closure_frames_25hz"] == 5
    assert summary["r0_validation"]["events_25hz_ok"] is True
    assert summary["r0_validation"]["events_30hz_ok"] is True

    # Independently verify exported R0 traces with v3.eval.schema.validate_trace_events
    ev25 = read_r0_jsonl(out_dir / "events_25hz.jsonl")
    res25 = validate_trace_events(
        ev25,
        expected_character_revision=DEFAULT_CHARACTER_REVISION,
        expected_basis_revision=OCULAR_BASIS_REVISION,
        video_cadence_samples=NATIVE_TICK_48K,
    )
    assert res25.ok, res25.issues

    ev30 = read_r0_jsonl(out_dir / "events_30hz.jsonl")
    res30 = validate_trace_events(
        ev30,
        expected_character_revision=DEFAULT_CHARACTER_REVISION,
        expected_basis_revision=OCULAR_BASIS_REVISION,
        video_cadence_samples=RENDER_TICK_48K,
    )
    assert res30.ok, res30.issues


def test_pro_take_metadata_and_synthetic_video_export(tmp_path: Path) -> None:
    take_dir = tmp_path / "synthetic_take"
    take_dir.mkdir()
    video_path = take_dir / "take.mp4"

    # Write a tiny 10-frame synthetic 64x64 MP4 on CPU (no real media!)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 25.0, (64, 64))
    assert writer.isOpened()
    for i in range(10):
        frame = np.full((64, 64, 3), 120 + i * 5, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    run_json = {
        "run": "pro-synthetic-01",
        "model": "SoulX-FlashHead Pro",
        "src": "8ca0f753181ec972eb6eff8455638f0878a74317",
        "seed": 77,
        "voice": "b",
        "frames": 10,
        "fps": 25,
        "padded_samples": 320,  # 10*1920 - 320 = 18,880 valid samples -> 12 frames @ 30 Hz (last valid=1280)
        "chunks": [{"first": 0, "frames": 5}, {"first": 5, "frames": 5}],
    }
    (take_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")
    (take_dir / "events.jsonl").write_text(
        json.dumps(
            {
                "session": "flashhead-pro",
                "character_revision": "banana01-gemini-v1",
                "basis_revision": "flashhead-pro-74d81686a7bd",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    meta = load_pro_take_metadata(take_dir)
    assert meta.run == "pro-synthetic-01"
    assert meta.character_revision == "banana01-gemini-v1"
    assert meta.source_basis_revision == "flashhead-pro-74d81686a7bd"
    assert meta.chunk_starts == (0, 5)
    assert meta.padded_samples_48k == 320

    # Synthetic landmarks across 10 frames with a 2-frame blink at frames 4..5 (crossing chunk boundary!)
    synth_frames = [
        make_synthetic_landmarks(
            left_aperture_norm=(0.020 if i in (4, 5) else 0.108),
            right_aperture_norm=(0.020 if i in (4, 5) else 0.108),
            left_gaze_yaw_deg=3.0,
            right_gaze_yaw_deg=7.2,
        )
        for i in range(10)
    ]
    det = _SyntheticVideoDetector(synth_frames)
    out_dir = tmp_path / "exported"
    summary = export_pro_take(
        meta,
        det,
        out_dir,
        trace_kind="synthetic",
        landmarker_path="synthetic-mock",
    )
    assert summary["counts"]["frames_25hz_accepted"] == 10
    assert summary["clock"]["total_valid_samples_48k"] == 10 * NATIVE_TICK_48K - 320
    assert summary["counts"]["frames_30hz"] == 12
    assert summary["r0_validation"]["events_25hz_ok"] is True
    assert summary["r0_validation"]["events_30hz_ok"] is True

    s25 = read_ocular_samples_jsonl(out_dir / "ocular_25hz.jsonl")
    assert s25[5].is_group_boundary is True
    assert s25[5].group_index == 1
    assert s25[-1].valid_samples_48k == NATIVE_TICK_48K - 320

    s30 = read_ocular_samples_jsonl(out_dir / "ocular_30hz.jsonl")
    assert s30[-1].valid_samples_48k == 1280


def test_end_to_end_observer_controller_resampler_blocks_pre_blink_smeared_iris() -> None:
    """Synthetic RGB + landmark pipeline blocks 2-frame smeared iris right before a blink at a group boundary."""
    import math
    from v3.ocular.controller import OcularController

    observer = OcularObserver()
    controller = OcularController()
    observations = []
    # 12 clean open frames at (+4 deg, -1 deg), then 2 smeared frames at group boundary (12, 13)
    # with blurred RGB + distorted iris ring + wild -15 deg deflection, then 4 closed blink frames, then 6 open
    for i in range(24):
        if i in (12, 13):
            raw = make_synthetic_landmarks(
                left_gaze_yaw_deg=-17.0,
                right_gaze_yaw_deg=-13.0,
                left_gaze_pitch_deg=6.0,
                right_gaze_pitch_deg=-6.0,
                left_aperture_norm=0.095,
                right_aperture_norm=0.095,
                iris_ring_scale_x=1.7,
                iris_ring_scale_y=0.5,
            )
            rgb = _render_synthetic_eye_rgb(raw, blur_ksize=15)
        elif 14 <= i <= 17:
            raw = make_synthetic_landmarks(
                left_gaze_yaw_deg=1.8,
                right_gaze_yaw_deg=6.2,
                left_gaze_pitch_deg=-1.0,
                right_gaze_pitch_deg=-1.0,
                left_aperture_norm=0.020,
                right_aperture_norm=0.020,
            )
            rgb = _render_synthetic_eye_rgb(raw)
        else:
            raw = make_synthetic_landmarks(
                left_gaze_yaw_deg=1.8,
                right_gaze_yaw_deg=6.2,
                left_gaze_pitch_deg=-1.0,
                right_gaze_pitch_deg=-1.0,
                left_aperture_norm=0.108,
                right_aperture_norm=0.108,
            )
            rgb = _render_synthetic_eye_rgb(raw)

        observations.append(
            observer.observe(
                raw,
                frame_index=i,
                first_sample_48k=i * NATIVE_TICK_48K,
                end_sample_48k=(i + 1) * NATIVE_TICK_48K,
                group_index=0 if i < 12 else 1,
                group_frame_offset=i if i < 12 else i - 12,
                is_group_boundary=(i == 12),
                monotonic_ns=(i * NATIVE_TICK_48K * 1_000_000_000) // 48000,
                rgb_u8=rgb,
            )
        )

    s25 = controller.process_sequence(observations)
    s30 = resample_track_25_to_30(s25)

    # Smeared frames 12-13 flagged smeared & rejected without breaking lid_edge_confidence
    for idx in (12, 13):
        assert s25[idx].raw.left_iris_smeared is True
        assert s25[idx].confidence.lid_edge_confidence > 0.85
        assert s25[idx].confidence.gaze_observation_accepted is False

    # Fixation stays within 0.25 deg of (+4.0 deg, -1.0 deg) on EVERY 25 Hz and 30 Hz sample!
    for s in s25:
        assert abs(math.degrees(s.corrected.version_yaw_rad) - 4.0) < 0.25
        assert abs(math.degrees(s.corrected.version_pitch_rad) - (-1.0)) < 0.25
    for s in s30:
        assert abs(math.degrees(s.corrected.version_yaw_rad) - 4.0) < 0.25
        assert abs(math.degrees(s.corrected.version_pitch_rad) - (-1.0)) < 0.25


def test_b_seed77_synthetic_failure_modes_end_to_end_calibration_stalls_and_saccades(
    tmp_path: Path,
) -> None:
    """End-to-end synthetic regression mirroring all b_77_512 failure modes without real media."""
    import math
    from v3.ocular.contracts import ClosureClassification, HeadPoseV3, LidPhase
    from v3.ocular.export import export_ocular_bundle

    observer = OcularObserver()
    neutral_bs = {
        "eyeSquintLeft": 0.28,
        "eyeSquintRight": 0.28,
        "cheekSquintLeft": 0.04,
        "cheekSquintRight": 0.04,
        "browDownLeft": 0.20,
        "browDownRight": 0.20,
        "browInnerUp": 0.15,
        "eyeBlinkLeft": 0.03,
        "eyeBlinkRight": 0.03,
    }
    plain_blink_bs = dict(
        neutral_bs,
        eyeSquintLeft=0.78,
        eyeSquintRight=0.78,
        eyeBlinkLeft=0.95,
        eyeBlinkRight=0.95,
    )

    # 96-frame (3.84 s) synthetic 25 Hz take with persistent +2.0 mm caruncle origin bias (~0.21 rad mismatch):
    # - frames  0..11: open neutral fixation at +2.0 deg yaw (0..3 warmup, 4..11 calibrated!)
    # - frames 12..15: normal 160 ms spontaneous blink with passive MediaPipe eyeSquint=0.78
    # - frames 20..36: 680 ms flat stall with passive eyeSquint=0.78 + spurious lone brow furrow (MUST stall-recover!)
    # - frames 42..50: clean +9 deg conjugate saccade from +2 deg to +11 deg (MUST fire saccade!)
    # - frames 56..57: group-boundary smeared iris glitch at frame 56 (2*28) right before blink 58..61
    # - frames 66..78: genuine Duchenne cheek-squint sustained closure (MUST stay protected!)
    # - frames 82..91: open neutral raw eyes under explicit directed sustained closure (MUST stay protected!)
    observations = []
    for i in range(96):
        ap = 0.104
        yaw = 2.0 if i < 42 else 11.0
        pitch = -4.0
        bs = dict(neutral_bs)
        cheek_lift = 0.0
        lower_lift = 0.0
        brow_drop = 0.0
        ring_sx, ring_sy = 1.0, 1.0
        blur_k = 0

        if 12 <= i <= 15:
            ap = 0.008 if i in (12, 13, 14) else 0.060
            bs = dict(plain_blink_bs)
        elif 20 <= i <= 36:
            ap = 0.006
            brow_drop = 0.035  # spurious lone furrow during flat 680 ms stall
            bs = dict(plain_blink_bs, browDownLeft=0.72, browDownRight=0.72)
        elif i in (56, 57):
            # Pre-blink group-boundary smear with distorted ring & wild deflection
            yaw = -14.0
            ring_sx, ring_sy = 1.75, 0.45
            blur_k = 13
        elif 58 <= i <= 61:
            ap = 0.008 if i < 61 else 0.062
            bs = dict(plain_blink_bs)
        elif 66 <= i <= 78:
            ap = 0.010
            cheek_lift = 0.042
            lower_lift = 0.018
            bs = dict(plain_blink_bs, cheekSquintLeft=0.65, cheekSquintRight=0.65)

        raw = make_synthetic_landmarks(
            head_pose=HeadPoseV3(yaw_deg=-1.0, pitch_deg=5.0, roll_deg=0.2),
            left_gaze_yaw_deg=yaw - 2.15,
            right_gaze_yaw_deg=yaw + 2.15,
            left_gaze_pitch_deg=pitch,
            right_gaze_pitch_deg=pitch,
            left_aperture_norm=ap,
            right_aperture_norm=ap,
            iris_ring_scale_x=ring_sx,
            iris_ring_scale_y=ring_sy,
            cheek_lift_norm=cheek_lift,
            lower_lid_lift_norm=lower_lift,
            brow_drop_norm=brow_drop,
            origin_x_offset_m=0.0020,
            blendshapes=bs,
        )
        rgb = _render_synthetic_eye_rgb(raw, blur_ksize=blur_k)
        observations.append(
            observer.observe(
                raw,
                frame_index=i,
                first_sample_48k=i * NATIVE_TICK_48K,
                end_sample_48k=(i + 1) * NATIVE_TICK_48K,
                group_index=i // 28,
                group_frame_offset=i % 28,
                is_group_boundary=(i > 0 and i % 28 == 0),
                monotonic_ns=(i * NATIVE_TICK_48K * 1_000_000_000) // 48000,
                rgb_u8=rgb,
            )
        )

    directed_beat = OcularDirective(
        directive_id="quiet_intentional_beat",
        epoch=0,
        speech_coupled=False,
        sustained_closure=True,
        target_closure=0.95,
        start_sample_48k=82 * NATIVE_TICK_48K,
        end_sample_48k=92 * NATIVE_TICK_48K,
        reason="intentional_pensive_closure",
    )
    out_dir = tmp_path / "b77_synth_out"
    summary = export_ocular_bundle(
        observations,
        out_dir,
        run="synth-b77-regression",
        session="synth-session",
        trace_kind="synthetic",
        directives=[directed_beat],
    )

    s25 = read_ocular_samples_jsonl(out_dir / "ocular_25hz.jsonl")
    s30 = read_ocular_samples_jsonl(out_dir / "ocular_30hz.jsonl")
    assert len(s25) == 96
    assert len(s30) > 96
    assert summary["r0_validation"]["events_25hz_ok"] is True
    assert summary["r0_validation"]["events_30hz_ok"] is True

    # 1. Warmup frames 0..3: rejected with honest 0.0 gaze_control_confidence (NOT 0.986!)
    for idx in range(4):
        assert s25[idx].confidence.gaze_observation_accepted is False
        assert s25[idx].confidence.gaze_control_confidence == 0.0
        assert s25[idx].raw.left_iris_smeared is False

    # 2. Calibrated open gaze accepted with conservative confidence (< 0.90) & saccades fire!
    assert summary["gaze_and_iris"]["gaze_observations_accepted_25hz"] >= 32
    assert summary["gaze_and_iris"]["saccade_count"] >= 1
    assert summary["gaze_and_iris"]["peak_corrected_gaze_vel_deg_s"] > 80.0
    assert 0.55 <= s25[8].confidence.gaze_control_confidence <= 0.88
    assert math.degrees(s25[48].corrected.version_yaw_rad) == pytest.approx(11.0, abs=0.5)

    # 3. Group-boundary smeared frames 56..57 rejected without pulling fixation off +11 deg
    for idx in (56, 57):
        assert s25[idx].confidence.gaze_observation_accepted is False
        assert s25[idx].raw.left_iris_smeared is True
        assert math.degrees(s25[idx].corrected.version_yaw_rad) == pytest.approx(11.0, abs=0.5)

    # 4. Normal 160 ms blink at 12..15 stays SPONTANEOUS_BLINK (not expressive, not stall!)
    assert s25[13].corrected.closure_classification == ClosureClassification.SPONTANEOUS_BLINK
    assert not any(s.corrected.stall_corrected for s in s25[12:18])

    # 5. 680 ms flat stall with spurious furrow at 20..36 triggers STALL_RECOVERY (<= 240 ms closed!)
    assert summary["eyelids_raw_vs_corrected"]["false_stall_events"] == 1
    assert summary["eyelids_raw_vs_corrected"]["corrected_longest_spontaneous_near_closed_run_ms"] <= 240.0
    assert any(s.corrected.lid_phase == LidPhase.STALL_RECOVERY for s in s25[20:37])

    # 6. Genuine Duchenne closure (66..78) & explicit directed closure (82..91) remain protected!
    assert s25[72].corrected.lid_phase == LidPhase.SUSTAINED_EXPRESSIVE
    assert s25[72].corrected.closure_classification == ClosureClassification.OBSERVED_EXPRESSIVE
    assert s25[72].corrected.left_lid_closure >= 0.80
    assert s25[87].corrected.lid_phase == LidPhase.SUSTAINED_EXPRESSIVE
    assert s25[87].corrected.closure_classification == ClosureClassification.DIRECTED_SUSTAINED
    assert s25[87].corrected.left_lid_closure >= 0.90
