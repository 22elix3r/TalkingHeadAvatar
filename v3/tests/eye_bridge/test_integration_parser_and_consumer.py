"""End-to-end synthetic CPU integration tests: e755b40 ocular JSONL -> v3.eye_bridge CLI -> v3.eye_surface parser & consumer."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from v3.eye_bridge.cli import main as bridge_cli_main
from v3.eye_bridge.contracts import OCULAR_BASIS_REVISION
from v3.eye_surface.contracts import CorrectionConfig
from v3.eye_surface.gaze import load_gaze_track
from v3.eye_surface.pipeline import EyeSurfaceCorrector
from v3.tests.eye_bridge.fixtures import make_ocular_sample_dict, write_jsonl_dicts
from v3.tests.eye_surface.synthetic import (
    DictSyntheticTracker,
    SyntheticFrameSpec,
    synthesize_frame,
)
from v3.tests.eye_surface.test_calibration_and_render import (
    _make_calibrated_synthetic_model,
)


def test_end_to_end_bridge_cli_integrates_with_actual_eye_surface_parser_and_corrector(
    tmp_path: Path,
) -> None:
    """Verify full chain: e755b40 25 Hz JSONL -> v3.eye_bridge CLI -> v3.eye_surface load_gaze_track & EyeSurfaceCorrector."""
    ocular_25 = tmp_path / "ocular_25hz.jsonl"
    ocular_30 = tmp_path / "ocular_30hz.jsonl"
    bridge_track = tmp_path / "bridge_out" / "gaze_track.jsonl"
    bridge_report = tmp_path / "bridge_out" / "bridge_report.json"

    # 12-frame synthetic 25 Hz e755b40 ocular track covering every boundary semantic:
    #   0: leading ungrounded smeared frame (high ocular gaze_control_confidence=0.986, neutral 0/0 -> fail closed!)
    #   1..3: accepted open fixation at (+8.0 deg yaw, -3.0 deg pitch, 2.5 deg vergence)
    #   4..5: pre-blink smeared open frames (held fixation +8/-3, eyes unoccluded -> repaired!)
    #   6..7: closed blink frames (both eyes lid-occluded -> passthrough_external_occluded)
    #   8: monocular occlusion (anatomical right = image_left occluded; anatomical left = image_right open)
    #   9: tracking loss (must fail closed: passthrough_control_disabled)
    #   10: epoch-1 reopened open frame at (-7.0 deg yaw, +2.0 deg pitch) + late stale-epoch audit record
    #   11: reopened open frame at (-7.0 deg yaw, +2.0 deg pitch) with 640-sample end padding
    rows_25 = [
        make_ocular_sample_dict(
            0,
            sequence=0,
            yaw_deg=0.0,
            pitch_deg=0.0,
            gaze_observation_accepted=False,
            gaze_held_through_occlusion=True,
            gaze_phase="occluded_hold",
            left_iris_smeared=True,
            right_iris_smeared=True,
            gaze_control_confidence=0.986,
        ),
        make_ocular_sample_dict(1, sequence=1, yaw_deg=8.0, pitch_deg=-3.0, vergence_deg=2.5),
        make_ocular_sample_dict(2, sequence=2, yaw_deg=8.0, pitch_deg=-3.0, vergence_deg=2.5),
        make_ocular_sample_dict(3, sequence=3, yaw_deg=8.0, pitch_deg=-3.0, vergence_deg=2.5),
        make_ocular_sample_dict(
            4,
            sequence=4,
            yaw_deg=8.0,
            pitch_deg=-3.0,
            vergence_deg=2.5,
            raw_yaw_deg=-18.0,
            raw_pitch_deg=12.0,
            gaze_observation_accepted=False,
            gaze_held_through_occlusion=True,
            gaze_phase="occluded_hold",
            left_iris_smeared=True,
            right_iris_smeared=True,
            gaze_control_confidence=0.907,
        ),
        make_ocular_sample_dict(
            5,
            sequence=5,
            yaw_deg=8.0,
            pitch_deg=-3.0,
            vergence_deg=2.5,
            raw_yaw_deg=22.0,
            raw_pitch_deg=-14.0,
            gaze_observation_accepted=False,
            gaze_held_through_occlusion=True,
            gaze_phase="occluded_hold",
            left_iris_smeared=True,
            right_iris_smeared=True,
            gaze_control_confidence=0.895,
        ),
        make_ocular_sample_dict(
            6,
            sequence=6,
            yaw_deg=8.0,
            pitch_deg=-3.0,
            vergence_deg=2.5,
            gaze_observation_accepted=False,
            gaze_held_through_occlusion=True,
            gaze_phase="occluded_hold",
            lid_phase="closed",
            closure_classification="spontaneous_blink",
            left_lid_closure=0.95,
            right_lid_closure=0.95,
            left_iris_occluded=True,
            right_iris_occluded=True,
            gaze_control_confidence=0.882,
        ),
        make_ocular_sample_dict(
            7,
            sequence=7,
            yaw_deg=8.0,
            pitch_deg=-3.0,
            vergence_deg=2.5,
            gaze_observation_accepted=False,
            gaze_held_through_occlusion=True,
            gaze_phase="occluded_hold",
            lid_phase="closed",
            closure_classification="spontaneous_blink",
            left_lid_closure=0.95,
            right_lid_closure=0.95,
            left_iris_occluded=True,
            right_iris_occluded=True,
            gaze_control_confidence=0.870,
        ),
        make_ocular_sample_dict(
            8,
            sequence=8,
            yaw_deg=8.0,
            pitch_deg=-3.0,
            vergence_deg=2.5,
            right_iris_occluded=True,
            right_lid_closure=0.90,
            left_lid_closure=0.04,
            gaze_observation_accepted=True,
            gaze_held_through_occlusion=False,
            gaze_phase="fixation",
            gaze_control_confidence=0.92,
        ),
        make_ocular_sample_dict(9, sequence=9, detected=False, gaze_control_confidence=0.80),
        make_ocular_sample_dict(
            10,
            sequence=10,
            yaw_deg=-7.0,
            pitch_deg=2.0,
            vergence_deg=2.0,
            epoch=1,
            epoch_transition=True,
        ),
        # Late stale-epoch observation duplicating frame_index=10 under epoch=0
        make_ocular_sample_dict(
            10,
            sequence=11,
            yaw_deg=25.0,
            pitch_deg=-10.0,
            epoch=0,
            outcome="rejected_stale_epoch",
            gaze_observation_accepted=False,
        ),
        make_ocular_sample_dict(
            11,
            sequence=12,
            yaw_deg=-7.0,
            pitch_deg=2.0,
            vergence_deg=2.0,
            epoch=1,
            valid_samples_48k=1280,
        ),
    ]
    write_jsonl_dicts(rows_25, ocular_25)

    # Resampled 30 Hz record must be strictly rejected
    row_30 = make_ocular_sample_dict(
        0,
        cadence_hz=30,
        resample={
            "source_frame_left": 0,
            "source_frame_right": 0,
            "source_sample_start_48k": 0,
            "source_sample_end_48k": 1920,
            "source_rate_hz": 25,
            "interpolation_alpha": 0.0,
            "interpolation_method": "hermite",
        },
    )
    write_jsonl_dicts([row_30], ocular_30)
    assert bridge_cli_main(["--input", str(ocular_30), "--check-only"]) == 2

    # Convert native 25 Hz track via standalone CLI with run.json cross-check
    run_json = tmp_path / "run.json"
    run_json.write_text(json.dumps({"fps": 25, "frames": 12, "padded_samples": 640}), encoding="utf-8")

    rc = bridge_cli_main(
        [
            "--input",
            str(ocular_25),
            "--run-json",
            str(run_json),
            "--expected-character-revision",
            "banana01-gemini-v1",
            "--output",
            str(bridge_track),
            "--report",
            str(bridge_report),
        ]
    )
    assert rc == 0
    assert bridge_track.is_file()
    assert bridge_report.is_file()

    rep = json.loads(bridge_report.read_text(encoding="utf-8"))
    assert rep["status"] == "ok"
    assert rep["source_metadata"]["basis_revision"] == OCULAR_BASIS_REVISION
    assert rep["counts"]["input_ok_frames"] == 12
    assert rep["counts"]["input_rejected_stale_epoch_records"] == 1
    assert rep["counts"]["emitted_frames_total"] == 12
    assert rep["counts"]["passthrough_ungrounded_frames"] == 1
    assert rep["counts"]["passthrough_tracking_loss_frames"] == 1

    # Parse bridged output with the ACTUAL v3.eye_surface.gaze.load_gaze_track parser
    ext_controls = load_gaze_track(bridge_track)
    assert set(ext_controls.keys()) == set(range(12))
    for frame in ext_controls.values():
        frame.validate()
        assert frame.fixation_target_head_m is None
        assert frame.fixation_target_cam_m is None

    # Feed parsed external track into ACTUAL v3.eye_surface EyeSurfaceCorrector on 12 synthetic open RGB frames
    calib, _ = _make_calibrated_synthetic_model(include_open_clip_frames=False)
    frames_rgb = []
    dets = {}
    for idx in range(12):
        sp = SyntheticFrameSpec(frame_tag=200 + idx, gaze_yaw_deg=0.0, gaze_pitch_deg=0.0)
        rgb, det, _ = synthesize_frame(sp)
        frames_rgb.append(rgb)
        dets[sp.frame_tag] = det
    tracker = DictSyntheticTracker(dets)

    # 1. Strict unblended external mode: passthrough_below_threshold
    strict_corr = EyeSurfaceCorrector(
        calib,
        CorrectionConfig(
            mode="external",
            external_fallback_policy="passthrough_below_threshold",
            verify_asset_hashes=False,
        ),
    )
    out_strict, res_strict, _, gazes_strict = strict_corr.process_frame_sequence(
        frames_rgb, tracker, external_controls=ext_controls
    )

    # Frame 0 (ungrounded): bit-for-bit passthrough, never neutral override
    assert res_strict[0].status == "passthrough_control_disabled"
    assert res_strict[0].applied is False
    assert np.array_equal(out_strict[0], frames_rgb[0])

    # Frames 1..3 (accepted open): external gaze (+8, -3) applied directly
    for idx in (1, 2, 3):
        assert res_strict[idx].applied is True
        assert res_strict[idx].outside_eye_changed_pixels == 0
        assert gazes_strict[idx].source == "external"
        assert math.isclose(gazes_strict[idx].yaw_deg, 8.0, abs_tol=1e-6)
        assert math.isclose(gazes_strict[idx].pitch_deg, -3.0, abs_tol=1e-6)

    # Frames 4..5 (grounded pre-blink smeared hold): external held (+8, -3) applied to repair smear!
    for idx in (4, 5):
        assert res_strict[idx].applied is True
        assert res_strict[idx].outside_eye_changed_pixels == 0
        assert gazes_strict[idx].source == "external"
        assert math.isclose(gazes_strict[idx].yaw_deg, 8.0, abs_tol=1e-6)
        assert math.isclose(gazes_strict[idx].pitch_deg, -3.0, abs_tol=1e-6)

    # Frames 6..7 (both eyes lid-occluded): bit-for-bit passthrough_external_occluded
    for idx in (6, 7):
        assert res_strict[idx].applied is False
        assert res_strict[idx].status == "passthrough_external_occluded"
        assert np.array_equal(out_strict[idx], frames_rgb[idx])

    # Frame 8 (monocular anatomical right eye occluded -> image_left skipped, image_right rendered!)
    assert res_strict[8].eyes["image_left"].status == "passthrough_external_occluded"
    assert res_strict[8].eyes["image_left"].applied is False
    assert res_strict[8].eyes["image_right"].applied is True
    assert res_strict[8].outside_eye_changed_pixels == 0

    # Frame 9 (tracking loss): bit-for-bit passthrough_control_disabled
    assert res_strict[9].status == "passthrough_control_disabled"
    assert res_strict[9].applied is False
    assert np.array_equal(out_strict[9], frames_rgb[9])

    # Frames 10..11 (post-cancellation epoch 1, stale duplicate filtered): exact (-7, +2)
    for idx in (10, 11):
        assert res_strict[idx].applied is True
        assert gazes_strict[idx].source == "external"
        assert math.isclose(gazes_strict[idx].yaw_deg, -7.0, abs_tol=1e-6)
        assert math.isclose(gazes_strict[idx].pitch_deg, 2.0, abs_tol=1e-6)

    # 2. Verify fail-closed passthrough ALSO holds under eye_surface's default analytic_blend policy!
    blend_corr = EyeSurfaceCorrector(
        calib,
        CorrectionConfig(
            mode="external",
            external_fallback_policy="analytic_blend",
            verify_asset_hashes=False,
        ),
    )
    out_blend, res_blend, _, gazes_blend = blend_corr.process_frame_sequence(
        frames_rgb, tracker, external_controls=ext_controls
    )
    for idx in (0, 6, 7, 9):
        assert res_blend[idx].applied is False
        assert np.array_equal(out_blend[idx], frames_rgb[idx])
    assert gazes_blend[1].source == "external_blended"
    assert gazes_blend[4].source == "external_blended"
    assert res_blend[8].eyes["image_left"].status == "passthrough_external_occluded"
    assert res_blend[8].eyes["image_right"].applied is True


def test_dropped_eyelid_stall_controls_are_accounted_in_bridge_report(
    tmp_path: Path,
) -> None:
    """Bridge explicitly counts untransferred ocular stall-recovery and directed-closure frames."""
    in_track = tmp_path / "ocular_stall.jsonl"
    out_track = tmp_path / "stall_track.jsonl"
    out_report = tmp_path / "stall_report.json"

    rows = []
    for i in range(12):
        if 3 <= i <= 6:
            # Simulates v3.ocular stall_recovery trying to reopen lids while raw video eyes remain closed
            rows.append(
                make_ocular_sample_dict(
                    i,
                    yaw_deg=5.0,
                    pitch_deg=-1.0,
                    gaze_observation_accepted=False,
                    gaze_held_through_occlusion=True,
                    gaze_phase="occluded_hold",
                    lid_phase="stall_recovery",
                    closure_classification="false_stall",
                    stall_corrected=True,
                    left_lid_closure=0.10,
                    right_lid_closure=0.10,
                    left_iris_occluded=True,
                    right_iris_occluded=True,
                )
            )
        elif 9 <= i <= 11:
            rows.append(
                make_ocular_sample_dict(
                    i,
                    yaw_deg=5.0,
                    pitch_deg=-1.0,
                    gaze_observation_accepted=False,
                    gaze_held_through_occlusion=True,
                    gaze_phase="occluded_hold",
                    lid_phase="sustained_expressive",
                    closure_classification="directed_sustained",
                    left_lid_closure=0.95,
                    right_lid_closure=0.95,
                    left_iris_occluded=True,
                    right_iris_occluded=True,
                    active_directive_id="dir_close",
                    directed_sustained_closure=True,
                )
            )
        else:
            rows.append(make_ocular_sample_dict(i, yaw_deg=5.0, pitch_deg=-1.0))
    write_jsonl_dicts(rows, in_track)

    rc = bridge_cli_main(
        [
            "--input",
            str(in_track),
            "--output",
            str(out_track),
            "--report",
            str(out_report),
        ]
    )
    assert rc == 0
    rep = json.loads(out_report.read_text(encoding="utf-8"))
    assert rep["dropped_controls"]["ocular_stall_corrected_frames"] == 4
    assert rep["dropped_controls"]["ocular_directed_sustained_closure_frames"] == 3

    parsed = load_gaze_track(out_track)
    assert len(parsed) == 12
    # During raw closed stall frames (3..6), raw occlusion is STILL respected (never forced open!)
    for idx in range(3, 7):
        assert parsed[idx].image_left_occluded is True
        assert parsed[idx].image_right_occluded is True
