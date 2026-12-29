"""Synthetic CPU unit tests for v3.eye_bridge schema, kinematics, grounding, occlusion, and CLI."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from v3.eye_bridge.cli import main as bridge_cli_main
from v3.eye_bridge.contracts import (
    EYE_SURFACE_DEFAULT_VERGENCE_DEG,
    BridgeConfig,
    ConversionContractError,
    FrameAlignmentError,
    OcclusionPolicy,
    TrackSchemaError,
    UngroundedTrackError,
)
from v3.eye_bridge.converter import (
    convert_file,
    convert_ocular_records,
    parse_ocular_jsonl,
)
from v3.eye_surface.geometry import (
    binocular_eye_angles,
    gaze_angles_from_fixation_target,
    gaze_direction_head,
)
from v3.tests.eye_bridge.fixtures import (
    make_ocular_sample_dict,
    ocular_gaze_unit_vec,
    solve_ocular_binocular,
    write_jsonl_dicts,
)


def test_coordinate_signs_units_and_origin_mismatch_proof() -> None:
    """Verify ocular and eye_surface share exact gaze signs/units while differing in 3D origin."""
    for yaw_deg in (-28.0, -8.5, 0.0, 9.2, 28.0):
        for pitch_deg in (-18.0, -4.0, 0.0, 5.5, 18.0):
            v_oc = np.array(
                ocular_gaze_unit_vec(math.radians(yaw_deg), math.radians(pitch_deg)),
                dtype=np.float64,
            )
            v_es = gaze_direction_head(yaw_deg, pitch_deg)
            assert np.allclose(v_oc, v_es, atol=1e-12)

            sol = solve_ocular_binocular(
                math.radians(yaw_deg), math.radians(pitch_deg), math.radians(3.0)
            )
            es_ang = binocular_eye_angles(
                math.degrees(sol["version_yaw_rad"]),
                math.degrees(sol["version_pitch_rad"]),
                math.degrees(sol["vergence_rad"]),
            )
            # Anatomical right_eye == image_left; anatomical left_eye == image_right
            assert math.isclose(
                math.degrees(sol["right_gaze_yaw_rad"]), es_ang["image_left"][0], abs_tol=0.15
            )
            assert math.isclose(
                math.degrees(sol["left_gaze_yaw_rad"]), es_ang["image_right"][0], abs_tol=0.15
            )

    # Passing ocular's eyeball-midpoint origin fixation_point_head_m verbatim to eye_surface's
    # skull-origin eyeball centers induces > 1.4 deg pitch bias at 0.85 m -> must emit angles only.
    sol0 = solve_ocular_binocular(0.0, 0.0, math.radians(4.312))
    c_l_skull = np.array([-0.032464, 0.021333, 0.022313])
    c_r_skull = np.array([+0.032448, 0.021205, 0.022362])
    _, biased_pitch, _ = gaze_angles_from_fixation_target(
        np.array(sol0["fixation_point_head_m"]), c_l_skull, c_r_skull
    )
    assert biased_pitch > 1.4


def test_rejects_all_rejected_b77_like_track_despite_high_gaze_control_confidence(
    tmp_path: Path,
) -> None:
    """All-rejected tracks (like B77) emit gaze_control_confidence up to 0.986 and must fail closed."""
    in_path = tmp_path / "b77_like.jsonl"
    out_path = tmp_path / "gaze_track.jsonl"
    report_path = tmp_path / "report.json"

    # Reproduces exact B77 OcularController signature: 0/30 accepted observations, neutral (0, 0, 4.312 deg),
    # and gaze_control_confidence decaying from 0.986 down to a 0.30 floor.
    rows = []
    conf = 1.0
    for i in range(30):
        conf = max(0.30, conf * math.exp(-0.35 * 0.04))
        is_occ = 10 <= i < 16
        rows.append(
            make_ocular_sample_dict(
                i,
                yaw_deg=0.0,
                pitch_deg=0.0,
                gaze_observation_accepted=False,
                gaze_held_through_occlusion=True,
                gaze_phase="occluded_hold",
                lid_phase="sustained_expressive" if is_occ else "open",
                closure_classification="observed_expressive" if is_occ else "none",
                left_lid_closure=0.95 if is_occ else 0.02,
                right_lid_closure=0.95 if is_occ else 0.02,
                left_iris_occluded=is_occ,
                right_iris_occluded=is_occ,
                left_iris_smeared=not is_occ,
                right_iris_smeared=not is_occ,
                gaze_control_confidence=conf,
            )
        )
    write_jsonl_dicts(rows, in_path)

    # Pre-seed an existing output file to prove failed runs never clobber or create partial output
    sentinel_text = "EXISTING_DO_NOT_TOUCH\n"
    out_path.write_text(sentinel_text, encoding="utf-8")

    with pytest.raises(UngroundedTrackError, match="0/30 accepted gaze observations"):
        convert_file(in_path, out_path, report_path=report_path)

    assert out_path.read_text(encoding="utf-8") == sentinel_text
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["status"] == "rejected"
    assert rep["error_code"] == "ungrounded_track_error"
    assert rep["counts"]["input_ok_frames"] == 30
    assert rep["counts"]["input_gaze_accepted_frames"] == 0
    assert rep["confidence_stats"]["input_gaze_control_confidence_max"] > 0.98

    # CLI must exit non-zero (2) and leave no newly created output file
    new_out = tmp_path / "never_created.jsonl"
    rc = bridge_cli_main(["--input", str(in_path), "--output", str(new_out)])
    assert rc == 2
    assert not new_out.exists()


def test_closure_and_blink_directives_do_not_falsely_ground_all_rejected_track(
    tmp_path: Path,
) -> None:
    """Sustained closure and blink directives without fixation_point_head_m must not ground gaze."""
    in_path = tmp_path / "closure_only_directives.jsonl"
    rows = []
    for i in range(12):
        if 2 <= i < 7:
            rows.append(
                make_ocular_sample_dict(
                    i,
                    gaze_observation_accepted=False,
                    gaze_held_through_occlusion=True,
                    gaze_phase="occluded_hold",
                    lid_phase="sustained_expressive",
                    closure_classification="directed_sustained",
                    left_lid_closure=0.95,
                    right_lid_closure=0.95,
                    left_iris_occluded=True,
                    right_iris_occluded=True,
                    active_directive_id="pensive_hold",
                    directed_sustained_closure=True,
                    gaze_control_confidence=0.95,
                )
            )
        elif i == 9:
            rows.append(
                make_ocular_sample_dict(
                    i,
                    gaze_observation_accepted=False,
                    gaze_held_through_occlusion=True,
                    gaze_phase="occluded_hold",
                    lid_phase="closing",
                    closure_classification="spontaneous_blink",
                    left_lid_closure=0.80,
                    right_lid_closure=0.80,
                    left_iris_occluded=True,
                    right_iris_occluded=True,
                    active_directive_id="voluntary_blink",
                    gaze_control_confidence=0.90,
                )
            )
        else:
            rows.append(
                make_ocular_sample_dict(
                    i,
                    gaze_observation_accepted=False,
                    gaze_held_through_occlusion=True,
                    gaze_phase="occluded_hold",
                    left_iris_smeared=True,
                    right_iris_smeared=True,
                    gaze_control_confidence=0.92,
                )
            )
    write_jsonl_dicts(rows, in_path)

    with pytest.raises(UngroundedTrackError):
        convert_file(in_path, None, check_only=True)


def test_leading_ungrounded_and_discontinuity_never_supply_neutral_gaze(
    tmp_path: Path,
) -> None:
    """Frames before first accepted observation or after discontinuity must fail closed."""
    in_path = tmp_path / "leading_and_disc.jsonl"
    rows = [
        # Frames 0..2: smeared before any accepted observation -> uninitialized neutral in ocular
        make_ocular_sample_dict(0, gaze_observation_accepted=False, gaze_held_through_occlusion=True, gaze_phase="occluded_hold", left_iris_smeared=True, right_iris_smeared=True, gaze_control_confidence=0.98),
        make_ocular_sample_dict(1, gaze_observation_accepted=False, gaze_held_through_occlusion=True, gaze_phase="occluded_hold", left_iris_smeared=True, right_iris_smeared=True, gaze_control_confidence=0.97),
        make_ocular_sample_dict(2, gaze_observation_accepted=False, gaze_held_through_occlusion=True, gaze_phase="occluded_hold", left_iris_smeared=True, right_iris_smeared=True, gaze_control_confidence=0.96),
        # Frames 3..5: clean open fixation at (+9 deg, -4 deg, 3.0 deg vergence)
        make_ocular_sample_dict(3, yaw_deg=9.0, pitch_deg=-4.0, vergence_deg=3.0),
        make_ocular_sample_dict(4, yaw_deg=9.0, pitch_deg=-4.0, vergence_deg=3.0),
        make_ocular_sample_dict(5, yaw_deg=9.0, pitch_deg=-4.0, vergence_deg=3.0),
        # Frame 6: discontinuity + smeared -> grounding resets, must NOT carry frame 5 gaze
        make_ocular_sample_dict(6, yaw_deg=9.0, pitch_deg=-4.0, discontinuity=True, gaze_observation_accepted=False, gaze_held_through_occlusion=True, gaze_phase="occluded_hold", left_iris_smeared=True, right_iris_smeared=True, gaze_control_confidence=0.90),
        # Frame 7: still smeared after discontinuity -> still ungrounded
        make_ocular_sample_dict(7, yaw_deg=9.0, pitch_deg=-4.0, gaze_observation_accepted=False, gaze_held_through_occlusion=True, gaze_phase="occluded_hold", left_iris_smeared=True, right_iris_smeared=True, gaze_control_confidence=0.88),
        # Frame 8: fresh accepted open frame at (-6 deg, +3 deg) re-grounds cleanly
        make_ocular_sample_dict(8, yaw_deg=-6.0, pitch_deg=3.0, vergence_deg=2.2),
        # Frame 9: discontinuity directly on a clean accepted frame -> immediately re-grounds
        make_ocular_sample_dict(9, discontinuity=True, yaw_deg=-10.0, pitch_deg=5.0, vergence_deg=2.0),
    ]
    write_jsonl_dicts(rows, in_path)

    recs = parse_ocular_jsonl(in_path)
    out, rep = convert_ocular_records(recs)

    assert len(out) == 10
    assert rep.counts["passthrough_ungrounded_frames"] == 5
    assert rep.counts["discontinuity_resets"] == 2

    # Unanchored frames (0, 1, 2, 6, 7): strict passthrough with null angles and 0.0 confidence
    for idx in (0, 1, 2, 6, 7):
        assert out[idx].enable_correction is False
        assert out[idx].yaw_deg is None
        assert out[idx].pitch_deg is None
        assert out[idx].confidence == 0.0
        assert out[idx].vergence_deg == EYE_SURFACE_DEFAULT_VERGENCE_DEG
        assert out[idx].fixation_target_head_m is None
        assert out[idx].fixation_target_cam_m is None

    # Grounded frames (3..5, 8, 9): exact angles in degrees with matching signs
    for idx in (3, 4, 5):
        assert out[idx].enable_correction is True
        assert out[idx].yaw_deg is not None and math.isclose(out[idx].yaw_deg, 9.0, abs_tol=1e-6)
        assert out[idx].pitch_deg is not None and math.isclose(out[idx].pitch_deg, -4.0, abs_tol=1e-6)
        assert out[idx].confidence == pytest.approx(0.92)

    assert out[8].enable_correction is True
    assert out[8].yaw_deg is not None and math.isclose(out[8].yaw_deg, -6.0, abs_tol=1e-6)
    assert out[8].pitch_deg is not None and math.isclose(out[8].pitch_deg, 3.0, abs_tol=1e-6)

    assert out[9].enable_correction is True
    assert out[9].yaw_deg is not None and math.isclose(out[9].yaw_deg, -10.0, abs_tol=1e-6)
    assert out[9].pitch_deg is not None and math.isclose(out[9].pitch_deg, 5.0, abs_tol=1e-6)


def test_grounded_smear_hold_decay_expiration_and_tracking_loss(tmp_path: Path) -> None:
    """Grounded pre-blink smear holds fixation cleanly, decays without 0.30 floor, and expires past max_hold_ms."""
    in_path = tmp_path / "hold_decay.jsonl"
    rows = []
    oc_conf = 0.90
    for i in range(39):
        if i in (0, 1, 2):
            oc_conf = 0.90
            rows.append(
                make_ocular_sample_dict(
                    i,
                    yaw_deg=7.0,
                    pitch_deg=-2.0,
                    vergence_deg=2.4,
                    left_open_iris_conf=0.90,
                    right_open_iris_conf=0.90,
                    gaze_control_confidence=oc_conf,
                )
            )
        elif 3 <= i <= 34:
            # Simulates ocular's slow 0.35/s decay with artificial 0.30 floor
            oc_conf = max(0.30, oc_conf * math.exp(-0.35 * 0.04))
            rows.append(
                make_ocular_sample_dict(
                    i,
                    yaw_deg=7.0,
                    pitch_deg=-2.0,
                    vergence_deg=2.4,
                    raw_yaw_deg=-15.0,
                    gaze_observation_accepted=False,
                    gaze_held_through_occlusion=True,
                    gaze_phase="occluded_hold",
                    left_iris_smeared=True,
                    right_iris_smeared=True,
                    gaze_control_confidence=oc_conf,
                )
            )
        elif i in (35, 36):
            rows.append(make_ocular_sample_dict(i, detected=False, gaze_control_confidence=0.30))
        else:
            rows.append(
                make_ocular_sample_dict(
                    i,
                    yaw_deg=-5.0,
                    pitch_deg=1.0,
                    vergence_deg=2.2,
                    left_open_iris_conf=0.88,
                    right_open_iris_conf=0.88,
                    gaze_control_confidence=0.88,
                )
            )
    write_jsonl_dicts(rows, in_path)

    recs = parse_ocular_jsonl(in_path)
    cfg = BridgeConfig(max_hold_ms=600.0, hold_decay_rate_s=1.0, min_frame_confidence=0.20)
    out, rep = convert_ocular_records(recs, cfg)

    # Early smear hold (frames 3, 4 = 40 ms, 80 ms): active, held at (+7, -2), unoccluded
    for idx in (3, 4):
        assert out[idx].enable_correction is True
        assert out[idx].yaw_deg is not None and math.isclose(out[idx].yaw_deg, 7.0, abs_tol=1e-6)
        assert out[idx].pitch_deg is not None and math.isclose(out[idx].pitch_deg, -2.0, abs_tol=1e-6)
        assert out[idx].image_left_occluded is None
        assert out[idx].image_right_occluded is None
    assert out[4].confidence < out[3].confidence < out[2].confidence

    # Frame 17 = 15 * 40 ms = 600 ms (at boundary): active
    assert out[17].enable_correction is True
    # Frame 18 = 16 * 40 ms = 640 ms (> max_hold_ms=600): expired -> fail-closed passthrough!
    for idx in range(18, 35):
        assert out[idx].enable_correction is False
        assert out[idx].yaw_deg is None
        assert out[idx].confidence == 0.0
    assert rep.counts["passthrough_expired_hold_frames"] == 17

    # Tracking loss frames 35..36: fail-closed passthrough
    for idx in (35, 36):
        assert out[idx].enable_correction is False
        assert out[idx].yaw_deg is None
        assert out[idx].confidence == 0.0
    assert rep.counts["passthrough_tracking_loss_frames"] == 2

    # Post-tracking-loss recovery (frames 37..38): active again
    assert out[37].enable_correction is True
    assert out[38].enable_correction is True

    # Floor-free decay below 0.20 even while ocular's gaze_control_confidence stays >= 0.30
    cfg_no_floor = BridgeConfig(max_hold_ms=2000.0, hold_decay_rate_s=2.0, min_frame_confidence=0.20)
    out_nf, rep_nf = convert_ocular_records(recs, cfg_no_floor)
    assert recs[22].gaze_control_confidence >= 0.30
    assert out_nf[22].enable_correction is False
    assert out_nf[22].confidence == 0.0
    assert rep_nf.counts["passthrough_low_confidence_frames"] > 0


def test_anatomical_to_image_side_occlusion_swap_and_policies(tmp_path: Path) -> None:
    """Verify ocular anatomical right->image_left and left->image_right occlusion mapping."""
    in_path = tmp_path / "monocular_occ.jsonl"
    rows = [
        # 0: both open
        make_ocular_sample_dict(0, yaw_deg=3.0, pitch_deg=1.0),
        # 1: ONLY anatomical right eye occluded (MP 33/133/468 = image_left!)
        make_ocular_sample_dict(1, yaw_deg=3.0, pitch_deg=1.0, right_iris_occluded=True, right_lid_closure=0.90),
        # 2: ONLY anatomical left eye occluded (MP 362/263/473 = image_right!)
        make_ocular_sample_dict(2, yaw_deg=3.0, pitch_deg=1.0, left_iris_occluded=True, left_lid_closure=0.90),
        # 3: BOTH occluded (clean blink, held gaze)
        make_ocular_sample_dict(
            3,
            yaw_deg=3.0,
            pitch_deg=1.0,
            gaze_observation_accepted=False,
            gaze_held_through_occlusion=True,
            gaze_phase="occluded_hold",
            lid_phase="closed",
            left_iris_occluded=True,
            right_iris_occluded=True,
            left_lid_closure=0.95,
            right_lid_closure=0.95,
        ),
        # 4: ONLY anatomical right eye landmarks completely lost
        make_ocular_sample_dict(4, yaw_deg=3.0, pitch_deg=1.0, right_iris_occluded=True, right_lid_edge_conf=0.0),
    ]
    write_jsonl_dicts(rows, in_path)
    recs = parse_ocular_jsonl(in_path)

    # Default pupil_occluded policy
    out_strict, _ = convert_ocular_records(
        recs, BridgeConfig(occlusion_policy=OcclusionPolicy.PUPIL_OCCLUDED)
    )
    assert (out_strict[0].image_left_occluded, out_strict[0].image_right_occluded) == (None, None)
    assert (out_strict[1].image_left_occluded, out_strict[1].image_right_occluded) == (True, None)
    assert (out_strict[2].image_left_occluded, out_strict[2].image_right_occluded) == (None, True)
    assert (out_strict[3].image_left_occluded, out_strict[3].image_right_occluded) == (True, True)
    assert (out_strict[4].image_left_occluded, out_strict[4].image_right_occluded) == (True, None)

    # Opt-in lost_only policy: lid closures defer to eye_surface (None), lost landmarks still set True
    out_lost, _ = convert_ocular_records(
        recs, BridgeConfig(occlusion_policy=OcclusionPolicy.LOST_ONLY)
    )
    assert (out_lost[1].image_left_occluded, out_lost[1].image_right_occluded) == (None, None)
    assert (out_lost[2].image_left_occluded, out_lost[2].image_right_occluded) == (None, None)
    assert (out_lost[3].image_left_occluded, out_lost[3].image_right_occluded) == (None, None)
    assert (out_lost[4].image_left_occluded, out_lost[4].image_right_occluded) == (True, None)


def test_explicit_fixation_directive_track_allowed_and_gated(tmp_path: Path) -> None:
    """Explicit 3D fixation directive grounds gaze unless --require-observed-gaze is set."""
    in_path = tmp_path / "directive_fixation.jsonl"
    rows = [
        make_ocular_sample_dict(
            i,
            yaw_deg=10.0,
            pitch_deg=-5.4,
            vergence_deg=4.2,
            gaze_observation_accepted=False,
            gaze_held_through_occlusion=False,
            gaze_phase="fixation",
            left_iris_smeared=True,
            right_iris_smeared=True,
            active_directive_id="look_right_up",
            gaze_control_confidence=1.0,
        )
        for i in range(6)
    ]
    write_jsonl_dicts(rows, in_path)
    recs = parse_ocular_jsonl(in_path)

    out, rep = convert_ocular_records(recs, BridgeConfig(allow_directive_only=True))
    assert rep.counts["input_fixation_directive_frames"] == 6
    assert rep.counts["input_gaze_accepted_frames"] == 0
    assert all(r.enable_correction and r.confidence == 1.0 for r in out)
    assert out[-1].yaw_deg is not None and math.isclose(out[-1].yaw_deg, 10.0, abs_tol=1e-6)
    assert out[-1].pitch_deg is not None and math.isclose(out[-1].pitch_deg, -5.4, abs_tol=1e-6)

    with pytest.raises(UngroundedTrackError, match="directive-only"):
        convert_ocular_records(recs, BridgeConfig(allow_directive_only=False))


def test_stale_epoch_filtering_and_alignment_failure_modes(tmp_path: Path) -> None:
    """Filter stale-epoch audit records; reject gaps, duplicates, non-25Hz, run.json mismatch, and bad schemas."""
    valid_path = tmp_path / "valid_with_stale.jsonl"
    ok_rows = [
        make_ocular_sample_dict(0, sequence=0, yaw_deg=4.0, epoch=0),
        make_ocular_sample_dict(1, sequence=1, yaw_deg=4.0, epoch=0),
        make_ocular_sample_dict(2, sequence=2, yaw_deg=4.0, epoch=1, epoch_transition=True),
        make_ocular_sample_dict(3, sequence=4, yaw_deg=4.0, epoch=1, valid_samples_48k=1280),
    ]
    stale_row = make_ocular_sample_dict(
        1,
        sequence=3,
        yaw_deg=-20.0,
        epoch=0,
        outcome="rejected_stale_epoch",
        gaze_observation_accepted=False,
    )
    all_rows = [ok_rows[0], ok_rows[1], ok_rows[2], stale_row, ok_rows[3]]
    write_jsonl_dicts(all_rows, valid_path)

    run_json = tmp_path / "run.json"
    run_json.write_text(json.dumps({"fps": 25, "frames": 4, "padded_samples": 640}), encoding="utf-8")

    out_path = tmp_path / "gaze_track.jsonl"
    rep = convert_file(valid_path, out_path, run_json_path=run_json)
    assert rep.status == "ok"
    assert rep.counts["input_ok_frames"] == 4
    assert rep.counts["input_rejected_stale_epoch_records"] == 1
    assert rep.counts["emitted_frames_total"] == 4
    assert out_path.is_file()

    # Wrong run.json padded_samples fails closed
    bad_pad = tmp_path / "bad_pad.json"
    bad_pad.write_text(json.dumps({"fps": 25, "frames": 4, "padded_samples": 0}), encoding="utf-8")
    with pytest.raises(FrameAlignmentError, match="padded_samples"):
        convert_file(valid_path, None, run_json_path=bad_pad, check_only=True)

    # Wrong run.json fps fails closed
    bad_fps = tmp_path / "bad_fps.json"
    bad_fps.write_text(json.dumps({"fps": 30, "frames": 4}), encoding="utf-8")
    with pytest.raises(FrameAlignmentError, match="25 Hz"):
        convert_file(valid_path, None, run_json_path=bad_fps, check_only=True)

    # Wrong output suffix (.json instead of .jsonl) fails closed
    with pytest.raises(ConversionContractError, match=r"\.jsonl"):
        convert_file(valid_path, tmp_path / "wrong_suffix.json")

    def _mut(name: str, items: list[dict[str, object]]) -> Path:
        return write_jsonl_dicts(items, tmp_path / name)

    # Gap in frame_index (0, 1, 3) -> FrameAlignmentError
    gap_items = [copy.deepcopy(ok_rows[0]), copy.deepcopy(ok_rows[1]), copy.deepcopy(ok_rows[3])]
    gap_items[2]["sequence"] = 2
    with pytest.raises(FrameAlignmentError, match="contiguous frame_index"):
        convert_file(_mut("gap.jsonl", gap_items), None, check_only=True)

    # 30 Hz cadence -> FrameAlignmentError
    r30 = [copy.deepcopy(ok_rows[0])]
    r30[0]["cadence_hz"] = 30
    with pytest.raises(FrameAlignmentError, match="25 Hz"):
        convert_file(_mut("hz30.jsonl", r30), None, check_only=True)

    # Non-null resample provenance -> FrameAlignmentError
    resamp = [copy.deepcopy(ok_rows[0])]
    resamp[0]["resample"] = {"source_frame_left": 0}
    with pytest.raises(FrameAlignmentError, match="resampled"):
        convert_file(_mut("resamp.jsonl", resamp), None, check_only=True)

    # Wrong sample interval alignment -> FrameAlignmentError
    bad_tick = [copy.deepcopy(ok_rows[0])]
    bad_tick[0]["first_sample_48k"] = 1920
    bad_tick[0]["end_sample_48k"] = 3840
    bad_tick[0]["center_sample_48k"] = 2880
    with pytest.raises(FrameAlignmentError, match="48 kHz sample interval"):
        convert_file(_mut("bad_tick.jsonl", bad_tick), None, check_only=True)

    # Truncated non-final valid_samples_48k -> FrameAlignmentError
    trunc_mid = [copy.deepcopy(x) for x in ok_rows]
    trunc_mid[3]["sequence"] = 3
    trunc_mid[1]["valid_samples_48k"] = 1000
    with pytest.raises(FrameAlignmentError, match="non-final frame"):
        convert_file(_mut("trunc_mid.jsonl", trunc_mid), None, check_only=True)

    # Non-finite NaN JSON constant -> TrackSchemaError
    nan_path = tmp_path / "nan.jsonl"
    nan_path.write_text(
        json.dumps(ok_rows[0]).replace('"version_yaw_rad":', '"version_yaw_rad": NaN, "_drop":'),
        encoding="utf-8",
    )
    with pytest.raises(TrackSchemaError, match="Non-finite"):
        convert_file(nan_path, None, check_only=True)

    # Boolean disguised as int -> TrackSchemaError
    bool_int = [copy.deepcopy(ok_rows[0])]
    bool_int[0]["frame_index"] = True
    with pytest.raises(TrackSchemaError, match="exact int"):
        convert_file(_mut("bool_int.jsonl", bool_int), None, check_only=True)

    # Contradictory gaze_observation_accepted=True with zero open iris confidence -> ConversionContractError
    contra = [copy.deepcopy(ok_rows[0])]
    contra[0]["confidence"]["left_open_iris_confidence"] = 0.0
    contra[0]["confidence"]["right_open_iris_confidence"] = 0.0
    with pytest.raises(ConversionContractError, match="without any unoccluded"):
        convert_file(_mut("contra.jsonl", contra), None, check_only=True)

    # Out-of-schema vergence > 20 deg -> ConversionContractError
    bad_verg = [copy.deepcopy(ok_rows[0])]
    bad_verg[0]["corrected"]["vergence_rad"] = math.radians(25.0)
    bad_verg[0]["corrected"]["right_gaze_yaw_rad"] = math.radians(12.5)
    bad_verg[0]["corrected"]["left_gaze_yaw_rad"] = math.radians(-12.5)
    with pytest.raises(ConversionContractError, match="vergence_deg"):
        convert_file(_mut("bad_verg.jsonl", bad_verg), None, check_only=True)

    # Out-of-sanity yaw > 45 deg -> ConversionContractError
    bad_yaw = [copy.deepcopy(ok_rows[0])]
    bad_yaw[0]["corrected"]["version_yaw_rad"] = math.radians(65.0)
    with pytest.raises(ConversionContractError, match="yaw_deg"):
        convert_file(_mut("bad_yaw.jsonl", bad_yaw), None, check_only=True)

    # Character revision mismatch -> FrameAlignmentError
    with pytest.raises(FrameAlignmentError, match="character_revision mismatch"):
        convert_file(
            valid_path,
            None,
            config=BridgeConfig(expected_character_revision="other-char-v9"),
            check_only=True,
        )


def test_gaze_phases_vergence_clip_boundary_and_sustained_tracking_loss_reset(
    tmp_path: Path,
) -> None:
    """Verify reopen_reacquire/saccade/smooth_pursuit, 0.140 rad vergence accounting, and >=1s tracking-loss reset."""
    from v3.eye_surface.gaze import load_gaze_track

    # 1. All valid open phases + ocular max vergence (0.140 rad = 8.021 deg > 8.0 deg runtime clip, <= 20 deg schema)
    in_path = tmp_path / "phases_and_verg.jsonl"
    out_path = tmp_path / "phases_out.jsonl"
    rows = [
        make_ocular_sample_dict(0, yaw_deg=0.0, pitch_deg=0.0, vergence_deg=math.degrees(0.140), gaze_phase="fixation"),
        make_ocular_sample_dict(1, yaw_deg=8.0, pitch_deg=-2.0, vergence_deg=3.0, gaze_phase="saccade", saccade_active=True),
        make_ocular_sample_dict(2, yaw_deg=10.0, pitch_deg=-2.5, vergence_deg=3.0, gaze_phase="smooth_pursuit"),
        make_ocular_sample_dict(
            3,
            yaw_deg=10.0,
            pitch_deg=-2.5,
            vergence_deg=3.0,
            gaze_phase="reopen_reacquire",
            gaze_observation_accepted=True,
            gaze_held_through_occlusion=True,
        ),
    ]
    write_jsonl_dicts(rows, in_path)
    rep = convert_file(in_path, out_path)
    assert rep.status == "ok"
    assert rep.angle_bounds_stats["frames_exceeding_eye_surface_vergence_clip_8deg"] == 1
    parsed = load_gaze_track(out_path)
    assert len(parsed) == 4
    assert math.isclose(
        parsed[0].vergence_deg,
        math.degrees(rows[0]["corrected"]["vergence_rad"]),
        abs_tol=1e-9,
    )
    assert parsed[0].vergence_deg > 8.02

    # 2. Sustained tracking loss (>= 1000 ms = 25 frames) clears grounding even with large max_hold_ms
    tl_path = tmp_path / "sustained_tl.jsonl"
    tl_rows = [make_ocular_sample_dict(0, yaw_deg=6.0, pitch_deg=-2.0)]
    for i in range(1, 27):
        tl_rows.append(make_ocular_sample_dict(i, detected=False))
    # Frame 27 transitions to occluded_hold without a fresh accepted observation -> must remain ungrounded!
    tl_rows.append(
        make_ocular_sample_dict(
            27,
            yaw_deg=0.0,
            pitch_deg=0.0,
            gaze_observation_accepted=False,
            gaze_held_through_occlusion=True,
            gaze_phase="occluded_hold",
            left_iris_smeared=True,
            right_iris_smeared=True,
            gaze_control_confidence=0.80,
        )
    )
    write_jsonl_dicts(tl_rows, tl_path)
    out_tl, rep_tl = convert_ocular_records(
        parse_ocular_jsonl(tl_path),
        BridgeConfig(max_hold_ms=5000.0),
    )
    assert out_tl[27].enable_correction is False
    assert out_tl[27].yaw_deg is None
    assert rep_tl.counts["passthrough_ungrounded_frames"] == 1
    assert rep_tl.counts["passthrough_tracking_loss_frames"] == 26

    # 3. Track with accepted frame below min_frame_confidence -> 0 renderable frames -> UngroundedTrackError
    low_path = tmp_path / "all_low_conf.jsonl"
    write_jsonl_dicts(
        [
            make_ocular_sample_dict(
                0,
                yaw_deg=5.0,
                left_open_iris_conf=0.10,
                right_open_iris_conf=0.10,
                gaze_control_confidence=0.10,
            )
        ],
        low_path,
    )
    with pytest.raises(UngroundedTrackError, match="0 renderable"):
        convert_file(low_path, None, check_only=True)

    # 4. CLI --min-accepted-gaze-fraction gate + failure report writing
    frac_report = tmp_path / "frac_fail.json"
    rc = bridge_cli_main(
        [
            "--input",
            str(tl_path),
            "--min-accepted-gaze-fraction",
            "0.5",
            "--report",
            str(frac_report),
            "--check-only",
        ]
    )
    assert rc == 2
    frep = json.loads(frac_report.read_text(encoding="utf-8"))
    assert frep["status"] == "rejected"
    assert frep["error_code"] == "ungrounded_track_error"
