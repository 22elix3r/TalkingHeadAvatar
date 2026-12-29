"""CPU unit tests for joint binocular gaze, pre-blink smear stabilization, saccades, external control, and passive baseline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from v3.eye_surface.contracts import (
    ControlSchemaError,
    CorrectionConfig,
    GazeControlFrame,
)
from v3.eye_surface.gaze import load_gaze_track
from v3.eye_surface.pipeline import EyeSurfaceCorrector
from v3.tests.eye_surface.synthetic import (
    DictSyntheticTracker,
    SyntheticFrameSpec,
    synthesize_frame,
)
from v3.tests.eye_surface.test_calibration_and_render import (
    _make_calibrated_synthetic_model,
)


def test_pre_blink_smear_stabilization_improves_smeared_frames() -> None:
    """Synthetic analog of b_77_512 frames 250-258: steady fixation -> 2 smeared pre-blink frames -> closed blink -> open."""
    calib, _ = _make_calibrated_synthetic_model(include_open_clip_frames=False)
    specs = [
        SyntheticFrameSpec(frame_tag=1, gaze_yaw_deg=6.0, gaze_pitch_deg=-2.0),
        SyntheticFrameSpec(frame_tag=2, gaze_yaw_deg=6.0, gaze_pitch_deg=-2.0),
        # Pre-blink smeared frames (analogous to b_77_512 frames 252-253)
        SyntheticFrameSpec(
            frame_tag=3,
            gaze_yaw_deg=6.0,
            gaze_pitch_deg=-2.0,
            left_aperture_scale=0.68,
            right_aperture_scale=0.68,
            smear_irises=True,
            smear_iris_shift_px=(4.5, 3.0),
        ),
        SyntheticFrameSpec(
            frame_tag=4,
            gaze_yaw_deg=6.0,
            gaze_pitch_deg=-2.0,
            left_aperture_scale=0.48,
            right_aperture_scale=0.48,
            smear_irises=True,
            smear_iris_shift_px=(-4.0, 2.5),
        ),
        # Closed blink apex
        SyntheticFrameSpec(
            frame_tag=5,
            gaze_yaw_deg=6.0,
            gaze_pitch_deg=-2.0,
            left_aperture_scale=0.04,
            right_aperture_scale=0.04,
        ),
        SyntheticFrameSpec(
            frame_tag=6,
            gaze_yaw_deg=6.0,
            gaze_pitch_deg=-2.0,
            left_aperture_scale=0.04,
            right_aperture_scale=0.04,
        ),
        # Post-blink reopened frames
        SyntheticFrameSpec(frame_tag=7, gaze_yaw_deg=6.0, gaze_pitch_deg=-2.0),
        SyntheticFrameSpec(frame_tag=8, gaze_yaw_deg=6.0, gaze_pitch_deg=-2.0),
    ]
    frames = []
    clean_truths = []
    eye_masks = []
    dets = {}
    for sp in specs:
        rgb, det, masks = synthesize_frame(sp)
        clean, _, _ = synthesize_frame(sp, render_clean_truth=True)
        frames.append(rgb)
        clean_truths.append(clean)
        eye_masks.append(masks["image_left"] | masks["image_right"])
        dets[sp.frame_tag] = det

    corrector = EyeSurfaceCorrector(
        calib, CorrectionConfig(mode="analytic", verify_asset_hashes=False)
    )
    out_frames, results, _, applied_gazes = corrector.process_frame_sequence(
        frames, DictSyntheticTracker(dets)
    )

    # Smear frames 2 and 3 must be stabilized/bridged close to the true +6/-2 pre-blink gaze
    for idx in (2, 3):
        assert applied_gazes[idx].source == "analytic_bridged"
        assert math.isclose(applied_gazes[idx].yaw_deg, 6.0, abs_tol=1.5)
        assert math.isclose(applied_gazes[idx].pitch_deg, -2.0, abs_tol=1.5)
        assert results[idx].applied is True
        assert results[idx].outside_eye_changed_pixels == 0

        # Corrected pixels inside eye aperture must be significantly closer to clean ground truth than smeared input!
        m = eye_masks[idx]
        err_before = float(
            np.mean(np.abs(frames[idx][m].astype(np.float32) - clean_truths[idx][m].astype(np.float32)))
        )
        err_after = float(
            np.mean(np.abs(out_frames[idx][m].astype(np.float32) - clean_truths[idx][m].astype(np.float32)))
        )
        assert err_after < err_before * 0.70

    # Closed blink frames 4 and 5 must pass through untouched
    for idx in (4, 5):
        assert results[idx].applied is False
        assert results[idx].status == "passthrough_closed"
        assert np.array_equal(out_frames[idx], frames[idx])


def test_saccade_preservation_and_causal_invariance() -> None:
    calib, _ = _make_calibrated_synthetic_model(include_open_clip_frames=False)
    # Sharp open-eye saccade at frame 3 from -8 deg to +10 deg, sustained through frame 5
    yaws = [-8.0, -8.0, -8.0, 10.0, 10.0, 10.0]
    frames = []
    dets = {}
    for idx, y in enumerate(yaws):
        sp = SyntheticFrameSpec(frame_tag=10 + idx, gaze_yaw_deg=y, gaze_pitch_deg=0.0)
        rgb, det, _ = synthesize_frame(sp)
        frames.append(rgb)
        dets[sp.frame_tag] = det

    corrector = EyeSurfaceCorrector(
        calib, CorrectionConfig(mode="analytic", verify_asset_hashes=False)
    )
    _, _, _, gazes = corrector.process_frame_sequence(frames, DictSyntheticTracker(dets))
    # Saccade must land sharply on frame 3 without multi-frame lag
    assert gazes[2].yaw_deg < -5.5
    assert gazes[3].yaw_deg > 7.5

    # Causal mode invariance: altering future frames 4-5 cannot alter causal gaze on frames 0-3
    frames_alt = list(frames)
    dets_alt = dict(dets)
    for idx in (4, 5):
        sp = SyntheticFrameSpec(frame_tag=10 + idx, gaze_yaw_deg=-14.0, gaze_pitch_deg=6.0)
        rgb, det, _ = synthesize_frame(sp)
        frames_alt[idx] = rgb
        dets_alt[sp.frame_tag] = det

    causal_corr = EyeSurfaceCorrector(
        calib, CorrectionConfig(mode="analytic", causal=True, verify_asset_hashes=False)
    )
    _, _, _, g_a = causal_corr.process_frame_sequence(frames, DictSyntheticTracker(dets))
    _, _, _, g_b = causal_corr.process_frame_sequence(frames_alt, DictSyntheticTracker(dets_alt))
    for idx in range(4):
        assert math.isclose(g_a[idx].yaw_deg, g_b[idx].yaw_deg, abs_tol=1e-9)
        assert math.isclose(g_a[idx].pitch_deg, g_b[idx].pitch_deg, abs_tol=1e-9)


def test_external_gaze_track_and_passive_baseline(tmp_path: Path) -> None:
    calib, _ = _make_calibrated_synthetic_model(include_open_clip_frames=False)
    specs = [
        SyntheticFrameSpec(frame_tag=50, gaze_yaw_deg=0.0, gaze_pitch_deg=0.0),
        SyntheticFrameSpec(frame_tag=51, gaze_yaw_deg=0.0, gaze_pitch_deg=0.0),
        SyntheticFrameSpec(frame_tag=52, gaze_yaw_deg=0.0, gaze_pitch_deg=0.0),
        SyntheticFrameSpec(frame_tag=53, gaze_yaw_deg=0.0, gaze_pitch_deg=0.0),
    ]
    frames, dets = [], {}
    for sp in specs:
        rgb, det, _ = synthesize_frame(sp)
        frames.append(rgb)
        dets[sp.frame_tag] = det
    tracker = DictSyntheticTracker(dets)

    # 1. Passive baseline must leave every single pixel bit-for-bit identical
    passive = EyeSurfaceCorrector(
        calib, CorrectionConfig(mode="passive", verify_asset_hashes=False)
    )
    out_p, res_p, _, _ = passive.process_frame_sequence(frames, tracker)
    for src, out, r in zip(frames, out_p, res_p, strict=True):
        assert r.status == "passive_baseline"
        assert r.applied is False
        assert np.array_equal(out, src)

    # 2. External JSONL track: explicit angles, 3D head target, partial confidence, explicit occlusion
    jsonl_path = tmp_path / "gaze.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                json.dumps({"frame_index": 0, "yaw_deg": 12.0, "pitch_deg": -5.0, "vergence_deg": 2.0, "confidence": 1.0}),
                json.dumps({"frame_index": 1, "fixation_target_head_m": [-0.15, 0.02, 0.60], "confidence": 1.0}),
                json.dumps({"frame_index": 2, "yaw_deg": 10.0, "pitch_deg": 0.0, "confidence": 0.5}),
                json.dumps({"frame_index": 3, "yaw_deg": 8.0, "pitch_deg": 0.0, "confidence": 1.0, "image_left_occluded": True}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ext_controls = load_gaze_track(jsonl_path)
    assert len(ext_controls) == 4

    ext_corr = EyeSurfaceCorrector(
        calib, CorrectionConfig(mode="external", verify_asset_hashes=False)
    )
    _, res_e, _, gazes_e = ext_corr.process_frame_sequence(
        frames, tracker, external_controls=ext_controls
    )
    assert gazes_e[0].source == "external"
    assert math.isclose(gazes_e[0].yaw_deg, 12.0, abs_tol=1e-6)
    assert gazes_e[1].source == "external"
    assert gazes_e[1].yaw_deg < -10.0  # fixation target at X=-0.15 looks camera-left
    assert gazes_e[2].source == "external_blended"
    assert 3.0 < gazes_e[2].yaw_deg < 7.0  # blended 50/50 between 10 deg and ~0 deg analytic
    assert res_e[3].eyes["image_left"].status == "passthrough_external_occluded"
    assert res_e[3].eyes["image_left"].applied is False
    assert res_e[3].eyes["image_right"].applied is True

    # 3. passthrough_below_threshold mode disables correction when confidence < min_external_confidence
    low_ctrl = {0: GazeControlFrame(frame_index=0, yaw_deg=12.0, pitch_deg=0.0, confidence=0.05)}
    strict_ext = EyeSurfaceCorrector(
        calib,
        CorrectionConfig(
            mode="external",
            external_fallback_policy="passthrough_below_threshold",
            min_external_confidence=0.20,
            verify_asset_hashes=False,
        ),
    )
    out_s, res_s, _, _ = strict_ext.process_frame_sequence(
        frames[:1], tracker, external_controls=low_ctrl
    )
    assert res_s[0].status == "passthrough_control_disabled"
    assert np.array_equal(out_s[0], frames[0])

    # 4. Schema validation error on bad confidence
    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps([{"frame_index": 0, "yaw_deg": 5.0, "confidence": 1.5}]))
    with pytest.raises(ControlSchemaError):
        load_gaze_track(bad_json)
