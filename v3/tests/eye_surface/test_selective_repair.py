"""Synthetic CPU regression tests for selective defect-only eye repair, calibrated source glints,
temporal onset/exit stability, narrowing-lid/confidence/occlusion protection, and diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from v3.eye_surface import (
    EYE_SIDES,
    REASON_DEFECT_APPEARANCE_DIVERGENCE,
    REASON_DEFECT_IRIS_BLUR,
    REASON_PASSTHROUGH_CLOSED,
    REASON_PASSTHROUGH_CONTROL_DISABLED,
    REASON_PASSTHROUGH_EXTERNAL_OCCLUDED,
    REASON_PASSTHROUGH_LOW_GAZE_CONFIDENCE,
    REASON_PASSTHROUGH_LOW_POSE_CONFIDENCE,
    REASON_PASSTHROUGH_NARROWING_LID,
    REASON_PASSTHROUGH_OCCLUDED,
    REASON_PASSTHROUGH_UNTRUSTED_GEOMETRY,
    REASON_RETAINED_CLEAN,
    REASON_TEMPORAL_HYSTERESIS_HOLD,
    STATUS_REPAIRED_SELECTIVE,
    STATUS_REPAIRED_SELECTIVE_TRANSITION,
    BinocularCalibration,
    CameraIntrinsics,
    CorrectionConfig,
    EyeDefectMeasurement,
    EyeSurfaceCorrector,
    GazeControlFrame,
    GazeState,
    HeadPose,
    calibrate_binocular_model,
    inspect_diagnostics,
    observe_frame,
    probe_video_metadata,
    process_video_clip,
    render_frame_eye_correction,
    schedule_selective_repair,
)
from v3.eye_surface.cli import build_parser, main as cli_main
from v3.tests.eye_surface.synthetic import (
    DictSyntheticTracker,
    SequentialSyntheticTracker,
    SyntheticFrameSpec,
    synthesize_frame,
    write_synthetic_mp4,
)
from v3.tests.eye_surface.test_calibration_and_render import (
    _make_calibrated_synthetic_model,
)


def _calibrate_with_catchlight(
    neutral_catchlight: float,
    clip_catchlight: float | None = None,
) -> tuple[BinocularCalibration, CameraIntrinsics]:
    cfg = CorrectionConfig(verify_asset_hashes=False)
    n_spec = SyntheticFrameSpec(
        frame_tag=200, depth_m=0.62, catchlight_strength=neutral_catchlight
    )
    n_rgb, n_det, _ = synthesize_frame(n_spec, width=1280, height=720)
    dets = {200: n_det}
    clip_intr = CameraIntrinsics.from_image_size(
        512, 512, focal_length_factor=cfg.focal_length_factor
    )
    open_candidates = []
    if clip_catchlight is not None:
        for k, (yaw, gy) in enumerate([(-4.0, 3.0), (0.0, 0.0), (4.0, -3.0), (-2.0, 1.0)]):
            sp = SyntheticFrameSpec(
                frame_tag=210 + k,
                yaw_deg=yaw,
                gaze_yaw_deg=gy,
                catchlight_strength=clip_catchlight,
            )
            rgb_c, det_c, _ = synthesize_frame(sp, width=512, height=512)
            dets[sp.frame_tag] = det_c
            obs_c = observe_frame(
                k, rgb_c, DictSyntheticTracker(dets), clip_intr, config=cfg
            )
            open_candidates.append((k, rgb_c, obs_c))
    calib = calibrate_binocular_model(
        n_rgb,
        DictSyntheticTracker(dets),
        config=cfg,
        open_clip_candidates=open_candidates or None,
        clip_intrinsics=clip_intr,
        neutral_portrait_path="synthetic_master_720.png",
        neutral_portrait_sha256="synthetic_sha256",
    )
    return calib, clip_intr


def test_selective_retains_good_frames_saccades_and_landmark_jitter_exactly() -> None:
    """Clean open frames, head motion, corroborated saccades, and pure landmark jitter must remain bit-for-bit identical."""
    calib, _ = _make_calibrated_synthetic_model(include_open_clip_frames=True)
    specs = [
        SyntheticFrameSpec(frame_tag=1, yaw_deg=-4.0, gaze_yaw_deg=-6.0),
        SyntheticFrameSpec(frame_tag=2, yaw_deg=-2.0, gaze_yaw_deg=-6.0),
        SyntheticFrameSpec(frame_tag=3, yaw_deg=0.0, gaze_yaw_deg=-6.0),
        # Corroborated open-eye saccade to +8 deg
        SyntheticFrameSpec(frame_tag=4, yaw_deg=1.0, gaze_yaw_deg=8.0),
        SyntheticFrameSpec(frame_tag=5, yaw_deg=2.0, gaze_yaw_deg=8.0),
        SyntheticFrameSpec(frame_tag=6, yaw_deg=3.0, gaze_yaw_deg=8.0),
        # Visually clean sharp frame with synthetic binocular landmark disparity jitter only
        SyntheticFrameSpec(
            frame_tag=7,
            yaw_deg=3.0,
            gaze_yaw_deg=8.0,
            landmark_jitter_left_px=(2.8, 1.4),
            landmark_jitter_right_px=(-2.4, -1.2),
        ),
        SyntheticFrameSpec(frame_tag=8, yaw_deg=4.0, gaze_yaw_deg=8.0),
        SyntheticFrameSpec(frame_tag=9, yaw_deg=2.0, gaze_yaw_deg=2.0, pitch_deg=-3.0),
        SyntheticFrameSpec(frame_tag=10, yaw_deg=0.0, gaze_yaw_deg=2.0, pitch_deg=-3.0),
    ]
    frames, dets = [], {}
    for sp in specs:
        rgb, det, _ = synthesize_frame(sp)
        frames.append(rgb)
        dets[sp.frame_tag] = det

    corrector = EyeSurfaceCorrector(
        calib, CorrectionConfig(mode="selective", verify_asset_hashes=False)
    )
    out_frames, results, _, _ = corrector.process_frame_sequence(
        frames, DictSyntheticTracker(dets)
    )

    for idx, (src, out, res) in enumerate(zip(frames, out_frames, results, strict=True)):
        assert res.applied is False, f"Clean frame {idx} unexpectedly modified: {res.status} / {res.reason_codes}"
        assert res.exact_passthrough_pre_encode is True
        assert res.status == REASON_RETAINED_CLEAN
        assert REASON_RETAINED_CLEAN in res.reason_codes
        assert res.outside_eye_changed_pixels == 0
        assert res.inside_eye_changed_pixels == 0
        assert np.array_equal(out, src)


def test_selective_b77_250_258_analog_narrow_residual_and_narrowing_lid_exit() -> None:
    """Synthetic analog of b_77_512 frames 250-258:
    - clean pre-blink open frames retained bit-for-bit
    - wide-open smeared frames 6-7 (252-253 analog) with uncorroborated yaw jump repaired over narrow iris zone only
    - narrowing lid frame 8 (254 analog) protected with zero reflection & exact passthrough
    - closed blink frames 9-10 & reopened clean frames 11-13 retained bit-for-bit.
    """
    calib, _ = _make_calibrated_synthetic_model(include_open_clip_frames=True)
    specs = [
        # 0..5: steady wide-open clean fixation at (+2, -4)
        *[
            SyntheticFrameSpec(
                frame_tag=10 + k,
                yaw_deg=-1.0 + 0.3 * k,
                gaze_yaw_deg=2.0,
                gaze_pitch_deg=-4.0,
            )
            for k in range(6)
        ],
        # 6 (analog of 252): STILL wide open, smeared iris, sudden uncorroborated lateral shift
        SyntheticFrameSpec(
            frame_tag=16,
            yaw_deg=0.8,
            gaze_yaw_deg=2.0,
            gaze_pitch_deg=-4.0,
            left_aperture_scale=0.95,
            right_aperture_scale=0.95,
            smear_irises=True,
            smear_iris_only=True,
            smear_severity=0.95,
            smear_iris_shift_px=(-3.2, 0.3),
        ),
        # 7 (analog of 253): wide open, smeared iris, larger shift + binocular disparity
        SyntheticFrameSpec(
            frame_tag=17,
            yaw_deg=1.0,
            gaze_yaw_deg=2.0,
            gaze_pitch_deg=-4.0,
            left_aperture_scale=0.90,
            right_aperture_scale=0.92,
            smear_irises=True,
            smear_iris_only=True,
            smear_severity=1.0,
            smear_iris_shift_px=(-4.5, 0.8),
            smear_iris_right_shift_px=(-2.0, -1.6),
        ),
        # 8 (analog of 254): narrowing lids into blink (ap_norm ~ 0.175)
        SyntheticFrameSpec(
            frame_tag=18,
            yaw_deg=1.0,
            gaze_yaw_deg=2.0,
            gaze_pitch_deg=-4.0,
            left_aperture_scale=0.45,
            right_aperture_scale=0.48,
        ),
        # 9..10 (analog of 255-256): closed blink
        SyntheticFrameSpec(frame_tag=19, left_aperture_scale=0.04, right_aperture_scale=0.04),
        SyntheticFrameSpec(frame_tag=20, left_aperture_scale=0.04, right_aperture_scale=0.04),
        # 11..13 (analog of 264-266): clean reopened frames
        *[
            SyntheticFrameSpec(
                frame_tag=21 + k,
                yaw_deg=1.0,
                gaze_yaw_deg=2.0,
                gaze_pitch_deg=-4.0,
            )
            for k in range(3)
        ],
    ]

    frames, clean_truths, eye_masks, dets = [], [], [], {}
    for sp in specs:
        rgb, det, masks = synthesize_frame(sp)
        clean, _, _ = synthesize_frame(sp, render_clean_truth=True)
        frames.append(rgb)
        clean_truths.append(clean)
        eye_masks.append(masks["image_left"] | masks["image_right"])
        dets[sp.frame_tag] = det

    corrector = EyeSurfaceCorrector(
        calib, CorrectionConfig(mode="selective", verify_asset_hashes=False)
    )
    out_frames, results, obs_list, applied_gazes = corrector.process_frame_sequence(
        frames, DictSyntheticTracker(dets)
    )

    # 1. Clean frames before and after blink are retained bit-for-bit unchanged
    for idx in (*range(6), 11, 12, 13):
        assert results[idx].applied is False, f"Frame {idx} unexpectedly applied: {results[idx].status}"
        assert results[idx].exact_passthrough_pre_encode is True
        assert results[idx].status == REASON_RETAINED_CLEAN
        assert np.array_equal(out_frames[idx], frames[idx])

    # 2. Smeared wide-open frames 6 and 7 (252-253 analog) are repaired with bridged pre-blink gaze
    for idx in (6, 7):
        res = results[idx]
        assert res.applied is True
        assert res.status in (STATUS_REPAIRED_SELECTIVE, STATUS_REPAIRED_SELECTIVE_TRANSITION)
        assert res.outside_eye_changed_pixels == 0
        # Uncorroborated pre-blink yaw jump on frame 6 was bridged from frame 5 (~+2 deg)!
        assert applied_gazes[idx].source == "analytic_bridged"
        assert math.isclose(applied_gazes[idx].yaw_deg, 2.0, abs_tol=1.8)
        assert math.isclose(applied_gazes[idx].pitch_deg, -4.0, abs_tol=1.8)
        # Must log concrete defect reason codes
        assert any(
            rc in res.reason_codes
            for rc in (REASON_DEFECT_IRIS_BLUR, REASON_DEFECT_APPEARANCE_DIVERGENCE)
        )
        # Narrow residual: does NOT overwrite the entire visible eye aperture
        for side in EYE_SIDES:
            ed = res.eyes[side]
            assert ed.applied is True
            assert 0.05 < ed.residual_area_fraction < 0.85

        # Quantitative restoration: iris region closer to clean truth than smeared input
        m = eye_masks[idx]
        err_before = float(
            np.mean(np.abs(frames[idx][m].astype(np.float32) - clean_truths[idx][m].astype(np.float32)))
        )
        err_after = float(
            np.mean(np.abs(out_frames[idx][m].astype(np.float32) - clean_truths[idx][m].astype(np.float32)))
        )
        assert err_after < err_before * 0.72

        # Peripheral sclera far from iris center stays bit-for-bit untouched
        eo_l = obs_list[idx].eyes["image_left"]
        yy, xx = np.nonzero(eye_masks[idx])
        dist_l = np.hypot(xx - eo_l.iris_center_xy[0], yy - eo_l.iris_center_xy[1])
        far_sclera = dist_l > 2.2 * eo_l.iris_radius_px
        # Filter to left-eye region (x < 256)
        far_left = far_sclera & (xx < 256)
        if np.any(far_left):
            assert np.array_equal(
                out_frames[idx][yy[far_left], xx[far_left]],
                frames[idx][yy[far_left], xx[far_left]],
            )

    # 3. Narrowing-lid frame 8 (254 analog): protected, ZERO lingering reflection, exact passthrough!
    res8 = results[8]
    assert res8.applied is False
    assert res8.exact_passthrough_pre_encode is True
    assert res8.status == REASON_PASSTHROUGH_NARROWING_LID
    assert REASON_PASSTHROUGH_NARROWING_LID in res8.reason_codes
    for side in EYE_SIDES:
        assert res8.eyes[side].glint_weight == 0.0
        assert res8.eyes[side].glint_max_boost_u8 == 0
    assert np.array_equal(out_frames[8], frames[8])

    # 4. Closed blink frames 9-10: exact passthrough
    for idx in (9, 10):
        assert results[idx].applied is False
        assert results[idx].status == REASON_PASSTHROUGH_CLOSED
        assert np.array_equal(out_frames[idx], frames[idx])


def test_selective_calibrated_source_glints_no_bright_dots_and_legacy_calib(
    tmp_path: Path,
) -> None:
    """Verify calibrated source glints never invent bright dots on matte/dim clips or legacy calibrations."""
    # Subtest A: Completely glint-free matte neutral + clip (catchlight_strength=0.0)
    calib_matte, _ = _calibrate_with_catchlight(0.0, clip_catchlight=0.0)
    assert calib_matte.lighting.catchlights_detected is False
    assert len(calib_matte.lighting.catchlights) == 0

    matte_specs = [
        *[
            SyntheticFrameSpec(frame_tag=300 + k, catchlight_strength=0.0)
            for k in range(5)
        ],
        SyntheticFrameSpec(
            frame_tag=305, catchlight_strength=0.0, smear_irises=True, smear_severity=1.0
        ),
        SyntheticFrameSpec(
            frame_tag=306, catchlight_strength=0.0, smear_irises=True, smear_severity=1.0
        ),
        SyntheticFrameSpec(frame_tag=307, catchlight_strength=0.0),
    ]
    m_frames, m_dets, m_masks = [], {}, []
    for sp in matte_specs:
        rgb, det, masks = synthesize_frame(sp)
        m_frames.append(rgb)
        m_dets[sp.frame_tag] = det
        m_masks.append(masks["image_left"] | masks["image_right"])

    corr_matte = EyeSurfaceCorrector(
        calib_matte, CorrectionConfig(mode="selective", verify_asset_hashes=False)
    )
    out_m, res_m, _, _ = corr_matte.process_frame_sequence(
        m_frames, DictSyntheticTracker(m_dets)
    )
    clean_matte_max = int(np.max(m_frames[0][m_masks[0]]))
    for idx in (5, 6):
        assert res_m[idx].applied is True
        for side in EYE_SIDES:
            assert res_m[idx].eyes[side].glint_weight == 0.0
            assert res_m[idx].eyes[side].glint_max_boost_u8 == 0
        # Never inject a bright synthetic white dot brighter than matte clean eye!
        assert int(np.max(out_m[idx][m_masks[idx]])) <= clean_matte_max + 8

    # Subtest B: Bright neutral (0.48) vs subtle dim-glint clip (0.10)
    calib_dim, _ = _calibrate_with_catchlight(0.48, clip_catchlight=0.10)
    assert calib_dim.lighting.catchlights_detected is True
    assert calib_dim.lighting.clip_glint_peak_linear is not None
    assert calib_dim.lighting.clip_glint_peak_linear["image_left"] < 0.16

    dim_specs = [
        *[SyntheticFrameSpec(frame_tag=320 + k, catchlight_strength=0.10) for k in range(5)],
        SyntheticFrameSpec(frame_tag=325, catchlight_strength=0.10, smear_irises=True),
        SyntheticFrameSpec(frame_tag=326, catchlight_strength=0.10, smear_irises=True),
        SyntheticFrameSpec(frame_tag=327, catchlight_strength=0.10),
    ]
    d_frames, d_dets, d_masks = [], {}, []
    for sp in dim_specs:
        rgb, det, masks = synthesize_frame(sp)
        d_frames.append(rgb)
        d_dets[sp.frame_tag] = det
        d_masks.append(masks["image_left"] | masks["image_right"])

    corr_dim = EyeSurfaceCorrector(
        calib_dim, CorrectionConfig(mode="selective", verify_asset_hashes=False)
    )
    out_d, res_d, _, _ = corr_dim.process_frame_sequence(
        d_frames, DictSyntheticTracker(d_dets)
    )
    clean_dim_p99 = float(np.percentile(d_frames[0][d_masks[0]], 99.5))
    for idx in (5, 6):
        assert res_d[idx].applied is True
        repaired_max = int(np.max(out_d[idx][d_masks[idx]]))
        # Bounded cleanly near clip's dim glint ceiling, never blowing out toward 220+ white dot
        assert repaired_max <= clean_dim_p99 + 18

    # Subtest C: Legacy calibration.json (missing new fields + old broad shininess=75 secondary lobe)
    jpath, _ = calib_dim.save(tmp_path / "legacy_calib")
    payload = json.loads(jpath.read_text(encoding="utf-8"))
    payload["lighting"].pop("catchlights_detected", None)
    payload["lighting"].pop("clip_glint_peak_linear", None)
    payload["lighting"].pop("clip_glint_max_luma_linear", None)
    payload["lighting"]["catchlights"].append(
        {
            "direction_cam": [0.3, 0.25, -0.92],
            "color_linear": [0.96, 0.98, 1.0],
            "shininess": 75.0,
            "strength": 0.14,
        }
    )
    jpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    legacy_loaded = BinocularCalibration.load(jpath)
    assert len(legacy_loaded.lighting.catchlights) == 2
    corr_legacy = EyeSurfaceCorrector(
        legacy_loaded, CorrectionConfig(mode="selective", verify_asset_hashes=False)
    )
    out_leg, res_leg, _, _ = corr_legacy.process_frame_sequence(
        d_frames, DictSyntheticTracker(d_dets)
    )
    for idx in (5, 6):
        assert res_leg[idx].applied is True
        # Even with legacy calibration, clip baseline still bounds glints & ignores shininess=75 lobe
        assert int(np.max(out_leg[idx][d_masks[idx]])) <= clean_dim_p99 + 18


def test_selective_temporal_onset_exit_hysteresis_gap_bridge_and_causal() -> None:
    """Verify hysteresis onset/exit, anti-chatter, 1-frame gap bridging, hard protection cutoffs, and causal invariance."""
    calib, intr = _make_calibrated_synthetic_model(include_open_clip_frames=False)
    rgb_open, det_open, _ = synthesize_frame(SyntheticFrameSpec(frame_tag=400))
    obs_open = observe_frame(
        0, rgb_open, DictSyntheticTracker({400: det_open}), intr, rigid_template_3d=calib.rigid_template_3d
    )

    def _mk_meas(score: float, *, eligible: bool = True, reason: str | None = None) -> dict[str, EyeDefectMeasurement]:
        return {
            side: EyeDefectMeasurement(
                side=side,
                eligible=eligible,
                protection_reason=reason,
                defect_score=score if eligible else 0.0,
                pixel_defect_score=score if eligible else 0.0,
                geom_defect_score=0.0,
                iris_sharpness_ratio=1.0 - 0.5 * score,
                iris_contrast_ratio=1.0 - 0.4 * score,
                iris_appearance_mae_u8=8.0 + 20.0 * score,
                iris_appearance_ncc=1.0 - 0.4 * score,
                gaze_deviation_deg=0.0,
                disparity_deg=0.0,
                iris_shape_anomaly=0.0,
                external_occlusion_fraction=0.0,
                aperture_gate=1.0 if eligible else 0.0,
                glint_ceiling_linear=0.15,
                glint_max_luma_linear=0.35,
                defect_reasons=(REASON_DEFECT_IRIS_BLUR,) if score >= 0.30 else (),
            )
            for side in EYE_SIDES
        }

    cfg = CorrectionConfig(mode="selective", verify_asset_hashes=False)

    # 1. Gradual onset/exit ramp: clean -> mild -> severe -> severe -> mild -> clean
    ramp_scores = [0.05, 0.32, 0.80, 0.82, 0.30, 0.04]
    ramp_plans = schedule_selective_repair(
        [_mk_meas(s) for s in ramp_scores], [obs_open] * len(ramp_scores), calib, cfg
    )
    assert ramp_plans[0].active is False and ramp_plans[0].status == REASON_RETAINED_CLEAN
    assert ramp_plans[5].active is False and ramp_plans[5].status == REASON_RETAINED_CLEAN
    w = [p.eyes["image_left"].temporal_repair_weight for p in ramp_plans]
    assert w[0] == 0.0 and w[5] == 0.0
    assert 0.0 < w[1] < w[2] and w[3] > w[4] > 0.0  # smooth onset and smooth exit!
    assert REASON_TEMPORAL_HYSTERESIS_HOLD in ramp_plans[1].reason_codes
    assert REASON_TEMPORAL_HYSTERESIS_HOLD in ramp_plans[4].reason_codes

    # 2. Anti-chatter: weak isolated 1-frame spike suppressed; 1-frame mild dip inside active span bridged
    chatter_scores = [0.05, 0.50, 0.05, 0.78, 0.16, 0.80, 0.04]
    chatter_plans = schedule_selective_repair(
        [_mk_meas(s) for s in chatter_scores], [obs_open] * len(chatter_scores), calib, cfg
    )
    assert chatter_plans[1].active is False  # isolated weak 0.50 spike (< 0.62) suppressed!
    assert chatter_plans[3].active is True
    assert chatter_plans[4].active is True  # 1-frame 0.16 dip bridged cleanly!
    assert chatter_plans[5].active is True
    assert chatter_plans[6].active is False

    # 3. Hard protection cutoff: ineligible narrowing lid inside active span gets exact 0.0 weight & 0.0 glint
    prot_meas = [
        _mk_meas(0.80),
        _mk_meas(0.80, eligible=False, reason=REASON_PASSTHROUGH_NARROWING_LID),
        _mk_meas(0.80),
    ]
    prot_plans = schedule_selective_repair(prot_meas, [obs_open] * 3, calib, cfg)
    assert prot_plans[1].active is False
    assert prot_plans[1].status == REASON_PASSTHROUGH_NARROWING_LID
    assert prot_plans[1].eyes["image_left"].temporal_repair_weight == 0.0
    assert prot_plans[1].eyes["image_left"].glint_weight == 0.0

    # 4. End-to-end causal invariance in selective mode: changing future frames cannot alter earlier output
    base_specs = [
        SyntheticFrameSpec(frame_tag=420 + k, gaze_yaw_deg=1.0) for k in range(4)
    ] + [
        SyntheticFrameSpec(frame_tag=424, gaze_yaw_deg=1.0, smear_irises=True),
        SyntheticFrameSpec(frame_tag=425, gaze_yaw_deg=1.0),
    ]
    alt_specs = base_specs[:4] + [
        SyntheticFrameSpec(frame_tag=424, gaze_yaw_deg=1.0),
        SyntheticFrameSpec(frame_tag=425, gaze_yaw_deg=1.0, smear_irises=True),
    ]
    f_a, d_a = [], {}
    for sp in base_specs:
        rgb, det, _ = synthesize_frame(sp)
        f_a.append(rgb)
        d_a[sp.frame_tag] = det
    f_b, d_b = [], {}
    for sp in alt_specs:
        rgb, det, _ = synthesize_frame(sp)
        f_b.append(rgb)
        d_b[sp.frame_tag] = det

    causal_corr = EyeSurfaceCorrector(
        calib, CorrectionConfig(mode="selective", causal=True, verify_asset_hashes=False)
    )
    out_a, res_a, _, _ = causal_corr.process_frame_sequence(f_a, DictSyntheticTracker(d_a))
    out_b, res_b, _, _ = causal_corr.process_frame_sequence(f_b, DictSyntheticTracker(d_b))
    for i in range(4):
        assert res_a[i].status == res_b[i].status
        assert res_a[i].frame_defect_score == res_b[i].frame_defect_score
        assert np.array_equal(out_a[i], out_b[i])


def test_selective_confidence_and_occlusion_protection() -> None:
    """Verify foreign occluders (partial & large), external occlusion flags, low confidence, and untrusted geometry fail closed."""
    calib, _ = _make_calibrated_synthetic_model(include_open_clip_frames=True)
    specs = [
        *[SyntheticFrameSpec(frame_tag=500 + k) for k in range(5)],
        # 5: CLEAN eye with small partial foreign occluder (16% green strip) -> must NOT falsely trigger defect repair!
        SyntheticFrameSpec(
            frame_tag=505,
            external_occluder_side="image_left",
            occluder_rgb_u8=(25, 235, 35),
            occluder_fraction=0.16,
        ),
        # 6: SMEARED eye covered by large foreign occluder (55%) on image_left -> left occluded passthrough, right repairs!
        SyntheticFrameSpec(
            frame_tag=506,
            smear_irises=True,
            external_occluder_side="image_left",
            occluder_rgb_u8=(25, 235, 35),
            occluder_fraction=0.55,
        ),
        # 7: SMEARED eye with explicit external image_left_occluded=True -> left passthrough, right repairs!
        SyntheticFrameSpec(frame_tag=507, smear_irises=True),
        # 8: SMEARED eye with external confidence below threshold -> passthrough_control_disabled
        SyntheticFrameSpec(frame_tag=508, smear_irises=True),
        # 9: Untrusted geometry -> passthrough_untrusted_geometry
        SyntheticFrameSpec(frame_tag=509, corrupt_mp_pose_deg=30.0),
    ]
    frames, dets = [], {}
    for sp in specs:
        rgb, det, _ = synthesize_frame(sp)
        frames.append(rgb)
        dets[sp.frame_tag] = det

    ext_controls = {
        7: GazeControlFrame(
            frame_index=7, yaw_deg=0.0, pitch_deg=0.0, confidence=1.0, image_left_occluded=True
        ),
        8: GazeControlFrame(
            frame_index=8, yaw_deg=0.0, pitch_deg=0.0, confidence=0.05
        ),
    }
    corr = EyeSurfaceCorrector(
        calib,
        CorrectionConfig(
            mode="selective",
            external_fallback_policy="passthrough_below_threshold",
            min_external_confidence=0.20,
            verify_asset_hashes=False,
        ),
    )
    out_frames, results, _, _ = corr.process_frame_sequence(
        frames, DictSyntheticTracker(dets), external_controls=ext_controls
    )

    # Frame 5: small partial occluder on clean eye does NOT cause false defect trigger
    assert results[5].applied is False
    assert results[5].exact_passthrough_pre_encode is True
    assert results[5].eyes["image_left"].status in (REASON_RETAINED_CLEAN, REASON_PASSTHROUGH_OCCLUDED)
    assert np.array_equal(out_frames[5], frames[5])

    # Frame 6: large foreign occluder blocks image_left while image_right repairs smeared iris
    assert results[6].eyes["image_left"].applied is False
    assert results[6].eyes["image_left"].status == REASON_PASSTHROUGH_OCCLUDED
    assert results[6].eyes["image_right"].applied is True
    assert results[6].outside_eye_changed_pixels == 0

    # Frame 7: explicit external per-eye occlusion flag honored
    assert results[7].eyes["image_left"].applied is False
    assert results[7].eyes["image_left"].status == REASON_PASSTHROUGH_EXTERNAL_OCCLUDED
    assert results[7].eyes["image_right"].applied is True

    # Frame 8: low external confidence fails closed
    assert results[8].applied is False
    assert results[8].status == REASON_PASSTHROUGH_CONTROL_DISABLED
    assert np.array_equal(out_frames[8], frames[8])

    # Frame 9: untrusted geometry fails closed
    assert results[9].applied is False
    assert results[9].status == REASON_PASSTHROUGH_UNTRUSTED_GEOMETRY
    assert np.array_equal(out_frames[9], frames[9])

    # Unanchored neutral_fallback / low gaze confidence fails closed unconditionally
    alone_spec = SyntheticFrameSpec(frame_tag=550, smear_irises=True)
    rgb_a, det_a, _ = synthesize_frame(alone_spec)
    intr_512 = CameraIntrinsics.from_image_size(512, 512, focal_length_factor=calib.focal_length_factor)
    obs_a = observe_frame(
        0,
        rgb_a,
        DictSyntheticTracker({550: det_a}),
        intr_512,
        rigid_template_3d=calib.rigid_template_3d,
    )
    low_gaze = GazeState(0.0, 0.0, 1.5, confidence=0.10, source="neutral_fallback")
    res_low_g = render_frame_eye_correction(
        rgb_a,
        obs_a,
        low_gaze,
        calib,
        intr_512,
        config=CorrectionConfig(mode="selective", verify_asset_hashes=False),
    )
    assert res_low_g.applied is False
    assert res_low_g.exact_passthrough_pre_encode is True
    assert res_low_g.status == REASON_PASSTHROUGH_LOW_GAZE_CONFIDENCE
    assert np.array_equal(res_low_g.rgb_u8, rgb_a)

    # Elevated canthus reprojection error fails closed with passthrough_low_pose_confidence
    assert obs_a.head_pose is not None
    shaky_pose = HeadPose(
        r_cam_from_head=obs_a.head_pose.r_cam_from_head,
        t_cam_from_head=obs_a.head_pose.t_cam_from_head,
        yaw_deg=obs_a.head_pose.yaw_deg,
        pitch_deg=obs_a.head_pose.pitch_deg,
        roll_deg=obs_a.head_pose.roll_deg,
        reproj_error_px=obs_a.head_pose.reproj_error_px,
        canthus_reproj_error_px=0.050 * obs_a.outer_canthus_span_px,
        mp_rotation_diff_deg=obs_a.head_pose.mp_rotation_diff_deg,
    )
    from dataclasses import replace

    obs_shaky = replace(obs_a, head_pose=shaky_pose)
    res_shaky = render_frame_eye_correction(
        rgb_a,
        obs_shaky,
        GazeState(0.0, 0.0, 1.5, confidence=0.90, source="external"),
        calib,
        intr_512,
        config=CorrectionConfig(mode="selective", verify_asset_hashes=False),
    )
    assert res_shaky.applied is False
    assert res_shaky.exact_passthrough_pre_encode is True
    assert res_shaky.status == REASON_PASSTHROUGH_LOW_POSE_CONFIDENCE
    assert np.array_equal(res_shaky.rgb_u8, rgb_a)

    # Rapid post-blink reopening transition while still below wide-open ceiling fails closed
    reopen_specs = [
        SyntheticFrameSpec(frame_tag=560, left_aperture_scale=0.04, right_aperture_scale=0.04),
        # Jumps rapidly from 0.04 -> 0.62 (ap_norm ~ 0.24 < 0.255, ap_vel_prev ~ 0.22 > 0.075)
        SyntheticFrameSpec(
            frame_tag=561,
            left_aperture_scale=0.62,
            right_aperture_scale=0.62,
            smear_irises=True,
        ),
        SyntheticFrameSpec(frame_tag=562),
    ]
    r_frames, r_dets = [], {}
    for sp in reopen_specs:
        rgb, det, _ = synthesize_frame(sp)
        r_frames.append(rgb)
        r_dets[sp.frame_tag] = det
    r_corr = EyeSurfaceCorrector(
        calib, CorrectionConfig(mode="selective", verify_asset_hashes=False)
    )
    r_out, r_res, _, _ = r_corr.process_frame_sequence(r_frames, DictSyntheticTracker(r_dets))
    assert r_res[1].applied is False
    assert r_res[1].exact_passthrough_pre_encode is True
    assert r_res[1].status == REASON_PASSTHROUGH_NARROWING_LID
    assert np.array_equal(r_out[1], r_frames[1])


def test_selective_offline_mp4_pipeline_diagnostics_reason_codes_and_cli(
    tmp_path: Path,
) -> None:
    """End-to-end synthetic 25 fps MP4 selective run verifying exact retention counts, reason codes, timebase, audio, and CLI."""
    neutral_rgb, neutral_det, _ = synthesize_frame(
        SyntheticFrameSpec(frame_tag=600), width=1280, height=720
    )
    neutral_path = tmp_path / "master-720.png"
    cv2.imwrite(str(neutral_path), cv2.cvtColor(neutral_rgb, cv2.COLOR_RGB2BGR))

    specs = [
        *[SyntheticFrameSpec(frame_tag=610 + k, gaze_yaw_deg=3.0) for k in range(5)],
        # 5, 6: wide-open smeared pre-blink frames
        SyntheticFrameSpec(
            frame_tag=615,
            gaze_yaw_deg=3.0,
            left_aperture_scale=0.92,
            right_aperture_scale=0.92,
            smear_irises=True,
            smear_iris_only=True,
        ),
        SyntheticFrameSpec(
            frame_tag=616,
            gaze_yaw_deg=3.0,
            left_aperture_scale=0.88,
            right_aperture_scale=0.90,
            smear_irises=True,
            smear_iris_only=True,
        ),
        # 7: narrowing lids (254 analog)
        SyntheticFrameSpec(
            frame_tag=617,
            gaze_yaw_deg=3.0,
            left_aperture_scale=0.45,
            right_aperture_scale=0.47,
        ),
        # 8, 9: closed blink
        SyntheticFrameSpec(frame_tag=618, left_aperture_scale=0.04, right_aperture_scale=0.04),
        SyntheticFrameSpec(frame_tag=619, left_aperture_scale=0.04, right_aperture_scale=0.04),
        # 10: untrusted geometry
        SyntheticFrameSpec(frame_tag=620, corrupt_mp_pose_deg=32.0),
        # 11..13: clean reopened frames
        *[SyntheticFrameSpec(frame_tag=621 + k, gaze_yaw_deg=3.0) for k in range(3)],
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
    out_dir = tmp_path / "selective_run"
    out_mp4 = out_dir / "corrected.mp4"
    tracker = SequentialSyntheticTracker(neutral_det, dets, neutral_shape_hw=(720, 1280))

    summary = process_video_clip(
        src_mp4,
        out_mp4,
        output_dir=out_dir,
        neutral_portrait_path=neutral_path,
        tracker=tracker,
        config=CorrectionConfig(mode="selective", verify_asset_hashes=False),
        dump_frames=[4, 5, 6, 7, 8],
    )

    assert out_mp4.is_file()
    assert summary["mode"] == "selective"
    assert summary["frames_processed"] == 14
    assert summary["frames_repaired_selective"] == 2
    assert summary["repaired_frame_indices"] == [5, 6]
    assert summary["repaired_spans"] == [[5, 6]]
    assert summary["frames_retained_exact_pre_encode"] == 12
    assert summary["frames_retained_clean"] == 8
    assert summary["pre_encode_outside_eye_invariant_ok"] is True
    assert summary["pre_encode_outside_eye_changed_pixels_total"] == 0
    assert summary["timebase_preserved_ok"] is True
    assert summary["max_glint_boost_u8_narrowing"] == 0
    assert 0.05 < summary["mean_residual_area_fraction"] < 0.85
    assert summary["defect_baseline"] is not None
    assert summary["defect_baseline"]["used_clip_baseline"] is True

    rc_counts = summary["reason_code_counts"]
    assert rc_counts.get(REASON_RETAINED_CLEAN, 0) == 8
    assert rc_counts.get(REASON_PASSTHROUGH_NARROWING_LID, 0) == 1
    assert rc_counts.get(REASON_PASSTHROUGH_CLOSED, 0) == 2
    assert rc_counts.get(REASON_PASSTHROUGH_UNTRUSTED_GEOMETRY, 0) == 1

    # Check per-frame JSONL records
    recs = [
        json.loads(line)
        for line in (out_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(recs) == 14
    assert recs[0]["exact_passthrough_pre_encode"] is True
    assert recs[5]["render_applied"] is True
    assert recs[6]["render_applied"] is True
    assert recs[7]["render_status"] == REASON_PASSTHROUGH_NARROWING_LID
    assert recs[7]["exact_passthrough_pre_encode"] is True

    # Check output video metadata & inspect subcommand + CLI parser for selective mode
    out_meta = probe_video_metadata(out_mp4)
    assert out_meta.r_frame_rate == "25/1"
    assert out_meta.video_track_timescale == 12800
    assert out_meta.nb_frames_reported == 14
    assert out_meta.has_audio is True

    insp = inspect_diagnostics(out_dir)
    assert insp["mode"] == "selective"
    assert insp["repaired_frame_indices"] == [5, 6]
    assert insp["repaired_spans"] == [[5, 6]]
    assert insp["frames_retained_exact_pre_encode"] == 12
    assert insp["max_glint_boost_u8_narrowing"] == 0
    assert cli_main(["inspect", str(out_dir)]) == 0

    parser = build_parser()
    ns = parser.parse_args(
        [
            "correct",
            "--input",
            "/tmp/in.mp4",
            "--output",
            "/tmp/out.mp4",
            "--mode",
            "selective",
            "--selective-onset",
            "0.48",
            "--selective-exit",
            "0.25",
            "--selective-max-blend",
            "0.80",
        ]
    )
    assert ns.mode == "selective"
    assert math.isclose(ns.selective_onset, 0.48)
    assert math.isclose(ns.selective_exit, 0.25)
    assert math.isclose(ns.selective_max_blend, 0.80)
