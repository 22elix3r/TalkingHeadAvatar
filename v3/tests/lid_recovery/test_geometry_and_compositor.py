"""CPU regression tests for stable-anchor periocular geometry, brow/cheek protection, and anti-ghost compositing."""

from __future__ import annotations

import numpy as np

from v3.lid_recovery.compositor import composite_stall_span
from v3.lid_recovery.contracts import (
    EYE_SIDES,
    REASON_BROW_CHEEK_INTRUSION,
    REASON_SEAM_PHOTOMETRIC_MISMATCH,
    RecoveryConfig,
    StallSpanSpec,
    StallTargetFrame,
)
from v3.lid_recovery.geometry import (
    build_eye_periocular_masks,
    extract_frame_geometry,
    fit_donor_to_target_geometry,
)
from v3.lid_recovery.planner import build_donor_pool, plan_stall_trajectory
from v3.lid_recovery.trace import _parse_record

from .synthetic import SyntheticClipFrame, build_ocular_jsonl_record, render_synthetic_face


def _make_geom(
    frame_index: int, spec: SyntheticClipFrame, width: int = 256
) -> tuple[np.ndarray, object, object]:
    rgb, det = render_synthetic_face(spec, width=width, height=width, frame_index=frame_index)
    rec = _parse_record(build_ocular_jsonl_record(frame_index, spec, sequence=frame_index), frame_index + 1)
    geom = extract_frame_geometry(frame_index, rgb, det, rec, RecoveryConfig())
    return rgb, rec, geom


def test_stable_anchor_affine_invariant_to_closed_target_lids() -> None:
    """Fitting donor->target from rigid skull+canthus anchors must not collapse when target lids close."""
    cfg = RecoveryConfig()
    donor_spec = SyntheticClipFrame(yaw_deg=-1.0, pitch_deg=5.0, roll_deg=0.5, raw_closure=0.0)
    target_open_spec = SyntheticClipFrame(
        yaw_deg=-0.2, pitch_deg=5.6, roll_deg=-0.4, tx_px=4.0, ty_px=-3.0, scale=1.03, raw_closure=0.0
    )
    target_closed_spec = SyntheticClipFrame(
        yaw_deg=-0.2, pitch_deg=5.6, roll_deg=-0.4, tx_px=4.0, ty_px=-3.0, scale=1.03,
        raw_closure=1.0, raw_lid_phase="closed", iris_occluded=True,
    )

    _, _, g_donor = _make_geom(0, donor_spec)
    _, _, g_t_open = _make_geom(1, target_open_spec)
    _, _, g_t_closed = _make_geom(2, target_closed_spec)

    fit_open = fit_donor_to_target_geometry(g_donor, g_t_open, cfg)
    fit_closed = fit_donor_to_target_geometry(g_donor, g_t_closed, cfg)

    assert fit_open.valid and fit_closed.valid
    assert fit_open.eye_transforms is not None and fit_closed.eye_transforms is not None
    # Rigid anchor affines must be IDENTICAL whether the target lids are wide open or shut!
    for side in EYE_SIDES:
        np.testing.assert_allclose(
            fit_closed.eye_transforms[side].affine_2x3,
            fit_open.eye_transforms[side].affine_2x3,
            atol=1e-6,
        )
        # Canthus endpoints must map with sub-pixel (effectively zero) error
        de = g_donor.eyes[side]
        te = g_t_closed.eyes[side]
        aff = fit_closed.eye_transforms[side].affine_2x3
        mapped_l = aff[:, :2] @ de.leftmost_canthus_xy + aff[:, 2]
        mapped_r = aff[:, :2] @ de.rightmost_canthus_xy + aff[:, 2]
        assert float(np.linalg.norm(mapped_l - te.leftmost_canthus_xy)) < 1e-4
        assert float(np.linalg.norm(mapped_r - te.rightmost_canthus_xy)) < 1e-4


def test_corrupted_rigid_anchors_rejected_fail_closed() -> None:
    cfg = RecoveryConfig()
    _, _, g_donor = _make_geom(0, SyntheticClipFrame(raw_closure=0.0))
    _, _, g_bad = _make_geom(1, SyntheticClipFrame(raw_closure=1.0, corrupt_anchors=True))
    fit = fit_donor_to_target_geometry(g_donor, g_bad, cfg)
    assert not fit.valid
    assert fit.failure_reason is not None


def test_compositor_strict_invariants_no_ghosting_and_photometric_harmonization() -> None:
    """Verify 0 outside/brow/cheek changes, clean open eyeball reconstruction, and gain adaptation."""
    cfg = RecoveryConfig()
    # Donor is slightly cooler/darker (0.90x exposure) open eye; target is closed stall at shifted pose
    specs = [
        SyntheticClipFrame(
            yaw_deg=-0.5, pitch_deg=5.2, roll_deg=0.4, tx_px=3.0, ty_px=-2.0,
            raw_closure=1.0, cor_closure=0.0, raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
            exposure_scale=1.0,
        ),
        SyntheticClipFrame(
            yaw_deg=-0.8, pitch_deg=5.0, roll_deg=0.0, tx_px=0.0, ty_px=0.0,
            raw_closure=0.0, cor_closure=0.0, raw_lid_phase="open", cor_lid_phase="open",
            exposure_scale=0.90,
        ),
    ]
    rgbs, recs, geoms = [], [], []
    for i, sp in enumerate(specs):
        rgb, rec, geom = _make_geom(i, sp, width=256)
        rgbs.append(rgb)
        recs.append(rec)
        geoms.append(geom)

    span = StallSpanSpec(
        stall_id=0,
        core_start=0,
        core_end=0,
        effective_start=0,
        effective_end=0,
        frames=(
            StallTargetFrame(
                frame_index=0,
                role="stall_core",
                target_closure=0.0,
                target_left_closure=0.0,
                target_right_closure=0.0,
                raw_closure=1.0,
                target_lid_phase="open",
                target_gaze_yaw_deg=3.0,
                target_gaze_pitch_deg=-15.0,
                gaze_grounded=True,
            ),
        ),
    )
    donors, _ = build_donor_pool(recs, geoms, [span], cfg)
    plan = plan_stall_trajectory(span, recs, geoms, donors, cfg)
    assert plan.accepted
    assert plan.donor_ids == (1,)

    res = composite_stall_span(plan, {0: rgbs[0]}, {1: rgbs[1]}, geoms, cfg)
    assert res.accepted
    rf = res.frames[0]

    # 1. Exact bit-for-bit zero change outside periocular mask and inside brow & cheek zones
    assert rf.outside_mask_changed_pixels == 0
    assert rf.outside_mask_max_abs_diff == 0
    assert rf.brow_zone_changed_pixels == 0
    assert rf.cheek_zone_changed_pixels == 0
    assert np.array_equal(rf.rgb_u8[~rf.allowed_mask], rgbs[0][~rf.allowed_mask])

    # 2. Anti-ghosting & genuine eyelid opening: rendered eyeball must reveal bright sclera (>170)
    #    where the closed target originally had dark skin/lash pixels!
    assert rf.inside_mask_changed_pixels > 120
    fit = fit_donor_to_target_geometry(geoms[1], geoms[0], cfg)
    assert fit.eye_transforms is not None
    for side in EYE_SIDES:
        masks = build_eye_periocular_masks(
            side, geoms[1].eyes[side], geoms[0], fit.eye_transforms[side].affine_2x3, cfg
        )
        out_roi = rf.rgb_u8[masks.y0 : masks.y1, masks.x0 : masks.x1]
        src_roi = rgbs[0][masks.y0 : masks.y1, masks.x0 : masks.x1]
        # Bright sclera pixels appear inside donor aperture where closed lash line was dark
        ap_max_out = int(np.max(out_roi[masks.donor_aperture_mask]))
        ap_max_src = int(np.max(src_roi[masks.donor_aperture_mask]))
        assert ap_max_out >= 200
        assert ap_max_out > ap_max_src + 20
        # Gain harmonization in linear light adapted upward toward (1 / 0.90)^2.2 ≈ 1.26
        dc_mean = float(np.mean(rf.eyes[side].gain_rgb_dc))
        assert 1.15 <= dc_mean <= 1.35
        # Post-harmonization seam ring MAE is low (no floating pasted patch!)
        assert rf.eyes[side].seam_ring_mae_u8 < 6.0


def test_compositor_refuses_brow_intrusion_and_ring_occluder_mismatch() -> None:
    """Fail closed when brow encroaches into donor aperture or foreign occluder breaks seam ring."""
    cfg = RecoveryConfig()
    # Case A: Extreme brow lowering directly across the eye aperture
    donor_sp = SyntheticClipFrame(raw_closure=0.0)
    intruded_sp = SyntheticClipFrame(
        raw_closure=1.0, cor_closure=0.0, brow_offset_px=26.0,
        raw_lid_phase="closed", cor_lid_phase="open",
        closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
    )
    _, _, g_d = _make_geom(0, donor_sp)
    _, _, g_t = _make_geom(1, intruded_sp)
    fit = fit_donor_to_target_geometry(g_d, g_t, cfg)
    assert fit.valid and fit.eye_transforms is not None
    masks = build_eye_periocular_masks(
        "image_left", g_d.eyes["image_left"], g_t, fit.eye_transforms["image_left"].affine_2x3, cfg
    )
    assert masks.brow_cheek_intrusion is True

    # Case B: Foreign bright-green occluder sitting on target periocular skin ring
    occ_target_sp = SyntheticClipFrame(
        raw_closure=1.0, cor_closure=0.0, raw_lid_phase="closed", cor_lid_phase="open",
        closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ring_occluder_rgb=(20, 235, 30),
    )
    rgb_t, rec_t, geom_t = _make_geom(0, occ_target_sp)
    rgb_d, rec_d, geom_d = _make_geom(1, donor_sp)

    # Relax planner lighting bound so the compositor's own seam photometric gate is specifically tested
    loose_plan_cfg = RecoveryConfig(max_ring_lab_delta_e=80.0, max_ring_luma_diff=80.0)
    span = StallSpanSpec(
        stall_id=0,
        core_start=0,
        core_end=0,
        effective_start=0,
        effective_end=0,
        frames=(
            StallTargetFrame(
                frame_index=0,
                role="stall_core",
                target_closure=0.0,
                target_left_closure=0.0,
                target_right_closure=0.0,
                raw_closure=1.0,
                target_lid_phase="open",
                target_gaze_yaw_deg=3.0,
                target_gaze_pitch_deg=-15.0,
                gaze_grounded=True,
            ),
        ),
    )
    donors, _ = build_donor_pool([rec_t, rec_d], [geom_t, geom_d], [span], loose_plan_cfg)
    plan = plan_stall_trajectory(span, [rec_t, rec_d], [geom_t, geom_d], donors, loose_plan_cfg)
    assert plan.accepted
    comp = composite_stall_span(plan, {0: rgb_t}, {1: rgb_d}, [geom_t, geom_d], loose_plan_cfg)
    assert not comp.accepted
    assert REASON_SEAM_PHOTOMETRIC_MISMATCH in comp.refusal_reasons
    # Also verify brow intrusion fails closed in composite_stall_span directly
    rgb_i, rec_i, geom_i = _make_geom(0, intruded_sp)
    loose_expr_cfg = RecoveryConfig(
        max_brow_height_diff_norm=0.5, max_ring_lab_delta_e=80.0, max_ring_luma_diff=80.0
    )
    donors_i, _ = build_donor_pool([rec_i, rec_d], [geom_i, geom_d], [span], loose_expr_cfg)
    plan_i = plan_stall_trajectory(span, [rec_i, rec_d], [geom_i, geom_d], donors_i, loose_expr_cfg)
    assert plan_i.accepted
    comp_i = composite_stall_span(plan_i, {0: rgb_i}, {1: rgb_d}, [geom_i, geom_d], loose_expr_cfg)
    assert not comp_i.accepted
    assert REASON_BROW_CHEEK_INTRUSION in comp_i.refusal_reasons
