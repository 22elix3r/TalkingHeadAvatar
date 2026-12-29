"""CPU regression tests for seam-aware alternate-path selection, retries, exit continuity, and genuine refusal."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from v3.lid_recovery.cli import _config_from_args, build_parser
from v3.lid_recovery.compositor import (
    composite_stall_span,
    plan_and_composite_stall,
)
from v3.lid_recovery.contracts import (
    EYE_SIDES,
    REASON_NO_VALID_DONORS,
    REASON_SEAM_PHOTOMETRIC_MISMATCH,
    RecoveryConfig,
    STATUS_PROTECTED_DIRECTED,
    STATUS_PROTECTED_EXPRESSIVE,
    STATUS_REFUSED_STALL,
    STATUS_RETAINED_UNFLAGGED_BLINK,
    StallSpanSpec,
    StallTargetFrame,
)
from v3.lid_recovery.geometry import (
    build_eye_periocular_masks,
    extract_frame_geometry,
    extract_periocular_patch,
    fit_donor_to_target_geometry,
)
from v3.lid_recovery.pipeline import inspect_run, run_lid_recovery
from v3.lid_recovery.planner import build_donor_pool, plan_stall_trajectory
from v3.lid_recovery.trace import _parse_record, detect_stall_spans

from .synthetic import (
    SyntheticClipFrame,
    SyntheticFaceTracker,
    build_ocular_jsonl_record,
    render_synthetic_face,
    write_synthetic_mp4_and_trace,
)


def _render_clip(
    specs: list[SyntheticClipFrame],
    cfg: RecoveryConfig,
    *,
    width: int = 224,
):
    rgbs: dict[int, np.ndarray] = {}
    patches = {}
    recs = []
    geoms = []
    for i, sp in enumerate(specs):
        rgb, det = render_synthetic_face(sp, width=width, height=width, frame_index=i)
        rec = _parse_record(build_ocular_jsonl_record(i, sp, sequence=i), i + 1)
        geom = extract_frame_geometry(i, rgb, det, rec, cfg)
        rgbs[i] = rgb
        recs.append(rec)
        geoms.append(geom)
        p = extract_periocular_patch(rgb, geom)
        if p is not None:
            patches[i] = p
    return rgbs, patches, recs, geoms


def _make_two_path_single_eye_defect_clip() -> list[SyntheticClipFrame]:
    """Build clip with two coherent donor sequences:

      - 0..1  : clean open lead-in
      - 2..5  : 4-frame false stall (reopening 0.65 -> 0.30 -> 0.0 -> 0.0)
      - 6..7  : clean open return
      - 8..11 : Coherent Donor Sequence A (closer pose/time -> coarse baseline picks it!)
                BUT carries a localized dark defect ONLY on image_left's periocular skin ring,
                pushing harmonized image_left p95 > 32.0 while coarse Lab thumbnail stays low.
      - 12..14: gap frames
      - 15..18: Coherent Donor Sequence B (slightly larger yaw within limits -> baseline ignores it,
                but BOTH eyes' periocular skin rings are completely clean!).
    """
    specs: list[SyntheticClipFrame] = [
        SyntheticClipFrame(yaw_deg=0.0, pitch_deg=5.0),
        SyntheticClipFrame(yaw_deg=0.0, pitch_deg=5.0),
        # 2..5: false stall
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
        SyntheticClipFrame(
            yaw_deg=0.0, pitch_deg=5.0, raw_closure=1.0, cor_closure=0.00,
            raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        # 6..7: open return (keep yaw=1.8 so they don't compete as 0-jump run with 8..11)
        SyntheticClipFrame(yaw_deg=0.0, pitch_deg=5.0, raw_closure=0.0, cor_closure=0.0),
        SyntheticClipFrame(yaw_deg=0.0, pitch_deg=5.0, raw_closure=0.0, cor_closure=0.0),
    ]
    # 8..11: Sequence A — exact pose match (yaw=0.0), localized image_left ring defect
    seq_a_closures = [(0.62, "reopening", True), (0.28, "reopening", False), (0.0, "open", False), (0.0, "open", False)]
    for cl, ph, occ in seq_a_closures:
        specs.append(
            SyntheticClipFrame(
                yaw_deg=0.0,
                pitch_deg=5.0,
                raw_closure=cl,
                cor_closure=cl,
                raw_lid_phase=ph,
                cor_lid_phase=ph,
                closure_classification="spontaneous_blink" if ph == "reopening" else "none",
                iris_occluded=occ,
                ring_occluder_rgb=(65, 52, 46),  # dark shadow strip on image_left ring ONLY
                ring_occluder_sides=("image_left",),
            )
        )
    # 12..14: unrelated closed blink separator
    for _ in range(3):
        specs.append(
            SyntheticClipFrame(
                yaw_deg=0.0, pitch_deg=5.0, raw_closure=1.0, cor_closure=1.0,
                raw_lid_phase="closed", cor_lid_phase="closed",
                closure_classification="spontaneous_blink", iris_occluded=True,
            )
        )
    # 15..18: Sequence B — slightly shifted pose (yaw=1.2 deg), completely clean both eyes!
    for cl, ph, occ in seq_a_closures:
        specs.append(
            SyntheticClipFrame(
                yaw_deg=1.2,
                pitch_deg=5.2,
                raw_closure=cl,
                cor_closure=cl,
                raw_lid_phase=ph,
                cor_lid_phase=ph,
                closure_classification="spontaneous_blink" if ph == "reopening" else "none",
                iris_occluded=occ,
            )
        )
    return specs


def test_seam_aware_selection_picks_clean_alternate_and_baseline_logs_failure() -> None:
    """Seam-aware planner avoids a single-eye seam defect that fools baseline-v1; failure logs exact eye/p95."""
    specs = _make_two_path_single_eye_defect_clip()
    cfg_v1 = RecoveryConfig.baseline_v1()
    cfg_v2 = RecoveryConfig()
    assert cfg_v2.max_seam_ring_mae_u8 == pytest.approx(14.5)
    assert cfg_v2.max_seam_ring_p95_u8 == pytest.approx(32.0)

    rgbs, patches, recs, geoms = _render_clip(specs, cfg_v2, width=224)
    spans, _ = detect_stall_spans(recs, cfg_v2)
    assert len(spans) == 1
    donors, _ = build_donor_pool(recs, geoms, spans, cfg_v2)

    # 1. Baseline v1 (seam-blind, 0 retries) picks Sequence A (8..11) and refuses on image_left p95 > 32
    exec_v1 = plan_and_composite_stall(spans[0], recs, geoms, donors, rgbs, patches, cfg_v1)
    assert not exec_v1.composite.accepted
    assert exec_v1.plan.donor_ids == (8, 9, 10, 11)
    assert REASON_SEAM_PHOTOMETRIC_MISMATCH in exec_v1.composite.refusal_reasons
    assert len(exec_v1.attempts) == 1
    assert exec_v1.composite.worst_seam_p95 is not None
    assert exec_v1.composite.worst_seam_p95.side == "image_left"
    assert exec_v1.composite.worst_seam_p95.seam_ring_p95_u8 > cfg_v1.max_seam_ring_p95_u8
    assert exec_v1.composite.worst_seam_p95.frame_index in (2, 3, 4, 5)
    assert exec_v1.composite.worst_seam_mae is not None

    # 2. Default v2 (seam-aware, strict 14.5/32.0 preserved) directly chooses clean Sequence B (15..18)!
    exec_v2 = plan_and_composite_stall(spans[0], recs, geoms, donors, rgbs, patches, cfg_v2)
    assert exec_v2.composite.accepted
    assert exec_v2.plan.donor_ids == (15, 16, 17, 18)
    assert exec_v2.plan.num_jumps == 0
    assert exec_v2.composite.max_seam_ring_mae_u8 <= cfg_v2.max_seam_ring_mae_u8
    assert exec_v2.composite.max_seam_ring_p95_u8 <= cfg_v2.max_seam_ring_p95_u8
    for rf in exec_v2.composite.frames.values():
        assert rf.outside_mask_changed_pixels == 0
        assert rf.brow_zone_changed_pixels == 0
        assert rf.cheek_zone_changed_pixels == 0


def test_bounded_alternate_trajectory_retry_on_compositor_rejection() -> None:
    """When attempt 0 is rejected by composite_stall_span, bounded retries find alternate coherent run."""
    specs = _make_two_path_single_eye_defect_clip()
    # Disable pair-level seam selection so attempt 0 intentionally hits compositor rejection on Sequence A
    cfg_retry = RecoveryConfig(seam_aware_donor_selection=False, max_trajectory_retries=4)
    rgbs, patches, recs, geoms = _render_clip(specs, cfg_retry, width=224)
    spans, _ = detect_stall_spans(recs, cfg_retry)
    donors, _ = build_donor_pool(recs, geoms, spans, cfg_retry)

    exec_res = plan_and_composite_stall(spans[0], recs, geoms, donors, rgbs, patches, cfg_retry)
    assert exec_res.composite.accepted is True
    assert len(exec_res.attempts) == 2
    # Attempt 0 tried Sequence A, failed compositor with exact worst eye/p95 logged
    a0 = exec_res.attempts[0]
    assert a0.status == "rejected_compositor"
    assert a0.donor_ids == (8, 9, 10, 11)
    assert REASON_SEAM_PHOTOMETRIC_MISMATCH in a0.refusal_reasons
    assert a0.worst_seam_p95 is not None
    assert a0.worst_seam_p95.side == "image_left"
    assert a0.worst_seam_p95.seam_ring_p95_u8 > cfg_retry.max_seam_ring_p95_u8
    # Attempt 1 jumped cleanly to coherent Sequence B (15..18) with 0 jumps and passed strict limits!
    a1 = exec_res.attempts[1]
    assert a1.status == "accepted"
    assert a1.donor_ids == (15, 16, 17, 18)
    assert a1.num_jumps == 0
    assert exec_res.composite.max_seam_ring_p95_u8 <= cfg_retry.max_seam_ring_p95_u8


def test_seam_aware_retry_recovers_after_temporal_gain_smoothing_rejection() -> None:
    """Even with seam-aware selection ON, if temporal gain smoothing rejects attempt 0, retry finds clean B."""
    specs = [
        # 0..2: 3-frame open stall plateau at exposure=1.0
        SyntheticClipFrame(
            yaw_deg=0.0, pitch_deg=5.0, raw_closure=1.0, cor_closure=0.0,
            raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
            exposure_scale=1.0,
        ),
        SyntheticClipFrame(
            yaw_deg=0.0, pitch_deg=5.0, raw_closure=1.0, cor_closure=0.0,
            raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
            exposure_scale=1.0,
        ),
        SyntheticClipFrame(
            yaw_deg=0.0, pitch_deg=5.0, raw_closure=1.0, cor_closure=0.0,
            raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
            exposure_scale=1.0,
        ),
        # 3..4: closed separator
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=1.0, raw_lid_phase="closed", cor_lid_phase="closed",
            closure_classification="spontaneous_blink", iris_occluded=True,
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=1.0, raw_lid_phase="closed", cor_lid_phase="closed",
            closure_classification="spontaneous_blink", iris_occluded=True,
        ),
        # 5..7: Sequence A (exact pose yaw=0.0) with oscillating exposure (1.13 / 0.87 / 1.13):
        # each frame harmonizes cleanly alone (passes pair-level seam check!), yet Gaussian temporal
        # gain smoothing drags frame 6's gain toward ~1.0, violating strict MAE/p95 in compositor!
        SyntheticClipFrame(yaw_deg=0.0, pitch_deg=5.0, exposure_scale=1.13),
        SyntheticClipFrame(yaw_deg=0.0, pitch_deg=5.0, exposure_scale=0.87),
        SyntheticClipFrame(yaw_deg=0.0, pitch_deg=5.0, exposure_scale=1.13),
        # 8..10: closed separator
        *[
            SyntheticClipFrame(
                raw_closure=1.0, cor_closure=1.0, raw_lid_phase="closed", cor_lid_phase="closed",
                closure_classification="spontaneous_blink", iris_occluded=True,
            )
            for _ in range(3)
        ],
        # 11..13: Sequence B (slightly offset yaw=1.8 deg) with steady exposure=1.0 -> passes smoothed!
        SyntheticClipFrame(yaw_deg=1.8, pitch_deg=5.2, exposure_scale=1.0),
        SyntheticClipFrame(yaw_deg=1.8, pitch_deg=5.2, exposure_scale=1.0),
        SyntheticClipFrame(yaw_deg=1.8, pitch_deg=5.2, exposure_scale=1.0),
    ]
    cfg = RecoveryConfig(
        seam_aware_donor_selection=True,
        max_trajectory_retries=4,
        max_ring_lab_delta_e=25.0,
        max_ring_luma_diff=25.0,
    )
    rgbs, patches, recs, geoms = _render_clip(specs, cfg, width=224)
    spans, _ = detect_stall_spans(recs, cfg)
    donors, _ = build_donor_pool(recs, geoms, spans, cfg)

    exec_res = plan_and_composite_stall(spans[0], recs, geoms, donors, rgbs, patches, cfg)
    assert exec_res.composite.accepted is True
    assert len(exec_res.attempts) >= 2
    assert exec_res.attempts[0].status == "rejected_compositor"
    assert exec_res.attempts[0].donor_ids == (5, 6, 7)
    assert exec_res.attempts[0].worst_seam_p95 is not None
    assert exec_res.attempts[0].worst_seam_p95.frame_index == 1
    assert exec_res.attempts[0].worst_seam_p95.donor_frame == 6
    assert exec_res.plan.donor_ids == (11, 12, 13)
    assert exec_res.plan.num_jumps == 0
    assert exec_res.composite.max_seam_ring_mae_u8 <= cfg.max_seam_ring_mae_u8
    assert exec_res.composite.max_seam_ring_p95_u8 <= cfg.max_seam_ring_p95_u8


def test_per_segment_gain_smoothing_avoids_cross_jump_exposure_bleed() -> None:
    """Smoothing gains per contiguous donor segment prevents exposure mismatch at a segment jump."""
    # Target stall: 4 frames at exposure=1.0
    # Segment 1 (transitional): frames 4..5 at exposure=0.84 (needs gain ~1.47 -> clamped ~1.38)
    # Segment 2 (open, jumped): frames 10..11 at exposure=1.12 (needs gain ~0.78)
    specs = [
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.65, raw_lid_phase="closed", cor_lid_phase="stall_recovery",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True, exposure_scale=1.0,
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.30, raw_lid_phase="closed", cor_lid_phase="stall_recovery",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True, exposure_scale=1.0,
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.00, raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True, exposure_scale=1.0,
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.00, raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True, exposure_scale=1.0,
        ),
        # 4..5: dark transitional donors
        SyntheticClipFrame(
            raw_closure=0.62, cor_closure=0.62, raw_lid_phase="reopening", cor_lid_phase="reopening",
            closure_classification="spontaneous_blink", iris_occluded=True, exposure_scale=0.88,
        ),
        SyntheticClipFrame(
            raw_closure=0.28, cor_closure=0.28, raw_lid_phase="reopening", cor_lid_phase="reopening",
            closure_classification="spontaneous_blink", exposure_scale=0.88,
        ),
        # 6..9: closed separator so 4..5 -> 10..11 is a genuine segment jump
        *[
            SyntheticClipFrame(
                raw_closure=1.0, cor_closure=1.0, raw_lid_phase="closed", cor_lid_phase="closed",
                closure_classification="spontaneous_blink", iris_occluded=True,
            )
            for _ in range(4)
        ],
        # 10..11: brighter open donors
        SyntheticClipFrame(raw_closure=0.0, cor_closure=0.0, exposure_scale=1.10),
        SyntheticClipFrame(raw_closure=0.0, cor_closure=0.0, exposure_scale=1.10),
    ]
    cfg_whole = RecoveryConfig(
        seam_aware_donor_selection=False,
        smooth_gain_per_segment=False,
        max_ring_lab_delta_e=25.0,
        max_ring_luma_diff=25.0,
    )
    cfg_seg = RecoveryConfig(
        seam_aware_donor_selection=False,
        smooth_gain_per_segment=True,
        max_ring_lab_delta_e=25.0,
        max_ring_luma_diff=25.0,
    )
    rgbs, patches, recs, geoms = _render_clip(specs, cfg_seg, width=224)
    spans, _ = detect_stall_spans(recs, cfg_seg)
    donors, _ = build_donor_pool(recs, geoms, spans, cfg_seg)
    plan = plan_stall_trajectory(spans[0], recs, geoms, donors, cfg_seg)
    assert plan.accepted and plan.donor_ids == (4, 5, 10, 11) and plan.num_jumps == 1

    comp_whole = composite_stall_span(plan, rgbs, patches, geoms, cfg_whole, verify_only=True)
    comp_seg = composite_stall_span(plan, rgbs, patches, geoms, cfg_seg, verify_only=True)
    assert comp_seg.accepted is True
    assert comp_seg.max_seam_ring_mae_u8 < comp_whole.max_seam_ring_mae_u8
    assert comp_seg.max_seam_ring_p95_u8 < comp_whole.max_seam_ring_p95_u8


def test_genuine_refusal_e2e_logs_worst_frame_eye_and_zero_changed_pixels(tmp_path: Path) -> None:
    """When target carries a genuine foreign occluder, strict limits refuse fail-closed with full seam logs."""
    specs = [
        SyntheticClipFrame(),
        # 1..3: stall where target frame 2 has a genuine bright-green occluder across image_left ring
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.65, raw_lid_phase="closed", cor_lid_phase="stall_recovery",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.00, raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
            ring_occluder_rgb=(20, 235, 30),
            ring_occluder_sides=("image_left",),
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.00, raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        SyntheticClipFrame(),
        # 5..7: clean donors (cannot match occluded target frame 2 under strict limits!)
        SyntheticClipFrame(
            raw_closure=0.60, cor_closure=0.60, raw_lid_phase="reopening", cor_lid_phase="reopening",
            closure_classification="spontaneous_blink", iris_occluded=True,
        ),
        SyntheticClipFrame(raw_closure=0.0, cor_closure=0.0),
        SyntheticClipFrame(raw_closure=0.0, cor_closure=0.0),
    ]
    video_path, trace_path, run_json_path, _, detections = write_synthetic_mp4_and_trace(
        tmp_path / "src", specs, width=224, height=224, fps=25, with_audio=False
    )
    # Loosen coarse thumbnail gate slightly so the strict per-eye seam gate is the decisive refusal
    cfg = RecoveryConfig(
        verify_asset_hashes=False,
        max_ring_lab_delta_e=80.0,
        max_ring_luma_diff=80.0,
    )
    out_dir = tmp_path / "refused_occ"
    summary = run_lid_recovery(
        video_path,
        trace_path,
        output_video=out_dir / "corrected.mp4",
        output_dir=out_dir,
        run_json_path=run_json_path,
        config=cfg,
        tracker=SyntheticFaceTracker(detections),
    )

    assert summary["blink_timing_summary"]["stalls_detected"] == 1
    assert summary["blink_timing_summary"]["stalls_reconstructed"] == 0
    assert summary["blink_timing_summary"]["stalls_refused"] == 1
    assert summary["status_counts"].get(STATUS_REFUSED_STALL) == 3
    assert summary["pre_encode_invariants"]["all_invariants_ok"] is True
    assert summary["pre_encode_invariants"]["refused_frames_changed_pixels_total"] == 0

    stall = summary["stalls"][0]
    assert stall["status"] == "refused"
    assert REASON_SEAM_PHOTOMETRIC_MISMATCH in stall["refusal_reasons"]
    assert REASON_NO_VALID_DONORS in stall["refusal_reasons"]
    # Exact worst frame, eye, and MAE/p95 MUST be logged even on planner-stage refusal!
    assert stall["worst_seam_p95"] is not None
    assert stall["worst_seam_p95"]["frame_index"] == 2
    assert stall["worst_seam_p95"]["side"] == "image_left"
    assert stall["worst_seam_p95"]["seam_ring_p95_u8"] > cfg.max_seam_ring_p95_u8
    assert stall["worst_seam_mae"] is not None
    assert stall["max_seam_ring_p95_u8"] > cfg.max_seam_ring_p95_u8
    assert len(stall["infeasible_seam_steps"]) >= 1

    inspected = inspect_run(out_dir)
    assert inspected["stalls"][0]["worst_seam_p95"]["frame_index"] == 2
    assert inspected["stalls"][0]["worst_seam_p95"]["side"] == "image_left"


def test_adaptive_post_stall_settle_handles_gradual_reopen_micro_plateau_and_cap() -> None:
    """Adaptive settling extends only along the same reopening up to the first stable reopened frame."""
    # Place stall at arbitrary indices 3..5 followed by gradual reopening + 1-frame micro-plateau (like B77)
    specs = [
        SyntheticClipFrame(),
        SyntheticClipFrame(),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=1.0, raw_lid_phase="closed", cor_lid_phase="closed",
            closure_classification="spontaneous_blink", iris_occluded=True,
        ),
        # 3..5: stall core
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.70, raw_lid_phase="closed", cor_lid_phase="stall_recovery",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.30, raw_lid_phase="closed", cor_lid_phase="stall_recovery",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        SyntheticClipFrame(
            raw_closure=0.60, cor_closure=0.00, raw_lid_phase="reopening", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        # 6: reopening lag (0.18)
        SyntheticClipFrame(raw_closure=0.18, cor_closure=0.18, raw_lid_phase="reopening", cor_lid_phase="open"),
        # 7: still partially closed (0.10, smeared)
        SyntheticClipFrame(raw_closure=0.10, cor_closure=0.10, raw_lid_phase="open", cor_lid_phase="open", iris_smeared=True),
        # 8: 1-frame micro-plateau (+0.006 jitter before resuming reopen at 9)
        SyntheticClipFrame(raw_closure=0.106, cor_closure=0.106, raw_lid_phase="open", cor_lid_phase="open"),
        # 9: actively reopening (0.070 -> 0.025, drop 0.045 > 0.025)
        SyntheticClipFrame(raw_closure=0.070, cor_closure=0.070, raw_lid_phase="open", cor_lid_phase="open"),
        # 10: FIRST STABLE NATURALLY REOPENED FRAME (0.025, settled velocity!)
        SyntheticClipFrame(raw_closure=0.025, cor_closure=0.025, raw_lid_phase="open", cor_lid_phase="open"),
        # 11..12: stable open
        SyntheticClipFrame(raw_closure=0.022, cor_closure=0.022, raw_lid_phase="open", cor_lid_phase="open"),
        SyntheticClipFrame(raw_closure=0.015, cor_closure=0.015, raw_lid_phase="open", cor_lid_phase="open"),
    ]
    recs = [_parse_record(build_ocular_jsonl_record(i, sp, sequence=i), i + 1) for i, sp in enumerate(specs)]

    # Default adaptive settling stops strictly before frame 10 (settles 6, 7, 8, 9)
    spans_v2, _ = detect_stall_spans(recs, RecoveryConfig())
    assert len(spans_v2) == 1
    sp = spans_v2[0]
    assert (sp.core_start, sp.core_end) == (3, 5)
    assert (sp.effective_start, sp.effective_end) == (3, 9)
    assert sp.post_stall_open_frame == 10
    assert sp.exit_return_frame == 10
    settle_targets = [tf.target_closure for tf in sp.frames if tf.role == "post_stall_settle"]
    assert len(settle_targets) == 4
    # Smooth non-overshooting ramp toward return frame 10's closure (0.025)
    assert settle_targets == sorted(settle_targets)
    assert settle_targets[-1] < 0.025

    # Bounded cap: with max_post_stall_settle_frames=2, stops strictly at frame 7!
    spans_cap, _ = detect_stall_spans(recs, RecoveryConfig(max_post_stall_settle_frames=2))
    assert (spans_cap[0].effective_start, spans_cap[0].effective_end) == (3, 7)

    # Legacy baseline-v1 settles ONLY frame 6 (obs=reopening & >= 0.15)
    spans_v1, _ = detect_stall_spans(recs, RecoveryConfig.baseline_v1())
    assert (spans_v1[0].effective_start, spans_v1[0].effective_end) == (3, 6)


def test_adaptive_settle_protects_new_spontaneous_directed_and_expressive_blinks() -> None:
    """Adaptive settling MUST abort immediately before any new blink, directed, or expressive closure."""
    def _stall_prefix() -> list[SyntheticClipFrame]:
        return [
            SyntheticClipFrame(
                raw_closure=1.0, cor_closure=0.60, raw_lid_phase="closed", cor_lid_phase="stall_recovery",
                closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
            ),
            SyntheticClipFrame(
                raw_closure=0.90, cor_closure=0.00, raw_lid_phase="closed", cor_lid_phase="open",
                closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
            ),
            # frame 2: genuine reopening tail of the stall
            SyntheticClipFrame(raw_closure=0.22, cor_closure=0.22, raw_lid_phase="reopening", cor_lid_phase="open"),
        ]

    cfg = RecoveryConfig()

    # Case A: Subtle gradual new blink onset (0.11 -> 0.16 -> 0.45 closing -> 1.0 closed)
    specs_a = _stall_prefix() + [
        SyntheticClipFrame(raw_closure=0.11, cor_closure=0.11, raw_lid_phase="open", cor_lid_phase="open"),
        SyntheticClipFrame(raw_closure=0.16, cor_closure=0.16, raw_lid_phase="open", cor_lid_phase="open"),
        SyntheticClipFrame(
            raw_closure=0.45, cor_closure=0.45, raw_lid_phase="closing", cor_lid_phase="closing",
            closure_classification="spontaneous_blink",
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=1.0, raw_lid_phase="closed", cor_lid_phase="closed",
            closure_classification="spontaneous_blink", iris_occluded=True,
        ),
    ]
    recs_a = [_parse_record(build_ocular_jsonl_record(i, sp, sequence=i), i + 1) for i, sp in enumerate(specs_a)]
    spans_a, non_a = detect_stall_spans(recs_a, cfg)
    # Stops BEFORE frame 3 (local min before re-closing at 4) and leaves frames 4..6 untouched!
    assert spans_a[0].effective_end == 2
    assert 3 in non_a and 4 in non_a
    assert non_a[5] == STATUS_RETAINED_UNFLAGGED_BLINK
    assert non_a[6] == STATUS_RETAINED_UNFLAGGED_BLINK

    # Case B: Immediate directed sustained closure at frame 3
    specs_b = _stall_prefix() + [
        SyntheticClipFrame(
            raw_closure=0.85, cor_closure=0.85, raw_lid_phase="closed", cor_lid_phase="sustained_expressive",
            closure_classification="directed_sustained", directed_sustained_closure=True, iris_occluded=True,
        ),
    ]
    recs_b = [_parse_record(build_ocular_jsonl_record(i, sp, sequence=i), i + 1) for i, sp in enumerate(specs_b)]
    spans_b, non_b = detect_stall_spans(recs_b, cfg)
    assert spans_b[0].effective_end == 2
    assert non_b[3] == STATUS_PROTECTED_DIRECTED

    # Case C: Immediate expressive closure at frame 3 (even if raw_closure is partial 0.14!)
    specs_c = _stall_prefix() + [
        SyntheticClipFrame(
            raw_closure=0.14, cor_closure=0.14, raw_lid_phase="open", cor_lid_phase="open",
            expressive_closure_score=0.72,
        ),
    ]
    recs_c = [_parse_record(build_ocular_jsonl_record(i, sp, sequence=i), i + 1) for i, sp in enumerate(specs_c)]
    spans_c, non_c = detect_stall_spans(recs_c, cfg)
    assert spans_c[0].effective_end == 2
    assert non_c[3] == STATUS_PROTECTED_EXPRESSIVE

    # Case D: Hooded/relaxed resting open eyes (0.09, 0.09, 0.09) -> stops at first 0.09 frame!
    specs_d = _stall_prefix() + [
        SyntheticClipFrame(raw_closure=0.09, cor_closure=0.09, raw_lid_phase="open", cor_lid_phase="open"),
        SyntheticClipFrame(raw_closure=0.09, cor_closure=0.09, raw_lid_phase="open", cor_lid_phase="open"),
        SyntheticClipFrame(raw_closure=0.09, cor_closure=0.09, raw_lid_phase="open", cor_lid_phase="open"),
    ]
    recs_d = [_parse_record(build_ocular_jsonl_record(i, sp, sequence=i), i + 1) for i, sp in enumerate(specs_d)]
    spans_d, _ = detect_stall_spans(recs_d, cfg)
    assert spans_d[0].effective_end == 2
    assert spans_d[0].post_stall_open_frame == 3
    assert spans_d[0].exit_return_frame == 3


def test_exit_aperture_and_velocity_matching_eliminates_secondary_return_dip() -> None:
    """Exit continuity prefers a donor run matching the return frame's aperture & velocity over wide-open overshoot."""
    cfg = RecoveryConfig(seam_aware_donor_selection=False)
    specs = [
        # 0..3: stall (0.60 -> 0.25 -> 0.0 -> 0.0)
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.60, raw_lid_phase="closed", cor_lid_phase="stall_recovery",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.25, raw_lid_phase="closed", cor_lid_phase="stall_recovery",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.00, raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        SyntheticClipFrame(
            raw_closure=0.90, cor_closure=0.00, raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        # 4: reopening lag (settled)
        SyntheticClipFrame(raw_closure=0.24, cor_closure=0.24, raw_lid_phase="reopening", cor_lid_phase="open"),
        # 5..6: stable relaxed open return frame (closure=0.08, aperture=0.091, zero velocity!)
        SyntheticClipFrame(
            raw_closure=0.08, cor_closure=0.08, raw_lid_phase="open", cor_lid_phase="open",
            raw_aperture_norm_override=0.091,
        ),
        SyntheticClipFrame(
            raw_closure=0.08, cor_closure=0.08, raw_lid_phase="open", cor_lid_phase="open",
            raw_aperture_norm_override=0.091,
        ),
        # 7..11: Donor Run A — super wide open (closure=0.00, aperture=0.106 -> would cause +0.08 dip on frame 5!)
        SyntheticClipFrame(
            raw_closure=0.58, cor_closure=0.58, raw_lid_phase="reopening", cor_lid_phase="reopening",
            closure_classification="spontaneous_blink", iris_occluded=True,
        ),
        SyntheticClipFrame(
            raw_closure=0.24, cor_closure=0.24, raw_lid_phase="reopening", cor_lid_phase="reopening",
            closure_classification="spontaneous_blink",
        ),
        SyntheticClipFrame(raw_closure=0.00, cor_closure=0.00, raw_aperture_norm_override=0.106),
        SyntheticClipFrame(raw_closure=0.00, cor_closure=0.00, raw_aperture_norm_override=0.106),
        SyntheticClipFrame(raw_closure=0.00, cor_closure=0.00, raw_aperture_norm_override=0.106),
        # 12..14: closed separator
        *[
            SyntheticClipFrame(
                raw_closure=1.0, cor_closure=1.0, raw_lid_phase="closed", cor_lid_phase="closed",
                closure_classification="spontaneous_blink", iris_occluded=True,
            )
            for _ in range(3)
        ],
        # 15..19: Donor Run B — settles smoothly to relaxed-open (closure=0.075, aperture=0.0915 -> NO dip!)
        SyntheticClipFrame(
            raw_closure=0.58, cor_closure=0.58, raw_lid_phase="reopening", cor_lid_phase="reopening",
            closure_classification="spontaneous_blink", iris_occluded=True,
        ),
        SyntheticClipFrame(
            raw_closure=0.24, cor_closure=0.24, raw_lid_phase="reopening", cor_lid_phase="reopening",
            closure_classification="spontaneous_blink",
        ),
        SyntheticClipFrame(raw_closure=0.03, cor_closure=0.03, raw_aperture_norm_override=0.098),
        SyntheticClipFrame(raw_closure=0.06, cor_closure=0.06, raw_aperture_norm_override=0.093),
        SyntheticClipFrame(raw_closure=0.075, cor_closure=0.075, raw_aperture_norm_override=0.0915),
    ]
    _, _, recs, geoms = _render_clip(specs, cfg, width=192)
    spans, _ = detect_stall_spans(recs, cfg)
    assert spans[0].exit_return_frame == 5
    donors, _ = build_donor_pool(recs, geoms, spans, cfg)

    plan = plan_stall_trajectory(spans[0], recs, geoms, donors, cfg)
    assert plan.accepted is True
    # Selects Donor Run B (ending at 19) to match frame 5's relaxed aperture without secondary dip!
    assert plan.donor_ids[-1] == 19
    assert plan.exit_closure_delta is not None and abs(plan.exit_closure_delta) <= 0.01
    assert plan.exit_aperture_delta_norm is not None and abs(plan.exit_aperture_delta_norm) <= 0.02
    assert plan.exit_velocity_mismatch is not None and plan.exit_velocity_mismatch <= 0.05


def test_no_double_iris_crossfade_on_partially_open_settle_frame() -> None:
    """On a partially open post_stall_settle frame, alpha == 1.0 across BOTH donor and target eye apertures."""
    cfg = RecoveryConfig()
    # Target frame 0 is partially open (0.22) with gaze shifted +2.5 deg relative to open donor frame 1
    specs = [
        SyntheticClipFrame(
            raw_closure=0.22, cor_closure=0.0, raw_lid_phase="reopening", cor_lid_phase="open",
            gaze_yaw_deg=5.5, gaze_pitch_deg=-15.0,
        ),
        SyntheticClipFrame(
            raw_closure=0.0, cor_closure=0.0, raw_lid_phase="open", cor_lid_phase="open",
            gaze_yaw_deg=3.0, gaze_pitch_deg=-15.0,
        ),
    ]
    rgbs, patches, recs, geoms = _render_clip(specs, cfg, width=256)
    span = StallSpanSpec(
        stall_id=0,
        core_start=0,
        core_end=0,
        effective_start=0,
        effective_end=0,
        frames=(
            StallTargetFrame(
                frame_index=0,
                role="post_stall_settle",
                target_closure=0.0,
                target_left_closure=0.0,
                target_right_closure=0.0,
                raw_closure=0.22,
                target_lid_phase="open",
                target_gaze_yaw_deg=5.5,
                target_gaze_pitch_deg=-15.0,
                gaze_grounded=True,
            ),
        ),
    )
    donors, _ = build_donor_pool(recs, geoms, [span], cfg)
    plan = plan_stall_trajectory(span, recs, geoms, donors, cfg, target_rgb=rgbs, donor_rgb=patches)
    assert plan.accepted and plan.donor_ids == (1,)

    # Verify mask alpha lock explicitly over BOTH donor and target apertures
    fit = fit_donor_to_target_geometry(geoms[1], geoms[0], cfg)
    assert fit.valid and fit.eye_transforms is not None
    for side in EYE_SIDES:
        masks = build_eye_periocular_masks(
            side, geoms[1].eyes[side], geoms[0], fit.eye_transforms[side].affine_2x3, cfg
        )
        union_ap = (masks.donor_aperture_mask | masks.target_aperture_mask) & masks.safe_orbital_mask
        assert np.any(masks.target_aperture_mask)
        assert float(np.min(masks.alpha[union_ap])) == pytest.approx(1.0)
        assert not np.any((masks.alpha[union_ap] > 0.0) & (masks.alpha[union_ap] < 1.0))

    comp = composite_stall_span(plan, rgbs, patches, geoms, cfg)
    assert comp.accepted is True
    assert comp.frames[0].outside_mask_changed_pixels == 0


def test_rgb_patch_compositing_is_bit_exact_to_full_frame() -> None:
    """Using lightweight periocular RgbPatch for donor frames yields bit-identical output to full frames."""
    cfg = RecoveryConfig()
    specs = [
        SyntheticClipFrame(
            yaw_deg=-0.4, pitch_deg=5.3, roll_deg=0.6, tx_px=3.0, ty_px=-2.0,
            raw_closure=1.0, cor_closure=0.0, raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        SyntheticClipFrame(
            yaw_deg=-1.0, pitch_deg=4.8, roll_deg=-0.3, tx_px=-2.0, ty_px=1.5,
            raw_closure=0.0, cor_closure=0.0, exposure_scale=0.92,
        ),
    ]
    rgbs, patches, recs, geoms = _render_clip(specs, cfg, width=256)
    spans, _ = detect_stall_spans(recs, cfg)
    donors, _ = build_donor_pool(recs, geoms, spans, cfg)
    plan = plan_stall_trajectory(spans[0], recs, geoms, donors, cfg, target_rgb=rgbs, donor_rgb=patches)
    assert plan.accepted

    comp_full = composite_stall_span(plan, rgbs, rgbs, geoms, cfg)
    comp_patch = composite_stall_span(plan, rgbs, patches, geoms, cfg)
    assert comp_full.accepted and comp_patch.accepted
    np.testing.assert_array_equal(comp_full.frames[0].rgb_u8, comp_patch.frames[0].rgb_u8)
    assert comp_full.max_seam_ring_mae_u8 == pytest.approx(comp_patch.max_seam_ring_mae_u8, abs=1e-9)
    assert comp_full.max_seam_ring_p95_u8 == pytest.approx(comp_patch.max_seam_ring_p95_u8, abs=1e-9)


def test_cli_baseline_v1_reproducibility_and_e2e_ablation(tmp_path: Path) -> None:
    """Verify --baseline-v1 preset, explicit overrides, and E2E baseline refusal vs default acceptance."""
    parser = build_parser()

    # 1. Default v2 preserves strict 14.5 / 32.0 limits with new seam-aware & adaptive features enabled
    cfg_def = _config_from_args(
        parser.parse_args(
            ["recover", "--input", "in.mp4", "--ocular-trace", "tr.jsonl", "--output", "out.mp4"]
        )
    )
    assert cfg_def.max_seam_ring_mae_u8 == pytest.approx(14.5)
    assert cfg_def.max_seam_ring_p95_u8 == pytest.approx(32.0)
    assert cfg_def.seam_aware_donor_selection is True
    assert cfg_def.max_trajectory_retries == 5
    assert cfg_def.adaptive_post_stall_settle is True
    assert cfg_def.max_post_stall_settle_frames == 5
    assert cfg_def.smooth_gain_per_segment is True

    # 2. --baseline-v1 reproduces exact 8034053 config, while explicit flags still override it
    cfg_v1 = _config_from_args(
        parser.parse_args(
            [
                "recover",
                "--baseline-v1",
                "--input",
                "in.mp4",
                "--ocular-trace",
                "tr.jsonl",
                "--output",
                "out.mp4",
            ]
        )
    )
    assert cfg_v1 == RecoveryConfig.baseline_v1()

    cfg_v1_diag = _config_from_args(
        parser.parse_args(
            [
                "recover",
                "--baseline-v1",
                "--max-seam-ring-mae",
                "22.0",
                "--max-seam-ring-p95",
                "80.0",
                "--input",
                "in.mp4",
                "--ocular-trace",
                "tr.jsonl",
                "--output",
                "out.mp4",
            ]
        )
    )
    assert cfg_v1_diag.seam_aware_donor_selection is False
    assert cfg_v1_diag.max_trajectory_retries == 0
    assert cfg_v1_diag.max_seam_ring_mae_u8 == pytest.approx(22.0)
    assert cfg_v1_diag.max_seam_ring_p95_u8 == pytest.approx(80.0)

    # 3. E2E comparison on the two-path single-eye defect clip: baseline-v1 refuses, default v2 accepts!
    specs = _make_two_path_single_eye_defect_clip()
    video_path, trace_path, run_json_path, _, detections = write_synthetic_mp4_and_trace(
        tmp_path / "src", specs, width=224, height=224, fps=25, with_audio=True
    )
    sum_v1 = run_lid_recovery(
        video_path,
        trace_path,
        output_video=tmp_path / "v1" / "corrected.mp4",
        output_dir=tmp_path / "v1",
        run_json_path=run_json_path,
        config=RecoveryConfig.baseline_v1(verify_asset_hashes=False),
        tracker=SyntheticFaceTracker(detections),
    )
    sum_v2 = run_lid_recovery(
        video_path,
        trace_path,
        output_video=tmp_path / "v2" / "corrected.mp4",
        output_dir=tmp_path / "v2",
        run_json_path=run_json_path,
        config=RecoveryConfig(verify_asset_hashes=False),
        tracker=SyntheticFaceTracker(detections),
    )
    assert sum_v1["stalls"][0]["status"] == "refused"
    assert sum_v1["stalls"][0]["worst_seam_p95"]["side"] == "image_left"
    assert sum_v1["pre_encode_invariants"]["all_invariants_ok"] is True

    assert sum_v2["stalls"][0]["status"] == "reconstructed"
    assert sum_v2["stalls"][0]["donor_ids"] == [15, 16, 17, 18]
    assert sum_v2["stalls"][0]["max_seam_ring_p95_u8"] <= 32.0
    assert sum_v2["stalls"][0]["max_seam_ring_mae_u8"] <= 14.5
    assert sum_v2["audio_preservation"]["audio_stream_hash_matched"] is True
    assert sum_v2["pre_encode_invariants"]["all_invariants_ok"] is True

    # Verify diagnostics.json on disk is strictly valid JSON with new fields
    diag_disk = json.loads((tmp_path / "v2" / "diagnostics.json").read_text(encoding="utf-8"))
    assert diag_disk["stalls"][0]["worst_seam_p95"]["seam_ring_p95_u8"] <= 32.0
    assert diag_disk["stalls"][0]["trajectory_attempts_count"] == 1
