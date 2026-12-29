"""CPU regression tests for smooth Viterbi donor trajectory planning and fail-closed refusals."""

from __future__ import annotations

from v3.lid_recovery.contracts import (
    REASON_EXPRESSION_MISMATCH,
    REASON_GAZE_MISMATCH,
    REASON_LIGHTING_MISMATCH,
    REASON_NO_VALID_DONORS,
    REASON_POSE_MISMATCH,
    REASON_UNTRUSTED_TARGET_GEOMETRY,
    RecoveryConfig,
)
from v3.lid_recovery.geometry import extract_frame_geometry
from v3.lid_recovery.planner import plan_all_stalls
from v3.lid_recovery.trace import _parse_record, detect_stall_spans

from .synthetic import (
    SyntheticClipFrame,
    build_ocular_jsonl_record,
    make_b77_like_synthetic_clip,
    render_synthetic_face,
)


def _index_specs(specs: list[SyntheticClipFrame], cfg: RecoveryConfig):
    recs = []
    geoms = []
    for i, sp in enumerate(specs):
        rgb, det = render_synthetic_face(sp, width=192, height=192, frame_index=i)
        rec = _parse_record(build_ocular_jsonl_record(i, sp, sequence=i), i + 1)
        geom = extract_frame_geometry(i, rgb, det, rec, cfg)
        recs.append(rec)
        geoms.append(geom)
    return recs, geoms


def test_planner_selects_one_smooth_contiguous_donor_trajectory() -> None:
    """On a B77-like clip with a real reopening+open run, DP selects 0-jump contiguous donors."""
    cfg = RecoveryConfig()
    specs = make_b77_like_synthetic_clip()
    recs, geoms = _index_specs(specs, cfg)
    spans, _ = detect_stall_spans(recs, cfg)
    assert len(spans) == 1

    plans, donors, pool_stats = plan_all_stalls(recs, geoms, spans, cfg)
    assert pool_stats["eligible_open_donors"] >= 10
    assert pool_stats["eligible_transitional_donors"] >= 2
    assert len(donors) >= 12

    plan = plans[0]
    assert plan.accepted is True
    assert plan.num_jumps == 0
    assert len(plan.donor_segments) == 1
    # Must start on the real reopening donor (frame 53) and progress monotonically without re-closing!
    assert plan.donor_ids[0] == 53
    assert plan.donor_ids[1] == 54
    assert plan.donor_ids[2] == 55
    assert list(plan.donor_ids) == list(range(53, 53 + len(plan.donor_ids)))
    assert plan.min_confidence >= cfg.min_frame_confidence
    assert plan.mean_confidence >= cfg.min_span_confidence
    # Monotonic reopening closure across the stall
    donor_closures = [pf.donor.raw_closure for pf in plan.frames]
    assert donor_closures[0] >= 0.50
    assert donor_closures[1] < donor_closures[0]
    assert donor_closures[-1] <= 0.10


def test_planner_refuses_pose_gaze_expression_lighting_and_untrusted_target() -> None:
    """Verify fail-closed refusal with accurate reason codes when donors cannot match target."""
    cfg = RecoveryConfig()

    def _base_clip_with_donor_override(**donor_kwargs) -> list[SyntheticClipFrame]:
        return [
            # 0..2: stall (0.65 -> 0.30 -> 0.00)
            SyntheticClipFrame(
                yaw_deg=0.0, pitch_deg=5.0, gaze_yaw_deg=2.0, gaze_pitch_deg=-15.0,
                raw_closure=1.0, cor_closure=0.65, raw_lid_phase="closed", cor_lid_phase="stall_recovery",
                closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
            ),
            SyntheticClipFrame(
                yaw_deg=0.0, pitch_deg=5.0, gaze_yaw_deg=2.0, gaze_pitch_deg=-15.0,
                raw_closure=1.0, cor_closure=0.30, raw_lid_phase="closed", cor_lid_phase="stall_recovery",
                closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
            ),
            SyntheticClipFrame(
                yaw_deg=0.0, pitch_deg=5.0, gaze_yaw_deg=2.0, gaze_pitch_deg=-15.0,
                raw_closure=1.0, cor_closure=0.00, raw_lid_phase="closed", cor_lid_phase="open",
                closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
            ),
            # 3..5: candidate donors with injected mismatch
            SyntheticClipFrame(
                raw_closure=0.60, cor_closure=0.60, raw_lid_phase="reopening",
                cor_lid_phase="reopening", closure_classification="spontaneous_blink",
                iris_occluded=True, **donor_kwargs,
            ),
            SyntheticClipFrame(
                raw_closure=0.30, cor_closure=0.30, raw_lid_phase="reopening",
                cor_lid_phase="reopening", closure_classification="spontaneous_blink",
                **donor_kwargs,
            ),
            SyntheticClipFrame(
                raw_closure=0.00, cor_closure=0.00, raw_lid_phase="open", cor_lid_phase="open",
                **donor_kwargs,
            ),
        ]

    # 1. Pose mismatch (yaw off by 14 deg)
    specs_pose = _base_clip_with_donor_override(yaw_deg=14.0, pitch_deg=5.0, gaze_yaw_deg=2.0, gaze_pitch_deg=-15.0)
    recs, geoms = _index_specs(specs_pose, cfg)
    spans, _ = detect_stall_spans(recs, cfg)
    plans, _, _ = plan_all_stalls(recs, geoms, spans, cfg)
    assert not plans[0].accepted
    assert REASON_NO_VALID_DONORS in plans[0].refusal_reasons
    assert REASON_POSE_MISMATCH in plans[0].refusal_reasons

    # 2. Gaze mismatch (open gaze off by 15 deg)
    specs_gaze = _base_clip_with_donor_override(yaw_deg=0.0, pitch_deg=5.0, gaze_yaw_deg=17.0, gaze_pitch_deg=-15.0)
    recs, geoms = _index_specs(specs_gaze, cfg)
    spans, _ = detect_stall_spans(recs, cfg)
    plans, _, _ = plan_all_stalls(recs, geoms, spans, cfg)
    assert not plans[0].accepted
    assert REASON_GAZE_MISMATCH in plans[0].rejection_histogram

    # 3. Expression mismatch (strongly raised brows on donor vs neutral target)
    specs_expr = _base_clip_with_donor_override(yaw_deg=0.0, pitch_deg=5.0, gaze_yaw_deg=2.0, gaze_pitch_deg=-15.0, brow_offset_px=-14.0)
    recs, geoms = _index_specs(specs_expr, cfg)
    spans, _ = detect_stall_spans(recs, cfg)
    plans, _, _ = plan_all_stalls(recs, geoms, spans, cfg)
    assert not plans[0].accepted
    assert REASON_EXPRESSION_MISMATCH in plans[0].rejection_histogram

    # 4. Lighting mismatch (drastically dimmed donor exposure)
    specs_light = _base_clip_with_donor_override(yaw_deg=0.0, pitch_deg=5.0, gaze_yaw_deg=2.0, gaze_pitch_deg=-15.0, exposure_scale=0.55)
    recs, geoms = _index_specs(specs_light, cfg)
    spans, _ = detect_stall_spans(recs, cfg)
    plans, _, _ = plan_all_stalls(recs, geoms, spans, cfg)
    assert not plans[0].accepted
    assert REASON_LIGHTING_MISMATCH in plans[0].rejection_histogram

    # 5. Untrusted target geometry (face lost on frame 1 of stall)
    specs_lost = _base_clip_with_donor_override(yaw_deg=0.0, pitch_deg=5.0, gaze_yaw_deg=2.0, gaze_pitch_deg=-15.0)
    specs_lost[1] = SyntheticClipFrame(
        yaw_deg=0.0, pitch_deg=5.0, raw_closure=1.0, cor_closure=0.30,
        raw_lid_phase="closed", cor_lid_phase="stall_recovery",
        closure_classification="false_stall", stall_corrected=True,
        iris_occluded=True, face_count=0,
    )
    recs, geoms = _index_specs(specs_lost, cfg)
    spans, _ = detect_stall_spans(recs, cfg)
    plans, _, _ = plan_all_stalls(recs, geoms, spans, cfg)
    assert not plans[0].accepted
    assert REASON_UNTRUSTED_TARGET_GEOMETRY in plans[0].refusal_reasons


def test_smeared_open_frames_excluded_from_open_donor_pool() -> None:
    """Open smeared frames (like pre-blink iris smear) must never be selected for open plateaus."""
    cfg = RecoveryConfig()
    specs = [
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.0, raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        # Smeared open frame (must be excluded!)
        SyntheticClipFrame(raw_closure=0.02, cor_closure=0.02, iris_smeared=True, blur_eye_region=True),
        # Clean crisp open frame (must be selected!)
        SyntheticClipFrame(raw_closure=0.01, cor_closure=0.01, iris_smeared=False),
    ]
    recs, geoms = _index_specs(specs, cfg)
    spans, _ = detect_stall_spans(recs, cfg)
    plans, donors, pool_stats = plan_all_stalls(recs, geoms, spans, cfg)
    assert pool_stats["excluded_open_impure"] == 1
    assert [d.frame_index for d in donors] == [2]
    assert plans[0].accepted and plans[0].donor_ids == (2,)
