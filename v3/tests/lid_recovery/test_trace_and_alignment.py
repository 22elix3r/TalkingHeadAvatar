"""CPU regression tests for native ocular_25hz.jsonl loading, alignment validation, and protection rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from v3.lid_recovery.contracts import (
    AlignmentError,
    NATIVE_TICK_48K,
    RecoveryConfig,
    STATUS_PROTECTED_DIRECTED,
    STATUS_PROTECTED_EXPRESSIVE,
    STATUS_RETAINED_UNAFFECTED,
    STATUS_RETAINED_UNFLAGGED_BLINK,
    TraceSchemaError,
)
from v3.lid_recovery.trace import (
    detect_stall_spans,
    load_ocular_trace,
    longest_near_closed_run_ms,
    validate_video_trace_alignment,
)

from .synthetic import SyntheticClipFrame, build_ocular_jsonl_record


def _write_jsonl(path: Path, recs: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    return path


def test_load_native_trace_and_filter_stale_epoch(tmp_path: Path) -> None:
    recs = [
        build_ocular_jsonl_record(0, SyntheticClipFrame(epoch=1), sequence=0),
        # Stale-epoch audit line inserted cleanly between frame 0 and frame 1
        build_ocular_jsonl_record(
            0, SyntheticClipFrame(epoch=0), sequence=1, outcome="rejected_stale_epoch"
        ),
        build_ocular_jsonl_record(1, SyntheticClipFrame(epoch=1), sequence=2),
        build_ocular_jsonl_record(
            2, SyntheticClipFrame(epoch=1), sequence=3, valid_samples_48k=1280
        ),
    ]
    p = _write_jsonl(tmp_path / "ocular_25hz.jsonl", recs)
    loaded = load_ocular_trace(p)
    assert loaded.frame_count == 3
    assert loaded.stale_epoch_count == 1
    assert [r.frame_index for r in loaded.ok_records] == [0, 1, 2]
    assert loaded.ok_records[-1].valid_samples_48k == 1280


def test_reject_30hz_or_resampled_or_nan_or_gaps(tmp_path: Path) -> None:
    # 1. Reject 30 Hz cadence
    r30 = [build_ocular_jsonl_record(0, SyntheticClipFrame(), cadence_hz=30)]
    p30 = _write_jsonl(tmp_path / "t30.jsonl", r30)
    with pytest.raises(TraceSchemaError, match="cadence_hz"):
        load_ocular_trace(p30)

    # 2. Reject resampled trace
    r_res = [
        build_ocular_jsonl_record(0, SyntheticClipFrame(), resample={"method": "linear"})
    ]
    p_res = _write_jsonl(tmp_path / "tres.jsonl", r_res)
    with pytest.raises(TraceSchemaError, match="resample"):
        load_ocular_trace(p_res)

    # 3. Reject NaN constant
    raw_txt = json.dumps(build_ocular_jsonl_record(0, SyntheticClipFrame())).replace(
        '"yaw_deg": -0.8', '"yaw_deg": NaN'
    )
    p_nan = tmp_path / "tnan.jsonl"
    p_nan.write_text(raw_txt + "\n", encoding="utf-8")
    with pytest.raises(TraceSchemaError, match="Non-finite"):
        load_ocular_trace(p_nan)

    # 4. Reject frame index gap
    r_gap = [
        build_ocular_jsonl_record(0, SyntheticClipFrame(), sequence=0),
        build_ocular_jsonl_record(2, SyntheticClipFrame(), sequence=1),
    ]
    p_gap = _write_jsonl(tmp_path / "tgap.jsonl", r_gap)
    with pytest.raises(AlignmentError, match="contiguous frame_index"):
        load_ocular_trace(p_gap)

    # 5. Reject broken 48 kHz sample interval
    bad_iv = build_ocular_jsonl_record(0, SyntheticClipFrame(), sequence=0)
    bad_iv["end_sample_48k"] = NATIVE_TICK_48K + 10
    p_iv = _write_jsonl(tmp_path / "tiv.jsonl", [bad_iv])
    with pytest.raises(AlignmentError, match="48 kHz interval"):
        load_ocular_trace(p_iv)


def test_video_and_run_json_alignment_checks(tmp_path: Path) -> None:
    recs = [
        build_ocular_jsonl_record(i, SyntheticClipFrame(), sequence=i, valid_samples_48k=1280 if i == 3 else NATIVE_TICK_48K)
        for i in range(4)
    ]
    trace = load_ocular_trace(_write_jsonl(tmp_path / "ocular_25hz.jsonl", recs))
    run_ok = tmp_path / "run_ok.json"
    run_ok.write_text(
        json.dumps(
            {
                "run": "synthetic-run-01",
                "frames": 4,
                "fps": 25,
                "raster_size": 256,
                "padded_samples": 640,
            }
        ),
        encoding="utf-8",
    )
    res = validate_video_trace_alignment(
        trace,
        video_frame_count=4,
        fps_num=25,
        fps_den=1,
        video_width=256,
        video_height=256,
        run_json_path=run_ok,
    )
    assert res["aligned_ok"] is True
    assert res["run_json_validated"] is True

    # Frame count mismatch
    with pytest.raises(AlignmentError, match="decoded 5 frames"):
        validate_video_trace_alignment(
            trace, video_frame_count=5, fps_num=25, fps_den=1, video_width=256, video_height=256
        )

    # FPS mismatch (30/1 vs 25/1)
    with pytest.raises(AlignmentError, match="frame rate"):
        validate_video_trace_alignment(
            trace, video_frame_count=4, fps_num=30, fps_den=1, video_width=256, video_height=256
        )

    # run.json padded_samples mismatch
    run_bad = tmp_path / "run_bad.json"
    run_bad.write_text(
        json.dumps(
            {
                "run": "synthetic-run-01",
                "frames": 4,
                "fps": 25,
                "raster_size": 256,
                "padded_samples": 0,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AlignmentError, match="padded_samples"):
        validate_video_trace_alignment(
            trace,
            video_frame_count=4,
            fps_num=25,
            fps_den=1,
            video_width=256,
            video_height=256,
            run_json_path=run_bad,
        )


def test_stall_detection_protects_directed_expressive_unflagged_and_no_hardcoded_indices(
    tmp_path: Path,
) -> None:
    """Verify arbitrary stall placement, post-stall settle, and strict closure protections."""
    specs = [
        # 0..1: open
        SyntheticClipFrame(),
        SyntheticClipFrame(),
        # 2..4: unflagged spontaneous blink
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=1.0, raw_lid_phase="closed", cor_lid_phase="closed",
            closure_classification="spontaneous_blink", iris_occluded=True,
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=1.0, raw_lid_phase="closed", cor_lid_phase="closed",
            closure_classification="spontaneous_blink", iris_occluded=True,
        ),
        SyntheticClipFrame(
            raw_closure=0.40, cor_closure=0.40, raw_lid_phase="reopening", cor_lid_phase="reopening",
            closure_classification="spontaneous_blink",
        ),
        # 5: directed sustained closure (even if stall_corrected were mis-set True!)
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.0, raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True,
            directed_sustained_closure=True, iris_occluded=True,
        ),
        # 6: expressive closure (high expressive_closure_score, even with stall_corrected=True!)
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.0, raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True,
            expressive_closure_score=0.68, iris_occluded=True,
        ),
        # 7..9: genuine false stall at arbitrary indices 7..9
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.65, raw_lid_phase="closed", cor_lid_phase="stall_recovery",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        SyntheticClipFrame(
            raw_closure=1.0, cor_closure=0.30, raw_lid_phase="closed", cor_lid_phase="stall_recovery",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        SyntheticClipFrame(
            raw_closure=0.95, cor_closure=0.0, raw_lid_phase="closed", cor_lid_phase="open",
            closure_classification="false_stall", stall_corrected=True, iris_occluded=True,
        ),
        # 10: post-stall reopening tail lag
        SyntheticClipFrame(
            raw_closure=0.25, cor_closure=0.25, raw_lid_phase="reopening", cor_lid_phase="open",
            closure_classification="none", stall_corrected=False,
        ),
        # 11: clean open after stall
        SyntheticClipFrame(),
    ]
    recs = [build_ocular_jsonl_record(i, s, sequence=i) for i, s in enumerate(specs)]
    trace = load_ocular_trace(_write_jsonl(tmp_path / "ocular_25hz.jsonl", recs))

    # With default post-stall settle enabled
    spans, non_stall = detect_stall_spans(trace.ok_records, RecoveryConfig())
    assert len(spans) == 1
    assert spans[0].core_start == 7
    assert spans[0].core_end == 9
    assert spans[0].effective_end == 10
    assert [f.role for f in spans[0].frames] == [
        "stall_core",
        "stall_core",
        "stall_core",
        "post_stall_settle",
    ]
    assert non_stall[0] == STATUS_RETAINED_UNAFFECTED
    assert non_stall[2] == STATUS_RETAINED_UNFLAGGED_BLINK
    assert non_stall[5] == STATUS_PROTECTED_DIRECTED
    assert non_stall[6] == STATUS_PROTECTED_EXPRESSIVE
    assert spans[0].post_stall_open_frame == 11

    # With post-stall settle disabled: strictly stall_corrected frames 7..9 only
    spans_strict, non_stall_strict = detect_stall_spans(
        trace.ok_records, RecoveryConfig(settle_post_stall_reopening=False)
    )
    assert len(spans_strict) == 1
    assert spans_strict[0].effective_end == 9
    assert 10 in non_stall_strict


def test_longest_near_closed_run_ms() -> None:
    # 5 consecutive closed frames at 25 Hz = 200 ms; 17 frames = 680 ms
    seq = [0.0] * 3 + [1.0] * 5 + [0.2] + [0.95] * 17 + [0.1]
    assert longest_near_closed_run_ms(seq, threshold=0.65, cadence_hz=25) == pytest.approx(680.0)
    assert longest_near_closed_run_ms(seq[:10], threshold=0.65, cadence_hz=25) == pytest.approx(200.0)
