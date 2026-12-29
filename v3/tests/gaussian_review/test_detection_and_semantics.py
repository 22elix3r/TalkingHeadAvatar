"""Offline CPU tests for detection failures, framing checks, and mouth/eye expression semantics."""

from __future__ import annotations

import numpy as np
import pytest

from v3.bench.gaussian_review import (
    FaceDetectionResult,
    GRID_EXPRESSIONS,
    GRID_YAWS_DEG,
    LM_CHIN,
    LM_FOREHEAD,
    LM_INNER_MOUTH_RING,
    LM_LEFT_BROW,
    LM_LEFT_EYE_INNER,
    LM_LEFT_EYE_OUTER,
    LM_LEFT_IRIS,
    LM_LEFT_LID_BOT,
    LM_LEFT_LID_TOP,
    LM_LIP_LOWER_INNER,
    LM_LIP_LOWER_OUTER,
    LM_LIP_UPPER_INNER,
    LM_LIP_UPPER_OUTER,
    LM_MOUTH_LEFT,
    LM_MOUTH_RIGHT,
    LM_NOSE_TIP,
    LM_RIGHT_BROW,
    LM_RIGHT_EYE_INNER,
    LM_RIGHT_EYE_OUTER,
    LM_RIGHT_IRIS,
    LM_RIGHT_LID_BOT,
    LM_RIGHT_LID_TOP,
    evaluate_expression_semantics,
    evaluate_framing,
    evaluate_yaw_convention,
    measure_face_landmarks,
)


def make_synthetic_landmarks(
    *,
    yaw_deg: float = 0.0,
    expression: str = "neutral",
    scale: float = 1.0,
    center_xy: tuple[float, float] = (256.0, 250.0),
    override_gap: float | None = None,
    override_mouth_width: float | None = None,
    override_lid: float | None = None,
) -> np.ndarray:
    """Build deterministic 478x2 MediaPipe-compatible landmarks for unit tests."""
    pts = np.zeros((478, 2), dtype=np.float64)
    cx, cy = center_xy
    # Default safe interior placement so non-tested landmarks don't trigger border clipping
    pts[:, 0] = cx
    pts[:, 1] = cy

    cos_y = np.cos(np.deg2rad(yaw_deg))
    nose_shift = 1.55 * yaw_deg * scale
    half_eye_span = 92.0 * scale * (0.98 + 0.02 * cos_y)

    # Eyes
    pts[LM_LEFT_EYE_OUTER] = [cx - half_eye_span, cy]
    pts[LM_LEFT_EYE_INNER] = [cx - half_eye_span * 0.36, cy + 2.0 * scale]
    pts[LM_RIGHT_EYE_INNER] = [cx + half_eye_span * 0.36, cy + 2.0 * scale]
    pts[LM_RIGHT_EYE_OUTER] = [cx + half_eye_span, cy]

    lid_h = 20.0 * scale
    if expression == "blink":
        lid_h = 1.8 * scale
    if override_lid is not None:
        lid_h = override_lid * scale

    lx = 0.5 * (pts[LM_LEFT_EYE_OUTER, 0] + pts[LM_LEFT_EYE_INNER, 0])
    rx = 0.5 * (pts[LM_RIGHT_EYE_INNER, 0] + pts[LM_RIGHT_EYE_OUTER, 0])
    pts[LM_LEFT_LID_TOP] = [lx, cy - 0.5 * lid_h]
    pts[LM_LEFT_LID_BOT] = [lx, cy + 0.5 * lid_h]
    pts[LM_RIGHT_LID_TOP] = [rx, cy - 0.5 * lid_h]
    pts[LM_RIGHT_LID_BOT] = [rx, cy + 0.5 * lid_h]
    pts[LM_LEFT_IRIS] = [lx, cy]
    pts[LM_RIGHT_IRIS] = [rx, cy]
    pts[LM_LEFT_BROW] = [lx, cy - 36.0 * scale]
    pts[LM_RIGHT_BROW] = [rx, cy - 36.0 * scale]

    # Forehead, nose, chin
    pts[LM_FOREHEAD] = [cx, cy - 108.0 * scale]
    pts[LM_NOSE_TIP] = [cx + nose_shift, cy + 78.0 * scale]
    pts[LM_CHIN] = [cx + 0.3 * nose_shift, cy + 216.0 * scale]

    # Mouth geometry by expression
    mouth_half_w = 56.0 * scale * cos_y
    inner_gap = 0.4 * scale
    outer_h = 36.0 * scale
    if expression == "seal":
        inner_gap = 0.2 * scale
        outer_h = 29.0 * scale
    elif expression == "open":
        inner_gap = 25.0 * scale
        outer_h = 58.0 * scale
        mouth_half_w = 51.0 * scale * cos_y
    elif expression == "round":
        inner_gap = 9.0 * scale
        outer_h = 56.0 * scale
        mouth_half_w = 35.0 * scale * cos_y

    if override_gap is not None:
        inner_gap = override_gap * scale
        outer_h = max(outer_h, inner_gap + 22.0 * scale)
    if override_mouth_width is not None:
        mouth_half_w = 0.5 * override_mouth_width * scale * cos_y

    mx = cx + 0.55 * nose_shift
    my = cy + 132.0 * scale
    pts[LM_MOUTH_LEFT] = [mx - mouth_half_w, my]
    pts[LM_MOUTH_RIGHT] = [mx + mouth_half_w, my]
    pts[LM_LIP_UPPER_INNER] = [mx, my - 0.5 * inner_gap]
    pts[LM_LIP_LOWER_INNER] = [mx, my + 0.5 * inner_gap]
    pts[LM_LIP_UPPER_OUTER] = [mx, my - 0.5 * outer_h]
    pts[LM_LIP_LOWER_OUTER] = [mx, my + 0.5 * outer_h]

    # Populate inner lip polygon ring smoothly as an ellipse
    ring_rx = max(4.0, mouth_half_w * 0.72)
    ring_ry = max(0.5, 0.5 * inner_gap)
    for idx_i, lm_idx in enumerate(LM_INNER_MOUTH_RING):
        ang = np.pi + 2.0 * np.pi * (idx_i / len(LM_INNER_MOUTH_RING))
        pts[lm_idx] = [mx + ring_rx * np.cos(ang), my + ring_ry * np.sin(ang)]
    pts[LM_LIP_UPPER_INNER] = [mx, my - 0.5 * inner_gap]
    pts[LM_LIP_LOWER_INNER] = [mx, my + 0.5 * inner_gap]
    return pts


def _measure_synth(yaw: float, expr: str, **kwargs) -> dict:
    pts = make_synthetic_landmarks(yaw_deg=yaw, expression=expr, **kwargs)
    rgb = np.full((512, 512, 3), 120, dtype=np.uint8)
    if expr == "open":
        # Bright upper teeth strip inside open mouth cavity to exercise teeth luminance proxy
        rgb[370:382, 230:282] = (235, 230, 224)
        rgb[382:396, 230:282] = (40, 22, 24)
    det = FaceDetectionResult(
        detected=True,
        num_faces=1,
        landmarks_px=pts,
        pose_euler_deg=(yaw * 0.8, 0.5, 0.0),
    )
    return measure_face_landmarks(det, rgb)


def test_detection_failures_are_never_imputed_and_degrade_cleanly() -> None:
    no_face = measure_face_landmarks(
        FaceDetectionResult(detected=False, num_faces=0, failure_reason="no_face_detected")
    )
    assert no_face["detected"] is False
    assert no_face["failure_reason"] == "no_face_detected"

    multi_face = measure_face_landmarks(
        FaceDetectionResult(detected=False, num_faces=2, failure_reason="multiple_faces_detected")
    )
    assert multi_face["detected"] is False
    assert multi_face["num_faces"] == 2
    assert multi_face["failure_reason"] == "multiple_faces_detected"

    # Grid with 2 dropped detections in neutral still evaluates remaining 3 yaws cleanly
    row_partial = {
        -12: _measure_synth(-12.0, "neutral"),
        -6: no_face,
        0: _measure_synth(0.0, "neutral"),
        6: multi_face,
        12: _measure_synth(12.0, "neutral"),
    }
    yaw_eval = evaluate_yaw_convention(row_partial)
    assert yaw_eval["status"] == "ok"
    assert yaw_eval["valid_yaw_count"] == 3
    assert yaw_eval["commanded_yaws_deg"] == [-12, 0, 12]

    # All-failed grid reports insufficient_valid_cells without crashing
    failed_grid = {e: {y: no_face for y in GRID_YAWS_DEG} for e in GRID_EXPRESSIONS}
    assert evaluate_yaw_convention(failed_grid["neutral"])["status"] == "insufficient_valid_cells"
    assert evaluate_framing(failed_grid)["status"] == "missing_neutral_frontal_detection"
    sem = evaluate_expression_semantics(failed_grid)
    assert sem["proxy_only_not_quality_pass"] is True
    for check in sem["checks"].values():
        assert check["status"] == "insufficient_valid_cells"


def test_expression_semantics_and_defect_detection() -> None:
    # 1. Healthy synthetic grid
    healthy = {
        e: {y: _measure_synth(float(y), e) for y in GRID_YAWS_DEG}
        for e in GRID_EXPRESSIONS
    }
    sem = evaluate_expression_semantics(healthy)
    assert sem["proxy_only_not_quality_pass"] is True
    for cname in (
        "blink_vs_neutral",
        "seal_vs_neutral",
        "open_vs_neutral_and_seal",
        "round_vs_neutral_and_open",
    ):
        assert sem["checks"][cname]["status"] == "observed_expected_direction", cname
    # Teeth proxy populated on open mouth and tagged non-qualifying
    tp = healthy["open"][0]["mouth"]["teeth_cavity_luminance_proxy"]
    assert tp is not None
    assert tp["proxy_only_not_quality_pass"] is True
    assert tp["upper_half_bright_fraction_gt145"] > 0.2
    # Iris socket ratios centered near 0.5
    iris = healthy["neutral"][0]["eyes"]["iris"]
    assert iris["left_x_socket_ratio"] == pytest.approx(0.5, abs=0.05)
    assert iris["right_x_socket_ratio"] == pytest.approx(0.5, abs=0.05)

    # 2. Broken blink (eyelids stay open)
    broken_blink = {e: dict(v) for e, v in healthy.items()}
    broken_blink["blink"] = {y: _measure_synth(float(y), "neutral") for y in GRID_YAWS_DEG}
    assert evaluate_expression_semantics(broken_blink)["checks"]["blink_vs_neutral"]["status"] == "violated"

    # 3. Broken seal (mouth stays wide open)
    broken_seal = {e: dict(v) for e, v in healthy.items()}
    broken_seal["seal"] = {y: _measure_synth(float(y), "open") for y in GRID_YAWS_DEG}
    assert evaluate_expression_semantics(broken_seal)["checks"]["seal_vs_neutral"]["status"] == "violated"

    # 4. Broken open (mouth stays closed)
    broken_open = {e: dict(v) for e, v in healthy.items()}
    broken_open["open"] = {y: _measure_synth(float(y), "seal") for y in GRID_YAWS_DEG}
    assert evaluate_expression_semantics(broken_open)["checks"]["open_vs_neutral_and_seal"]["status"] == "violated"

    # 5. Broken round (mouth widens instead of narrowing)
    broken_round = {e: dict(v) for e, v in healthy.items()}
    broken_round["round"] = {
        y: _measure_synth(float(y), "neutral", override_mouth_width=130.0) for y in GRID_YAWS_DEG
    }
    assert evaluate_expression_semantics(broken_round)["checks"]["round_vs_neutral_and_open"]["status"] == "violated"


def test_framing_evaluation_flags_scale_shift_and_border_clipping() -> None:
    ref = _measure_synth(0.0, "neutral", scale=1.0, center_xy=(256.0, 250.0))
    matched_grid = {
        e: {y: _measure_synth(float(y), e, scale=1.0, center_xy=(256.0, 250.0)) for y in GRID_YAWS_DEG}
        for e in GRID_EXPRESSIONS
    }
    f_ok = evaluate_framing(matched_grid, reference_metrics=ref)
    assert f_ok["status"] == "ok"
    assert f_ok["warnings"] == []
    assert f_ok["vs_approved_source_crop"]["eye_span_ratio_vs_reference"] == pytest.approx(1.0, abs=0.02)

    # Oversized + shifted face that clips chin near bottom border
    bad_grid = {
        e: {y: _measure_synth(float(y), e, scale=1.30, center_xy=(295.0, 290.0)) for y in GRID_YAWS_DEG}
        for e in GRID_EXPRESSIONS
    }
    f_bad = evaluate_framing(bad_grid, reference_metrics=ref)
    assert f_bad["status"] == "warnings"
    assert any("eye_span_scale_mismatch" in w for w in f_bad["warnings"])
    assert any("eye_midpoint_offset_from_reference" in w for w in f_bad["warnings"])
    assert len(f_bad["clipped_cells"]) > 0
