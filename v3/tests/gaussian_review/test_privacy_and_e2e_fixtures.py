"""Offline CPU end-to-end fixture tests, blind output privacy audit, and LivePortrait fixture generator."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from v3.bench.gaussian_review import (
    EXPECTED_YAW_CONVENTION,
    FaceDetectionResult,
    GRID_EXPRESSIONS,
    GRID_YAWS_DEG,
    CameraIntrinsics,
    generate_liveportrait_baseline,
    grid_cell_relpath,
    inspect_png_chunks,
    project_points_3d,
    run_gaussian_review,
    validate_candidate_dir,
    verify_blind_output_privacy,
    write_clean_png,
)
from v3.tests.gaussian_review.test_detection_and_semantics import make_synthetic_landmarks


REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = REPO_ROOT / "v3/character/manifest.json"


def _encode_rgb_marker(expr_idx: int, yaw_deg: int) -> tuple[int, int, int]:
    """Encode deterministic tag into top-left pixel so our offline CPU fake analyzer recovers pose/expr."""
    return (10 + expr_idx * 40, int(yaw_deg + 100), 77)


def _draw_fixture_rgba(expr_idx: int, yaw_deg: int, *, transparent: bool) -> np.ndarray:
    rgba = np.zeros((512, 512, 4), dtype=np.uint8)
    rgb = np.full((512, 512, 3), (182, 174, 166), dtype=np.uint8)
    cx = int(round(256 + yaw_deg * 2.2))
    cv2.ellipse(rgb, (cx, 260), (132, 172), 0, 0, 360, (216, 178, 156), -1)
    rgba[:, :, :3] = rgb
    if transparent:
        alpha = np.zeros((512, 512), dtype=np.uint8)
        cv2.ellipse(alpha, (cx, 260), (138, 178), 0, 0, 360, 255, -1)
        alpha = cv2.GaussianBlur(alpha, (9, 9), 2.0)
        rgba[:, :, 3] = alpha
    else:
        rgba[:, :, 3] = 255
    # Put tiny deterministic marker inside opaque head center so linear compositing preserves it
    r, g, b = _encode_rgb_marker(expr_idx, yaw_deg)
    rgba[250:258, 250:258, :3] = (r, g, b)
    rgba[250:258, 250:258, 3] = 255
    return rgba


class _MarkerFaceAnalyzer:
    """Pure-CPU deterministic FaceAnalyzer for fast offline E2E harness tests."""

    backend_name = "deterministic_unit_test_analyzer"

    def analyze_rgb(self, rgb_512: np.ndarray) -> FaceDetectionResult:
        # Read central marker pixel written by _draw_fixture_rgba or turn video
        r, g, b = [int(v) for v in rgb_512[254, 254]]
        if abs(b - 77) > 12:
            # Neutral default when given e.g. approved source crop
            return FaceDetectionResult(
                detected=True,
                num_faces=1,
                landmarks_px=make_synthetic_landmarks(yaw_deg=0.0, expression="neutral"),
                pose_euler_deg=(0.0, 0.0, 0.0),
            )
        expr_idx = int(np.clip(round((r - 10) / 40.0), 0, len(GRID_EXPRESSIONS) - 1))
        yaw_deg = float(g - 100)
        expr = GRID_EXPRESSIONS[expr_idx]
        pts = make_synthetic_landmarks(yaw_deg=yaw_deg, expression=expr)
        return FaceDetectionResult(
            detected=True,
            num_faces=1,
            landmarks_px=pts,
            pose_euler_deg=(yaw_deg * 0.85, 0.3, -0.1),
        )


def _write_mp4(path: Path, frames_rgb: list[np.ndarray], fps: int = 30) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (512, 512))
    assert writer.isOpened()
    try:
        for fr in frames_rgb:
            writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def _inject_png_text_chunk(png_path: Path, keyword: str, value: str) -> None:
    """Insert a syntactically valid PNG tEXt chunk before IEND to test privacy scanner catches it."""
    raw = png_path.read_bytes()
    iend_pos = raw.rfind(b"\x00\x00\x00\x00IEND")
    assert iend_pos > 0
    payload = keyword.encode("latin-1") + b"\x00" + value.encode("latin-1")
    ctype = b"tEXt"
    crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
    chunk = struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)
    png_path.write_bytes(raw[:iend_pos] + chunk + raw[iend_pos:])


def test_e2e_review_harness_contact_sheets_turn_diagnostics_and_privacy_audit(tmp_path: Path) -> None:
    g_root = tmp_path / "gaussian"
    out_dir = tmp_path / "review_out"

    # Build 3 complete candidates: liveportrait (opaque), uika (RGBA + turn + calibrated anchors + inv_cam), flex1 (RGBA + turn without anchors)
    for cid, transparent in (("liveportrait", False), ("uika", True), ("flex1", True)):
        cdir = g_root / cid
        for e_idx, expr in enumerate(GRID_EXPRESSIONS):
            for yaw in GRID_YAWS_DEG:
                write_clean_png(
                    cdir / grid_cell_relpath(expr, yaw),
                    _draw_fixture_rgba(e_idx, yaw, transparent=transparent),
                )
        run_meta = {
            "backend": f"{cid}_engine_v1",
            "revision": f"rev_{cid}_00112233",
            "character_revision": "banana01-gemini-v1",
            "dimensions": {"width": 512, "height": 512, "channels": 4},
            "pose_convention": {"yaw_positive": EXPECTED_YAW_CONVENTION},
            "frame_count": {"grid_cells": 25, "turn_frames": 11 if cid != "liveportrait" else 0},
            "limitations": ["synthetic offline test"],
            "timing_boundaries": {"measured_boundary": "offline_fixture"},
        }
        (cdir / "run.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    # Add turn.mp4 + turn_inverse_camera.mp4 + calibrated turn_anchors.json to uika
    uika_dir = g_root / "uika"
    turn_yaws = [-12, -9, -6, -3, 0, 3, 6, 9, 12, 6, 0]
    turn_frames = [_draw_fixture_rgba(0, y, transparent=False)[:, :, :3] for y in turn_yaws]
    _write_mp4(uika_dir / "turn.mp4", turn_frames)
    _write_mp4(uika_dir / "turn_inverse_camera.mp4", turn_frames)

    intr = CameraIntrinsics(fx=950.0, fy=950.0, cx=256.0, cy=256.0, convention="opencv")
    anchors_3d = {
        "left_eye_outer": [-0.045, -0.015, -0.065],
        "right_eye_outer": [0.045, -0.015, -0.065],
        "nose_tip": [0.0, 0.010, -0.105],
        "mouth_left": [-0.026, 0.042, -0.075],
        "mouth_right": [0.026, 0.042, -0.075],
        "chin": [0.0, 0.088, -0.070],
    }
    gt_frames = []
    for fid, y in enumerate(turn_yaws):
        r = Rotation.from_euler("y", float(y), degrees=True).as_matrix()
        t = np.array([0.0, 0.0, 0.75], dtype=np.float64)
        # Sanity check projection works
        project_points_3d(np.array([anchors_3d["nose_tip"]]), r, t, intr)
        gt_frames.append(
            {"frame_id": fid, "yaw_deg": float(y), "R_head_to_cam": r.tolist(), "t_head_to_cam": t.tolist()}
        )
    (uika_dir / "turn_anchors.json").write_text(
        json.dumps(
            {
                "intrinsics": {"fx": 950.0, "fy": 950.0, "cx": 256.0, "cy": 256.0, "convention": "opencv"},
                "anchors_3d_head": anchors_3d,
                "frames": gt_frames,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Add turn.mp4 WITHOUT calibrated anchors to flex1
    _write_mp4(g_root / "flex1" / "turn.mp4", turn_frames)

    report = run_gaussian_review(
        gaussian_root=g_root,
        out_dir=out_dir,
        manifest_path=tmp_path / "no_manifest.json",
        repo_root=tmp_path,
        analyzer=_MarkerFaceAnalyzer(),
        seed=424242,
    )

    assert report["complete_candidates"] == ["liveportrait", "uika", "flex1"]
    assert report["missing_inputs"] == []
    assert report["gates"]["phase_a_all_candidates_present"] == "READY_FOR_HUMAN_BLIND_REVIEW"
    assert report["gates"]["human_visual_gate"] == "OPEN_REQUIRES_HUMAN_BLIND_REVIEW"
    assert report["gates"]["proxies_are_not_quality_pass"] is True
    assert report["gates"]["blind_privacy_hygiene"] == "PASS"
    assert report["blind_privacy_audit"]["ok"] is True
    assert report["blind_privacy_audit"]["png_count"] == 13  # 3 option grids + 5 grouped + 5 zoom

    # Check turn diagnostics distinguish apparent 2D motion from calibrated 3D slip
    uika_turn = report["candidates"]["uika"]["turn_diagnostics"]
    assert uika_turn["available"] is True
    assert uika_turn["apparent_motion_2d"]["available"] is True
    assert uika_turn["calibrated_anchor_reprojection"]["available"] is True
    assert uika_turn["inverse_camera_comparison"]["available"] is True
    assert uika_turn["inverse_camera_comparison"]["rgb_mae_u8"]["max"] < 1.0

    flex_turn = report["candidates"]["flex1"]["turn_diagnostics"]
    assert flex_turn["available"] is True
    assert flex_turn["apparent_motion_2d"]["available"] is True
    assert flex_turn["calibrated_anchor_reprojection"]["available"] is False
    assert "turn_anchors.json" in flex_turn["calibrated_anchor_reprojection"]["reason"]

    # Check private labeled sheets & condition key exist
    private_dir = out_dir / "private"
    blind_dir = out_dir / "blind"
    assert (private_dir / "report.json").is_file()
    assert (private_dir / "condition_key.json").is_file()
    assert (private_dir / "missing_inputs.md").is_file()
    assert (private_dir / "contact_sheets" / "alpha_diagnostics.png").is_file()
    for expr in GRID_EXPRESSIONS:
        assert (private_dir / "contact_sheets" / "by_expression" / f"{expr}.png").is_file()
    for yaw in GRID_YAWS_DEG:
        assert (private_dir / "contact_sheets" / "by_yaw" / f"yaw_{yaw:+03d}.png").is_file()

    # Check every PNG in blind/ has zero disallowed metadata chunks
    for png in blind_dir.rglob("*.png"):
        chunk_types = [ct for ct, _ in inspect_png_chunks(png)]
        assert "tEXt" not in chunk_types
        assert "iTXt" not in chunk_types
        assert "zTXt" not in chunk_types

    # Negative privacy test 1: text leak
    leak_md = blind_dir / "notes.md"
    leak_md.write_text("Row 1 looks like UIKA.\n", encoding="utf-8")
    audit_txt = verify_blind_output_privacy(blind_dir)
    assert audit_txt["ok"] is False
    assert any("uika" in i for i in audit_txt["issues"])
    leak_md.unlink()

    # Negative privacy test 2: local path leak
    path_md = blind_dir / "paths.txt"
    path_md.write_text("source: /home/elix3r/projects/TalkingHeadAvatar\n", encoding="utf-8")
    audit_path = verify_blind_output_privacy(blind_dir)
    assert audit_path["ok"] is False
    assert any("filesystem path" in i.lower() or "/home/" in i for i in audit_path["issues"])
    path_md.unlink()

    # Negative privacy test 3: PNG tEXt chunk leak
    target_png = next((blind_dir / "grids").glob("*.png"))
    _inject_png_text_chunk(target_png, "Software", "LivePortrait-v3")
    audit_png = verify_blind_output_privacy(blind_dir)
    assert audit_png["ok"] is False
    assert any("tEXt" in i for i in audit_png["issues"])

    # Negative privacy test 4: multi-view / nano_banana provenance token leak
    mv_md = blind_dir / "view_note.md"
    mv_md.write_text("Option A uses multiview inputs from nano_banana.\n", encoding="utf-8")
    audit_mv = verify_blind_output_privacy(blind_dir)
    assert audit_mv["ok"] is False
    assert any("multiview" in i for i in audit_mv["issues"])
    assert any("nano_banana" in i for i in audit_mv["issues"])
    mv_md.unlink()


def test_multiview_ablation_provenance_autodiscovered_alongside_single_view(tmp_path: Path) -> None:
    g_root = tmp_path / "gaussian"
    out_dir = tmp_path / "review_out"
    for cid, view_mode, vcount in (
        ("liveportrait", "single_view_approved_frontal_still", 1),
        ("uika_multiview", "multi_view_synthesized_reference_ablation", 3),
    ):
        cdir = g_root / cid
        for e_idx, expr in enumerate(GRID_EXPRESSIONS):
            for yaw in GRID_YAWS_DEG:
                write_clean_png(
                    cdir / grid_cell_relpath(expr, yaw),
                    _draw_fixture_rgba(e_idx, yaw, transparent=(cid != "liveportrait")),
                )
        (cdir / "run.json").write_text(
            json.dumps(
                {
                    "backend": f"{cid}_engine",
                    "revision": f"rev_{cid}_abc123",
                    "character_revision": "banana01-gemini-v1",
                    "input_view_mode": view_mode,
                    "view_count": vcount,
                    "synthesized_reference_views_used": vcount > 1,
                    "dimensions": {"width": 512, "height": 512, "channels": 4},
                    "pose_convention": {"yaw_positive": EXPECTED_YAW_CONVENTION},
                    "frame_count": {"grid_cells": 25},
                    "limitations": ["test ablation"],
                    "timing_boundaries": {"measured_boundary": "offline_fixture"},
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    report = run_gaussian_review(
        gaussian_root=g_root,
        out_dir=out_dir,
        manifest_path=tmp_path / "no_manifest.json",
        repo_root=tmp_path,
        analyzer=_MarkerFaceAnalyzer(),
        seed=99,
    )
    assert "uika_multiview" in report["complete_candidates"]
    by_id = {row["candidate_id"]: row for row in report["cross_candidate_summary"]}
    assert by_id["liveportrait"]["input_view_mode"] == "single_view_approved_frontal_still"
    assert by_id["liveportrait"]["view_count"] == 1
    assert by_id["uika_multiview"]["input_view_mode"] == "multi_view_synthesized_reference_ablation"
    assert by_id["uika_multiview"]["view_count"] == 3
    assert report["blind_privacy_audit"]["ok"] is True


def test_generate_liveportrait_baseline_analytic_fixture_conforms_to_shared_convention(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "liveportrait"
    payload = generate_liveportrait_baseline(
        manifest_path=MANIFEST_PATH,
        repo_root=REPO_ROOT,
        out_dir=out_dir,
        with_turn=True,
        turn_frames=12,
        analytic_fixture=True,
    )
    assert payload["frame_count"]["grid_cells"] == 25
    assert payload["frame_count"]["turn_frames"] == 12
    assert (out_dir / "turn.mp4").is_file()
    assert (out_dir / "turn_meta.json").is_file()

    val = validate_candidate_dir(out_dir, expected_character_revision="synthetic-fixture-r1-v1")
    assert val.status == "complete_valid"
    assert val.valid_grid_cells == 25
    assert val.alpha_summary["alpha_mode"] == "opaque_full_crop_no_predicted_matte"
    assert val.alpha_summary["suspected_static_or_fake_mask"] is False
