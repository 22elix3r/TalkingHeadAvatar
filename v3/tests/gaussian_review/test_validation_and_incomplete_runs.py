"""Offline CPU tests for candidate validation, missing inputs, incomplete runs, and alpha honesty."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from v3.bench.gaussian_review import (
    EXPECTED_YAW_CONVENTION,
    GRID_EXPRESSIONS,
    GRID_YAWS_DEG,
    REQUIRED_RUN_JSON_FIELDS,
    discover_candidates,
    grid_cell_relpath,
    read_png_strict_rgba,
    validate_candidate_dir,
    write_clean_png,
)


def _valid_run_json(cid: str, char_rev: str = "banana01-gemini-v1") -> dict:
    return {
        "backend": f"{cid}_backend",
        "revision": "deadbeef1234",
        "character_revision": char_rev,
        "dimensions": {"width": 512, "height": 512, "channels": 4},
        "pose_convention": {"yaw_positive": EXPECTED_YAW_CONVENTION},
        "frame_count": {"grid_cells": 25},
        "limitations": ["synthetic unit test fixture"],
        "timing_boundaries": {"measured_boundary": "synthetic"},
    }


def _make_rgba_head(yaw_deg: int, *, mode: str = "moving_alpha") -> np.ndarray:
    img = np.zeros((512, 512, 4), dtype=np.uint8)
    rgb = np.full((512, 512, 3), (180, 150, 130), dtype=np.uint8)
    cx = int(round(256 + yaw_deg * 2.5))
    if mode == "opaque":
        img[:, :, 3] = 255
        cv2.circle(rgb, (cx, 256), 130, (215, 175, 150), -1)
        img[:, :, :3] = rgb
    elif mode == "moving_alpha":
        alpha = np.zeros((512, 512), dtype=np.uint8)
        cv2.ellipse(alpha, (cx, 256), (135, 175), 0, 0, 360, 255, -1)
        alpha = cv2.GaussianBlur(alpha, (9, 9), 2.0)
        img[:, :, 3] = alpha
        # Straight alpha: keep bright foreground RGB across soft edge
        img[:, :, :3] = (210, 172, 150)
    elif mode == "static_fake_mask":
        alpha = np.zeros((512, 512), dtype=np.uint8)
        cv2.ellipse(alpha, (256, 256), (135, 175), 0, 0, 360, 255, -1)
        img[:, :, 3] = alpha
        cv2.circle(rgb, (cx, 256), 90, (215, 175, 150), -1)
        img[:, :, :3] = rgb
    elif mode == "premultiplied_bug":
        alpha = np.zeros((512, 512), dtype=np.uint8)
        cv2.ellipse(alpha, (cx, 256), (135, 175), 0, 0, 360, 255, -1)
        alpha = cv2.GaussianBlur(alpha, (21, 21), 5.0)
        img[:, :, 3] = alpha
        # Premultiply RGB by alpha/255 (bug for straight-alpha contract!)
        fg = np.full((512, 512, 3), 220, dtype=np.float32)
        img[:, :, :3] = np.clip(np.rint(fg * (alpha[:, :, None] / 255.0)), 0, 255).astype(np.uint8)
    return img


def _populate_candidate(
    cdir: Path,
    *,
    alpha_mode: str = "moving_alpha",
    skip_cells: set[tuple[str, int]] | None = None,
    run_data: dict | None = None,
) -> None:
    cdir.mkdir(parents=True, exist_ok=True)
    skip = skip_cells or set()
    for expr in GRID_EXPRESSIONS:
        for yaw in GRID_YAWS_DEG:
            if (expr, yaw) in skip:
                continue
            write_clean_png(cdir / grid_cell_relpath(expr, yaw), _make_rgba_head(yaw, mode=alpha_mode))
    if run_data is not None:
        (cdir / "run.json").write_text(json.dumps(run_data, indent=2), encoding="utf-8")


def test_discover_candidates_reports_missing_phase_a_inputs_clearly(tmp_path: Path) -> None:
    vals, missing = discover_candidates(tmp_path, expected_character_revision="banana01-gemini-v1")
    assert [v.candidate_id for v in vals] == ["liveportrait", "uika", "flex1"]
    assert all(v.status == "missing" for v in vals)
    assert len(missing) == 3
    for item in missing:
        assert item["valid_grid_cells"] == 0
        assert item["missing_cell_count"] == 25
        assert item["run_json_present"] is False
        assert set(item["missing_run_json_fields"]) == set(REQUIRED_RUN_JSON_FIELDS)


def test_incomplete_grid_and_corrupt_or_wrong_format_cells(tmp_path: Path) -> None:
    cdir = tmp_path / "uika"
    _populate_candidate(
        cdir,
        skip_cells={("blink", -12), ("round", 6)},
        run_data=_valid_run_json("uika"),
    )
    # Overwrite 3 valid cells with specific schema violations:
    # 1) Wrong dimensions (256x256)
    small = np.full((256, 256, 4), 200, dtype=np.uint8)
    write_clean_png(cdir / grid_cell_relpath("neutral", -12), small)
    # 2) RGB 3-channel instead of RGBA 4-channel
    rgb_only = np.full((512, 512, 3), 180, dtype=np.uint8)
    write_clean_png(cdir / grid_cell_relpath("open", 0), rgb_only)
    # 3) Corrupt PNG bytes
    (cdir / grid_cell_relpath("seal", 12)).write_bytes(b"not a png at all")
    # 4) All-zero alpha
    empty_alpha = np.zeros((512, 512, 4), dtype=np.uint8)
    write_clean_png(cdir / grid_cell_relpath("neutral", 12), empty_alpha)

    val = validate_candidate_dir(cdir, expected_character_revision="banana01-gemini-v1")
    assert val.status == "incomplete"
    assert val.valid_grid_cells == 19
    assert sorted(val.missing_cells) == ["grid/blink/yaw_-12.png", "grid/round/yaw_+06.png"]
    assert "grid/neutral/yaw_-12.png" in val.invalid_cells
    assert any("512x512" in s for s in val.invalid_cells["grid/neutral/yaw_-12.png"])
    assert "grid/open/yaw_+00.png" in val.invalid_cells
    assert any("4_channel_rgba" in s for s in val.invalid_cells["grid/open/yaw_+00.png"])
    assert "grid/seal/yaw_+12.png" in val.invalid_cells
    assert "grid/neutral/yaw_+12.png" in val.invalid_cells
    assert any("empty_all_zero_alpha" in s for s in val.invalid_cells["grid/neutral/yaw_+12.png"])


def test_run_json_missing_fields_aliases_and_convention_warnings(tmp_path: Path) -> None:
    cdir = tmp_path / "flex1"
    bad_run = {
        "backend": "flex1",
        "revision": "abc123",
        "character_revision": "wrong-person-v9",
        "dimensions": [512, 512, 4],
        "pose convention": {"yaw_positive": "subject_right_wrong"},
        "frame count": 25,
        # intentionally omit limitations & timing_boundaries
    }
    _populate_candidate(cdir, run_data=bad_run)
    val = validate_candidate_dir(cdir, expected_character_revision="banana01-gemini-v1")
    assert val.status == "incomplete"
    assert sorted(val.missing_run_json_fields) == ["limitations", "timing_boundaries"]
    assert any("character_revision_mismatch" in w for w in val.run_json_warnings)
    assert any("pose_convention_missing_subject_left_camera_right" in w for w in val.run_json_warnings)
    assert any("supplied_as" in w for w in val.run_json_warnings)


def test_alpha_honesty_opaque_vs_moving_vs_static_fake_vs_premultiplied(tmp_path: Path) -> None:
    # 1. Opaque native RGB (LivePortrait style): valid, NOT flagged as fake mask
    lp_dir = tmp_path / "liveportrait"
    _populate_candidate(lp_dir, alpha_mode="opaque", run_data=_valid_run_json("liveportrait"))
    v_lp = validate_candidate_dir(lp_dir, expected_character_revision="banana01-gemini-v1")
    assert v_lp.status == "complete_valid"
    assert v_lp.alpha_summary["alpha_mode"] == "opaque_full_crop_no_predicted_matte"
    assert v_lp.alpha_summary["suspected_static_or_fake_mask"] is False

    # 2. Moving straight-alpha Gaussian matte: valid, NOT flagged
    uika_dir = tmp_path / "uika"
    _populate_candidate(uika_dir, alpha_mode="moving_alpha", run_data=_valid_run_json("uika"))
    v_uika = validate_candidate_dir(uika_dir, expected_character_revision="banana01-gemini-v1")
    assert v_uika.status == "complete_valid"
    assert v_uika.alpha_summary["alpha_mode"] == "predicted_straight_alpha_matte"
    assert v_uika.alpha_summary["suspected_static_or_fake_mask"] is False
    assert v_uika.alpha_summary["neutral_alpha_l1_diff_yaw_m12_vs_p12"] > 1.0

    # 3. Static fake mask across yaws: caught with warning!
    fake_dir = tmp_path / "fake_mask_cand"
    _populate_candidate(fake_dir, alpha_mode="static_fake_mask", run_data=_valid_run_json("fake_mask_cand"))
    v_fake = validate_candidate_dir(fake_dir, expected_character_revision="banana01-gemini-v1")
    assert v_fake.status == "complete_with_warnings"
    assert v_fake.alpha_summary["suspected_static_or_fake_mask"] is True
    assert any("suspected_static_or_fake_alpha_mask" in w for w in v_fake.run_json_warnings)

    # 4. Premultiplied alpha bug: caught as warning!
    pm_dir = tmp_path / "premult_cand"
    _populate_candidate(pm_dir, alpha_mode="premultiplied_bug", run_data=_valid_run_json("premult_cand"))
    v_pm = validate_candidate_dir(pm_dir, expected_character_revision="banana01-gemini-v1")
    assert v_pm.status == "complete_with_warnings"
    assert len(v_pm.alpha_summary["premultiplied_alpha_warning_cells"]) == 25

    # Direct check on read_png_strict_rgba for non-square image
    nonsq = tmp_path / "nonsq.png"
    cv2.imwrite(str(nonsq), np.full((480, 640, 4), 255, dtype=np.uint8))
    arr, info = read_png_strict_rgba(nonsq)
    assert arr is None
    assert info["valid"] is False
    assert info["square"] is False


def test_flex1_legacy_yaw_alias(tmp_path: Path) -> None:
    run = _valid_run_json("flex1")
    run["pose_convention"] = {"yaw_positive": "subject_left_toward_camera_right"}
    _populate_candidate(tmp_path / "flex1", run_data=run)
    val = validate_candidate_dir(tmp_path / "flex1", expected_character_revision="banana01-gemini-v1")
    assert not val.run_json_warnings
