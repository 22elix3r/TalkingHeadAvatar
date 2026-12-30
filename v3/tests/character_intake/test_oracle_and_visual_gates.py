"""Unit and local self-check tests for Oracle-Motion Harness (C0/C1/C2), G1–G4 Gates & Blind Packs."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from v3.character_intake.contracts import (
    EXP_IDX_LABIODENTAL_FV,
    EXP_IDX_LIP_ROUND_U,
    EXP_IDX_MOUTH_CORNER_ASYM,
    SAMPLES_PER_FRAME,
    ControlSequence76D,
)
from v3.character_intake.landmarker import (
    LM_CHIN,
    LM_LEFT_IRIS_CENTER,
    LM_LEFT_IRIS_RING,
    LM_RIGHT_IRIS_CENTER,
    LM_RIGHT_IRIS_RING,
    FaceObservation,
    write_clean_png,
)
from v3.character_intake.oracle_harness import (
    ORACLE_FRAMES,
    ORACLE_INTERRUPT_FRAME,
    audit_blind_directory,
    build_blinded_comparison_pack,
    export_oracle_bundle,
    generate_oracle_15s_sequence,
)
from v3.character_intake.visual_gates import (
    GRID_YAWS_DEG,
    evaluate_grid_visual_gates,
)
from v3.tests.character_intake.test_bible_gate import (
    _make_obs,
    _make_synthetic_still,
    _MapFaceAnalyzer,
    _tag_img,
)


def _draw_synthetic_face_with_glint(
    *,
    yaw_deg: float = 0.0,
    mobile_glint: bool = True,
    blur_sigma: float = 0.0,
    teeth_bright: bool = True,
    wall_rgb: tuple[int, int, int] = (180, 178, 174),
    collar_seam_jump: float = 0.0,
    blink: bool = False,
    blink_blur_sigma: float = 0.0,
    seed: int = 1,
) -> tuple[np.ndarray, FaceObservation]:
    """Render a deterministic 512x512 face with explicit corneal catchlight optics."""
    img = _make_synthetic_still(
        width=512,
        height=512,
        wall_rgb=wall_rgb,
        skin_texture_sigma=14.0,
        teeth_open=teeth_bright,
        seed=seed,
    )
    obs = _make_obs(
        width=512,
        height=512,
        yaw_deg=yaw_deg,
        lip_gap_px=14.0 if teeth_bright else 0.2,
        lid_px=1.5 if blink else 12.0,
    )
    pts = obs.landmarks_2d

    # Draw dark iris disks + corneal specular catchlight
    for c_idx, ring in ((LM_LEFT_IRIS_CENTER, LM_LEFT_IRIS_RING), (LM_RIGHT_IRIS_CENTER, LM_RIGHT_IRIS_RING)):
        ic = pts[c_idx]
        rad = max(6, int(round(float(np.mean([np.linalg.norm(pts[i] - ic) for i in ring])))))
        ix, iy = int(round(ic[0])), int(round(ic[1]))
        if blink:
            # Closed eyelid skin with fine crease texture
            cv2.ellipse(img, (ix, iy), (rad + 6, rad + 2), 0, 0, 360, (186, 148, 128), -1)
            cv2.line(img, (ix - rad, iy), (ix + rad, iy), (112, 82, 72), 2)
        else:
            # Dark textured iris stroma
            cv2.circle(img, (ix, iy), rad, (42, 36, 34), -1)
            cv2.circle(img, (ix, iy), max(2, rad // 3), (18, 16, 16), -1)
            # Physical corneal catchlight shifts linearly with yaw; static SH0 stays pinned!
            dx_norm = (-0.035 * yaw_deg) if mobile_glint else 0.15
            gx = int(round(ic[0] + dx_norm * rad))
            gy = int(round(ic[1] - 0.25 * rad))
            cv2.circle(img, (gx, gy), 2, (252, 252, 252), -1)

    if collar_seam_jump > 0.0:
        chin_y = int(round(pts[LM_CHIN, 1]))
        seam_y = min(500, chin_y + 38)
        img[seam_y:, 140:372] = np.clip(
            img[seam_y:, 140:372].astype(np.float32) - collar_seam_jump, 0, 255
        ).astype(np.uint8)

    if blur_sigma > 0.0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    if blink and blink_blur_sigma > 0.0:
        img = cv2.GaussianBlur(img, (0, 0), blink_blur_sigma)

    return img, obs


def test_oracle_15s_sequence_determinism_and_stress_beats(tmp_path: Path) -> None:
    seq_a = generate_oracle_15s_sequence(character_revision="test-char-v1")
    seq_b = generate_oracle_15s_sequence(character_revision="test-char-v1")

    assert len(seq_a.frames) == ORACLE_FRAMES == 450
    assert seq_a.duration_seconds == pytest.approx(15.0)
    assert seq_a.total_samples_48k == 450 * SAMPLES_PER_FRAME == 720_000
    assert seq_a.sha256() == seq_b.sha256()

    mat = seq_a.to_matrix()
    # C0 yaw (±12°) & unlocked roll (±10°, exceeding legacy ±5°)
    assert float(mat[30:75, 53].max()) >= 11.5
    assert float(mat[30:75, 53].min()) <= -11.5
    assert float(mat[75:120, 55].max()) >= 9.5
    assert float(mat[75:120, 55].min()) <= -9.5

    # C1 isolated beats verified
    assert float(mat[120:155, 74].max()) >= 0.75  # Duchenne smile spread_affect
    assert float(mat[155:180, 73].max()) >= 0.99  # /p b m/ bilabial seal contact
    assert float(mat[155:180, 50].max()) == 0.0  # jaw closed during bilabial seal
    assert float(mat[180:205, EXP_IDX_LABIODENTAL_FV].max()) >= 0.85  # /f v/
    assert float(mat[205:225, 71].max()) >= 0.70 and float(mat[205:225, 72].max()) >= 0.80  # /θ/ tongue
    assert float(mat[225:245, EXP_IDX_LIP_ROUND_U].max()) >= 0.85  # /u/
    assert float(mat[245:270, 50].max()) >= 0.38  # /ɑ/ wide jaw open
    # Mid-turn blink (frame 285 has both eyelids closed AND non-zero yaw)
    assert float(mat[285, 69]) >= 0.90 and abs(float(mat[285, 53])) >= 7.0
    assert float(mat[295:315, EXP_IDX_MOUTH_CORNER_ASYM].max()) >= 0.50  # asymmetric listen

    # C2 mid-vowel interrupt at frame 390: epoch 1 -> 2, phonetic jaw decays in ~100 ms,
    # persistent closed-lip smile affect stays warm (>0.50 at +100 ms)!
    f_pre = seq_a.frames[ORACLE_INTERRUPT_FRAME - 1]
    f_cut = seq_a.frames[ORACLE_INTERRUPT_FRAME]
    f_100ms = seq_a.frames[ORACLE_INTERRUPT_FRAME + 3]
    assert f_pre.epoch == 1 and f_cut.epoch == 2 and f_cut.interrupt_cut is True
    assert float(f_pre.jaw_pose[0]) >= 0.30
    assert float(f_100ms.jaw_pose[0]) <= 0.06
    assert float(f_100ms.affect_expressiveness[0]) >= 0.50

    # Export bundle & verify round-trip + legacy NPZ files
    manifest = export_oracle_bundle(tmp_path / "oracle", character_revision="test-char-v1")
    reloaded = ControlSequence76D.load_jsonl(Path(manifest["oracle_jsonl"]))
    assert reloaded.sha256() == manifest["oracle_sha256"] == seq_a.sha256()
    fl = np.load(manifest["legacy_adapters"]["flex1_135d_npz"])
    assert fl["vector_135"].shape == (450, 135)
    ui = np.load(manifest["legacy_adapters"]["uika_flame_npz"])
    assert ui["expr"].shape == (450, 100) and ui["global_pose"].shape == (450, 3)


def test_visual_gates_synthetic_pass_vs_fail(tmp_path: Path) -> None:
    obs_map: dict[bytes, FaceObservation | None] = {}
    tag = 1

    plate = np.full((512, 512, 3), (180, 178, 174), dtype=np.uint8)
    plate_path = tmp_path / "plate.png"
    write_clean_png(plate_path, plate)

    src_img, src_obs = _draw_synthetic_face_with_glint(yaw_deg=0.0, mobile_glint=True, teeth_bright=False, seed=10)
    src_img = _tag_img(src_img, tag)
    obs_map[src_img[:8, :8, :].tobytes()] = src_obs
    src_path = tmp_path / "source.png"
    write_clean_png(src_path, src_img)
    tag += 1

    def _build_grid(root: Path, *, good: bool) -> Path:
        nonlocal tag
        for yaw in GRID_YAWS_DEG:
            im, ob = _draw_synthetic_face_with_glint(
                yaw_deg=float(yaw),
                mobile_glint=good,
                blur_sigma=0.0 if good else 2.2,
                teeth_bright=False,
                wall_rgb=(180, 178, 174) if good else (171, 169, 165),
                collar_seam_jump=0.0 if good else 35.0,
                seed=20 + yaw,
            )
            im = _tag_img(im, tag)
            obs_map[im[:8, :8, :].tobytes()] = ob
            write_clean_png(root / "grid" / "neutral" / f"yaw_{yaw:+03d}.png", im)
            tag += 1

        for yaw in (-6, 0, 6):
            im_o, ob_o = _draw_synthetic_face_with_glint(
                yaw_deg=float(yaw),
                mobile_glint=good,
                teeth_bright=good,
                seed=50 + yaw,
            )
            im_o = _tag_img(im_o, tag)
            obs_map[im_o[:8, :8, :].tobytes()] = ob_o
            write_clean_png(root / "grid" / "open" / f"yaw_{yaw:+03d}.png", im_o)
            tag += 1

            im_s, ob_s = _draw_synthetic_face_with_glint(
                yaw_deg=float(yaw),
                mobile_glint=good,
                teeth_bright=False,
                seed=70 + yaw,
            )
            if not good:
                ob_s = _make_obs(width=512, height=512, yaw_deg=float(yaw), lip_gap_px=3.0)
            im_s = _tag_img(im_s, tag)
            obs_map[im_s[:8, :8, :].tobytes()] = ob_s
            write_clean_png(root / "grid" / "seal" / f"yaw_{yaw:+03d}.png", im_s)
            tag += 1

        im_b, ob_b = _draw_synthetic_face_with_glint(
            yaw_deg=0.0,
            blink=True,
            blink_blur_sigma=0.0 if good else 3.5,
            teeth_bright=False,
            seed=90,
        )
        im_b = _tag_img(im_b, tag)
        obs_map[im_b[:8, :8, :].tobytes()] = ob_b
        write_clean_png(root / "grid" / "blink" / "yaw_+00.png", im_b)
        tag += 1
        return root

    good_dir = _build_grid(tmp_path / "cand_good", good=True)
    bad_dir = _build_grid(tmp_path / "cand_bad", good=False)
    analyzer = _MapFaceAnalyzer(obs_map)

    rep_good = evaluate_grid_visual_gates(
        good_dir, source_still_path=src_path, room_plate_path=plate_path, analyzer=analyzer
    )
    assert rep_good.g1_micro_texture.passed is True
    assert rep_good.g2_catchlight_mobility.passed is True
    assert rep_good.g2_catchlight_mobility.static_sh0_glint_detected is False
    assert rep_good.g2_catchlight_mobility.mean_r2 >= 0.95
    assert rep_good.g3_oral_eyelid.passed is True
    assert rep_good.g4_background_collar.passed is True
    assert rep_good.overall_g1_g4_passed is True

    rep_bad = evaluate_grid_visual_gates(
        bad_dir, source_still_path=src_path, room_plate_path=plate_path, analyzer=analyzer
    )
    assert rep_bad.g1_micro_texture.passed is False
    assert rep_bad.g1_micro_texture.kill_triggered is True
    assert rep_bad.g2_catchlight_mobility.passed is False
    assert rep_bad.g2_catchlight_mobility.static_sh0_glint_detected is True
    assert rep_bad.g3_oral_eyelid.passed is False
    assert rep_bad.g4_background_collar.passed is False
    assert rep_bad.g4_background_collar.collar_seam_detected is True
    assert rep_bad.overall_g1_g4_passed is False


def test_blinded_pack_privacy_audit_and_matched_h264(tmp_path: Path) -> None:
    # Create two tiny 15-frame synthetic MP4 clips
    v1 = tmp_path / "mssr_avatar.mp4"
    v2 = tmp_path / "ms_uv3dgs_dyadic.mp4"
    for vpath, base_col in ((v1, (140, 120, 110)), (v2, (110, 130, 150))):
        writer = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
        for i in range(15):
            frame = np.full((240, 320, 3), base_col, dtype=np.uint8)
            cv2.circle(frame, (100 + i * 8, 120), 28, (220, 210, 200), -1)
            writer.write(frame)
        writer.release()

    res = build_blinded_comparison_pack(
        [("mssr_avatar", v1), ("ms_uv3dgs_dyadic", v2)],
        tmp_path / "pack_out",
        seed=12345,
        bitrate_kbps=1200,
        encode_h264=True,
    )
    assert res["privacy_audit"]["passed"] is True
    assert Path(res["contact_sheet_png"]).is_file()
    assert res["side_by_side_mp4"] is not None and Path(res["side_by_side_mp4"]).is_file()

    # Unblinded key exists strictly in private/
    key = json.loads(Path(res["private_key"]).read_text(encoding="utf-8"))
    assert {m["candidate_name"] for m in key["mapping"]} == {"mssr_avatar", "ms_uv3dgs_dyadic"}

    # Verify audit catches deliberate token leakage inside blind/
    leak_file = Path(res["blind_dir"]) / "notes.txt"
    leak_file.write_text("Leaked reference to mssr_avatar!", encoding="utf-8")
    failed_audit = audit_blind_directory(
        Path(res["blind_dir"]), extra_forbidden=["mssr_avatar", "ms_uv3dgs_dyadic"]
    )
    assert failed_audit["passed"] is False
    assert any("text_leak" in v for v in failed_audit["violations"])


@pytest.mark.skipif(
    not Path("v3/artifacts/gaussian/flex1/grid/neutral/yaw_+00.png").is_file()
    or not Path("v3/artifacts/gaussian/uika/grid/neutral/yaw_+00.png").is_file()
    or not Path("v3/.local/r1/banana01/master-720.png").is_file()
    or not Path("v3/.local/r1/portrait-tools/face_landmarker.task").is_file(),
    reason="Local FLEX-1/UIKA grids or banana01 assets unavailable",
)
def test_real_flex1_and_uika_visual_gates_reproduce_g1_g2_failures() -> None:
    src = Path("v3/.local/r1/banana01/master-720.png")
    plate = Path("v3/.local/r1/banana01/plate-720.png")

    rep_flex = evaluate_grid_visual_gates(
        Path("v3/artifacts/gaussian/flex1/grid"),
        source_still_path=src,
        room_plate_path=plate,
        candidate_name="flex1",
    )
    assert rep_flex.g1_micro_texture.passed is False
    assert rep_flex.g1_micro_texture.cheek_retention_pct < 35.0
    assert rep_flex.g2_catchlight_mobility.passed is False
    assert rep_flex.g2_catchlight_mobility.static_sh0_glint_detected is True

    rep_uika = evaluate_grid_visual_gates(
        Path("v3/artifacts/gaussian/uika/grid"),
        source_still_path=src,
        room_plate_path=plate,
        candidate_name="uika",
    )
    assert rep_uika.g1_micro_texture.passed is False
    assert rep_uika.g1_micro_texture.cheek_retention_pct < 40.0
    assert rep_uika.g2_catchlight_mobility.passed is False
    assert rep_uika.g2_catchlight_mobility.static_sh0_glint_detected is True
