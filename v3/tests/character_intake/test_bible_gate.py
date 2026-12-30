"""Unit and local self-check tests for the Photo Bible Consistency Gate (P1.1)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from v3.character_intake.bible_gate import (
    audit_photo_bible,
    write_bible_report,
)
from v3.character_intake.landmarker import (
    LM_CHIN,
    LM_FOREHEAD_MID,
    LM_FOREHEAD_TOP,
    LM_INNER_MOUTH_RING,
    LM_LEFT_BROW,
    LM_LEFT_CHEEK_OUTER,
    LM_LEFT_EYE_INNER,
    LM_LEFT_EYE_OUTER,
    LM_LEFT_IRIS_CENTER,
    LM_LEFT_IRIS_RING,
    LM_LEFT_LID_BOT,
    LM_LEFT_LID_TOP,
    LM_LIP_LOWER_INNER,
    LM_LIP_UPPER_INNER,
    LM_MOUTH_LEFT,
    LM_MOUTH_RIGHT,
    LM_NOSE_BRIDGE,
    LM_NOSE_TIP,
    LM_RIGHT_BROW,
    LM_RIGHT_CHEEK_OUTER,
    LM_RIGHT_EYE_INNER,
    LM_RIGHT_EYE_OUTER,
    LM_RIGHT_IRIS_CENTER,
    LM_RIGHT_IRIS_RING,
    LM_RIGHT_LID_BOT,
    LM_RIGHT_LID_TOP,
    RIGID_CRANIAL_ANCHORS,
    FaceObservation,
    ciede2000,
    umeyama_procrustes,
    write_clean_png,
)


def _base_landmarks_3d(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a realistic synthetic 478x3 facial landmark constellation centered in (W, H)."""
    rng = np.random.default_rng(42)
    cx, cy = width * 0.5, height * 0.5
    pts = np.zeros((478, 3), dtype=np.float64)
    pts[:, 0] = cx + rng.normal(0, 12.0, 478)
    pts[:, 1] = cy + rng.normal(0, 12.0, 478)
    pts[:, 2] = rng.normal(0, 4.0, 478)

    # Canonical anchor layout (outer canthus span = 120 px)
    fixed = {
        LM_LEFT_EYE_OUTER: (cx - 60, cy - 18, 12.0),
        LM_LEFT_EYE_INNER: (cx - 22, cy - 17, 2.0),
        LM_RIGHT_EYE_INNER: (cx + 22, cy - 17, 2.0),
        LM_RIGHT_EYE_OUTER: (cx + 60, cy - 18, 12.0),
        130: (cx - 63, cy - 18, 13.0),
        359: (cx + 63, cy - 18, 13.0),
        155: (cx - 20, cy - 16, 2.0),
        382: (cx + 20, cy - 16, 2.0),
        243: (cx - 24, cy - 19, 3.0),
        463: (cx + 24, cy - 19, 3.0),
        LM_NOSE_BRIDGE: (cx, cy - 22, -6.0),
        6: (cx, cy - 10, -12.0),
        197: (cx, cy + 4, -18.0),
        195: (cx, cy + 16, -22.0),
        5: (cx, cy + 26, -26.0),
        122: (cx - 10, cy - 8, -7.0),
        351: (cx + 10, cy - 8, -7.0),
        188: (cx - 15, cy - 14, -4.0),
        412: (cx + 15, cy - 14, -4.0),
        114: (cx - 18, cy + 2, -2.0),
        343: (cx + 18, cy + 2, -2.0),
        217: (cx - 16, cy + 10, -4.0),
        437: (cx + 16, cy + 10, -4.0),
        LM_NOSE_TIP: (cx, cy + 32, -30.0),
        LM_LEFT_LID_TOP: (cx - 41, cy - 24, 5.0),
        LM_LEFT_LID_BOT: (cx - 41, cy - 12, 5.0),
        LM_RIGHT_LID_TOP: (cx + 41, cy - 24, 5.0),
        LM_RIGHT_LID_BOT: (cx + 41, cy - 12, 5.0),
        LM_LEFT_IRIS_CENTER: (cx - 41, cy - 18, 5.0),
        LM_RIGHT_IRIS_CENTER: (cx + 41, cy - 18, 5.0),
        LM_LEFT_BROW: (cx - 42, cy - 42, 4.0),
        LM_RIGHT_BROW: (cx + 42, cy - 42, 4.0),
        LM_FOREHEAD_TOP: (cx, cy - 105, 16.0),
        LM_FOREHEAD_MID: (cx, cy - 64, 4.0),
        LM_CHIN: (cx, cy + 115, 6.0),
        LM_LEFT_CHEEK_OUTER: (cx - 95, cy + 12, 34.0),
        LM_RIGHT_CHEEK_OUTER: (cx + 95, cy + 12, 34.0),
        LM_MOUTH_LEFT: (cx - 34, cy + 68, -6.0),
        LM_MOUTH_RIGHT: (cx + 34, cy + 68, -6.0),
        LM_LIP_UPPER_INNER: (cx, cy + 67, -14.0),
        LM_LIP_LOWER_INNER: (cx, cy + 69, -14.0),
    }
    for idx, xyz in fixed.items():
        pts[idx] = np.array(xyz, dtype=np.float64)

    for ic, ring in ((LM_LEFT_IRIS_CENTER, LM_LEFT_IRIS_RING), (LM_RIGHT_IRIS_CENTER, LM_RIGHT_IRIS_RING)):
        c = pts[ic]
        offsets = ((8, 0), (0, -8), (-8, 0), (0, 8))
        for r_idx, (dx, dy) in zip(ring, offsets, strict=True):
            pts[r_idx] = np.array([c[0] + dx, c[1] + dy, c[2]], dtype=np.float64)

    # Inner mouth ring around (cx, cy + 68)
    for k, m_idx in enumerate(LM_INNER_MOUTH_RING):
        ang = 2.0 * math.pi * k / len(LM_INNER_MOUTH_RING)
        pts[m_idx] = np.array([cx + 26.0 * math.cos(ang), cy + 68.0 + 2.0 * math.sin(ang), -14.0])
    return pts


def _make_synthetic_still(
    width: int = 640,
    height: int = 480,
    *,
    wall_rgb: tuple[int, int, int] = (180, 178, 174),
    skin_rgb: tuple[int, int, int] = (196, 156, 134),
    hair_rgb: tuple[int, int, int] = (42, 34, 30),
    hairline_y: int = 128,
    skin_texture_sigma: float = 10.0,
    teeth_open: bool = False,
    teeth_half_width: int = 24,
    seed: int = 1,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), wall_rgb, dtype=np.uint8)
    cx, cy = width // 2, height // 2

    # Textured skin oval
    yy, xx = np.mgrid[0:height, 0:width]
    face_mask = (((xx - cx) / 100.0) ** 2 + ((yy - cy) / 122.0) ** 2) <= 1.0
    skin_patch = np.array(skin_rgb, dtype=np.float32) + rng.normal(
        0.0, skin_texture_sigma, size=(height, width, 3)
    ).astype(np.float32)
    img[face_mask] = np.clip(skin_patch[face_mask], 0, 255).astype(np.uint8)

    # Hair band above hairline_y inside head width
    hair_mask = (yy < hairline_y) & (yy > max(12, hairline_y - 70)) & (np.abs(xx - cx) < 105)
    img[hair_mask] = np.array(hair_rgb, dtype=np.uint8)

    # Optional open mouth with bright teeth
    if teeth_open:
        cv2.ellipse(img, (cx, cy + 68), (30, 16), 0, 0, 360, (48, 32, 34), -1)
        cv2.rectangle(
            img,
            (cx - teeth_half_width, cy + 56),
            (cx + teeth_half_width, cy + 68),
            (228, 224, 218),
            -1,
        )
    return img


class _MapFaceAnalyzer:
    """Deterministic fake FaceAnalyzer mapping image mean-signature or checksum to FaceObservation."""

    def __init__(self, obs_by_bytes: dict[bytes, FaceObservation | None]) -> None:
        self._map = obs_by_bytes

    def detect(self, rgb_u8: np.ndarray) -> FaceObservation | None:
        key = rgb_u8[:8, :8, :].tobytes()
        return self._map.get(key)


def _tag_img(img: np.ndarray, tag_id: int) -> np.ndarray:
    out = img.copy()
    # Stamp invisible-to-ROI 4x4 top-left corner tag for unique lookup in _MapFaceAnalyzer
    out[0:2, 0:2, 0] = (tag_id // 16) % 256
    out[0:2, 0:2, 1] = tag_id % 256
    out[0:2, 0:2, 2] = 177
    return out


def _make_obs(
    *,
    width: int = 640,
    height: int = 480,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    lip_gap_px: float = 1.0,
    lid_px: float = 12.0,
    blendshapes: dict[str, float] | None = None,
    rigid_noise_px: float = 0.0,
    eye_scale_factor: float = 1.0,
    focal_scale_factor: float = 1.0,
    seed: int = 0,
) -> FaceObservation:
    pts = _base_landmarks_3d(width, height)
    cx, cy = width * 0.5, height * 0.5

    # Adjust eyelids & mouth opening
    pts[LM_LEFT_LID_TOP, 1] = cy - 18 - 0.5 * lid_px
    pts[LM_LEFT_LID_BOT, 1] = cy - 18 + 0.5 * lid_px
    pts[LM_RIGHT_LID_TOP, 1] = cy - 18 - 0.5 * lid_px
    pts[LM_RIGHT_LID_BOT, 1] = cy - 18 + 0.5 * lid_px

    for k, m_idx in enumerate(LM_INNER_MOUTH_RING):
        ang = 2.0 * math.pi * k / len(LM_INNER_MOUTH_RING)
        pts[m_idx] = np.array(
            [cx + 28.0 * math.cos(ang), cy + 68.0 + max(0.5, 0.55 * lip_gap_px) * math.sin(ang), -14.0]
        )
    # Set inner lip center landmarks AFTER the ring loop so lip_gap_px is exact
    pts[LM_LIP_UPPER_INNER] = np.array([cx, cy + 68 - 0.5 * lip_gap_px, -14.0])
    pts[LM_LIP_LOWER_INNER] = np.array([cx, cy + 68 + 0.5 * lip_gap_px, -14.0])

    # Optional eye spacing deformation (breaks eye_span_drift_pct)
    if abs(eye_scale_factor - 1.0) > 1e-6:
        for idx in (LM_LEFT_EYE_OUTER, LM_RIGHT_EYE_OUTER, 130, 359):
            pts[idx, 0] = cx + (pts[idx, 0] - cx) * eye_scale_factor

    # Optional rigid landmark shape noise (breaks shape_residual_mm)
    if rigid_noise_px > 0.0:
        rng = np.random.default_rng(1000 + seed)
        for idx in RIGID_CRANIAL_ANCHORS:
            pts[idx] += rng.normal(0.0, rigid_noise_px, size=3)

    # Apply realistic rigid 3D rotation around face center for pose simulation
    ry = math.radians(yaw_deg)
    rx = math.radians(-pitch_deg)
    rz = math.radians(-roll_deg)
    R_y = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    R_x = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    R_z = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    R = R_z @ R_y @ R_x
    center = np.array([cx, cy, 0.0], dtype=np.float64)
    pts_rot = (pts - center) @ R.T + center

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = R
    mat[2, 3] = -32.0 * focal_scale_factor

    return FaceObservation(
        image_width=width,
        image_height=height,
        landmarks_3d=pts_rot,
        blendshapes=dict(blendshapes or {}),
        transform_matrix=mat,
        pitch_deg=pitch_deg,
        yaw_deg=yaw_deg,
        roll_deg=roll_deg,
    )


def test_ciede2000_and_procrustes_math() -> None:
    lab_a = np.array([50.0, 2.6772, -79.7751])
    lab_b = np.array([50.0, 0.0, -82.7485])
    assert ciede2000(lab_a, lab_a) == pytest.approx(0.0, abs=1e-12)
    # Sharma et al. (2005) Pair 1 exact reference = 2.0425
    assert ciede2000(lab_a, lab_b) == pytest.approx(2.0425, abs=1e-3)
    assert ciede2000(lab_a, lab_b) == pytest.approx(ciede2000(lab_b, lab_a), abs=1e-12)

    rng = np.random.default_rng(7)
    src = rng.normal(0.0, 25.0, size=(20, 3))
    ang = 0.42
    R_true = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
    dst = 1.15 * (src @ R_true.T) + np.array([10.0, -5.0, 3.0])
    rms, sc, R_est, _ = umeyama_procrustes(src, dst, with_scale=True)
    assert rms < 1e-9
    assert sc == pytest.approx(1.15, abs=1e-9)
    np.testing.assert_allclose(R_est, R_true, atol=1e-9)


def test_regime0_and_minus9_rgb_plate_exposure_flag(tmp_path: Path) -> None:
    pack = tmp_path / "pack_r0"
    obs_map: dict[bytes, FaceObservation | None] = {}

    still = _tag_img(_make_synthetic_still(wall_rgb=(171, 169, 165), seed=1), 1)
    plate = _tag_img(np.full((480, 640, 3), (180, 178, 174), dtype=np.uint8), 2)
    obs_map[still[:8, :8, :].tobytes()] = _make_obs()
    obs_map[plate[:8, :8, :].tobytes()] = None

    write_clean_png(pack / "master-720.png", still)
    write_clean_png(pack / "plate-720.png", plate)

    report = audit_photo_bible(pack, analyzer=_MapFaceAnalyzer(obs_map))
    assert report.regime == "Regime 0"
    assert report.regime_code == 0
    assert report.passed_character_stills == 1
    assert report.overall_ready_for_stage2 is False
    assert report.room_plate_audit.present is True
    assert report.room_plate_audit.exposure_consistent is False
    assert report.room_plate_audit.max_abs_gray_bias is not None
    assert report.room_plate_audit.max_abs_gray_bias == pytest.approx(9.0, abs=0.5)
    assert any("plate_exposure_bias_exceeded" in r for r in report.room_plate_audit.failure_reasons)


def test_regime1_multiview_neutral(tmp_path: Path) -> None:
    pack = tmp_path / "pack_r1"
    obs_map: dict[bytes, FaceObservation | None] = {}

    plate = _tag_img(np.full((480, 640, 3), (180, 178, 174), dtype=np.uint8), 99)
    obs_map[plate[:8, :8, :].tobytes()] = None
    write_clean_png(pack / "room_plate.png", plate)

    poses = [(0.0, 0.0), (-18.0, 0.0), (18.0, 0.0), (0.0, -9.0)]
    for i, (y, p) in enumerate(poses, start=1):
        img = _tag_img(_make_synthetic_still(seed=10 + i), i)
        obs_map[img[:8, :8, :].tobytes()] = _make_obs(yaw_deg=y, pitch_deg=p)
        write_clean_png(pack / f"view_{i:02d}.png", img)

    report = audit_photo_bible(pack, analyzer=_MapFaceAnalyzer(obs_map))
    assert report.regime == "Regime 1"
    assert report.regime_code == 1
    assert report.passed_character_stills == 4
    assert report.room_plate_audit.exposure_consistent is True
    assert {"neutral_frontal", "yaw_left", "yaw_right", "pitch_up", "room_plate"} <= set(
        report.observed_coverage_states
    )


def test_regime2_full_bible_passes_and_defective_stills_rejected(tmp_path: Path) -> None:
    pack = tmp_path / "pack_r2"
    obs_map: dict[bytes, FaceObservation | None] = {}

    plate = _tag_img(np.full((480, 640, 3), (180, 178, 174), dtype=np.uint8), 900)
    obs_map[plate[:8, :8, :].tobytes()] = None
    write_clean_png(pack / "room_plate.png", plate)

    # 13 clean stills covering all 13 character states + room plate = 14 states
    clean_specs = [
        ("01_neutral.png", dict(yaw_deg=0.0), {}),
        ("02_yaw_left.png", dict(yaw_deg=-18.0), {}),
        ("03_yaw_right.png", dict(yaw_deg=18.0), {}),
        ("04_pitch_up.png", dict(pitch_deg=-10.0), {}),
        ("05_pitch_down.png", dict(pitch_deg=10.0), {}),
        ("06_smile_teeth.png", dict(lip_gap_px=12.0, blendshapes={"mouthSmileLeft": 0.65, "mouthSmileRight": 0.62}), dict(teeth_open=True)),
        ("07_vowel_a.png", dict(lip_gap_px=20.0, blendshapes={"jawOpen": 0.55}), dict(teeth_open=True)),
        ("08_vowel_u.png", dict(lip_gap_px=6.0, blendshapes={"mouthPucker": 0.65}), {}),
        ("09_seal.png", dict(lip_gap_px=0.5, blendshapes={"mouthPressLeft": 0.45, "mouthPressRight": 0.45}), {}),
        ("10_blink.png", dict(lid_px=1.5, blendshapes={"eyeBlinkLeft": 0.85, "eyeBlinkRight": 0.85}), {}),
        ("11_brow_raise.png", dict(blendshapes={"browInnerUp": 0.55, "browOuterUpLeft": 0.50, "browOuterUpRight": 0.50}), {}),
        ("12_brow_furrow.png", dict(blendshapes={"browDownLeft": 0.55, "browDownRight": 0.52}), {}),
        ("13_asym_listen.png", dict(roll_deg=8.0, blendshapes={"mouthSmileLeft": 0.35, "mouthSmileRight": 0.05}), {}),
    ]
    for idx, (fname, obs_kw, img_kw) in enumerate(clean_specs, start=1):
        img = _tag_img(_make_synthetic_still(seed=100 + idx, **img_kw), idx)
        obs_map[img[:8, :8, :].tobytes()] = _make_obs(**obs_kw)
        write_clean_png(pack / fname, img)

    # Inject 6 distinct defective stills + 1 rescaled duplicate
    # (a) 3DMM cranial shape residual > 1.5 mm
    bad_shape = _tag_img(_make_synthetic_still(seed=201), 201)
    obs_map[bad_shape[:8, :8, :].tobytes()] = _make_obs(rigid_noise_px=6.0, seed=201)
    write_clean_png(pack / "bad_shape.png", bad_shape)

    # (b) Eye spacing / focal drift > 2%
    bad_eye = _tag_img(_make_synthetic_still(seed=202), 202)
    obs_map[bad_eye[:8, :8, :].tobytes()] = _make_obs(eye_scale_factor=1.12)
    write_clean_png(pack / "bad_eye_spacing.png", bad_eye)

    # (c) Neutral skin ΔE > 4.0
    bad_skin = _tag_img(_make_synthetic_still(skin_rgb=(150, 110, 95), seed=203), 203)
    obs_map[bad_skin[:8, :8, :].tobytes()] = _make_obs()
    write_clean_png(pack / "bad_skin_de.png", bad_skin)

    # (d) Kramer hyper-prototypical caricature (4 AU groups >= 0.88)
    bad_kramer = _tag_img(_make_synthetic_still(seed=204), 204)
    obs_map[bad_kramer[:8, :8, :].tobytes()] = _make_obs(
        blendshapes={
            "mouthSmileLeft": 0.94,
            "mouthSmileRight": 0.94,
            "jawOpen": 0.90,
            "browInnerUp": 0.91,
            "cheekSquintLeft": 0.89,
        }
    )
    write_clean_png(pack / "bad_kramer_au.png", bad_kramer)

    # (e) Kramer waxy plastic skin (sigma=0.0 -> lap_var == 0 < 8.0)
    bad_plastic = _tag_img(_make_synthetic_still(skin_texture_sigma=0.0, seed=205), 205)
    obs_map[bad_plastic[:8, :8, :].tobytes()] = _make_obs()
    write_clean_png(pack / "bad_plastic_skin.png", bad_plastic)

    # (f) Hairline shift (> 4.5% of face height: hairline shifted lower onto forehead)
    bad_hair = _tag_img(_make_synthetic_still(hairline_y=152, seed=206), 206)
    obs_map[bad_hair[:8, :8, :].tobytes()] = _make_obs()
    write_clean_png(pack / "bad_hairline.png", bad_hair)

    # (g) Inconsistent upper dental arch width (narrow teeth vs median)
    bad_teeth = _tag_img(_make_synthetic_still(teeth_open=True, teeth_half_width=12, seed=207), 207)
    obs_map[bad_teeth[:8, :8, :].tobytes()] = _make_obs(
        lip_gap_px=14.0, blendshapes={"mouthSmileLeft": 0.6, "mouthSmileRight": 0.6}
    )
    write_clean_png(pack / "bad_dental_arch.png", bad_teeth)

    report = audit_photo_bible(pack, analyzer=_MapFaceAnalyzer(obs_map))
    assert report.regime == "Regime 2"
    assert report.regime_code == 2
    assert report.passed_character_stills == 13
    assert report.rejected_character_stills == 7
    assert report.overall_ready_for_stage2 is True
    assert report.missing_coverage_states == []

    rej = {r.filename: r.failure_reasons for r in report.rejected_stills}
    assert any("cranial_shape_residual_exceeded" in m for m in rej["bad_shape.png"])
    assert any("eye_spacing_scale_drift_exceeded" in m for m in rej["bad_eye_spacing.png"])
    assert any("skin_photometric_delta_e_exceeded" in m for m in rej["bad_skin_de.png"])
    assert any("kramer_caricature" in m for m in rej["bad_kramer_au.png"])
    assert any("kramer_plastic_skin_anomaly" in m for m in rej["bad_plastic_skin.png"])
    assert any("hairline_shift_detected" in m for m in rej["bad_hairline.png"])
    assert any("dental_arch_width_inconsistent" in m for m in rej["bad_dental_arch.png"])

    jpath, mpath = write_bible_report(report, tmp_path / "out")
    assert jpath.is_file() and mpath.is_file()
    parsed = json.loads(jpath.read_text(encoding="utf-8"))
    assert parsed["regime"] == "Regime 2"
    assert "Regime 2" in mpath.read_text(encoding="utf-8")


@pytest.mark.skipif(
    not Path("v3/.local/r1/banana01/master-720.png").is_file()
    or not Path("v3/.local/r1/portrait-tools/face_landmarker.task").is_file(),
    reason="Local banana01 portrait or MediaPipe task asset unavailable",
)
def test_real_banana01_bible_gate_selfcheck() -> None:
    report = audit_photo_bible(Path("v3/.local/r1/banana01"))
    assert report.regime == "Regime 0"
    assert report.passed_character_stills == 1
    assert report.duplicate_stills == 1
    assert "neutral_frontal" in report.observed_coverage_states
    assert report.room_plate_audit.present is True
    assert report.room_plate_audit.exposure_consistent is False
    assert report.room_plate_audit.max_abs_gray_bias is not None
    assert report.room_plate_audit.max_abs_gray_bias >= 7.0
