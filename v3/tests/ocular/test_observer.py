"""Synthetic CPU unit tests for OcularObserver: separated confidences, occlusion gating, smear & expression."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from v3.ocular.contracts import (
    EyeObservation,
    HeadPoseV3,
    LidPhase,
    MP_LEFT_BROW,
    MP_LEFT_CHEEK,
    MP_LEFT_EYE_CONTOUR,
    MP_LEFT_EYE_INNER,
    MP_LEFT_EYE_OUTER,
    MP_LEFT_IRIS_CENTER,
    MP_LEFT_IRIS_RING,
    MP_LEFT_LID_LOWER,
    MP_LEFT_LID_UPPER,
    MP_RIGHT_BROW,
    MP_RIGHT_CHEEK,
    MP_RIGHT_EYE_CONTOUR,
    MP_RIGHT_EYE_INNER,
    MP_RIGHT_EYE_OUTER,
    MP_RIGHT_IRIS_CENTER,
    MP_RIGHT_IRIS_RING,
    MP_RIGHT_LID_LOWER,
    MP_RIGHT_LID_UPPER,
    NATIVE_TICK_48K,
    ObserverConfig,
    OcularContractError,
    OcularGeometryConfig,
)
from v3.ocular.geometry import (
    forward_project_iris_offset_cam_m,
    head_rotation_matrix_from_v3_pose,
)
from v3.ocular.observer import OcularObserver, RawLandmarkFrame, verify_pinned_landmarker


def make_synthetic_landmarks(
    *,
    head_pose: HeadPoseV3 = HeadPoseV3(0.0, 0.0, 0.0),
    left_gaze_yaw_deg: float = -2.2,
    left_gaze_pitch_deg: float = 0.0,
    right_gaze_yaw_deg: float = 2.2,
    right_gaze_pitch_deg: float = 0.0,
    left_aperture_norm: float = 0.105,
    right_aperture_norm: float = 0.105,
    iris_ring_scale_x: float = 1.0,
    iris_ring_scale_y: float = 1.0,
    cheek_lift_norm: float = 0.0,
    brow_drop_norm: float = 0.0,
    lower_lid_lift_norm: float = 0.0,
    eye_span_px: float = 160.0,
    center_xy: tuple[float, float] = (256.0, 240.0),
    cfg: OcularGeometryConfig | None = None,
) -> RawLandmarkFrame:
    """Synthesize geometrically consistent 478 MediaPipe landmarks on a 512x512 canvas."""
    geom = cfg or OcularGeometryConfig()
    rot = head_rotation_matrix_from_v3_pose(head_pose)
    v_span_cam = rot @ np.array([geom.canthus_span_m, 0.0, 0.0])
    proj_span_m = math.hypot(float(v_span_cam[0]), float(v_span_cam[1]))
    px_per_m = eye_span_px / proj_span_m
    cx, cy = center_xy

    def head_to_img(p_head: np.ndarray) -> np.ndarray:
        p_cam = rot @ p_head
        return np.array([cx + p_cam[0] * px_per_m, cy - p_cam[1] * px_per_m], dtype=np.float64)

    pts = np.full((478, 2), [cx, cy], dtype=np.float64)

    # Canthus 3D positions (symmetric around x=0)
    x_outer = 0.5 * geom.canthus_span_m
    x_inner = x_outer - geom.palpebral_width_m
    pts[MP_RIGHT_EYE_OUTER] = head_to_img(np.array([-x_outer, 0.0, 0.0]))
    pts[MP_RIGHT_EYE_INNER] = head_to_img(np.array([-x_inner, 0.0, 0.0]))
    pts[MP_LEFT_EYE_INNER] = head_to_img(np.array([+x_inner, 0.0, 0.0]))
    pts[MP_LEFT_EYE_OUTER] = head_to_img(np.array([+x_outer, 0.0, 0.0]))

    def fill_eye(
        p_neg: np.ndarray,
        p_pos: np.ndarray,
        upper_ids: tuple[int, int, int],
        lower_ids: tuple[int, int, int],
        contour_ids: tuple[int, ...],
        iris_id: int,
        ring_ids: tuple[int, int, int, int],
        ap_norm: float,
        g_yaw_deg: float,
        g_pitch_deg: float,
    ) -> None:
        chord = p_pos - p_neg
        w_eye = float(np.linalg.norm(chord))
        e_x = chord / w_eye
        e_y_up = np.array([e_x[1], -e_x[0]], dtype=np.float64)
        mid = 0.5 * (p_neg + p_pos)
        gap_px = ap_norm * eye_span_px
        low_off = lower_lid_lift_norm * eye_span_px
        y_bot = -0.35 * gap_px + low_off
        y_top = y_bot + gap_px
        # Populate upper & lower lid triplets
        for k, x_frac in enumerate((-0.20, 0.0, 0.20)):
            pts[upper_ids[k]] = mid + (x_frac * w_eye) * e_x + y_top * e_y_up
            pts[lower_ids[k]] = mid + (x_frac * w_eye) * e_x + y_bot * e_y_up
        # Populate remaining contour points neatly around elliptical fissure
        for idx, cid in enumerate(contour_ids):
            if cid in upper_ids or cid in lower_ids or cid in (
                MP_LEFT_EYE_INNER,
                MP_LEFT_EYE_OUTER,
                MP_RIGHT_EYE_INNER,
                MP_RIGHT_EYE_OUTER,
            ):
                continue
            ang = 2.0 * math.pi * idx / len(contour_ids)
            pts[cid] = (
                mid
                + (0.45 * w_eye * math.cos(ang)) * e_x
                + (0.5 * (y_top + y_bot) + 0.5 * gap_px * math.sin(ang)) * e_y_up
            )

        # Forward project true 3D eyeball iris center
        dx_m, dy_m = forward_project_iris_offset_cam_m(
            math.radians(g_yaw_deg), math.radians(g_pitch_deg), rot, geom
        )
        p_iris = mid + np.array([dx_m * px_per_m, -dy_m * px_per_m], dtype=np.float64)
        pts[iris_id] = p_iris

        r_px = geom.iris_radius_m * px_per_m
        rx = r_px * math.cos(math.radians(head_pose.yaw_deg)) * iris_ring_scale_x
        ry = r_px * math.cos(math.radians(head_pose.pitch_deg)) * iris_ring_scale_y
        pts[ring_ids[0]] = p_iris + rx * e_x
        pts[ring_ids[1]] = p_iris + ry * e_y_up
        pts[ring_ids[2]] = p_iris - rx * e_x
        pts[ring_ids[3]] = p_iris - ry * e_y_up

    fill_eye(
        pts[MP_LEFT_EYE_INNER],
        pts[MP_LEFT_EYE_OUTER],
        MP_LEFT_LID_UPPER,
        MP_LEFT_LID_LOWER,
        MP_LEFT_EYE_CONTOUR,
        MP_LEFT_IRIS_CENTER,
        MP_LEFT_IRIS_RING,
        left_aperture_norm,
        left_gaze_yaw_deg,
        left_gaze_pitch_deg,
    )
    fill_eye(
        pts[MP_RIGHT_EYE_OUTER],
        pts[MP_RIGHT_EYE_INNER],
        MP_RIGHT_LID_UPPER,
        MP_RIGHT_LID_LOWER,
        MP_RIGHT_EYE_CONTOUR,
        MP_RIGHT_IRIS_CENTER,
        MP_RIGHT_IRIS_RING,
        right_aperture_norm,
        right_gaze_yaw_deg,
        right_gaze_pitch_deg,
    )

    # Brows and cheeks for expressive closure cues
    brow_y_off = (0.24 - brow_drop_norm) * eye_span_px
    cheek_y_off = (0.26 - cheek_lift_norm) * eye_span_px
    for bid in MP_LEFT_BROW:
        pts[bid] = np.array([cx + 0.35 * eye_span_px, cy - brow_y_off], dtype=np.float64)
    for bid in MP_RIGHT_BROW:
        pts[bid] = np.array([cx - 0.35 * eye_span_px, cy - brow_y_off], dtype=np.float64)
    pts[MP_LEFT_CHEEK] = np.array([cx + 0.35 * eye_span_px, cy + cheek_y_off], dtype=np.float64)
    pts[MP_RIGHT_CHEEK] = np.array([cx - 0.35 * eye_span_px, cy + cheek_y_off], dtype=np.float64)

    mat4 = np.eye(4, dtype=np.float64)
    mat4[:3, :3] = rot
    return RawLandmarkFrame(
        detected=True,
        num_faces=1,
        landmarks_px=pts,
        face_matrix_4x4=mat4,
        head_pose_v3=head_pose,
        image_width=512,
        image_height=512,
    )


def _render_synthetic_eye_rgb(
    frame: RawLandmarkFrame, *, blur_ksize: int = 0, add_flicker_noise: bool = False
) -> np.ndarray:
    """Create a tiny synthetic 512x512 RGB test image (pure geometric circles, no real media)."""
    img = np.full((512, 512, 3), 210, dtype=np.uint8)
    assert frame.landmarks_px is not None
    pts = frame.landmarks_px
    for contour_ids, iris_id in (
        (MP_LEFT_EYE_CONTOUR, MP_LEFT_IRIS_CENTER),
        (MP_RIGHT_EYE_CONTOUR, MP_RIGHT_IRIS_CENTER),
    ):
        poly = np.rint(pts[list(contour_ids)]).astype(np.int32)
        cv2.fillPoly(img, [poly], (242, 240, 238))
        c = tuple(int(round(v)) for v in pts[iris_id])
        cv2.circle(img, c, 10, (55, 65, 80), -1)
        cv2.circle(img, c, 4, (12, 12, 14), -1)
        cv2.circle(img, (c[0] + 3, c[1] - 3), 2, (250, 250, 250), -1)
    if blur_ksize > 1:
        img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)
    if add_flicker_noise:
        rng = np.random.default_rng(123)
        noise = rng.integers(-80, 80, size=img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def test_observer_separates_open_iris_occluded_iris_and_lid_edge_confidences() -> None:
    obs_engine = OcularObserver(ObserverConfig())

    # 1. Clean open eye with rotated head (yaw=+10, roll=+4) and oblique gaze
    open_frame = make_synthetic_landmarks(
        head_pose=HeadPoseV3(yaw_deg=10.0, pitch_deg=-3.0, roll_deg=4.0),
        left_gaze_yaw_deg=7.5,
        left_gaze_pitch_deg=4.0,
        right_gaze_yaw_deg=12.0,
        right_gaze_pitch_deg=4.0,
        left_aperture_norm=0.11,
        right_aperture_norm=0.11,
    )
    o_open = obs_engine.observe(
        open_frame, frame_index=0, first_sample_48k=0, end_sample_48k=NATIVE_TICK_48K
    )
    assert o_open.detected
    assert o_open.tracking_confidence > 0.9
    assert o_open.left_eye.lid_edge_confidence > 0.85
    assert o_open.left_eye.open_iris_confidence > 0.85
    assert o_open.left_eye.occluded_iris_confidence < 0.15
    assert not o_open.left_eye.iris_occluded
    assert o_open.left_eye.gaze_yaw_rad == pytest.approx(math.radians(7.5), abs=1e-3)
    assert o_open.right_eye.gaze_yaw_rad == pytest.approx(math.radians(12.0), abs=1e-3)
    assert o_open.left_eye.gaze_pitch_rad == pytest.approx(math.radians(4.0), abs=1e-3)

    # 2. Cleanly closed eye: lid edge confidence stays HIGH, open iris drops to 0.0, gaze is None!
    closed_frame = make_synthetic_landmarks(
        left_aperture_norm=0.018,
        right_aperture_norm=0.018,
    )
    o_closed = obs_engine.observe(
        closed_frame,
        frame_index=1,
        first_sample_48k=NATIVE_TICK_48K,
        end_sample_48k=2 * NATIVE_TICK_48K,
    )
    assert o_closed.left_eye.lid_edge_confidence > 0.85
    assert o_closed.right_eye.lid_edge_confidence > 0.85
    assert o_closed.left_eye.iris_occluded is True
    assert o_closed.right_eye.iris_occluded is True
    assert o_closed.left_eye.open_iris_confidence == 0.0
    assert o_closed.right_eye.open_iris_confidence == 0.0
    assert o_closed.left_eye.occluded_iris_confidence > 0.85
    assert o_closed.left_eye.gaze_yaw_rad is None
    assert o_closed.left_eye.gaze_pitch_rad is None
    assert o_closed.right_eye.gaze_yaw_rad is None
    assert o_closed.observed_lid_phase == LidPhase.CLOSED


def test_eye_observation_contract_forbids_gaze_when_pupil_occluded() -> None:
    with pytest.raises(OcularContractError, match="Occluded pupil"):
        EyeObservation(
            aperture_norm=0.02,
            eye_aspect_ratio=0.05,
            lid_closure_raw=0.95,
            lid_edge_confidence=0.9,
            pupil_visible_fraction=0.1,
            iris_visible_fraction=0.1,
            open_iris_confidence=0.0,
            occluded_iris_confidence=0.95,
            iris_occluded=True,
            iris_smeared=False,
            gaze_yaw_rad=0.1,
            gaze_pitch_rad=0.0,
        )


def test_observer_detects_smeared_iris_ring_and_rgb_texture_flicker_separate_from_lid_edge() -> None:
    obs_engine = OcularObserver(ObserverConfig())
    # Warm up causal sharpness & flicker baseline with 6 clean open frames
    clean_frame = make_synthetic_landmarks(left_aperture_norm=0.11, right_aperture_norm=0.11)
    clean_rgb = _render_synthetic_eye_rgb(clean_frame)
    for i in range(6):
        o = obs_engine.observe(
            clean_frame,
            frame_index=i,
            first_sample_48k=i * NATIVE_TICK_48K,
            end_sample_48k=(i + 1) * NATIVE_TICK_48K,
            rgb_u8=clean_rgb,
        )
        assert not o.left_eye.iris_smeared
        assert o.left_eye.open_iris_confidence > 0.8

    # Smeared/blurred iris while lids remain OPEN: lid_edge stays high, open_iris drops!
    blurred_rgb = _render_synthetic_eye_rgb(clean_frame, blur_ksize=15)
    o_blur = obs_engine.observe(
        clean_frame,
        frame_index=6,
        first_sample_48k=6 * NATIVE_TICK_48K,
        end_sample_48k=7 * NATIVE_TICK_48K,
        rgb_u8=blurred_rgb,
    )
    assert o_blur.left_eye.lid_edge_confidence > 0.85
    assert o_blur.left_eye.iris_smeared is True
    assert o_blur.left_eye.iris_sharpness_ratio is not None
    assert o_blur.left_eye.iris_sharpness_ratio < 0.55
    assert o_blur.left_eye.open_iris_confidence < 0.35

    # High-frequency RGB texture flicker spike on open lids: flicker flagged while lid edge stays high!
    flicker_rgb = _render_synthetic_eye_rgb(clean_frame, add_flicker_noise=True)
    # Restore one clean frame first so prev_hp is clean
    obs_engine.observe(
        clean_frame,
        frame_index=7,
        first_sample_48k=7 * NATIVE_TICK_48K,
        end_sample_48k=8 * NATIVE_TICK_48K,
        rgb_u8=clean_rgb,
    )
    o_flick = obs_engine.observe(
        clean_frame,
        frame_index=8,
        first_sample_48k=8 * NATIVE_TICK_48K,
        end_sample_48k=9 * NATIVE_TICK_48K,
        rgb_u8=flicker_rgb,
    )
    assert o_flick.left_eye.lid_edge_confidence > 0.85
    assert o_flick.left_eye.iris_texture_flicker > 2.6
    assert o_flick.left_eye.iris_smeared is True
    assert o_flick.left_eye.open_iris_confidence < 0.45

    # Distorted iris ring on open lids (landmarks-only, no RGB needed)
    distorted = make_synthetic_landmarks(
        left_aperture_norm=0.11,
        right_aperture_norm=0.11,
        iris_ring_scale_x=1.8,
        iris_ring_scale_y=0.45,
    )
    o_ring = obs_engine.observe(
        distorted,
        frame_index=9,
        first_sample_48k=9 * NATIVE_TICK_48K,
        end_sample_48k=10 * NATIVE_TICK_48K,
    )
    assert o_ring.left_eye.lid_edge_confidence > 0.85
    assert o_ring.left_eye.iris_smeared is True
    assert o_ring.left_eye.open_iris_confidence < 0.20

    # Binocular vertical disconjugacy (e.g. one eye jumped vertically due to smear)
    disconj = make_synthetic_landmarks(
        left_gaze_pitch_deg=+10.0,
        right_gaze_pitch_deg=-8.0,
    )
    o_dis = obs_engine.observe(
        disconj,
        frame_index=10,
        first_sample_48k=10 * NATIVE_TICK_48K,
        end_sample_48k=11 * NATIVE_TICK_48K,
    )
    assert o_dis.binocular_disconjugacy_rad > math.radians(15.0)
    assert o_dis.left_eye.open_iris_confidence < 0.35
    assert o_dis.right_eye.open_iris_confidence < 0.35


def test_observer_expressive_coactivation_vs_flat_closure_and_tracking_loss() -> None:
    obs_engine = OcularObserver(ObserverConfig())
    # Baseline neutral open frame
    neutral = make_synthetic_landmarks(left_aperture_norm=0.11, right_aperture_norm=0.11)
    obs_engine.observe(neutral, frame_index=0, first_sample_48k=0, end_sample_48k=NATIVE_TICK_48K)

    # Flat non-expressive closure (cheek & brow unmoved)
    flat_closed = make_synthetic_landmarks(left_aperture_norm=0.025, right_aperture_norm=0.025)
    o_flat = obs_engine.observe(
        flat_closed,
        frame_index=1,
        first_sample_48k=NATIVE_TICK_48K,
        end_sample_48k=2 * NATIVE_TICK_48K,
    )
    assert o_flat.expressive_closure_score < 0.20

    # Expressive closure (cheek lift + lower-lid squint + brow furrow)
    expr_closed = make_synthetic_landmarks(
        left_aperture_norm=0.025,
        right_aperture_norm=0.025,
        cheek_lift_norm=0.045,
        lower_lid_lift_norm=0.020,
        brow_drop_norm=0.035,
    )
    o_expr = obs_engine.observe(
        expr_closed,
        frame_index=2,
        first_sample_48k=2 * NATIVE_TICK_48K,
        end_sample_48k=3 * NATIVE_TICK_48K,
    )
    assert o_expr.expressive_closure_score >= 0.70

    # Tracking loss (no face or multiple faces)
    lost = RawLandmarkFrame(detected=False, num_faces=2, failure_reason="multiple_faces_detected")
    o_lost = obs_engine.observe(
        lost,
        frame_index=3,
        first_sample_48k=3 * NATIVE_TICK_48K,
        end_sample_48k=4 * NATIVE_TICK_48K,
    )
    assert not o_lost.detected
    assert o_lost.tracking_confidence == 0.0
    assert o_lost.observed_lid_phase == LidPhase.TRACKING_LOSS_HOLD
    assert o_lost.left_eye.gaze_yaw_rad is None


def test_verify_pinned_landmarker_rejects_missing_and_mismatched_sha(tmp_path) -> None:
    missing = tmp_path / "missing.task"
    with pytest.raises(FileNotFoundError):
        verify_pinned_landmarker(missing)

    fake = tmp_path / "fake.task"
    fake.write_bytes(b"not-a-real-model")
    with pytest.raises(OcularContractError, match="SHA-256 mismatch"):
        verify_pinned_landmarker(fake, expected_sha256="0" * 64)
