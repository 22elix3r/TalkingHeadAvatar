"""Deterministic synthetic talking-head video, landmark, and native 25 Hz ocular trace fixtures."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
from typing import Sequence

import cv2
import numpy as np

from v3.lid_recovery.contracts import (
    EYE_TOPOLOGIES,
    NATIVE_TICK_48K,
    PRESENTATION_RATE_HZ,
)
from v3.lid_recovery.tracking import RawFaceDetection


@dataclass(frozen=True)
class SyntheticClipFrame:
    """Ground-truth specification for one synthetic 25 Hz test frame."""

    yaw_deg: float = -0.8
    pitch_deg: float = 5.0
    roll_deg: float = 0.0
    tx_px: float = 0.0
    ty_px: float = 0.0
    scale: float = 1.0
    raw_closure: float = 0.0  # 0.0=open, 1.0=closed (actual rendered eye closure)
    cor_closure: float = 0.0  # controller target closure
    raw_lid_phase: str = "open"
    cor_lid_phase: str = "open"
    closure_classification: str = "none"
    stall_corrected: bool = False
    directed_sustained_closure: bool = False
    expressive_closure_score: float = 0.02
    gaze_yaw_deg: float = 3.0
    gaze_pitch_deg: float = -15.0
    gaze_observation_accepted: bool = True
    iris_smeared: bool = False
    iris_occluded: bool = False
    brow_offset_px: float = 0.0  # negative raises brow, positive lowers brow toward eye
    cheek_offset_px: float = 0.0  # negative lifts cheek toward eye
    exposure_scale: float = 1.0
    color_tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    light_lr_grad: float = 0.0  # left-to-right shading slope
    tracking_confidence: float = 1.0
    lid_control_confidence: float = 1.0
    gaze_control_confidence: float = 0.72
    face_count: int = 1
    corrupt_anchors: bool = False
    blur_eye_region: bool = False
    ring_occluder_rgb: tuple[int, int, int] | None = None  # simulates glasses/hair/hand on ring
    ring_occluder_sides: tuple[str, ...] = ("image_left", "image_right")
    raw_aperture_norm_override: float | None = None
    epoch: int = 0
    discontinuity: bool = False


def _transform_2d(
    pts: np.ndarray,
    *,
    cx: float,
    cy: float,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    tx_px: float,
    ty_px: float,
    scale: float,
) -> np.ndarray:
    """Apply realistic 2D orthographic-plus-foreshortening head motion around (cx, cy)."""
    rad = math.radians(roll_deg)
    c, s = math.cos(rad), math.sin(rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    # Foreshortening + gentle parallax shift from yaw & pitch
    fx = math.cos(math.radians(yaw_deg))
    fy = math.cos(math.radians(pitch_deg))
    p = pts.copy()
    p[:, 0] *= fx * scale
    p[:, 1] *= fy * scale
    p = p @ rot.T
    p[:, 0] += cx + tx_px + yaw_deg * 1.15
    p[:, 1] += cy + ty_px + pitch_deg * 0.95
    return p


def render_synthetic_face(
    spec: SyntheticClipFrame,
    *,
    width: int = 256,
    height: int = 256,
    frame_index: int = 0,
) -> tuple[np.ndarray, RawFaceDetection]:
    """Render a realistic-topology deterministic face with distinct skin, eyes, brows, and cheeks."""
    cx = 0.5 * width
    cy = 0.48 * height
    u_scale = width / 512.0  # supports 256x256 (fast CPU tests) or 512x512 identically

    # Background + subtle spatial texture (verifies unaffected pixels stay bit-exact)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    bg = np.stack(
        [
            48.0 + 10.0 * np.sin(xx * 0.06 + frame_index * 0.05),
            56.0 + 9.0 * np.cos(yy * 0.05),
            66.0 + 8.0 * np.sin((xx + yy) * 0.04),
        ],
        axis=-1,
    )

    def _pt(x512: float, y512: float) -> np.ndarray:
        arr = np.array([[x512 * u_scale, y512 * u_scale]], dtype=np.float64)
        return _transform_2d(
            arr,
            cx=cx,
            cy=cy,
            yaw_deg=spec.yaw_deg,
            pitch_deg=spec.pitch_deg,
            roll_deg=spec.roll_deg,
            tx_px=spec.tx_px * u_scale,
            ty_px=spec.ty_px * u_scale,
            scale=spec.scale,
        )[0]

    # Face oval in transformed coords
    oval_center = _pt(0.0, 22.0)
    rx_face = 112.0 * u_scale * spec.scale
    ry_face = 148.0 * u_scale * spec.scale
    oval_mask = (
        ((xx - oval_center[0]) / max(1.0, rx_face)) ** 2
        + ((yy - oval_center[1]) / max(1.0, ry_face)) ** 2
    ) <= 1.0

    # Smooth directional skin shading
    x_norm = (xx - oval_center[0]) / max(1.0, rx_face)
    y_norm = (yy - oval_center[1]) / max(1.0, ry_face)
    shade = (
        1.0
        + spec.light_lr_grad * x_norm
        - 0.06 * (x_norm**2)
        - 0.05 * (y_norm**2)
        + 0.015 * np.sin(xx * 0.25) * np.cos(yy * 0.25)
    )
    skin_base = np.array([196.0, 154.0, 130.0], dtype=np.float32)
    tint = np.array(spec.color_tint_rgb, dtype=np.float32) * float(spec.exposure_scale)
    skin = np.clip(skin_base[None, None, :] * tint[None, None, :] * shade[..., None], 0, 255)
    img = np.where(oval_mask[..., None], skin, bg).astype(np.float32)

    # Populate all 478 MediaPipe landmark coordinates accurately
    lms = np.zeros((478, 2), dtype=np.float64)
    # Rigid skull anchors (in 512-centered offsets)
    rigid_canonical = {
        33: (-66.0, -8.0),
        133: (-22.0, -6.0),
        362: (22.0, -6.0),
        263: (66.0, -8.0),
        168: (0.0, -14.0),
        6: (0.0, 2.0),
        197: (0.0, 18.0),
        5: (0.0, 32.0),
        1: (0.0, 46.0),
        10: (0.0, -92.0),
        234: (-106.0, 14.0),
        454: (106.0, 14.0),
        # Mouth context (not rigid orbital)
        61: (-34.0, 86.0),
        291: (34.0, 86.0),
        13: (0.0, 82.0),
        14: (0.0, 90.0),
    }
    for idx, (ox, oy) in rigid_canonical.items():
        lms[idx] = _pt(ox, oy)
    if spec.corrupt_anchors:
        lms[168] += np.array([18.0 * u_scale, -14.0 * u_scale])
        lms[6] += np.array([-15.0 * u_scale, 12.0 * u_scale])

    # Distinct textured cheeks (so any accidental cheek pixel overwrite is blatantly detected!)
    cheek_offsets = {"image_left": (-48.0, 28.0 + spec.cheek_offset_px), "image_right": (48.0, 28.0 + spec.cheek_offset_px)}
    for side, (cx_off, cy_off) in cheek_offsets.items():
        topo = EYE_TOPOLOGIES[side]
        c_pt = _pt(cx_off, cy_off)
        lms[topo.cheek_anchor] = c_pt
        # Paint distinct warm blush + speckle on cheek zone
        r_ck = max(5, int(round(14.0 * u_scale)))
        ck_dist = np.hypot(xx - c_pt[0], yy - c_pt[1])
        ck_w = np.clip(1.0 - ck_dist / float(r_ck), 0.0, 1.0)
        img[..., 0] = np.clip(img[..., 0] + 24.0 * ck_w, 0, 255)
        img[..., 1] = np.clip(img[..., 1] - 10.0 * ck_w, 0, 255)

    # Distinct textured eyebrows (dark hair strokes above each eye!)
    brow_defs = {
        "image_left": (
            [(-74.0, -34.0), (-59.0, -39.0), (-44.0, -40.0), (-30.0, -37.0), (-18.0, -33.0)],
            [(-72.0, -28.0), (-58.0, -33.0), (-44.0, -34.0), (-30.0, -31.0), (-18.0, -27.0)],
        ),
        "image_right": (
            [(18.0, -33.0), (30.0, -37.0), (44.0, -40.0), (59.0, -39.0), (74.0, -34.0)],
            [(18.0, -27.0), (30.0, -31.0), (44.0, -34.0), (58.0, -33.0), (72.0, -28.0)],
        ),
    }
    for side, (up_list, lo_list) in brow_defs.items():
        topo = EYE_TOPOLOGIES[side]
        up_pts = np.array([_pt(x, y + spec.brow_offset_px) for x, y in up_list], dtype=np.float64)
        lo_pts = np.array([_pt(x, y + spec.brow_offset_px) for x, y in lo_list], dtype=np.float64)
        for lm_id, p in zip(topo.brow_upper, up_pts, strict=True):
            lms[lm_id] = p
        for lm_id, p in zip(topo.brow_lower, lo_pts, strict=True):
            lms[lm_id] = p
        brow_poly = np.rint(np.vstack([up_pts, lo_pts[::-1]])).astype(np.int32)
        cv2.fillPoly(img, [brow_poly], (44.0, 34.0, 28.0))

    # Eyes: upper & lower lid curves, sclera, iris, pupil, catchlight, lashes
    open_frac = float(np.clip(1.0 - spec.raw_closure, 0.0, 1.0))
    eye_specs = {
        "image_left": (-66.0, -22.0, -7.0),
        "image_right": (22.0, 66.0, -7.0),
    }
    for side, (x_l, x_r, y_mid) in eye_specs.items():
        topo = EYE_TOPOLOGIES[side]
        n_pts = len(topo.upper_lid)
        s_f = np.linspace(0.0, 1.0, n_pts)
        arch = np.sin(np.pi * s_f) ** 0.85

        up_arch = 11.5 * open_frac
        lo_arch = 6.5 * open_frac
        up_pts = np.array(
            [_pt(x_l + sf * (x_r - x_l), y_mid - up_arch * a) for sf, a in zip(s_f, arch, strict=True)],
            dtype=np.float64,
        )
        lo_pts = np.array(
            [_pt(x_l + sf * (x_r - x_l), y_mid + lo_arch * a) for sf, a in zip(s_f, arch, strict=True)],
            dtype=np.float64,
        )
        # Lock exact canthus endpoints
        up_pts[0] = lms[topo.leftmost_canthus]
        up_pts[-1] = lms[topo.rightmost_canthus]
        lo_pts[0] = lms[topo.leftmost_canthus]
        lo_pts[-1] = lms[topo.rightmost_canthus]
        for lm_id, p in zip(topo.upper_lid, up_pts, strict=True):
            lms[lm_id] = p
        for lm_id, p in zip(topo.lower_lid, lo_pts, strict=True):
            lms[lm_id] = p

        # Iris center shifted by gaze angles
        eye_cx_512 = 0.5 * (x_l + x_r) + spec.gaze_yaw_deg * 0.42
        eye_cy_512 = y_mid + (spec.gaze_pitch_deg + 15.0) * 0.25
        iris_c = _pt(eye_cx_512, eye_cy_512)
        lms[topo.iris_center] = iris_c
        r_iris = 9.0 * u_scale * spec.scale
        for k, lm_id in enumerate(topo.iris_ring):
            ang = k * 0.5 * math.pi
            lms[lm_id] = iris_c + np.array([r_iris * math.cos(ang), r_iris * math.sin(ang)])

        # Render supratarsal lid crease softly above upper lid
        crease_pts = np.rint(
            up_pts - np.array([[0.0, 5.5 * u_scale * (0.4 + 0.6 * open_frac)]])
        ).astype(np.int32)
        cv2.polylines(
            img,
            [crease_pts[1:-1]],
            False,
            (
                float(152.0 * tint[0]),
                float(112.0 * tint[1]),
                float(94.0 * tint[2]),
            ),
            thickness=max(1, int(round(1.5 * u_scale))),
        )

        # Render open/transitional eyeball clipped strictly inside palpebral contour
        ap_mask = np.zeros((height, width), dtype=np.uint8)
        ap_poly = np.rint(np.vstack([up_pts, lo_pts[::-1]])).astype(np.int32)
        cv2.fillPoly(ap_mask, [ap_poly], 255)
        inside_ap = ap_mask > 0

        if open_frac > 0.05 and np.any(inside_ap):
            # Sclera + iris + limbal ring + pupil + catchlight
            sclera = np.clip(
                np.array([232.0, 226.0, 222.0], dtype=np.float32) * tint, 0, 255
            )
            eye_canvas = img.copy()
            eye_canvas[inside_ap] = sclera

            dist_iris = np.hypot(xx - iris_c[0], yy - iris_c[1])
            in_iris = inside_ap & (dist_iris <= r_iris)
            in_limbus = inside_ap & (dist_iris > 0.78 * r_iris) & (dist_iris <= r_iris)
            in_pupil = inside_ap & (dist_iris <= 0.42 * r_iris)
            eye_canvas[in_iris] = np.clip(
                np.array([92.0, 64.0, 44.0], dtype=np.float32) * tint, 0, 255
            )
            eye_canvas[in_limbus] = np.clip(
                np.array([44.0, 30.0, 22.0], dtype=np.float32) * tint, 0, 255
            )
            eye_canvas[in_pupil] = np.array([14.0, 12.0, 12.0], dtype=np.float32)

            # Crisp corneal catchlight
            glint_c = iris_c + np.array([-0.32 * r_iris, -0.32 * r_iris])
            in_glint = inside_ap & (np.hypot(xx - glint_c[0], yy - glint_c[1]) <= max(1.2, 0.16 * r_iris))
            eye_canvas[in_glint] = np.array([250.0, 250.0, 252.0], dtype=np.float32)

            if spec.blur_eye_region:
                blurred = cv2.GaussianBlur(eye_canvas, (9, 9), 3.0)
                eye_canvas[inside_ap] = blurred[inside_ap]

            img[inside_ap] = eye_canvas[inside_ap]

        # Dark upper & lower lash line (creates strong closed seam when raw_closure == 1.0)
        cv2.polylines(
            img,
            [np.rint(up_pts).astype(np.int32)],
            False,
            (28.0, 22.0, 20.0),
            thickness=max(1, int(round(2.4 * u_scale))),
        )
        if open_frac <= 0.08:
            # Extra closed lash seam so any ghosting would be immediately measurable
            mid_lid = 0.5 * (up_pts + lo_pts)
            cv2.polylines(
                img,
                [np.rint(mid_lid).astype(np.int32)],
                False,
                (22.0, 18.0, 16.0),
                thickness=max(2, int(round(3.0 * u_scale))),
            )

        # Optional foreign occluder across the periocular skin ring (e.g., bright green bar)
        if spec.ring_occluder_rgb is not None and side in spec.ring_occluder_sides:
            oc = tuple(float(c) for c in spec.ring_occluder_rgb)
            p_bar = np.rint(lo_pts + np.array([[0.0, 5.5 * u_scale]])).astype(np.int32)
            cv2.polylines(img, [p_bar], False, oc, thickness=max(3, int(round(6.0 * u_scale))))

    rgb_u8 = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    if spec.face_count != 1:
        return rgb_u8, RawFaceDetection(face_count=spec.face_count, landmarks_2d=None)
    return rgb_u8, RawFaceDetection(face_count=1, landmarks_2d=lms)


class SyntheticFaceTracker:
    """Deterministic in-memory FaceTracker matching synthetic rendered frames by index/hash."""

    def __init__(self, detections: Sequence[RawFaceDetection]) -> None:
        self._detections = list(detections)
        self._cursor = 0
        self.landmarker_sha256: str | None = "synthetic-test-landmarker"

    def reset(self) -> None:
        self._cursor = 0

    def detect(self, rgb_u8: np.ndarray) -> RawFaceDetection:
        if self._cursor >= len(self._detections):
            self._cursor = 0
        det = self._detections[self._cursor]
        self._cursor += 1
        return det


def build_ocular_jsonl_record(
    frame_index: int,
    spec: SyntheticClipFrame,
    *,
    sequence: int | None = None,
    run: str = "synthetic-run-01",
    session: str = "synthetic-session",
    character_revision: str = "banana01-gemini-v1",
    outcome: str = "ok",
    valid_samples_48k: int = NATIVE_TICK_48K,
    cadence_hz: int = 25,
    resample: dict | None = None,
) -> dict:
    """Build one strict native 25 Hz v3.ocular JSONL dict matching B77 schema."""
    seq = frame_index if sequence is None else sequence
    first_s = frame_index * NATIVE_TICK_48K
    end_s = first_s + NATIVE_TICK_48K
    gy_rad = math.radians(spec.gaze_yaw_deg)
    gp_rad = math.radians(spec.gaze_pitch_deg)
    vg_rad = 0.08
    raw_ap = (
        float(spec.raw_aperture_norm_override)
        if spec.raw_aperture_norm_override is not None
        else max(0.016, 0.105 * (1.0 - spec.raw_closure))
    )
    open_iris_conf = 0.0 if (spec.iris_occluded or spec.iris_smeared) else 0.72
    occ_iris_conf = 1.0 if spec.iris_occluded else 0.0

    return {
        "schema_version": 1,
        "run": run,
        "session": session,
        "turn": "0",
        "epoch": spec.epoch,
        "sequence": seq,
        "frame_index": frame_index,
        "cadence_hz": cadence_hz,
        "sample_rate_hz": PRESENTATION_RATE_HZ,
        "first_sample_48k": first_s,
        "end_sample_48k": end_s,
        "center_sample_48k": (first_s + end_s) // 2,
        "valid_samples_48k": valid_samples_48k,
        "group_index": frame_index // 28,
        "group_frame_offset": frame_index % 28,
        "is_group_boundary": (frame_index > 0 and frame_index % 28 == 0),
        "character_revision": character_revision,
        "basis_revision": "v3-ocular-binocular-v1",
        "source_basis_revision": "synthetic-pro-test",
        "trace_kind": "synthetic",
        "outcome": outcome,
        "discontinuity": spec.discontinuity,
        "monotonic_ns": seq * 40_000_000,
        "resample": resample,
        "active_directive_id": "dir-closure-1" if spec.directed_sustained_closure else None,
        "directed_sustained_closure": spec.directed_sustained_closure,
        "epoch_transition": False,
        "head_pose_v3": {
            "yaw_deg": spec.yaw_deg,
            "pitch_deg": spec.pitch_deg,
            "roll_deg": spec.roll_deg,
        },
        "confidence": {
            "tracking_confidence": spec.tracking_confidence,
            "left_lid_edge_confidence": 0.98 if spec.tracking_confidence > 0.5 else 0.0,
            "right_lid_edge_confidence": 0.98 if spec.tracking_confidence > 0.5 else 0.0,
            "lid_edge_confidence": 0.98 if spec.tracking_confidence > 0.5 else 0.0,
            "left_open_iris_confidence": open_iris_conf,
            "right_open_iris_confidence": open_iris_conf,
            "open_iris_confidence": open_iris_conf,
            "left_occluded_iris_confidence": occ_iris_conf,
            "right_occluded_iris_confidence": occ_iris_conf,
            "occluded_iris_confidence": occ_iris_conf,
            "iris_texture_flicker": 4.2 if spec.iris_smeared else 0.9,
            "binocular_disconjugacy_rad": 0.004,
            "gaze_observation_accepted": spec.gaze_observation_accepted
            and not spec.iris_occluded
            and not spec.iris_smeared,
            "lid_control_confidence": spec.lid_control_confidence,
            "gaze_control_confidence": spec.gaze_control_confidence,
        },
        "raw": {
            "left_lid_closure": spec.raw_closure,
            "right_lid_closure": spec.raw_closure,
            "mean_lid_closure": spec.raw_closure,
            "left_aperture_norm": raw_ap,
            "right_aperture_norm": raw_ap,
            "mean_aperture_norm": raw_ap,
            "left_pupil_visible_fraction": 0.0 if spec.iris_occluded else 1.0,
            "right_pupil_visible_fraction": 0.0 if spec.iris_occluded else 1.0,
            "left_iris_occluded": spec.iris_occluded,
            "right_iris_occluded": spec.iris_occluded,
            "left_iris_smeared": spec.iris_smeared,
            "right_iris_smeared": spec.iris_smeared,
            "observed_lid_phase": spec.raw_lid_phase,
            "expressive_closure_score": spec.expressive_closure_score,
            "left_gaze_yaw_rad": None if spec.iris_occluded else gy_rad - 0.5 * vg_rad,
            "left_gaze_pitch_rad": None if spec.iris_occluded else gp_rad,
            "right_gaze_yaw_rad": None if spec.iris_occluded else gy_rad + 0.5 * vg_rad,
            "right_gaze_pitch_rad": None if spec.iris_occluded else gp_rad,
            "version_yaw_rad": None if spec.iris_occluded else gy_rad,
            "version_pitch_rad": None if spec.iris_occluded else gp_rad,
            "vergence_rad": None if spec.iris_occluded else vg_rad,
        },
        "corrected": {
            "left_lid_closure": spec.cor_closure,
            "right_lid_closure": spec.cor_closure,
            "left_lid_closure_vel_s": 0.0,
            "right_lid_closure_vel_s": 0.0,
            "left_upper_lid_gaze_coupled": spec.cor_closure,
            "right_upper_lid_gaze_coupled": spec.cor_closure,
            "lid_phase": spec.cor_lid_phase,
            "closure_classification": spec.closure_classification,
            "closed_dwell_ms": 200.0 if spec.stall_corrected else 0.0,
            "stall_corrected": spec.stall_corrected,
            "version_yaw_rad": gy_rad,
            "version_pitch_rad": gp_rad,
            "vergence_rad": vg_rad,
            "version_yaw_vel_rad_s": 0.0,
            "version_pitch_vel_rad_s": 0.0,
            "vergence_vel_rad_s": 0.0,
            "left_gaze_yaw_rad": gy_rad - 0.5 * vg_rad,
            "left_gaze_pitch_rad": gp_rad,
            "right_gaze_yaw_rad": gy_rad + 0.5 * vg_rad,
            "right_gaze_pitch_rad": gp_rad,
            "left_gaze_vec_head": [0.0, 0.0, 1.0],
            "right_gaze_vec_head": [0.0, 0.0, 1.0],
            "fixation_point_head_m": [0.0, 0.0, 0.85],
            "fixation_distance_m": 0.85,
            "left_eye_rot_6d": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "right_eye_rot_6d": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "gaze_phase": "occluded_hold" if spec.iris_occluded else "fixation",
            "saccade_active": False,
            "gaze_held_through_occlusion": spec.iris_occluded,
        },
    }


def write_synthetic_mp4_and_trace(
    tmp_dir: Path,
    specs: Sequence[SyntheticClipFrame],
    *,
    width: int = 256,
    height: int = 256,
    fps: int = 25,
    with_audio: bool = True,
    run: str = "synthetic-run-01",
    padded_samples: int = 0,
    extra_stale_records: Sequence[dict] = (),
) -> tuple[Path, Path, Path, list[np.ndarray], list[RawFaceDetection]]:
    """Generate a synthetic MP4 (with optional 48 kHz AAC audio), ocular_25hz.jsonl, and run.json."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    frames_rgb: list[np.ndarray] = []
    detections: list[RawFaceDetection] = []
    for idx, sp in enumerate(specs):
        rgb, det = render_synthetic_face(sp, width=width, height=height, frame_index=idx)
        frames_rgb.append(rgb)
        detections.append(det)

    video_path = tmp_dir / "take.mp4"
    dur_s = len(specs) / float(fps)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps}/1",
        "-i",
        "-",
    ]
    if with_audio:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:sample_rate={PRESENTATION_RATE_HZ}:duration={dur_s:.6f}",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                str(PRESENTATION_RATE_HZ),
                "-shortest",
            ]
        )
    else:
        cmd.extend(["-map", "0:v:0"])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-crf",
            "10",
            "-pix_fmt",
            "yuv420p",
            "-r",
            f"{fps}/1",
            "-video_track_timescale",
            "12800",
            "-movflags",
            "+faststart",
            str(video_path),
        ]
    )
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for rgb in frames_rgb:
        proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Failed to synthesize test MP4 (rc={rc})")

    # Write ocular_25hz.jsonl
    trace_path = tmp_dir / "ocular_25hz.jsonl"
    lines: list[str] = []
    seq = 0
    for idx, sp in enumerate(specs):
        valid_s = (
            NATIVE_TICK_48K - padded_samples
            if idx == len(specs) - 1
            else NATIVE_TICK_48K
        )
        rec = build_ocular_jsonl_record(
            idx,
            sp,
            sequence=seq,
            run=run,
            valid_samples_48k=valid_s,
            cadence_hz=fps,
        )
        lines.append(json.dumps(rec))
        seq += 1
        for stale in extra_stale_records:
            if stale.get("_insert_after_frame") == idx:
                st = {k: v for k, v in stale.items() if k != "_insert_after_frame"}
                st["sequence"] = seq
                st["monotonic_ns"] = seq * 40_000_000
                lines.append(json.dumps(st))
                seq += 1
    trace_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Write matching run.json
    run_json_path = tmp_dir / "run.json"
    run_json_path.write_text(
        json.dumps(
            {
                "run": run,
                "frames": len(specs),
                "fps": fps,
                "raster_size": width,
                "padded_samples": padded_samples,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return video_path, trace_path, run_json_path, frames_rgb, detections


def make_b77_like_synthetic_clip() -> list[SyntheticClipFrame]:
    """Build a 72-frame synthetic clip mirroring B77's exact behavioral scenarios (no hardcoded IDs):

      - 0..7   : clean open frames
      - 8..12  : unflagged natural spontaneous blink (5 frames = 200 ms, stall_corrected=False)
      - 13..15 : natural reopening transitional frames -> open
      - 16..20 : blink onset & 200 ms closed dwell preceding Stall 0 (5 frames, stall_corrected=False)
      - 21..30 : Stall 0 (10 core frames: 21..23 reopening 0.71->0.38->0.06, 24..30 open 0.00;
                 total raw closure 15 frames = 600 ms -> controller predicts 200 ms)
      - 31     : post-stall raw reopening lag (raw=0.24, raw_ph=reopening, cor_ph=open)
      - 32..36 : clean open frames
      - 37..41 : directed sustained closure (5 frames = 200 ms, MUST be protected!)
      - 42..46 : expressive closure (5 frames, expressive_closure_score=0.72, MUST be protected!)
      - 47..49 : clean open frames
      - 50..52 : natural blink closed (3 frames, unflagged)
      - 53..68 : REAL unbroken contiguous reopening-into-open donor sequence!
                 (53: 0.62 reopening, 54: 0.30 reopening, 55: 0.14 open, 56..68: clean open 0.00)
      - 69..71 : clean open frames
    """
    specs: list[SyntheticClipFrame] = []
    for i in range(72):
        # Gentle natural head motion throughout the take
        yaw = -0.8 + 0.4 * math.sin(i * 0.12)
        pitch = 5.0 + 0.6 * math.cos(i * 0.10)
        roll = 0.2 * math.sin(i * 0.08)

        if 0 <= i <= 7:
            specs.append(SyntheticClipFrame(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll))
        elif 8 <= i <= 12:
            # Unflagged spontaneous blink (200 ms)
            specs.append(
                SyntheticClipFrame(
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    raw_closure=1.0,
                    cor_closure=1.0,
                    raw_lid_phase="closed",
                    cor_lid_phase="closed",
                    closure_classification="spontaneous_blink",
                    iris_occluded=True,
                    gaze_observation_accepted=False,
                )
            )
        elif i == 13:
            specs.append(
                SyntheticClipFrame(
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    raw_closure=0.45,
                    cor_closure=0.45,
                    raw_lid_phase="reopening",
                    cor_lid_phase="reopening",
                    closure_classification="spontaneous_blink",
                    gaze_observation_accepted=False,
                )
            )
        elif i == 14:
            specs.append(
                SyntheticClipFrame(
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    raw_closure=0.16,
                    cor_closure=0.16,
                    raw_lid_phase="reopening",
                    cor_lid_phase="reopening",
                    closure_classification="spontaneous_blink",
                    iris_smeared=True,
                    gaze_observation_accepted=False,
                )
            )
        elif i == 15:
            specs.append(SyntheticClipFrame(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll))
        elif 16 <= i <= 20:
            # Natural 200 ms blink dwell before false stall starts at frame 21
            specs.append(
                SyntheticClipFrame(
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    raw_closure=1.0,
                    cor_closure=0.45 if i == 16 else 1.0,
                    raw_lid_phase="closed",
                    cor_lid_phase="closing" if i == 16 else "closed",
                    closure_classification="spontaneous_blink",
                    iris_occluded=True,
                    gaze_observation_accepted=False,
                )
            )
        elif 21 <= i <= 30:
            # False stall (10 frames; raw stays closed, controller recovers 0.71->0.38->0.06->0.0)
            ramps = {21: 0.71, 22: 0.38, 23: 0.06}
            cor_cl = ramps.get(i, 0.0)
            cor_ph = "stall_recovery" if i <= 24 else "open"
            specs.append(
                SyntheticClipFrame(
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    raw_closure=0.96 if i == 30 else 1.0,
                    cor_closure=cor_cl,
                    raw_lid_phase="closed",
                    cor_lid_phase=cor_ph,
                    closure_classification="false_stall",
                    stall_corrected=True,
                    iris_occluded=True,
                    gaze_observation_accepted=False,
                )
            )
        elif i == 31:
            # Post-stall generator delayed reopening lag
            specs.append(
                SyntheticClipFrame(
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    raw_closure=0.24,
                    cor_closure=0.24,
                    raw_lid_phase="reopening",
                    cor_lid_phase="open",
                    closure_classification="none",
                    stall_corrected=False,
                )
            )
        elif 32 <= i <= 36:
            specs.append(SyntheticClipFrame(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll))
        elif 37 <= i <= 41:
            # Directed sustained closure (MUST remain untouched!)
            specs.append(
                SyntheticClipFrame(
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    raw_closure=1.0,
                    cor_closure=0.96,
                    raw_lid_phase="closed",
                    cor_lid_phase="sustained_expressive",
                    closure_classification="directed_sustained",
                    directed_sustained_closure=True,
                    iris_occluded=True,
                    gaze_observation_accepted=False,
                )
            )
        elif 42 <= i <= 46:
            # Expressive closure (even if stall_corrected were mistakenly True, MUST remain untouched!)
            specs.append(
                SyntheticClipFrame(
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    raw_closure=1.0,
                    cor_closure=0.88,
                    raw_lid_phase="closed",
                    cor_lid_phase="sustained_expressive",
                    closure_classification="observed_expressive",
                    expressive_closure_score=0.72,
                    iris_occluded=True,
                    gaze_observation_accepted=False,
                )
            )
        elif 47 <= i <= 49:
            specs.append(SyntheticClipFrame(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll))
        elif 50 <= i <= 52:
            specs.append(
                SyntheticClipFrame(
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    raw_closure=1.0,
                    cor_closure=1.0,
                    raw_lid_phase="closed",
                    cor_lid_phase="closed",
                    closure_classification="spontaneous_blink",
                    iris_occluded=True,
                    gaze_observation_accepted=False,
                )
            )
        elif i == 53:
            # Real reopening donor start (matches frame 21!)
            specs.append(
                SyntheticClipFrame(
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    raw_closure=0.62,
                    cor_closure=0.62,
                    raw_lid_phase="reopening",
                    cor_lid_phase="reopening",
                    closure_classification="spontaneous_blink",
                    iris_occluded=True,
                    gaze_observation_accepted=False,
                )
            )
        elif i == 54:
            specs.append(
                SyntheticClipFrame(
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    raw_closure=0.30,
                    cor_closure=0.30,
                    raw_lid_phase="reopening",
                    cor_lid_phase="reopening",
                    closure_classification="spontaneous_blink",
                    gaze_observation_accepted=False,
                )
            )
        elif i == 55:
            specs.append(
                SyntheticClipFrame(
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    raw_closure=0.12,
                    cor_closure=0.12,
                    raw_lid_phase="open",
                    cor_lid_phase="open",
                    closure_classification="none",
                    gaze_observation_accepted=True,
                )
            )
        else:
            specs.append(SyntheticClipFrame(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll))

    return specs
