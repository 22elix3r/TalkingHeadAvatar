"""CPU MediaPipe Face Landmarker observer and head-local binocular feature extraction.

Extracts per-frame ocular observations with strictly separated confidences:
  - ``tracking_confidence``: overall face/eye landmark validity (0 on tracking loss)
  - ``lid_edge_confidence``: upper/lower lid boundary quality (remains high during clean blinks)
  - ``open_iris_confidence``: reliability of unoccluded, un-smeared pupil/iris gaze estimate
  - ``occluded_iris_confidence``: evidence that eyelids occlude the iris/pupil
  - ``iris_texture_flicker`` & ``iris_sharpness_ratio``: high-frequency iris smear/flicker cues
    kept separate from closure duration.

Never emits gaze angles from occluded pupils (``iris_occluded=True`` forces ``gaze_*=None`` and
``open_iris_confidence=0.0``). Never touches the GPU when running MediaPipe.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import hashlib
import math
import os
from pathlib import Path
from typing import Any, Mapping, Protocol

import cv2
import numpy as np

from .contracts import (
    DEFAULT_LANDMARKER_PATH,
    EyeObservation,
    HeadPoseV3,
    LANDMARKER_EXPECTED_SHA256,
    LidPhase,
    MP_LEFT_BROW,
    MP_LEFT_CHEEK,
    MP_LEFT_EYE_CONTOUR,
    MP_LEFT_EYE_INNER,
    MP_LEFT_EYE_OUTER,
    MP_LEFT_IRIS_CENTER,
    MP_LEFT_IRIS_RING,
    MP_LEFT_LID_CENTER_BOT,
    MP_LEFT_LID_CENTER_TOP,
    MP_LEFT_LID_LOWER,
    MP_LEFT_LID_UPPER,
    MP_RIGHT_BROW,
    MP_RIGHT_CHEEK,
    MP_RIGHT_EYE_CONTOUR,
    MP_RIGHT_EYE_INNER,
    MP_RIGHT_EYE_OUTER,
    MP_RIGHT_IRIS_CENTER,
    MP_RIGHT_IRIS_RING,
    MP_RIGHT_LID_CENTER_BOT,
    MP_RIGHT_LID_CENTER_TOP,
    MP_RIGHT_LID_LOWER,
    MP_RIGHT_LID_UPPER,
    NATIVE_TICK_48K,
    ObserverConfig,
    OcularContractError,
    OcularObservation,
)
from .geometry import (
    clamp,
    head_pose_v3_from_mediapipe_matrix,
    head_rotation_matrix_from_v3_pose,
    invert_head_local_gaze_from_camera_offset,
    nearest_so3,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pinned_landmarker(
    model_path: Path = DEFAULT_LANDMARKER_PATH,
    *,
    expected_sha256: str = LANDMARKER_EXPECTED_SHA256,
) -> str:
    """Verify the pinned local Face Landmarker binary exists and matches SHA-256."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Pinned MediaPipe face_landmarker.task not found: {path}")
    actual = sha256_file(path)
    if expected_sha256 and actual != expected_sha256:
        raise OcularContractError(
            f"Pinned face_landmarker.task SHA-256 mismatch: {actual} != {expected_sha256}"
        )
    return actual


def _configure_cpu_software_egl() -> None:
    """Select Mesa llvmpipe EGL on Linux so MediaPipe never touches the NVIDIA GPU."""
    mesa_vendor = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    if mesa_vendor.is_file() and "__EGL_VENDOR_LIBRARY_FILENAMES" not in os.environ:
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(mesa_vendor)
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")


@dataclass(frozen=True)
class RawLandmarkFrame:
    """Detector output for one video frame (real MediaPipe or synthetic test fixture)."""

    detected: bool
    num_faces: int = 1
    failure_reason: str | None = None
    landmarks_px: np.ndarray | None = None  # (468|478, 2) float64 pixel coords
    face_matrix_4x4: np.ndarray | None = None  # (4, 4) float64 MediaPipe transform
    head_pose_v3: HeadPoseV3 | None = None  # Optional direct V3 pose override
    blendshapes: Mapping[str, float] | None = None
    image_width: int = 512
    image_height: int = 512


class LandmarkDetector(Protocol):
    """Protocol implemented by CPU MediaPipe Face Landmarker and synthetic test detectors."""

    backend_name: str
    model_sha256: str | None

    def detect_rgb(self, rgb_u8: np.ndarray) -> RawLandmarkFrame: ...

    def close(self) -> None: ...


class PinnedFaceLandmarker:
    """Strictly CPU offline MediaPipe Face Landmarker with pinned SHA-256 verification."""

    backend_name = "mediapipe_face_landmarker_cpu"

    def __init__(
        self,
        model_path: Path = DEFAULT_LANDMARKER_PATH,
        *,
        expected_sha256: str = LANDMARKER_EXPECTED_SHA256,
        force_software_egl: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.model_sha256 = verify_pinned_landmarker(
            self.model_path, expected_sha256=expected_sha256
        )
        if force_software_egl:
            _configure_cpu_software_egl()

        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(self.model_path),
                delegate=BaseOptions.Delegate.CPU,
            ),
            num_faces=2,
            output_facial_transformation_matrixes=True,
            output_face_blendshapes=True,
        )
        self._detector = vision.FaceLandmarker.create_from_options(opts)

    def close(self) -> None:
        detector = getattr(self, "_detector", None)
        if detector is not None:
            detector.close()
            self._detector = None

    def __enter__(self) -> PinnedFaceLandmarker:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def detect_rgb(self, rgb_u8: np.ndarray) -> RawLandmarkFrame:
        if rgb_u8 is None or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
            return RawLandmarkFrame(
                detected=False, num_faces=0, failure_reason="invalid_rgb_shape"
            )
        rgb = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        try:
            res = self._detector.detect(
                self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            )
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            return RawLandmarkFrame(
                detected=False,
                num_faces=0,
                failure_reason=f"detector_error:{exc}",
                image_width=w,
                image_height=h,
            )
        n_faces = len(res.face_landmarks)
        if n_faces == 0:
            return RawLandmarkFrame(
                detected=False,
                num_faces=0,
                failure_reason="no_face_detected",
                image_width=w,
                image_height=h,
            )
        if n_faces > 1:
            return RawLandmarkFrame(
                detected=False,
                num_faces=n_faces,
                failure_reason="multiple_faces_detected",
                image_width=w,
                image_height=h,
            )

        pts = np.array(
            [(lm.x * w, lm.y * h) for lm in res.face_landmarks[0]],
            dtype=np.float64,
        )
        mat = (
            np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
            if res.facial_transformation_matrixes
            else None
        )
        pose = head_pose_v3_from_mediapipe_matrix(mat[:3, :3]) if mat is not None else None
        blend = (
            {b.category_name: float(b.score) for b in res.face_blendshapes[0]}
            if res.face_blendshapes
            else None
        )
        return RawLandmarkFrame(
            detected=True,
            num_faces=1,
            failure_reason=None,
            landmarks_px=pts,
            face_matrix_4x4=mat,
            head_pose_v3=pose,
            blendshapes=blend,
            image_width=w,
            image_height=h,
        )


def _smoothstep(x: float, edge0: float, edge1: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _compute_eye_roi_texture_cues(
    rgb_u8: np.ndarray,
    contour_px: np.ndarray,
    iris_center_px: np.ndarray,
    r_iris_px: float,
    prev_patch: np.ndarray | None,
) -> tuple[float | None, float, np.ndarray | None]:
    """Measure exposed iris-limbus sharpness and temporal high-frequency texture flicker.

    Operates purely as a read-only diagnostic on the exposed palpebral aperture (no pixels written).
    Returns ``(sharpness_score, raw_flicker_energy, current_normalized_patch)``.
    """
    h, w = rgb_u8.shape[:2]
    pad = max(3, int(round(r_iris_px * 1.45)))
    cx, cy = int(round(float(iris_center_px[0]))), int(round(float(iris_center_px[1])))
    x0, x1 = max(0, cx - pad), min(w, cx + pad + 1)
    y0, y1 = max(0, cy - pad), min(h, cy + pad + 1)
    if (x1 - x0) < 7 or (y1 - y0) < 7:
        return None, 0.0, None

    patch_rgb = rgb_u8[y0:y1, x0:x1].astype(np.float32)
    lum = (
        0.2126 * patch_rgb[:, :, 0]
        + 0.7152 * patch_rgb[:, :, 1]
        + 0.0722 * patch_rgb[:, :, 2]
    )

    # Mask strictly inside the palpebral contour so lid edges/lashes don't masquerade as iris texture
    poly_local = np.rint(contour_px - np.array([x0, y0], dtype=np.float64)).astype(np.int32)
    mask = np.zeros(lum.shape, dtype=np.uint8)
    cv2.fillPoly(mask, [poly_local], 255)
    # Erode 1 px when aperture is wide enough to avoid lid border gradients
    if int(np.count_nonzero(mask)) >= 36:
        mask = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    inside = mask > 0
    if int(np.count_nonzero(inside)) < 12:
        return None, 0.0, None

    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    lum_inside = lum[inside]
    # Normalize by mean illumination (exposure invariant, directly sensitive to iris blur/smear)
    mean_lum = max(20.0, float(np.mean(lum_inside)))
    sharpness = float(np.percentile(grad_mag[inside], 85)) / mean_lum

    # Standardized 16x16 high-pass patch for causal frame-to-frame texture flicker detection
    norm_lum = cv2.resize(lum, (16, 16), interpolation=cv2.INTER_AREA)
    norm_lum = (norm_lum - float(np.mean(norm_lum))) / max(4.0, float(np.std(norm_lum)))
    hp_curr = cv2.Laplacian(norm_lum, cv2.CV_32F, ksize=3)

    flicker = 0.0
    if prev_patch is not None and prev_patch.shape == hp_curr.shape:
        flicker = float(np.mean(np.abs(hp_curr - prev_patch)))
    return sharpness, flicker, hp_curr


class OcularObserver:
    """Causal per-frame extractor mapping landmarks (and optional RGB) to ``OcularObservation``.

    Maintains strictly causal running baselines (never peeking ahead) for:
      - neutral open eyelid aperture
      - neutral brow-to-eye and cheek-to-eye spacing (for expressive closure cues)
      - open-eye iris sharpness and temporal texture flicker (when RGB frames are supplied)
    """

    def __init__(self, config: ObserverConfig | None = None) -> None:
        self.config = config or ObserverConfig()
        self._open_ap_left: float = self.config.default_open_aperture_norm
        self._open_ap_right: float = self.config.default_open_aperture_norm
        self._baseline_brow_eye_norm: float | None = None
        self._baseline_cheek_eye_norm: float | None = None
        self._baseline_lower_lid_norm: float | None = None
        self._prev_closure_mean: float | None = None
        self._sharpness_hist_left: deque[float] = deque(maxlen=40)
        self._sharpness_hist_right: deque[float] = deque(maxlen=40)
        self._flicker_hist: deque[float] = deque(maxlen=40)
        self._prev_hp_left: np.ndarray | None = None
        self._prev_hp_right: np.ndarray | None = None
        self._prev_head_pose: HeadPoseV3 | None = None

    def reset_baselines(self) -> None:
        """Reset observer baselines (use only on a brand-new session/subject, never mid-take)."""
        self._open_ap_left = self.config.default_open_aperture_norm
        self._open_ap_right = self.config.default_open_aperture_norm
        self._baseline_brow_eye_norm = None
        self._baseline_cheek_eye_norm = None
        self._baseline_lower_lid_norm = None
        self._prev_closure_mean = None
        self._sharpness_hist_left.clear()
        self._sharpness_hist_right.clear()
        self._flicker_hist.clear()
        self._prev_hp_left = None
        self._prev_hp_right = None
        self._prev_head_pose = None

    def observe(
        self,
        raw_frame: RawLandmarkFrame,
        *,
        frame_index: int,
        first_sample_48k: int,
        end_sample_48k: int,
        valid_samples_48k: int | None = None,
        epoch: int = 0,
        turn: str = "0",
        group_index: int = 0,
        group_frame_offset: int = 0,
        is_group_boundary: bool = False,
        discontinuity: bool = False,
        monotonic_ns: int = 0,
        rgb_u8: np.ndarray | None = None,
    ) -> OcularObservation:
        """Extract one head-local binocular ``OcularObservation`` from landmarks and optional RGB."""
        if discontinuity:
            self._prev_hp_left = None
            self._prev_hp_right = None
            self._prev_head_pose = None

        if (
            not raw_frame.detected
            or raw_frame.landmarks_px is None
            or raw_frame.num_faces != 1
        ):
            self._prev_hp_left = None
            self._prev_hp_right = None
            return OcularObservation(
                frame_index=frame_index,
                first_sample_48k=first_sample_48k,
                end_sample_48k=end_sample_48k,
                valid_samples_48k=valid_samples_48k,
                epoch=epoch,
                turn=turn,
                group_index=group_index,
                group_frame_offset=group_frame_offset,
                is_group_boundary=is_group_boundary,
                discontinuity=discontinuity,
                detected=False,
                tracking_confidence=0.0,
                failure_reason=raw_frame.failure_reason or "no_face_detected",
                head_pose_v3=None,
                left_eye=EyeObservation.lost(),
                right_eye=EyeObservation.lost(),
                binocular_disconjugacy_rad=0.0,
                expressive_closure_score=0.0,
                cheek_squint_cue=0.0,
                brow_engagement_cue=0.0,
                observed_lid_phase=LidPhase.TRACKING_LOSS_HOLD,
                monotonic_ns=monotonic_ns,
            )

        pts = np.asarray(raw_frame.landmarks_px, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 468 or not np.all(np.isfinite(pts)):
            return OcularObservation(
                frame_index=frame_index,
                first_sample_48k=first_sample_48k,
                end_sample_48k=end_sample_48k,
                valid_samples_48k=valid_samples_48k,
                epoch=epoch,
                turn=turn,
                group_index=group_index,
                group_frame_offset=group_frame_offset,
                is_group_boundary=is_group_boundary,
                discontinuity=discontinuity,
                detected=False,
                tracking_confidence=0.0,
                failure_reason="invalid_landmarks",
                head_pose_v3=None,
                left_eye=EyeObservation.lost(),
                right_eye=EyeObservation.lost(),
                observed_lid_phase=LidPhase.TRACKING_LOSS_HOLD,
                monotonic_ns=monotonic_ns,
            )

        # Resolve head rotation matrix & V3 head pose
        if raw_frame.head_pose_v3 is not None:
            head_pose = raw_frame.head_pose_v3
            head_rot = head_rotation_matrix_from_v3_pose(head_pose)
        elif raw_frame.face_matrix_4x4 is not None and raw_frame.face_matrix_4x4.shape == (4, 4):
            head_rot = nearest_so3(raw_frame.face_matrix_4x4[:3, :3])
            head_pose = head_pose_v3_from_mediapipe_matrix(head_rot)
        else:
            head_pose = HeadPoseV3(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0)
            head_rot = np.eye(3, dtype=np.float64)

        eye_span_px = float(np.linalg.norm(pts[MP_LEFT_EYE_OUTER] - pts[MP_RIGHT_EYE_OUTER]))
        if eye_span_px < 10.0:
            return OcularObservation(
                frame_index=frame_index,
                first_sample_48k=first_sample_48k,
                end_sample_48k=end_sample_48k,
                valid_samples_48k=valid_samples_48k,
                epoch=epoch,
                turn=turn,
                group_index=group_index,
                group_frame_offset=group_frame_offset,
                is_group_boundary=is_group_boundary,
                discontinuity=discontinuity,
                detected=False,
                tracking_confidence=0.0,
                failure_reason="degenerate_eye_span",
                head_pose_v3=head_pose,
                left_eye=EyeObservation.lost(),
                right_eye=EyeObservation.lost(),
                observed_lid_phase=LidPhase.TRACKING_LOSS_HOLD,
                monotonic_ns=monotonic_ns,
            )

        # Metric pixel scale invariant to head yaw/roll via projected outer-canthus span
        v_span_cam = head_rot @ np.array([self.config.geometry.canthus_span_m, 0.0, 0.0])
        projected_span_m = max(1e-4, math.hypot(float(v_span_cam[0]), float(v_span_cam[1])))
        meters_per_px = projected_span_m / eye_span_px

        # Border margin tracking penalty (eyes clipped near frame edge)
        eye_pts = pts[list(MP_LEFT_EYE_CONTOUR) + list(MP_RIGHT_EYE_CONTOUR)]
        margin = self.config.border_margin_px
        min_edge = min(
            float(eye_pts[:, 0].min()),
            float(eye_pts[:, 1].min()),
            float(raw_frame.image_width - eye_pts[:, 0].max()),
            float(raw_frame.image_height - eye_pts[:, 1].max()),
        )
        border_factor = _smoothstep(min_edge, 0.0, margin)
        # Mild foreshortening confidence adjustment at extreme head yaw
        yaw_factor = clamp(1.0 - max(0.0, abs(head_pose.yaw_deg) - 18.0) / 30.0, 0.25, 1.0)
        tracking_conf = clamp(border_factor * yaw_factor, 0.0, 1.0)

        head_step_deg = 0.0
        if self._prev_head_pose is not None:
            head_step_deg = math.sqrt(
                (head_pose.yaw_deg - self._prev_head_pose.yaw_deg) ** 2
                + (head_pose.pitch_deg - self._prev_head_pose.pitch_deg) ** 2
                + (head_pose.roll_deg - self._prev_head_pose.roll_deg) ** 2
            )
        self._prev_head_pose = head_pose

        left_eye, lower_lid_l_norm, self._prev_hp_left = self._observe_single_eye(
            pts=pts,
            side="left",
            p_neg_x_corner=pts[MP_LEFT_EYE_INNER],
            p_pos_x_corner=pts[MP_LEFT_EYE_OUTER],
            upper_ids=MP_LEFT_LID_UPPER,
            lower_ids=MP_LEFT_LID_LOWER,
            center_top_id=MP_LEFT_LID_CENTER_TOP,
            center_bot_id=MP_LEFT_LID_CENTER_BOT,
            contour_ids=MP_LEFT_EYE_CONTOUR,
            iris_center_id=MP_LEFT_IRIS_CENTER,
            iris_ring_ids=MP_LEFT_IRIS_RING,
            eye_span_px=eye_span_px,
            meters_per_px=meters_per_px,
            head_rot=head_rot,
            head_pose=head_pose,
            head_step_deg=head_step_deg,
            tracking_conf=tracking_conf,
            open_ap_ref=self._open_ap_left,
            rgb_u8=rgb_u8,
            sharpness_hist=self._sharpness_hist_left,
            prev_hp=self._prev_hp_left,
        )
        right_eye, lower_lid_r_norm, self._prev_hp_right = self._observe_single_eye(
            pts=pts,
            side="right",
            p_neg_x_corner=pts[MP_RIGHT_EYE_OUTER],
            p_pos_x_corner=pts[MP_RIGHT_EYE_INNER],
            upper_ids=MP_RIGHT_LID_UPPER,
            lower_ids=MP_RIGHT_LID_LOWER,
            center_top_id=MP_RIGHT_LID_CENTER_TOP,
            center_bot_id=MP_RIGHT_LID_CENTER_BOT,
            contour_ids=MP_RIGHT_EYE_CONTOUR,
            iris_center_id=MP_RIGHT_IRIS_CENTER,
            iris_ring_ids=MP_RIGHT_IRIS_RING,
            eye_span_px=eye_span_px,
            meters_per_px=meters_per_px,
            head_rot=head_rot,
            head_pose=head_pose,
            head_step_deg=head_step_deg,
            tracking_conf=tracking_conf,
            open_ap_ref=self._open_ap_right,
            rgb_u8=rgb_u8,
            sharpness_hist=self._sharpness_hist_right,
            prev_hp=self._prev_hp_right,
        )

        # Binocular disconjugacy check: reject smeared/corrupted iris jumps that violate Hering's law
        disconjugacy_rad = 0.0
        if (
            not left_eye.iris_occluded
            and not right_eye.iris_occluded
            and left_eye.gaze_yaw_rad is not None
            and right_eye.gaze_yaw_rad is not None
            and left_eye.gaze_pitch_rad is not None
            and right_eye.gaze_pitch_rad is not None
        ):
            v_disp = abs(left_eye.gaze_pitch_rad - right_eye.gaze_pitch_rad)
            obs_vergence = right_eye.gaze_yaw_rad - left_eye.gaze_yaw_rad
            g = self.config.geometry
            vg_excess = 0.0
            if obs_vergence < g.min_vergence_rad - 0.025:
                vg_excess = (g.min_vergence_rad - 0.025) - obs_vergence
            elif obs_vergence > g.max_vergence_rad + 0.06:
                vg_excess = obs_vergence - (g.max_vergence_rad + 0.06)
            disconjugacy_rad = math.hypot(v_disp, vg_excess)

            v_tol = self.config.max_vertical_disconjugacy_rad
            vg_tol = self.config.max_observed_vergence_error_rad
            if v_disp > v_tol or vg_excess > vg_tol:
                pen = clamp(
                    1.0 - max(v_disp / max(v_tol, 1e-6), vg_excess / max(vg_tol, 1e-6)) * 0.65,
                    0.0,
                    0.45,
                )
                left_eye = replace(
                    left_eye,
                    open_iris_confidence=left_eye.open_iris_confidence * pen,
                    iris_smeared=left_eye.iris_smeared or pen < 0.25,
                )
                right_eye = replace(
                    right_eye,
                    open_iris_confidence=right_eye.open_iris_confidence * pen,
                    iris_smeared=right_eye.iris_smeared or pen < 0.25,
                )

        # Causal open-aperture baseline adaptation on unambiguously open, un-smeared frames
        if (
            left_eye.aperture_norm is not None
            and left_eye.open_iris_confidence >= 0.70
            and left_eye.aperture_norm >= self.config.near_closed_aperture_norm * 1.4
        ):
            self._open_ap_left = 0.96 * self._open_ap_left + 0.04 * left_eye.aperture_norm
        if (
            right_eye.aperture_norm is not None
            and right_eye.open_iris_confidence >= 0.70
            and right_eye.aperture_norm >= self.config.near_closed_aperture_norm * 1.4
        ):
            self._open_ap_right = 0.96 * self._open_ap_right + 0.04 * right_eye.aperture_norm

        # Expressive periocular co-activation cues (strictly causal)
        cheek_cue, brow_cue, expr_score = self._compute_expressive_cues(
            pts=pts,
            eye_span_px=eye_span_px,
            mean_lower_lid_norm=0.5 * (lower_lid_l_norm + lower_lid_r_norm),
            left_eye=left_eye,
            right_eye=right_eye,
            blendshapes=raw_frame.blendshapes,
        )

        # Observed raw lid phase from causal closure + velocity
        dt_s = max(1e-4, (end_sample_48k - first_sample_48k) / 48000.0)
        mean_closure = None
        if left_eye.lid_closure_raw is not None and right_eye.lid_closure_raw is not None:
            mean_closure = 0.5 * (left_eye.lid_closure_raw + right_eye.lid_closure_raw)
        observed_phase = self._classify_observed_lid_phase(mean_closure, dt_s)
        self._prev_closure_mean = mean_closure

        return OcularObservation(
            frame_index=frame_index,
            first_sample_48k=first_sample_48k,
            end_sample_48k=end_sample_48k,
            valid_samples_48k=valid_samples_48k,
            epoch=epoch,
            turn=turn,
            group_index=group_index,
            group_frame_offset=group_frame_offset,
            is_group_boundary=is_group_boundary,
            discontinuity=discontinuity,
            detected=True,
            tracking_confidence=tracking_conf,
            failure_reason=None,
            head_pose_v3=head_pose,
            left_eye=left_eye,
            right_eye=right_eye,
            binocular_disconjugacy_rad=disconjugacy_rad,
            expressive_closure_score=expr_score,
            cheek_squint_cue=cheek_cue,
            brow_engagement_cue=brow_cue,
            observed_lid_phase=observed_phase,
            monotonic_ns=monotonic_ns,
        )

    def _observe_single_eye(
        self,
        *,
        pts: np.ndarray,
        side: str,
        p_neg_x_corner: np.ndarray,
        p_pos_x_corner: np.ndarray,
        upper_ids: tuple[int, int, int],
        lower_ids: tuple[int, int, int],
        center_top_id: int,
        center_bot_id: int,
        contour_ids: tuple[int, ...],
        iris_center_id: int,
        iris_ring_ids: tuple[int, int, int, int],
        eye_span_px: float,
        meters_per_px: float,
        head_rot: np.ndarray,
        head_pose: HeadPoseV3,
        head_step_deg: float,
        tracking_conf: float,
        open_ap_ref: float,
        rgb_u8: np.ndarray | None,
        sharpness_hist: deque[float],
        prev_hp: np.ndarray | None,
    ) -> tuple[EyeObservation, float, np.ndarray | None]:
        del side  # symmetry preserved; corners already ordered neg_x -> pos_x
        chord = p_pos_x_corner - p_neg_x_corner
        eye_width_px = float(np.linalg.norm(chord))
        if eye_width_px < 3.0:
            return EyeObservation.lost(), 0.0, None

        e_x = chord / eye_width_px
        # In image space (+x right, +y down), upward head-local perpendicular is (+e_x[1], -e_x[0])
        e_y_up = np.array([e_x[1], -e_x[0]], dtype=np.float64)
        socket_center = 0.5 * (p_neg_x_corner + p_pos_x_corner)

        upper_pts = pts[list(upper_ids)]
        lower_pts = pts[list(lower_ids)]
        upper_y = np.dot(upper_pts - socket_center, e_y_up)
        lower_y = np.dot(lower_pts - socket_center, e_y_up)
        pair_gaps = upper_y - lower_y

        # Canonical vertical center aperture matches BRANCHED_PERFORMANCE.md (159-145, 386-374)
        center_gap_px = float(np.linalg.norm(pts[center_top_id] - pts[center_bot_id]))
        signed_mean_gap_px = float(np.mean(pair_gaps))
        aperture_px = max(0.0, 0.5 * (center_gap_px + max(0.0, signed_mean_gap_px)))
        aperture_norm = aperture_px / eye_span_px
        ear = aperture_px / eye_width_px

        denom = max(1e-4, open_ap_ref - self.config.closed_aperture_norm)
        closure_raw = clamp((open_ap_ref - aperture_norm) / denom, 0.0, 1.0)

        # Lid-edge confidence: depends on clean, non-inverted lid geometry (stays high on clean blinks)
        min_pair_gap = float(np.min(pair_gaps))
        inversion_pen = 1.0 if min_pair_gap >= -1.5 else clamp(1.0 + (min_pair_gap + 1.5) / 6.0, 0.0, 1.0)
        width_ratio = eye_width_px / eye_span_px
        width_plaus = _smoothstep(width_ratio, 0.14, 0.24) * (1.0 - _smoothstep(width_ratio, 0.44, 0.55))
        lid_edge_conf = clamp(tracking_conf * inversion_pen * max(0.2, width_plaus), 0.0, 1.0)

        # Mean lower-lid height normalized by eye span (rises during cheek squint / Duchenne smile)
        lower_lid_height_norm = float(np.mean(lower_y)) / eye_span_px

        # Iris & pupil occlusion geometry
        has_iris = pts.shape[0] >= 478
        if not has_iris:
            return (
                EyeObservation(
                    aperture_norm=aperture_norm,
                    eye_aspect_ratio=ear,
                    lid_closure_raw=closure_raw,
                    lid_edge_confidence=lid_edge_conf,
                    pupil_visible_fraction=0.0,
                    iris_visible_fraction=0.0,
                    open_iris_confidence=0.0,
                    occluded_iris_confidence=clamp(closure_raw, 0.0, 1.0),
                    iris_occluded=True,
                    iris_smeared=False,
                    gaze_yaw_rad=None,
                    gaze_pitch_rad=None,
                ),
                lower_lid_height_norm,
                None,
            )

        p_iris = pts[iris_center_id]
        y_iris_px = float(np.dot(p_iris - socket_center, e_y_up))
        y_upper_center = float(upper_y[1])
        y_lower_center = float(lower_y[1])

        r_iris_exp_px = max(1.5, self.config.geometry.iris_radius_m / meters_per_px)
        r_pupil_exp_px = max(0.8, self.config.geometry.pupil_radius_m / meters_per_px)

        exposed_pupil = max(
            0.0,
            min(y_upper_center, y_iris_px + r_pupil_exp_px)
            - max(y_lower_center, y_iris_px - r_pupil_exp_px),
        )
        exposed_iris = max(
            0.0,
            min(y_upper_center, y_iris_px + r_iris_exp_px)
            - max(y_lower_center, y_iris_px - r_iris_exp_px),
        )
        pupil_vis = clamp(exposed_pupil / (2.0 * r_pupil_exp_px), 0.0, 1.0)
        iris_vis = clamp(exposed_iris / (2.0 * r_iris_exp_px), 0.0, 1.0)

        # Iris ring geometric distortion (4 cardinal points around iris center)
        ring_pts = pts[list(iris_ring_ids)]
        ring_rel_x = np.dot(ring_pts - p_iris, e_x)
        ring_rel_y = np.dot(ring_pts - p_iris, e_y_up)
        obs_rx = 0.5 * max(0.0, float(np.max(ring_rel_x) - np.min(ring_rel_x)))
        obs_ry = 0.5 * max(0.0, float(np.max(ring_rel_y) - np.min(ring_rel_y)))
        cos_yaw = max(0.5, math.cos(math.radians(head_pose.yaw_deg)))
        cos_pitch = max(0.5, math.cos(math.radians(head_pose.pitch_deg)))
        exp_rx = r_iris_exp_px * cos_yaw
        exp_ry = r_iris_exp_px * cos_pitch
        scale_err = max(
            abs(obs_rx - exp_rx) / max(exp_rx, 1.0),
            abs(obs_ry - exp_ry) / max(exp_ry, 1.0),
        )
        aspect_obs = obs_ry / max(obs_rx, 1e-3)
        aspect_exp = exp_ry / max(exp_rx, 1e-3)
        aspect_err = abs(aspect_obs - aspect_exp) / max(aspect_exp, 1e-3)
        ring_distortion = max(0.0, math.hypot(scale_err, aspect_err))
        ring_conf = clamp(
            (1.0 - _smoothstep(scale_err, self.config.iris_ring_scale_tolerance * 0.6, self.config.iris_ring_scale_tolerance * 1.4))
            * (1.0 - _smoothstep(aspect_err, self.config.iris_ring_aspect_tolerance * 0.6, self.config.iris_ring_aspect_tolerance * 1.4)),
            0.0,
            1.0,
        )

        # Hard pupil-occlusion gate: NEVER estimate gaze from occluded pupils
        iris_occluded = (
            pupil_vis < self.config.min_pupil_visible_for_gaze
            or aperture_norm < self.config.min_aperture_norm_for_gaze
        )

        # Occluded-iris confidence rises smoothly as pupil visibility or aperture drops
        occ_by_pupil = 1.0 - _smoothstep(pupil_vis, 0.35, 0.85)
        occ_by_ap = 1.0 - _smoothstep(
            aperture_norm,
            self.config.near_closed_aperture_norm * 0.65,
            self.config.near_closed_aperture_norm * 1.45,
        )
        occluded_iris_conf = clamp(tracking_conf * max(occ_by_pupil, occ_by_ap), 0.0, 1.0)

        # Optional RGB texture sharpness & temporal flicker cues (separate from closure duration!)
        sharpness_ratio: float | None = None
        texture_flicker = 0.0
        next_hp: np.ndarray | None = prev_hp
        texture_conf = 1.0
        iris_smeared = ring_conf < 0.35

        if rgb_u8 is not None and not iris_occluded:
            sharp, raw_flicker, cur_hp = _compute_eye_roi_texture_cues(
                rgb_u8,
                pts[list(contour_ids)],
                p_iris,
                r_iris_exp_px,
                prev_hp if head_step_deg < 2.5 else None,
            )
            next_hp = cur_hp
            if sharp is not None:
                if len(sharpness_hist) >= 4:
                    baseline_sharp = max(1e-3, float(np.median(sharpness_hist)))
                    sharpness_ratio = sharp / baseline_sharp
                    if sharpness_ratio < self.config.smear_sharpness_ratio_floor:
                        iris_smeared = True
                        texture_conf *= _smoothstep(
                            sharpness_ratio,
                            self.config.smear_sharpness_ratio_floor * 0.45,
                            self.config.smear_sharpness_ratio_floor * 1.1,
                        )
                else:
                    sharpness_ratio = 1.0
                if not iris_smeared and pupil_vis >= 0.80:
                    sharpness_hist.append(sharp)

            if prev_hp is not None and head_step_deg < 2.5 and cur_hp is not None:
                if len(self._flicker_hist) >= 4:
                    med_fl = max(0.08, float(np.median(self._flicker_hist)))
                    texture_flicker = raw_flicker / med_fl
                    if texture_flicker > self.config.texture_flicker_spike_threshold:
                        iris_smeared = True
                        texture_conf *= clamp(
                            1.0
                            - (texture_flicker - self.config.texture_flicker_spike_threshold)
                            / max(1.0, self.config.texture_flicker_spike_threshold),
                            0.0,
                            0.6,
                        )
                else:
                    texture_flicker = 0.0
                if texture_flicker <= self.config.texture_flicker_spike_threshold:
                    self._flicker_hist.append(raw_flicker)
        elif iris_occluded:
            next_hp = None

        if iris_occluded:
            return (
                EyeObservation(
                    aperture_norm=aperture_norm,
                    eye_aspect_ratio=ear,
                    lid_closure_raw=closure_raw,
                    lid_edge_confidence=lid_edge_conf,
                    pupil_visible_fraction=pupil_vis,
                    iris_visible_fraction=iris_vis,
                    open_iris_confidence=0.0,
                    occluded_iris_confidence=occluded_iris_conf,
                    iris_occluded=True,
                    iris_smeared=iris_smeared,
                    gaze_yaw_rad=None,
                    gaze_pitch_rad=None,
                    iris_ring_distortion=ring_distortion,
                    iris_sharpness_ratio=sharpness_ratio,
                    iris_texture_flicker=texture_flicker,
                ),
                lower_lid_height_norm,
                next_hp,
            )

        # Unoccluded eye: closed-form head-rotation-invariant 3D gaze inversion
        dx_cam_m = +(float(p_iris[0] - socket_center[0])) * meters_per_px
        dy_cam_m = -(float(p_iris[1] - socket_center[1])) * meters_per_px
        gaze_yaw, gaze_pitch, gaze_plaus = invert_head_local_gaze_from_camera_offset(
            dx_cam_m, dy_cam_m, head_rot, self.config.geometry
        )

        pupil_clear_factor = _smoothstep(pupil_vis, self.config.min_pupil_visible_for_gaze, 0.90)
        ap_clear_factor = _smoothstep(
            aperture_norm,
            self.config.min_aperture_norm_for_gaze,
            self.config.min_aperture_norm_for_gaze * 1.65,
        )
        open_iris_conf = clamp(
            tracking_conf
            * pupil_clear_factor
            * ap_clear_factor
            * ring_conf
            * gaze_plaus
            * texture_conf,
            0.0,
            1.0,
        )

        return (
            EyeObservation(
                aperture_norm=aperture_norm,
                eye_aspect_ratio=ear,
                lid_closure_raw=closure_raw,
                lid_edge_confidence=lid_edge_conf,
                pupil_visible_fraction=pupil_vis,
                iris_visible_fraction=iris_vis,
                open_iris_confidence=open_iris_conf,
                occluded_iris_confidence=occluded_iris_conf,
                iris_occluded=False,
                iris_smeared=iris_smeared,
                gaze_yaw_rad=gaze_yaw,
                gaze_pitch_rad=gaze_pitch,
                iris_ring_distortion=ring_distortion,
                iris_sharpness_ratio=sharpness_ratio,
                iris_texture_flicker=texture_flicker,
            ),
            lower_lid_height_norm,
            next_hp,
        )

    def _compute_expressive_cues(
        self,
        *,
        pts: np.ndarray,
        eye_span_px: float,
        mean_lower_lid_norm: float,
        left_eye: EyeObservation,
        right_eye: EyeObservation,
        blendshapes: Mapping[str, float] | None,
    ) -> tuple[float, float, float]:
        """Measure causal periocular co-activation separating expressive closure from flat stalls."""
        left_brow_y = float(np.mean(pts[list(MP_LEFT_BROW), 1]))
        right_brow_y = float(np.mean(pts[list(MP_RIGHT_BROW), 1]))
        left_eye_y = 0.5 * float(pts[MP_LEFT_EYE_INNER, 1] + pts[MP_LEFT_EYE_OUTER, 1])
        right_eye_y = 0.5 * float(pts[MP_RIGHT_EYE_OUTER, 1] + pts[MP_RIGHT_EYE_INNER, 1])
        brow_eye_norm = 0.5 * ((left_eye_y - left_brow_y) + (right_eye_y - right_brow_y)) / eye_span_px

        cheek_eye_norm = (
            0.5
            * (
                (float(pts[MP_LEFT_CHEEK, 1]) - left_eye_y)
                + (float(pts[MP_RIGHT_CHEEK, 1]) - right_eye_y)
            )
            / eye_span_px
        )

        # Initialize or casually adapt neutral baselines ONLY on relaxed open frames
        is_neutral_open = (
            left_eye.open_iris_confidence >= 0.70
            and right_eye.open_iris_confidence >= 0.70
            and (left_eye.lid_closure_raw or 0.0) < 0.22
            and (right_eye.lid_closure_raw or 0.0) < 0.22
        )
        if self._baseline_brow_eye_norm is None:
            self._baseline_brow_eye_norm = brow_eye_norm
            self._baseline_cheek_eye_norm = cheek_eye_norm
            self._baseline_lower_lid_norm = mean_lower_lid_norm
        elif is_neutral_open:
            self._baseline_brow_eye_norm = 0.97 * self._baseline_brow_eye_norm + 0.03 * brow_eye_norm
            self._baseline_cheek_eye_norm = 0.97 * self._baseline_cheek_eye_norm + 0.03 * cheek_eye_norm
            self._baseline_lower_lid_norm = 0.97 * self._baseline_lower_lid_norm + 0.03 * mean_lower_lid_norm

        # Geometric cheek/lower-lid elevation (subtract passive lid-meeting rise during flat blinks)
        cheek_lift = max(0.0, (self._baseline_cheek_eye_norm - cheek_eye_norm) / 0.045)
        open_ap_mean = 0.5 * (self._open_ap_left + self._open_ap_right)
        cur_ap_mean = (
            0.5 * (left_eye.aperture_norm + right_eye.aperture_norm)
            if (left_eye.aperture_norm is not None and right_eye.aperture_norm is not None)
            else open_ap_mean
        )
        passive_lower_rise = 0.38 * max(0.0, open_ap_mean - cur_ap_mean)
        excess_lower_lift = max(
            0.0, (mean_lower_lid_norm - self._baseline_lower_lid_norm) - passive_lower_rise
        )
        lower_lid_lift = excess_lower_lift / 0.022
        geom_cheek_cue = clamp(0.60 * cheek_lift + 0.40 * lower_lid_lift, 0.0, 1.0)

        # Geometric brow depression (furrow/wince) or strong brow lift
        brow_shift = abs(brow_eye_norm - self._baseline_brow_eye_norm) / 0.045
        geom_brow_cue = clamp(brow_shift, 0.0, 1.0)

        # Optional bilateral MediaPipe blendshapes (summed/averaged bilaterally to avoid polarity assumptions)
        bs_cheek = 0.0
        bs_brow = 0.0
        if blendshapes:
            sq = 0.5 * (
                float(blendshapes.get("eyeSquintLeft", 0.0))
                + float(blendshapes.get("eyeSquintRight", 0.0))
            )
            ck = 0.5 * (
                float(blendshapes.get("cheekSquintLeft", 0.0))
                + float(blendshapes.get("cheekSquintRight", 0.0))
            )
            bs_cheek = clamp(max(sq, ck) / 0.55, 0.0, 1.0)
            bd = 0.5 * (
                float(blendshapes.get("browDownLeft", 0.0))
                + float(blendshapes.get("browDownRight", 0.0))
            )
            bu = float(blendshapes.get("browInnerUp", 0.0))
            bs_brow = clamp(max(bd, bu) / 0.55, 0.0, 1.0)

        cheek_cue = clamp(max(geom_cheek_cue, bs_cheek), 0.0, 1.0)
        brow_cue = clamp(max(geom_brow_cue, bs_brow), 0.0, 1.0)
        expr_score = clamp(max(0.60 * cheek_cue + 0.40 * brow_cue, 0.85 * cheek_cue, 0.80 * brow_cue), 0.0, 1.0)
        return cheek_cue, brow_cue, expr_score

    def _classify_observed_lid_phase(
        self, mean_closure: float | None, dt_s: float
    ) -> LidPhase:
        if mean_closure is None:
            return LidPhase.TRACKING_LOSS_HOLD
        vel = 0.0 if self._prev_closure_mean is None else (mean_closure - self._prev_closure_mean) / dt_s
        if mean_closure >= 0.65:
            return LidPhase.CLOSED
        if vel >= 2.2 and mean_closure >= 0.20:
            return LidPhase.CLOSING
        if vel <= -2.0 and (self._prev_closure_mean or 0.0) >= 0.30:
            return LidPhase.REOPENING
        return LidPhase.OPEN


def observe_video_frames(
    video_path: Path,
    detector: LandmarkDetector,
    *,
    fps: int = 25,
    group_frames: int = 28,
    epoch: int = 0,
    turn: str = "0",
    padded_samples_48k: int = 0,
    config: ObserverConfig | None = None,
    base_monotonic_ns: int = 0,
    chunk_starts: set[int] | None = None,
) -> list[OcularObservation]:
    """Decode a video strictly on CPU and produce native-cadence ``OcularObservation`` records."""
    if fps <= 0 or 48000 % fps != 0:
        raise OcularContractError(f"Video fps must divide 48000 evenly, got {fps}")
    tick_48k = 48000 // fps if fps != 25 else NATIVE_TICK_48K
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {video_path}")
    observer = OcularObserver(config=config)
    observations: list[OcularObservation] = []
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            raw = detector.detect_rgb(rgb)
            if chunk_starts is not None:
                # Derive group index & offset from explicit chunk starts when run.json provides them
                sorted_starts = sorted(s for s in chunk_starts if s <= idx)
                g_start = sorted_starts[-1] if sorted_starts else 0
                g_idx = max(0, len(sorted_starts) - 1)
                g_off = idx - g_start
                is_boundary = idx > 0 and idx in chunk_starts
            else:
                g_idx = idx // group_frames
                g_off = idx % group_frames
                is_boundary = idx > 0 and g_off == 0
            first_s = idx * tick_48k
            end_s = (idx + 1) * tick_48k
            mono_ns = base_monotonic_ns + (idx * tick_48k * 1_000_000_000) // 48000
            observations.append(
                observer.observe(
                    raw,
                    frame_index=idx,
                    first_sample_48k=first_s,
                    end_sample_48k=end_s,
                    valid_samples_48k=tick_48k,
                    epoch=epoch,
                    turn=turn,
                    group_index=g_idx,
                    group_frame_offset=g_off,
                    is_group_boundary=is_boundary,
                    monotonic_ns=mono_ns,
                    rgb_u8=rgb,
                )
            )
            idx += 1
    finally:
        cap.release()

    # Apply final-frame valid sample trim if the video carried audio end-padding
    if observations and padded_samples_48k > 0:
        if padded_samples_48k >= tick_48k:
            raise OcularContractError(
                f"padded_samples_48k ({padded_samples_48k}) must be < one frame ({tick_48k})"
            )
        last = observations[-1]
        observations[-1] = replace(last, valid_samples_48k=tick_48k - padded_samples_48k)
    return observations
