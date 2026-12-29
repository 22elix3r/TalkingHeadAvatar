"""Pinned local MediaPipe tracking, weighted rigid orbital PnP, and fail-closed geometry trust."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from scipy.optimize import least_squares

from .contracts import (
    CANTHUS_TEMPLATE_POSITIONS,
    DEFAULT_LANDMARKER_PATH,
    EXPECTED_LANDMARKER_SHA256,
    EYE_SIDES,
    EYE_TOPOLOGIES,
    RIGID_ANCHOR_CANONICAL_XYZ,
    RIGID_ANCHOR_INDICES,
    RIGID_ANCHOR_WEIGHTS,
    AssetVerificationError,
    CameraIntrinsics,
    CorrectionConfig,
    EyeObservation,
    FrameObservation,
    HeadPose,
    sha256_file,
)
from .geometry import (
    EyelidApertureSpline,
    R_CAM_FROM_HEAD_NEUTRAL,
    euler_deg_from_head_rotation,
    mediapipe_transform_to_r_cam_from_head,
    nearest_proper_rotation,
    project_points_cam,
    rotation_angle_deg,
)


@dataclass(frozen=True)
class RawFaceDetection:
    """Single-face detection payload returned by any ``FaceTracker`` implementation."""

    face_count: int
    landmarks_2d: np.ndarray | None  # (478, 2) float64 pixel coordinates
    mp_transform_4x4: np.ndarray | None  # (4, 4) float64 facial transformation matrix
    blendshapes: dict[str, float] | None = None


class FaceTracker(Protocol):
    """Protocol for CPU MediaPipe or synthetic test face landmark trackers."""

    @property
    def landmarker_sha256(self) -> str | None: ...

    def detect(self, rgb_u8: np.ndarray) -> RawFaceDetection: ...


def verify_landmarker_asset(
    model_path: Path = DEFAULT_LANDMARKER_PATH,
    *,
    expected_sha256: str | None = EXPECTED_LANDMARKER_SHA256,
) -> str:
    """Verify local MediaPipe Face Landmarker asset exists and matches its pinned SHA-256."""
    path = Path(model_path)
    if not path.is_file():
        raise AssetVerificationError(
            f"Pinned local MediaPipe landmarker not found: {path}"
        )
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise AssetVerificationError(
            f"MediaPipe landmarker SHA-256 mismatch for {path}: "
            f"expected {expected_sha256}, got {digest}"
        )
    return digest


class MediaPipeFaceTracker:
    """CPU-only wrapper around the pinned local MediaPipe Face Landmarker (478 landmarks)."""

    def __init__(
        self,
        model_asset_path: Path = DEFAULT_LANDMARKER_PATH,
        *,
        expected_sha256: str | None = EXPECTED_LANDMARKER_SHA256,
        verify_hash: bool = True,
    ) -> None:
        self.model_asset_path = Path(model_asset_path)
        self._expected_sha256 = expected_sha256 if verify_hash else None
        self._sha256: str | None = None
        self._mp: Any = None
        self._detector: Any = None

    @property
    def landmarker_sha256(self) -> str | None:
        return self._sha256

    def __enter__(self) -> "MediaPipeFaceTracker":
        self._sha256 = verify_landmarker_asset(
            self.model_asset_path,
            expected_sha256=self._expected_sha256,
        )
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(self.model_asset_path),
                delegate=mp_python.BaseOptions.Delegate.CPU,
            ),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=2,  # detect >1 face so multi-face frames can fail closed cleanly
        )
        self._mp = mp
        self._detector = mp_vision.FaceLandmarker.create_from_options(opts)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def detect(self, rgb_u8: np.ndarray) -> RawFaceDetection:
        if self._detector is None or self._mp is None:
            raise RuntimeError(
                "MediaPipeFaceTracker must be entered as a context manager before detect()."
            )
        img = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Expected RGB image (H, W, 3), got {img.shape}")
        h, w = img.shape[:2]
        res = self._detector.detect(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=img)
        )
        n_faces = len(res.face_landmarks)
        if n_faces != 1:
            return RawFaceDetection(
                face_count=n_faces,
                landmarks_2d=None,
                mp_transform_4x4=None,
                blendshapes=None,
            )
        lms = np.array(
            [[lm.x * w, lm.y * h] for lm in res.face_landmarks[0]],
            dtype=np.float64,
        )
        mat = (
            np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
            if res.facial_transformation_matrixes
            else None
        )
        bs: dict[str, float] | None = None
        if res.face_blendshapes:
            bs = {
                cat.category_name: float(cat.score)
                for cat in res.face_blendshapes[0]
            }
        return RawFaceDetection(
            face_count=1,
            landmarks_2d=lms,
            mp_transform_4x4=mat,
            blendshapes=bs,
        )


def solve_rigid_skull_pnp(
    landmarks_2d: np.ndarray,
    intrinsics: CameraIntrinsics,
    *,
    rigid_template_3d: np.ndarray = RIGID_ANCHOR_CANONICAL_XYZ,
    weights: np.ndarray = RIGID_ANCHOR_WEIGHTS,
    mp_transform_4x4: np.ndarray | None = None,
    prev_pose: HeadPose | None = None,
) -> HeadPose | None:
    """Solve weighted rigid orbital+nasal PnP with Huber-robust Gauss-Newton refinement.

    Initializes from ``prev_pose`` or MediaPipe's ``facial_transformation_matrixes``
    rotation (falling back to frontal canonical pose) so planar Z-flip local minima
    cannot occur.
    """
    lms = np.asarray(landmarks_2d, dtype=np.float64)
    if lms.ndim != 2 or lms.shape[0] < 478 or lms.shape[1] != 2:
        return None
    pts_3d = np.asarray(rigid_template_3d, dtype=np.float64)
    pts_2d = lms[list(RIGID_ANCHOR_INDICES)]
    if not (np.isfinite(pts_3d).all() and np.isfinite(pts_2d).all()):
        return None

    k = intrinsics.matrix
    # Estimate initial depth from observed vs canonical outer-canthus span
    obs_span = float(np.linalg.norm(pts_2d[3] - pts_2d[0]))
    canon_span = float(np.linalg.norm(pts_3d[3] - pts_3d[0]))
    if obs_span < 8.0 or canon_span < 1e-4:
        return None
    est_depth = float(
        np.clip(intrinsics.focal_px * canon_span / obs_span, 0.20, 3.5)
    )

    if prev_pose is not None:
        r_init = prev_pose.r_cam_from_head.copy()
        t_init = prev_pose.t_cam_from_head.copy()
    elif mp_transform_4x4 is not None and mp_transform_4x4.shape == (4, 4):
        r_init = mediapipe_transform_to_r_cam_from_head(mp_transform_4x4)
        mid_canth_2d = 0.25 * np.sum(pts_2d[:4], axis=0)
        mid_canth_3d = 0.25 * np.sum(pts_3d[:4], axis=0)
        t_cam_mid = np.array(
            [
                (mid_canth_2d[0] - intrinsics.cx_px) * est_depth / intrinsics.focal_px,
                (mid_canth_2d[1] - intrinsics.cy_px) * est_depth / intrinsics.focal_px,
                est_depth,
            ],
            dtype=np.float64,
        )
        t_init = t_cam_mid - r_init @ mid_canth_3d
    else:
        r_init = R_CAM_FROM_HEAD_NEUTRAL.copy()
        mid_canth_2d = 0.25 * np.sum(pts_2d[:4], axis=0)
        mid_canth_3d = 0.25 * np.sum(pts_3d[:4], axis=0)
        t_cam_mid = np.array(
            [
                (mid_canth_2d[0] - intrinsics.cx_px) * est_depth / intrinsics.focal_px,
                (mid_canth_2d[1] - intrinsics.cy_px) * est_depth / intrinsics.focal_px,
                est_depth,
            ],
            dtype=np.float64,
        )
        t_init = t_cam_mid - r_init @ mid_canth_3d

    rvec_init, _ = cv2.Rodrigues(r_init)
    tvec_init = t_init.reshape(3, 1)
    ok, rvec_cv, tvec_cv = cv2.solvePnP(
        pts_3d,
        pts_2d,
        k,
        None,
        rvec=rvec_init.copy(),
        tvec=tvec_init.copy(),
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None
    if not (np.isfinite(rvec_cv).all() and np.isfinite(tvec_cv).all()):
        return None

    # Weighted Huber nonlinear least-squares refinement emphasizing the 4 canthi
    sqrt_w = np.sqrt(np.asarray(weights, dtype=np.float64))[:, None]
    x0 = np.concatenate([rvec_cv[:, 0], tvec_cv[:, 0]])

    def residuals(params: np.ndarray) -> np.ndarray:
        r_mat, _ = cv2.Rodrigues(params[:3])
        pts_cam = pts_3d @ r_mat.T + params[3:6]
        if np.any(pts_cam[:, 2] <= 0.05):
            return np.full(pts_2d.size, 1e3, dtype=np.float64)
        proj = project_points_cam(
            pts_cam, intrinsics.focal_px, intrinsics.cx_px, intrinsics.cy_px
        )
        return ((proj - pts_2d) * sqrt_w).reshape(-1)

    opt = least_squares(
        residuals,
        x0,
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=40,
    )
    params = opt.x if np.isfinite(opt.x).all() else x0
    r_mat, _ = cv2.Rodrigues(params[:3])
    r_mat = nearest_proper_rotation(r_mat)
    t_vec = params[3:6].astype(np.float64)

    pts_cam = pts_3d @ r_mat.T + t_vec
    if float(np.min(pts_cam[:, 2])) <= 0.05:
        return None
    proj = project_points_cam(
        pts_cam, intrinsics.focal_px, intrinsics.cx_px, intrinsics.cy_px
    )
    per_pt_err = np.linalg.norm(proj - pts_2d, axis=1)
    reproj_err = float(np.mean(per_pt_err))
    canthus_err = float(np.mean(per_pt_err[list(CANTHUS_TEMPLATE_POSITIONS)]))
    yaw_deg, pitch_deg, roll_deg = euler_deg_from_head_rotation(r_mat)

    mp_diff: float | None = None
    if mp_transform_4x4 is not None and mp_transform_4x4.shape == (4, 4):
        if np.isfinite(mp_transform_4x4).all():
            r_mp = mediapipe_transform_to_r_cam_from_head(mp_transform_4x4)
            mp_diff = rotation_angle_deg(r_mat, r_mp)

    return HeadPose(
        r_cam_from_head=r_mat,
        t_cam_from_head=t_vec,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        reproj_error_px=reproj_err,
        canthus_reproj_error_px=canthus_err,
        mp_rotation_diff_deg=mp_diff,
    )


def _observe_single_eye(
    side: str,
    lms: np.ndarray,
    outer_canthus_span_px: float,
    blendshapes: dict[str, float] | None,
) -> EyeObservation:
    topo = EYE_TOPOLOGIES[side]
    canthus_left = lms[topo.leftmost_canthus].copy()
    canthus_right = lms[topo.rightmost_canthus].copy()
    upper_lid = lms[list(topo.upper_lid)].copy()
    lower_lid = lms[list(topo.lower_lid)].copy()
    iris_center = lms[topo.iris_center].copy()
    iris_contour = lms[list(topo.iris_contour)].copy()

    eye_width = float(np.linalg.norm(canthus_right - canthus_left))
    spline = EyelidApertureSpline(upper_lid, lower_lid)
    mid_gap = float(
        np.linalg.norm(lms[topo.aperture_mid_lower] - lms[topo.aperture_mid_upper])
    )
    aperture_px = (
        float(min(mid_gap, spline.max_aperture_px))
        if spline.valid
        else 0.0
    )
    aperture_norm = aperture_px / max(1e-3, eye_width)
    aperture_span_norm = aperture_px / max(1e-3, outer_canthus_span_px)

    # Iris radius & circularity check (catches squashed / smeared iris landmarks)
    radii = np.linalg.norm(iris_contour - iris_center[None, :], axis=1)
    iris_radius = float(np.median(radii))
    r_h = 0.5 * float(np.linalg.norm(iris_contour[0] - iris_contour[2]))
    r_v = 0.5 * float(np.linalg.norm(iris_contour[1] - iris_contour[3]))
    iris_aspect = float(min(r_h, r_v) / max(1e-3, max(r_h, r_v)))

    # Evaluate iris center containment relative to eyelid spline
    ap_eval = spline.evaluate_grid(
        np.array([[iris_center[0]]], dtype=np.float64),
        np.array([[iris_center[1]]], dtype=np.float64),
        inset_px=0.0,
        feather_px=1.0,
    )
    inside_ap = bool(ap_eval.inside_mask[0, 0])
    dist_up = float(ap_eval.dist_upper_px[0, 0])
    dist_lo = float(ap_eval.dist_lower_px[0, 0])
    s_norm = float(ap_eval.s_norm[0, 0])

    # Open-iris confidence combines aperture openness, containment, circularity,
    # anatomical iris-to-eye-width ratio, and blendshape blink agreement.
    ap_score = float(np.clip((aperture_norm - 0.09) / 0.16, 0.0, 1.0))
    containment_score = 1.0 if (inside_ap and 0.10 <= s_norm <= 0.90) else 0.25
    if inside_ap:
        margin_norm = min(dist_up, dist_lo) / max(1.0, iris_radius)
        containment_score *= float(np.clip(0.45 + 0.55 * margin_norm, 0.35, 1.0))
    circularity_score = float(np.clip((iris_aspect - 0.45) / 0.40, 0.0, 1.0))

    # Typical iris diameter is ~36%..54% of eye horizontal width (radius ~0.18..0.27)
    r_ratio = iris_radius / max(1.0, eye_width)
    scale_score = float(
        np.exp(-0.5 * ((r_ratio - 0.225) / 0.065) ** 2)
    )

    bs_blink = (
        None
        if blendshapes is None or topo.blink_blendshape_name not in blendshapes
        else float(blendshapes[topo.blink_blendshape_name])
    )
    blink_score = 1.0 if bs_blink is None else float(np.clip(1.0 - 0.85 * max(0.0, bs_blink - 0.35) / 0.65, 0.1, 1.0))

    open_iris_conf = float(
        np.clip(
            spline.confidence
            * ap_score
            * containment_score
            * (0.5 + 0.5 * circularity_score)
            * (0.35 + 0.65 * scale_score)
            * blink_score,
            0.0,
            1.0,
        )
    )

    return EyeObservation(
        side=side,
        canthus_left_xy=canthus_left,
        canthus_right_xy=canthus_right,
        upper_lid_xy=upper_lid,
        lower_lid_xy=lower_lid,
        iris_center_xy=iris_center,
        iris_contour_xy=iris_contour,
        iris_radius_px=iris_radius,
        iris_aspect_ratio=iris_aspect,
        eye_width_px=eye_width,
        aperture_px=aperture_px,
        aperture_norm=aperture_norm,
        aperture_span_norm=aperture_span_norm,
        lid_edge_confidence=float(spline.confidence),
        open_iris_confidence=open_iris_conf,
        blendshape_blink=bs_blink,
    )


def observe_frame(
    frame_index: int,
    rgb_u8: np.ndarray,
    tracker: FaceTracker,
    intrinsics: CameraIntrinsics,
    *,
    rigid_template_3d: np.ndarray = RIGID_ANCHOR_CANONICAL_XYZ,
    prev_pose: HeadPose | None = None,
    config: CorrectionConfig | None = None,
) -> FrameObservation:
    """Detect landmarks, fit rigid skull PnP, and apply fail-closed geometry trust gates."""
    cfg = config or CorrectionConfig()
    h, w = rgb_u8.shape[:2]
    det = tracker.detect(rgb_u8)

    if det.face_count != 1 or det.landmarks_2d is None:
        reason = "no_face_detected" if det.face_count == 0 else "multiple_faces_detected"
        return FrameObservation(
            frame_index=frame_index,
            width=w,
            height=h,
            face_detected=False,
            geometry_trusted=False,
            trust_failure_reasons=(reason,),
            head_pose=None,
            eyes={},
            landmarks_2d=None,
            mp_transform_4x4=None,
            outer_canthus_span_px=0.0,
        )

    lms = np.asarray(det.landmarks_2d, dtype=np.float64)
    reasons: list[str] = []

    if lms.ndim != 2 or lms.shape[0] < 478 or lms.shape[1] != 2:
        reasons.append("incomplete_landmarks")
    elif not np.isfinite(lms).all():
        reasons.append("non_finite_landmarks")

    if reasons:
        return FrameObservation(
            frame_index=frame_index,
            width=w,
            height=h,
            face_detected=True,
            geometry_trusted=False,
            trust_failure_reasons=tuple(reasons),
            head_pose=None,
            eyes={},
            landmarks_2d=None,
            mp_transform_4x4=det.mp_transform_4x4,
            outer_canthus_span_px=0.0,
        )

    # Check canthus ordering and in-frame bounds
    outer_l = lms[33]
    inner_l = lms[133]
    inner_r = lms[362]
    outer_r = lms[263]
    canthi = np.stack([outer_l, inner_l, inner_r, outer_r], axis=0)
    if (
        np.any(canthi[:, 0] < 1.0)
        or np.any(canthi[:, 0] > w - 2.0)
        or np.any(canthi[:, 1] < 1.0)
        or np.any(canthi[:, 1] > h - 2.0)
    ):
        reasons.append("canthi_out_of_bounds")
    if not (outer_l[0] < inner_l[0] < inner_r[0] < outer_r[0]):
        reasons.append("invalid_canthus_horizontal_order")

    outer_span = float(np.linalg.norm(outer_r - outer_l))
    if outer_span < 2.5 * cfg.min_eye_width_px:
        reasons.append("eye_span_too_small")

    eyes: dict[str, EyeObservation] = {
        side: _observe_single_eye(side, lms, outer_span, det.blendshapes)
        for side in EYE_SIDES
    }
    for side in EYE_SIDES:
        if eyes[side].eye_width_px < cfg.min_eye_width_px:
            reasons.append(f"{side}_width_too_small")
    width_ratio = min(
        eyes["image_left"].eye_width_px, eyes["image_right"].eye_width_px
    ) / max(1e-3, max(eyes["image_left"].eye_width_px, eyes["image_right"].eye_width_px))
    if width_ratio < 0.45:
        reasons.append("severe_eye_width_asymmetry")

    pose = solve_rigid_skull_pnp(
        lms,
        intrinsics,
        rigid_template_3d=rigid_template_3d,
        mp_transform_4x4=det.mp_transform_4x4,
        prev_pose=prev_pose,
    )
    if pose is None:
        reasons.append("pnp_failed")
    else:
        depth_m = float(pose.t_cam_from_head[2])
        if not (cfg.min_camera_depth_m <= depth_m <= cfg.max_camera_depth_m):
            reasons.append("pose_depth_out_of_bounds")
        if abs(pose.yaw_deg) > cfg.max_abs_head_yaw_deg:
            reasons.append("head_yaw_out_of_bounds")
        if abs(pose.pitch_deg) > cfg.max_abs_head_pitch_deg:
            reasons.append("head_pitch_out_of_bounds")
        if abs(pose.roll_deg) > cfg.max_abs_head_roll_deg:
            reasons.append("head_roll_out_of_bounds")
        if pose.canthus_reproj_error_px > cfg.max_canthus_reproj_span_ratio * max(
            1.0, outer_span
        ):
            reasons.append("canthus_reproj_error_exceeded")
        if pose.reproj_error_px > cfg.max_pnp_reproj_span_ratio * max(1.0, outer_span):
            reasons.append("pnp_reproj_error_exceeded")
        if (
            pose.mp_rotation_diff_deg is not None
            and pose.mp_rotation_diff_deg > cfg.max_mp_rotation_diff_deg
        ):
            reasons.append("mediapipe_pose_disagreement")

    return FrameObservation(
        frame_index=frame_index,
        width=w,
        height=h,
        face_detected=True,
        geometry_trusted=(len(reasons) == 0),
        trust_failure_reasons=tuple(reasons),
        head_pose=pose,
        eyes=eyes,
        landmarks_2d=lms,
        mp_transform_4x4=det.mp_transform_4x4,
        outer_canthus_span_px=outer_span,
    )
