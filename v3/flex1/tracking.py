"""Safe Pixel3DMM `.frame` loading and FLAME-free template-PnP camera alignment.

Two distinct alignment paths are supported and always labeled explicitly:
  1. `pixel3dmm_bundled_tracking`: Loads bundled Pixel3DMM `.frame` files from the
     pinned `tobias-kirschstein/flexavatar` checkout using a strict numpy-only
     unpickler (zero `weights_only=False`).
  2. `template_pnp_gghead_fallback`: When full Pixel3DMM tracking is unavailable
     (because MPI FLAME registration / pytorch3d / nvdiffrast are absent), aligns
     our approved fictional adult portrait (`v3/.local/r1/banana01/master-720.png` +
     vetted `alpha.png`) directly to the pinned `gghead_template.obj` head-centric
     coordinate frame via symmetric canonical 3D anchors + `cv2.solvePnP` with a
     verified frontal initialization.

Legacy FLAME `.pkl` files are never opened or assumed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from v3 import REPO_ROOT

from .contracts import (
    DEFAULT_CHARACTER_MANIFEST_PATH,
    DEFAULT_FLEX1_REPO_DIR,
    Flex1ContractError,
    safe_load_pixel3dmm_frame,
    verify_character_portrait_assets,
)
from .controls import (
    Flex1Camera,
    Flex1ControlVector,
    nearest_proper_rotation,
    pixel3dmm_camera_and_head_pose_to_flex1_camera,
)

# Symmetrized canonical 3D facial anchors (meters) in head-centric FLAME / gghead_template space,
# calibrated by triangulating MediaPipe landmarks across the 5 pinned bundled ITW Pixel3DMM
# cameras (tobi5, marble_sculpture, einstein, santa, asian_watercolor_girl) and checked within
# 1-9 mm of assets/gghead_template.obj.
CANONICAL_MP_ANCHORS_3D: dict[str, tuple[int, tuple[float, float, float]]] = {
    "left_eye_outer": (33, (-0.0456, 0.0222, 0.0268)),
    "left_eye_inner": (133, (-0.0183, 0.0203, 0.0362)),
    "right_eye_inner": (362, (0.0183, 0.0203, 0.0362)),
    "right_eye_outer": (263, (0.0456, 0.0222, 0.0268)),
    "nose_bridge": (168, (0.0, 0.0267, 0.0479)),
    "nose_tip": (1, (0.0, -0.0122, 0.0721)),
    "nose_left": (98, (-0.0161, -0.0183, 0.0544)),
    "nose_right": (327, (0.0161, -0.0183, 0.0544)),
    "mouth_left": (61, (-0.0247, -0.0420, 0.0488)),
    "mouth_right": (291, (0.0247, -0.0420, 0.0488)),
    "chin": (152, (0.0, -0.0825, 0.0498)),
    "forehead_center": (10, (0.0, 0.0725, 0.0412)),
    "left_cheek": (234, (-0.0719, 0.0020, -0.0090)),
    "right_cheek": (454, (0.0719, 0.0020, -0.0090)),
}

# Subset matching v3/character/manifest.json `roi_anchors_512` for deterministic offline PnP.
CANONICAL_MANIFEST_ANCHORS_3D: dict[str, tuple[float, float, float]] = {
    "left_eye": (-0.0320, 0.0213, 0.0315),
    "right_eye": (0.0320, 0.0213, 0.0315),
    "nose_tip": (0.0, -0.0122, 0.0721),
    "mouth_left": (-0.0247, -0.0420, 0.0488),
    "mouth_right": (0.0247, -0.0420, 0.0488),
    "chin": (0.0, -0.0825, 0.0498),
    "left_cheek": (-0.0580, -0.0140, 0.0180),
    "right_cheek": (0.0580, -0.0140, 0.0180),
}


@dataclass(frozen=True)
class Flex1PortraitInput:
    """Prepared 512x512 input image, alpha matte, head-centric camera, and initial 135-D code."""

    name: str
    tracking_method: str
    rgb_masked_white_512: np.ndarray  # (512, 512, 3) uint8 sRGB composited over white
    alpha_512: np.ndarray | None      # (512, 512) float32 in [0, 1], or None if unmatted
    input_camera: Flex1Camera
    input_control: Flex1ControlVector
    crop_box_yx: tuple[int, int, int, int]
    reprojection_error_px: float | None
    metadata: dict[str, Any]


def crop_itw_image_512(
    img_rgb: np.ndarray,
    crop_ymin_ymax_xmin_xmax: Sequence[int] | np.ndarray,
    *,
    enlarge_factor: float = 0.1,
    fill_value: int = 255,
) -> np.ndarray:
    """Exact reproduction of `InTheWildDataAdapter.load_image` crop + white pad + resize."""
    crop = [int(x) for x in crop_ymin_ymax_xmin_xmax]
    offset = int((crop[1] - crop[0]) * enlarge_factor)
    extend_bottom_raw = max(0, offset - (img_rgb.shape[0] - crop[1]))
    offset_top = offset + extend_bottom_raw
    offset_bottom = 2 * offset - offset_top
    extend_top = max(0, offset_top - crop[0])
    extend_left = max(0, offset - crop[2])
    extend_right = max(0, offset - (img_rgb.shape[1] - crop[3]))

    h, w = img_rgb.shape[:2]
    is_rgb = img_rgb.ndim == 3
    dtype = img_rgb.dtype
    if is_rgb:
        top_pad = np.full((extend_top, w, img_rgb.shape[2]), fill_value, dtype=dtype)
        im = np.concatenate([top_pad, img_rgb], axis=0)
        left_pad = np.full((im.shape[0], extend_left, img_rgb.shape[2]), fill_value, dtype=dtype)
        right_pad = np.full((im.shape[0], extend_right, img_rgb.shape[2]), fill_value, dtype=dtype)
        im = np.concatenate([left_pad, im, right_pad], axis=1)
    else:
        top_pad = np.full((extend_top, w), fill_value, dtype=dtype)
        im = np.concatenate([top_pad, img_rgb], axis=0)
        left_pad = np.full((im.shape[0], extend_left), fill_value, dtype=dtype)
        right_pad = np.full((im.shape[0], extend_right), fill_value, dtype=dtype)
        im = np.concatenate([left_pad, im, right_pad], axis=1)

    y0 = crop[0] - offset_top + extend_top
    y1 = crop[1] + offset_bottom + extend_top
    x0 = crop[2] - offset + extend_left
    x1 = crop[3] + offset + extend_left
    cropped = im[y0:y1, x0:x1]
    if cropped.shape[0] != 512 or cropped.shape[1] != 512:
        cropped = cv2.resize(cropped, (512, 512), interpolation=cv2.INTER_AREA)
    return cropped


def load_bundled_itw_sample(
    person: str = "marble_sculpture",
    *,
    repo_dir: Path = DEFAULT_FLEX1_REPO_DIR,
) -> Flex1PortraitInput:
    """Load one bundled ITW test portrait and its Pixel3DMM `.frame` safely."""
    data_dir = repo_dir / "data"
    img_path = data_dir / "inputs/itw" / f"{person}.jpg"
    if not img_path.is_file():
        img_path = data_dir / "inputs/itw" / f"{person}.png"
    if not img_path.is_file():
        raise Flex1ContractError(f"Bundled ITW portrait not found for {person!r} under {data_dir}")

    crop_path = (
        data_dir / "pixel3dmm_processing/processing/itw" / person / "tracking/crop_ymin_ymax_xmin_xmax.npy"
    )
    frame_path = (
        data_dir
        / "pixel3dmm_processing/tracking/itw"
        / person
        / "tracking_nV1_noPho_uv2000.0_n1000.0/checkpoint/00000.frame"
    )
    if not crop_path.is_file() or not frame_path.is_file():
        raise Flex1ContractError(
            f"Missing bundled Pixel3DMM tracking files for {person!r}: {crop_path}, {frame_path}"
        )

    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise Flex1ContractError(f"Failed to read bundled image {img_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    crop = np.load(crop_path)
    im512 = crop_itw_image_512(img_rgb, crop)

    tracking = safe_load_pixel3dmm_frame(frame_path)
    cam, _ = pixel3dmm_camera_and_head_pose_to_flex1_camera(
        tracking,
        crop_ymin_ymax_xmin_xmax=crop,
        orig_image_height=img_rgb.shape[0],
    )
    ctrl = Flex1ControlVector.from_pixel3dmm_tracking(tracking)

    return Flex1PortraitInput(
        name=person,
        tracking_method="pixel3dmm_bundled_tracking",
        rgb_masked_white_512=im512,
        alpha_512=None,
        input_camera=cam,
        input_control=ctrl,
        crop_box_yx=(int(crop[0]), int(crop[1]), int(crop[2]), int(crop[3])),
        reprojection_error_px=None,
        metadata={
            "image_path": str(img_path),
            "frame_path": str(frame_path),
            "orig_shape_hw": [int(img_rgb.shape[0]), int(img_rgb.shape[1])],
            "note": "Bundled ITW portrait loaded without MODNet matting; white-background ITW image.",
        },
    )


def load_bundled_nersemble_sequence(
    sequence_name: str,
    *,
    repo_dir: Path = DEFAULT_FLEX1_REPO_DIR,
    participant_id: int = 240,
    max_frames: int | None = None,
) -> list[Flex1ControlVector]:
    """Safely load real Pixel3DMM-tracked 135-D FLAME control trajectories from NeRSemble."""
    ckpt_dir = (
        repo_dir
        / "data/pixel3dmm_processing/tracking/nersemble"
        / f"{participant_id:03d}"
        / sequence_name
        / "222200037/tracking_nV1_noPho_uv2000.0_n1000.0/checkpoint"
    )
    if not ckpt_dir.is_dir():
        raise Flex1ContractError(f"Bundled NeRSemble sequence not found: {ckpt_dir}")
    frame_files = sorted(ckpt_dir.glob("*.frame"))
    if max_frames is not None:
        frame_files = frame_files[:max_frames]
    return [Flex1ControlVector.from_pixel3dmm_tracking(safe_load_pixel3dmm_frame(p)) for p in frame_files]


def solve_head_centric_pnp(
    points_3d: np.ndarray,
    points_2d: np.ndarray,
    *,
    focal_px: float = 1650.0,
    cx_px: float = 256.0,
    cy_px: float = 256.0,
    width: int = 512,
    height: int = 512,
    init_distance_m: float = 1.0,
) -> tuple[Flex1Camera, float]:
    """Solve OpenCV PnP initialized at the canonical frontal camera (`R=diag(1,-1,-1), t=(0,0,d)`).

    Using `useExtrinsicGuess=True` prevents the planar-face Z-flip local minimum.
    Returns `(Flex1Camera, mean_reprojection_error_px)`.
    """
    pts3d = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
    pts2d = np.asarray(points_2d, dtype=np.float64).reshape(-1, 2)
    if pts3d.shape[0] < 6 or pts3d.shape[0] != pts2d.shape[0]:
        raise Flex1ContractError(
            f"solvePnP requires >=6 matched 3D/2D points, got {pts3d.shape} vs {pts2d.shape}"
        )

    k = np.array(
        [[float(focal_px), 0.0, float(cx_px)], [0.0, float(focal_px), float(cy_px)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    # Canonical frontal OpenCV world2cam: +X right, -Y down, -Z forward, camera at (0, 0, +d).
    r_init = np.diag([1.0, -1.0, -1.0])
    rvec_init, _ = cv2.Rodrigues(r_init)
    tvec_init = np.array([[0.0], [0.0], [float(init_distance_m)]], dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        pts3d,
        pts2d,
        k,
        None,
        rvec=rvec_init.copy(),
        tvec=tvec_init.copy(),
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise Flex1ContractError("cv2.solvePnP failed to converge on portrait landmarks.")

    r_w2c, _ = cv2.Rodrigues(rvec)
    t_w2c = tvec[:, 0]
    if t_w2c[2] <= 0.1:
        raise Flex1ContractError(f"Degenerate PnP solution with camera depth Z={t_w2c[2]:.4f} m")

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = nearest_proper_rotation(r_w2c.T)
    c2w[:3, 3] = -(r_w2c.T @ t_w2c)

    proj, _ = cv2.projectPoints(pts3d, rvec, tvec, k, None)
    reproj_err = float(np.mean(np.linalg.norm(proj[:, 0, :] - pts2d, axis=1)))
    return (
        Flex1Camera(
            cam2world_opencv=c2w.astype(np.float32),
            intrinsics_px=k.astype(np.float32),
            width=width,
            height=height,
        ),
        reproj_err,
    )


def _crop_square_with_pad(
    img: np.ndarray,
    center_xy: tuple[float, float],
    crop_size_px: float,
    *,
    fill_value: float = 255.0,
    out_size: int = 512,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Extract an unrotated square crop centered at `center_xy` with edge padding, then resize."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    half = float(crop_size_px) * 0.5
    x0 = int(round(cx - half))
    y0 = int(round(cy - half))
    size_int = int(round(crop_size_px))
    x1 = x0 + size_int
    y1 = y0 + size_int

    h, w = img.shape[:2]
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - w)
    pad_b = max(0, y1 - h)

    if img.ndim == 3:
        padded = cv2.copyMakeBorder(
            img,
            pad_t,
            pad_b,
            pad_l,
            pad_r,
            borderType=cv2.BORDER_CONSTANT,
            value=(fill_value, fill_value, fill_value),
        )
    else:
        padded = cv2.copyMakeBorder(
            img,
            pad_t,
            pad_b,
            pad_l,
            pad_r,
            borderType=cv2.BORDER_CONSTANT,
            value=fill_value,
        )

    cropped = padded[y0 + pad_t : y1 + pad_t, x0 + pad_l : x1 + pad_l]
    resized = cv2.resize(cropped, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return resized, (y0, y1, x0, x1)


def align_approved_character_to_flex1(
    *,
    manifest_path: Path = DEFAULT_CHARACTER_MANIFEST_PATH,
    repo_root: Path = REPO_ROOT,
    mediapipe_landmarks_512: np.ndarray | None = None,
    crop_scale_multiplier: float = 1.24,
    focal_px: float = 1650.0,
) -> Flex1PortraitInput:
    """Prepare approved fictional adult portrait for FLEX-1 via FLAME-free template-PnP.

    Steps:
      1. Verify SHA-256 of `master-720.png` and `alpha.png` from `v3/character/manifest.json`.
      2. Extract a square head-centered crop scaled by `crop_scale_multiplier` (default 1.24x
         over the R1 512 crop -> ~635 px square resized to 512x512) so facial scale matches
         FLEX-1's Pixel3DMM ITW distribution (inter-ocular ~107 px, face height ~255-305 px).
      3. Composite subject over pure white using the vetted `alpha.png` matte (no MODNet).
      4. Solve head-centric OpenCV camera via `solve_head_centric_pnp` using either provided
         MediaPipe 478-landmark 2D coordinates on the 512 crop (`CANONICAL_MP_ANCHORS_3D`)
         or manifest `roi_anchors_512` (`CANONICAL_MANIFEST_ANCHORS_3D`).
    """
    char_check = verify_character_portrait_assets(manifest_path, repo_root=repo_root)
    if not char_check["ok"]:
        raise Flex1ContractError(f"Approved character verification failed: {char_check['issues']}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assets = manifest["character_pack"]["assets"]
    crop_cfg = assets["face_crop_transform"]
    r1_cx, r1_cy = float(crop_cfg["center_xy_px"][0]), float(crop_cfg["center_xy_px"][1])
    r1_size = float(crop_cfg["crop_size_px"])

    # Shift slightly down/larger to match ITW head+neck framing while staying centered on face.
    crop_size = r1_size * float(crop_scale_multiplier)
    crop_center = (r1_cx, r1_cy + 14.0)

    src_bgr = cv2.imread(char_check["source_portrait_path"], cv2.IMREAD_COLOR)
    if src_bgr is None:
        raise Flex1ContractError(f"Failed to read {char_check['source_portrait_path']}")
    src_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)

    matte_raw = cv2.imread(char_check["subject_matte_path"], cv2.IMREAD_UNCHANGED)
    if matte_raw is None:
        raise Flex1ContractError(f"Failed to read {char_check['subject_matte_path']}")
    if matte_raw.ndim == 3:
        matte_raw = matte_raw[:, :, 0]
    matte_f32 = matte_raw.astype(np.float32) / (65535.0 if matte_raw.dtype == np.uint16 else 255.0)
    matte_f32 = np.clip(matte_f32, 0.0, 1.0)

    rgb_512, crop_box_yx = _crop_square_with_pad(
        src_rgb, crop_center, crop_size, fill_value=255.0, out_size=512
    )
    alpha_512, _ = _crop_square_with_pad(
        matte_f32, crop_center, crop_size, fill_value=0.0, out_size=512
    )
    alpha_512 = np.clip(alpha_512.astype(np.float32), 0.0, 1.0)

    # Composite subject onto pure white background in sRGB matching FLEX-1's masked input domain
    rgb_white_f = rgb_512.astype(np.float32) * alpha_512[:, :, None] + 255.0 * (
        1.0 - alpha_512[:, :, None]
    )
    rgb_white_u8 = np.clip(np.round(rgb_white_f), 0, 255).astype(np.uint8)

    if mediapipe_landmarks_512 is not None:
        lms = np.asarray(mediapipe_landmarks_512, dtype=np.float64)
        if lms.ndim != 2 or lms.shape[1] != 2 or lms.shape[0] < 468:
            raise Flex1ContractError(
                f"Expected MediaPipe landmarks (>=468, 2), got {lms.shape}"
            )
        pts3d = np.array([v[1] for v in CANONICAL_MP_ANCHORS_3D.values()], dtype=np.float64)
        pts2d = np.array([lms[v[0]] for v in CANONICAL_MP_ANCHORS_3D.values()], dtype=np.float64)
        anchor_source = "mediapipe_14pt_gghead_pnp"
    else:
        # Map R1 manifest roi_anchors_512 from the R1 512 crop into the new FLEX-1 512 crop.
        roi = assets["roi_anchors_512"]
        r1_x0 = r1_cx - r1_size * 0.5
        r1_y0 = r1_cy - r1_size * 0.5
        y0_new, y1_new, x0_new, x1_new = crop_box_yx
        scale_x = 512.0 / float(x1_new - x0_new)
        scale_y = 512.0 / float(y1_new - y0_new)

        pts3d_list = []
        pts2d_list = []
        for name, xyz in CANONICAL_MANIFEST_ANCHORS_3D.items():
            px_r1, py_r1 = roi[name]
            px_720 = r1_x0 + float(px_r1) * (r1_size / 512.0)
            py_720 = r1_y0 + float(py_r1) * (r1_size / 512.0)
            px_new = (px_720 - float(x0_new)) * scale_x
            py_new = (py_720 - float(y0_new)) * scale_y
            pts3d_list.append(xyz)
            pts2d_list.append((px_new, py_new))
        pts3d = np.array(pts3d_list, dtype=np.float64)
        pts2d = np.array(pts2d_list, dtype=np.float64)
        anchor_source = "manifest_roi_8pt_gghead_pnp"

    # Choose focal length so camera sits at ~1.0 m (matching Pixel3DMM ITW training distribution).
    cam, reproj_err = solve_head_centric_pnp(
        pts3d, pts2d, focal_px=focal_px, cx_px=256.0, cy_px=256.0
    )
    cam_dist = float(np.linalg.norm(cam.cam2world_opencv[:3, 3]))
    if cam_dist > 0.25 and abs(cam_dist - 1.0) > 0.05:
        adjusted_focal = float(np.clip(focal_px / cam_dist, 1200.0, 2100.0))
        cam, reproj_err = solve_head_centric_pnp(
            pts3d, pts2d, focal_px=adjusted_focal, cx_px=256.0, cy_px=256.0
        )

    return Flex1PortraitInput(
        name=str(char_check["character_revision"]),
        tracking_method="template_pnp_gghead_fallback",
        rgb_masked_white_512=rgb_white_u8,
        alpha_512=alpha_512,
        input_camera=cam,
        input_control=Flex1ControlVector.canonical_neutral(),
        crop_box_yx=crop_box_yx,
        reprojection_error_px=reproj_err,
        metadata={
            "character_id": char_check["character_id"],
            "character_revision": char_check["character_revision"],
            "source_portrait_sha256": char_check["source_portrait_sha256"],
            "subject_matte_sha256": char_check["subject_matte_sha256"],
            "anchor_source": anchor_source,
            "crop_scale_multiplier": float(crop_scale_multiplier),
            "camera_distance_m": float(np.linalg.norm(cam.cam2world_opencv[:3, 3])),
            "focal_px": float(cam.intrinsics_px[0, 0]),
            "pixel3dmm_used": False,
        },
    )


class MediaPipeLandmarkObserver:
    """Reusable MediaPipe Face Landmarker context manager (CPU XNNPACK delegate)."""

    def __init__(
        self,
        model_asset_path: Path = REPO_ROOT / "v3/.local/r1/portrait-tools/face_landmarker.task",
    ) -> None:
        self.model_asset_path = Path(model_asset_path)
        self._detector: Any = None
        self._mp: Any = None

    def __enter__(self) -> "MediaPipeLandmarkObserver":
        if self.model_asset_path.is_file():
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(self.model_asset_path),
                    delegate=mp_python.BaseOptions.Delegate.CPU,
                ),
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=True,
                num_faces=1,
            )
            self._mp = mp
            self._detector = mp_vision.FaceLandmarker.create_from_options(opts)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def detect(self, img_rgb: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Detect 478 2D landmarks (px) and 4x4 face transform on an RGB uint8 image."""
        if self._detector is None or self._mp is None:
            return None, None
        res = self._detector.detect(
            self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(img_rgb),
            )
        )
        if not res.face_landmarks:
            return None, None
        h, w = img_rgb.shape[:2]
        lms = np.array([[lm.x * w, lm.y * h] for lm in res.face_landmarks[0]], dtype=np.float32)
        mat = (
            np.asarray(res.facial_transformation_matrixes[0], dtype=np.float32)
            if res.facial_transformation_matrixes
            else None
        )
        return lms, mat


def detect_mediapipe_landmarks_512(
    img_rgb_512: np.ndarray,
    *,
    model_asset_path: Path = REPO_ROOT / "v3/.local/r1/portrait-tools/face_landmarker.task",
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Run MediaPipe Face Landmarker once; prefer MediaPipeLandmarkObserver for batch calls."""
    with MediaPipeLandmarkObserver(model_asset_path) as obs:
        return obs.detect(img_rgb_512)


def measure_facial_metrics_from_landmarks(
    lms: np.ndarray, transform_4x4: np.ndarray | None = None
) -> dict[str, float]:
    """Compute interpretable landmark measurements normalized by outer eye span (33-263)."""
    eye_l = lms[33]
    eye_r = lms[263]
    eye_span = float(max(1e-3, np.linalg.norm(eye_r - eye_l)))
    eye_mid = 0.5 * (eye_l + eye_r)

    # Vertical inner lip gap (13 upper inner lip, 14 lower inner lip)
    lip_gap_px = float(np.linalg.norm(lms[14] - lms[13]))
    # Mouth corner width (61 left, 291 right)
    mouth_width_px = float(np.linalg.norm(lms[291] - lms[61]))
    # Left & right eyelid aperture (159-145, 386-374)
    left_eye_ap_px = float(np.linalg.norm(lms[159] - lms[145]))
    right_eye_ap_px = float(np.linalg.norm(lms[386] - lms[374]))
    # Nose tip horizontal offset relative to eye midpoint (positive = camera right)
    nose_dx_px = float(lms[1, 0] - eye_mid[0])
    # Chin vertical distance below eye midpoint
    chin_dy_px = float(lms[152, 1] - eye_mid[1])

    # Iris pupil horizontal offset relative to each eye's corner midpoint (468 left iris, 473 right iris)
    left_eye_center_x = 0.5 * float(lms[33, 0] + lms[133, 0])
    right_eye_center_x = 0.5 * float(lms[362, 0] + lms[263, 0])
    left_eye_width = max(1e-3, abs(float(lms[133, 0] - lms[33, 0])))
    right_eye_width = max(1e-3, abs(float(lms[263, 0] - lms[362, 0])))
    if lms.shape[0] >= 474:
        left_pupil_dx_norm = (float(lms[468, 0]) - left_eye_center_x) / left_eye_width
        right_pupil_dx_norm = (float(lms[473, 0]) - right_eye_center_x) / right_eye_width
        pupil_dx_norm = 0.5 * (left_pupil_dx_norm + right_pupil_dx_norm)
    else:
        left_pupil_dx_norm = 0.0
        right_pupil_dx_norm = 0.0
        pupil_dx_norm = 0.0

    out: dict[str, float] = {
        "eye_span_px": eye_span,
        "lip_gap_px": lip_gap_px,
        "lip_gap_norm": lip_gap_px / eye_span,
        "mouth_width_px": mouth_width_px,
        "mouth_width_norm": mouth_width_px / eye_span,
        "mouth_aspect_ratio": lip_gap_px / max(1e-3, mouth_width_px),
        "left_eye_aperture_px": left_eye_ap_px,
        "right_eye_aperture_px": right_eye_ap_px,
        "eye_aperture_norm": 0.5 * (left_eye_ap_px + right_eye_ap_px) / eye_span,
        "left_pupil_dx_norm": left_pupil_dx_norm,
        "right_pupil_dx_norm": right_pupil_dx_norm,
        "pupil_dx_norm": pupil_dx_norm,
        "nose_dx_px": nose_dx_px,
        "nose_dx_norm": nose_dx_px / eye_span,
        "chin_dy_norm": chin_dy_px / eye_span,
    }
    if transform_4x4 is not None and transform_4x4.shape == (4, 4):
        r = transform_4x4[:3, :3].astype(np.float64)
        # MediaPipe face transform: +X subject left/camera right, +Y up, +Z toward camera.
        sy = float(np.hypot(r[0, 0], r[1, 0]))
        yaw_rad = float(np.arctan2(r[0, 2], r[2, 2]))
        pitch_rad = float(np.arctan2(-r[1, 2], sy))
        roll_rad = float(np.arctan2(r[1, 0], r[0, 0]))
        out["mp_est_yaw_deg"] = float(np.degrees(yaw_rad))
        out["mp_est_pitch_deg"] = float(np.degrees(pitch_rad))
        out["mp_est_roll_deg"] = float(np.degrees(roll_rad))
    return out
