"""CPU-only MediaPipe Face Landmarker wrapper and protocol for synthetic CPU tests."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .contracts import (
    AssetVerificationError,
    DEFAULT_LANDMARKER_PATH,
    EXPECTED_LANDMARKER_SHA256,
    sha256_file,
)


def _configure_cpu_software_egl() -> None:
    """Prefer Mesa software EGL on Linux so MediaPipe CPU execution never initializes CUDA/NV EGL."""
    mesa_vendor = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    if mesa_vendor.is_file() and "__EGL_VENDOR_LIBRARY_FILENAMES" not in os.environ:
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(mesa_vendor)
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")


@dataclass(frozen=True)
class RawFaceDetection:
    """Single-frame landmark detection output from MediaPipe or a synthetic test tracker."""

    face_count: int
    landmarks_2d: np.ndarray | None  # (478, 2) float64 pixel coordinates
    mp_transform_4x4: np.ndarray | None = None
    blendshapes: dict[str, float] | None = None


class FaceTracker(Protocol):
    """Protocol implemented by MediaPipeFaceTracker and deterministic synthetic test trackers."""

    @property
    def landmarker_sha256(self) -> str | None: ...

    def detect(self, rgb_u8: np.ndarray) -> RawFaceDetection: ...


def verify_landmarker_asset(
    model_path: Path = DEFAULT_LANDMARKER_PATH,
    *,
    expected_sha256: str | None = EXPECTED_LANDMARKER_SHA256,
) -> str:
    """Verify the pinned local MediaPipe landmarker asset exists and matches SHA-256."""
    p = Path(model_path)
    if not p.is_file():
        raise AssetVerificationError(f"Pinned local MediaPipe landmarker not found: {p}")
    digest = sha256_file(p)
    if expected_sha256 is not None and digest != expected_sha256:
        raise AssetVerificationError(
            f"MediaPipe landmarker SHA-256 mismatch for {p}: "
            f"expected {expected_sha256}, got {digest}"
        )
    return digest


class MediaPipeFaceTracker:
    """Strictly CPU offline wrapper around the pinned MediaPipe 478-landmark FaceLandmarker."""

    def __init__(
        self,
        model_asset_path: Path = DEFAULT_LANDMARKER_PATH,
        *,
        expected_sha256: str | None = EXPECTED_LANDMARKER_SHA256,
        verify_hash: bool = True,
        force_software_egl: bool = True,
    ) -> None:
        self.model_asset_path = Path(model_asset_path)
        self._expected_sha256 = expected_sha256 if verify_hash else None
        self._force_software_egl = force_software_egl
        self._sha256: str | None = None
        self._mp: Any = None
        self._detector: Any = None

    @property
    def landmarker_sha256(self) -> str | None:
        return self._sha256

    def __enter__(self) -> MediaPipeFaceTracker:
        self._sha256 = verify_landmarker_asset(
            self.model_asset_path,
            expected_sha256=self._expected_sha256,
        )
        if self._force_software_egl:
            _configure_cpu_software_egl()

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
            num_faces=2,  # detect >1 face so multi-face frames fail closed cleanly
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
            raise RuntimeError("MediaPipeFaceTracker must be entered as a context manager")
        img = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Expected RGB image (H, W, 3), got {img.shape}")
        h, w = img.shape[:2]
        res = self._detector.detect(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=img)
        )
        n_faces = len(res.face_landmarks)
        if n_faces != 1:
            return RawFaceDetection(face_count=n_faces, landmarks_2d=None)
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
            bs = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
        return RawFaceDetection(
            face_count=1,
            landmarks_2d=lms,
            mp_transform_4x4=mat,
            blendshapes=bs,
        )
