"""Replaceable in-memory JPEG encoders and validation/decode helpers (zero GPU imports).

JPEG is a local measurement transport for the first live V3 slice (docs/v3/LIVE_SLICE.md)
and does not qualify H.264/NVENC transport.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np

from .contracts import DEFAULT_JPEG_QUALITY, EncodeError, is_exact_int

JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"


def validate_jpeg_quality(quality: Any) -> int:
    """Validate JPEG quality integer in [1, 100]."""
    if not is_exact_int(quality) or not (1 <= quality <= 100):
        raise ValueError(f"jpeg_quality must be an integer in [1, 100], got {quality!r}")
    return int(quality)


def validate_rgb_frame(
    rgb_frame: Any,
    *,
    expected_width: int | None = None,
    expected_height: int | None = None,
) -> np.ndarray:
    """Verify `rgb_frame` is a non-empty uint8 (H, W, 3) RGB numpy array."""
    if not isinstance(rgb_frame, np.ndarray):
        raise EncodeError(f"Expected numpy.ndarray RGB frame, got {type(rgb_frame).__name__}")
    if rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
        raise EncodeError(f"Expected 3-channel (H, W, 3) RGB frame, got shape {rgb_frame.shape}")
    if rgb_frame.dtype != np.uint8:
        raise EncodeError(f"Expected uint8 RGB frame, got dtype {rgb_frame.dtype}")
    h, w, _ = rgb_frame.shape
    if h <= 0 or w <= 0:
        raise EncodeError(f"RGB frame has empty dimensions: {rgb_frame.shape}")
    if expected_height is not None and h != expected_height:
        raise EncodeError(f"RGB frame height {h} != expected {expected_height}")
    if expected_width is not None and w != expected_width:
        raise EncodeError(f"RGB frame width {w} != expected {expected_width}")
    return np.ascontiguousarray(rgb_frame)


def validate_jpeg_bytes(data: Any) -> bytes:
    """Verify `data` is a complete JPEG `bytes` buffer with SOI and EOI markers."""
    if not isinstance(data, bytes):
        raise EncodeError(f"Encoded JPEG must be bytes, got {type(data).__name__}")
    if len(data) < 4 or not data.startswith(JPEG_SOI) or not data.endswith(JPEG_EOI):
        raise EncodeError(
            f"Incomplete or invalid JPEG payload (len={len(data)}, "
            f"head={data[:2]!r}, tail={data[-2:]!r})"
        )
    return data


class OpenCVJpegEncoder:
    """In-memory JPEG encoder backed by OpenCV (`cv2.imencode`), lazily imported on CPU."""

    encoding = "jpeg"
    backend_name = "opencv_imencode"

    def __init__(self, *, quality: int = DEFAULT_JPEG_QUALITY) -> None:
        self.quality = validate_jpeg_quality(quality)
        self._cv2: Any = None

    def _get_cv2(self) -> Any:
        if self._cv2 is None:
            try:
                import cv2  # type: ignore[import-not-found]
            except Exception as exc:
                raise EncodeError(
                    "OpenCV (cv2) is required for OpenCVJpegEncoder; install opencv-python-headless "
                    "or inject a PillowJpegEncoder."
                ) from exc
            self._cv2 = cv2
        return self._cv2

    def encode(self, rgb_frame: np.ndarray) -> bytes:
        rgb = validate_rgb_frame(rgb_frame)
        cv2 = self._get_cv2()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(
            ".jpg",
            bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.quality],
        )
        if not ok or buf is None:
            raise EncodeError("cv2.imencode('.jpg', ...) failed to encode RGB frame")
        return validate_jpeg_bytes(buf.tobytes())


class PillowJpegEncoder:
    """In-memory JPEG encoder backed by Pillow (`PIL.Image`), lazily imported on CPU."""

    encoding = "jpeg"
    backend_name = "pillow_jpeg"

    def __init__(self, *, quality: int = DEFAULT_JPEG_QUALITY, subsampling: int = 2) -> None:
        self.quality = validate_jpeg_quality(quality)
        if not is_exact_int(subsampling) or subsampling not in (0, 1, 2):
            raise ValueError(f"subsampling must be 0 (4:4:4), 1 (4:2:2), or 2 (4:2:0), got {subsampling!r}")
        self.subsampling = int(subsampling)
        self._image_mod: Any = None

    def _get_image_mod(self) -> Any:
        if self._image_mod is None:
            try:
                from PIL import Image  # type: ignore[import-not-found]
            except Exception as exc:
                raise EncodeError(
                    "Pillow (PIL) is required for PillowJpegEncoder; install pillow "
                    "or use OpenCVJpegEncoder."
                ) from exc
            self._image_mod = Image
        return self._image_mod

    def encode(self, rgb_frame: np.ndarray) -> bytes:
        rgb = validate_rgb_frame(rgb_frame)
        image_mod = self._get_image_mod()
        buf = io.BytesIO()
        img = image_mod.fromarray(rgb)
        img.save(buf, format="JPEG", quality=self.quality, subsampling=self.subsampling)
        return validate_jpeg_bytes(buf.getvalue())


def decode_jpeg_rgb(data: bytes) -> np.ndarray:
    """Decode complete JPEG bytes into an (H, W, 3) uint8 RGB numpy array on CPU."""
    raw = validate_jpeg_bytes(data)
    try:
        import cv2  # type: ignore[import-not-found]

        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise EncodeError("cv2.imdecode failed to decode JPEG payload")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except ImportError:
        try:
            from PIL import Image  # type: ignore[import-not-found]
        except Exception as exc:
            raise EncodeError(
                "Either OpenCV (cv2) or Pillow (PIL) is required to decode JPEG bytes"
            ) from exc
        with Image.open(io.BytesIO(raw)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)


__all__ = [
    "JPEG_EOI",
    "JPEG_SOI",
    "OpenCVJpegEncoder",
    "PillowJpegEncoder",
    "decode_jpeg_rgb",
    "validate_jpeg_bytes",
    "validate_jpeg_quality",
    "validate_rgb_frame",
]
