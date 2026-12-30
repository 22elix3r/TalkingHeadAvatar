"""Pure-CPU MediaPipe Face Landmarker wrapper, PNG/color utilities, and facial geometry helpers.

Enforces 100% CPU execution (Mesa software EGL + XNNPACK CPU delegate) and verifies the
pinned local MediaPipe Face Landmarker SHA-256 before loading.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_LANDMARKER_PATH = Path("v3/.local/r1/portrait-tools/face_landmarker.task")
LANDMARKER_EXPECTED_SHA256 = (
    "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
)

# MediaPipe 478-landmark anatomical indices (image-left = subject-right, image-right = subject-left)
LM_LEFT_EYE_OUTER = 33
LM_LEFT_EYE_INNER = 133
LM_LEFT_LID_TOP = 159
LM_LEFT_LID_BOT = 145
LM_LEFT_IRIS_CENTER = 468
LM_LEFT_IRIS_RING: tuple[int, ...] = (469, 470, 471, 472)

LM_RIGHT_EYE_INNER = 362
LM_RIGHT_EYE_OUTER = 263
LM_RIGHT_LID_TOP = 386
LM_RIGHT_LID_BOT = 374
LM_RIGHT_IRIS_CENTER = 473
LM_RIGHT_IRIS_RING: tuple[int, ...] = (474, 475, 476, 477)

LM_LEFT_BROW = 105
LM_RIGHT_BROW = 334
LM_NOSE_BRIDGE = 168
LM_NOSE_TIP = 1
LM_FOREHEAD_TOP = 10
LM_FOREHEAD_MID = 151
LM_CHIN = 152
LM_MOUTH_LEFT = 61
LM_MOUTH_RIGHT = 291
LM_LIP_UPPER_INNER = 13
LM_LIP_LOWER_INNER = 14
LM_LEFT_CHEEK_OUTER = 234
LM_RIGHT_CHEEK_OUTER = 454

LM_INNER_MOUTH_RING: tuple[int, ...] = (
    78,
    191,
    80,
    81,
    82,
    13,
    312,
    311,
    310,
    415,
    308,
    324,
    318,
    402,
    317,
    14,
    87,
    178,
    88,
    95,
)

# Bony cranial / nasal-bridge / medial-orbital anchors (resistant to jaw, lip, brow, and cheek deformation).
RIGID_CRANIAL_ANCHORS: tuple[int, ...] = (
    168,
    6,
    197,
    195,
    5,  # bony nasal dorsum
    122,
    351,
    188,
    412,  # lateral nasal bridge
    114,
    343,
    217,
    437,  # medial infra-orbital / nasal sidewall
    133,
    362,
    155,
    382,  # medial canthi (bony canthal tendons)
    243,
    463,  # inner orbital rims
    33,
    263,
    130,
    359,  # lateral canthi
)

# Strict medial bony anchors excluding lateral eyelid skin (used when eyelids are tightly shut).
BONY_MEDIAL_ANCHORS: tuple[int, ...] = (
    168,
    6,
    197,
    195,
    5,
    122,
    351,
    188,
    412,
    114,
    343,
    217,
    437,
    133,
    362,
    155,
    382,
    243,
    463,
)

# Canonical adult anthropometric outer-canthus span (mm) used for normalized 3DMM mm scaling.
CANONICAL_OUTER_CANTHUS_MM = 94.0

DISALLOWED_PNG_METADATA_CHUNKS: frozenset[str] = frozenset(
    {"tEXt", "zTXt", "iTXt", "eXIf", "tIME"}
)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def enforce_pure_cpu_env() -> None:
    """Force CPU-only execution and Mesa software EGL before importing MediaPipe."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    os.environ.setdefault("__GLX_VENDOR_LIBRARY_NAME", "mesa")
    mesa_egl = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    if mesa_egl.is_file():
        os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(mesa_egl))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def srgb_u8_to_linear(img_u8: np.ndarray) -> np.ndarray:
    x = img_u8.astype(np.float32) / 255.0
    return np.where(
        x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)
    ).astype(np.float32)


def linear_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin.astype(np.float32), 0.0, 1.0)
    srgb = np.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def composite_rgba_linear(rgba: np.ndarray, backdrop_rgb: np.ndarray) -> np.ndarray:
    """Composite straight-alpha RGBA uint8 over an RGB uint8 backdrop in linear sRGB."""
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError(f"Expected (H, W, 4) uint8 RGBA, got {rgba.shape} {rgba.dtype}")
    h, w = rgba.shape[:2]
    if backdrop_rgb.shape[:2] != (h, w):
        bg = cv2.resize(backdrop_rgb, (w, h), interpolation=cv2.INTER_AREA)
    else:
        bg = backdrop_rgb
    alpha_u8 = rgba[:, :, 3]
    if int(alpha_u8.min()) == 255:
        return rgba[:, :, :3].copy()
    alpha = (alpha_u8.astype(np.float32) / 255.0)[:, :, None]
    fg_lin = srgb_u8_to_linear(rgba[:, :, :3])
    bg_lin = srgb_u8_to_linear(bg)
    return linear_to_srgb_u8(fg_lin * alpha + bg_lin * (1.0 - alpha))


def read_image_rgb(
    path: Path, backdrop_rgb: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read an image as uint8 RGB (H, W, 3) plus optional float32 alpha in [0, 1]."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Failed to decode image: {path}")
    if raw.ndim == 2:
        if raw.dtype == np.uint16:
            u8 = np.clip(np.rint(raw.astype(np.float32) / 257.0), 0, 255).astype(np.uint8)
        else:
            u8 = raw.astype(np.uint8)
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB), None
    if raw.dtype == np.uint16:
        raw = np.clip(np.rint(raw.astype(np.float32) / 257.0), 0, 255).astype(np.uint8)
    if raw.shape[2] == 4:
        rgba = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)
        alpha = rgba[:, :, 3].astype(np.float32) / 255.0
        if backdrop_rgb is not None:
            rgb = composite_rgba_linear(rgba, backdrop_rgb)
        else:
            bg = np.full((rgba.shape[0], rgba.shape[1], 3), 136, dtype=np.uint8)
            rgb = composite_rgba_linear(rgba, bg)
        return rgb, alpha
    rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
    return rgb, None


def inspect_png_chunks(path: Path) -> list[tuple[str, bytes]]:
    """Parse raw PNG chunk types and payloads for privacy/metadata verification."""
    raw = path.read_bytes()
    if len(raw) < len(PNG_SIGNATURE) or raw[: len(PNG_SIGNATURE)] != PNG_SIGNATURE:
        raise ValueError(f"Not a valid PNG file: {path}")
    chunks: list[tuple[str, bytes]] = []
    pos = len(PNG_SIGNATURE)
    while pos + 12 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8].decode("latin-1", errors="replace")
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > len(raw):
            raise ValueError(f"Truncated PNG chunk {ctype!r} in {path}")
        chunks.append((ctype, raw[data_start:data_end]))
        pos = data_end + 4
        if ctype == "IEND":
            break
    if not chunks or chunks[-1][0] != "IEND":
        raise ValueError(f"PNG missing IEND terminator: {path}")
    return chunks


def write_clean_png(path: Path, image: np.ndarray) -> dict[str, Any]:
    """Write a clean uint8 RGB or RGBA PNG and verify zero metadata chunks."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(
            f"write_clean_png expects (H, W, 3|4) uint8, got {image.shape} {image.dtype}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    enc = (
        cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
        if image.shape[2] == 4
        else cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    )
    ok = cv2.imwrite(str(path), enc, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise RuntimeError(f"Failed to write PNG: {path}")
    chunks = inspect_png_chunks(path)
    bad = [ct for ct, _ in chunks if ct in DISALLOWED_PNG_METADATA_CHUNKS]
    if bad:
        raise RuntimeError(f"PNG contained disallowed metadata chunks {bad}: {path}")
    return {
        "path": str(path),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "channels": int(image.shape[2]),
        "sha256": sha256_file(path),
        "size_bytes": int(path.stat().st_size),
    }


def rgb_u8_to_cie_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB (..., 3) to float64 CIE L*a*b* (L* in [0,100], a*,b* in [-128,127])."""
    arr = np.asarray(rgb_u8, dtype=np.uint8)
    orig_shape = arr.shape
    flat = arr.reshape(-1, 1, 3)
    lab_f32 = cv2.cvtColor(flat.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    return lab_f32.reshape(orig_shape).astype(np.float64)


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """Exact CIEDE2000 perceptual color difference ΔE_00 between two CIE L*a*b* vectors."""
    L1, a1, b1 = float(lab1[0]), float(lab1[1]), float(lab1[2])
    L2, a2, b2 = float(lab2[0]), float(lab2[1]), float(lab2[2])

    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar**7
    G = 0.5 * (1.0 - math.sqrt(C_bar7 / (C_bar7 + 25.0**7)))

    a1_p = (1.0 + G) * a1
    a2_p = (1.0 + G) * a2
    C1_p = math.hypot(a1_p, b1)
    C2_p = math.hypot(a2_p, b2)

    def _hp(ap: float, bp: float) -> float:
        if abs(ap) < 1e-12 and abs(bp) < 1e-12:
            return 0.0
        deg = math.degrees(math.atan2(bp, ap))
        return deg + 360.0 if deg < 0.0 else deg

    h1_p = _hp(a1_p, b1)
    h2_p = _hp(a2_p, b2)

    dL_p = L2 - L1
    dC_p = C2_p - C1_p

    if C1_p * C2_p < 1e-12:
        dh_p = 0.0
    else:
        diff = h2_p - h1_p
        if abs(diff) <= 180.0:
            dh_p = diff
        elif diff > 180.0:
            dh_p = diff - 360.0
        else:
            dh_p = diff + 360.0

    dH_p = 2.0 * math.sqrt(max(C1_p * C2_p, 0.0)) * math.sin(math.radians(dh_p * 0.5))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1_p + C2_p)

    if C1_p * C2_p < 1e-12:
        h_bar_p = h1_p + h2_p
    else:
        if abs(h1_p - h2_p) <= 180.0:
            h_bar_p = 0.5 * (h1_p + h2_p)
        elif (h1_p + h2_p) < 360.0:
            h_bar_p = 0.5 * (h1_p + h2_p + 360.0)
        else:
            h_bar_p = 0.5 * (h1_p + h2_p - 360.0)

    T = (
        1.0
        - 0.17 * math.cos(math.radians(h_bar_p - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * h_bar_p))
        + 0.32 * math.cos(math.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * h_bar_p - 63.0))
    )

    d_theta = 30.0 * math.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p**7
    R_C = 2.0 * math.sqrt(C_bar_p7 / (C_bar_p7 + 25.0**7))
    L_term = (L_bar_p - 50.0) ** 2
    S_L = 1.0 + (0.015 * L_term) / math.sqrt(20.0 + L_term)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -math.sin(math.radians(2.0 * d_theta)) * R_C

    term_L = dL_p / S_L
    term_C = dC_p / S_C
    term_H = dH_p / S_H
    val = term_L**2 + term_C**2 + term_H**2 + R_T * term_C * term_H
    return float(math.sqrt(max(val, 0.0)))


def umeyama_procrustes(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    with_scale: bool = True,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Similarity / rigid Procrustes alignment src (N, 3) -> dst (N, 3).

    Returns (rms_residual, isotropic_scale, rotation_3x3, translation_3).
    """
    src_a = np.asarray(src, dtype=np.float64)
    dst_a = np.asarray(dst, dtype=np.float64)
    if src_a.shape != dst_a.shape or src_a.ndim != 2 or src_a.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) point sets, got {src_a.shape} vs {dst_a.shape}")
    n = src_a.shape[0]
    if n < 3:
        raise ValueError(f"Need at least 3 landmarks for 3D Procrustes, got {n}")

    mu_s = src_a.mean(axis=0)
    mu_d = dst_a.mean(axis=0)
    X = src_a - mu_s
    Y = dst_a - mu_d
    cov = (Y.T @ X) / float(n)
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        d[2] = -1.0
    R = U @ np.diag(d) @ Vt
    if with_scale:
        var_s = float(np.sum(X**2) / float(n))
        scale = float(np.sum(S * d) / max(var_s, 1e-12))
    else:
        scale = 1.0
    t = mu_d - scale * (R @ mu_s)
    aligned = scale * (src_a @ R.T) + t
    rms = float(np.sqrt(np.mean(np.sum((aligned - dst_a) ** 2, axis=1))))
    return rms, scale, R, t


@dataclass(frozen=True)
class FaceObservation:
    """Single-image or single-frame facial landmark, pose, and blendshape extraction."""

    image_width: int
    image_height: int
    landmarks_3d: np.ndarray  # (478, 3) float64 in pixel-scaled camera space (x*W, y*H, z*W)
    blendshapes: dict[str, float]
    transform_matrix: np.ndarray | None  # (4, 4) float64 if available
    pitch_deg: float  # +pitch = chin down (manifest convention)
    yaw_deg: float  # +yaw = subject left / camera right (manifest convention)
    roll_deg: float  # +roll = clockwise in image (manifest convention)

    @property
    def landmarks_2d(self) -> np.ndarray:
        return self.landmarks_3d[:, :2]

    @property
    def outer_canthus_span_2d(self) -> float:
        return float(
            np.linalg.norm(
                self.landmarks_2d[LM_LEFT_EYE_OUTER] - self.landmarks_2d[LM_RIGHT_EYE_OUTER]
            )
        )

    @property
    def outer_canthus_span_3d(self) -> float:
        return float(
            np.linalg.norm(
                self.landmarks_3d[LM_LEFT_EYE_OUTER] - self.landmarks_3d[LM_RIGHT_EYE_OUTER]
            )
        )

    @property
    def inner_canthus_span_3d(self) -> float:
        return float(
            np.linalg.norm(
                self.landmarks_3d[LM_LEFT_EYE_INNER] - self.landmarks_3d[LM_RIGHT_EYE_INNER]
            )
        )

    @property
    def ipd_px(self) -> float:
        return float(
            np.linalg.norm(
                self.landmarks_2d[LM_LEFT_IRIS_CENTER] - self.landmarks_2d[LM_RIGHT_IRIS_CENTER]
            )
        )

    @property
    def face_height_px(self) -> float:
        return float(
            np.linalg.norm(self.landmarks_2d[LM_CHIN] - self.landmarks_2d[LM_FOREHEAD_TOP])
        )

    @property
    def face_width_px(self) -> float:
        return float(
            np.linalg.norm(
                self.landmarks_2d[LM_LEFT_CHEEK_OUTER] - self.landmarks_2d[LM_RIGHT_CHEEK_OUTER]
            )
        )

    @property
    def lip_gap_norm(self) -> float:
        span = max(self.outer_canthus_span_2d, 1e-6)
        return float(
            np.linalg.norm(
                self.landmarks_2d[LM_LIP_UPPER_INNER] - self.landmarks_2d[LM_LIP_LOWER_INNER]
            )
            / span
        )

    @property
    def mouth_width_norm(self) -> float:
        span = max(self.outer_canthus_span_2d, 1e-6)
        return float(
            np.linalg.norm(
                self.landmarks_2d[LM_MOUTH_LEFT] - self.landmarks_2d[LM_MOUTH_RIGHT]
            )
            / span
        )

    @property
    def lid_left_norm(self) -> float:
        span = max(self.outer_canthus_span_2d, 1e-6)
        return float(
            np.linalg.norm(
                self.landmarks_2d[LM_LEFT_LID_TOP] - self.landmarks_2d[LM_LEFT_LID_BOT]
            )
            / span
        )

    @property
    def lid_right_norm(self) -> float:
        span = max(self.outer_canthus_span_2d, 1e-6)
        return float(
            np.linalg.norm(
                self.landmarks_2d[LM_RIGHT_LID_TOP] - self.landmarks_2d[LM_RIGHT_LID_BOT]
            )
            / span
        )

    @property
    def lid_mean_norm(self) -> float:
        return 0.5 * (self.lid_left_norm + self.lid_right_norm)

    @property
    def brow_left_norm(self) -> float:
        span = max(self.outer_canthus_span_2d, 1e-6)
        return float(
            np.linalg.norm(
                self.landmarks_2d[LM_LEFT_BROW] - self.landmarks_2d[LM_LEFT_EYE_OUTER]
            )
            / span
        )

    @property
    def brow_right_norm(self) -> float:
        span = max(self.outer_canthus_span_2d, 1e-6)
        return float(
            np.linalg.norm(
                self.landmarks_2d[LM_RIGHT_BROW] - self.landmarks_2d[LM_RIGHT_EYE_OUTER]
            )
            / span
        )

    @property
    def brow_asym_norm(self) -> float:
        return abs(self.brow_left_norm - self.brow_right_norm)

    @property
    def mouth_corner_asym_norm(self) -> float:
        span = max(self.outer_canthus_span_2d, 1e-6)
        # Rotate mouth corners into eye-line horizontal frame so head roll doesn't fake asymmetry
        eye_vec = self.landmarks_2d[LM_RIGHT_EYE_OUTER] - self.landmarks_2d[LM_LEFT_EYE_OUTER]
        angle = math.atan2(float(eye_vec[1]), float(eye_vec[0]))
        c, s = math.cos(-angle), math.sin(-angle)
        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        ml = R @ self.landmarks_2d[LM_MOUTH_LEFT]
        mr = R @ self.landmarks_2d[LM_MOUTH_RIGHT]
        return float(abs(ml[1] - mr[1]) / span)

    @property
    def focal_proxy(self) -> float | None:
        if self.transform_matrix is None:
            return None
        tz = abs(float(self.transform_matrix[2, 3]))
        if tz < 1e-6:
            return None
        # Perspective-compensated focal scale proxy (constant under fixed camera + lens).
        return float((self.outer_canthus_span_3d / float(self.image_width)) * tz)


class FaceAnalyzer(Protocol):
    """Protocol for CPU facial analysis (real MediaPipe or synthetic test double)."""

    def detect(self, rgb_u8: np.ndarray) -> FaceObservation | None: ...


class MediaPipeCPUFaceAnalyzer:
    """Verified, 100% pure-CPU MediaPipe Face Landmarker (0.10.33, XNNPACK + Mesa llvmpipe)."""

    def __init__(
        self,
        model_path: Path = DEFAULT_LANDMARKER_PATH,
        *,
        expected_sha256: str = LANDMARKER_EXPECTED_SHA256,
        verify_sha256: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe Face Landmarker task file not found: {self.model_path}"
            )
        if verify_sha256:
            actual = sha256_file(self.model_path)
            if actual != expected_sha256:
                raise ValueError(
                    f"Landmarker SHA-256 mismatch for {self.model_path}: "
                    f"got {actual}, expected {expected_sha256}"
                )
        self._landmarker: Any = None
        self._mp: Any = None

    def _ensure_open(self) -> None:
        if self._landmarker is not None:
            return
        enforce_pure_cpu_env()
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(self.model_path),
                delegate=BaseOptions.Delegate.CPU,
            ),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
        )
        self._mp = mp
        self._landmarker = vision.FaceLandmarker.create_from_options(opts)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "MediaPipeCPUFaceAnalyzer":
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def detect(self, rgb_u8: np.ndarray) -> FaceObservation | None:
        self._ensure_open()
        if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3 or rgb_u8.dtype != np.uint8:
            raise ValueError(f"Expected (H, W, 3) uint8 RGB, got {rgb_u8.shape} {rgb_u8.dtype}")
        h, w = rgb_u8.shape[:2]
        rgb_c = np.ascontiguousarray(rgb_u8)
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_c)
        result = self._landmarker.detect(mp_img)
        if not result.face_landmarks:
            return None

        lm = result.face_landmarks[0]
        pts = np.array([(v.x * w, v.y * h, v.z * w) for v in lm], dtype=np.float64)
        bs: dict[str, float] = {}
        if result.face_blendshapes:
            for item in result.face_blendshapes[0]:
                bs[str(item.category_name)] = float(item.score)

        mat: np.ndarray | None = None
        pitch_deg = 0.0
        yaw_deg = 0.0
        roll_deg = 0.0
        if result.facial_transformation_matrixes:
            mat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
            # Verified against flex1/grid/neutral/yaw_{-12..+12} & performance_review.py:
            # Rotation.as_euler('xyz') yields [pitch_raw, yaw_pos_cam_right, roll_ccw].
            # In MediaPipe's camera frame (+X right, +Y up, +Z out of screen):
            # - +yaw turns nose toward camera-right (matches manifest subject_left_camera_right)
            # - +pitch_raw tilts chin up -> negate so +pitch = chin_down (manifest convention)
            # - +roll_raw tilts top-of-head left (CCW) -> negate so +roll = clockwise_in_image
            euler_xyz = Rotation.from_matrix(mat[:3, :3]).as_euler("xyz", degrees=True)
            pitch_deg = float(-euler_xyz[0])
            yaw_deg = float(euler_xyz[1])
            roll_deg = float(-euler_xyz[2])
        else:
            # Fallback geometric roll from outer canthi when matrix absent
            eye_vec = pts[LM_RIGHT_EYE_OUTER, :2] - pts[LM_LEFT_EYE_OUTER, :2]
            roll_deg = float(math.degrees(math.atan2(eye_vec[1], eye_vec[0])))

        return FaceObservation(
            image_width=w,
            image_height=h,
            landmarks_3d=pts,
            blendshapes=bs,
            transform_matrix=mat,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
        )
