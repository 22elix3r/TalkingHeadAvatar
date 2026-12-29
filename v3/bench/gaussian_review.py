"""CPU-friendly independent Phase A comparison harness for 3D Gaussian vs LivePortrait heads.

Implements docs/v3/FLEXAVATAR.md §A and docs/v3/GAUSSIAN_DECISION.md §Acceptance sequence:
- Discovers and validates candidates following the shared 25-cell artifact convention:
    v3/artifacts/gaussian/<id>/grid/{neutral,blink,seal,open,round}/yaw_{-12,-06,+00,+06,+12}.png
  (512x512 sRGB straight-alpha RGBA head crops, positive yaw = subject left toward camera right)
  plus run.json metadata and optional turn.mp4 / take.mp4 / turn_anchors.json.
- Emits structured missing-input reports when expected Phase A candidates (liveportrait, uika,
  flex1) or individual cells/metadata are absent or invalid.
- Generates the genuine matching 25-cell LivePortrait baseline under
  v3/artifacts/gaussian/liveportrait using the approved banana01 still and verified weights.
- Checks yaw sign convention, framing vs approved source crop, alpha/mask honesty, and mouth/eye
  expression semantics on valid detected frames without imputing over detection failures.
- Separates 2D apparent motion from calibrated 3D anchor reprojection (measured slip) during
  fixed-expression turns, supporting OpenCV and OpenGL camera conventions.
- Produces labeled grouped contact sheets under <out-dir>/private/ and strictly anonymized blind
  comparison packs under <out-dir>/blind/ with automated PNG-chunk and text privacy auditing.

Never calls landmark or pixel proxies a visual quality pass. Human blind review remains open.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import struct
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# ---------------------------------------------------------------------------
# Shared Phase A artifact convention constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 1
GRID_EXPRESSIONS: tuple[str, ...] = ("neutral", "blink", "seal", "open", "round")
GRID_YAWS_DEG: tuple[int, ...] = (-12, -6, 0, 6, 12)
EXPECTED_IMAGE_SIZE = 512
EXPECTED_CHANNELS = 4
EXPECTED_YAW_CONVENTION = "subject_left_camera_right"
EXPECTED_PHASE_A_CANDIDATES: tuple[str, ...] = ("liveportrait", "uika", "flex1")

LIVEPORTRAIT_GRID_CONTROLS: dict[str, dict[str, float]] = {
    "neutral": {},
    "blink": {"blink_l": 1.0, "blink_r": 1.0},
    "seal": {"seal": 1.0},
    "open": {"jaw": 0.90},
    "round": {"round": 0.95, "jaw": 0.25},
}

DEFAULT_MANIFEST_PATH = Path("v3/character/manifest.json")
DEFAULT_GAUSSIAN_ROOT = Path("v3/artifacts/gaussian")
DEFAULT_LIVEPORTRAIT_OUT = Path("v3/artifacts/gaussian/liveportrait")
DEFAULT_REVIEW_OUT = Path("v3/artifacts/gaussian/review")
DEFAULT_CALIBRATION_CANDIDATES: tuple[Path, ...] = (
    Path("v3/artifacts/r1/rotation_final/calibration.json"),
    Path("v3/.local/r1/banana01/calibration.json"),
)
DEFAULT_LANDMARKER_PATH = Path("v3/.local/r1/portrait-tools/face_landmarker.task")
LANDMARKER_EXPECTED_SHA256 = (
    "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
)

REQUIRED_RUN_JSON_FIELDS: tuple[str, ...] = (
    "backend",
    "revision",
    "character_revision",
    "dimensions",
    "pose_convention",
    "frame_count",
    "limitations",
    "timing_boundaries",
)

RUN_JSON_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "pose_convention": ("pose_convention", "pose convention"),
    "frame_count": ("frame_count", "frame count"),
    "timing_boundaries": ("timing_boundaries", "timing boundaries"),
}

# MediaPipe FaceMesh 478 landmark indices (image-left = subject-right, image-right = subject-left)
LM_LEFT_EYE_OUTER = 33
LM_LEFT_EYE_INNER = 133
LM_LEFT_LID_TOP = 159
LM_LEFT_LID_BOT = 145
LM_LEFT_IRIS = 468

LM_RIGHT_EYE_INNER = 362
LM_RIGHT_EYE_OUTER = 263
LM_RIGHT_LID_TOP = 386
LM_RIGHT_LID_BOT = 374
LM_RIGHT_IRIS = 473

LM_LEFT_BROW = 105
LM_RIGHT_BROW = 334
LM_NOSE_TIP = 1
LM_FOREHEAD = 10
LM_CHIN = 152
LM_MOUTH_LEFT = 61
LM_MOUTH_RIGHT = 291
LM_LIP_UPPER_INNER = 13
LM_LIP_LOWER_INNER = 14
LM_LIP_UPPER_OUTER = 0
LM_LIP_LOWER_OUTER = 17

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

ANCHOR_NAME_TO_LM_INDEX: dict[str, int] = {
    "left_eye_outer": LM_LEFT_EYE_OUTER,
    "left_eye_inner": LM_LEFT_EYE_INNER,
    "right_eye_inner": LM_RIGHT_EYE_INNER,
    "right_eye_outer": LM_RIGHT_EYE_OUTER,
    "nose_tip": LM_NOSE_TIP,
    "mouth_left": LM_MOUTH_LEFT,
    "mouth_right": LM_MOUTH_RIGHT,
    "lip_upper_inner": LM_LIP_UPPER_INNER,
    "lip_lower_inner": LM_LIP_LOWER_INNER,
    "chin": LM_CHIN,
    "forehead": LM_FOREHEAD,
}

DEFAULT_FORBIDDEN_BLIND_TOKENS: tuple[str, ...] = (
    "liveportrait",
    "uika",
    "flex1",
    "flex-1",
    "flex_1",
    "flexavatar",
    "gaussian",
    "cached",
    "stock",
    "fitted",
    "unfitted",
    "pixel3dmm",
    "flame",
    "wan2",
    "lora",
    "nora",
    "banana01",
    "condition_key",
    "unblinded",
    "private",
    "spade",
    "birefnet",
    "vitmatte",
    "fixture",
    "analytic",
    "multiview",
    "multi_view",
    "singleview",
    "single_view",
    "nanobanana",
    "nano_banana",
    "/home/",
    "/users/",
    "v3/artifacts",
    "v3/.local",
)

DISALLOWED_PNG_METADATA_CHUNKS: frozenset[str] = frozenset(
    {"tEXt", "zTXt", "iTXt", "eXIf", "tIME"}
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# Basic utilities: hashing, color conversion, clean PNG I/O, chunk audit
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def grid_cell_relpath(expression: str, yaw_deg: int) -> Path:
    return Path("grid") / expression / f"yaw_{yaw_deg:+03d}.png"


def _srgb_u8_to_linear(img_u8: np.ndarray) -> np.ndarray:
    x = img_u8.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(
        np.float32
    )


def _linear_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin.astype(np.float32), 0.0, 1.0)
    srgb = np.where(
        x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055
    )
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def composite_straight_alpha_linear(rgba: np.ndarray, backdrop_rgb: np.ndarray) -> np.ndarray:
    """Composite straight-alpha RGBA uint8 over an RGB uint8 backdrop in linear light.

    If alpha is uniformly 255 (opaque native RGB), returns the RGB channels bit-exact.
    """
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
    fg_lin = _srgb_u8_to_linear(rgba[:, :, :3])
    bg_lin = _srgb_u8_to_linear(bg)
    comp_lin = fg_lin * alpha + bg_lin * (1.0 - alpha)
    return _linear_to_srgb_u8(comp_lin)


def make_neutral_backdrop(size: int = EXPECTED_IMAGE_SIZE, gray: int = 136) -> np.ndarray:
    return np.full((size, size, 3), int(gray), dtype=np.uint8)


def load_approved_plate_crop(manifest_path: Path, repo_root: Path) -> np.ndarray | None:
    """Load the approved 512x512 room-plate crop for matched backdrop compositing, if present."""
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cpack = manifest["character_pack"]
        assets = cpack["assets"]
        local_root = repo_root / cpack["local_root"]
        plate_path = local_root / assets["clean_backdrop"]["path"]
        if not plate_path.is_file():
            return None
        bgr = cv2.imread(str(plate_path), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        rgb = cv2.cvtColor(cv2.resize(bgr, (1280, 720)), cv2.COLOR_BGR2RGB)
        fc = assets["face_crop_transform"]
        cx, cy = float(fc["center_xy_px"][0]), float(fc["center_xy_px"][1])
        sz = int(round(float(fc["crop_size_px"])))
        x0 = max(0, int(round(cx - sz * 0.5)))
        y0 = max(0, int(round(cy - sz * 0.5)))
        patch = rgb[y0 : min(720, y0 + sz), x0 : min(1280, x0 + sz)]
        return cv2.resize(
            patch, (EXPECTED_IMAGE_SIZE, EXPECTED_IMAGE_SIZE), interpolation=cv2.INTER_AREA
        )
    except Exception:
        return None


def load_approved_source_crop(manifest_path: Path, repo_root: Path) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Load the approved 512x512 neutral source portrait crop if available locally."""
    meta: dict[str, Any] = {"available": False}
    if not manifest_path.is_file():
        meta["reason"] = f"Manifest not found: {manifest_path}"
        return None, meta
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cpack = manifest["character_pack"]
        assets = cpack["assets"]
        local_root = repo_root / cpack["local_root"]
        src_path = local_root / assets["source_portrait"]["path"]
        if not src_path.is_file():
            meta["reason"] = f"Approved source portrait missing: {src_path}"
            return None, meta
        expected_sha = str(assets["source_portrait"].get("sha256", ""))
        actual_sha = sha256_file(src_path)
        if expected_sha and actual_sha != expected_sha:
            meta["reason"] = f"Approved source SHA-256 mismatch: {actual_sha} != {expected_sha}"
            return None, meta
        bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if bgr is None:
            meta["reason"] = f"Failed to decode source portrait: {src_path}"
            return None, meta
        rgb = cv2.cvtColor(cv2.resize(bgr, (1280, 720)), cv2.COLOR_BGR2RGB)
        fc = assets["face_crop_transform"]
        cx, cy = float(fc["center_xy_px"][0]), float(fc["center_xy_px"][1])
        sz = int(round(float(fc["crop_size_px"])))
        x0 = max(0, int(round(cx - sz * 0.5)))
        y0 = max(0, int(round(cy - sz * 0.5)))
        patch = rgb[y0 : min(720, y0 + sz), x0 : min(1280, x0 + sz)]
        crop = cv2.resize(
            patch, (EXPECTED_IMAGE_SIZE, EXPECTED_IMAGE_SIZE), interpolation=cv2.INTER_AREA
        )
        meta.update(
            {
                "available": True,
                "character_revision": str(manifest.get("character_revision", "")),
                "source_sha256": actual_sha,
                "face_height_px_720p": float(fc.get("face_height_px", 0.0)),
                "crop_center_xy_px": [cx, cy],
                "crop_size_px": float(sz),
            }
        )
        return crop, meta
    except Exception as exc:
        meta["reason"] = f"Failed to load approved source crop: {exc}"
        return None, meta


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
    """Write a clean uint8 RGB or straight-alpha RGBA PNG with zero text/metadata chunks."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(
            f"write_clean_png expects (H, W, 3|4) uint8 image, got {image.shape} {image.dtype}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    if image.shape[2] == 4:
        enc = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
    else:
        enc = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), enc, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise RuntimeError(f"Failed to write PNG: {path}")
    chunks = inspect_png_chunks(path)
    bad = [ct for ct, _ in chunks if ct in DISALLOWED_PNG_METADATA_CHUNKS]
    if bad:
        raise RuntimeError(f"Written PNG unexpectedly contained metadata chunks {bad}: {path}")
    return {
        "path": str(path),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "channels": int(image.shape[2]),
        "sha256": sha256_file(path),
        "size_bytes": int(path.stat().st_size),
    }


def read_png_strict_rgba(path: Path) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Read and validate a 512x512 uint8 RGBA PNG without silent resizing or alpha fabrication."""
    info: dict[str, Any] = {"path": str(path), "valid": False, "issues": []}
    if not path.is_file():
        info["issues"].append("file_missing")
        return None, info
    try:
        chunks = inspect_png_chunks(path)
        info["chunk_types"] = [ct for ct, _ in chunks]
    except Exception as exc:
        info["issues"].append(f"invalid_png_structure: {exc}")
        return None, info

    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        info["issues"].append("decode_failed")
        return None, info

    if raw.dtype != np.uint8:
        info["issues"].append(f"expected_uint8_got_{raw.dtype}")
    if raw.ndim != 3:
        info["issues"].append(f"expected_3d_rgba_got_shape_{tuple(raw.shape)}")
        return None, info

    h, w, c = raw.shape
    info["dimensions"] = [int(w), int(h)]
    info["channels"] = int(c)
    info["square"] = bool(h == w)
    if h != EXPECTED_IMAGE_SIZE or w != EXPECTED_IMAGE_SIZE:
        info["issues"].append(
            f"expected_{EXPECTED_IMAGE_SIZE}x{EXPECTED_IMAGE_SIZE}_got_{w}x{h}"
        )
    if c != EXPECTED_CHANNELS:
        info["issues"].append(f"expected_4_channel_rgba_got_{c}_channels")

    if info["issues"]:
        return None, info

    rgba = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)
    alpha = rgba[:, :, 3]
    alpha_min = int(alpha.min())
    alpha_max = int(alpha.max())
    alpha_mean = float(alpha.mean())
    fg_frac = float(np.mean(alpha > 12))
    semi_frac = float(np.mean((alpha > 12) & (alpha < 243)))

    if alpha_max == 0:
        info["issues"].append("empty_all_zero_alpha")
        return None, info

    # Heuristic check for accidentally premultiplied alpha exported as straight alpha.
    premult_warning = False
    semi_mask = (alpha >= 20) & (alpha <= 220)
    if int(semi_mask.sum()) >= 100:
        semi_rgb_max = rgba[:, :, :3][semi_mask].max(axis=1).astype(np.int16)
        semi_a = alpha[semi_mask].astype(np.int16)
        bright_fg = (alpha >= 245) & (rgba[:, :, :3].max(axis=2) >= 180)
        if int(bright_fg.sum()) >= 500 and float(np.mean(semi_rgb_max <= semi_a + 2)) > 0.995:
            premult_warning = True

    info["valid"] = True
    info["sha256"] = sha256_file(path)
    info["alpha_stats"] = {
        "min": alpha_min,
        "max": alpha_max,
        "mean": round(alpha_mean, 2),
        "foreground_fraction": round(fg_frac, 4),
        "semitransparent_fraction": round(semi_frac, 4),
        "is_opaque_full_crop": bool(alpha_min == 255),
        "possible_premultiplied_alpha_warning": premult_warning,
    }
    return rgba, info


# ---------------------------------------------------------------------------
# Camera geometry & calibrated 3D anchor reprojection (measured slip)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = EXPECTED_IMAGE_SIZE
    height: int = EXPECTED_IMAGE_SIZE
    convention: str = "opencv"  # "opencv" (+X right, +Y down, +Z forward) or "opengl" (+X right, +Y up, -Z forward)

    def __post_init__(self) -> None:
        if self.convention not in ("opencv", "opengl"):
            raise ValueError(
                f"Unsupported camera convention {self.convention!r}; expected 'opencv' or 'opengl'."
            )
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError(f"Focal lengths must be positive, got fx={self.fx}, fy={self.fy}")

    def matrix(self) -> np.ndarray:
        return np.array(
            [
                [float(self.fx), 0.0, float(self.cx)],
                [0.0, float(self.fy), float(self.cy)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CameraIntrinsics":
        conv = str(data.get("convention", "opencv")).lower()
        w = int(data.get("width", EXPECTED_IMAGE_SIZE))
        h = int(data.get("height", EXPECTED_IMAGE_SIZE))
        if "K" in data:
            k = np.asarray(data["K"], dtype=np.float64)
            if k.shape != (3, 3):
                raise ValueError(f"Camera K must be 3x3, got {k.shape}")
            return cls(
                fx=float(k[0, 0]),
                fy=float(k[1, 1]),
                cx=float(k[0, 2]),
                cy=float(k[1, 2]),
                width=w,
                height=h,
                convention=conv,
            )
        return cls(
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            width=w,
            height=h,
            convention=conv,
        )


def convert_camera_points_to_opencv(pts_cam: np.ndarray, convention: str) -> np.ndarray:
    """Convert camera-space 3D points into OpenCV (+X right, +Y down, +Z forward)."""
    pts = np.asarray(pts_cam, dtype=np.float64)
    if convention == "opencv":
        return pts.copy()
    if convention == "opengl":
        out = pts.copy()
        out[..., 1] *= -1.0
        out[..., 2] *= -1.0
        return out
    raise ValueError(f"Unsupported camera convention: {convention!r}")


def compose_head_to_camera(
    r_head_to_world: np.ndarray,
    t_head_to_world: np.ndarray,
    r_world_to_cam: np.ndarray,
    t_world_to_cam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose rigid head-to-world and world-to-camera transforms into head-to-camera."""
    rhw = np.asarray(r_head_to_world, dtype=np.float64).reshape(3, 3)
    thw = np.asarray(t_head_to_world, dtype=np.float64).reshape(3)
    rwc = np.asarray(r_world_to_cam, dtype=np.float64).reshape(3, 3)
    twc = np.asarray(t_world_to_cam, dtype=np.float64).reshape(3)
    r_h2c = rwc @ rhw
    t_h2c = rwc @ thw + twc
    return r_h2c, t_h2c


def project_points_3d(
    points_head: np.ndarray,
    r_head_to_cam: np.ndarray,
    t_head_to_cam: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> tuple[np.ndarray, np.ndarray]:
    """Project canonical 3D head-space points (N, 3) to pixel coordinates (N, 2) and OpenCV depths."""
    pts = np.asarray(points_head, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected points_head shape (N, 3), got {pts.shape}")
    r = np.asarray(r_head_to_cam, dtype=np.float64).reshape(3, 3)
    t = np.asarray(t_head_to_cam, dtype=np.float64).reshape(3)
    pts_cam = (pts @ r.T) + t[None, :]
    pts_cv = convert_camera_points_to_opencv(pts_cam, intrinsics.convention)
    z = pts_cv[:, 2]
    if np.any(z <= 1e-6):
        raise ValueError(f"Cannot project points at or behind camera plane (min z={z.min():.6f})")
    u = intrinsics.fx * (pts_cv[:, 0] / z) + intrinsics.cx
    v = intrinsics.fy * (pts_cv[:, 1] / z) + intrinsics.cy
    return np.stack([u, v], axis=-1), z


def backproject_pixel_to_head(
    uv: np.ndarray,
    z_opencv: np.ndarray,
    r_head_to_cam: np.ndarray,
    t_head_to_cam: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Back-project 2D pixel coordinates (N, 2) at known OpenCV depths (N,) into head space (N, 3)."""
    uv_arr = np.asarray(uv, dtype=np.float64)
    z_arr = np.asarray(z_opencv, dtype=np.float64).reshape(-1)
    if uv_arr.ndim != 2 or uv_arr.shape[1] != 2 or len(uv_arr) != len(z_arr):
        raise ValueError("uv must have shape (N, 2) matching z_opencv length N")
    if np.any(z_arr <= 1e-6):
        raise ValueError(f"Depth z_opencv must be positive, got min={z_arr.min():.6f}")
    x_cv = (uv_arr[:, 0] - intrinsics.cx) * z_arr / intrinsics.fx
    y_cv = (uv_arr[:, 1] - intrinsics.cy) * z_arr / intrinsics.fy
    pts_cv = np.stack([x_cv, y_cv, z_arr], axis=-1)
    # Converting OpenCV <-> OpenGL is an involution (diag(1, -1, -1)).
    pts_cam = convert_camera_points_to_opencv(pts_cv, intrinsics.convention)
    r = np.asarray(r_head_to_cam, dtype=np.float64).reshape(3, 3)
    t = np.asarray(t_head_to_cam, dtype=np.float64).reshape(3)
    return (pts_cam - t[None, :]) @ r


def _extract_frame_rigid_transform(frame_spec: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Parse rigid head-to-camera transform from either direct or composed world/camera fields."""
    if "R_head_to_cam" in frame_spec and "t_head_to_cam" in frame_spec:
        r = np.asarray(frame_spec["R_head_to_cam"], dtype=np.float64).reshape(3, 3)
        t = np.asarray(frame_spec["t_head_to_cam"], dtype=np.float64).reshape(3)
        return r, t
    if (
        "R_world_to_cam" in frame_spec
        and "t_world_to_cam" in frame_spec
        and "R_head_to_world" in frame_spec
        and "t_head_to_world" in frame_spec
    ):
        return compose_head_to_camera(
            frame_spec["R_head_to_world"],
            frame_spec["t_head_to_world"],
            frame_spec["R_world_to_cam"],
            frame_spec["t_world_to_cam"],
        )
    raise ValueError(
        "Frame ground-truth entry must supply either (R_head_to_cam, t_head_to_cam) "
        "or (R_head_to_world, t_head_to_world, R_world_to_cam, t_world_to_cam)."
    )


def compute_calibrated_anchor_reprojection(
    observed_by_frame: Mapping[int, Mapping[str, Sequence[float]]],
    eye_span_by_frame: Mapping[int, float],
    ground_truth: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute calibrated 3D anchor reprojection and frontal-anchored measured slip.

    Pure perspective foreshortening and parallax during a rigid fixed-expression turn yield
    0.000 px frontal-calibrated measured slip. Non-rigid lip sliding or wrong rotation/camera
    conventions show up directly in `measured_slip_px`.
    """
    intrinsics = CameraIntrinsics.from_dict(ground_truth["intrinsics"])
    anchors_raw: Mapping[str, Sequence[float]] = ground_truth["anchors_3d_head"]
    frames_raw: Sequence[Mapping[str, Any]] = ground_truth["frames"]
    if not anchors_raw or not frames_raw:
        return {
            "available": False,
            "reason": "Calibrated ground truth missing anchors_3d_head or frames.",
        }

    gt_by_frame: dict[int, Mapping[str, Any]] = {}
    for idx, entry in enumerate(frames_raw):
        fid = int(entry.get("frame_id", idx))
        gt_by_frame[fid] = entry

    common_frames = sorted(set(observed_by_frame.keys()) & set(gt_by_frame.keys()))
    if len(common_frames) < 2:
        return {
            "available": False,
            "reason": (
                f"Need at least 2 valid detected frames matching calibrated ground truth, "
                f"found {len(common_frames)}."
            ),
        }

    # Choose reference frontal frame (explicitly requested or smallest |yaw_deg| or first valid)
    req_ref = ground_truth.get("reference_frame_id")
    if req_ref is not None and int(req_ref) in common_frames:
        ref_fid = int(req_ref)
    else:
        ref_fid = min(
            common_frames,
            key=lambda fid: abs(float(gt_by_frame[fid].get("yaw_deg", 0.0))),
        )

    anchor_names = sorted(
        name
        for name in anchors_raw.keys()
        if name in observed_by_frame[ref_fid]
    )
    if not anchor_names:
        return {
            "available": False,
            "reason": "No overlap between ground-truth anchor names and observed landmarks.",
        }

    anchors_3d = np.array([anchors_raw[n] for n in anchor_names], dtype=np.float64)
    r_ref, t_ref = _extract_frame_rigid_transform(gt_by_frame[ref_fid])
    _, z_ref = project_points_3d(anchors_3d, r_ref, t_ref, intrinsics)
    obs_ref_uv = np.array([observed_by_frame[ref_fid][n] for n in anchor_names], dtype=np.float64)
    # Back-project frontal observed landmarks onto known frontal anchor depths -> removes
    # constant mesh-vertex vs landmark-detector definition offset while preserving exact 3D rigid motion.
    calibrated_head_3d = backproject_pixel_to_head(obs_ref_uv, z_ref, r_ref, t_ref, intrinsics)

    per_anchor_slip_px: dict[str, list[float]] = {n: [] for n in anchor_names}
    per_anchor_slip_pct: dict[str, list[float]] = {n: [] for n in anchor_names}
    per_anchor_raw_px: dict[str, list[float]] = {n: [] for n in anchor_names}
    per_anchor_head_3d: dict[str, list[float]] = {n: [] for n in anchor_names}
    projection_errors: list[dict[str, Any]] = []

    evaluated_frames = 0
    for fid in common_frames:
        obs_f = observed_by_frame[fid]
        if not all(n in obs_f for n in anchor_names):
            continue
        try:
            r_f, t_f = _extract_frame_rigid_transform(gt_by_frame[fid])
            proj_nom_uv, _ = project_points_3d(anchors_3d, r_f, t_f, intrinsics)
            proj_cal_uv, z_cal = project_points_3d(calibrated_head_3d, r_f, t_f, intrinsics)
        except ValueError as exc:
            projection_errors.append({"frame_id": fid, "error": str(exc)})
            continue

        obs_uv = np.array([obs_f[n] for n in anchor_names], dtype=np.float64)
        obs_head_3d = backproject_pixel_to_head(obs_uv, z_cal, r_f, t_f, intrinsics)
        span = max(float(eye_span_by_frame.get(fid, 1.0)), 1e-6)

        slip_px = np.linalg.norm(obs_uv - proj_cal_uv, axis=1)
        raw_px = np.linalg.norm(obs_uv - proj_nom_uv, axis=1)
        head_err = np.linalg.norm(obs_head_3d - calibrated_head_3d, axis=1)

        for i, name in enumerate(anchor_names):
            per_anchor_slip_px[name].append(float(slip_px[i]))
            per_anchor_slip_pct[name].append(float(100.0 * slip_px[i] / span))
            per_anchor_raw_px[name].append(float(raw_px[i]))
            per_anchor_head_3d[name].append(float(head_err[i]))
        evaluated_frames += 1

    if evaluated_frames < 2:
        return {
            "available": False,
            "reason": "Too few valid projected frames for calibrated anchor reprojection.",
            "projection_errors": projection_errors,
        }

    def _stats(vals: Sequence[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    per_anchor_summary = {
        name: {
            "measured_slip_px": _stats(per_anchor_slip_px[name]),
            "measured_slip_pct_eye_span": _stats(per_anchor_slip_pct[name]),
            "raw_reprojection_px": _stats(per_anchor_raw_px[name]),
            "head_space_3d_residual": _stats(per_anchor_head_3d[name]),
        }
        for name in anchor_names
    }

    lip_names = [n for n in ("mouth_left", "mouth_right") if n in per_anchor_slip_px]
    oral_names = [
        n
        for n in ("mouth_left", "mouth_right", "lip_upper_inner", "lip_lower_inner", "chin")
        if n in per_anchor_slip_px
    ]
    lip_slip_all = [v for n in lip_names for v in per_anchor_slip_px[n]]
    lip_slip_pct_all = [v for n in lip_names for v in per_anchor_slip_pct[n]]
    oral_slip_all = [v for n in oral_names for v in per_anchor_slip_px[n]]
    all_slip = [v for n in anchor_names for v in per_anchor_slip_px[n]]

    return {
        "available": True,
        "camera_convention": intrinsics.convention,
        "reference_frame_id": ref_fid,
        "evaluated_frames": evaluated_frames,
        "projection_errors": projection_errors,
        "anchors": anchor_names,
        "per_anchor": per_anchor_summary,
        "aggregate": {
            "lip_corners_measured_slip_px": _stats(lip_slip_all) if lip_slip_all else None,
            "lip_corners_measured_slip_pct_eye_span": (
                _stats(lip_slip_pct_all) if lip_slip_pct_all else None
            ),
            "oral_and_chin_measured_slip_px": _stats(oral_slip_all) if oral_slip_all else None,
            "all_anchors_measured_slip_px": _stats(all_slip),
        },
        "interpretation_boundary": (
            "Measured slip removes perspective foreshortening and parallax using the supplied "
            "calibrated camera intrinsics and rigid head poses; residual error reflects true "
            "non-rigid deformation plus landmark localization noise. It does not substitute for "
            "human visual inspection of lips, teeth, or identity."
        ),
    }


# ---------------------------------------------------------------------------
# Pluggable CPU-friendly face analyzer (MediaPipe FaceLandmarker CPU backend)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FaceDetectionResult:
    detected: bool
    num_faces: int
    failure_reason: str | None = None
    landmarks_px: np.ndarray | None = None  # (468|478, 2) float64 in image pixels
    # V3 pose convention: yaw+ = subject left toward camera right, pitch+ = chin down, roll+ = CW in image
    pose_euler_deg: tuple[float, float, float] | None = None  # (yaw, pitch, roll)
    blendshapes: dict[str, float] | None = None


class FaceAnalyzer(Protocol):
    backend_name: str

    def analyze_rgb(self, rgb_512: np.ndarray) -> FaceDetectionResult: ...


def _configure_cpu_software_egl() -> None:
    """Prefer Mesa llvmpipe EGL so MediaPipe stays strictly off the NVIDIA GPU on Linux."""
    mesa_vendor = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    if mesa_vendor.is_file() and "__EGL_VENDOR_LIBRARY_FILENAMES" not in os.environ:
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(mesa_vendor)
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")


def mediapipe_matrix_to_v3_euler(mat_3x3: np.ndarray) -> tuple[float, float, float]:
    """Convert MediaPipe facial_transformation_matrixes[:3,:3] to V3 (yaw, pitch, roll) deg.

    Empirically verified on v3/artifacts/r1/rotation_final:
      - V3 yaw_positive   (subject left toward camera right) = +euler_xyz[1]
      - V3 pitch_positive (chin down)                        = +euler_xyz[0]
      - V3 roll_positive  (clockwise in image)               = -euler_xyz[2]
    """
    m = np.asarray(mat_3x3, dtype=np.float64).reshape(3, 3)
    pitch_mp, yaw_mp, roll_mp = Rotation.from_matrix(m).as_euler("xyz", degrees=True)
    return float(yaw_mp), float(pitch_mp), float(-roll_mp)


class MediaPipeFaceAnalyzer:
    """Strictly offline CPU MediaPipe FaceLandmarker wrapper with pinned SHA-256 verification."""

    backend_name = "mediapipe_face_landmarker_cpu"

    def __init__(
        self,
        model_path: Path = DEFAULT_LANDMARKER_PATH,
        *,
        expected_sha256: str = LANDMARKER_EXPECTED_SHA256,
        force_software_egl: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Pinned MediaPipe face_landmarker.task missing: {self.model_path}")
        actual_sha = sha256_file(self.model_path)
        if expected_sha256 and actual_sha != expected_sha256:
            raise ValueError(
                f"MediaPipe face_landmarker.task SHA-256 mismatch: {actual_sha} != {expected_sha256}"
            )
        self.model_sha256 = actual_sha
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
        if getattr(self, "_detector", None) is not None:
            self._detector.close()
            self._detector = None

    def __enter__(self) -> "MediaPipeFaceAnalyzer":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def analyze_rgb(self, rgb_512: np.ndarray) -> FaceDetectionResult:
        if rgb_512 is None or rgb_512.ndim != 3 or rgb_512.shape[2] != 3:
            return FaceDetectionResult(
                detected=False, num_faces=0, failure_reason="empty_or_invalid_image"
            )
        rgb = np.ascontiguousarray(rgb_512, dtype=np.uint8)
        h, w = rgb.shape[:2]
        try:
            res = self._detector.detect(
                self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            )
        except Exception as exc:
            return FaceDetectionResult(
                detected=False, num_faces=0, failure_reason=f"detector_error: {exc}"
            )
        n_faces = len(res.face_landmarks)
        if n_faces == 0:
            return FaceDetectionResult(
                detected=False, num_faces=0, failure_reason="no_face_detected"
            )
        if n_faces > 1:
            return FaceDetectionResult(
                detected=False, num_faces=n_faces, failure_reason="multiple_faces_detected"
            )

        pts = np.array(
            [(lm.x * w, lm.y * h) for lm in res.face_landmarks[0]],
            dtype=np.float64,
        )
        pose: tuple[float, float, float] | None = None
        if res.facial_transformation_matrixes:
            pose = mediapipe_matrix_to_v3_euler(res.facial_transformation_matrixes[0][:3, :3])
        blend: dict[str, float] | None = None
        if res.face_blendshapes:
            blend = {b.category_name: float(b.score) for b in res.face_blendshapes[0]}
        return FaceDetectionResult(
            detected=True,
            num_faces=1,
            failure_reason=None,
            landmarks_px=pts,
            pose_euler_deg=pose,
            blendshapes=blend,
        )


# ---------------------------------------------------------------------------
# Meaningful mouth, eye, framing, and pose measurements on valid frames
# ---------------------------------------------------------------------------


def _dist(pts: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(pts[a] - pts[b]))


def _polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def measure_face_landmarks(
    detection: FaceDetectionResult,
    rgb_512: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute geometric framing, pose, mouth, and eye measurements on a valid detected frame."""
    if not detection.detected or detection.landmarks_px is None:
        return {
            "detected": False,
            "num_faces": detection.num_faces,
            "failure_reason": detection.failure_reason or "no_face_detected",
        }
    pts = np.asarray(detection.landmarks_px, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 468:
        return {
            "detected": False,
            "num_faces": detection.num_faces,
            "failure_reason": f"unexpected_landmark_shape_{pts.shape}",
        }

    eye_span = _dist(pts, LM_LEFT_EYE_OUTER, LM_RIGHT_EYE_OUTER)
    if eye_span < 1e-3:
        return {
            "detected": False,
            "num_faces": detection.num_faces,
            "failure_reason": "degenerate_eye_span",
        }

    eye_mid = 0.5 * (pts[LM_LEFT_EYE_OUTER] + pts[LM_RIGHT_EYE_OUTER])
    face_height = _dist(pts, LM_FOREHEAD, LM_CHIN)
    nose_dx = float((pts[LM_NOSE_TIP, 0] - eye_mid[0]) / eye_span)

    # Mouth measurements
    inner_lip_gap_px = _dist(pts, LM_LIP_UPPER_INNER, LM_LIP_LOWER_INNER)
    mouth_width_px = _dist(pts, LM_MOUTH_LEFT, LM_MOUTH_RIGHT)
    outer_mouth_h_px = _dist(pts, LM_LIP_UPPER_OUTER, LM_LIP_LOWER_OUTER)
    inner_lip_gap_norm = inner_lip_gap_px / eye_span
    mouth_width_norm = mouth_width_px / eye_span
    outer_mouth_h_norm = outer_mouth_h_px / eye_span
    mouth_aspect_ratio = outer_mouth_h_px / max(mouth_width_px, 1e-6)

    inner_ring = pts[list(LM_INNER_MOUTH_RING)]
    inner_mouth_area_px2 = _polygon_area(inner_ring)
    inner_mouth_area_norm = inner_mouth_area_px2 / (eye_span * eye_span)

    # Coarse teeth/cavity luminance proxy inside inner lip polygon (STRICTLY proxy only!)
    teeth_proxy: dict[str, Any] | None = None
    if rgb_512 is not None and inner_lip_gap_norm >= 0.03 and inner_mouth_area_px2 >= 16.0:
        h, w = rgb_512.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [np.rint(inner_ring).astype(np.int32)], 255)
        ys, xs = np.where(mask > 0)
        if len(ys) >= 16:
            lum = (
                0.2126 * rgb_512[ys, xs, 0].astype(np.float32)
                + 0.7152 * rgb_512[ys, xs, 1].astype(np.float32)
                + 0.0722 * rgb_512[ys, xs, 2].astype(np.float32)
            )
            y_mid = float(np.median(ys))
            upper_sel = ys <= y_mid
            upper_lum = lum[upper_sel] if int(upper_sel.sum()) >= 6 else lum
            teeth_proxy = {
                "inner_mouth_pixels": int(len(ys)),
                "upper_half_bright_fraction_gt145": round(float(np.mean(upper_lum > 145.0)), 4),
                "cavity_luminance_p90": round(float(np.percentile(lum, 90)), 2),
                "cavity_luminance_p10": round(float(np.percentile(lum, 10)), 2),
                "proxy_only_not_quality_pass": True,
            }

    # Eye, lid, brow, and iris measurements
    left_lid_px = _dist(pts, LM_LEFT_LID_TOP, LM_LEFT_LID_BOT)
    right_lid_px = _dist(pts, LM_RIGHT_LID_TOP, LM_RIGHT_LID_BOT)
    left_eye_w_px = max(_dist(pts, LM_LEFT_EYE_OUTER, LM_LEFT_EYE_INNER), 1e-6)
    right_eye_w_px = max(_dist(pts, LM_RIGHT_EYE_INNER, LM_RIGHT_EYE_OUTER), 1e-6)
    left_lid_norm = left_lid_px / eye_span
    right_lid_norm = right_lid_px / eye_span
    mean_lid_norm = 0.5 * (left_lid_norm + right_lid_norm)
    left_ear = left_lid_px / left_eye_w_px
    right_ear = right_lid_px / right_eye_w_px
    mean_ear = 0.5 * (left_ear + right_ear)
    eye_lid_asymmetry = abs(left_lid_norm - right_lid_norm) / max(mean_lid_norm, 1e-6)
    brow_eye_norm = 0.5 * (
        _dist(pts, LM_LEFT_BROW, LM_LEFT_EYE_OUTER)
        + _dist(pts, LM_RIGHT_BROW, LM_RIGHT_EYE_OUTER)
    ) / eye_span

    iris_metrics: dict[str, float] | None = None
    if len(pts) >= 478:
        l_dx = max(pts[LM_LEFT_EYE_INNER, 0] - pts[LM_LEFT_EYE_OUTER, 0], 1e-6)
        r_dx = max(pts[LM_RIGHT_EYE_OUTER, 0] - pts[LM_RIGHT_EYE_INNER, 0], 1e-6)
        l_cx = float((pts[LM_LEFT_IRIS, 0] - pts[LM_LEFT_EYE_OUTER, 0]) / l_dx)
        r_cx = float((pts[LM_RIGHT_IRIS, 0] - pts[LM_RIGHT_EYE_INNER, 0]) / r_dx)
        l_ey_mid = 0.5 * (pts[LM_LEFT_EYE_OUTER, 1] + pts[LM_LEFT_EYE_INNER, 1])
        r_ey_mid = 0.5 * (pts[LM_RIGHT_EYE_INNER, 1] + pts[LM_RIGHT_EYE_OUTER, 1])
        l_cy = float((pts[LM_LEFT_IRIS, 1] - l_ey_mid) / left_eye_w_px)
        r_cy = float((pts[LM_RIGHT_IRIS, 1] - r_ey_mid) / right_eye_w_px)
        iris_metrics = {
            "left_x_socket_ratio": round(l_cx, 4),
            "right_x_socket_ratio": round(r_cx, 4),
            "left_y_socket_ratio": round(l_cy, 4),
            "right_y_socket_ratio": round(r_cy, 4),
        }

    # Border clipping check in 512x512 coordinates
    margin_px = 6.0
    xs_all, ys_all = pts[:, 0], pts[:, 1]
    clipped_border = bool(
        xs_all.min() < margin_px
        or xs_all.max() > (EXPECTED_IMAGE_SIZE - margin_px)
        or ys_all.min() < margin_px
        or ys_all.max() > (EXPECTED_IMAGE_SIZE - margin_px)
    )

    yaw_deg = float(detection.pose_euler_deg[0]) if detection.pose_euler_deg is not None else None
    pitch_deg = float(detection.pose_euler_deg[1]) if detection.pose_euler_deg is not None else None
    roll_deg = float(detection.pose_euler_deg[2]) if detection.pose_euler_deg is not None else None

    anchors_2d = {
        name: [round(float(pts[idx, 0]), 3), round(float(pts[idx, 1]), 3)]
        for name, idx in ANCHOR_NAME_TO_LM_INDEX.items()
    }

    return {
        "detected": True,
        "num_faces": 1,
        "failure_reason": None,
        "framing": {
            "eye_span_px": round(eye_span, 2),
            "eye_midpoint_px": [round(float(eye_mid[0]), 2), round(float(eye_mid[1]), 2)],
            "eye_midpoint_norm": [
                round(float(eye_mid[0] / EXPECTED_IMAGE_SIZE), 4),
                round(float(eye_mid[1] / EXPECTED_IMAGE_SIZE), 4),
            ],
            "landmark_face_height_px": round(face_height, 2),
            "landmarks_clipped_near_border": clipped_border,
        },
        "pose": {
            "mp_yaw_deg": round(yaw_deg, 3) if yaw_deg is not None else None,
            "mp_pitch_deg": round(pitch_deg, 3) if pitch_deg is not None else None,
            "mp_roll_deg": round(roll_deg, 3) if roll_deg is not None else None,
            "nose_dx_norm": round(nose_dx, 4),
        },
        "mouth": {
            "inner_lip_gap_px": round(inner_lip_gap_px, 2),
            "inner_lip_gap_norm": round(inner_lip_gap_norm, 4),
            "mouth_width_px": round(mouth_width_px, 2),
            "mouth_width_norm": round(mouth_width_norm, 4),
            "outer_mouth_height_px": round(outer_mouth_h_px, 2),
            "outer_mouth_height_norm": round(outer_mouth_h_norm, 4),
            "mouth_aspect_ratio": round(mouth_aspect_ratio, 4),
            "inner_mouth_area_norm": round(inner_mouth_area_norm, 5),
            "teeth_cavity_luminance_proxy": teeth_proxy,
        },
        "eyes": {
            "left_lid_norm": round(left_lid_norm, 4),
            "right_lid_norm": round(right_lid_norm, 4),
            "mean_lid_norm": round(mean_lid_norm, 4),
            "left_ear": round(left_ear, 4),
            "right_ear": round(right_ear, 4),
            "mean_ear": round(mean_ear, 4),
            "lid_asymmetry": round(eye_lid_asymmetry, 4),
            "brow_eye_norm": round(brow_eye_norm, 4),
            "iris": iris_metrics,
        },
        "anchors_2d_px": anchors_2d,
    }


# ---------------------------------------------------------------------------
# Yaw convention, framing, and expression semantics evaluation
# ---------------------------------------------------------------------------


def _linear_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(xc, y - y.mean()) / denom)


def evaluate_yaw_convention(row_cells: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """Verify real yaw sign, gain, monotonicity, and pitch/roll cross-coupling along a 5-yaw row."""
    valid_yaws = sorted(
        y for y, m in row_cells.items() if m.get("detected") and m["pose"]["mp_yaw_deg"] is not None
    )
    if len(valid_yaws) < 3:
        return {
            "status": "insufficient_valid_cells",
            "valid_yaw_count": len(valid_yaws),
            "yaw_sign_matches_convention": False,
            "yaw_sign_inverted": False,
        }

    cmd = [float(y) for y in valid_yaws]
    mp_yaws = [float(row_cells[y]["pose"]["mp_yaw_deg"]) for y in valid_yaws]
    nose_dxs = [float(row_cells[y]["pose"]["nose_dx_norm"]) for y in valid_yaws]
    mp_pitches = [float(row_cells[y]["pose"]["mp_pitch_deg"]) for y in valid_yaws]
    mp_rolls = [float(row_cells[y]["pose"]["mp_roll_deg"]) for y in valid_yaws]

    yaw_slope = _linear_slope(cmd, mp_yaws)
    nose_slope = _linear_slope(cmd, nose_dxs)
    end_delta_yaw = mp_yaws[-1] - mp_yaws[0]
    end_delta_nose = nose_dxs[-1] - nose_dxs[0]
    cmd_span = cmd[-1] - cmd[0]

    # Allow tiny landmark-detector noise (0.75 deg / 0.008 nose_dx) between adjacent 6-deg steps.
    yaw_diffs = np.diff(mp_yaws)
    nose_diffs = np.diff(nose_dxs)
    monotonic_pos = bool(np.all(yaw_diffs >= -0.75) and np.all(nose_diffs >= -0.008))
    monotonic_neg = bool(np.all(yaw_diffs <= 0.75) and np.all(nose_diffs <= 0.008))

    min_span_deg = max(3.5, 0.20 * cmd_span)
    min_nose_span = max(0.035, 0.002 * cmd_span)

    if (end_delta_yaw >= min_span_deg and end_delta_nose <= -min_nose_span) or (
        end_delta_yaw <= -min_span_deg and end_delta_nose >= min_nose_span
    ):
        status = "pose_landmark_sign_conflict"
        matches = False
        inverted = False
    elif end_delta_yaw <= -min_span_deg or (yaw_slope < -0.15 and end_delta_nose <= -min_nose_span):
        status = "inverted"
        matches = False
        inverted = True
    elif abs(end_delta_yaw) < min_span_deg or abs(end_delta_nose) < min_nose_span:
        status = "insufficient_span"
        matches = False
        inverted = False
    elif not monotonic_pos:
        status = "non_monotonic"
        matches = False
        inverted = bool(monotonic_neg and end_delta_yaw < 0)
    else:
        status = "ok"
        matches = True
        inverted = False

    pitch_zero = float(row_cells[0]["pose"]["mp_pitch_deg"]) if 0 in valid_yaws else float(np.median(mp_pitches))
    roll_zero = float(row_cells[0]["pose"]["mp_roll_deg"]) if 0 in valid_yaws else float(np.median(mp_rolls))

    return {
        "status": status,
        "expected_convention": EXPECTED_YAW_CONVENTION,
        "valid_yaw_count": len(valid_yaws),
        "commanded_yaws_deg": valid_yaws,
        "measured_mp_yaws_deg": [round(v, 3) for v in mp_yaws],
        "measured_nose_dx_norm": [round(v, 4) for v in nose_dxs],
        "yaw_gain_slope": round(yaw_slope, 4),
        "nose_dx_slope_per_deg": round(nose_slope, 5),
        "realized_yaw_span_deg": round(end_delta_yaw, 3),
        "commanded_yaw_span_deg": round(cmd_span, 3),
        "realized_nose_dx_span": round(end_delta_nose, 4),
        "monotonic_increasing": monotonic_pos,
        "yaw_sign_matches_convention": matches,
        "yaw_sign_inverted": inverted,
        "max_pitch_coupling_deg": round(float(max(abs(p - pitch_zero) for p in mp_pitches)), 3),
        "max_roll_coupling_deg": round(float(max(abs(r - roll_zero) for r in mp_rolls)), 3),
        "caveat": (
            "MediaPipe facial_transformation_matrixes angles are monocular estimates that differ "
            "from commanded pose; use slope, sign, and nose_dx together rather than exact degrees."
        ),
    }


def evaluate_framing(
    grid_metrics: Mapping[str, Mapping[int, Mapping[str, Any]]],
    reference_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate face scale, centering, cross-expression framing stability, and border clipping."""
    neutral_0 = grid_metrics.get("neutral", {}).get(0, {})
    if not neutral_0.get("detected"):
        return {
            "status": "missing_neutral_frontal_detection",
            "neutral_frontal_detected": False,
        }

    f0 = neutral_0["framing"]
    eye_span_0 = float(f0["eye_span_px"])
    face_h_0 = float(f0["landmark_face_height_px"])
    mid_0 = np.asarray(f0["eye_midpoint_px"], dtype=np.float64)

    # Cross-expression framing consistency at yaw=0
    mids_at_0 = []
    spans_at_0 = []
    clipped_cells: list[str] = []
    for expr in GRID_EXPRESSIONS:
        for yaw in GRID_YAWS_DEG:
            m = grid_metrics.get(expr, {}).get(yaw, {})
            if m.get("detected"):
                if m["framing"]["landmarks_clipped_near_border"]:
                    clipped_cells.append(f"{expr}/yaw_{yaw:+03d}")
                if yaw == 0:
                    mids_at_0.append(np.asarray(m["framing"]["eye_midpoint_px"], dtype=np.float64))
                    spans_at_0.append(float(m["framing"]["eye_span_px"]))

    expr_center_shift_max = (
        float(max(np.linalg.norm(pt - mid_0) for pt in mids_at_0)) if mids_at_0 else 0.0
    )
    expr_span_rel_range = (
        float((max(spans_at_0) - min(spans_at_0)) / max(eye_span_0, 1e-6))
        if len(spans_at_0) >= 2
        else 0.0
    )

    warnings: list[str] = []
    if clipped_cells:
        warnings.append(f"landmarks_clipped_near_border_in_{len(clipped_cells)}_cells")
    if expr_center_shift_max > 18.0:
        warnings.append(f"large_expression_center_shift_{expr_center_shift_max:.1f}px")

    vs_ref: dict[str, Any] | None = None
    if reference_metrics is not None and reference_metrics.get("detected"):
        rf = reference_metrics["framing"]
        ref_span = float(rf["eye_span_px"])
        ref_h = float(rf["landmark_face_height_px"])
        ref_mid = np.asarray(rf["eye_midpoint_px"], dtype=np.float64)
        span_ratio = eye_span_0 / max(ref_span, 1e-6)
        height_ratio = face_h_0 / max(ref_h, 1e-6)
        center_offset_px = float(np.linalg.norm(mid_0 - ref_mid))
        if abs(span_ratio - 1.0) > 0.12:
            warnings.append(f"eye_span_scale_mismatch_ratio_{span_ratio:.3f}")
        if center_offset_px > 30.0:
            warnings.append(f"eye_midpoint_offset_from_reference_{center_offset_px:.1f}px")
        vs_ref = {
            "reference_eye_span_px": round(ref_span, 2),
            "reference_face_height_px": round(ref_h, 2),
            "reference_eye_midpoint_px": [round(float(ref_mid[0]), 2), round(float(ref_mid[1]), 2)],
            "eye_span_ratio_vs_reference": round(span_ratio, 4),
            "face_height_ratio_vs_reference": round(height_ratio, 4),
            "eye_midpoint_offset_px": round(center_offset_px, 2),
            "eye_midpoint_dx_px": round(float(mid_0[0] - ref_mid[0]), 2),
            "eye_midpoint_dy_px": round(float(mid_0[1] - ref_mid[1]), 2),
        }

    return {
        "status": "ok" if not warnings else "warnings",
        "neutral_frontal_detected": True,
        "neutral_eye_span_px": round(eye_span_0, 2),
        "neutral_landmark_face_height_px": round(face_h_0, 2),
        "neutral_eye_midpoint_px": [round(float(mid_0[0]), 2), round(float(mid_0[1]), 2)],
        "cross_expression_center_shift_max_px": round(expr_center_shift_max, 2),
        "cross_expression_eye_span_rel_range": round(expr_span_rel_range, 4),
        "clipped_cells": clipped_cells,
        "vs_approved_source_crop": vs_ref,
        "warnings": warnings,
    }


def evaluate_expression_semantics(
    grid_metrics: Mapping[str, Mapping[int, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Check whether blink, seal, open, and round produce expected directional mouth/eye changes.

    Explicitly separates directional landmark diagnostics from human visual quality approval.
    """

    def _matched_pairs(expr_a: str, expr_b: str) -> list[tuple[int, Mapping[str, Any], Mapping[str, Any]]]:
        pairs = []
        for yaw in GRID_YAWS_DEG:
            ma = grid_metrics.get(expr_a, {}).get(yaw, {})
            mb = grid_metrics.get(expr_b, {}).get(yaw, {})
            if ma.get("detected") and mb.get("detected"):
                pairs.append((yaw, ma, mb))
        return pairs

    checks: dict[str, Any] = {}

    # 1. Blink vs Neutral: strong eyelid closure, low oral leakage
    blink_pairs = _matched_pairs("blink", "neutral")
    if not blink_pairs:
        checks["blink_vs_neutral"] = {"status": "insufficient_valid_cells", "matched_yaws": 0}
    else:
        lid_ratios = [
            float(mb["eyes"]["mean_lid_norm"]) / max(float(mn["eyes"]["mean_lid_norm"]), 1e-6)
            for _, mb, mn in blink_pairs
        ]
        closures = [1.0 - r for r in lid_ratios]
        mouth_leaks = [
            abs(float(mb["mouth"]["inner_lip_gap_norm"]) - float(mn["mouth"]["inner_lip_gap_norm"]))
            for _, mb, mn in blink_pairs
        ]
        asym = [float(mb["eyes"]["lid_asymmetry"]) for _, mb, _ in blink_pairs]
        mean_closure = float(np.mean(closures))
        min_closure = float(np.min(closures))
        max_leak = float(np.max(mouth_leaks))
        if min_closure >= 0.50 and max_leak <= 0.03:
            st = "observed_expected_direction"
        elif mean_closure >= 0.25:
            st = "weak_or_partial"
        else:
            st = "violated"
        checks["blink_vs_neutral"] = {
            "status": st,
            "matched_yaws": len(blink_pairs),
            "mean_lid_closure_fraction": round(mean_closure, 4),
            "min_lid_closure_fraction": round(min_closure, 4),
            "max_oral_gap_leakage_norm": round(max_leak, 4),
            "mean_blink_lid_asymmetry": round(float(np.mean(asym)), 4),
        }

    # 2. Seal vs Neutral: inner lip gap tightly closed, eyes open
    seal_pairs = _matched_pairs("seal", "neutral")
    if not seal_pairs:
        checks["seal_vs_neutral"] = {"status": "insufficient_valid_cells", "matched_yaws": 0}
    else:
        seal_gaps = [float(ms["mouth"]["inner_lip_gap_norm"]) for _, ms, _ in seal_pairs]
        outer_h_deltas = [
            float(ms["mouth"]["outer_mouth_height_norm"])
            - float(mn["mouth"]["outer_mouth_height_norm"])
            for _, ms, mn in seal_pairs
        ]
        lid_diffs = [
            abs(float(ms["eyes"]["mean_lid_norm"]) - float(mn["eyes"]["mean_lid_norm"]))
            for _, ms, mn in seal_pairs
        ]
        max_gap = float(np.max(seal_gaps))
        mean_outer_delta = float(np.mean(outer_h_deltas))
        if max_gap <= 0.020:
            st = "observed_expected_direction"
        elif max_gap <= 0.040:
            st = "weak_or_partial"
        else:
            st = "violated"
        checks["seal_vs_neutral"] = {
            "status": st,
            "matched_yaws": len(seal_pairs),
            "max_seal_inner_lip_gap_norm": round(max_gap, 4),
            "mean_seal_inner_lip_gap_norm": round(float(np.mean(seal_gaps)), 4),
            "mean_outer_mouth_height_delta_vs_neutral": round(mean_outer_delta, 4),
            "max_eye_lid_leakage_norm": round(float(np.max(lid_diffs)), 4),
        }

    # 3. Open vs Seal & Neutral: clear vertical jaw opening
    open_seal_pairs = _matched_pairs("open", "seal")
    open_neu_pairs = _matched_pairs("open", "neutral")
    if not open_neu_pairs:
        checks["open_vs_neutral_and_seal"] = {"status": "insufficient_valid_cells", "matched_yaws": 0}
    else:
        open_gaps = [float(mo["mouth"]["inner_lip_gap_norm"]) for _, mo, _ in open_neu_pairs]
        gap_vs_neu = [
            float(mo["mouth"]["inner_lip_gap_norm"]) - float(mn["mouth"]["inner_lip_gap_norm"])
            for _, mo, mn in open_neu_pairs
        ]
        gap_vs_seal = [
            float(mo["mouth"]["inner_lip_gap_norm"]) - float(ms["mouth"]["inner_lip_gap_norm"])
            for _, mo, ms in open_seal_pairs
        ]
        outer_h_gain = [
            float(mo["mouth"]["outer_mouth_height_norm"])
            - float(mn["mouth"]["outer_mouth_height_norm"])
            for _, mo, mn in open_neu_pairs
        ]
        min_gain = float(np.min(gap_vs_neu))
        mean_gain = float(np.mean(gap_vs_neu))
        if min_gain >= 0.055 and float(np.min(outer_h_gain)) >= 0.04:
            st = "observed_expected_direction"
        elif mean_gain >= 0.025:
            st = "weak_or_partial"
        else:
            st = "violated"
        checks["open_vs_neutral_and_seal"] = {
            "status": st,
            "matched_yaws": len(open_neu_pairs),
            "mean_open_inner_lip_gap_norm": round(float(np.mean(open_gaps)), 4),
            "min_gap_increase_vs_neutral": round(min_gain, 4),
            "mean_gap_increase_vs_neutral": round(mean_gain, 4),
            "min_gap_increase_vs_seal": (
                round(float(np.min(gap_vs_seal)), 4) if gap_vs_seal else None
            ),
            "mean_outer_mouth_height_gain": round(float(np.mean(outer_h_gain)), 4),
        }

    # 4. Round vs Neutral & Open: horizontal narrowing + higher mouth aspect ratio
    round_neu_pairs = _matched_pairs("round", "neutral")
    round_open_pairs = _matched_pairs("round", "open")
    if not round_neu_pairs:
        checks["round_vs_neutral_and_open"] = {"status": "insufficient_valid_cells", "matched_yaws": 0}
    else:
        width_ratios_neu = [
            float(mr["mouth"]["mouth_width_norm"]) / max(float(mn["mouth"]["mouth_width_norm"]), 1e-6)
            for _, mr, mn in round_neu_pairs
        ]
        mar_gains_neu = [
            float(mr["mouth"]["mouth_aspect_ratio"]) - float(mn["mouth"]["mouth_aspect_ratio"])
            for _, mr, mn in round_neu_pairs
        ]
        width_ratios_open = [
            float(mr["mouth"]["mouth_width_norm"]) / max(float(mo["mouth"]["mouth_width_norm"]), 1e-6)
            for _, mr, mo in round_open_pairs
        ]
        max_w_ratio = float(np.max(width_ratios_neu))
        mean_w_ratio = float(np.mean(width_ratios_neu))
        mean_mar_gain = float(np.mean(mar_gains_neu))
        if max_w_ratio <= 0.88 and mean_mar_gain >= 0.15:
            st = "observed_expected_direction"
        elif mean_w_ratio <= 0.94 and mean_mar_gain >= 0.05:
            st = "weak_or_partial"
        else:
            st = "violated"
        checks["round_vs_neutral_and_open"] = {
            "status": st,
            "matched_yaws": len(round_neu_pairs),
            "mean_mouth_width_ratio_vs_neutral": round(mean_w_ratio, 4),
            "max_mouth_width_ratio_vs_neutral": round(max_w_ratio, 4),
            "mean_mouth_aspect_ratio_gain_vs_neutral": round(mean_mar_gain, 4),
            "mean_mouth_width_ratio_vs_open": (
                round(float(np.mean(width_ratios_open)), 4) if width_ratios_open else None
            ),
        }

    # 5. Per-expression apparent constancy across yaw sweep (2D apparent motion only!)
    apparent_constancy: dict[str, Any] = {}
    for expr in GRID_EXPRESSIONS:
        cells = [
            (yaw, grid_metrics.get(expr, {}).get(yaw, {}))
            for yaw in GRID_YAWS_DEG
            if grid_metrics.get(expr, {}).get(yaw, {}).get("detected")
        ]
        if len(cells) < 2:
            apparent_constancy[expr] = {"valid_yaws": len(cells)}
            continue
        gaps = [float(m["mouth"]["inner_lip_gap_norm"]) for _, m in cells]
        widths = [float(m["mouth"]["mouth_width_norm"]) for _, m in cells]
        # Foreshortening-adjusted mouth width using commanded yaw cos(yaw)
        widths_cos = [
            float(m["mouth"]["mouth_width_norm"]) / max(math.cos(math.radians(yaw)), 0.5)
            for yaw, m in cells
        ]
        lids = [float(m["eyes"]["mean_lid_norm"]) for _, m in cells]
        apparent_constancy[expr] = {
            "valid_yaws": len(cells),
            "inner_lip_gap_range": round(float(max(gaps) - min(gaps)), 4),
            "mouth_width_apparent_range": round(float(max(widths) - min(widths)), 4),
            "mouth_width_cos_yaw_adjusted_range": round(
                float(max(widths_cos) - min(widths_cos)), 4
            ),
            "eye_lid_range": round(float(max(lids) - min(lids)), 4),
            "measurement_type": "2d_apparent_motion_across_grid_yaws_not_3d_slip",
        }

    return {
        "checks": checks,
        "apparent_constancy_across_yaws": apparent_constancy,
        "proxy_only_not_quality_pass": True,
        "interpretation_boundary": (
            "Directional landmark checks verify basic control response and separation on valid "
            "detections. They cannot establish identity preservation, dental realism, gaze "
            "naturalness, or visual quality approval."
        ),
    }


# ---------------------------------------------------------------------------
# Candidate discovery & strict convention validation
# ---------------------------------------------------------------------------


@dataclass
class CandidateValidation:
    candidate_id: str
    candidate_dir: str
    status: str  # "complete_valid", "complete_with_warnings", "incomplete", "missing"
    run_json_present: bool = False
    run_json: dict[str, Any] = field(default_factory=dict)
    missing_run_json_fields: list[str] = field(default_factory=list)
    run_json_warnings: list[str] = field(default_factory=list)
    expected_grid_cells: int = 25
    valid_grid_cells: int = 0
    missing_cells: list[str] = field(default_factory=list)
    invalid_cells: dict[str, list[str]] = field(default_factory=dict)
    valid_cell_info: dict[str, dict[str, Any]] = field(default_factory=dict)
    alpha_summary: dict[str, Any] = field(default_factory=dict)
    input_view_provenance: dict[str, Any] = field(default_factory=dict)
    turn_video_path: str | None = None
    take_video_path: str | None = None
    turn_anchors_path: str | None = None
    turn_meta_path: str | None = None


def _get_run_json_field(run_data: Mapping[str, Any], canonical: str) -> tuple[bool, Any, str | None]:
    aliases = RUN_JSON_FIELD_ALIASES.get(canonical, (canonical,))
    for key in aliases:
        if key in run_data and run_data[key] is not None:
            warn = None if key == canonical else f"field_{canonical}_supplied_as_{key!r}"
            return True, run_data[key], warn
    return False, None, None


def validate_candidate_dir(
    candidate_dir: Path,
    *,
    expected_character_revision: str | None = None,
) -> CandidateValidation:
    """Strictly validate a candidate directory against the shared Phase A artifact convention."""
    cid = candidate_dir.name
    if not candidate_dir.is_dir():
        return CandidateValidation(
            candidate_id=cid,
            candidate_dir=str(candidate_dir),
            status="missing",
            missing_run_json_fields=list(REQUIRED_RUN_JSON_FIELDS),
            missing_cells=[
                str(grid_cell_relpath(e, y)) for e in GRID_EXPRESSIONS for y in GRID_YAWS_DEG
            ],
        )

    val = CandidateValidation(
        candidate_id=cid,
        candidate_dir=str(candidate_dir),
        status="incomplete",
    )

    # 1. Validate run.json
    run_json_path = candidate_dir / "run.json"
    if run_json_path.is_file():
        try:
            run_data = json.loads(run_json_path.read_text(encoding="utf-8"))
            if not isinstance(run_data, dict):
                val.run_json_warnings.append("run_json_root_must_be_object")
                run_data = {}
            else:
                val.run_json_present = True
                val.run_json = run_data
        except Exception as exc:
            val.run_json_warnings.append(f"run_json_parse_error: {exc}")
            run_data = {}
    else:
        run_data = {}
        val.run_json_warnings.append("run_json_missing")

    for req in REQUIRED_RUN_JSON_FIELDS:
        found, value, alias_warn = _get_run_json_field(run_data, req)
        if not found:
            val.missing_run_json_fields.append(req)
        elif alias_warn:
            val.run_json_warnings.append(alias_warn)
        if found and req == "character_revision" and expected_character_revision:
            if str(value) != expected_character_revision:
                val.run_json_warnings.append(
                    f"character_revision_mismatch: got {value!r}, expected {expected_character_revision!r}"
                )
        if found and req == "pose_convention":
            yaw_pos = (
                value.get("yaw_positive")
                if isinstance(value, Mapping)
                else str(value)
            )
            if yaw_pos not in (EXPECTED_YAW_CONVENTION, "subject_left_toward_camera_right"):
                val.run_json_warnings.append(
                    f"pose_convention_missing_{EXPECTED_YAW_CONVENTION}: got {yaw_pos!r}"
                )

    # 2. Validate all 25 grid PNG cells
    opaque_count = 0
    non_opaque_count = 0
    premult_warn_cells: list[str] = []
    neutral_alphas: dict[int, np.ndarray] = {}

    for expr in GRID_EXPRESSIONS:
        for yaw in GRID_YAWS_DEG:
            rel = grid_cell_relpath(expr, yaw)
            rel_s = rel.as_posix()
            cell_path = candidate_dir / rel
            if not cell_path.is_file():
                val.missing_cells.append(rel_s)
                continue
            rgba, info = read_png_strict_rgba(cell_path)
            if rgba is None or not info["valid"]:
                val.invalid_cells[rel_s] = list(info.get("issues", ["invalid_image"]))
                continue
            val.valid_grid_cells += 1
            val.valid_cell_info[rel_s] = info
            astats = info["alpha_stats"]
            if astats["is_opaque_full_crop"]:
                opaque_count += 1
            else:
                non_opaque_count += 1
                if expr == "neutral" and yaw in (-12, 0, 12):
                    neutral_alphas[yaw] = rgba[:, :, 3].copy()
            if astats["possible_premultiplied_alpha_warning"]:
                premult_warn_cells.append(rel_s)

    # Static/fake alpha mask check across extreme yaws when alpha is non-opaque
    static_mask_suspected = False
    alpha_diff_m12_p12: float | None = None
    if -12 in neutral_alphas and 12 in neutral_alphas:
        diff = float(
            np.mean(
                np.abs(
                    neutral_alphas[-12].astype(np.float32)
                    - neutral_alphas[12].astype(np.float32)
                )
            )
        )
        alpha_diff_m12_p12 = round(diff, 4)
        if diff < 0.15:
            static_mask_suspected = True
            val.run_json_warnings.append(
                "suspected_static_or_fake_alpha_mask_across_yaw_-12_and_+12"
            )

    if premult_warn_cells:
        val.run_json_warnings.append(
            f"possible_premultiplied_alpha_in_{len(premult_warn_cells)}_cells"
        )

    if val.valid_grid_cells == 0:
        alpha_mode = "none"
    elif opaque_count == val.valid_grid_cells:
        alpha_mode = "opaque_full_crop_no_predicted_matte"
    elif non_opaque_count == val.valid_grid_cells:
        alpha_mode = "predicted_straight_alpha_matte"
    else:
        alpha_mode = "mixed_opaque_and_transparent"
        val.run_json_warnings.append("inconsistent_alpha_mode_across_grid_cells")

    val.alpha_summary = {
        "alpha_mode": alpha_mode,
        "opaque_cells": opaque_count,
        "transparent_cells": non_opaque_count,
        "neutral_alpha_l1_diff_yaw_m12_vs_p12": alpha_diff_m12_p12,
        "suspected_static_or_fake_mask": static_mask_suspected,
        "premultiplied_alpha_warning_cells": premult_warn_cells,
    }

    # Optional input-view provenance (distinguishes single approved frontal still vs multi-view ablations)
    view_mode = (
        run_data.get("input_view_mode")
        or run_data.get("view_mode")
        or (run_data.get("input_views") or {}).get("mode")
        if isinstance(run_data.get("input_views"), Mapping)
        else run_data.get("input_view_mode") or run_data.get("view_mode")
    )
    ref_views = (
        run_data.get("reference_views")
        or run_data.get("source_views")
        or (
            run_data.get("input_views", {}).get("views")
            if isinstance(run_data.get("input_views"), Mapping)
            else None
        )
    )
    view_count = run_data.get("view_count")
    if view_count is None and isinstance(ref_views, list):
        view_count = len(ref_views)
    val.input_view_provenance = {
        "input_view_mode": str(view_mode) if view_mode is not None else "unspecified",
        "view_count": int(view_count) if isinstance(view_count, (int, float)) else None,
        "has_synthesized_reference_views": bool(
            run_data.get("synthesized_reference_views_used", False)
            or (isinstance(view_mode, str) and "multi" in view_mode.lower())
        ),
    }

    # 3. Optional motion videos & calibrated turn anchors sidecar
    turn_mp4 = candidate_dir / "turn.mp4"
    take_mp4 = candidate_dir / "take.mp4"
    if turn_mp4.is_file():
        val.turn_video_path = str(turn_mp4)
    if take_mp4.is_file():
        val.take_video_path = str(take_mp4)

    anchors_candidates = [
        candidate_dir / "turn_anchors.json",
    ]
    if isinstance(run_data.get("turn_anchors"), str):
        p = Path(run_data["turn_anchors"])
        anchors_candidates.insert(0, p if p.is_absolute() else candidate_dir / p)
    for ap in anchors_candidates:
        if ap.is_file():
            val.turn_anchors_path = str(ap)
            break

    meta_p = candidate_dir / "turn_meta.json"
    if meta_p.is_file():
        val.turn_meta_path = str(meta_p)

    # 4. Overall candidate status
    all_cells_valid = (
        val.valid_grid_cells == val.expected_grid_cells
        and not val.missing_cells
        and not val.invalid_cells
    )
    if all_cells_valid and val.run_json_present and not val.missing_run_json_fields:
        val.status = "complete_valid" if not val.run_json_warnings else "complete_with_warnings"
    else:
        val.status = "incomplete"

    return val


def discover_candidates(
    gaussian_root: Path,
    *,
    candidate_ids: Sequence[str] | None = None,
    expected_candidates: Sequence[str] = EXPECTED_PHASE_A_CANDIDATES,
    expected_character_revision: str | None = None,
    exclude_dirs: Sequence[str] = ("review",),
) -> tuple[list[CandidateValidation], list[dict[str, Any]]]:
    """Discover available candidates under gaussian_root and build structured missing-input reports."""
    excluded = set(exclude_dirs)
    if candidate_ids is not None:
        ordered_ids = [c for c in candidate_ids if c not in excluded]
    else:
        found: list[str] = []
        if gaussian_root.is_dir():
            for child in sorted(gaussian_root.iterdir()):
                if child.is_dir() and not child.name.startswith(".") and child.name not in excluded:
                    found.append(child.name)
        ordered_ids = list(expected_candidates)
        for fid in found:
            if fid not in ordered_ids:
                ordered_ids.append(fid)

    validations: list[CandidateValidation] = []
    missing_inputs: list[dict[str, Any]] = []

    for cid in ordered_ids:
        cdir = gaussian_root / cid
        val = validate_candidate_dir(
            cdir, expected_character_revision=expected_character_revision
        )
        validations.append(val)
        if val.status in ("missing", "incomplete"):
            missing_inputs.append(
                {
                    "candidate_id": cid,
                    "status": val.status,
                    "expected_dir": str(cdir),
                    "valid_grid_cells": val.valid_grid_cells,
                    "expected_grid_cells": val.expected_grid_cells,
                    "missing_cell_count": len(val.missing_cells),
                    "missing_cells": val.missing_cells,
                    "invalid_cells": val.invalid_cells,
                    "run_json_present": val.run_json_present,
                    "missing_run_json_fields": val.missing_run_json_fields,
                    "warnings": val.run_json_warnings,
                    "expected_convention": {
                        "grid_pattern": "grid/{neutral,blink,seal,open,round}/yaw_{-12,-06,+00,+06,+12}.png",
                        "format": "512x512 sRGB straight-alpha uint8 RGBA PNG",
                        "yaw_positive": EXPECTED_YAW_CONVENTION,
                        "required_run_json_fields": list(REQUIRED_RUN_JSON_FIELDS),
                    },
                }
            )
    return validations, missing_inputs


# ---------------------------------------------------------------------------
# Fixed-expression turn diagnostics (2D apparent motion vs calibrated 3D slip)
# ---------------------------------------------------------------------------


def analyze_turn_video(
    video_path: Path,
    analyzer: FaceAnalyzer,
    *,
    anchors_path: Path | None = None,
    turn_meta_path: Path | None = None,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Analyze a fixed-expression turn video, separating 2D apparent motion from calibrated 3D slip."""
    if not video_path.is_file():
        return {"available": False, "reason": f"Turn video missing: {video_path}"}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"available": False, "reason": f"Failed to open turn video: {video_path}"}

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_measurements: dict[int, dict[str, Any]] = {}
    detection_failures: list[dict[str, Any]] = []
    frame_idx = 0
    dimensions: tuple[int, int] | None = None

    try:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if dimensions is None:
                dimensions = (int(rgb.shape[1]), int(rgb.shape[0]))
            if rgb.shape[:2] != (EXPECTED_IMAGE_SIZE, EXPECTED_IMAGE_SIZE):
                # Measure only if square 512x512 or resize explicitly? Never silently distort non-square.
                if rgb.shape[0] != rgb.shape[1]:
                    detection_failures.append(
                        {
                            "frame_id": frame_idx,
                            "reason": f"non_square_turn_frame_{rgb.shape[1]}x{rgb.shape[0]}",
                        }
                    )
                    frame_idx += 1
                    continue
                rgb_512 = cv2.resize(
                    rgb, (EXPECTED_IMAGE_SIZE, EXPECTED_IMAGE_SIZE), interpolation=cv2.INTER_AREA
                )
            else:
                rgb_512 = rgb
            det = analyzer.analyze_rgb(rgb_512)
            meas = measure_face_landmarks(det, rgb_512)
            if meas["detected"]:
                frame_measurements[frame_idx] = meas
            else:
                detection_failures.append(
                    {"frame_id": frame_idx, "reason": meas["failure_reason"]}
                )
            frame_idx += 1
    finally:
        cap.release()

    total_frames = frame_idx
    valid_ids = sorted(frame_measurements.keys())
    if len(valid_ids) < 2:
        return {
            "available": True,
            "video_path": str(video_path),
            "fps": round(fps, 3),
            "dimensions": list(dimensions) if dimensions else None,
            "total_frames": total_frames,
            "valid_frames": len(valid_ids),
            "detection_failure_count": len(detection_failures),
            "detection_failures": detection_failures[:50],
            "apparent_motion_2d": {
                "available": False,
                "reason": "Too few valid detected frames to compute turn motion statistics.",
            },
            "calibrated_anchor_reprojection": {
                "available": False,
                "reason": "Too few valid detected frames.",
            },
        }

    # Optional commanded pose metadata
    cmd_yaw_by_frame: dict[int, float] = {}
    if turn_meta_path is not None and turn_meta_path.is_file():
        try:
            tmeta = json.loads(turn_meta_path.read_text(encoding="utf-8"))
            for i, fr in enumerate(tmeta.get("frames", [])):
                fid = int(fr.get("frame_id", i))
                if "yaw_deg" in fr:
                    cmd_yaw_by_frame[fid] = float(fr["yaw_deg"])
        except Exception:
            pass

    yaws = [
        float(frame_measurements[i]["pose"]["mp_yaw_deg"])
        for i in valid_ids
        if frame_measurements[i]["pose"]["mp_yaw_deg"] is not None
    ]
    pitches = [
        float(frame_measurements[i]["pose"]["mp_pitch_deg"])
        for i in valid_ids
        if frame_measurements[i]["pose"]["mp_pitch_deg"] is not None
    ]
    rolls = [
        float(frame_measurements[i]["pose"]["mp_roll_deg"])
        for i in valid_ids
        if frame_measurements[i]["pose"]["mp_roll_deg"] is not None
    ]
    gaps = [float(frame_measurements[i]["mouth"]["inner_lip_gap_norm"]) for i in valid_ids]
    widths = [float(frame_measurements[i]["mouth"]["mouth_width_norm"]) for i in valid_ids]
    outer_hs = [float(frame_measurements[i]["mouth"]["outer_mouth_height_norm"]) for i in valid_ids]
    lids = [float(frame_measurements[i]["eyes"]["mean_lid_norm"]) for i in valid_ids]

    # Cos(yaw)-adjusted apparent width using estimated yaw (still 2D apparent motion!)
    widths_cos = []
    for i in valid_ids:
        w_n = float(frame_measurements[i]["mouth"]["mouth_width_norm"])
        y_deg = cmd_yaw_by_frame.get(i, frame_measurements[i]["pose"]["mp_yaw_deg"] or 0.0)
        widths_cos.append(w_n / max(math.cos(math.radians(float(y_deg))), 0.5))

    # Frontal reference frame for 2D relative lip-corner displacement
    ref_fid = min(
        valid_ids,
        key=lambda i: abs(
            cmd_yaw_by_frame.get(i, frame_measurements[i]["pose"]["mp_yaw_deg"] or 0.0)
        ),
    )

    def _anchor_pt(fid: int, name: str) -> np.ndarray:
        return np.asarray(frame_measurements[fid]["anchors_2d_px"][name], dtype=np.float64)

    def _eye_mid(fid: int) -> np.ndarray:
        return np.asarray(frame_measurements[fid]["framing"]["eye_midpoint_px"], dtype=np.float64)

    ref_l_eye = _anchor_pt(ref_fid, "mouth_left") - _eye_mid(ref_fid)
    ref_r_eye = _anchor_pt(ref_fid, "mouth_right") - _eye_mid(ref_fid)
    ref_l_nose = _anchor_pt(ref_fid, "mouth_left") - _anchor_pt(ref_fid, "nose_tip")
    ref_r_nose = _anchor_pt(ref_fid, "mouth_right") - _anchor_pt(ref_fid, "nose_tip")
    ref_l_chin = _anchor_pt(ref_fid, "mouth_left") - _anchor_pt(ref_fid, "chin")
    ref_r_chin = _anchor_pt(ref_fid, "mouth_right") - _anchor_pt(ref_fid, "chin")

    rel_eye_px: list[float] = []
    rel_nose_px: list[float] = []
    rel_chin_px: list[float] = []
    for fid in valid_ids:
        ml, mr = _anchor_pt(fid, "mouth_left"), _anchor_pt(fid, "mouth_right")
        em = _eye_mid(fid)
        ns = _anchor_pt(fid, "nose_tip")
        ch = _anchor_pt(fid, "chin")
        rel_eye_px.append(
            0.5 * (float(np.linalg.norm((ml - em) - ref_l_eye)) + float(np.linalg.norm((mr - em) - ref_r_eye)))
        )
        rel_nose_px.append(
            0.5 * (float(np.linalg.norm((ml - ns) - ref_l_nose)) + float(np.linalg.norm((mr - ns) - ref_r_nose)))
        )
        rel_chin_px.append(
            0.5 * (float(np.linalg.norm((ml - ch) - ref_l_chin)) + float(np.linalg.norm((mr - ch) - ref_r_chin)))
        )

    # Frame-to-frame temporal jitter strictly across consecutive valid frames
    adj_gap_deltas: list[float] = []
    adj_lid_deltas: list[float] = []
    adj_corner_px: list[float] = []
    for a, b in zip(valid_ids[:-1], valid_ids[1:], strict=True):
        if b != a + 1:
            continue
        adj_gap_deltas.append(
            abs(
                frame_measurements[b]["mouth"]["inner_lip_gap_norm"]
                - frame_measurements[a]["mouth"]["inner_lip_gap_norm"]
            )
        )
        adj_lid_deltas.append(
            abs(
                frame_measurements[b]["eyes"]["mean_lid_norm"]
                - frame_measurements[a]["eyes"]["mean_lid_norm"]
            )
        )
        d_l = float(np.linalg.norm(_anchor_pt(b, "mouth_left") - _anchor_pt(a, "mouth_left")))
        d_r = float(np.linalg.norm(_anchor_pt(b, "mouth_right") - _anchor_pt(a, "mouth_right")))
        adj_corner_px.append(0.5 * (d_l + d_r))

    def _dist_stats(vals: Sequence[float]) -> dict[str, float]:
        if not vals:
            return {"mean": 0.0, "std": 0.0, "p05": 0.0, "p95": 0.0, "span_p95_p05": 0.0, "max": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        p05, p95 = np.percentile(arr, [5, 95])
        return {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "p05": round(float(p05), 4),
            "p95": round(float(p95), 4),
            "span_p95_p05": round(float(p95 - p05), 4),
            "max": round(float(np.max(arr)), 4),
        }

    apparent_2d = {
        "available": True,
        "measurement_type": "2d_apparent_motion_not_calibrated_3d_slip",
        "reference_frontal_frame_id": ref_fid,
        "pose_deg": {
            "mp_yaw": _dist_stats(yaws) if yaws else None,
            "mp_pitch": _dist_stats(pitches) if pitches else None,
            "mp_roll": _dist_stats(rolls) if rolls else None,
        },
        "mouth_constancy": {
            "inner_lip_gap_norm": _dist_stats(gaps),
            "mouth_width_apparent_norm": _dist_stats(widths),
            "mouth_width_cos_yaw_adjusted_norm": _dist_stats(widths_cos),
            "outer_mouth_height_norm": _dist_stats(outer_hs),
        },
        "eye_constancy": {
            "mean_lid_norm": _dist_stats(lids),
        },
        "relative_2d_lip_corner_displacement_vs_frontal_px": {
            "vs_eye_midpoint": _dist_stats(rel_eye_px),
            "vs_nose_tip": _dist_stats(rel_nose_px),
            "vs_chin": _dist_stats(rel_chin_px),
        },
        "temporal_adjacent_frame_jitter": {
            "consecutive_valid_pairs": len(adj_gap_deltas),
            "inner_lip_gap_norm": _dist_stats(adj_gap_deltas),
            "mean_lid_norm": _dist_stats(adj_lid_deltas),
            "lip_corner_px": _dist_stats(adj_corner_px),
        },
        "interpretation_boundary": (
            "2D apparent motion includes rigid perspective foreshortening and parallax; "
            "it cannot by itself distinguish perspective change from non-rigid 3D lip slip."
        ),
    }

    # Optional Level 2 calibrated 3D anchor reprojection (measured slip)
    if anchors_path is not None and anchors_path.is_file():
        try:
            gt = json.loads(anchors_path.read_text(encoding="utf-8"))
            obs_map = {fid: frame_measurements[fid]["anchors_2d_px"] for fid in valid_ids}
            span_map = {
                fid: float(frame_measurements[fid]["framing"]["eye_span_px"]) for fid in valid_ids
            }
            cal_reproj = compute_calibrated_anchor_reprojection(obs_map, span_map, gt)
        except Exception as exc:
            cal_reproj = {
                "available": False,
                "reason": f"Failed to evaluate calibrated anchor ground truth ({anchors_path}): {exc}",
            }
    else:
        cal_reproj = {
            "available": False,
            "reason": (
                "No calibrated 3D camera + rigid head pose + head-space anchor ground truth "
                "(turn_anchors.json) provided; only 2D apparent motion is reported."
            ),
        }

    return {
        "available": True,
        "video_path": str(video_path),
        "fps": round(fps, 3),
        "dimensions": list(dimensions) if dimensions else None,
        "total_frames": total_frames,
        "valid_frames": len(valid_ids),
        "detection_failure_count": len(detection_failures),
        "detection_failure_rate": round(len(detection_failures) / max(total_frames, 1), 4),
        "detection_failures": detection_failures[:50],
        "apparent_motion_2d": apparent_2d,
        "calibrated_anchor_reprojection": cal_reproj,
    }


def compare_rigid_head_vs_inverse_camera(
    head_turn_video: Path,
    inverse_cam_video: Path,
    analyzer: FaceAnalyzer,
    *,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Compare a rigid head-rotation turn clip against its equivalent inverse-camera move.

    Supports docs/v3/GAUSSIAN_DECISION.md §Source-level checks #5 and docs/v3/FLEXAVATAR.md §A.5:
    if a Gaussian renderer rotates splat centers without rotating covariance, head-rotation and
    inverse-camera passes diverge at lip edges, lashes, and hair.
    """
    if not head_turn_video.is_file() or not inverse_cam_video.is_file():
        return {
            "available": False,
            "reason": "Both turn.mp4 and turn_inverse_camera.mp4 are required for comparison.",
        }
    cap_a = cv2.VideoCapture(str(head_turn_video))
    cap_b = cv2.VideoCapture(str(inverse_cam_video))
    if not cap_a.isOpened() or not cap_b.isOpened():
        cap_a.release()
        cap_b.release()
        return {"available": False, "reason": "Failed to open paired turn videos."}

    pixel_mae: list[float] = []
    lip_corner_diff_px: list[float] = []
    paired_frames = 0
    valid_landmark_pairs = 0
    try:
        while True:
            if max_frames is not None and paired_frames >= max_frames:
                break
            ok_a, bgr_a = cap_a.read()
            ok_b, bgr_b = cap_b.read()
            if not ok_a or not ok_b:
                break
            rgb_a = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2RGB)
            rgb_b = cv2.cvtColor(bgr_b, cv2.COLOR_BGR2RGB)
            if rgb_a.shape != rgb_b.shape:
                return {
                    "available": False,
                    "reason": f"Paired turn video shape mismatch: {rgb_a.shape} vs {rgb_b.shape}",
                }
            pixel_mae.append(float(np.mean(np.abs(rgb_a.astype(np.float32) - rgb_b.astype(np.float32)))))
            det_a = analyzer.analyze_rgb(rgb_a)
            det_b = analyzer.analyze_rgb(rgb_b)
            ma = measure_face_landmarks(det_a, rgb_a)
            mb = measure_face_landmarks(det_b, rgb_b)
            if ma["detected"] and mb["detected"]:
                valid_landmark_pairs += 1
                dl = np.linalg.norm(
                    np.asarray(ma["anchors_2d_px"]["mouth_left"])
                    - np.asarray(mb["anchors_2d_px"]["mouth_left"])
                )
                dr = np.linalg.norm(
                    np.asarray(ma["anchors_2d_px"]["mouth_right"])
                    - np.asarray(mb["anchors_2d_px"]["mouth_right"])
                )
                lip_corner_diff_px.append(float(0.5 * (dl + dr)))
            paired_frames += 1
    finally:
        cap_a.release()
        cap_b.release()

    if paired_frames == 0:
        return {"available": False, "reason": "No paired frames decoded."}

    return {
        "available": True,
        "paired_frames": paired_frames,
        "valid_landmark_pairs": valid_landmark_pairs,
        "rgb_mae_u8": {
            "mean": round(float(np.mean(pixel_mae)), 4),
            "p95": round(float(np.percentile(pixel_mae, 95)), 4),
            "max": round(float(np.max(pixel_mae)), 4),
        },
        "lip_corner_divergence_px": (
            {
                "mean": round(float(np.mean(lip_corner_diff_px)), 4),
                "p95": round(float(np.percentile(lip_corner_diff_px, 95)), 4),
                "max": round(float(np.max(lip_corner_diff_px)), 4),
            }
            if lip_corner_diff_px
            else None
        ),
        "interpretation_boundary": (
            "Measures pixel and landmark divergence between rigid head rotation and inverse camera "
            "motion; inspect lip edges, lashes, and hair directly at call size."
        ),
    }


# ---------------------------------------------------------------------------
# Contact sheets & strictly anonymized blind pack generation
# ---------------------------------------------------------------------------


def _draw_label(
    img: np.ndarray,
    text: str,
    org: tuple[int, int] = (8, 22),
    font_scale: float = 0.46,
) -> None:
    cv2.putText(
        img, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (14, 14, 16), 3, cv2.LINE_AA
    )
    cv2.putText(
        img, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (246, 248, 250), 1, cv2.LINE_AA
    )


def _header_bar(width: int, text: str, height: int = 36, font_scale: float = 0.54) -> np.ndarray:
    bar = np.full((height, width, 3), 24, dtype=np.uint8)
    scale = font_scale
    max_w = max(60, width - 28)
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    if tw > max_w:
        scale = max(0.32, scale * (max_w / float(tw)))
    cv2.putText(
        bar, text, (14, height - 11), cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 242, 246), 1, cv2.LINE_AA
    )
    return bar


def _missing_tile(size: int, tag: str) -> np.ndarray:
    tile = np.full((size, size, 3), 42, dtype=np.uint8)
    cv2.line(tile, (0, 0), (size - 1, size - 1), (95, 58, 58), 2)
    cv2.line(tile, (size - 1, 0), (0, size - 1), (95, 58, 58), 2)
    _draw_label(tile, tag, (8, 24), 0.44)
    _draw_label(tile, "MISSING / INVALID", (8, size // 2), 0.46)
    return tile


def _extract_mouth_eye_pair(
    rgb_512: np.ndarray,
    cell_metrics: Mapping[str, Any] | None,
    out_w: int = 240,
    out_h: int = 120,
) -> np.ndarray:
    """Extract zoomed 100%+ eye strip (top) and mouth strip (bottom) for inspection."""
    h, w = rgb_512.shape[:2]

    def _crop(cx: float, cy: float, cw: int, ch: int) -> np.ndarray:
        x0 = int(np.clip(round(cx - cw * 0.5), 0, max(0, w - cw)))
        y0 = int(np.clip(round(cy - ch * 0.5), 0, max(0, h - ch)))
        patch = rgb_512[y0 : y0 + ch, x0 : x0 + cw]
        return cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_CUBIC)

    if cell_metrics and cell_metrics.get("detected"):
        ey_x, ey_y = cell_metrics["framing"]["eye_midpoint_px"]
        span = float(cell_metrics["framing"]["eye_span_px"])
        anchors = cell_metrics["anchors_2d_px"]
        mx = 0.5 * (anchors["mouth_left"][0] + anchors["mouth_right"][0])
        my = 0.5 * (anchors["lip_upper_inner"][1] + anchors["lip_lower_inner"][1])
        eye_w = int(np.clip(round(span * 1.48), 160, 320))
        eye_h = max(72, eye_w // 2)
        mouth_w = int(np.clip(round(span * 1.05), 120, 260))
        mouth_h = max(60, mouth_w // 2)
    else:
        ey_x, ey_y, eye_w, eye_h = 256.0, 246.0, 260, 130
        mx, my, mouth_w, mouth_h = 256.0, 384.0, 180, 90

    eyes = _crop(ey_x, ey_y, eye_w, eye_h)
    mouth = _crop(mx, my, mouth_w, mouth_h)
    return np.vstack([eyes, mouth])


def render_labeled_contact_sheets(
    candidates_rgba: Mapping[str, Mapping[str, Mapping[int, np.ndarray]]],
    candidates_metrics: Mapping[str, Mapping[str, Mapping[int, dict[str, Any]]]],
    candidate_order: Sequence[str],
    backdrop_rgb: np.ndarray,
    out_dir: Path,
    *,
    tile_size: int = 240,
) -> dict[str, Any]:
    """Generate unblinded grouped contact sheets, zoomed mouth/eye crops, and alpha diagnostics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_expr_dir = out_dir / "by_expression"
    by_yaw_dir = out_dir / "by_yaw"
    by_expr_dir.mkdir(parents=True, exist_ok=True)
    by_yaw_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Any] = {
        "by_expression": {},
        "by_yaw": {},
        "per_candidate_5x5": {},
        "per_candidate_mouth_eye_crops": {},
        "alpha_diagnostics": None,
    }
    if not candidate_order:
        return outputs

    # 1. Grouped by expression (rows = candidates, cols = 5 yaws)
    for expr in GRID_EXPRESSIONS:
        rows = []
        for cid in candidate_order:
            tiles = []
            for yaw in GRID_YAWS_DEG:
                rgba = candidates_rgba.get(cid, {}).get(expr, {}).get(yaw)
                if rgba is None:
                    tiles.append(_missing_tile(tile_size, f"{cid} | {yaw:+03d}d"))
                else:
                    comp = composite_straight_alpha_linear(rgba, backdrop_rgb)
                    tile = cv2.resize(comp, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
                    _draw_label(tile, f"{cid} | yaw {yaw:+03d}d", (6, 20), 0.42)
                    tiles.append(tile)
            rows.append(np.hstack(tiles))
        sheet = np.vstack(
            [
                _header_bar(
                    tile_size * len(GRID_YAWS_DEG),
                    f"UNBLINDED | Expression: {expr} | Positive yaw = subject left -> camera right",
                ),
                *rows,
            ]
        )
        p = by_expr_dir / f"{expr}.png"
        write_clean_png(p, sheet)
        outputs["by_expression"][expr] = str(p)

    # 2. Grouped by yaw (rows = candidates, cols = 5 expressions)
    for yaw in GRID_YAWS_DEG:
        rows = []
        for cid in candidate_order:
            tiles = []
            for expr in GRID_EXPRESSIONS:
                rgba = candidates_rgba.get(cid, {}).get(expr, {}).get(yaw)
                if rgba is None:
                    tiles.append(_missing_tile(tile_size, f"{cid} | {expr}"))
                else:
                    comp = composite_straight_alpha_linear(rgba, backdrop_rgb)
                    tile = cv2.resize(comp, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
                    _draw_label(tile, f"{cid} | {expr}", (6, 20), 0.42)
                    tiles.append(tile)
            rows.append(np.hstack(tiles))
        sheet = np.vstack(
            [
                _header_bar(
                    tile_size * len(GRID_EXPRESSIONS),
                    f"UNBLINDED | Yaw {yaw:+03d} deg | Expressions: neutral, blink, seal, open, round",
                ),
                *rows,
            ]
        )
        p = by_yaw_dir / f"yaw_{yaw:+03d}.png"
        write_clean_png(p, sheet)
        outputs["by_yaw"][f"{yaw:+03d}"] = str(p)

    # 3. Per-candidate 5x5 grid & zoomed mouth/eye crops (-12, 0, +12)
    zoom_yaws = (-12, 0, 12)
    for cid in candidate_order:
        rows_5x5 = []
        rows_zoom = []
        for expr in GRID_EXPRESSIONS:
            row_tiles = []
            for yaw in GRID_YAWS_DEG:
                rgba = candidates_rgba.get(cid, {}).get(expr, {}).get(yaw)
                if rgba is None:
                    row_tiles.append(_missing_tile(tile_size, f"{expr} {yaw:+03d}d"))
                else:
                    comp = composite_straight_alpha_linear(rgba, backdrop_rgb)
                    tile = cv2.resize(comp, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
                    _draw_label(tile, f"{expr} | {yaw:+03d}d", (6, 20), 0.42)
                    row_tiles.append(tile)
            rows_5x5.append(np.hstack(row_tiles))

            z_tiles = []
            for yaw in zoom_yaws:
                rgba = candidates_rgba.get(cid, {}).get(expr, {}).get(yaw)
                if rgba is None:
                    z_tiles.append(_missing_tile(240, f"{expr} {yaw:+03d}d"))
                else:
                    comp = composite_straight_alpha_linear(rgba, backdrop_rgb)
                    pair = _extract_mouth_eye_pair(
                        comp, candidates_metrics.get(cid, {}).get(expr, {}).get(yaw), 240, 120
                    )
                    _draw_label(pair, f"{expr} {yaw:+03d}d (eyes)", (6, 18), 0.40)
                    _draw_label(pair, f"{expr} {yaw:+03d}d (mouth)", (6, 138), 0.40)
                    z_tiles.append(pair)
            rows_zoom.append(np.hstack(z_tiles))

        p5 = out_dir / f"candidate_{cid}_grid_5x5.png"
        write_clean_png(
            p5,
            np.vstack(
                [
                    _header_bar(
                        tile_size * len(GRID_YAWS_DEG),
                        f"UNBLINDED 5x5 | Candidate: {cid} | 512x512 crops over matched backdrop",
                    ),
                    *rows_5x5,
                ]
            ),
        )
        outputs["per_candidate_5x5"][cid] = str(p5)

        pz = out_dir / f"candidate_{cid}_mouth_eye_crops.png"
        write_clean_png(
            pz,
            np.vstack(
                [
                    _header_bar(
                        240 * len(zoom_yaws),
                        f"UNBLINDED Eye & Mouth Zoom Crops | Candidate: {cid} | yaws -12, 0, +12",
                    ),
                    *rows_zoom,
                ]
            ),
        )
        outputs["per_candidate_mouth_eye_crops"][cid] = str(pz)

    # 4. Alpha / matte diagnostic sheet (mid-gray composite + grayscale alpha at neutral -12, 0, +12)
    gray_bg = make_neutral_backdrop(EXPECTED_IMAGE_SIZE, gray=128)
    alpha_rows = []
    a_tile = 200
    for cid in candidate_order:
        tiles = []
        for yaw in zoom_yaws:
            rgba = candidates_rgba.get(cid, {}).get("neutral", {}).get(yaw)
            if rgba is None:
                tiles.append(_missing_tile(a_tile, f"{cid} {yaw:+03d}d"))
                tiles.append(_missing_tile(a_tile, "alpha"))
            else:
                comp_g = composite_straight_alpha_linear(rgba, gray_bg)
                t_rgb = cv2.resize(comp_g, (a_tile, a_tile), interpolation=cv2.INTER_AREA)
                _draw_label(t_rgb, f"{cid} {yaw:+03d}d (gray)", (5, 18), 0.37)
                a_ch = np.repeat(rgba[:, :, 3:4], 3, axis=2)
                t_a = cv2.resize(a_ch, (a_tile, a_tile), interpolation=cv2.INTER_AREA)
                a_min = int(rgba[:, :, 3].min())
                tag = "alpha=255 (opaque)" if a_min == 255 else f"alpha min={a_min}"
                _draw_label(t_a, tag, (5, 18), 0.37)
                tiles.extend([t_rgb, t_a])
        alpha_rows.append(np.hstack(tiles))

    pa = out_dir / "alpha_diagnostics.png"
    write_clean_png(
        pa,
        np.vstack(
            [
                _header_bar(
                    a_tile * 6,
                    "UNBLINDED Alpha & Edge Diagnostics (neutral -12, 0, +12: over mid-gray + alpha)",
                ),
                *alpha_rows,
            ]
        ),
    )
    outputs["alpha_diagnostics"] = str(pa)
    return outputs


def build_blind_review_pack(
    candidates_rgba: Mapping[str, Mapping[str, Mapping[int, np.ndarray]]],
    candidates_metrics: Mapping[str, Mapping[str, Mapping[int, dict[str, Any]]]],
    candidate_ids: Sequence[str],
    backdrop_rgb: np.ndarray,
    blind_dir: Path,
    *,
    seed: int = 20261229,
    tile_size: int = 240,
    pending_candidate_count: int = 0,
) -> dict[str, Any]:
    """Build strictly anonymized blind comparison sheets, rating CSV, and return private key."""
    blind_dir.mkdir(parents=True, exist_ok=True)
    grids_dir = blind_dir / "grids"
    grouped_dir = blind_dir / "grouped_by_expression"
    zoom_dir = blind_dir / "zoomed_crops"
    grids_dir.mkdir(parents=True, exist_ok=True)
    grouped_dir.mkdir(parents=True, exist_ok=True)
    zoom_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    shuffled_cids = list(candidate_ids)
    rng.shuffle(shuffled_cids)
    code_letters = [chr(ord("A") + i) for i in range(len(shuffled_cids))]
    code_to_candidate = dict(zip(code_letters, shuffled_cids, strict=True))

    # 1. Anonymous 5x5 grids per blind candidate letter
    grid_files: list[str] = []
    for code, cid in code_to_candidate.items():
        rows = []
        for expr in GRID_EXPRESSIONS:
            tiles = []
            for yaw in GRID_YAWS_DEG:
                rgba = candidates_rgba.get(cid, {}).get(expr, {}).get(yaw)
                if rgba is None:
                    tiles.append(_missing_tile(tile_size, f"Option {code}"))
                else:
                    comp = composite_straight_alpha_linear(rgba, backdrop_rgb)
                    tile = cv2.resize(comp, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
                    _draw_label(tile, f"{expr} | {yaw:+03d} deg", (6, 20), 0.42)
                    tiles.append(tile)
            rows.append(np.hstack(tiles))
        sheet = np.vstack(
            [
                _header_bar(
                    tile_size * len(GRID_YAWS_DEG),
                    f"Blind Evaluation Grid | Option {code} | Rows: neutral, blink, seal, open, round",
                ),
                *rows,
            ]
        )
        out_p = grids_dir / f"option_{code.lower()}_5x5.png"
        write_clean_png(out_p, sheet)
        grid_files.append(out_p.relative_to(blind_dir).as_posix())

    # 2. Per-expression grouped panels & zoomed mouth/eye panels with independent row shuffles
    panel_key: list[dict[str, Any]] = []
    rating_rows: list[dict[str, str]] = []
    zoom_yaws = (-12, 0, 12)

    for p_idx, expr in enumerate(GRID_EXPRESSIONS, start=1):
        panel_order = list(shuffled_cids)
        rng.shuffle(panel_order)
        row_mapping: dict[str, str] = {}
        expr_rows = []
        zoom_rows = []

        for r_idx, cid in enumerate(panel_order, start=1):
            row_tag = f"Row {r_idx}"
            row_mapping[row_tag] = cid

            tiles = []
            for yaw in GRID_YAWS_DEG:
                rgba = candidates_rgba.get(cid, {}).get(expr, {}).get(yaw)
                if rgba is None:
                    tiles.append(_missing_tile(tile_size, f"{row_tag} | {yaw:+03d}d"))
                else:
                    comp = composite_straight_alpha_linear(rgba, backdrop_rgb)
                    tile = cv2.resize(comp, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
                    _draw_label(tile, f"{row_tag} | {yaw:+03d} deg", (6, 20), 0.42)
                    tiles.append(tile)
            expr_rows.append(np.hstack(tiles))

            ztiles = []
            for yaw in zoom_yaws:
                rgba = candidates_rgba.get(cid, {}).get(expr, {}).get(yaw)
                if rgba is None:
                    ztiles.append(_missing_tile(240, f"{row_tag} {yaw:+03d}d"))
                else:
                    comp = composite_straight_alpha_linear(rgba, backdrop_rgb)
                    pair = _extract_mouth_eye_pair(
                        comp, candidates_metrics.get(cid, {}).get(expr, {}).get(yaw), 240, 120
                    )
                    _draw_label(pair, f"{row_tag} | {yaw:+03d}d eyes", (6, 18), 0.40)
                    _draw_label(pair, f"{row_tag} | {yaw:+03d}d mouth", (6, 138), 0.40)
                    ztiles.append(pair)
            zoom_rows.append(np.hstack(ztiles))

            rating_rows.append(
                {
                    "panel_id": f"panel_{p_idx:02d}_{expr}",
                    "expression": expr,
                    "row_label": row_tag,
                    "identity_1_to_5": "",
                    "eyes_gaze_1_to_5": "",
                    "lips_teeth_1_to_5": "",
                    "turn_stability_1_to_5": "",
                    "edges_framing_1_to_5": "",
                    "overall_naturalness_1_to_5": "",
                    "defects_and_cell_notes": "",
                }
            )

        expr_p = grouped_dir / f"panel_{p_idx:02d}_{expr}.png"
        zoom_p = zoom_dir / f"panel_{p_idx:02d}_{expr}_mouth_eye.png"
        if expr_rows:
            write_clean_png(
                expr_p,
                np.vstack(
                    [
                        _header_bar(
                            tile_size * len(GRID_YAWS_DEG),
                            f"Blind Comparison Panel {p_idx:02d} | Expression: {expr} | Yaw -12 to +12 deg",
                        ),
                        *expr_rows,
                    ]
                ),
            )
            write_clean_png(
                zoom_p,
                np.vstack(
                    [
                        _header_bar(
                            240 * len(zoom_yaws),
                            f"Blind Zoom Panel {p_idx:02d} | Expression: {expr} | Eye & Mouth Crops (-12, 0, +12)",
                        ),
                        *zoom_rows,
                    ]
                ),
            )
        panel_key.append(
            {
                "panel_id": f"panel_{p_idx:02d}_{expr}",
                "expression": expr,
                "grouped_image": expr_p.relative_to(blind_dir).as_posix() if expr_rows else None,
                "zoom_image": zoom_p.relative_to(blind_dir).as_posix() if zoom_rows else None,
                "row_to_candidate_id": row_mapping,
            }
        )

    # 3. Clean blind rating CSV and instructions README (strictly zero backend/path/seed leaks!)
    csv_path = blind_dir / "rating_sheet.csv"
    fieldnames = [
        "panel_id",
        "expression",
        "row_label",
        "identity_1_to_5",
        "eyes_gaze_1_to_5",
        "lips_teeth_1_to_5",
        "turn_stability_1_to_5",
        "edges_framing_1_to_5",
        "overall_naturalness_1_to_5",
        "defects_and_cell_notes",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rating_rows)

    pending_note = (
        f"\nNote: {pending_candidate_count} additional render option(s) are not yet present in this "
        "pack; re-run comparison once all options are generated before making a final selection.\n"
        if pending_candidate_count > 0
        else ""
    )
    readme_text = (
        "# Blind Visual Comparison Pack\n\n"
        "Inspect each image at normal call size first, then inspect the zoomed eye and mouth\n"
        "crops. Row order is randomized independently on every panel.\n"
        f"{pending_note}\n"
        "## Included Files\n\n"
        f"- Full 5x5 grids (`grids/`): {len(grid_files)} option(s)\n"
        "- Grouped expression panels (`grouped_by_expression/`): 5 panels\n"
        "- Zoomed eye and mouth crops (`zoomed_crops/`): 5 panels\n"
        "- Rating form: `rating_sheet.csv`\n\n"
        "## Scoring Rubric (1 to 5)\n\n"
        "- **1**: Obviously broken (lost identity, severe distortion, double teeth, floating jaw, broken eyes)\n"
        "- **3**: Plausible at a glance, but distracting artifacts on turns, lips, eyelids, or edges\n"
        "- **5**: Natural webcam portrait quality across all yaw angles and expressions\n\n"
        "Record specific defect cells (for example, `open/+12` or `blink/-06`) in\n"
        "`defects_and_cell_notes`.\n"
    )
    (blind_dir / "README.md").write_text(readme_text, encoding="utf-8")

    return {
        "schema_version": SCHEMA_VERSION,
        "rng_seed": seed,
        "option_code_to_candidate_id": code_to_candidate,
        "panels": panel_key,
        "blind_option_count": len(code_to_candidate),
        "pending_candidate_count": pending_candidate_count,
    }


def verify_blind_output_privacy(
    blind_dir: Path,
    *,
    extra_forbidden_tokens: Sequence[str] = (),
) -> dict[str, Any]:
    """Audit blind output directory for zero backend/condition/path/metadata leakage."""
    root = Path(blind_dir)
    issues: list[str] = []
    if not root.is_dir():
        return {
            "ok": False,
            "blind_dir": str(root),
            "png_count": 0,
            "text_file_count": 0,
            "issues": [f"Blind directory missing: {root}"],
        }

    tokens: set[str] = {t.lower() for t in DEFAULT_FORBIDDEN_BLIND_TOKENS if t}
    for tok in extra_forbidden_tokens:
        clean = str(tok).strip().lower()
        if len(clean) >= 3:
            tokens.add(clean)
    sorted_tokens = sorted(tokens)

    png_files = sorted(root.rglob("*.png"))
    text_files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".md", ".csv", ".json", ".txt"}
    )

    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix().lower()
        for tok in sorted_tokens:
            if tok in rel:
                issues.append(f"Forbidden token {tok!r} in blind path: {rel}")

    abs_path_re = re.compile(r"(/home/|/users/|/tmp/|/mnt/|c:\\\\)", re.IGNORECASE)
    for tf in text_files:
        rel = tf.relative_to(root).as_posix()
        text = tf.read_text(encoding="utf-8")
        lower = text.lower()
        for tok in sorted_tokens:
            if tok in lower:
                issues.append(f"Forbidden token {tok!r} in blind text file: {rel}")
        if abs_path_re.search(text):
            issues.append(f"Local filesystem path leaked in blind text file: {rel}")

    for pf in png_files:
        rel = pf.relative_to(root).as_posix()
        try:
            chunks = inspect_png_chunks(pf)
            for ctype, payload in chunks:
                if ctype in DISALLOWED_PNG_METADATA_CHUNKS:
                    issues.append(f"Disallowed PNG metadata chunk {ctype!r} in {rel}")
                elif ctype not in ("IHDR", "IDAT", "IEND", "sRGB", "gAMA", "cHRM", "pHYs"):
                    low_bytes = payload.decode("latin-1", errors="ignore").lower()
                    for tok in sorted_tokens:
                        if tok in low_bytes:
                            issues.append(
                                f"Forbidden token {tok!r} in ancillary PNG chunk {ctype!r}: {rel}"
                            )
        except Exception as exc:
            issues.append(f"Corrupt PNG in blind pack {rel}: {exc}")

    return {
        "ok": len(issues) == 0,
        "blind_dir": str(root),
        "png_count": len(png_files),
        "text_file_count": len(text_files),
        "checked_forbidden_token_count": len(sorted_tokens),
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# Genuine matching 25-cell LivePortrait baseline generator
# ---------------------------------------------------------------------------


def _git_head_short(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True, timeout=5
        ).strip()
    except Exception:
        return "unknown"


def _encode_turn_mp4(frames_rgb_512: Sequence[np.ndarray], out_mp4: Path, fps: int = 30) -> dict[str, Any]:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        f"{EXPECTED_IMAGE_SIZE}x{EXPECTED_IMAGE_SIZE}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        for frame in frames_rgb_512:
            if frame.shape != (EXPECTED_IMAGE_SIZE, EXPECTED_IMAGE_SIZE, 3):
                raise ValueError(f"Expected 512x512 RGB turn frame, got {frame.shape}")
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg turn.mp4 encode failed with exit code {rc}")
    return {
        "path": str(out_mp4),
        "frames": len(frames_rgb_512),
        "fps": fps,
        "sha256": sha256_file(out_mp4),
        "size_bytes": int(out_mp4.stat().st_size),
    }


def generate_liveportrait_baseline(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    repo_root: Path = Path("."),
    out_dir: Path = DEFAULT_LIVEPORTRAIT_OUT,
    calibration_path: Path | None = None,
    device: str = "cuda",
    with_turn: bool = True,
    turn_frames: int = 91,
    analytic_fixture: bool = False,
) -> dict[str, Any]:
    """Generate the genuine 25-cell LivePortrait baseline following the shared artifact convention.

    Uses the approved fictional portrait (banana01-gemini-v1) and pinned LivePortrait weights
    unless `analytic_fixture=True` is explicitly passed for offline CPU unit testing.
    """
    from v3.portrait.calibrate import (
        AnalyticFixtureObserver,
        DenseFlowRegionObserver,
        calibrate_portrait,
    )
    from v3.portrait.contracts import (
        CalibrationPack,
        ControlState,
        EVIDENCE_FIXTURE_ANALYTIC,
        load_manifest,
        pose_bounds_from_manifest,
        run_preflight,
    )
    from v3.portrait.liveportrait_model import load_liveportrait_human_bundle
    from v3.portrait.render import (
        AnalyticFixtureRenderer,
        LivePortraitRenderer,
        build_synthetic_fixture_pack,
        load_vetted_character_pack,
    )

    repo_root = repo_root.resolve()
    manifest_abs = manifest_path if manifest_path.is_absolute() else repo_root / manifest_path
    manifest = load_manifest(manifest_abs)
    pose_bounds = pose_bounds_from_manifest(manifest)

    if analytic_fixture:
        pack = build_synthetic_fixture_pack(evidence_class=EVIDENCE_FIXTURE_ANALYTIC)
        renderer: LivePortraitRenderer | AnalyticFixtureRenderer = AnalyticFixtureRenderer(
            pose_bounds=pose_bounds
        )
        cache = renderer.prepare_source(pack.source_crop_512, pack.character_revision)
        calibration = calibrate_portrait(
            renderer,
            pack,
            observer=AnalyticFixtureObserver(renderer),
            pose_bounds=pose_bounds,
            max_latent_norm=1.5,
        )
        backend_label = "AnalyticFixtureRenderer (synthetic_cpu_test_only)"
        used_device = "cpu"
        weights_rev = "none_analytic_fixture"
        code_commit = "analytic_fixture"
        source_sha = "synthetic_fixture"
    else:
        import torch

        pf = run_preflight(manifest, repo_root, verify_weight_hashes=True)
        if not pf.ok_for_qualifying_run:
            raise RuntimeError(pf.format_failure())
        pack = load_vetted_character_pack(manifest, repo_root)
        used_device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        bundle = load_liveportrait_human_bundle(manifest, repo_root, device=used_device)
        renderer = LivePortraitRenderer(
            bundle,
            pose_bounds=pose_bounds,
            use_fp16=(used_device.startswith("cuda")),
            compile_models=False,
            evidence_class=pack.evidence_class,
        )
        cache = renderer.prepare_source(pack.source_crop_512, pack.character_revision)

        # Prefer verified existing calibration pack if it matches manifest directed_basis exactly
        calibration = None
        candidates_cal: list[Path] = []
        if calibration_path is not None:
            candidates_cal.append(
                calibration_path if calibration_path.is_absolute() else repo_root / calibration_path
            )
        else:
            candidates_cal.extend(repo_root / p for p in DEFAULT_CALIBRATION_CANDIDATES)
        for cp in candidates_cal:
            if not cp.is_file():
                continue
            try:
                loaded_cal = CalibrationPack.load(cp)
                loaded_cal.verify_revision(expected_character_revision=pack.character_revision)
                directed = manifest.get("directed_basis") or {}
                directed_ok = True
                for cname, vec in directed.items():
                    if cname in loaded_cal.control_names:
                        cidx = loaded_cal.control_names.index(cname)
                        max_d = max(
                            abs(float(a) - float(b))
                            for a, b in zip(loaded_cal.control_basis[cidx], vec, strict=True)
                        )
                        if max_d > 1e-6:
                            directed_ok = False
                            break
                if directed_ok:
                    calibration = loaded_cal
                    break
            except Exception:
                continue

        if calibration is None:
            calibration = calibrate_portrait(
                renderer,
                pack,
                observer=DenseFlowRegionObserver(pack.roi_anchors),
                pose_bounds=pose_bounds,
                probe_eps=0.025,
                lambda_leak=8.0,
                lambda_reg=1e-2,
                max_latent_norm=0.085,
                directed_basis=manifest.get("directed_basis"),
            )

        backend_label = "LivePortrait-Human (v3.portrait.render.LivePortraitRenderer)"
        weights_rev = str(manifest["portrait_model"]["weights_source"]["revision"])
        code_commit = str(manifest["portrait_model"]["code_reference"]["commit"])
        source_sha = str(manifest["character_pack"]["assets"]["source_portrait"]["sha256"])

    out_dir.mkdir(parents=True, exist_ok=True)
    grid_files_meta: dict[str, Any] = {}
    grid_render_ms: list[float] = []
    opaque_alpha = np.full((EXPECTED_IMAGE_SIZE, EXPECTED_IMAGE_SIZE, 1), 255, dtype=np.uint8)

    for expr in GRID_EXPRESSIONS:
        ctrl = LIVEPORTRAIT_GRID_CONTROLS[expr]
        for yaw in GRID_YAWS_DEG:
            state = ControlState(
                yaw_deg=float(yaw),
                pitch_deg=0.0,
                roll_deg=0.0,
                controls=ctrl,
                character_revision=pack.character_revision,
                basis_revision=calibration.basis_revision,
                label=f"{expr}_yaw_{yaw:+03d}",
            )
            reg = renderer.render_state(state, calibration, use_stitching=True, return_cpu_rgb=True)
            grid_render_ms.append(reg.render_ns / 1e6)
            rgba = np.concatenate([reg.rgb_512, opaque_alpha], axis=-1)
            rel = grid_cell_relpath(expr, yaw)
            fmeta = write_clean_png(out_dir / rel, rgba)
            grid_files_meta[rel.as_posix()] = {
                "expression": expr,
                "yaw_deg": yaw,
                "controls": dict(ctrl),
                "render_ms": round(reg.render_ns / 1e6, 3),
                "sha256": fmeta["sha256"],
                "size_bytes": fmeta["size_bytes"],
            }

    # Optional fixed-expression smooth yaw sweep turn.mp4 (-12 -> +12 -> -12 deg at neutral)
    turn_info: dict[str, Any] | None = None
    turn_render_ms: list[float] = []
    if with_turn and turn_frames >= 5:
        turn_rgb_frames: list[np.ndarray] = []
        turn_meta_frames: list[dict[str, Any]] = []
        for fi in range(turn_frames):
            # Smooth cosine cycle: starts at 0 -> +12 -> 0 -> -12 -> 0 so frontal reference is at frame 0
            phase = 2.0 * math.pi * (fi / float(max(turn_frames - 1, 1)))
            yaw_f = 12.0 * math.sin(phase)
            st = ControlState(
                yaw_deg=float(yaw_f),
                pitch_deg=0.0,
                roll_deg=0.0,
                controls={},
                character_revision=pack.character_revision,
                basis_revision=calibration.basis_revision,
                frame_id=fi,
                label="fixed_neutral_yaw_sweep",
            )
            reg = renderer.render_state(st, calibration, use_stitching=True, return_cpu_rgb=True)
            turn_render_ms.append(reg.render_ns / 1e6)
            turn_rgb_frames.append(reg.rgb_512)
            turn_meta_frames.append(
                {
                    "frame_id": fi,
                    "yaw_deg": round(float(yaw_f), 4),
                    "pitch_deg": 0.0,
                    "roll_deg": 0.0,
                    "expression": "neutral",
                }
            )
        turn_mp4_path = out_dir / "turn.mp4"
        turn_info = _encode_turn_mp4(turn_rgb_frames, turn_mp4_path, fps=30)
        turn_meta_path = out_dir / "turn_meta.json"
        turn_meta_path.write_text(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "expression": "neutral",
                    "fps": 30,
                    "calibrated_3d_anchors_available": False,
                    "reason_no_3d_anchors": (
                        "LivePortrait is a 2D neural image warper without a calibrated 3D rigid "
                        "head mesh/camera projection; turn.mp4 supplies 2D apparent-motion baseline only."
                    ),
                    "frames": turn_meta_frames,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        turn_info["turn_meta_path"] = str(turn_meta_path)

    def _ms_summary(vals: Sequence[float]) -> dict[str, float]:
        if not vals:
            return {"p50": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "p50": round(float(np.percentile(arr, 50)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "max": round(float(np.max(arr)), 3),
            "mean": round(float(np.mean(arr)), 3),
        }

    run_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "candidate_id": out_dir.name,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evidence_class": pack.evidence_class,
        "backend": backend_label,
        "revision": {
            "git_head": _git_head_short(repo_root),
            "liveportrait_code_commit": code_commit,
            "liveportrait_weights_revision": weights_rev,
            "basis_revision": calibration.basis_revision,
        },
        "character_id": pack.character_id,
        "character_revision": pack.character_revision,
        "source_portrait_sha256": source_sha,
        "input_view_mode": "single_view_approved_frontal_still",
        "view_count": 1,
        "synthesized_reference_views_used": False,
        "dimensions": {
            "width": EXPECTED_IMAGE_SIZE,
            "height": EXPECTED_IMAGE_SIZE,
            "channels": EXPECTED_CHANNELS,
            "pixel_format": "RGBA8_sRGB_straight_alpha",
            "square": True,
        },
        "pose_convention": {
            "frame": "right_handed_camera_space",
            "yaw_positive": EXPECTED_YAW_CONVENTION,
            "pitch_positive": "chin_down",
            "roll_positive": "clockwise_in_image",
            "rotation_applied_once": True,
            "grid_yaws_deg": list(GRID_YAWS_DEG),
            "grid_expressions": list(GRID_EXPRESSIONS),
        },
        "alpha_convention": {
            "straight_alpha": True,
            "alpha_semantics": "opaque_native_rgb_no_predicted_matte",
            "fake_mask_used": False,
            "note": (
                "LivePortrait natively outputs opaque 512x512 RGB including the warped room "
                "background without a per-frame alpha channel. Alpha is stored as uniform 255 "
                "rather than fabricating a static mask."
            ),
        },
        "camera_and_framing": {
            "crop_center_xy_px": [pack.crop_transform.center_x, pack.crop_transform.center_y],
            "crop_size_px": pack.crop_transform.crop_size_px,
            "source_720p_face_height_px": pack.face_height_px,
            "rotation_deg": pack.crop_transform.rotation_deg,
            "calibrated_3d_camera": False,
        },
        "frame_count": {
            "grid_cells": len(grid_files_meta),
            "turn_frames": turn_info["frames"] if turn_info else 0,
            "take_frames": 0,
        },
        "timing_boundaries": {
            "device": used_device,
            "measured_boundary": "isolated_512x512_render_state_only_with_cached_source_features",
            "excludes": [
                "720p_whole_shot_compositing",
                "nvenc_live_pacing",
                "tts_gpu_coload",
                "livekit_transport",
                "browser_presentation",
            ],
            "source_feature_extract_ms": round(cache.extract_ns / 1e6, 3),
            "grid_render_ms": _ms_summary(grid_render_ms),
            "turn_render_ms": _ms_summary(turn_render_ms) if turn_render_ms else None,
            "memory_mib": renderer.memory_stats_mib(),
        },
        "limitations": [
            "2D image-space neural warping baseline; does not expose a calibrated 3D rigid mesh or camera projection for 3D anchor-slip measurement.",
            "No native per-frame alpha matte predicted; stored with uniform opaque alpha=255 (no fake mask).",
            "Isolated per-cell render timings do not establish 30 fps co-loaded streaming headroom.",
            "Grid outputs and landmark checks do not constitute human visual quality approval.",
        ],
        "files": {
            "grid": grid_files_meta,
            "turn_mp4": turn_info,
        },
    }
    (out_dir / "run.json").write_text(json.dumps(run_payload, indent=2) + "\n", encoding="utf-8")
    return run_payload


# ---------------------------------------------------------------------------
# End-to-end Phase A comparison harness
# ---------------------------------------------------------------------------


def _format_missing_inputs_markdown(
    missing_inputs: Sequence[Mapping[str, Any]],
    validations: Sequence[CandidateValidation],
) -> str:
    lines = [
        "# Phase A Gaussian Comparison — Input Availability Report",
        "",
        "| Candidate | Status | Valid Grid Cells | `run.json` | Turn Clip | Calibrated Anchors |",
        "| --- | --- | ---: | --- | --- | --- |",
    ]
    for v in validations:
        lines.append(
            f"| `{v.candidate_id}` | `{v.status}` | {v.valid_grid_cells}/{v.expected_grid_cells} | "
            f"{'present' if v.run_json_present else 'missing'} | "
            f"{'yes' if v.turn_video_path else 'no'} | "
            f"{'yes' if v.turn_anchors_path else 'no'} |"
        )
    lines.append("")
    if not missing_inputs:
        lines.append("All checked candidates satisfy the shared 25-cell artifact convention.")
        return "\n".join(lines) + "\n"

    lines.append("## Missing or Incomplete Inputs")
    lines.append("")
    for item in missing_inputs:
        lines.append(f"### `{item['candidate_id']}` ({item['status']})")
        lines.append("")
        lines.append(f"- Expected directory: `{item['expected_dir']}`")
        lines.append(
            f"- Valid grid cells: {item['valid_grid_cells']}/{item['expected_grid_cells']} "
            f"(missing: {item['missing_cell_count']}, invalid: {len(item['invalid_cells'])})"
        )
        if not item["run_json_present"]:
            lines.append("- `run.json`: missing")
        elif item["missing_run_json_fields"]:
            lines.append(
                f"- Missing `run.json` fields: {', '.join(item['missing_run_json_fields'])}"
            )
        if item["invalid_cells"]:
            lines.append("- Invalid cells:")
            for cell, errs in sorted(item["invalid_cells"].items()):
                lines.append(f"  - `{cell}`: {', '.join(errs)}")
        if item["warnings"]:
            lines.append(f"- Warnings: {', '.join(item['warnings'])}")
        lines.append("")
    return "\n".join(lines) + "\n"


def run_gaussian_review(
    *,
    gaussian_root: Path = DEFAULT_GAUSSIAN_ROOT,
    out_dir: Path = DEFAULT_REVIEW_OUT,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    repo_root: Path = Path("."),
    candidate_ids: Sequence[str] | None = None,
    expected_candidates: Sequence[str] = EXPECTED_PHASE_A_CANDIDATES,
    analyzer: FaceAnalyzer | None = None,
    landmarker_path: Path = DEFAULT_LANDMARKER_PATH,
    seed: int = 20261229,
    max_turn_frames: int | None = None,
) -> dict[str, Any]:
    """Run the complete CPU-friendly Phase A comparison harness across all available candidates."""
    t_start = time.perf_counter()
    repo_root = repo_root.resolve()
    manifest_abs = manifest_path if manifest_path.is_absolute() else repo_root / manifest_path

    expected_char_rev: str | None = None
    if manifest_abs.is_file():
        try:
            expected_char_rev = str(
                json.loads(manifest_abs.read_text(encoding="utf-8")).get("character_revision", "")
            ) or None
        except Exception:
            expected_char_rev = None

    validations, missing_inputs = discover_candidates(
        gaussian_root,
        candidate_ids=candidate_ids,
        expected_candidates=expected_candidates,
        expected_character_revision=expected_char_rev,
        exclude_dirs=(out_dir.name, "review"),
    )

    backdrop_rgb = load_approved_plate_crop(manifest_abs, repo_root)
    backdrop_source = "approved_banana01_plate_512_crop" if backdrop_rgb is not None else "neutral_gray_136"
    if backdrop_rgb is None:
        backdrop_rgb = make_neutral_backdrop(EXPECTED_IMAGE_SIZE, gray=136)

    approved_src_crop, approved_src_meta = load_approved_source_crop(manifest_abs, repo_root)

    owns_analyzer = analyzer is None
    if owns_analyzer:
        lm_abs = landmarker_path if landmarker_path.is_absolute() else repo_root / landmarker_path
        analyzer = MediaPipeFaceAnalyzer(lm_abs)
    assert analyzer is not None

    try:
        reference_metrics: dict[str, Any] | None = None
        if approved_src_crop is not None:
            ref_det = analyzer.analyze_rgb(approved_src_crop)
            reference_metrics = measure_face_landmarks(ref_det, approved_src_crop)

        candidates_rgba: dict[str, dict[str, dict[int, np.ndarray]]] = {}
        candidates_metrics: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}
        candidate_reports: dict[str, Any] = {}
        complete_candidate_ids: list[str] = []
        renderable_candidate_ids: list[str] = []

        for val in validations:
            cid = val.candidate_id
            cdir = Path(val.candidate_dir)
            cell_rgba_map: dict[str, dict[int, np.ndarray]] = {e: {} for e in GRID_EXPRESSIONS}
            cell_metrics_map: dict[str, dict[int, dict[str, Any]]] = {e: {} for e in GRID_EXPRESSIONS}
            detection_failures: list[dict[str, Any]] = []
            valid_detections = 0

            if val.valid_grid_cells > 0:
                renderable_candidate_ids.append(cid)
                for expr in GRID_EXPRESSIONS:
                    for yaw in GRID_YAWS_DEG:
                        rel_s = grid_cell_relpath(expr, yaw).as_posix()
                        if rel_s not in val.valid_cell_info:
                            continue
                        rgba, _ = read_png_strict_rgba(cdir / rel_s)
                        if rgba is None:
                            continue
                        cell_rgba_map[expr][yaw] = rgba
                        # Composite straight-alpha over matched clean backdrop for face detection
                        rgb_comp = composite_straight_alpha_linear(rgba, backdrop_rgb)
                        det = analyzer.analyze_rgb(rgb_comp)
                        meas = measure_face_landmarks(det, rgb_comp)
                        cell_metrics_map[expr][yaw] = meas
                        if meas["detected"]:
                            valid_detections += 1
                        else:
                            detection_failures.append(
                                {
                                    "cell": rel_s,
                                    "expression": expr,
                                    "yaw_deg": yaw,
                                    "reason": meas["failure_reason"],
                                }
                            )

                candidates_rgba[cid] = cell_rgba_map
                candidates_metrics[cid] = cell_metrics_map

            if val.status in ("complete_valid", "complete_with_warnings"):
                complete_candidate_ids.append(cid)

            yaw_checks = (
                {
                    expr: evaluate_yaw_convention(cell_metrics_map[expr])
                    for expr in GRID_EXPRESSIONS
                }
                if val.valid_grid_cells > 0
                else {}
            )
            framing_eval = (
                evaluate_framing(cell_metrics_map, reference_metrics)
                if val.valid_grid_cells > 0
                else {"status": "no_valid_cells", "neutral_frontal_detected": False}
            )
            expr_semantics = (
                evaluate_expression_semantics(cell_metrics_map)
                if val.valid_grid_cells > 0
                else {
                    "checks": {},
                    "apparent_constancy_across_yaws": {},
                    "proxy_only_not_quality_pass": True,
                }
            )

            turn_diag: dict[str, Any]
            if val.turn_video_path is not None:
                turn_diag = analyze_turn_video(
                    Path(val.turn_video_path),
                    analyzer,
                    anchors_path=Path(val.turn_anchors_path) if val.turn_anchors_path else None,
                    turn_meta_path=Path(val.turn_meta_path) if val.turn_meta_path else None,
                    max_frames=max_turn_frames,
                )
                inv_cam_path = cdir / "turn_inverse_camera.mp4"
                if inv_cam_path.is_file():
                    turn_diag["inverse_camera_comparison"] = compare_rigid_head_vs_inverse_camera(
                        Path(val.turn_video_path),
                        inv_cam_path,
                        analyzer,
                        max_frames=max_turn_frames,
                    )
            else:
                turn_diag = {
                    "available": False,
                    "reason": "No optional turn.mp4 provided for this candidate.",
                }

            candidate_reports[cid] = {
                "validation": asdict(val),
                "detection_summary": {
                    "valid_grid_cells_tested": val.valid_grid_cells,
                    "valid_face_detections": valid_detections,
                    "detection_failure_count": len(detection_failures),
                    "detection_failure_rate": round(
                        len(detection_failures) / max(val.valid_grid_cells, 1), 4
                    )
                    if val.valid_grid_cells > 0
                    else None,
                    "detection_failures": detection_failures,
                },
                "yaw_convention_checks": yaw_checks,
                "framing_evaluation": framing_eval,
                "expression_semantics": expr_semantics,
                "turn_diagnostics": turn_diag,
                "per_cell_metrics": {
                    expr: {f"{yaw:+03d}": m for yaw, m in sorted(y_map.items())}
                    for expr, y_map in cell_metrics_map.items()
                }
                if val.valid_grid_cells > 0
                else {},
            }

        # Build private unblinded sheets + strictly anonymized blind pack
        private_dir = out_dir / "private"
        blind_dir = out_dir / "blind"
        private_dir.mkdir(parents=True, exist_ok=True)
        blind_dir.mkdir(parents=True, exist_ok=True)

        labeled_sheets = render_labeled_contact_sheets(
            candidates_rgba,
            candidates_metrics,
            renderable_candidate_ids,
            backdrop_rgb,
            private_dir / "contact_sheets",
        )

        # Include only complete candidates in the blind comparison pack (never mix incomplete stubs)
        pending_count = sum(
            1 for v in validations if v.status in ("missing", "incomplete")
        )
        condition_key = build_blind_review_pack(
            candidates_rgba,
            candidates_metrics,
            complete_candidate_ids,
            backdrop_rgb,
            blind_dir,
            seed=seed,
            pending_candidate_count=pending_count,
        )
        (private_dir / "condition_key.json").write_text(
            json.dumps(condition_key, indent=2) + "\n", encoding="utf-8"
        )

        # Collect dynamic forbidden tokens from all candidate IDs, backends, and revisions
        # without adding generic English rubric words (like "portrait" or "render").
        generic_rubric_words = {
            "render",
            "renderer",
            "portrait",
            "human",
            "model",
            "head",
            "face",
            "normal",
            "option",
            "frame",
            "panel",
            "expression",
            "neutral",
            "blink",
            "seal",
            "open",
            "round",
            "synthetic",
            "test",
            "only",
        }
        extra_forbidden: list[str] = [str(seed)]
        for v in validations:
            extra_forbidden.append(v.candidate_id)
            if v.run_json_present:
                for k in ("backend", "character_revision"):
                    val_s = v.run_json.get(k)
                    if isinstance(val_s, str) and val_s.strip():
                        extra_forbidden.append(val_s.strip())
                        for tok in re.findall(r"[A-Za-z0-9_-]{4,}", val_s):
                            if tok.lower() not in generic_rubric_words:
                                extra_forbidden.append(tok)
                rev = v.run_json.get("revision")
                if isinstance(rev, Mapping):
                    for rv in rev.values():
                        if isinstance(rv, str) and len(rv) >= 6 and rv.lower() not in generic_rubric_words:
                            extra_forbidden.append(rv)
                elif isinstance(rev, str) and len(rev) >= 6 and rev.lower() not in generic_rubric_words:
                    extra_forbidden.append(rev)

        privacy_audit = verify_blind_output_privacy(
            blind_dir, extra_forbidden_tokens=extra_forbidden
        )

        missing_md_path = private_dir / "missing_inputs.md"
        missing_md_path.write_text(
            _format_missing_inputs_markdown(missing_inputs, validations), encoding="utf-8"
        )

        cross_summary: list[dict[str, Any]] = []
        for v in validations:
            cr = candidate_reports[v.candidate_id]
            neu_yaw = cr["yaw_convention_checks"].get("neutral", {})
            framing = cr["framing_evaluation"]
            sem_checks = cr["expression_semantics"].get("checks", {})
            tdiag = cr["turn_diagnostics"]
            cross_summary.append(
                {
                    "candidate_id": v.candidate_id,
                    "status": v.status,
                    "backend": v.run_json.get("backend"),
                    "input_view_mode": v.input_view_provenance.get("input_view_mode"),
                    "view_count": v.input_view_provenance.get("view_count"),
                    "valid_grid_cells": v.valid_grid_cells,
                    "valid_face_detections": cr["detection_summary"]["valid_face_detections"],
                    "alpha_mode": v.alpha_summary.get("alpha_mode"),
                    "neutral_yaw_status": neu_yaw.get("status"),
                    "neutral_yaw_realized_span_deg": neu_yaw.get("realized_yaw_span_deg"),
                    "framing_status": framing.get("status"),
                    "framing_eye_span_ratio_vs_ref": (
                        (framing.get("vs_approved_source_crop") or {}).get(
                            "eye_span_ratio_vs_reference"
                        )
                    ),
                    "semantic_statuses": {k: val_s.get("status") for k, val_s in sem_checks.items()},
                    "turn_apparent_2d_available": bool(
                        (tdiag.get("apparent_motion_2d") or {}).get("available", False)
                    ),
                    "turn_calibrated_3d_slip_available": bool(
                        (tdiag.get("calibrated_anchor_reprojection") or {}).get("available", False)
                    ),
                }
            )

        report: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "elapsed_s": round(time.perf_counter() - t_start, 3),
            "analyzer_backend": analyzer.backend_name,
            "gaussian_root": str(gaussian_root),
            "out_dir": str(out_dir),
            "backdrop_source": backdrop_source,
            "approved_source_reference": {
                "meta": approved_src_meta,
                "metrics": reference_metrics,
            },
            "expected_phase_a_candidates": list(expected_candidates),
            "complete_candidates": complete_candidate_ids,
            "renderable_candidates": renderable_candidate_ids,
            "cross_candidate_summary": cross_summary,
            "missing_inputs": missing_inputs,
            "candidates": candidate_reports,
            "artifacts": {
                "private_dir": str(private_dir),
                "blind_dir": str(blind_dir),
                "condition_key_json": str(private_dir / "condition_key.json"),
                "missing_inputs_md": str(missing_md_path),
                "labeled_contact_sheets": labeled_sheets,
            },
            "blind_privacy_audit": privacy_audit,
            "gates": {
                "phase_a_all_candidates_present": (
                    "READY_FOR_HUMAN_BLIND_REVIEW"
                    if not missing_inputs and len(complete_candidate_ids) >= len(expected_candidates)
                    else "INCOMPLETE_MISSING_CANDIDATES"
                ),
                "human_visual_gate": "OPEN_REQUIRES_HUMAN_BLIND_REVIEW",
                "proxies_are_not_quality_pass": True,
                "blind_privacy_hygiene": "PASS" if privacy_audit["ok"] else "FAIL",
            },
        }
        (private_dir / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        return report
    finally:
        if owns_analyzer and hasattr(analyzer, "close"):
            analyzer.close()


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="V3 Phase A Gaussian vs LivePortrait comparison harness & baseline generator."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_lp = sub.add_parser(
        "generate-liveportrait",
        help="Generate the genuine 25-cell LivePortrait baseline under v3/artifacts/gaussian/liveportrait.",
    )
    p_lp.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    p_lp.add_argument("--repo-root", type=Path, default=Path("."))
    p_lp.add_argument("--out-dir", type=Path, default=DEFAULT_LIVEPORTRAIT_OUT)
    p_lp.add_argument("--calibration", type=Path, default=None)
    p_lp.add_argument("--device", default="cuda")
    p_lp.add_argument("--no-turn", action="store_true")
    p_lp.add_argument("--turn-frames", type=int, default=91)
    p_lp.add_argument("--analytic-fixture", action="store_true")

    p_rev = sub.add_parser(
        "review",
        help="Validate available Gaussian/LivePortrait grids, measure yaw/framing/semantics, and emit sheets & blind pack.",
    )
    p_rev.add_argument("--gaussian-root", type=Path, default=DEFAULT_GAUSSIAN_ROOT)
    p_rev.add_argument("--out-dir", type=Path, default=DEFAULT_REVIEW_OUT)
    p_rev.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    p_rev.add_argument("--repo-root", type=Path, default=Path("."))
    p_rev.add_argument("--candidates", nargs="*", default=None)
    p_rev.add_argument("--landmarker", type=Path, default=DEFAULT_LANDMARKER_PATH)
    p_rev.add_argument("--seed", type=int, default=20261229)
    p_rev.add_argument("--max-turn-frames", type=int, default=None)

    p_priv = sub.add_parser(
        "check-privacy",
        help="Verify zero leaked backend names, paths, or PNG metadata chunks in a blind output directory.",
    )
    p_priv.add_argument("blind_dir", type=Path)
    p_priv.add_argument("--extra-forbidden", nargs="*", default=())

    args = parser.parse_args(argv)

    if args.command == "generate-liveportrait":
        payload = generate_liveportrait_baseline(
            manifest_path=args.manifest,
            repo_root=args.repo_root,
            out_dir=args.out_dir,
            calibration_path=args.calibration,
            device=args.device,
            with_turn=(not args.no_turn),
            turn_frames=args.turn_frames,
            analytic_fixture=args.analytic_fixture,
        )
        print(
            json.dumps(
                {
                    "candidate_id": payload["candidate_id"],
                    "evidence_class": payload["evidence_class"],
                    "character_revision": payload["character_revision"],
                    "frame_count": payload["frame_count"],
                    "timing_boundaries": payload["timing_boundaries"],
                    "out_dir": str(args.out_dir),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "review":
        report = run_gaussian_review(
            gaussian_root=args.gaussian_root,
            out_dir=args.out_dir,
            manifest_path=args.manifest,
            repo_root=args.repo_root,
            candidate_ids=args.candidates,
            landmarker_path=args.landmarker,
            seed=args.seed,
            max_turn_frames=args.max_turn_frames,
        )
        summary = {
            "complete_candidates": report["complete_candidates"],
            "missing_candidates": [m["candidate_id"] for m in report["missing_inputs"]],
            "gates": report["gates"],
            "blind_privacy_audit_ok": report["blind_privacy_audit"]["ok"],
            "report_json": str(Path(args.out_dir) / "private" / "report.json"),
            "missing_inputs_md": report["artifacts"]["missing_inputs_md"],
            "blind_dir": report["artifacts"]["blind_dir"],
        }
        print(json.dumps(summary, indent=2))
        return 0 if report["blind_privacy_audit"]["ok"] else 2

    if args.command == "check-privacy":
        res = verify_blind_output_privacy(
            args.blind_dir, extra_forbidden_tokens=args.extra_forbidden
        )
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 2

    return 1


if __name__ == "__main__":
    raise SystemExit(_main())
