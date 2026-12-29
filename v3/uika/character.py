"""Approved V3 character crop and matte preparation for UIKA without external detectors."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from .safety import UIKASafetyError, verify_file_sha256


@dataclass(frozen=True)
class PreparedCharacterInput:
    """Verified UIKA reference tensors and provenance derived from the approved V3 still."""

    character_id: str
    character_revision: str
    source_image_path: str
    source_image_sha256: str
    source_matte_path: str
    source_matte_sha256: str
    crop_bbox_xyxy: tuple[int, int, int, int]
    mask_threshold: float
    background_color: float
    source_size: int
    patch_size: int
    image_tensor: torch.Tensor  # [1, 1, 3, H, W] float32 in [0, 1]
    mask_tensor: torch.Tensor   # [1, 1, 1, H, W] float32 in [0, 1]
    preview_rgb_u8: np.ndarray  # [H, W, 3] uint8 sRGB
    preview_mask_u8: np.ndarray # [H, W] uint8


def _pad_to_square(
    rgb: np.ndarray,
    mask: np.ndarray,
    background_color: float,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = rgb.shape[:2]
    if height == width:
        return rgb, mask
    target_size = max(height, width)
    pad_top = (target_size - height) // 2
    pad_bottom = target_size - height - pad_top
    pad_left = (target_size - width) // 2
    pad_right = target_size - width - pad_left
    rgb_pad = np.pad(
        rgb,
        pad_width=((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
        mode="constant",
        constant_values=background_color,
    )
    mask_pad = np.pad(
        mask,
        pad_width=((pad_top, pad_bottom), (pad_left, pad_right)),
        mode="constant",
        constant_values=0.0,
    )
    return rgb_pad, mask_pad


def _center_crop_according_to_mask(
    rgb: np.ndarray,
    mask: np.ndarray,
    *,
    aspect_standard: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.where(mask > 0.0)
    if len(xs) / max(mask.size, 1) < 0.01:
        raise UIKASafetyError("Character reference mask is near-empty before crop")
    x_min, x_max = int(np.min(xs)), int(np.max(xs))
    y_min, y_max = int(np.min(ys)), int(np.max(ys))

    center_x = rgb.shape[1] // 2
    center_y = rgb.shape[0] // 2

    half_w = max(abs(center_x - x_min), abs(center_x - x_max), 1)
    half_h = max(abs(center_y - y_min), abs(center_y - y_max), 1)

    if half_h / half_w >= aspect_standard:
        half_w = round(half_h / aspect_standard)
    else:
        half_h = round(half_w * aspect_standard)

    half_h = min(max(half_h, 1), center_y)
    half_w = min(max(half_w, 1), center_x)

    top = center_y - half_h
    left = center_x - half_w
    return (
        rgb[top : top + 2 * half_h, left : left + 2 * half_w],
        mask[top : top + 2 * half_h, left : left + 2 * half_w],
    )


def preprocess_crop_and_matte_for_uika(
    rgb_f32: np.ndarray,
    matte_f32: np.ndarray,
    *,
    source_size: int = 512,
    patch_size: int = 16,
    mask_threshold: float = 0.7,
    background_color: float = 1.0,
    center_crop_to_mask: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    """Mirror UIKA's reference preprocessing using a pre-verified crop and alpha matte."""
    if rgb_f32.ndim != 3 or rgb_f32.shape[2] != 3:
        raise ValueError(f"Expected rgb_f32 [H, W, 3], got {rgb_f32.shape}")
    if matte_f32.ndim != 2 or matte_f32.shape != rgb_f32.shape[:2]:
        raise ValueError(f"Matte shape {matte_f32.shape} does not match RGB {rgb_f32.shape[:2]}")

    mask_bin = (matte_f32 > float(mask_threshold)).astype(np.float32)
    if float(mask_bin.mean()) < 0.01:
        raise UIKASafetyError("Character reference mask is near-empty after thresholding")

    # Match UIKA reference.py: composite foreground over background_color (default 1.0 white).
    rgb_comp = rgb_f32 * mask_bin[:, :, None] + float(background_color) * (1.0 - mask_bin[:, :, None])
    rgb_sq, mask_sq = _pad_to_square(rgb_comp, mask_bin, float(background_color))
    if center_crop_to_mask:
        rgb_sq, mask_sq = _center_crop_according_to_mask(rgb_sq, mask_sq, aspect_standard=1.0)

    target_size = round(source_size / patch_size) * patch_size
    rgb_res = cv2.resize(rgb_sq, dsize=(target_size, target_size), interpolation=cv2.INTER_AREA)
    mask_res = cv2.resize(mask_sq, dsize=(target_size, target_size), interpolation=cv2.INTER_AREA)

    image_tensor = torch.from_numpy(rgb_res).float().permute(2, 0, 1).unsqueeze(0).unsqueeze(0)
    mask_tensor = (
        torch.from_numpy(mask_res[:, :, None]).float().permute(2, 0, 1).unsqueeze(0).unsqueeze(0)
    )
    preview_rgb = np.clip(np.rint(rgb_res * 255.0), 0, 255).astype(np.uint8)
    preview_mask = np.clip(np.rint(mask_res * 255.0), 0, 255).astype(np.uint8)
    return image_tensor, mask_tensor, preview_rgb, preview_mask


def load_approved_character_for_uika(
    manifest_path: Path,
    *,
    repo_root: Path | None = None,
    crop_scale: float = 1.0,
    source_size: int = 512,
    patch_size: int = 16,
    mask_threshold: float = 0.7,
    background_color: float = 1.0,
    center_crop_to_mask: bool = True,
) -> PreparedCharacterInput:
    """Load and SHA-256 verify the approved V3 fictional adult crop + matte for UIKA.

    Avoids loading third-party VGGHead TorchScript or StyleMatte pickle checkpoints by
    using the manifest's vetted master-720.png, alpha.png, and face_crop_transform.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("vetted_by_human", False):
        raise UIKASafetyError(
            f"Character manifest is not human-vetted: {manifest_path}"
        )

    root = repo_root or Path.cwd()
    pack = manifest["character_pack"]
    local_root = root / pack["local_root"]
    assets: dict[str, Any] = pack["assets"]

    portrait_spec = assets["source_portrait"]
    matte_spec = assets["subject_matte"]
    crop_spec = assets["face_crop_transform"]

    portrait_path = local_root / portrait_spec["path"]
    matte_path = local_root / matte_spec["path"]

    verify_file_sha256(
        portrait_path,
        portrait_spec["sha256"],
        label="approved source_portrait",
    )
    verify_file_sha256(
        matte_path,
        matte_spec["sha256"],
        label="approved subject_matte",
    )

    rgb_u8 = np.asarray(Image.open(portrait_path).convert("RGB"), dtype=np.uint8)
    matte_raw = cv2.imread(str(matte_path), cv2.IMREAD_UNCHANGED)
    if matte_raw is None:
        raise UIKASafetyError(f"Failed to read subject matte: {matte_path}")
    if matte_raw.ndim == 3:
        matte_raw = matte_raw[:, :, 0]
    if matte_raw.dtype == np.uint16:
        matte_f32 = matte_raw.astype(np.float32) / 65535.0
    else:
        matte_f32 = matte_raw.astype(np.float32) / 255.0

    h, w = rgb_u8.shape[:2]
    if matte_f32.shape != (h, w):
        raise UIKASafetyError(
            f"Matte dimensions {matte_f32.shape} != portrait {(h, w)}"
        )

    cx, cy = [float(v) for v in crop_spec["center_xy_px"]]
    base_size = float(crop_spec["crop_size_px"])
    side = base_size * float(crop_scale)
    half = side * 0.5

    x0 = max(0, int(np.floor(cx - half)))
    y0 = max(0, int(np.floor(cy - half)))
    x1 = min(w, int(np.ceil(cx + half)))
    y1 = min(h, int(np.ceil(cy + half)))
    if x1 <= x0 or y1 <= y0:
        raise UIKASafetyError(f"Empty character crop bbox: {(x0, y0, x1, y1)}")

    rgb_crop = rgb_u8[y0:y1, x0:x1].astype(np.float32) / 255.0
    matte_crop = matte_f32[y0:y1, x0:x1]

    image_tensor, mask_tensor, preview_rgb, preview_mask = preprocess_crop_and_matte_for_uika(
        rgb_crop,
        matte_crop,
        source_size=source_size,
        patch_size=patch_size,
        mask_threshold=mask_threshold,
        background_color=background_color,
        center_crop_to_mask=center_crop_to_mask,
    )

    return PreparedCharacterInput(
        character_id=str(manifest["character_id"]),
        character_revision=str(manifest["character_revision"]),
        source_image_path=str(portrait_path),
        source_image_sha256=str(portrait_spec["sha256"]),
        source_matte_path=str(matte_path),
        source_matte_sha256=str(matte_spec["sha256"]),
        crop_bbox_xyxy=(x0, y0, x1, y1),
        mask_threshold=float(mask_threshold),
        background_color=float(background_color),
        source_size=int(source_size),
        patch_size=int(patch_size),
        image_tensor=image_tensor,
        mask_tensor=mask_tensor,
        preview_rgb_u8=preview_rgb,
        preview_mask_u8=preview_mask,
    )
