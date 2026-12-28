"""Portrait rendering engine with fixed source feature caching and safe GPU/CPU execution."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import torch
import torch.nn.utils as nn_utils

from .contracts import (
    ALL_CONTROL_NAMES,
    CalibrationPack,
    ControlState,
    EVIDENCE_FIXTURE_ANALYTIC,
    EVIDENCE_FIXTURE_REAL_WEIGHTS,
    EVIDENCE_VETTED_REAL,
    MOVING_REGION_SIZE,
    OBSERVATION_CHANNELS,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PoseBounds,
    PreflightError,
    RevisionMismatchError,
    enforce_control_priorities,
    load_manifest,
    pose_bounds_from_manifest,
    run_preflight,
)
from .liveportrait_model import (
    LivePortraitHumanBundle,
    headpose_pred_to_degree,
    load_liveportrait_human_bundle,
    transform_keypoint,
)


@dataclass(frozen=True)
class FaceCropTransform:
    """Similarity placement of the 512x512 moving region inside 1280x720."""

    center_x: float = 640.0
    center_y: float = 290.0
    crop_size_px: float = 512.0
    rotation_deg: float = 0.0

    def top_left(self) -> tuple[int, int]:
        half = self.crop_size_px * 0.5
        return int(round(self.center_x - half)), int(round(self.center_y - half))


@dataclass(frozen=True)
class ROIAnchors:
    """Anatomical anchor points in 512x512 moving-region pixel coordinates."""

    left_eye: tuple[float, float] = (196.0, 212.0)
    right_eye: tuple[float, float] = (316.0, 212.0)
    left_brow: tuple[float, float] = (196.0, 174.0)
    right_brow: tuple[float, float] = (316.0, 174.0)
    nose_tip: tuple[float, float] = (256.0, 272.0)
    mouth_center: tuple[float, float] = (256.0, 342.0)
    mouth_left: tuple[float, float] = (212.0, 342.0)
    mouth_right: tuple[float, float] = (300.0, 342.0)
    chin: tuple[float, float] = (256.0, 412.0)
    left_cheek: tuple[float, float] = (176.0, 294.0)
    right_cheek: tuple[float, float] = (336.0, 294.0)
    hairline_top: tuple[float, float] = (256.0, 96.0)
    left_ear: tuple[float, float] = (118.0, 248.0)
    right_ear: tuple[float, float] = (394.0, 248.0)


@dataclass
class CharacterSourcePack:
    """Immutable source images and masks for one fixed portrait."""

    character_id: str
    character_revision: str
    evidence_class: str
    source_portrait_720p: np.ndarray   # (720, 1280, 3) uint8 sRGB
    clean_backdrop_720p: np.ndarray    # (720, 1280, 3) uint8 sRGB
    subject_matte_720p: np.ndarray     # (720, 1280) float32 in [0, 1]
    source_crop_512: np.ndarray        # (512, 512, 3) uint8 sRGB
    hairline_alpha_512: np.ndarray     # (512, 512) float32 in [0, 1]
    face_blend_mask_512: np.ndarray    # (512, 512) float32 in [0, 1]
    crop_transform: FaceCropTransform
    roi_anchors: ROIAnchors
    shoulder_anchors: dict[str, tuple[float, float]]
    face_height_px: float


def _build_default_face_blend_mask(size: int = MOVING_REGION_SIZE) -> np.ndarray:
    """Temporally stable elliptical-neck feather mask inside the 512x512 moving region."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size * 0.5, size * 0.48
    rx, ry = size * 0.37, size * 0.42
    # Slightly narrower around lower neck so collar seams stay stable.
    lower_factor = np.clip((yy - size * 0.62) / (size * 0.38), 0.0, 1.0)
    eff_rx = rx * (1.0 - 0.22 * lower_factor)
    dist = np.sqrt(((xx - cx) / eff_rx) ** 2 + ((yy - cy) / ry) ** 2)
    # Smooth C2 cosine feather between r=0.78 and r=0.98
    t = np.clip((dist - 0.78) / 0.20, 0.0, 1.0)
    mask = 0.5 * (1.0 + np.cos(math.pi * t))
    return mask.astype(np.float32)


def _draw_parametric_face_512(
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    obs: np.ndarray | None = None,
    size: int = MOVING_REGION_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic anti-aliased synthetic portrait face (NOT a vetted human character).

    Returns (rgb_512_u8, subject_alpha_512_f32, hairline_alpha_512_f32).
    """
    if obs is None:
        obs = np.zeros(len(OBSERVATION_CHANNELS), dtype=np.float32)

    img = np.zeros((size, size, 3), dtype=np.float32)
    # Neutral warm room background inside the crop (overwritten outside subject matte).
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    bg_r = 166.0 - 18.0 * (yy / size) + 10.0 * (xx / size)
    bg_g = 158.0 - 16.0 * (yy / size) + 6.0 * (xx / size)
    bg_b = 148.0 - 14.0 * (yy / size) - 4.0 * (xx / size)
    img[:, :, 0] = bg_r
    img[:, :, 1] = bg_g
    img[:, :, 2] = bg_b

    alpha = np.zeros((size, size), dtype=np.float32)
    hair_alpha = np.zeros((size, size), dtype=np.float32)

    # Head pose shifts in 512px crop space (applied once).
    yaw_shift = float(yaw_deg) * 2.15
    pitch_shift = float(pitch_deg) * 1.85
    cx = 256.0 + yaw_shift * 0.35
    cy = 252.0 + pitch_shift * 0.35

    # Unpack anatomical observation offsets (pixels / normalized units)
    l_eye_ap = float(np.clip(1.0 + obs[0] / 12.0, 0.03, 1.45))
    r_eye_ap = float(np.clip(1.0 + obs[1] / 12.0, 0.03, 1.45))
    l_pup_x, l_pup_y = float(obs[2]), float(obs[3])
    r_pup_x, r_pup_y = float(obs[4]), float(obs[5])
    l_brow_dy, r_brow_dy, brow_in_dx = float(obs[6]), float(obs[7]), float(obs[8])
    mouth_gap = float(np.clip(1.2 + obs[9], 0.0, 34.0))
    mouth_spread = float(obs[10])
    mouth_lift = float(obs[11])
    mouth_round = float(np.clip(obs[12], -12.0, 20.0))
    lower_retract = float(np.clip(obs[13], 0.0, 14.0))
    chin_drop = float(obs[14])
    cheek_lift = float(obs[15])

    # Neck and upper collar base
    neck_pts = np.array(
        [
            [cx - 56, cy + 125],
            [cx + 56, cy + 125],
            [cx + 76, size - 1],
            [cx - 76, size - 1],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [neck_pts], (192.0, 152.0, 130.0))
    cv2.fillPoly(alpha, [neck_pts], 1.0)

    # Subtle collar trim at bottom of 512 crop
    collar_pts = np.array(
        [
            [cx - 118, size - 36],
            [cx - 54, size - 62],
            [cx, size - 24],
            [cx + 54, size - 62],
            [cx + 118, size - 36],
            [cx + 135, size - 1],
            [cx - 135, size - 1],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [collar_pts], (62.0, 74.0, 92.0))
    cv2.fillPoly(alpha, [collar_pts], 1.0)

    # Back hair silhouette
    cv2.ellipse(img, (int(round(cx)), int(round(cy - 18))), (154, 186), 0, 0, 360, (54.0, 40.0, 34.0), -1)
    cv2.ellipse(alpha, (int(round(cx)), int(round(cy - 18))), (154, 186), 0, 0, 360, 1.0, -1)
    cv2.ellipse(hair_alpha, (int(round(cx)), int(round(cy - 18))), (154, 186), 0, 0, 360, 1.0, -1)

    # Ears (foreshortened with yaw)
    l_ear_x = int(round(cx - 134 + yaw_shift * 0.12))
    r_ear_x = int(round(cx + 134 + yaw_shift * 0.12))
    ear_y = int(round(cy + 4))
    cv2.ellipse(img, (l_ear_x, ear_y), (18, 36), 0, 0, 360, (204.0, 160.0, 138.0), -1)
    cv2.ellipse(img, (r_ear_x, ear_y), (18, 36), 0, 0, 360, (194.0, 150.0, 128.0), -1)
    cv2.ellipse(alpha, (l_ear_x, ear_y), (18, 36), 0, 0, 360, 1.0, -1)
    cv2.ellipse(alpha, (r_ear_x, ear_y), (18, 36), 0, 0, 360, 1.0, -1)

    # Face oval + chin extension (height ~356 px total head-to-chin matching 320-400 px contract)
    face_rx = 132
    face_ry = int(round(168 + 0.55 * chin_drop))
    face_cy = int(round(cy + 4 + 0.25 * chin_drop))
    face_mask = np.zeros((size, size), dtype=np.float32)
    cv2.ellipse(face_mask, (int(round(cx)), face_cy), (face_rx, face_ry), 0, 0, 360, 1.0, -1)
    # Diffuse side-lit skin shading
    light = 1.0 + 0.11 * ((cx - xx) / 140.0) - 0.08 * ((yy - cy) / 180.0)
    rad = np.sqrt(((xx - cx) / 145.0) ** 2 + ((yy - face_cy) / 180.0) ** 2)
    shade = np.clip(light - 0.16 * (rad**2), 0.72, 1.15)
    skin = np.stack([224.0 * shade, 182.0 * shade, 158.0 * shade], axis=-1)
    m3 = face_mask[:, :, None]
    img = img * (1.0 - m3) + skin * m3
    alpha = np.maximum(alpha, face_mask)

    # Subtle cheek highlights that lift with cheek control
    for side in (-1.0, 1.0):
        ch_x = cx + yaw_shift + side * 76.0
        ch_y = cy + 44.0 + pitch_shift - cheek_lift * 1.1
        dist2 = ((xx - ch_x) / 34.0) ** 2 + ((yy - ch_y) / 22.0) ** 2
        blush = np.exp(-dist2) * (0.14 + 0.015 * max(0.0, cheek_lift)) * face_mask
        img[:, :, 0] = np.clip(img[:, :, 0] + 18.0 * blush, 0, 255)
        img[:, :, 1] = np.clip(img[:, :, 1] - 4.0 * blush, 0, 255)
        img[:, :, 2] = np.clip(img[:, :, 2] - 4.0 * blush, 0, 255)

    # Front hairline cap (opaque hairline detail)
    hair_pts = np.array(
        [
            [cx - 140, cy - 34],
            [cx - 122, cy - 122],
            [cx - 58, cy - 166],
            [cx + 8, cy - 172],
            [cx + 76, cy - 160],
            [cx + 128, cy - 114],
            [cx + 140, cy - 30],
            [cx + 114, cy - 86],
            [cx + 58, cy - 118],
            [cx - 6, cy - 124],
            [cx - 70, cy - 116],
            [cx - 116, cy - 82],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [hair_pts], (48.0, 36.0, 30.0))
    cv2.fillPoly(hair_alpha, [hair_pts], 1.0)
    # Remove face interior from hairline mask so only true hair stays in hair_alpha
    hair_alpha = np.clip(hair_alpha - 0.85 * (face_mask * (yy > (cy - 105)).astype(np.float32)), 0.0, 1.0)

    # Feature coordinates with gentle yaw/pitch perspective
    fx = cx + yaw_shift
    fy = cy + pitch_shift

    # Eyebrows
    for side, b_dy in ((-1.0, l_brow_dy), (1.0, r_brow_dy)):
        bx_in = fx + side * (28.0 - brow_in_dx)
        bx_mid = fx + side * 60.0
        bx_out = fx + side * 94.0
        by_base = fy - 76.0 - b_dy
        pts = np.array(
            [
                [bx_in, by_base + 3.0],
                [bx_mid, by_base - 6.0],
                [bx_out, by_base + 2.0],
            ],
            dtype=np.int32,
        )
        cv2.polylines(img, [pts], False, (58.0, 42.0, 35.0), thickness=6, lineType=cv2.LINE_AA)

    # Eyes (sclera, iris, dark pupil, upper/lower eyelids)
    for side, ap, px_off, py_off in (
        (-1.0, l_eye_ap, l_pup_x, l_pup_y),
        (1.0, r_eye_ap, r_pup_x, r_pup_y),
    ):
        ex = fx + side * 58.0
        ey = fy - 40.0
        ew = 25
        eh = max(1, int(round(12.0 * ap)))
        # Sclera
        eye_mask = np.zeros((size, size), dtype=np.uint8)
        cv2.ellipse(eye_mask, (int(round(ex)), int(round(ey))), (ew, eh), 0, 0, 360, 255, -1)
        if eh > 2:
            eye_canvas = img.copy()
            cv2.ellipse(eye_canvas, (int(round(ex)), int(round(ey))), (ew, eh), 0, 0, 360, (242.0, 240.0, 238.0), -1)
            # Iris + pupil shifted by gaze
            ix = int(round(ex + np.clip(px_off, -10.0, 10.0)))
            iy = int(round(ey + np.clip(py_off, -5.0, 5.0)))
            cv2.circle(eye_canvas, (ix, iy), 10, (76.0, 96.0, 88.0), -1, lineType=cv2.LINE_AA)
            cv2.circle(eye_canvas, (ix, iy), 5, (18.0, 18.0, 22.0), -1, lineType=cv2.LINE_AA)
            cv2.circle(eye_canvas, (ix - 3, iy - 3), 2, (245.0, 248.0, 252.0), -1, lineType=cv2.LINE_AA)
            sel = eye_mask > 0
            img[sel] = eye_canvas[sel]
        # Upper and lower eyelid crease/lashes
        cv2.ellipse(
            img,
            (int(round(ex)), int(round(ey))),
            (ew + 1, max(1, eh)),
            0,
            180,
            360,
            (54.0, 40.0, 36.0),
            2,
            lineType=cv2.LINE_AA,
        )
        cv2.ellipse(
            img,
            (int(round(ex)), int(round(ey))),
            (ew, max(1, eh)),
            0,
            0,
            180,
            (132.0, 96.0, 86.0),
            1,
            lineType=cv2.LINE_AA,
        )

    # Nose bridge & nostrils
    nx, ny = fx, fy + 22.0
    cv2.line(img, (int(round(nx)), int(round(ny - 44))), (int(round(nx)), int(round(ny))), (190.0, 148.0, 128.0), 3, cv2.LINE_AA)
    cv2.ellipse(img, (int(round(nx)), int(round(ny + 2))), (16, 8), 0, 0, 180, (164.0, 122.0, 104.0), 2, cv2.LINE_AA)
    cv2.circle(img, (int(round(nx - 9)), int(round(ny + 4))), 3, (112.0, 78.0, 68.0), -1, cv2.LINE_AA)
    cv2.circle(img, (int(round(nx + 9)), int(round(ny + 4))), 3, (112.0, 78.0, 68.0), -1, cv2.LINE_AA)

    # Mouth geometry (separately controlled gap, corner spread, lift, rounding, labiodental contact)
    mx = fx
    my = fy + 90.0 + 0.15 * chin_drop
    half_w = float(np.clip(44.0 + mouth_spread - 1.2 * max(0.0, mouth_round), 20.0, 62.0))
    corner_y = my - mouth_lift
    upper_inner_y = my - 0.35 * mouth_gap
    lower_inner_y = my + 0.65 * mouth_gap - 0.65 * lower_retract
    if lower_inner_y < upper_inner_y:
        lower_inner_y = upper_inner_y

    # Outer lip contour
    upper_outer = np.array(
        [
            [mx - half_w, corner_y],
            [mx - half_w * 0.45, upper_inner_y - 10.0 - 0.15 * max(0.0, mouth_round)],
            [mx, upper_inner_y - 8.0],
            [mx + half_w * 0.45, upper_inner_y - 10.0 - 0.15 * max(0.0, mouth_round)],
            [mx + half_w, corner_y],
            [mx, upper_inner_y + 1.0],
        ],
        dtype=np.int32,
    )
    lower_outer = np.array(
        [
            [mx - half_w, corner_y],
            [mx, lower_inner_y - 1.0],
            [mx + half_w, corner_y],
            [mx + half_w * 0.45, lower_inner_y + 12.0 + 0.2 * max(0.0, mouth_round)],
            [mx, lower_inner_y + 14.0 + 0.25 * max(0.0, mouth_round)],
            [mx - half_w * 0.45, lower_inner_y + 12.0 + 0.2 * max(0.0, mouth_round)],
        ],
        dtype=np.int32,
    )

    # Inner oral cavity + single subtle upper teeth band when open or labiodental
    actual_gap = lower_inner_y - upper_inner_y
    if actual_gap > 1.5 or lower_retract > 2.5:
        cavity = np.array(
            [
                [mx - half_w * 0.80, corner_y],
                [mx - half_w * 0.35, upper_inner_y],
                [mx + half_w * 0.35, upper_inner_y],
                [mx + half_w * 0.80, corner_y],
                [mx + half_w * 0.35, lower_inner_y],
                [mx - half_w * 0.35, lower_inner_y],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [cavity], (48.0, 24.0, 26.0))
        if actual_gap > 4.0 or lower_retract > 2.5:
            teeth_h = min(7.0, max(3.0, actual_gap * 0.42))
            teeth = np.array(
                [
                    [mx - half_w * 0.56, upper_inner_y],
                    [mx + half_w * 0.56, upper_inner_y],
                    [mx + half_w * 0.50, upper_inner_y + teeth_h],
                    [mx - half_w * 0.50, upper_inner_y + teeth_h],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(img, [teeth], (236.0, 232.0, 224.0))

    cv2.fillPoly(img, [upper_outer], (168.0, 96.0, 94.0))
    cv2.fillPoly(img, [lower_outer], (180.0, 108.0, 106.0))
    # Clear lip seam line on closure (/m/)
    if actual_gap <= 1.5:
        cv2.line(
            img,
            (int(round(mx - half_w)), int(round(corner_y))),
            (int(round(mx + half_w)), int(round(corner_y))),
            (92.0, 52.0, 52.0),
            2,
            cv2.LINE_AA,
        )

    # Apply roll around center ONCE
    if abs(roll_deg) > 1e-4:
        rot_m = cv2.getRotationMatrix2D((size * 0.5, size * 0.5), -float(roll_deg), 1.0)
        img = cv2.warpAffine(img, rot_m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        alpha = cv2.warpAffine(alpha, rot_m, (size, size), flags=cv2.INTER_LINEAR, borderValue=0.0)
        hair_alpha = cv2.warpAffine(hair_alpha, rot_m, (size, size), flags=cv2.INTER_LINEAR, borderValue=0.0)

    rgb = np.clip(np.round(img), 0, 255).astype(np.uint8)
    return rgb, np.clip(alpha, 0.0, 1.0), np.clip(hair_alpha, 0.0, 1.0)


def build_synthetic_fixture_pack(
    character_id: str = "v3_synthetic_fixture_01",
    evidence_class: str = EVIDENCE_FIXTURE_ANALYTIC,
) -> CharacterSourcePack:
    """Build a deterministic 1280x720 chest-up synthetic fixture pack (NOT a vetted human portrait)."""
    yy, xx = np.mgrid[0:OUTPUT_HEIGHT, 0:OUTPUT_WIDTH].astype(np.float32)

    # Coherent soft indoor room backdrop with gentle shelf/window geometry so background wobble is measurable.
    backdrop = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.float32)
    backdrop[:, :, 0] = 158.0 - 24.0 * (yy / OUTPUT_HEIGHT) + 14.0 * (xx / OUTPUT_WIDTH)
    backdrop[:, :, 1] = 152.0 - 20.0 * (yy / OUTPUT_HEIGHT) + 8.0 * (xx / OUTPUT_WIDTH)
    backdrop[:, :, 2] = 144.0 - 18.0 * (yy / OUTPUT_HEIGHT) - 6.0 * (xx / OUTPUT_WIDTH)
    # Soft vertical wall panel & bookshelf hint in background
    cv2.rectangle(backdrop, (90, 70), (310, 690), (132.0, 126.0, 118.0), -1)
    cv2.rectangle(backdrop, (970, 90), (1210, 440), (176.0, 174.0, 170.0), -1)
    backdrop = cv2.GaussianBlur(backdrop, (31, 31), 9.0)
    backdrop_u8 = np.clip(np.round(backdrop), 0, 255).astype(np.uint8)

    portrait = backdrop.copy()
    matte = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH), dtype=np.float32)

    # Chest-up torso, shoulders, collar
    torso_pts = np.array(
        [
            [355, 720],
            [405, 575],
            [525, 515],
            [755, 515],
            [875, 575],
            [925, 720],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(portrait, [torso_pts], (56.0, 68.0, 86.0))
    cv2.fillPoly(matte, [torso_pts], 1.0)
    # Collar V-line and subtle fabric fold shading
    collar = np.array([[565, 515], [640, 588], [715, 515], [690, 505], [640, 560], [590, 505]], dtype=np.int32)
    cv2.fillPoly(portrait, [collar], (74.0, 86.0, 106.0))
    # Neck
    neck = np.array([[582, 430], [698, 430], [708, 535], [572, 535]], dtype=np.int32)
    cv2.fillPoly(portrait, [neck], (194.0, 154.0, 132.0))
    cv2.fillPoly(matte, [neck], 1.0)

    crop_tx = FaceCropTransform(center_x=640.0, center_y=290.0, crop_size_px=512.0, rotation_deg=0.0)
    x0, y0 = crop_tx.top_left()

    face_512, face_alpha_512, hair_alpha_512 = _draw_parametric_face_512()
    # Place neutral 512 face into 720p portrait using alpha matte
    patch_h = min(MOVING_REGION_SIZE, OUTPUT_HEIGHT - y0)
    patch_w = min(MOVING_REGION_SIZE, OUTPUT_WIDTH - x0)
    sub_alpha = face_alpha_512[:patch_h, :patch_w]
    portrait[y0 : y0 + patch_h, x0 : x0 + patch_w] = (
        portrait[y0 : y0 + patch_h, x0 : x0 + patch_w] * (1.0 - sub_alpha[:, :, None])
        + face_512[:patch_h, :patch_w].astype(np.float32) * sub_alpha[:, :, None]
    )
    matte[y0 : y0 + patch_h, x0 : x0 + patch_w] = np.maximum(
        matte[y0 : y0 + patch_h, x0 : x0 + patch_w], sub_alpha
    )
    # Smooth outer matte slightly for clean anti-aliased edges
    matte = cv2.GaussianBlur(matte, (5, 5), 1.0)
    portrait_u8 = np.clip(np.round(portrait), 0, 255).astype(np.uint8)

    # Extract exact 512x512 crop from composed portrait so neutral match is exact
    source_crop_512 = portrait_u8[y0 : y0 + MOVING_REGION_SIZE, x0 : x0 + MOVING_REGION_SIZE].copy()

    return CharacterSourcePack(
        character_id=character_id,
        character_revision="synthetic-fixture-r1-v1",
        evidence_class=evidence_class,
        source_portrait_720p=portrait_u8,
        clean_backdrop_720p=backdrop_u8,
        subject_matte_720p=matte.astype(np.float32),
        source_crop_512=source_crop_512,
        hairline_alpha_512=hair_alpha_512.astype(np.float32),
        face_blend_mask_512=_build_default_face_blend_mask(MOVING_REGION_SIZE),
        crop_transform=crop_tx,
        roi_anchors=ROIAnchors(),
        shoulder_anchors={
            "neck_pivot_xy": (640.0, 470.0),
            "left_shoulder_xy": (470.0, 565.0),
            "right_shoulder_xy": (810.0, 565.0),
            "chest_breath_anchor_xy": (640.0, 640.0),
        },
        face_height_px=356.0,
    )


def load_vetted_character_pack(manifest: Mapping[str, Any], repo_root: Path) -> CharacterSourcePack:
    """Load a verified, human-vetted character pack from manifest (fails if missing/unvetted)."""
    pf = run_preflight(manifest, repo_root, verify_weight_hashes=True)
    if not pf.portrait_vetted:
        raise PreflightError(pf.format_failure())

    assets = manifest["character_pack"]["assets"]
    src_bgr = cv2.imread(pf.resolved_portrait_paths["source_portrait"], cv2.IMREAD_COLOR)
    bg_bgr = cv2.imread(pf.resolved_portrait_paths["clean_backdrop"], cv2.IMREAD_COLOR)
    matte_raw = cv2.imread(pf.resolved_portrait_paths["subject_matte"], cv2.IMREAD_UNCHANGED)
    if src_bgr is None or bg_bgr is None or matte_raw is None:
        raise PreflightError("Failed to decode one of source_portrait, clean_backdrop, or subject_matte.")

    src_rgb = cv2.cvtColor(cv2.resize(src_bgr, (OUTPUT_WIDTH, OUTPUT_HEIGHT)), cv2.COLOR_BGR2RGB)
    bg_rgb = cv2.cvtColor(cv2.resize(bg_bgr, (OUTPUT_WIDTH, OUTPUT_HEIGHT)), cv2.COLOR_BGR2RGB)
    if matte_raw.ndim == 3:
        matte_gray = matte_raw[:, :, -1]
    else:
        matte_gray = matte_raw
    max_val = 65535.0 if matte_gray.dtype == np.uint16 else 255.0
    matte = cv2.resize(matte_gray.astype(np.float32) / max_val, (OUTPUT_WIDTH, OUTPUT_HEIGHT))

    fc = assets["face_crop_transform"]
    crop_tx = FaceCropTransform(
        center_x=float(fc["center_xy_px"][0]),
        center_y=float(fc["center_xy_px"][1]),
        crop_size_px=float(fc["crop_size_px"]),
        rotation_deg=float(fc.get("rotation_deg", 0.0)),
    )
    x0, y0 = crop_tx.top_left()
    sz = int(round(crop_tx.crop_size_px))
    crop_patch = src_rgb[max(0, y0) : min(OUTPUT_HEIGHT, y0 + sz), max(0, x0) : min(OUTPUT_WIDTH, x0 + sz)]
    source_crop_512 = cv2.resize(crop_patch, (MOVING_REGION_SIZE, MOVING_REGION_SIZE), interpolation=cv2.INTER_AREA)

    sa = assets["shoulder_anchors"]
    shoulder_anchors = {
        k: (float(v[0]), float(v[1]))
        for k, v in sa.items()
        if k.endswith("_xy") and isinstance(v, (list, tuple)) and len(v) == 2
    }
    hair_alpha = np.zeros((MOVING_REGION_SIZE, MOVING_REGION_SIZE), dtype=np.float32)
    bmasks = assets.get("boundary_masks", {})
    if bmasks.get("hairline_alpha_path"):
        hpath = Path(bmasks["hairline_alpha_path"])
        if not hpath.is_absolute():
            hpath = repo_root / manifest["character_pack"]["local_root"] / hpath
        if hpath.is_file():
            hraw = cv2.imread(str(hpath), cv2.IMREAD_GRAYSCALE)
            if hraw is not None:
                hair_alpha = cv2.resize(hraw.astype(np.float32) / 255.0, (MOVING_REGION_SIZE, MOVING_REGION_SIZE))

    return CharacterSourcePack(
        character_id=str(manifest["character_id"]),
        character_revision=str(manifest["character_revision"]),
        evidence_class=EVIDENCE_VETTED_REAL,
        source_portrait_720p=src_rgb,
        clean_backdrop_720p=bg_rgb,
        subject_matte_720p=np.clip(matte, 0.0, 1.0).astype(np.float32),
        source_crop_512=source_crop_512,
        hairline_alpha_512=hair_alpha,
        face_blend_mask_512=_build_default_face_blend_mask(MOVING_REGION_SIZE),
        crop_transform=crop_tx,
        roi_anchors=ROIAnchors(),
        shoulder_anchors=shoulder_anchors,
        face_height_px=float(manifest["shot_contract"]["target_face_height_px"]["nominal"]),
    )


@dataclass
class CachedSourceAppearance:
    """Immutable canonical features extracted ONCE for the fixed character."""

    character_revision: str
    evidence_class: str
    source_crop_512: np.ndarray
    feature_3d: torch.Tensor | None
    kp_canonical: torch.Tensor | None
    kp_source: torch.Tensor | None
    exp_neutral: torch.Tensor | None
    scale_neutral: torch.Tensor | None
    t_neutral: torch.Tensor | None
    pitch_neutral_deg: float
    yaw_neutral_deg: float
    roll_neutral_deg: float
    extract_feature_calls: int = 1
    extract_ns: int = 0
    warping_source_cache: dict[str, torch.Tensor] | None = None


@dataclass
class RenderedRegion:
    """Output of rendering one 512x512 moving portrait region."""

    rgb_512: np.ndarray          # (512, 512, 3) uint8 sRGB (may be empty when return_cpu_rgb=False)
    surface_idx: int
    render_ns: int
    stitching_applied: bool
    applied_pose_deg: tuple[float, float, float]  # (yaw, pitch, roll)
    evidence_class: str
    character_revision: str
    basis_revision: str
    rgb_512_gpu: torch.Tensor | None = None  # optional (1, 3, 512, 512) tensor in [0, 1] on GPU


class LivePortraitRenderer:
    """Real PyTorch LivePortrait Human renderer with fixed source caching and surface rotation."""

    def __init__(
        self,
        bundle: LivePortraitHumanBundle,
        *,
        pose_bounds: PoseBounds | None = None,
        use_fp16: bool = True,
        compile_models: bool = False,
        surface_ring_size: int = 3,
        evidence_class: str = EVIDENCE_VETTED_REAL,
    ) -> None:
        if surface_ring_size < 3:
            raise ValueError("V3 §3.1 requires rotating at least 3 GPU surfaces.")
        self.bundle = bundle
        self.device = bundle.device
        self.pose_bounds = pose_bounds or PoseBounds()
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.compile_models = bool(compile_models and self.device.type == "cuda")
        if self.device.type == "cuda":
            # Keep cudnn.benchmark=False to avoid transient >3 GiB 3D-conv workspace spikes.
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            # Bake static eval-time spectral_norm weights once after strict checkpoint load.
            for sub in self.bundle.spade_generator.modules():
                if hasattr(sub, "weight_orig"):
                    nn_utils.remove_spectral_norm(sub)
        self._warping_fn: Any = self.bundle.warping_module
        self._spade_fn: Any = self.bundle.spade_generator
        self.compiled_active = False
        if self.compile_models:
            try:
                self._warping_fn = torch.compile(self.bundle.warping_module, mode="reduce-overhead")
                self._spade_fn = torch.compile(self.bundle.spade_generator, mode="reduce-overhead")
                self.compiled_active = True
            except Exception:
                self._warping_fn = self.bundle.warping_module
                self._spade_fn = self.bundle.spade_generator
                self.compiled_active = False
        self.surface_ring_size = surface_ring_size
        self.evidence_class = evidence_class
        self.cache: CachedSourceAppearance | None = None
        self._surface_cursor = 0
        self._surface_ring: list[torch.Tensor | None] = [None] * surface_ring_size
        self._surface_events: list[torch.cuda.Event | None] = [
            torch.cuda.Event(enable_timing=False) if self.device.type == "cuda" else None
            for _ in range(surface_ring_size)
        ]
        self._render_count = 0

    def _autocast_ctx(self):
        if self.use_fp16 and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
        return contextlib.nullcontext()

    def _prepare_input_256(self, crop_512: np.ndarray) -> torch.Tensor:
        resized = cv2.resize(crop_512, (256, 256), interpolation=cv2.INTER_AREA)
        arr = np.clip(resized.astype(np.float32) / 255.0, 0.0, 1.0)
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
        return tensor.to(self.device)

    def prepare_source(self, source_crop_512: np.ndarray, character_revision: str) -> CachedSourceAppearance:
        """Compute canonical appearance volume F(s) and keypoints M(s) ONCE and cache them."""
        if source_crop_512.shape != (MOVING_REGION_SIZE, MOVING_REGION_SIZE, 3):
            raise ValueError(f"Expected (512, 512, 3) crop, got {source_crop_512.shape}")

        t0 = time.perf_counter_ns()
        x = self._prepare_input_256(source_crop_512)
        with torch.no_grad(), self._autocast_ctx():
            feature_3d = self.bundle.appearance_feature_extractor(x).float()
            kp_info = self.bundle.motion_extractor(x)
            kp_info = {k: v.float() for k, v in kp_info.items()}

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ns = time.perf_counter_ns() - t0

        pitch_deg = headpose_pred_to_degree(kp_info["pitch"])[:, None]
        yaw_deg = headpose_pred_to_degree(kp_info["yaw"])[:, None]
        roll_deg = headpose_pred_to_degree(kp_info["roll"])[:, None]
        kp_can = kp_info["kp"].reshape(1, 21, 3)
        exp_neu = kp_info["exp"].reshape(1, 21, 3)
        scale_neu = kp_info["scale"]
        t_neu = kp_info["t"]
        kp_src = transform_keypoint(kp_can, pitch_deg, yaw_deg, roll_deg, exp_neu, scale_neu, t_neu)

        feature_3d_cached = feature_3d.half().contiguous() if self.use_fp16 else feature_3d.contiguous()
        with torch.no_grad(), self._autocast_ctx():
            warping_cache = self.bundle.warping_module.precompute_source_cache(feature_3d_cached, kp_src)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ns = time.perf_counter_ns() - t0

        self.cache = CachedSourceAppearance(
            character_revision=character_revision,
            evidence_class=self.evidence_class,
            source_crop_512=source_crop_512.copy(),
            feature_3d=feature_3d_cached,
            kp_canonical=kp_can,
            kp_source=kp_src,
            exp_neutral=exp_neu,
            scale_neutral=scale_neu,
            t_neutral=t_neu,
            pitch_neutral_deg=float(pitch_deg.item()),
            yaw_neutral_deg=float(yaw_deg.item()),
            roll_neutral_deg=float(roll_deg.item()),
            extract_feature_calls=1,
            extract_ns=elapsed_ns,
            warping_source_cache=warping_cache,
        )
        return self.cache

    def retarget_eye_tangent(self, target_eye_ratio: float = 0.05, source_eye_ratio: float = 0.35) -> np.ndarray:
        """Query LivePortrait's learned eye-retargeting MLP direction in 63-dim expression space."""
        if self.cache is None or self.cache.kp_source is None:
            raise RuntimeError("Call prepare_source() before querying retargeting tangents.")
        ratio = torch.tensor(
            [[source_eye_ratio, source_eye_ratio, target_eye_ratio]],
            dtype=torch.float32,
            device=self.device,
        )
        feat = torch.cat([self.cache.kp_source.reshape(1, -1), ratio], dim=1)
        with torch.no_grad():
            delta = self.bundle.retarget_eye(feat)
        return delta.detach().cpu().numpy().reshape(63).astype(np.float32)

    def retarget_lip_tangent(self, target_lip_ratio: float = 0.0, source_lip_ratio: float = 0.25) -> np.ndarray:
        """Query LivePortrait's learned lip-retargeting MLP direction in 63-dim expression space."""
        if self.cache is None or self.cache.kp_source is None:
            raise RuntimeError("Call prepare_source() before querying retargeting tangents.")
        ratio = torch.tensor(
            [[source_lip_ratio, target_lip_ratio]],
            dtype=torch.float32,
            device=self.device,
        )
        feat = torch.cat([self.cache.kp_source.reshape(1, -1), ratio], dim=1)
        with torch.no_grad():
            delta = self.bundle.retarget_lip(feat)
        return delta.detach().cpu().numpy().reshape(63).astype(np.float32)

    def _apply_stitching(self, kp_source: torch.Tensor, kp_driving: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([kp_source.reshape(1, -1), kp_driving.reshape(1, -1)], dim=1)
        with torch.no_grad():
            delta = self.bundle.stitching(feat)
        delta_exp = delta[..., :63].reshape(1, 21, 3)
        delta_tx_ty = delta[..., 63:65].reshape(1, 1, 2)
        out = kp_driving + delta_exp
        out = out.clone()
        out[..., :2] = out[..., :2] + delta_tx_ty
        return out

    def render_delta_exp(
        self,
        delta_exp: np.ndarray,
        *,
        yaw_deg: float = 0.0,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
        use_stitching: bool = True,
        basis_revision: str = "raw_probe",
        return_cpu_rgb: bool = True,
    ) -> RenderedRegion:
        """Render 512x512 region from cached features using explicit (21, 3) delta_exp."""
        if self.cache is None or self.cache.feature_3d is None:
            raise RuntimeError("prepare_source() must be called before rendering.")
        if delta_exp.shape != (21, 3):
            raise RevisionMismatchError(
                f"Expected delta_exp shape (21, 3), got {delta_exp.shape}; silent padding/truncation forbidden."
            )

        cyaw, cpitch, croll = self.pose_bounds.clamp(yaw_deg, pitch_deg, roll_deg)
        slot = self._surface_cursor % self.surface_ring_size
        self._surface_cursor += 1
        ev = self._surface_events[slot]
        if ev is not None and self._surface_ring[slot] is not None:
            ev.synchronize()

        t0 = time.perf_counter_ns()
        delta_t = torch.from_numpy(delta_exp.astype(np.float32)).unsqueeze(0).to(self.device, non_blocking=True)
        pitch_t = torch.tensor([[self.cache.pitch_neutral_deg + cpitch]], dtype=torch.float32, device=self.device)
        yaw_t = torch.tensor([[self.cache.yaw_neutral_deg + cyaw]], dtype=torch.float32, device=self.device)
        roll_t = torch.tensor([[self.cache.roll_neutral_deg + croll]], dtype=torch.float32, device=self.device)

        assert self.cache.kp_canonical is not None
        assert self.cache.exp_neutral is not None
        assert self.cache.scale_neutral is not None
        assert self.cache.t_neutral is not None
        assert self.cache.kp_source is not None

        # Apply head rotation ONCE to canonical keypoints.
        kp_driving = transform_keypoint(
            self.cache.kp_canonical,
            pitch_t,
            yaw_t,
            roll_t,
            self.cache.exp_neutral + delta_t,
            self.cache.scale_neutral,
            self.cache.t_neutral,
        )
        if use_stitching:
            kp_driving = self._apply_stitching(self.cache.kp_source, kp_driving)

        with torch.no_grad(), self._autocast_ctx():
            if self.compiled_active:
                torch.compiler.cudagraph_mark_step_begin()
            warped = self._warping_fn(
                self.cache.feature_3d,
                kp_driving=kp_driving,
                kp_source=self.cache.kp_source,
                source_cache=self.cache.warping_source_cache,
            )
            raw_out = self._spade_fn(warped["out"])

        # Copy into dedicated rotating surface buffer so CUDA-graph storage is never aliased across frames.
        if self._surface_ring[slot] is None or self._surface_ring[slot].shape != raw_out.shape or self._surface_ring[slot].dtype != raw_out.dtype:
            self._surface_ring[slot] = raw_out.clone()
        else:
            self._surface_ring[slot].copy_(raw_out)
        out = self._surface_ring[slot]
        assert out is not None
        if ev is not None:
            ev.record()
            ev.synchronize()
        render_ns = time.perf_counter_ns() - t0
        self._render_count += 1

        if return_cpu_rgb:
            u8_gpu = (out[0].float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(1, 2, 0).contiguous()
            rgb_512 = u8_gpu.cpu().numpy()
        else:
            rgb_512 = np.empty((0, 0, 3), dtype=np.uint8)
        return RenderedRegion(
            rgb_512=rgb_512,
            surface_idx=slot,
            render_ns=render_ns,
            stitching_applied=use_stitching,
            applied_pose_deg=(cyaw, cpitch, croll),
            evidence_class=self.evidence_class,
            character_revision=self.cache.character_revision,
            basis_revision=basis_revision,
            rgb_512_gpu=out if self.device.type == "cuda" else None,
        )

    def render_state(
        self,
        state: ControlState,
        calibration: CalibrationPack,
        *,
        use_stitching: bool = True,
        return_cpu_rgb: bool = True,
    ) -> RenderedRegion:
        """Render a frame from a typed ControlState with fatal revision checks."""
        if self.cache is None:
            raise RuntimeError("prepare_source() must be called before render_state().")
        if state.character_revision != self.cache.character_revision:
            raise RevisionMismatchError(
                f"Pose character_revision {state.character_revision!r} != cached {self.cache.character_revision!r}"
            )
        calibration.verify_revision(
            expected_character_revision=self.cache.character_revision,
            expected_basis_revision=state.basis_revision or None,
        )
        delta_exp = calibration.to_delta_exp(state.controls)
        return self.render_delta_exp(
            delta_exp,
            yaw_deg=state.yaw_deg,
            pitch_deg=state.pitch_deg,
            roll_deg=state.roll_deg,
            use_stitching=use_stitching,
            basis_revision=calibration.basis_revision,
            return_cpu_rgb=return_cpu_rgb,
        )

    def memory_stats_mib(self) -> dict[str, float]:
        if self.device.type != "cuda":
            return {"allocated_mib": 0.0, "max_allocated_mib": 0.0, "reserved_mib": 0.0, "max_reserved_mib": 0.0}
        mib = 1024.0 * 1024.0
        return {
            "allocated_mib": torch.cuda.memory_allocated(self.device) / mib,
            "max_allocated_mib": torch.cuda.max_memory_allocated(self.device) / mib,
            "reserved_mib": torch.cuda.memory_reserved(self.device) / mib,
            "max_reserved_mib": torch.cuda.max_memory_reserved(self.device) / mib,
        }


class AnalyticFixtureRenderer:
    """Offline deterministic 512x512 renderer for CPU tests & fixture geometry validation.

    Models a realistic coupled 63-dim latent space -> 16 anatomical channels so calibration
    finite-difference probing and leakage-penalized least squares are tested end to end
    without needing model downloads or a GPU.
    """

    def __init__(
        self,
        *,
        pose_bounds: PoseBounds | None = None,
        surface_ring_size: int = 3,
        seed: int = 20261228,
    ) -> None:
        self.pose_bounds = pose_bounds or PoseBounds()
        self.surface_ring_size = surface_ring_size
        self.evidence_class = EVIDENCE_FIXTURE_ANALYTIC
        self.cache: CachedSourceAppearance | None = None
        self._surface_cursor = 0
        self._last_obs = np.zeros(len(OBSERVATION_CHANNELS), dtype=np.float32)

        # Deterministic coupled plant matrix A: (16 obs, 63 latent)
        # First 16 latent dims carry strong structured effects WITH intentional cross-region coupling
        # so uncalibrated latent coordinates leak across eyes/mouth, while regularized LS separates them.
        rng = np.random.default_rng(seed)
        plant = np.zeros((len(OBSERVATION_CHANNELS), 63), dtype=np.float32)
        for i in range(len(OBSERVATION_CHANNELS)):
            plant[i, i] = 18.0
        # Inject realistic coupling between oral and eye/brow dims in raw latent coordinates:
        # e.g. raw dim 9 (mouth_inner_gap) leaks into chin_drop (14) and slightly into eyelids (0,1)
        plant[14, 9] = 9.0
        plant[0, 9] = -2.8
        plant[1, 9] = -2.8
        # raw dim 10 (spread) leaks into cheek (15) and corner_lift (11)
        plant[15, 10] = 4.0
        plant[11, 10] = 3.0
        # raw dim 0/1 (eyelids) leak slightly into brows (6,7) and mouth_corner_lift (11)
        plant[6, 0] = -3.2
        plant[7, 1] = -3.2
        plant[11, 0] = 2.0
        # Remaining dims 16..62 carry small smooth structured perturbations
        plant[:, 16:] = rng.normal(0.0, 0.35, size=(len(OBSERVATION_CHANNELS), 63 - 16)).astype(np.float32)
        self.plant_matrix = plant

    def prepare_source(self, source_crop_512: np.ndarray, character_revision: str) -> CachedSourceAppearance:
        t0 = time.perf_counter_ns()
        self.cache = CachedSourceAppearance(
            character_revision=character_revision,
            evidence_class=self.evidence_class,
            source_crop_512=source_crop_512.copy(),
            feature_3d=None,
            kp_canonical=None,
            kp_source=None,
            exp_neutral=None,
            scale_neutral=None,
            t_neutral=None,
            pitch_neutral_deg=0.0,
            yaw_neutral_deg=0.0,
            roll_neutral_deg=0.0,
            extract_feature_calls=1,
            extract_ns=time.perf_counter_ns() - t0,
        )
        return self.cache

    def retarget_eye_tangent(self, target_eye_ratio: float = 0.05, source_eye_ratio: float = 0.35) -> np.ndarray:
        v = np.zeros(63, dtype=np.float32)
        v[0] = -0.6
        v[1] = -0.6
        return v

    def retarget_lip_tangent(self, target_lip_ratio: float = 0.0, source_lip_ratio: float = 0.25) -> np.ndarray:
        v = np.zeros(63, dtype=np.float32)
        v[9] = -0.5
        return v

    def observe_last_anatomical_state(self) -> np.ndarray:
        return self._last_obs.copy()

    def render_delta_exp(
        self,
        delta_exp: np.ndarray,
        *,
        yaw_deg: float = 0.0,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
        use_stitching: bool = True,
        basis_revision: str = "raw_probe",
    ) -> RenderedRegion:
        if self.cache is None:
            raise RuntimeError("prepare_source() must be called before rendering.")
        if delta_exp.shape != (21, 3):
            raise RevisionMismatchError(f"Expected delta_exp shape (21, 3), got {delta_exp.shape}")

        t0 = time.perf_counter_ns()
        cyaw, cpitch, croll = self.pose_bounds.clamp(yaw_deg, pitch_deg, roll_deg)
        obs = self.plant_matrix @ delta_exp.reshape(63).astype(np.float32)
        self._last_obs = obs.copy()
        rgb, _, _ = _draw_parametric_face_512(yaw_deg=cyaw, pitch_deg=cpitch, roll_deg=croll, obs=obs)
        slot = self._surface_cursor % self.surface_ring_size
        self._surface_cursor += 1
        return RenderedRegion(
            rgb_512=rgb,
            surface_idx=slot,
            render_ns=time.perf_counter_ns() - t0,
            stitching_applied=use_stitching,
            applied_pose_deg=(cyaw, cpitch, croll),
            evidence_class=self.evidence_class,
            character_revision=self.cache.character_revision,
            basis_revision=basis_revision,
        )

    def render_state(
        self,
        state: ControlState,
        calibration: CalibrationPack,
        *,
        use_stitching: bool = True,
        return_cpu_rgb: bool = True,
    ) -> RenderedRegion:
        if self.cache is None:
            raise RuntimeError("prepare_source() must be called before render_state().")
        if state.character_revision != self.cache.character_revision:
            raise RevisionMismatchError(
                f"Pose character_revision {state.character_revision!r} != cached {self.cache.character_revision!r}"
            )
        calibration.verify_revision(
            expected_character_revision=self.cache.character_revision,
            expected_basis_revision=state.basis_revision or None,
        )
        delta_exp = calibration.to_delta_exp(state.controls)
        return self.render_delta_exp(
            delta_exp,
            yaw_deg=state.yaw_deg,
            pitch_deg=state.pitch_deg,
            roll_deg=state.roll_deg,
            use_stitching=use_stitching,
            basis_revision=calibration.basis_revision,
        )

    def memory_stats_mib(self) -> dict[str, float]:
        return {"allocated_mib": 0.0, "max_allocated_mib": 0.0, "reserved_mib": 0.0, "max_reserved_mib": 0.0}


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V3 R1 LivePortrait preflight and single-frame render tool.")
    parser.add_argument("--manifest", type=Path, default=Path("v3/character/manifest.json"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--allow-synthetic-fixture", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    manifest = load_manifest(args.manifest if args.manifest.is_absolute() else repo_root / args.manifest)
    pf = run_preflight(manifest, repo_root, verify_weight_hashes=True)

    print(
        json.dumps(
            {
                "ok_for_qualifying_run": pf.ok_for_qualifying_run,
                "weights_verified": pf.weights_verified,
                "portrait_vetted": pf.portrait_vetted,
                "evidence_class": pf.evidence_class_if_run,
                "weight_issues": pf.weight_issues,
                "portrait_issues": pf.portrait_issues,
            },
            indent=2,
        )
    )
    if args.preflight_only:
        return 0 if pf.ok_for_qualifying_run else 2

    if not pf.ok_for_qualifying_run and not args.allow_synthetic_fixture:
        print(pf.format_failure())
        return 2

    pose_bounds = pose_bounds_from_manifest(manifest)
    if pf.portrait_vetted:
        pack = load_vetted_character_pack(manifest, repo_root)
    else:
        pack = build_synthetic_fixture_pack(
            evidence_class=EVIDENCE_FIXTURE_REAL_WEIGHTS if pf.weights_verified else EVIDENCE_FIXTURE_ANALYTIC
        )

    if pf.weights_verified:
        bundle = load_liveportrait_human_bundle(manifest, repo_root, device=args.device)
        renderer: LivePortraitRenderer | AnalyticFixtureRenderer = LivePortraitRenderer(
            bundle,
            pose_bounds=pose_bounds,
            evidence_class=pack.evidence_class,
        )
    else:
        renderer = AnalyticFixtureRenderer(pose_bounds=pose_bounds)

    cache = renderer.prepare_source(pack.source_crop_512, pack.character_revision)
    reg = renderer.render_delta_exp(np.zeros((21, 3), dtype=np.float32), yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0)
    print(
        json.dumps(
            {
                "extract_ns": cache.extract_ns,
                "render_ns": reg.render_ns,
                "evidence_class": reg.evidence_class,
                "memory_mib": renderer.memory_stats_mib(),
            },
            indent=2,
        )
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out), cv2.cvtColor(reg.rgb_512, cv2.COLOR_RGB2BGR))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
