"""Whole-shot 512x512-in-1280x720 linear-light compositor, torso mesh deformer, and diagnostics."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .contracts import (
    ControlState,
    EVIDENCE_CANDIDATE,
    EVIDENCE_VETTED_REAL,
    MOVING_REGION_SIZE,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    VIDEO_FPS,
)
from .placement import SubjectPlacement, place_subject
from .render import CharacterSourcePack, FaceCropTransform, ROIAnchors, build_synthetic_fixture_pack


# ---------------------------------------------------------------------------
# Exact IEC 61966-2-1 sRGB <-> Linear-Light float32 conversion (fast LUTs)
# ---------------------------------------------------------------------------

def _build_srgb_u8_to_linear_lut() -> np.ndarray:
    x = np.arange(256, dtype=np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def _build_linear_to_srgb_u8_lut(size: int = 16384) -> np.ndarray:
    x = np.linspace(0.0, 1.0, size + 1, dtype=np.float64)
    srgb = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


_SRGB_U8_TO_LIN_LUT = _build_srgb_u8_to_linear_lut()
_LIN_LUT_MAX = 16384
_LIN_TO_SRGB_U8_LUT = _build_linear_to_srgb_u8_lut(_LIN_LUT_MAX)


def srgb_to_linear(img: np.ndarray) -> np.ndarray:
    """Convert sRGB uint8 [0..255] or float32 [0..1] into linear-light float32 [0..1]."""
    if img.dtype == np.uint8:
        return _SRGB_U8_TO_LIN_LUT[img]
    x = np.clip(img.astype(np.float32), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    """Convert linear-light float32 [0..1] back to sRGB uint8 [0..255] via exact 16384-bin LUT."""
    idx = np.clip(np.rint(np.clip(lin, 0.0, 1.0) * _LIN_LUT_MAX), 0, _LIN_LUT_MAX).astype(np.int32)
    return _LIN_TO_SRGB_U8_LUT[idx]


def _torch_srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.04045, x / 12.92, torch.pow((x + 0.055) / 1.055, 2.4))


def _torch_linear_to_srgb_u8(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    srgb = torch.where(x <= 0.0031308, x * 12.92, 1.055 * torch.pow(x.clamp_min(1e-12), 1.0 / 2.4) - 0.055)
    return (srgb.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)


# ---------------------------------------------------------------------------
# Optional occlusion-masked same-character oral interior atlas (ablatable)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OralAtlasEntry:
    """Curated same-character mouth interior texture indexed by (opening, roundness, yaw)."""

    opening: float
    roundness: float
    yaw_deg: float
    rgb_patch: np.ndarray  # (H, W, 3) uint8 sRGB


class OralInteriorAtlas:
    """Mouth-local occlusion-masked interior layer with zero crossfade and zero alpha at seal."""

    def __init__(self, entries: Sequence[OralAtlasEntry] = ()) -> None:
        self.entries = list(entries)

    @classmethod
    def synthetic_fixture_atlas(cls) -> "OralInteriorAtlas":
        """Build a tiny synthetic oral-interior atlas strictly for ablation & contract tests."""
        entries: list[OralAtlasEntry] = []
        for opening in (0.35, 0.75):
            for roundness in (0.0, 0.8):
                for yaw in (-10.0, 0.0, 10.0):
                    h, w = 48, 96
                    patch = np.zeros((h, w, 3), dtype=np.uint8)
                    patch[:, :] = (46, 22, 24)
                    shift_x = int(round(yaw * 0.45))
                    tooth_h = int(round(14 + 4 * opening))
                    cv2.rectangle(patch, (16 + shift_x, 0), (w - 16 + shift_x, tooth_h), (234, 229, 220), -1)
                    for tx in range(24 + shift_x, w - 18 + shift_x, 10):
                        cv2.line(patch, (tx, 0), (tx, tooth_h), (206, 198, 188), 1)
                    entries.append(OralAtlasEntry(opening=opening, roundness=roundness, yaw_deg=yaw, rgb_patch=patch))
        return cls(entries)

    def select_entry(self, opening: float, roundness: float, yaw_deg: float) -> OralAtlasEntry | None:
        """Select exactly ONE nearest atlas entry (never crossfades two sets of teeth)."""
        if not self.entries:
            return None
        return min(
            self.entries,
            key=lambda e: (
                (e.opening - opening) ** 2
                + 0.75 * (e.roundness - roundness) ** 2
                + ((e.yaw_deg - yaw_deg) / 15.0) ** 2
            ),
        )

    def apply_linear(
        self,
        face_lin_512: np.ndarray,
        *,
        state: ControlState,
        roi: ROIAnchors,
    ) -> tuple[np.ndarray, float]:
        """Composite occlusion-masked interior strictly behind the inner lip contour in linear light.

        Invariant: at seal (`seal >= 0.45` or `jaw <= 0.08`), alpha is strictly 0.0.
        """
        seal = float(state.controls.get("seal", 0.0))
        opening = float(state.controls.get("jaw", 0.0))
        roundness = float(state.controls.get("round", 0.0))
        spread = float(state.controls.get("spread", 0.0))

        if not self.entries or seal >= 0.45 or opening <= 0.08:
            return face_lin_512, 0.0

        entry = self.select_entry(opening, roundness, state.yaw_deg)
        if entry is None:
            return face_lin_512, 0.0

        # Locate actual dark oral cavity centroid near mouth anchor so alignment stays behind inner lips
        mx = roi.mouth_center[0] + state.yaw_deg * 2.15
        my = roi.mouth_center[1] + state.pitch_deg * 1.85
        sx0 = max(0, int(round(mx - 42)))
        sx1 = min(MOVING_REGION_SIZE, int(round(mx + 42)))
        sy0 = max(0, int(round(my - 32)))
        sy1 = min(MOVING_REGION_SIZE, int(round(my + 32)))
        search_lum = (
            0.2126 * face_lin_512[sy0:sy1, sx0:sx1, 0]
            + 0.7152 * face_lin_512[sy0:sy1, sx0:sx1, 1]
            + 0.0722 * face_lin_512[sy0:sy1, sx0:sx1, 2]
        )
        dark_w = np.clip(0.24 - search_lum, 0.0, 0.24)
        if float(dark_w.sum()) > 1.5:
            yy_s, xx_s = np.mgrid[sy0:sy1, sx0:sx1].astype(np.float32)
            mx = float((dark_w * xx_s).sum() / dark_w.sum())
            my = float((dark_w * yy_s).sum() / dark_w.sum())

        half_w = float(np.clip(30.0 + 10.0 * spread - 12.0 * roundness, 12.0, 42.0))
        half_h = float(np.clip(14.0 * (opening - 0.08), 0.0, 14.0))
        if half_h < 2.0:
            return face_lin_512, 0.0

        alpha_strength = float(np.clip((opening - 0.08) / 0.35, 0.0, 1.0) * (1.0 - seal / 0.45))
        if alpha_strength <= 1e-4:
            return face_lin_512, 0.0

        x0 = max(0, int(round(mx - half_w)))
        x1 = min(MOVING_REGION_SIZE, int(round(mx + half_w)))
        y0 = max(0, int(round(my - half_h)))
        y1 = min(MOVING_REGION_SIZE, int(round(my + half_h)))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return face_lin_512, 0.0

        pw, ph = x1 - x0, y1 - y0
        patch_lin = srgb_to_linear(cv2.resize(entry.rgb_patch, (pw, ph), interpolation=cv2.INTER_LINEAR))
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        nx = (xx - (pw - 1) * 0.5) / max(1.0, pw * 0.5)
        ny = (yy - (ph - 1) * 0.5) / max(1.0, ph * 0.5)
        r = np.sqrt(nx * nx + ny * ny)
        # Strictly zero outside r >= 0.90; occlusion-gated by dark cavity luminance so lips/skin are never painted over
        roi_slice = face_lin_512[y0:y1, x0:x1]
        roi_lum = 0.2126 * roi_slice[:, :, 0] + 0.7152 * roi_slice[:, :, 1] + 0.0722 * roi_slice[:, :, 2]
        cavity_gate = np.clip((0.30 - roi_lum) / 0.16, 0.0, 1.0)
        aperture_mask = np.clip((0.90 - r) / 0.30, 0.0, 1.0) * cavity_gate * alpha_strength

        out = face_lin_512.copy()
        a3 = aperture_mask[:, :, None]
        out[y0:y1, x0:x1] = roi_slice * (1.0 - a3) + patch_lin * a3
        return out, float(aperture_mask.max())


# ---------------------------------------------------------------------------
# Layered hair / neck / collar / shoulder mesh deformer + linear compositor
# ---------------------------------------------------------------------------


@dataclass
class TorsoDynamicsState:
    shoulder_yaw_deg: float = 0.0
    shoulder_roll_deg: float = 0.0
    shoulder_pitch_deg: float = 0.0
    breath_rise_px: float = 0.0
    breath_expand_px: float = 0.0


@dataclass
class CompositeDiagnostics:
    output_resolution: tuple[int, int]
    moving_region_resolution: tuple[int, int]
    boundary_seam_l1_linear: float
    background_restoration_l1_u8: float
    oral_interior_enabled: bool
    oral_interior_max_alpha: float
    torso_state: TorsoDynamicsState
    compose_ns: int


class WholeShotCompositor:
    """Composites 512x512 face into 1280x720 shot with torso mesh warp & linear-light blending.

    Supports both deterministic CPU composition (fast 16384-entry LUT) and CUDA linear-light
    composition (zero GPU->CPU->GPU roundtrip for the 512^2 moving region).
    """

    def __init__(
        self,
        source_pack: CharacterSourcePack,
        *,
        fps: int = VIDEO_FPS,
        oral_atlas: OralInteriorAtlas | None = None,
        enable_oral_interior: bool = False,
        disclosure_label: str = "AI Character (Local Research Demo)",
        device: str | torch.device = "cpu",
    ) -> None:
        self.pack = source_pack
        self.fps = int(fps)
        self.dt = 1.0 / float(self.fps)
        self.oral_atlas = oral_atlas
        self.enable_oral_interior = bool(enable_oral_interior)
        self.disclosure_label = disclosure_label
        dev = torch.device(device)
        self.use_cuda = bool(dev.type == "cuda" and torch.cuda.is_available() and not self.enable_oral_interior)
        self.device = dev if self.use_cuda else torch.device("cpu")

        # Precompute immutable linear-light buffers ONCE.
        self._bg_lin = srgb_to_linear(source_pack.clean_backdrop_720p)
        self._src_lin = srgb_to_linear(source_pack.source_portrait_720p)
        self._src_matte = source_pack.subject_matte_720p.astype(np.float32)
        self._face_blend_mask_512 = source_pack.face_blend_mask_512.astype(np.float32)
        self._hairline_alpha_512 = source_pack.hairline_alpha_512.astype(np.float32)

        self._base_y, self._base_x = np.mgrid[0:OUTPUT_HEIGHT, 0:OUTPUT_WIDTH].astype(np.float32)
        self._precompute_torso_weights()

        self._sh_yaw = 0.0
        self._sh_pitch = 0.0
        self._sh_roll = 0.0

        # Precompute crop slice geometry once
        tx = self.pack.crop_transform
        x0, y0 = tx.top_left()
        crop_sz = int(round(tx.crop_size_px))
        self._crop_sz = crop_sz
        self._sx0 = max(0, -x0)
        self._sy0 = max(0, -y0)
        self._dx0 = max(0, x0)
        self._dy0 = max(0, y0)
        self._cw = min(crop_sz - self._sx0, OUTPUT_WIDTH - self._dx0)
        self._ch = min(crop_sz - self._sy0, OUTPUT_HEIGHT - self._dy0)

        self._whole_head = self.pack.evidence_class in (EVIDENCE_CANDIDATE, EVIDENCE_VETTED_REAL)
        if self._whole_head:
            # LivePortrait already renders the moving silhouette AND the room
            # it reveals. A second, source-pose matte would cut through the
            # moving jaw, mouth and eyes. Feather outside the swept head and
            # into the collar, leaving the decoder in sole control of the face.
            matte = self._src_matte[self._dy0:self._dy0 + self._ch, self._dx0:self._dx0 + self._cw]
            outside = cv2.distanceTransform((matte < 0.1).astype(np.uint8), cv2.DIST_L2, 5)
            y, x = np.ogrid[self._sy0:self._sy0 + self._ch, self._sx0:self._sx0 + self._cw]
            scale = crop_sz / MOVING_REGION_SIZE
            side = np.minimum(x, crop_sz - 1 - x) / (32 * scale)
            # The crown is only ~16 px from the top of this crop. Extend
            # the fade over the wall as the silhouette curves away, so a
            # slight plate exposure mismatch cannot outline the crop.
            top_fade = 12 * scale + np.minimum(2 * outside, 60 * scale)
            vertical = np.minimum(y / top_fade, (crop_sz - 1 - y) / (28 * scale))
            envelope = (64 * scale - outside) / (32 * scale)
            t = np.clip(np.minimum(envelope, np.minimum(side, vertical)), 0, 1).astype(np.float32)
            self._static_face_weight = t * t * (3 - 2 * t)
        else:
            # The drawing fixture supplies a face only, without a moving head.
            bm = self._face_blend_mask_512
            hk = self._hairline_alpha_512
            if crop_sz != MOVING_REGION_SIZE:
                bm = cv2.resize(bm, (crop_sz, crop_sz))
                hk = cv2.resize(hk, (crop_sz, crop_sz))
            weight = np.clip(bm * (1.0 - 0.55 * (1.0 - bm) * hk), 0.0, 1.0)
            self._static_face_weight = weight[self._sy0:self._sy0 + self._ch, self._sx0:self._sx0 + self._cw]
        self._seam_ring = (self._static_face_weight > 0.15) & (self._static_face_weight < 0.85)

        if self.use_cuda:
            self._init_cuda_buffers()

    def _init_cuda_buffers(self) -> None:
        dev = self.device
        # Pack (R, G, B, matte) into one 4-channel linear texture for a single bilinear grid_sample!
        src_rgba = np.concatenate([self._src_lin, self._src_matte[:, :, None]], axis=-1)
        self._g_src_rgba = torch.from_numpy(src_rgba).permute(2, 0, 1).unsqueeze(0).contiguous().to(dev)
        self._g_bg_lin = torch.from_numpy(self._bg_lin).permute(2, 0, 1).unsqueeze(0).contiguous().to(dev)
        self._g_base_x = torch.from_numpy(self._base_x).to(dev)
        self._g_base_y = torch.from_numpy(self._base_y).to(dev)
        self._g_dx_norm = torch.from_numpy((self._base_x - self._neck_pivot[0]) / 260.0).to(dev)
        self._g_hx = torch.from_numpy(self._base_x - self.pack.crop_transform.center_x).to(dev)
        self._g_hy = torch.from_numpy(self._base_y - self.pack.crop_transform.center_y).to(dev)
        self._g_w_torso = torch.from_numpy(self._w_torso).to(dev)
        self._g_w_neck = torch.from_numpy(self._w_neck_bridge).to(dev)
        self._g_w_head = torch.from_numpy(self._w_head_shell).to(dev)
        self._g_face_w = torch.from_numpy(self._static_face_weight).unsqueeze(0).unsqueeze(0).to(dev)
        self._g_seam_ring = torch.from_numpy(self._seam_ring).to(dev)

    def reset_dynamics(self) -> None:
        self._sh_yaw = 0.0
        self._sh_pitch = 0.0
        self._sh_roll = 0.0

    def _precompute_torso_weights(self) -> None:
        sa = self.pack.shoulder_anchors
        neck_x, neck_y = sa.get("neck_pivot_xy", (640.0, 470.0))
        chest_x, chest_y = sa.get("chest_breath_anchor_xy", (640.0, 640.0))
        self._neck_pivot = (float(neck_x), float(neck_y))
        self._chest_anchor = (float(chest_x), float(chest_y))

        below_neck = np.clip((self._base_y - (neck_y - 45.0)) / 120.0, 0.0, 1.0)
        chest_r = np.sqrt(((self._base_x - chest_x) / 360.0) ** 2 + ((self._base_y - chest_y) / 240.0) ** 2)
        chest_w = np.exp(-0.85 * (chest_r**2)) * below_neck
        above_neck = 1.0 - below_neck
        head_r = np.sqrt(((self._base_x - neck_x) / 280.0) ** 2 + ((self._base_y - (neck_y - 190.0)) / 270.0) ** 2)
        head_w = np.exp(-0.9 * (head_r**2)) * above_neck

        bottom_pin = np.clip((OUTPUT_HEIGHT - 1.0 - self._base_y) / 36.0, 0.0, 1.0)
        self._w_torso = (chest_w * bottom_pin).astype(np.float32)
        self._w_neck_bridge = (
            np.exp(-(((self._base_y - neck_y) / 75.0) ** 2))
            * np.exp(-(((self._base_x - neck_x) / 190.0) ** 2))
        ).astype(np.float32)
        self._w_head_shell = head_w.astype(np.float32)

    def _step_torso_dynamics(self, state: ControlState) -> TorsoDynamicsState:
        alpha = 1.0 - math.exp(-self.dt / 0.28)
        self._sh_yaw += alpha * (0.30 * state.yaw_deg - self._sh_yaw)
        self._sh_pitch += alpha * (0.25 * state.pitch_deg - self._sh_pitch)
        self._sh_roll += alpha * (0.32 * state.roll_deg - self._sh_roll)

        b_wave = 0.5 * (1.0 - math.cos(state.breath_phase_rad))
        breath_rise = float(2.8 * state.breath_amplitude * b_wave)
        breath_expand = float(1.8 * state.breath_amplitude * b_wave)
        return TorsoDynamicsState(
            shoulder_yaw_deg=float(self._sh_yaw),
            shoulder_roll_deg=float(self._sh_roll),
            shoulder_pitch_deg=float(self._sh_pitch),
            breath_rise_px=breath_rise,
            breath_expand_px=breath_expand,
        )

    def _build_torso_remap(self, state: ControlState, torso: TorsoDynamicsState) -> tuple[np.ndarray, np.ndarray]:
        """Compute camera-space backward sampling maps (map_x, map_y) including coherent head-shell roll."""
        nx, _ = self._neck_pivot
        dx_from_center = (self._base_x - nx) / 260.0

        # Head shell moves & rolls coherently with the 512 moving region so hairline never ghosts under roll.
        roll_rad = math.radians(state.roll_deg)
        cr, sr = math.cos(roll_rad), math.sin(roll_rad)
        hx = self._base_x - self.pack.crop_transform.center_x
        hy = self._base_y - self.pack.crop_transform.center_y
        roll_dx = (cr - 1.0) * hx - sr * hy
        roll_dy = sr * hx + (cr - 1.0) * hy

        head_tx = state.yaw_deg * 0.42 + roll_dx
        head_ty = state.pitch_deg * 0.35 - 0.35 * torso.breath_rise_px + roll_dy

        neck_tx = 0.55 * (state.yaw_deg * 0.42) + 0.45 * (torso.shoulder_yaw_deg * 0.9)
        neck_ty = 0.50 * (state.pitch_deg * 0.35) - 0.65 * torso.breath_rise_px

        torso_tx = torso.shoulder_yaw_deg * 1.15 + dx_from_center * torso.breath_expand_px
        torso_ty = (
            -torso.breath_rise_px
            + dx_from_center * (torso.shoulder_roll_deg * 1.45)
            + torso.shoulder_pitch_deg * 0.55
        )

        disp_x = self._w_head_shell * head_tx + self._w_neck_bridge * neck_tx + self._w_torso * torso_tx
        disp_y = self._w_head_shell * head_ty + self._w_neck_bridge * neck_ty + self._w_torso * torso_ty

        return (self._base_x - disp_x).astype(np.float32), (self._base_y - disp_y).astype(np.float32)

    def _compose_cuda(
        self,
        face_rgb_512: np.ndarray | None,
        face_gpu_512: torch.Tensor | None,
        state: ControlState,
        torso: TorsoDynamicsState,
        placement: SubjectPlacement | None,
    ) -> tuple[np.ndarray, float, float]:
        with torch.no_grad():
            roll_rad = math.radians(state.roll_deg)
            cr, sr = math.cos(roll_rad), math.sin(roll_rad)
            roll_dx = (cr - 1.0) * self._g_hx - sr * self._g_hy
            roll_dy = sr * self._g_hx + (cr - 1.0) * self._g_hy

            head_tx = state.yaw_deg * 0.42 + roll_dx
            head_ty = state.pitch_deg * 0.35 - 0.35 * torso.breath_rise_px + roll_dy
            neck_tx = 0.55 * (state.yaw_deg * 0.42) + 0.45 * (torso.shoulder_yaw_deg * 0.9)
            neck_ty = 0.50 * (state.pitch_deg * 0.35) - 0.65 * torso.breath_rise_px
            torso_tx = torso.shoulder_yaw_deg * 1.15 + self._g_dx_norm * torso.breath_expand_px
            torso_ty = (
                -torso.breath_rise_px
                + self._g_dx_norm * (torso.shoulder_roll_deg * 1.45)
                + torso.shoulder_pitch_deg * 0.55
            )

            map_x = self._g_base_x - (self._g_w_head * head_tx + self._g_w_neck * neck_tx + self._g_w_torso * torso_tx)
            map_y = self._g_base_y - (self._g_w_head * head_ty + self._g_w_neck * neck_ty + self._g_w_torso * torso_ty)

            grid_x = (map_x * (2.0 / (OUTPUT_WIDTH - 1))) - 1.0
            grid_y = (map_y * (2.0 / (OUTPUT_HEIGHT - 1))) - 1.0
            grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)

            warped_rgba = F.grid_sample(
                self._g_src_rgba, grid, mode="bilinear", padding_mode="border", align_corners=True
            )
            warped_src = warped_rgba[:, :3]
            warped_matte = warped_rgba[:, 3:4].clamp(0.0, 1.0)

            shot_lin = warped_src * warped_matte + self._g_bg_lin * (1.0 - warped_matte)

            if face_gpu_512 is not None:
                face_srgb = face_gpu_512.float()
            else:
                assert face_rgb_512 is not None
                face_srgb = (
                    torch.from_numpy(face_rgb_512)
                    .to(self.device, non_blocking=True)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .float()
                    / 255.0
                )
            face_lin = _torch_srgb_to_linear(face_srgb)
            if self._crop_sz != MOVING_REGION_SIZE:
                face_lin = F.interpolate(face_lin, size=(self._crop_sz, self._crop_sz), mode="bilinear", align_corners=False)

            fg = face_lin[:, :, self._sy0 : self._sy0 + self._ch, self._sx0 : self._sx0 + self._cw]
            bg = shot_lin[:, :, self._dy0 : self._dy0 + self._ch, self._dx0 : self._dx0 + self._cw]
            loc_m = warped_matte[:, :, self._dy0 : self._dy0 + self._ch, self._dx0 : self._dx0 + self._cw]
            eff_w = self._g_face_w if self._whole_head else self._g_face_w * loc_m

            seam_diff = (fg - bg).abs().mean(dim=1)[0]
            seam_l1 = float(seam_diff[self._g_seam_ring].mean().item()) if bool(self._g_seam_ring.any()) else 0.0

            shot_lin[:, :, self._dy0 : self._dy0 + self._ch, self._dx0 : self._dx0 + self._cw] = (
                fg * eff_w + bg * (1.0 - eff_w)
            )
            if placement is not None:
                # Account for coverage beyond the original matte on head turns.
                loc_m.copy_(eff_w + (1.0 - eff_w) * loc_m)
                shot_lin, warped_matte = place_subject(
                    shot_lin, self._g_bg_lin, warped_matte, placement,
                    (self._g_base_x, self._g_base_y),
                    (self.pack.crop_transform.center_x, self.pack.crop_transform.center_y),
                )
            u8_gpu = _torch_linear_to_srgb_u8(shot_lin[0]).permute(1, 2, 0).contiguous()

            # Sampled pure-background check (strided by 4 for sub-0.1ms diagnostic)
            pure_bg = warped_matte[0, 0, ::4, ::4] < 0.01
            if bool(pure_bg.any()):
                bg_u8 = _torch_linear_to_srgb_u8(self._g_bg_lin[0, :, ::4, ::4]).permute(1, 2, 0).float()
                fr_u8 = u8_gpu[::4, ::4, :].float()
                bg_err = float((fr_u8[pure_bg] - bg_u8[pure_bg]).abs().mean().item())
            else:
                bg_err = 0.0

            frame_u8 = u8_gpu.cpu().numpy()
            return frame_u8, seam_l1, bg_err

    def compose(
        self,
        face_rgb_512: np.ndarray,
        state: ControlState,
        *,
        stamp_disclosure: bool = False,
        evidence_class: str | None = None,
        face_gpu_512: torch.Tensor | None = None,
        placement: SubjectPlacement | None = None,
    ) -> tuple[np.ndarray, CompositeDiagnostics]:
        """Composite 512x512 rendered region into 1280x720 shot in linear light."""
        t0 = time.perf_counter_ns()
        if placement is not None and not self.use_cuda:
            raise ValueError("The experimental placement path requires the CUDA compositor")
        torso = self._step_torso_dynamics(state)
        oral_max_alpha = 0.0

        if self.use_cuda:
            frame_u8, seam_l1, bg_err = self._compose_cuda(face_rgb_512, face_gpu_512, state, torso, placement)
        else:
            if face_rgb_512.shape != (MOVING_REGION_SIZE, MOVING_REGION_SIZE, 3):
                raise ValueError(f"Expected 512x512x3 face region, got {face_rgb_512.shape}")

            map_x, map_y = self._build_torso_remap(state, torso)
            warped_src_lin = cv2.remap(
                self._src_lin, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            warped_matte = cv2.remap(
                self._src_matte, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
            )
            warped_matte = np.clip(warped_matte, 0.0, 1.0)

            m3 = warped_matte[:, :, None]
            shot_lin = warped_src_lin * m3 + self._bg_lin * (1.0 - m3)

            face_lin = srgb_to_linear(face_rgb_512)
            if self.enable_oral_interior and self.oral_atlas is not None:
                face_lin, oral_max_alpha = self.oral_atlas.apply_linear(
                    face_lin,
                    state=state,
                    roi=self.pack.roi_anchors,
                )

            if self._crop_sz != MOVING_REGION_SIZE:
                face_placed = cv2.resize(face_lin, (self._crop_sz, self._crop_sz), interpolation=cv2.INTER_LINEAR)
            else:
                face_placed = face_lin

            local_matte = warped_matte[self._dy0 : self._dy0 + self._ch, self._dx0 : self._dx0 + self._cw]
            eff_mask = self._static_face_weight if self._whole_head else self._static_face_weight * local_matte
            bg_roi = shot_lin[self._dy0 : self._dy0 + self._ch, self._dx0 : self._dx0 + self._cw]
            fg_roi = face_placed[self._sy0 : self._sy0 + self._ch, self._sx0 : self._sx0 + self._cw]
            seam_l1 = float(np.mean(np.abs(fg_roi[self._seam_ring] - bg_roi[self._seam_ring]))) if np.any(self._seam_ring) else 0.0

            em3 = eff_mask[:, :, None]
            shot_lin[self._dy0 : self._dy0 + self._ch, self._dx0 : self._dx0 + self._cw] = fg_roi * em3 + bg_roi * (1.0 - em3)
            frame_u8 = linear_to_srgb_u8(shot_lin)

            pure_bg = warped_matte[::4, ::4] < 0.01
            if np.any(pure_bg):
                bg_err = float(
                    np.mean(
                        np.abs(
                            frame_u8[::4, ::4][pure_bg].astype(np.float32)
                            - self.pack.clean_backdrop_720p[::4, ::4][pure_bg].astype(np.float32)
                        )
                    )
                )
            else:
                bg_err = 0.0

        ev_cls = evidence_class or self.pack.evidence_class
        if stamp_disclosure:
            frame_u8 = stamp_disclosure_and_evidence(frame_u8, self.disclosure_label, ev_cls)

        diag = CompositeDiagnostics(
            output_resolution=(OUTPUT_WIDTH, OUTPUT_HEIGHT),
            moving_region_resolution=(MOVING_REGION_SIZE, MOVING_REGION_SIZE),
            boundary_seam_l1_linear=seam_l1,
            background_restoration_l1_u8=bg_err,
            oral_interior_enabled=self.enable_oral_interior,
            oral_interior_max_alpha=oral_max_alpha,
            torso_state=torso,
            compose_ns=time.perf_counter_ns() - t0,
        )
        return frame_u8, diag


# ---------------------------------------------------------------------------
# Disclosure badge, diagnostic crops, and raw vs compressed comparison tools
# ---------------------------------------------------------------------------


def stamp_disclosure_and_evidence(
    frame_rgb: np.ndarray,
    disclosure_label: str,
    evidence_class: str,
) -> np.ndarray:
    """Add visible AI disclosure label and unmistakable fixture banner when not vetted."""
    out = frame_rgb.copy()
    pad_x, pad_y = 14, 10
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    thick = 1
    (tw, th), _ = cv2.getTextSize(disclosure_label, font, scale, thick)
    x0, y0 = 18, OUTPUT_HEIGHT - 18 - th - 2 * pad_y
    x1, y1 = x0 + tw + 2 * pad_x, OUTPUT_HEIGHT - 18
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(roi * 0.42 + np.array([18.0, 20.0, 24.0]) * 0.58, 0, 255).astype(np.uint8)
    cv2.putText(out, disclosure_label, (x0 + pad_x, y1 - pad_y), font, scale, (238, 240, 244), thick, cv2.LINE_AA)

    if evidence_class != EVIDENCE_VETTED_REAL:
        banner = "AI PORTRAIT PREVIEW" if evidence_class == EVIDENCE_CANDIDATE else f"DIAGNOSTIC FIXTURE ({evidence_class}) - NOT A VETTED HUMAN VISUAL PASS"
        (bw, bh), _ = cv2.getTextSize(banner, font, 0.54, 1)
        bx0, by0 = 18, 16
        bx1, by1 = min(OUTPUT_WIDTH - 18, bx0 + bw + 24), by0 + bh + 18
        broi = out[by0:by1, bx0:bx1].astype(np.float32)
        out[by0:by1, bx0:bx1] = np.clip(broi * 0.30 + np.array([150.0, 48.0, 24.0]) * 0.70, 0, 255).astype(np.uint8)
        cv2.putText(out, banner, (bx0 + 12, by1 - 8), font, 0.54, (255, 246, 232), 1, cv2.LINE_AA)
    return out


def _safe_crop(img: np.ndarray, cx: float, cy: float, w: int, h: int) -> np.ndarray:
    H, W = img.shape[:2]
    x0 = int(np.clip(round(cx - w * 0.5), 0, max(0, W - w)))
    y0 = int(np.clip(round(cy - h * 0.5), 0, max(0, H - h)))
    return img[y0 : y0 + h, x0 : x0 + w].copy()


def extract_diagnostic_crops(
    frame_720p: np.ndarray,
    crop_tx: FaceCropTransform,
    roi: ROIAnchors,
) -> dict[str, np.ndarray]:
    """Extract 100%-resolution diagnostic crops (mouth, eyes, hairline/ear, jaw/collar)."""
    x0, y0 = crop_tx.top_left()
    scale = crop_tx.crop_size_px / float(MOVING_REGION_SIZE)

    def to_720(pt: tuple[float, float]) -> tuple[float, float]:
        return x0 + pt[0] * scale, y0 + pt[1] * scale

    mx, my = to_720(roi.mouth_center)
    ex = 0.5 * (to_720(roi.left_eye)[0] + to_720(roi.right_eye)[0])
    ey = 0.5 * (to_720(roi.left_eye)[1] + to_720(roi.right_eye)[1])
    hx, hy = to_720(roi.hairline_top)
    cx, cy = to_720(roi.chin)

    return {
        "mouth": _safe_crop(frame_720p, mx, my, 180, 120),
        "eyes": _safe_crop(frame_720p, ex, ey - 8, 240, 110),
        "hairline_ear": _safe_crop(frame_720p, hx - 60, hy + 55, 220, 160),
        "jaw_collar": _safe_crop(frame_720p, cx, cy + 55, 240, 160),
    }


def compute_psnr_ssim(ref_rgb: np.ndarray, test_rgb: np.ndarray) -> dict[str, float]:
    """Compute PSNR (dB) and luminance SSIM between two RGB uint8 frames."""
    a = ref_rgb.astype(np.float64)
    b = test_rgb.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    psnr = 99.0 if mse < 1e-10 else float(10.0 * math.log10((255.0**2) / mse))

    ya = (0.2126 * a[:, :, 0] + 0.7152 * a[:, :, 1] + 0.0722 * a[:, :, 2]).astype(np.float32)
    yb = (0.2126 * b[:, :, 0] + 0.7152 * b[:, :, 1] + 0.0722 * b[:, :, 2]).astype(np.float32)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = cv2.GaussianBlur(ya, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(yb, (11, 11), 1.5)
    sig_a2 = cv2.GaussianBlur(ya * ya, (11, 11), 1.5) - mu_a * mu_a
    sig_b2 = cv2.GaussianBlur(yb * yb, (11, 11), 1.5) - mu_b * mu_b
    sig_ab = cv2.GaussianBlur(ya * yb, (11, 11), 1.5) - mu_a * mu_b
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)) / (
        (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a2 + sig_b2 + c2)
    )
    return {
        "psnr_db": round(psnr, 3),
        "ssim": round(float(np.mean(ssim_map)), 5),
        "mae_u8": round(float(np.mean(np.abs(a - b))), 4),
    }


def build_raw_vs_compressed_panel(
    raw_720p: np.ndarray,
    compressed_720p: np.ndarray,
    crop_tx: FaceCropTransform,
    roi: ROIAnchors,
    *,
    title: str = "Raw vs H.264 Compressed Comparison",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build side-by-side raw vs compressed panel with zoomed anatomical crops and metrics."""
    full_metrics = compute_psnr_ssim(raw_720p, compressed_720p)
    raw_crops = extract_diagnostic_crops(raw_720p, crop_tx, roi)
    cmp_crops = extract_diagnostic_crops(compressed_720p, crop_tx, roi)
    crop_metrics = {name: compute_psnr_ssim(raw_crops[name], cmp_crops[name]) for name in raw_crops}

    raw_half = cv2.resize(raw_720p, (640, 360), interpolation=cv2.INTER_AREA)
    cmp_half = cv2.resize(compressed_720p, (640, 360), interpolation=cv2.INTER_AREA)
    diff = np.clip(np.abs(raw_720p.astype(np.int16) - compressed_720p.astype(np.int16)) * 6, 0, 255).astype(np.uint8)
    diff_tile = cv2.resize(diff, (320, 360), interpolation=cv2.INTER_AREA)

    crop_order = ("mouth", "eyes", "hairline_ear", "jaw_collar")
    bottom_cols = []
    for cname in crop_order:
        rc = cv2.resize(raw_crops[cname], (400, 160), interpolation=cv2.INTER_NEAREST)
        cc = cv2.resize(cmp_crops[cname], (400, 160), interpolation=cv2.INTER_NEAREST)
        cm = crop_metrics[cname]
        cv2.putText(rc, f"RAW {cname}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(rc, f"RAW {cname}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(
            cc,
            f"H264 {cname} PSNR={cm['psnr_db']:.1f}dB SSIM={cm['ssim']:.4f}",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            cc,
            f"H264 {cname} PSNR={cm['psnr_db']:.1f}dB SSIM={cm['ssim']:.4f}",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
        bottom_cols.append(np.vstack([rc, cc]))

    header = np.full((44, 1600, 3), 24, dtype=np.uint8)
    hdr_txt = (
        f"{title} | Full 720p PSNR={full_metrics['psnr_db']:.2f} dB, "
        f"SSIM={full_metrics['ssim']:.4f}, MAE={full_metrics['mae_u8']:.2f}"
    )
    cv2.putText(header, hdr_txt, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 242, 246), 1, cv2.LINE_AA)

    # Place tile labels in bottom-right so they never overlap the top fixture banner or bottom-left disclosure pill.
    cv2.putText(raw_half, "RAW 1280x720", (474, 344), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (16, 16, 16), 3, cv2.LINE_AA)
    cv2.putText(raw_half, "RAW 1280x720", (474, 344), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(cmp_half, "H.264 1280x720", (464, 344), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (16, 16, 16), 3, cv2.LINE_AA)
    cv2.putText(cmp_half, "H.264 1280x720", (464, 344), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(diff_tile, "6x |RAW - H264|", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 230, 120), 2, cv2.LINE_AA)

    top_row = np.hstack([raw_half, cmp_half, diff_tile])
    bottom_row = np.hstack(bottom_cols)
    panel = np.vstack([header, top_row, bottom_row])
    return panel, {"full_720p": full_metrics, "crops": crop_metrics}


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test V3 R1 linear-light 512-in-720p compositor on fixture.")
    parser.add_argument("--out", type=Path, default=Path("v3/artifacts/r1/compose_fixture_smoke.png"))
    parser.add_argument("--enable-oral-interior", action="store_true")
    parser.add_argument("--yaw", type=float, default=8.0)
    parser.add_argument("--jaw", type=float, default=0.6)
    args = parser.parse_args(argv)

    pack = build_synthetic_fixture_pack()
    atlas = OralInteriorAtlas.synthetic_fixture_atlas() if args.enable_oral_interior else None
    comp = WholeShotCompositor(pack, oral_atlas=atlas, enable_oral_interior=args.enable_oral_interior)
    st = ControlState(
        yaw_deg=args.yaw,
        pitch_deg=1.5,
        roll_deg=-1.0,
        controls={"jaw": args.jaw},
        breath_phase_rad=math.pi * 0.5,
    )
    frame, diag = comp.compose(pack.source_crop_512, st, stamp_disclosure=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    print(
        json.dumps(
            {
                "output": str(args.out),
                "evidence_class": pack.evidence_class,
                "output_resolution": diag.output_resolution,
                "moving_region_resolution": diag.moving_region_resolution,
                "boundary_seam_l1_linear": round(diag.boundary_seam_l1_linear, 5),
                "background_restoration_l1_u8": round(diag.background_restoration_l1_u8, 5),
                "oral_interior_max_alpha": round(diag.oral_interior_max_alpha, 4),
                "compose_ns": diag.compose_ns,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
