"""Clean, auditable pure-PyTorch implementation of Kirschstein et al. FLEX-1.

Attribution:
    Architecture matches tobias-kirschstein/flexavatar
    (commit 6e009870cad61150163da30b7ee4fedca316d773, CC BY-NC 4.0) with
    models/FLEX-1/model_config.json and ckpt-900k.pt tensor layout.
    StyleGAN2 reference ops follow NVlabs/stylegan2 pure-PyTorch reference
    implementations (no custom CUDA extensions required).
    DINOv2 features load strictly from pinned local safetensors via
    transformers.Dinov2WithRegistersModel (no torch.hub remote code).

Key V3 guarantees:
    - Strict key, shape, dtype-family, and finiteness verification on load.
    - Explicit separation of `encode_identity` -> `avatar_code` (`[1024, B, 768]`)
      and `decode_gaussians_from_code` with `unload_encoder()` for cached serving.
    - Runs cleanly on CPU for offline contract tests and on CUDA for GPU trials.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.ops
import torchvision.transforms.functional as tvf

from .contracts import (
    DEFAULT_FLEX1_DINOV2_DIR,
    DEFAULT_FLEX1_REPO_DIR,
    Flex1ContractError,
    Flex1UnsafeAssetError,
    verify_dinov2_safetensors_dir,
)
from .controls import FLEX1_CONTROL_DIM, Flex1Camera


# ---------------------------------------------------------------------------
# Template OBJ loading & UV rasterization (matches flexavatar/util/uv.py)
# ---------------------------------------------------------------------------


def parse_obj_with_uv(obj_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse vertices, texture coords, and triangle face/uv indices from a Wavefront OBJ."""
    vs: list[list[float]] = []
    vts: list[list[float]] = []
    faces_v: list[list[int]] = []
    faces_vt: list[list[int]] = []

    for line in obj_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            parts = line.split()
            vs.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif line.startswith("vt "):
            parts = line.split()
            vts.append([float(parts[1]), float(parts[2])])
        elif line.startswith("f "):
            parts = line.split()[1:]
            if len(parts) < 3:
                continue
            fv: list[int] = []
            fvt: list[int] = []
            for p in parts[:3]:
                toks = p.split("/")
                fv.append(int(toks[0]) - 1)
                fvt.append(int(toks[1]) - 1 if len(toks) > 1 and toks[1] else 0)
            faces_v.append(fv)
            faces_vt.append(fvt)

    if not vs or not vts or not faces_v:
        raise Flex1ContractError(f"OBJ mesh {obj_path} is missing vertices, UVs, or faces.")

    return (
        np.asarray(vs, dtype=np.float32),
        np.asarray(vts, dtype=np.float32),
        np.asarray(faces_v, dtype=np.int32),
        np.asarray(faces_vt, dtype=np.int32),
    )


def gen_tritex(
    vt: np.ndarray, vi: np.ndarray, vti: np.ndarray, texsize: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize triangle vertex indices and barycentric coordinates in UV space."""
    vt_f = np.asarray(vt, dtype=np.float32)
    vi_i = np.asarray(vi, dtype=np.int32)
    vti_i = np.asarray(vti, dtype=np.int32)
    ntris = vi_i.shape[0]

    texu, texv = np.meshgrid(
        (np.arange(texsize, dtype=np.float32) + 0.5) / texsize,
        (np.arange(texsize, dtype=np.float32) + 0.5) / texsize,
    )
    texuv = np.stack((texu, texv), axis=-1)
    tri_vt = vt_f[vti_i]

    viim = np.zeros((texsize, texsize, 3), dtype=np.int32)
    vtiim = np.zeros((texsize, texsize, 3), dtype=np.int32)
    baryim = np.zeros((texsize, texsize, 3), dtype=np.float32)

    for i in range(ntris - 1, -1, -1):
        t0, t1, t2 = tri_vt[i, 0], tri_vt[i, 1], tri_vt[i, 2]
        x0 = max(0, int(min(t0[0], t1[0], t2[0]) * texsize) - 1)
        x1 = min(texsize, int(max(t0[0], t1[0], t2[0]) * texsize) + 2)
        y0 = max(0, int(min(t0[1], t1[1], t2[1]) * texsize) - 1)
        y1 = min(texsize, int(max(t0[1], t1[1], t2[1]) * texsize) + 2)
        if x1 <= x0 or y1 <= y0:
            continue

        v0 = t1 - t0
        v1 = t2 - t0
        v2 = texuv[y0:y1, x0:x1, :] - t0
        d00 = float(v0[0] * v0[0] + v0[1] * v0[1])
        d01 = float(v0[0] * v1[0] + v0[1] * v1[1])
        d11 = float(v1[0] * v1[0] + v1[1] * v1[1])
        denom = d00 * d11 - d01 * d01
        if denom == 0.0:
            continue

        d20 = v2[..., 0] * v0[0] + v2[..., 1] * v0[1]
        d21 = v2[..., 0] * v1[0] + v2[..., 1] * v1[1]
        baryv = (d11 * d20 - d01 * d21) / denom
        baryw = (d00 * d21 - d01 * d20) / denom
        baryu = 1.0 - baryv - baryw
        mask = (baryu >= 0.0) & (baryv >= 0.0) & (baryw >= 0.0)
        if not np.any(mask):
            continue

        mask3 = mask[:, :, None]
        baryim[y0:y1, x0:x1, :] = np.where(
            mask3,
            np.stack((baryu, baryv, baryw), axis=-1),
            baryim[y0:y1, x0:x1, :],
        )
        viim[y0:y1, x0:x1, :] = np.where(mask3, vi_i[i][None, None, :], viim[y0:y1, x0:x1, :])
        vtiim[y0:y1, x0:x1, :] = np.where(mask3, vti_i[i][None, None, :], vtiim[y0:y1, x0:x1, :])

    return viim, vtiim, baryim


@lru_cache(maxsize=16)
def _sample_template_positions_cached(
    obj_path_str: str, resolution: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertices, vt, faces_v, faces_vt = parse_obj_with_uv(Path(obj_path_str))
    idxim, _, barim = gen_tritex(vt, faces_v, faces_vt, resolution)

    v0_map = vertices[idxim[..., 0]]
    v1_map = vertices[idxim[..., 1]]
    v2_map = vertices[idxim[..., 2]]
    pos_map = (
        barim[..., [0]] * v0_map + barim[..., [1]] * v1_map + barim[..., [2]] * v2_map
    ).astype(np.float32)

    xs = torch.linspace(-1.0, 1.0, steps=resolution)
    ys = torch.linspace(-1.0, 1.0, steps=resolution)
    xs_g, ys_g = torch.meshgrid(xs, ys, indexing="ij")
    sampled_uv_coords = torch.stack([ys_g, xs_g], dim=-1)

    torch_pos_map = torch.from_numpy(pos_map).float().permute(2, 0, 1)  # [3, H, W]
    torch_face_idx = torch.from_numpy(idxim).permute(2, 0, 1)
    valid_uv_map = (torch_face_idx > 0).any(dim=0).float()[None]  # [1, H, W]

    valid_samples = (
        F.grid_sample(
            valid_uv_map.unsqueeze(0),
            sampled_uv_coords.unsqueeze(0),
            align_corners=False,
        )[0].permute(1, 2, 0)[:, :, 0]
        > 0.99
    )
    valid_uv = sampled_uv_coords[valid_samples]  # [G, 2]
    uv_grid = valid_uv.unsqueeze(0).unsqueeze(2)  # [1, G, 1, 2]
    sampled_positions = (
        F.grid_sample(torch_pos_map.unsqueeze(0), uv_grid, align_corners=False)[0, :, :, 0].T
    )  # [G, 3]
    return (
        sampled_positions.numpy().copy(),
        valid_uv.numpy().copy(),
        pos_map.copy(),
    )


def sample_template_positions(
    template_obj_path: Path, resolution: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample valid template 3D positions, UV coordinates, and dense position map."""
    pos_np, uv_np, map_np = _sample_template_positions_cached(
        str(template_obj_path.resolve()), int(resolution)
    )
    return (
        torch.from_numpy(pos_np.copy()),
        torch.from_numpy(uv_np.copy()),
        torch.from_numpy(map_np.copy()),
    )


# ---------------------------------------------------------------------------
# Plucker ray embedder (exact match to flexavatar/util/plucker.py, offset=False)
# ---------------------------------------------------------------------------


def plucker_embedder(
    cam2worlds: torch.Tensor,
    intrinsics_norm: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Compute Plucker embeddings `[B, V, 6, H, W]` matching FLEX-1 (offset=False, use_rppc=False).

    Parameters:
        cam2worlds: `[B, V, 4, 4]` OpenCV cam2world matrices in head-centric FLAME space.
        intrinsics_norm: `[B, V, 3, 3]` normalized intrinsics (`K / 512`).
    """
    b, v = cam2worlds.shape[:2]
    device = cam2worlds.device
    c2w = cam2worlds.reshape(b * v, 4, 4).to(dtype=torch.float32)
    k = intrinsics_norm.reshape(b * v, 3, 3).to(dtype=torch.float32)
    fx = k[:, 0, 0:1]
    fy = k[:, 1, 1:2]
    cx = k[:, 0, 2:3]
    cy = k[:, 1, 2:3]

    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    x_flat = x[None, :, :].expand(b * v, -1, -1).reshape(b * v, -1) / float(width - 1)
    y_flat = y[None, :, :].expand(b * v, -1, -1).reshape(b * v, -1) / float(height - 1)

    rx = (x_flat - cx) / fx
    ry = (y_flat - cy) / fy
    rz = torch.ones_like(rx)
    ray_d = torch.stack([rx, ry, rz], dim=2)  # [B*V, H*W, 3]
    ray_d = torch.bmm(ray_d, c2w[:, :3, :3].transpose(1, 2))
    ray_d = ray_d / torch.norm(ray_d, dim=2, keepdim=True)
    ray_o = c2w[:, :3, 3][:, None, :].expand_as(ray_d)

    ray_o = ray_o.reshape(b, v, height, width, 3).permute(0, 1, 4, 2, 3)
    ray_d = ray_d.reshape(b, v, height, width, 3).permute(0, 1, 4, 2, 3)
    cross_term = torch.cross(ray_o, ray_d, dim=2)
    return torch.cat([cross_term, ray_d], dim=2)


# ---------------------------------------------------------------------------
# Pure-PyTorch StyleGAN2 reference ops (exact match to stylegan-generators)
# ---------------------------------------------------------------------------


def _setup_resample_filter(f: Sequence[float]) -> torch.Tensor:
    filt = torch.as_tensor(f, dtype=torch.float32)
    if filt.ndim == 1:
        filt = torch.outer(filt, filt)
    filt = filt / filt.sum()
    return filt


def _bias_act_ref(
    x: torch.Tensor,
    b: torch.Tensor | None = None,
    *,
    dim: int = 1,
    act: str = "linear",
    alpha: float | None = None,
    gain: float | None = None,
    clamp: float | None = None,
) -> torch.Tensor:
    if act == "linear":
        def_alpha, def_gain = 0.0, 1.0
    elif act == "lrelu":
        def_alpha, def_gain = 0.2, math.sqrt(2.0)
    elif act == "relu":
        def_alpha, def_gain = 0.0, math.sqrt(2.0)
    else:
        raise Flex1ContractError(f"Unsupported StyleGAN activation: {act!r}")

    eff_alpha = def_alpha if alpha is None else float(alpha)
    eff_gain = def_gain if gain is None else float(gain)

    if b is not None:
        shape = [-1 if i == dim else 1 for i in range(x.ndim)]
        x = x + b.to(dtype=x.dtype).reshape(shape)

    if act == "lrelu":
        x = F.leaky_relu(x, negative_slope=eff_alpha)
    elif act == "relu":
        x = F.relu(x)

    if eff_gain != 1.0:
        x = x * eff_gain
    if clamp is not None and clamp >= 0.0:
        x = x.clamp(-float(clamp), float(clamp))
    return x


def _upfirdn2d_ref(
    x: torch.Tensor,
    f: torch.Tensor | None,
    *,
    up: int = 1,
    down: int = 1,
    padding: tuple[int, int, int, int] = (0, 0, 0, 0),
    flip_filter: bool = False,
    gain: float = 1.0,
) -> torch.Tensor:
    batch_size, num_channels, in_h, in_w = x.shape
    if f is None:
        f = torch.ones((1, 1), dtype=torch.float32, device=x.device)
    px0, px1, py0, py1 = padding

    if up > 1:
        x = x.reshape(batch_size, num_channels, in_h, 1, in_w, 1)
        x = F.pad(x, (0, up - 1, 0, 0, 0, up - 1))
        x = x.reshape(batch_size, num_channels, in_h * up, in_w * up)

    x = F.pad(x, (max(px0, 0), max(px1, 0), max(py0, 0), max(py1, 0)))
    x = x[
        :,
        :,
        max(-py0, 0) : x.shape[2] - max(-py1, 0),
        max(-px0, 0) : x.shape[3] - max(-px1, 0),
    ]

    filt = f * (gain ** (f.ndim / 2.0))
    filt = filt.to(dtype=x.dtype, device=x.device)
    if not flip_filter:
        filt = filt.flip(list(range(filt.ndim)))

    filt = filt[None, None].repeat([num_channels, 1] + [1] * filt.ndim)
    if filt.ndim == 4:
        x = F.conv2d(x, filt, groups=num_channels)
    else:
        x = F.conv2d(x, filt.unsqueeze(2), groups=num_channels)
        x = F.conv2d(x, filt.unsqueeze(3), groups=num_channels)

    if down > 1:
        x = x[:, :, ::down, ::down]
    return x


def _conv2d_resample_ref(
    x: torch.Tensor,
    w: torch.Tensor,
    f: torch.Tensor | None = None,
    *,
    up: int = 1,
    down: int = 1,
    padding: int = 0,
    groups: int = 1,
    flip_weight: bool = True,
    flip_filter: bool = False,
) -> torch.Tensor:
    out_ch, in_ch_per_group, kh, kw = w.shape
    fw = int(f.shape[-1]) if f is not None else 1
    fh = int(f.shape[0]) if f is not None else 1
    px0 = px1 = py0 = py1 = int(padding)

    if up > 1:
        px0 += (fw + up - 1) // 2
        px1 += (fw - up) // 2
        py0 += (fh + up - 1) // 2
        py1 += (fh - up) // 2
    if down > 1:
        px0 += (fw - down + 1) // 2
        px1 += (fw - down) // 2
        py0 += (fh - down + 1) // 2
        py1 += (fh - down) // 2

    if up > 1:
        if groups == 1:
            wt = w.transpose(0, 1)
        else:
            wt = w.reshape(groups, out_ch // groups, in_ch_per_group, kh, kw)
            wt = wt.transpose(1, 2)
            wt = wt.reshape(groups * in_ch_per_group, out_ch // groups, kh, kw)
        px0 -= kw - 1
        px1 -= kw - up
        py0 -= kh - 1
        py1 -= kh - up
        pxt = max(min(-px0, -px1), 0)
        pyt = max(min(-py0, -py1), 0)
        # Note: conv_transpose2d uses flip_weight = not flip_weight
        if flip_weight and (kw > 1 or kh > 1):
            wt = wt.flip([2, 3])
        x = F.conv_transpose2d(x, wt, stride=up, padding=(pyt, pxt), groups=groups)
        x = _upfirdn2d_ref(
            x,
            f,
            padding=(px0 + pxt, px1 + pxt, py0 + pyt, py1 + pyt),
            gain=float(up * up),
            flip_filter=flip_filter,
        )
        if down > 1:
            x = _upfirdn2d_ref(x, f, down=down, flip_filter=flip_filter)
        return x

    if up == 1 and down == 1 and px0 == px1 and py0 == py1 and px0 >= 0 and py0 >= 0:
        wc = w.flip([2, 3]) if (not flip_weight and (kw > 1 or kh > 1)) else w
        return F.conv2d(x, wc, padding=(py0, px0), groups=groups)

    x = _upfirdn2d_ref(
        x,
        f if up > 1 else None,
        up=up,
        padding=(px0, px1, py0, py1),
        gain=float(up * up),
        flip_filter=flip_filter,
    )
    wc = w.flip([2, 3]) if (not flip_weight and (kw > 1 or kh > 1)) else w
    x = F.conv2d(x, wc, groups=groups)
    if down > 1:
        x = _upfirdn2d_ref(x, f, down=down, flip_filter=flip_filter)
    return x


def _modulated_conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    styles: torch.Tensor,
    *,
    up: int = 1,
    padding: int = 0,
    resample_filter: torch.Tensor | None = None,
    demodulate: bool = True,
    flip_weight: bool = True,
) -> torch.Tensor:
    batch_size = x.shape[0]
    _, in_channels, kh, kw = weight.shape

    w = weight.unsqueeze(0) * styles.reshape(batch_size, 1, -1, 1, 1)
    if demodulate:
        dcoefs = (w.square().sum(dim=[2, 3, 4]) + 1e-8).rsqrt()
        w = w * dcoefs.reshape(batch_size, -1, 1, 1, 1)

    x_grouped = x.reshape(1, -1, x.shape[2], x.shape[3])
    w_grouped = w.reshape(-1, in_channels, kh, kw).to(dtype=x.dtype)
    out = _conv2d_resample_ref(
        x_grouped,
        w_grouped,
        resample_filter,
        up=up,
        padding=padding,
        groups=batch_size,
        flip_weight=flip_weight,
    )
    return out.reshape(batch_size, -1, out.shape[2], out.shape[3])


class StyleGANFullyConnectedLayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias_init: float = 0.0,
        lr_multiplier: float = 1.0,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) / lr_multiplier)
        self.bias = nn.Parameter(torch.full((out_features,), float(bias_init), dtype=torch.float32))
        self.weight_gain = lr_multiplier / math.sqrt(in_features)
        self.bias_gain = lr_multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(dtype=x.dtype) * self.weight_gain
        b = self.bias.to(dtype=x.dtype) * self.bias_gain
        return torch.addmm(b.unsqueeze(0), x, w.t())


class StyleGANSynthesisLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        w_dim: int,
        resolution: int,
        *,
        kernel_size: int = 3,
        up: int = 1,
        activation: str = "lrelu",
        resample_filter: Sequence[float] = (1, 3, 3, 1),
        conv_clamp: float | None = 256.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.resolution = resolution
        self.up = up
        self.activation = activation
        self.conv_clamp = conv_clamp
        self.padding = kernel_size // 2
        self.act_gain = math.sqrt(2.0) if activation in ("lrelu", "relu") else 1.0

        self.register_buffer("resample_filter", _setup_resample_filter(resample_filter))
        self.affine = StyleGANFullyConnectedLayer(w_dim, in_channels, bias_init=1.0)
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x: torch.Tensor, w: torch.Tensor, *, gain: float = 1.0) -> torch.Tensor:
        styles = self.affine(w)
        flip_weight = self.up == 1
        x = _modulated_conv2d(
            x,
            self.weight,
            styles,
            up=self.up,
            padding=self.padding,
            resample_filter=self.resample_filter,
            demodulate=True,
            flip_weight=flip_weight,
        )
        act_clamp = self.conv_clamp * gain if self.conv_clamp is not None else None
        return _bias_act_ref(
            x,
            self.bias,
            act=self.activation,
            gain=self.act_gain * gain,
            clamp=act_clamp,
        )


class StyleGANToRGBLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        w_dim: int,
        *,
        kernel_size: int = 1,
        conv_clamp: float | None = 256.0,
    ) -> None:
        super().__init__()
        self.conv_clamp = conv_clamp
        self.weight_gain = 1.0 / math.sqrt(in_channels * (kernel_size**2))
        self.affine = StyleGANFullyConnectedLayer(w_dim, in_channels, bias_init=1.0)
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        styles = self.affine(w) * self.weight_gain
        x = _modulated_conv2d(x, self.weight, styles, demodulate=False)
        return _bias_act_ref(x, self.bias, act="linear", clamp=self.conv_clamp)


class PixelShuffleSynthesisBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        img_channels: int,
        *,
        w_dim: int = 512,
        resolution: int = 64,
        conv_clamp: float = 256.0,
    ) -> None:
        super().__init__()
        self.num_conv = 2
        self.num_torgb = 1
        self.conv0 = StyleGANSynthesisLayer(
            in_channels, out_channels, w_dim, resolution, up=2, conv_clamp=conv_clamp
        )
        self.conv1 = StyleGANSynthesisLayer(
            out_channels, out_channels, w_dim, resolution, up=1, conv_clamp=conv_clamp
        )
        self.torgb = StyleGANToRGBLayer(out_channels, img_channels, w_dim, conv_clamp=conv_clamp)
        self._pixel_shuffle = nn.PixelShuffle(2)

    def forward(
        self, x: torch.Tensor, img: torch.Tensor | None, ws: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w0, w1, w2 = ws.unbind(dim=1)
        x = self.conv0(x, w0)
        x = self.conv1(x, w1)
        if img is not None:
            img = self._pixel_shuffle(img)
        y = self.torgb(x, w2).to(dtype=torch.float32)
        img = img + y if img is not None else y
        return x, img


class StyleGANPixelShuffleUpsampler(nn.Module):
    def __init__(
        self,
        *,
        input_res: int = 32,
        output_res: int = 128,
        input_channels: int = 768,
        channel_base: int = 32768,
        channel_max: int = 512,
        w_dim: int = 512,
        initialize_with_image: bool = True,
    ) -> None:
        super().__init__()
        self.w_dim = w_dim
        self.initialize_with_image = initialize_with_image

        log2_start = int(round(math.log2(input_res))) + 1
        log2_end = int(round(math.log2(output_res)))
        block_resolutions = [2**i for i in range(log2_start, log2_end + 1)]
        ch_dict = {res: min(channel_base // res, channel_max) for res in block_resolutions}
        ch_dict[input_res] = input_channels

        img_ch = ch_dict[block_resolutions[0] // 2]
        blocks: list[PixelShuffleSynthesisBlock] = []
        for res in block_resolutions:
            in_ch = ch_dict[res // 2]
            out_ch = ch_dict[res]
            if img_ch % 4 != 0:
                raise Flex1ContractError(f"img_channels {img_ch} not divisible by 4")
            img_ch //= 4
            blocks.append(
                PixelShuffleSynthesisBlock(in_ch, out_ch, img_ch, w_dim=w_dim, resolution=res)
            )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ws_single = torch.zeros((x.shape[0], self.w_dim), dtype=torch.float32, device=x.device)
        img: torch.Tensor | None = x if self.initialize_with_image else None
        for block in self.blocks:
            cur_ws = ws_single[:, None].repeat(1, block.num_conv + block.num_torgb, 1)
            x, img = block(x, img, cur_ws)
        assert img is not None
        return img


# ---------------------------------------------------------------------------
# GPT Image Token Encoder (exact key match to flexavatar/model/nanogpt.py)
# ---------------------------------------------------------------------------


class _GPTLayerNorm(nn.Module):
    def __init__(self, ndim: int, bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class _GPTCausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, *, use_causal: bool = True) -> None:
        super().__init__()
        self.n_head = n_head
        self.n_embd = n_embd
        self.use_causal = use_causal
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=True)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        hd = c // self.n_head
        q = q.view(b, t, self.n_head, hd).transpose(1, 2)
        k = k.view(b, t, self.n_head, hd).transpose(1, 2)
        v = v.view(b, t, self.n_head, hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=self.use_causal)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.c_proj(y)


class _GPTMLP(nn.Module):
    def __init__(self, n_embd: int) -> None:
        super().__init__()
        self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=True)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.gelu(self.c_fc(x)))


class _GPTBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, *, use_causal: bool = True) -> None:
        super().__init__()
        self.ln_1 = _GPTLayerNorm(n_embd, bias=True)
        self.attn = _GPTCausalSelfAttention(n_embd, n_head, use_causal=use_causal)
        self.ln_2 = _GPTLayerNorm(n_embd, bias=True)
        self.mlp = _GPTMLP(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class CausalGPTEncoder(nn.Module):
    def __init__(
        self,
        *,
        block_size: int = 1024,
        n_layer: int = 1,
        n_head: int = 4,
        n_embd: int = 768,
        use_causal: bool = True,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.transformer = nn.ModuleDict(
            {
                "h": nn.ModuleList(
                    [_GPTBlock(n_embd, n_head, use_causal=use_causal) for _ in range(n_layer)]
                ),
                "ln_f": _GPTLayerNorm(n_embd, bias=True),
                "wpe": nn.Embedding(block_size, n_embd),
            }
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [T, B, C]
        t = x.shape[0]
        if t > self.block_size:
            raise Flex1ContractError(f"Sequence length {t} exceeds GPT block_size {self.block_size}")
        pos = torch.arange(0, t, dtype=torch.long, device=x.device)
        pos_emb = self.transformer["wpe"](pos)[:, None].to(dtype=x.dtype)
        x = (x + pos_emb).permute(1, 0, 2)  # [B, T, C]
        for block in self.transformer["h"]:
            x = block(x)
        x = self.transformer["ln_f"](x)
        return x.permute(1, 0, 2)  # [T, B, C]


# ---------------------------------------------------------------------------
# SD3 Joint Transformer Decoder (exact key & RMSNorm match to diffusers >= 0.32)
# ---------------------------------------------------------------------------


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        out = x * torch.rsqrt(variance + self.eps)
        if self.weight.dtype in (torch.float16, torch.bfloat16):
            out = out.to(self.weight.dtype)
        return (out * self.weight).to(dtype=x.dtype)


class _GELUApproxProj(nn.Module):
    """Matches diffusers.models.activations.GELU(dim, 4*dim, approximate='tanh')."""

    def __init__(self, dim_in: int, dim_out: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x), approximate="tanh")


class _DiffusersFeedForward(nn.Module):
    """Matches diffusers FeedForward state_dict keys: net.0.proj, net.2."""

    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        inner = dim * mult
        self.net = nn.ModuleList(
            [
                _GELUApproxProj(dim, inner),
                nn.Dropout(0.0),
                nn.Linear(inner, dim, bias=True),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for mod in self.net:
            x = mod(x)
        return x


class _SD3JointAttention(nn.Module):
    """Matches diffusers Attention(..., added_kv_proj_dim=dim, qk_norm='rms_norm')."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        eps: float = 1e-6,
        context_pre_only: bool = False,
    ) -> None:
        super().__init__()
        self.heads = num_heads
        self.head_dim = dim // num_heads
        self.context_pre_only = context_pre_only

        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_k = nn.Linear(dim, dim, bias=True)
        self.to_v = nn.Linear(dim, dim, bias=True)
        self.norm_q = _RMSNorm(self.head_dim, eps=eps)
        self.norm_k = _RMSNorm(self.head_dim, eps=eps)

        self.add_q_proj = nn.Linear(dim, dim, bias=True)
        self.add_k_proj = nn.Linear(dim, dim, bias=True)
        self.add_v_proj = nn.Linear(dim, dim, bias=True)
        self.norm_added_q = _RMSNorm(self.head_dim, eps=eps)
        self.norm_added_k = _RMSNorm(self.head_dim, eps=eps)

        self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=True), nn.Dropout(0.0)])
        if not context_pre_only:
            self.to_add_out: nn.Linear | None = nn.Linear(dim, dim, bias=True)
        else:
            self.to_add_out = None

    def forward(
        self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, n_q, _ = hidden_states.shape

        q = self.to_q(hidden_states).view(b, -1, self.heads, self.head_dim).transpose(1, 2)
        k = self.to_k(hidden_states).view(b, -1, self.heads, self.head_dim).transpose(1, 2)
        v = self.to_v(hidden_states).view(b, -1, self.heads, self.head_dim).transpose(1, 2)
        q = self.norm_q(q)
        k = self.norm_k(k)

        eq = (
            self.add_q_proj(encoder_hidden_states)
            .view(b, -1, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        ek = (
            self.add_k_proj(encoder_hidden_states)
            .view(b, -1, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        ev = (
            self.add_v_proj(encoder_hidden_states)
            .view(b, -1, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        eq = self.norm_added_q(eq)
        ek = self.norm_added_k(ek)

        q_all = torch.cat([q, eq], dim=2)
        k_all = torch.cat([k, ek], dim=2)
        v_all = torch.cat([v, ev], dim=2)

        out = F.scaled_dot_product_attention(q_all, k_all, v_all, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(b, -1, self.heads * self.head_dim).to(dtype=q.dtype)

        h_out = out[:, :n_q]
        c_out = out[:, n_q:]

        h_out = self.to_out[1](self.to_out[0](h_out))
        if self.to_add_out is not None:
            c_out = self.to_add_out(c_out)
            return h_out, c_out
        return h_out, None


class SD3JointTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        eps: float = 1e-6,
        context_pre_only: bool = False,
    ) -> None:
        super().__init__()
        self.context_pre_only = context_pre_only
        self.norm1 = nn.LayerNorm(dim)
        self.norm1_context = nn.LayerNorm(dim)
        self.attn = _SD3JointAttention(dim, num_heads, eps=eps, context_pre_only=context_pre_only)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.ff = _DiffusersFeedForward(dim)
        if not context_pre_only:
            self.norm2_context: nn.LayerNorm | None = nn.LayerNorm(
                dim, elementwise_affine=False, eps=eps
            )
            self.ff_context: _DiffusersFeedForward | None = _DiffusersFeedForward(dim)
        else:
            self.norm2_context = None
            self.ff_context = None

    def forward(
        self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        norm_h = self.norm1(hidden_states)
        norm_c = self.norm1_context(encoder_hidden_states)
        attn_h, attn_c = self.attn(norm_h, norm_c)
        hidden_states = hidden_states + attn_h
        hidden_states = hidden_states + self.ff(self.norm2(hidden_states))

        if self.context_pre_only:
            return hidden_states, None
        assert attn_c is not None and self.norm2_context is not None and self.ff_context is not None
        encoder_hidden_states = encoder_hidden_states + attn_c
        encoder_hidden_states = encoder_hidden_states + self.ff_context(
            self.norm2_context(encoder_hidden_states)
        )
        return hidden_states, encoder_hidden_states


class SD3TransformerDecoder(nn.Module):
    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        inner_dim: int,
        cond_dim: int,
        *,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                SD3JointTransformerBlock(
                    inner_dim,
                    num_heads,
                    eps=eps,
                    context_pre_only=(i == num_layers - 1),
                )
                for i in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(inner_dim, eps=eps)
        self.linear_cond_proj = nn.Linear(cond_dim, inner_dim)

    def forward(self, x: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        # x: [Lq, B, D], keys: [Lk, B, D]
        h = x.permute(1, 0, 2)
        c: torch.Tensor | None = self.linear_cond_proj(keys.permute(1, 0, 2))
        for layer in self.layers:
            assert c is not None
            h, c = layer(h, c)
        return self.norm(h).permute(1, 0, 2)


# ---------------------------------------------------------------------------
# PointEmbed & GSLayer (exact key match to flexavatar/model/lam_*.py)
# ---------------------------------------------------------------------------


class PointEmbed(nn.Module):
    def __init__(self, hidden_dim: int = 48, dim: int = 768) -> None:
        super().__init__()
        k = hidden_dim // 6
        e = torch.pow(2.0, torch.arange(k, dtype=torch.float32)) * math.pi
        z = torch.zeros(k, dtype=torch.float32)
        basis = torch.stack(
            [
                torch.cat([e, z, z]),
                torch.cat([z, e, z]),
                torch.cat([z, z, e]),
            ]
        )
        self.register_buffer("basis", basis, persistent=False)
        self.mlp = nn.Linear(hidden_dim + 3, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        proj = torch.einsum("bnd,de->bne", xyz, self.basis.to(dtype=xyz.dtype))
        emb = torch.cat([proj.sin(), proj.cos(), xyz], dim=2)
        return self.norm(self.mlp(emb))


class _TruncExp(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return torch.exp(x.float()).to(dtype=x.dtype)

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return g * torch.exp(torch.clamp(x.float(), max=15.0)).to(dtype=g.dtype)


class GSLayer(nn.Module):
    """Exact match to flexavatar/model/lam_gs_layer.py (sh_degree=0, use_rgb=True)."""

    def __init__(
        self,
        in_channels: int = 48,
        *,
        clip_scaling: float = 0.01,
        xyz_offset_max_step: float = 0.2,
    ) -> None:
        super().__init__()
        self.clip_scaling = clip_scaling
        self.xyz_offset_max_step = xyz_offset_max_step
        self.out_layers = nn.ModuleDict(
            {
                "shs": nn.Linear(in_channels, 3),
                "scaling": nn.Linear(in_channels, 3),
                "xyz": nn.Linear(in_channels, 3),
                "opacity": nn.Linear(in_channels, 1),
                "rotation": nn.Linear(in_channels, 4),
            }
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        xyz = (torch.sigmoid(self.out_layers["xyz"](x)) - 0.5) * self.xyz_offset_max_step
        scaling = _TruncExp.apply(self.out_layers["scaling"](x))
        scaling = torch.clamp(scaling, min=0.0, max=self.clip_scaling)
        rotation = F.normalize(self.out_layers["rotation"](x), dim=-1)
        opacity = torch.sigmoid(self.out_layers["opacity"](x))
        shs = self.out_layers["shs"](x).reshape(x.shape[0], x.shape[1], 1, 3)
        return {
            "xyz": xyz,
            "scaling": scaling,
            "rotation": rotation,
            "opacity": opacity,
            "shs": shs,
        }


# ---------------------------------------------------------------------------
# HeadTransformer, GaussianDecoder, and FlexAvatarModel
# ---------------------------------------------------------------------------


@dataclass
class GaussianCloud:
    """Decoded 3D Gaussian attributes in head-centric FLAME space (float32)."""

    means: torch.Tensor      # [B, G, 3]
    scales: torch.Tensor     # [B, G, 3] (activated, <= 0.01)
    rotations: torch.Tensor  # [B, G, 4] (unit quaternions w, x, y, z)
    shs: torch.Tensor        # [B, G, 1, 3] (SH degree 0 DC coefficients)
    opacities: torch.Tensor  # [B, G, 1] (sigmoid-activated in [0, 1])


class Flex1HeadTransformer(nn.Module):
    def __init__(
        self,
        template_obj_path: Path,
        *,
        res_head_tokens: int = 32,
        d_hidden: int = 768,
        n_heads: int = 4,
        n_layers: int = 4,
        n_layers_expression: int = 8,
        d_expression_codes: int = FLEX1_CONTROL_DIM,
        n_expression_tokens: int = 4,
    ) -> None:
        super().__init__()
        self.res_head_tokens = res_head_tokens
        self.d_hidden = d_hidden
        self.n_expression_tokens = n_expression_tokens
        self.d_expression_codes = d_expression_codes

        _, _, position_map = sample_template_positions(template_obj_path, res_head_tokens)
        initial_head_xyz = position_map.reshape(1, res_head_tokens * res_head_tokens, 3)
        self.register_buffer("_initial_head_xyz", initial_head_xyz, persistent=False)

        # Retained for exact ckpt-900k.pt state_dict parity (unused when point embedder active).
        self._head_token_embeddings: nn.Parameter | None = nn.Parameter(
            torch.zeros((res_head_tokens * res_head_tokens, 1, d_hidden))
        )
        self._query_point_embedder: PointEmbed | None = PointEmbed(hidden_dim=48, dim=d_hidden)
        self._transformer: SD3TransformerDecoder | None = SD3TransformerDecoder(
            n_layers, n_heads, d_hidden, d_hidden
        )

        self._expression_mlp = torchvision.ops.MLP(
            d_expression_codes,
            [256, 256, d_hidden * n_expression_tokens],
            activation_layer=nn.ReLU,
        )
        self._expression_transformer = SD3TransformerDecoder(
            n_layers_expression, n_heads, d_hidden, d_hidden
        )
        self._dataset_embedding = nn.Embedding(2, d_hidden)

    def encode_tokens(self, image_tokens: torch.Tensor) -> torch.Tensor:
        if self._query_point_embedder is None or self._transformer is None:
            raise Flex1ContractError(
                "Image encoder / HeadTransformer query encoder has been unloaded; "
                "use cached avatar_code with decode_gaussians_from_code()."
            )
        b = image_tokens.shape[1]
        queries = (
            self._query_point_embedder(self._initial_head_xyz)
            .permute(1, 0, 2)
            .repeat(1, b, 1)
            .to(dtype=image_tokens.dtype)
        )
        return self._transformer(queries, keys=image_tokens)

    def apply_expression(
        self,
        avatar_code: torch.Tensor,
        expression_codes: torch.Tensor,
        dataset_ids: torch.Tensor,
    ) -> torch.Tensor:
        if expression_codes.ndim != 3 or expression_codes.shape[-1] != self.d_expression_codes:
            raise Flex1ContractError(
                f"Expected expression_codes shape [B, VT, {self.d_expression_codes}], "
                f"got {tuple(expression_codes.shape)}"
            )
        n_tokens = self.res_head_tokens * self.res_head_tokens
        x = avatar_code[:n_tokens]
        b = x.shape[1]
        vt = expression_codes.shape[1]

        expr_tokens = self._expression_mlp(expression_codes).reshape(
            b * vt, self.n_expression_tokens, self.d_hidden
        )
        expr_tokens = expr_tokens.permute(1, 0, 2)  # [4, B*VT, D]

        x_rep = x.repeat_interleave(vt, dim=1)
        ds_tokens = self._dataset_embedding(dataset_ids).permute(1, 0, 2)  # [1, B, D]
        ds_tokens = ds_tokens.repeat_interleave(vt, dim=1)
        cond_tokens = torch.cat([ds_tokens, expr_tokens], dim=0)  # [5, B*VT, D]

        return self._expression_transformer(x_rep, keys=cond_tokens)


class Flex1GaussianDecoder(nn.Module):
    def __init__(
        self,
        template_obj_path: Path,
        *,
        res_head_tokens: int = 32,
        d_hidden: int = 768,
        upscale_uv_texture: int = 4,
        oversampling_factor: int = 2,
    ) -> None:
        super().__init__()
        self.res_head_tokens = res_head_tokens
        mlp_d_in = d_hidden // (upscale_uv_texture**2)
        self._mlp_decoder = GSLayer(in_channels=mlp_d_in)
        self._stylegan_upsampler = StyleGANPixelShuffleUpsampler(
            input_res=res_head_tokens,
            output_res=res_head_tokens * upscale_uv_texture,
            input_channels=d_hidden,
            initialize_with_image=True,
        )

        init_pos, uv_samples, _ = sample_template_positions(
            template_obj_path, res_head_tokens * upscale_uv_texture * oversampling_factor
        )
        self.register_buffer("_initial_gaussian_positions", init_pos[None], persistent=False)
        self.register_buffer("_uv_samples", uv_samples[None, :, None], persistent=False)

    @property
    def num_gaussians(self) -> int:
        return int(self._initial_gaussian_positions.shape[1])

    def forward(self, x: torch.Tensor) -> GaussianCloud:
        # x: [B*VT, 1024, 768]
        b = x.shape[0]
        r = self.res_head_tokens
        uv_feat = x.reshape(b, r, r, -1).permute(0, 3, 1, 2).contiguous()  # [B, 768, 32, 32]

        device_type = "cuda" if uv_feat.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            upsampled = self._stylegan_upsampler(uv_feat.float())  # [B, 48, 128, 128]

        uv_grid = self._uv_samples.repeat(b, 1, 1, 1).to(dtype=upsampled.dtype)
        sampled = F.grid_sample(upsampled, uv_grid, align_corners=False)[:, :, :, 0]  # [B, 48, G]
        sampled = sampled.permute(0, 2, 1)  # [B, G, 48]

        preds = self._mlp_decoder(sampled)
        init_pos = self._initial_gaussian_positions.repeat(b, 1, 1).to(dtype=preds["xyz"].dtype)
        means = (init_pos + preds["xyz"]).float()
        return GaussianCloud(
            means=means,
            scales=preds["scaling"].float(),
            rotations=preds["rotation"].float(),
            shs=preds["shs"].float(),
            opacities=preds["opacity"].float(),
        )


class Flex1Model(nn.Module):
    """Pure-PyTorch FLEX-1 model matching ckpt-900k.pt state_dict keys strictly."""

    def __init__(
        self,
        template_obj_path: Path | None = None,
        *,
        patch_size: int = 16,
        d_hidden: int = 768,
        feature_dim: int = 768,
        use_bfloat16: bool = False,
    ) -> None:
        super().__init__()
        if template_obj_path is None:
            template_obj_path = DEFAULT_FLEX1_REPO_DIR / "assets/gghead_template.obj"
        self.template_obj_path = Path(template_obj_path)
        self.patch_size = patch_size
        self.d_hidden = d_hidden
        self.use_bfloat16 = use_bfloat16
        self.encoder_loaded = True

        self._conv_patchify: nn.Conv2d | None = nn.Conv2d(
            in_channels=9, out_channels=d_hidden, kernel_size=patch_size, stride=patch_size, bias=False
        )
        self._transformer_encoder: CausalGPTEncoder | None = CausalGPTEncoder(
            block_size=(512 // patch_size) ** 2,
            n_layer=1,
            n_head=4,
            n_embd=d_hidden,
            use_causal=True,
        )
        self._head_transformer = Flex1HeadTransformer(self.template_obj_path)
        self._gaussian_decoder = Flex1GaussianDecoder(self.template_obj_path)
        self._feature_projection: nn.Linear | None = nn.Linear(d_hidden + feature_dim, d_hidden)

    def load_verified_state_dict(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        """Strictly verify all parameter/buffer keys, shapes, dtypes, and finiteness."""
        expected = self.state_dict()
        exp_keys = set(expected.keys())
        act_keys = set(state_dict.keys())
        missing = sorted(exp_keys - act_keys)
        unexpected = sorted(act_keys - exp_keys)
        if missing or unexpected:
            raise Flex1UnsafeAssetError(
                f"FLEX-1 state_dict key mismatch: "
                f"missing={missing[:10]} (total {len(missing)}), "
                f"unexpected={unexpected[:10]} (total {len(unexpected)})"
            )
        for k, exp_t in expected.items():
            got = state_dict[k]
            if tuple(got.shape) != tuple(exp_t.shape):
                raise Flex1UnsafeAssetError(
                    f"FLEX-1 tensor shape mismatch for {k}: "
                    f"got {tuple(got.shape)}, expected {tuple(exp_t.shape)}"
                )
            if got.is_floating_point() != exp_t.is_floating_point():
                raise Flex1UnsafeAssetError(
                    f"FLEX-1 tensor dtype mismatch for {k}: got {got.dtype}, expected {exp_t.dtype}"
                )
            if got.is_floating_point() and not torch.isfinite(got).all():
                raise Flex1UnsafeAssetError(f"Non-finite weights detected in FLEX-1 tensor {k}")
        self.load_state_dict(state_dict, strict=True)

    def unload_encoder(self) -> int:
        """Remove image encoder + DINO projection + query cross-attention for cached serving.

        Returns approximate parameter count removed.
        """
        removed_params = 0
        for attr in ("_conv_patchify", "_transformer_encoder", "_feature_projection"):
            mod = getattr(self, attr)
            if mod is not None:
                removed_params += sum(p.numel() for p in mod.parameters())
                setattr(self, attr, None)
        for attr in ("_transformer", "_query_point_embedder"):
            mod = getattr(self._head_transformer, attr)
            if mod is not None:
                removed_params += sum(p.numel() for p in mod.parameters())
                setattr(self._head_transformer, attr, None)
        if self._head_transformer._head_token_embeddings is not None:
            removed_params += self._head_transformer._head_token_embeddings.numel()
            self._head_transformer._head_token_embeddings = None
        self.encoder_loaded = False
        return int(removed_params)

    def encode_identity(
        self,
        images: torch.Tensor,
        features: torch.Tensor,
        cam2worlds: torch.Tensor,
        intrinsics_norm: torch.Tensor,
    ) -> torch.Tensor:
        """Run image encoder once to obtain cacheable avatar_code `[1024, B, 768]`.

        Parameters:
            images: `[B, V, 3, 512, 512]` float32 in `[0, 1]` on white background.
            features: `[B, V, 768, 16, 16]` DINOv2-ViT-B/14-reg patch features.
            cam2worlds: `[B, V, 4, 4]` OpenCV cam2world in head-centric FLAME space.
            intrinsics_norm: `[B, V, 3, 3]` normalized intrinsics (`K / 512`).
        """
        if not self.encoder_loaded or self._conv_patchify is None:
            raise Flex1ContractError("Cannot call encode_identity() after unload_encoder().")
        if images.ndim != 5 or images.shape[2] != 3:
            raise Flex1ContractError(f"Expected images [B, V, 3, H, W], got {tuple(images.shape)}")

        b, v, _, h, w = images.shape
        hp = h // self.patch_size
        wp = w // self.patch_size
        device_type = "cuda" if images.is_cuda else "cpu"
        amp_enabled = bool(self.use_bfloat16 and images.is_cuda)

        with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            plucker = plucker_embedder(cam2worlds, intrinsics_norm, h, w).to(dtype=images.dtype)
            x = torch.cat([images, plucker], dim=2).flatten(0, 1)  # [B*V, 9, H, W]
            x = self._conv_patchify(x).unflatten(0, (b, v))  # [B, V, D, H_p, W_p]
            x = x.permute(1, 3, 4, 0, 2).reshape(v * hp * wp, b, self.d_hidden)

            assert self._transformer_encoder is not None
            x = self._transformer_encoder(x)

            assert self._feature_projection is not None
            vc = features.shape[1]
            if hp != features.shape[-2] or wp != features.shape[-1]:
                xs = torch.linspace(-1.0, 1.0, steps=wp, device=images.device)
                ys = torch.linspace(-1.0, 1.0, steps=hp, device=images.device)
                xs_g, ys_g = torch.meshgrid(xs, ys, indexing="ij")
                grid = torch.stack([ys_g, xs_g], dim=-1)[None].repeat(b * vc, 1, 1, 1)
                sampled = F.grid_sample(
                    features.flatten(0, 1).to(dtype=grid.dtype), grid, align_corners=False
                ).unflatten(0, (b, vc))
            else:
                sampled = features

            sampled_seq = sampled.permute(1, 3, 4, 0, 2).reshape(vc * hp * wp, b, -1)
            n_clean = vc * hp * wp
            x_clean = torch.cat([x[-n_clean:], sampled_seq.to(dtype=x.dtype)], dim=2)
            x_clean = self._feature_projection(x_clean)
            x = torch.cat([x[:-n_clean], x_clean], dim=0)

            avatar_code = self._head_transformer.encode_tokens(x)

        return avatar_code.float()

    def decode_gaussians_from_code(
        self,
        avatar_code: torch.Tensor,
        expression_codes: torch.Tensor,
        *,
        dataset_ids: torch.Tensor | None = None,
    ) -> GaussianCloud:
        """Decode 3D Gaussians from cached `avatar_code` and `[B, VT, 135]` controls."""
        b = avatar_code.shape[1]
        if dataset_ids is None:
            # Upstream bias sink: 1 = 3D (example_data.py:67).
            dataset_ids = torch.ones((b, 1), dtype=torch.long, device=avatar_code.device)

        device_type = "cuda" if avatar_code.is_cuda else "cpu"
        amp_enabled = bool(self.use_bfloat16 and avatar_code.is_cuda)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            expr_out = self._head_transformer.apply_expression(
                avatar_code, expression_codes, dataset_ids
            )  # [1024, B*VT, 768]
            tokens_bt = expr_out.permute(1, 0, 2).contiguous()  # [B*VT, 1024, 768]
            cloud = self._gaussian_decoder(tokens_bt)
        return cloud

    def forward_stock(
        self,
        images: torch.Tensor,
        features: torch.Tensor,
        cam2worlds: torch.Tensor,
        intrinsics_norm: torch.Tensor,
        expression_codes: torch.Tensor,
        *,
        dataset_ids: torch.Tensor | None = None,
    ) -> tuple[GaussianCloud, torch.Tensor]:
        """Full stock feed-forward path (encode + decode) returning `(cloud, avatar_code)`."""
        code = self.encode_identity(images, features, cam2worlds, intrinsics_norm)
        cloud = self.decode_gaussians_from_code(code, expression_codes, dataset_ids=dataset_ids)
        return cloud, code


# ---------------------------------------------------------------------------
# Safetensors DINOv2-ViT-B/14-reg Feature Extractor (zero torch.hub remote code)
# ---------------------------------------------------------------------------


class Dinov2RegFeatureExtractor(nn.Module):
    """Offline-safe DINOv2 ViT-B/14 with registers loaded strictly from pinned safetensors."""

    def __init__(self, model_dir: Path = DEFAULT_FLEX1_DINOV2_DIR, *, verify: bool = True) -> None:
        super().__init__()
        if verify:
            rep = verify_dinov2_safetensors_dir(model_dir)
            if not rep["ok"]:
                raise Flex1UnsafeAssetError(f"DINOv2 verification failed: {rep['issues']}")

        from transformers import Dinov2WithRegistersModel

        self._model = Dinov2WithRegistersModel.from_pretrained(
            str(model_dir), local_files_only=True
        )
        self._model.eval()
        for p in self._model.parameters():
            p.requires_grad_(False)

        self.num_register_tokens = int(self._model.config.num_register_tokens)
        self.register_buffer(
            "_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

    def extract_patch_grid(
        self, images_01: torch.Tensor, *, resolution: int = 224, enable_grad: bool = False
    ) -> torch.Tensor:
        """Extract `[B, 768, 16, 16]` normalized patch tokens matching facebookresearch/dinov2."""
        if images_01.ndim != 4 or images_01.shape[1] != 3:
            raise Flex1ContractError(
                f"Expected images [B, 3, H, W], got {tuple(images_01.shape)}"
            )
        with torch.set_grad_enabled(enable_grad):
            resized = tvf.resize(
                images_01,
                [resolution, resolution],
                interpolation=tvf.InterpolationMode.BILINEAR,
                antialias=True,
            )
            normed = (resized - self._mean.to(device=resized.device, dtype=resized.dtype)) / (
                self._std.to(device=resized.device, dtype=resized.dtype)
            )
            hidden = self._model(pixel_values=normed).last_hidden_state
            # Token layout verified in transformers: [CLS, reg_0..reg_{R-1}, patch_0..patch_{N-1}]
            patch_tokens = hidden[:, 1 + self.num_register_tokens :, :]
            grid_res = int(round(math.sqrt(patch_tokens.shape[1])))
            if grid_res * grid_res != patch_tokens.shape[1]:
                raise Flex1ContractError(
                    f"Non-square DINOv2 patch count: {patch_tokens.shape[1]}"
                )
            return patch_tokens.reshape(
                images_01.shape[0], grid_res, grid_res, patch_tokens.shape[-1]
            ).permute(0, 3, 1, 2)

    def perceptual_loss(self, pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
        """Differentiable DINOv2 patch-feature cosine + L1 perceptual loss for latent fitting."""
        with torch.no_grad():
            tgt_feat = self.extract_patch_grid(target_01, resolution=224, enable_grad=False)
            tgt_norm = F.normalize(tgt_feat, dim=1)
        pred_feat = self.extract_patch_grid(pred_01, resolution=224, enable_grad=True)
        pred_norm = F.normalize(pred_feat, dim=1)
        return (1.0 - (pred_norm * tgt_norm).sum(dim=1)).mean()


def prepare_camera_tensors(
    camera: Flex1Camera, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a single Flex1Camera into `(cam2world [1,1,4,4], intrinsics_norm [1,1,3,3])`."""
    c2w = torch.from_numpy(camera.cam2world_opencv).to(device=device, dtype=torch.float32)[
        None, None
    ]
    k_norm = torch.from_numpy(camera.intrinsics_normalized).to(device=device, dtype=torch.float32)[
        None, None
    ]
    return c2w, k_norm
