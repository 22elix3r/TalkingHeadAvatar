"""True straight-alpha 3D Gaussian rasterizer wrapper (gsplat) and CPU test fixture."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from v3 import REPO_ROOT

from .contracts import Flex1ContractError
from .controls import Flex1Camera
from .model import GaussianCloud


def _configure_gsplat_cuda_env() -> None:
    """Point gsplat JIT at CUDA 12.8 + GCC 14 + repo-local extension cache if present."""
    cuda_home = Path("/usr/local/cuda-12.8")
    if cuda_home.is_dir():
        os.environ.setdefault("CUDA_HOME", str(cuda_home))
        cuda_bin = str(cuda_home / "bin")
        cur_path = os.environ.get("PATH", "")
        if cuda_bin not in cur_path.split(":"):
            os.environ["PATH"] = f"{cuda_bin}:{cur_path}" if cur_path else cuda_bin
    if Path("/usr/bin/gcc-14").is_file() and Path("/usr/bin/g++-14").is_file():
        os.environ.setdefault("CC", "/usr/bin/gcc-14")
        os.environ.setdefault("CXX", "/usr/bin/g++-14")
        os.environ.setdefault("CUDAHOSTCXX", "/usr/bin/g++-14")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
    ext_dir = REPO_ROOT / "v3/.local/flex1/torch_extensions"
    ext_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(ext_dir))


@dataclass(frozen=True)
class RenderFrameResult:
    """Single rendered frame with true Gaussian alpha and straight-alpha sRGB RGBA."""

    rgba_straight_u8: np.ndarray   # (H, W, 4) uint8 straight-alpha sRGB
    rgb_white_bg_u8: np.ndarray    # (H, W, 3) uint8 composited over white (for review/fitting)
    alpha_f32: np.ndarray          # (H, W) float32 in [0, 1]
    alpha_stats: dict[str, float]
    true_alpha_available: bool


def premultiplied_to_straight_rgba_u8(
    premul_rgb: torch.Tensor,
    alpha: torch.Tensor,
    *,
    alpha_eps: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Convert premultiplied foreground RGB `[H, W, 3]` + alpha `[H, W, 1]` to straight RGBA u8.

    White-background composite is exact: `premul_rgb + (1 - alpha) * 1.0`.
    Straight-alpha RGB unpremultiplies `premul_rgb / alpha` strictly where `alpha > alpha_eps`
    and sets fully transparent pixels to 0 (no synthetic mask invention).
    """
    if premul_rgb.ndim != 3 or premul_rgb.shape[-1] != 3:
        raise Flex1ContractError(f"Expected premul_rgb [H, W, 3], got {tuple(premul_rgb.shape)}")
    if alpha.ndim == 3 and alpha.shape[-1] == 1:
        a = alpha[..., 0]
    elif alpha.ndim == 2:
        a = alpha
    else:
        raise Flex1ContractError(f"Expected alpha [H, W] or [H, W, 1], got {tuple(alpha.shape)}")

    a_clamped = a.detach().float().clamp(0.0, 1.0)
    pm = premul_rgb.detach().float()

    # Exact white-background composite matching upstream FLEX-1 render_bg_color=(255,255,255)
    white_rgb = (pm + (1.0 - a_clamped.unsqueeze(-1))).clamp(0.0, 1.0)

    # Straight-alpha unpremultiplication
    valid = a_clamped > alpha_eps
    denom = a_clamped.clamp_min(alpha_eps).unsqueeze(-1)
    straight_rgb = torch.where(valid.unsqueeze(-1), (pm / denom).clamp(0.0, 1.0), torch.zeros_like(pm))

    rgba = torch.cat([straight_rgb, a_clamped.unsqueeze(-1)], dim=-1)
    rgba_u8 = (rgba * 255.0).round().clamp(0.0, 255.0).to(torch.uint8).cpu().numpy()
    white_u8 = (white_rgb * 255.0).round().clamp(0.0, 255.0).to(torch.uint8).cpu().numpy()
    alpha_np = a_clamped.cpu().numpy()

    stats = {
        "alpha_min": float(alpha_np.min()),
        "alpha_max": float(alpha_np.max()),
        "alpha_mean": float(alpha_np.mean()),
        "coverage_gt_0_05": float((alpha_np > 0.05).mean()),
        "coverage_gt_0_50": float((alpha_np > 0.50).mean()),
        "coverage_gt_0_95": float((alpha_np > 0.95).mean()),
        "semi_transparent_fraction": float(((alpha_np > 0.05) & (alpha_np < 0.95)).mean()),
    }
    return rgba_u8, white_u8, alpha_np, stats


class GsplatRenderer:
    """True-alpha 3DGS renderer using `gsplat.rasterization` matching FLEX-1 conventions."""

    def __init__(self) -> None:
        _configure_gsplat_cuda_env()
        import gsplat

        self._rasterization = gsplat.rasterization

    def render_torch(
        self,
        cloud: GaussianCloud,
        camera: Flex1Camera,
        *,
        bg_color: tuple[float, float, float] | None = None,
        batch_index: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable gsplat rasterization returning `(rgb [H, W, 3], alpha [H, W, 1])`.

        When `bg_color is None`, `rgb` is premultiplied foreground color (`sum T_i a_i c_i`),
        and `alpha` is exact accumulated opacity (`1 - T_final`).
        """
        device = cloud.means.device
        viewmat = torch.from_numpy(camera.world2cam_opencv).to(device=device, dtype=torch.float32)[
            None, None
        ]  # [1, 1, 4, 4]
        k = torch.from_numpy(camera.intrinsics_px).to(device=device, dtype=torch.float32)[
            None, None
        ]  # [1, 1, 3, 3]

        means = cloud.means[batch_index : batch_index + 1].contiguous()
        quats = cloud.rotations[batch_index : batch_index + 1].contiguous()
        scales = cloud.scales[batch_index : batch_index + 1].contiguous()
        opacities = cloud.opacities[batch_index : batch_index + 1, :, 0].contiguous()
        colors = cloud.shs[batch_index : batch_index + 1].contiguous()

        backgrounds = None
        if bg_color is not None:
            backgrounds = torch.tensor(bg_color, device=device, dtype=torch.float32).view(1, 1, 3)

        render_colors, render_alphas, _ = self._rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat,
            Ks=k,
            backgrounds=backgrounds,
            width=int(camera.width),
            height=int(camera.height),
            packed=False,
            sh_degree=0,
        )
        return render_colors[0, 0], render_alphas[0, 0]

    def render_frame(
        self,
        cloud: GaussianCloud,
        camera: Flex1Camera,
        *,
        batch_index: int = 0,
    ) -> RenderFrameResult:
        """Render one frame with true Gaussian straight-alpha RGBA and white-bg RGB."""
        with torch.no_grad():
            premul_rgb, alpha = self.render_torch(
                cloud, camera, bg_color=None, batch_index=batch_index
            )
            rgba_u8, white_u8, alpha_np, stats = premultiplied_to_straight_rgba_u8(premul_rgb, alpha)
        return RenderFrameResult(
            rgba_straight_u8=rgba_u8,
            rgb_white_bg_u8=white_u8,
            alpha_f32=alpha_np,
            alpha_stats=stats,
            true_alpha_available=True,
        )


def summarize_rgba_integrity(rgba_u8: np.ndarray) -> dict[str, Any]:
    """Validate 512x512 straight-alpha RGBA output dimensions and transparency health."""
    h, w, c = rgba_u8.shape
    a = rgba_u8[:, :, 3].astype(np.float32) / 255.0
    transparent_rgb_max = int(rgba_u8[rgba_u8[:, :, 3] == 0, :3].max()) if np.any(rgba_u8[:, :, 3] == 0) else 0
    return {
        "height": int(h),
        "width": int(w),
        "channels": int(c),
        "dtype": str(rgba_u8.dtype),
        "alpha_min": float(a.min()),
        "alpha_max": float(a.max()),
        "alpha_mean": float(a.mean()),
        "transparent_pixel_fraction": float((rgba_u8[:, :, 3] == 0).mean()),
        "opaque_pixel_fraction": float((rgba_u8[:, :, 3] >= 242).mean()),
        "transparent_rgb_max": transparent_rgb_max,
    }
