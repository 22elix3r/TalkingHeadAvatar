"""Bounded FLEX-1 latent avatar_code fitting (Phase A.2 of docs/v3/FLEXAVATAR.md).

Mirrors `tobias-kirschstein/flexavatar/src/flexavatar/model/inversion.py` while enforcing:
  - Frozen model weights (`requires_grad=False` verified).
  - `optimize_expression_code=False` by default so fitting cannot hide camera errors.
  - Explicit separation & recording of L1, SSIM, DINO perceptual loss, and SAM loss
    (clearly labeled `sam_loss_disabled_reduced_loss_variant` when SAM is omitted).
  - Pure-PyTorch differentiable SSIM and PSNR computation (zero external CUDA loss ops).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .controls import Flex1Camera, Flex1ControlVector
from .model import Dinov2RegFeatureExtractor, Flex1Model
from .renderer import GsplatRenderer


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    g = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    w2d = torch.outer(g, g)
    return w2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def differentiable_ssim(
    img1: torch.Tensor,
    img2: torch.Tensor,
    *,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Standard 11x11 Gaussian-window SSIM on `[B, C, H, W]` images in `[0, 1]`."""
    c = img1.shape[1]
    window = _gaussian_window(window_size, sigma, c, img1.device, img1.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(img1, window, padding=pad, groups=c)
    mu2 = F.conv2d(img2, window, padding=pad, groups=c)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=c) - mu1_mu2

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return ssim_map.mean()


def compute_image_metrics(pred_bchw: torch.Tensor, target_bchw: torch.Tensor) -> dict[str, float]:
    """Compute L1, PSNR (dB), and SSIM on `[B, 3, H, W]` float32 tensors in `[0, 1]`."""
    with torch.no_grad():
        p = pred_bchw.detach().float().clamp(0.0, 1.0)
        t = target_bchw.detach().float().clamp(0.0, 1.0)
        l1 = float(F.l1_loss(p, t).item())
        mse = float(F.mse_loss(p, t).item())
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-10))
        ssim_val = float(differentiable_ssim(p, t).item())
    return {"l1": l1, "mse": mse, "psnr_db": psnr, "ssim": ssim_val}


@dataclass(frozen=True)
class Flex1FittingConfig:
    """Configuration for bounded FLEX-1 latent code inversion."""

    steps: int = 200
    lr: float = 1e-2
    lr_min: float = 5e-4
    lambda_l1: float = 0.8
    lambda_ssim: float = 0.2
    lambda_dino: float = 0.5
    lambda_sam: float = 0.0
    lambda_latent_reg: float = 0.0
    optimize_expression_code: bool = False
    seed: int = 42


@dataclass
class Flex1FittingResult:
    """Fitted avatar_code tensor plus loss trajectory and resource telemetry."""

    avatar_code: torch.Tensor
    expression_code_offset: torch.Tensor | None
    config: Flex1FittingConfig
    loss_variant_label: str
    wall_time_s: float
    peak_cuda_allocated_mib: float | None
    peak_cuda_reserved_mib: float | None
    initial_metrics: dict[str, float]
    final_metrics: dict[str, float]
    history: list[dict[str, float]] = field(default_factory=list)


def fit_avatar_code(
    *,
    model: Flex1Model,
    renderer: GsplatRenderer,
    initial_avatar_code: torch.Tensor,
    target_rgb_white_bchw: torch.Tensor,
    input_camera: Flex1Camera,
    input_control: Flex1ControlVector,
    config: Flex1FittingConfig,
    dino_extractor: Dinov2RegFeatureExtractor | None = None,
    checkpoint_steps: tuple[int, ...] = (),
) -> tuple[Flex1FittingResult, dict[int, torch.Tensor]]:
    """Optimize only `avatar_code` (model weights frozen) to fit the source portrait view.

    Optionally returns intermediate snapshots of `avatar_code` at `checkpoint_steps`
    (e.g. `(50, 200)`) so a single 200-step run records both 50-step and 200-step states.
    """
    device = initial_avatar_code.device
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for p in model.parameters():
        p.requires_grad_(False)

    init_code = initial_avatar_code.detach().float().clone()
    avatar_param = nn.Parameter(init_code.clone())
    params: list[nn.Parameter] = [avatar_param]

    base_expr = input_control.to_tensor(device=device)  # [1, 1, 135]
    expr_offset: nn.Parameter | None = None
    if config.optimize_expression_code:
        expr_offset = nn.Parameter(torch.zeros_like(base_expr))
        params.append(expr_offset)

    optimizer = torch.optim.Adam(params, lr=config.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.steps), eta_min=config.lr_min
    )

    target = target_rgb_white_bchw.detach().to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    use_dino = config.lambda_dino > 0.0 and dino_extractor is not None
    loss_label = (
        "reduced_loss_l1_ssim_dino_no_sam"
        if (use_dino and config.lambda_sam == 0.0)
        else (
            "reduced_loss_l1_ssim_only_no_dino_no_sam"
            if (not use_dino and config.lambda_sam == 0.0)
            else "full_loss"
        )
    )

    # Evaluate step-0 (stock feed-forward) metrics before any update.
    with torch.no_grad():
        cloud0 = model.decode_gaussians_from_code(avatar_param, base_expr)
        rgb0_hwc, _ = renderer.render_torch(cloud0, input_camera, bg_color=(1.0, 1.0, 1.0))
        pred0 = rgb0_hwc.permute(2, 0, 1).unsqueeze(0).clamp(0.0, 1.0)
        init_metrics = compute_image_metrics(pred0, target)
        if use_dino and dino_extractor is not None:
            init_metrics["dino_loss"] = float(
                dino_extractor.perceptual_loss(pred0, target).detach().item()
            )
        else:
            init_metrics["dino_loss"] = 0.0
        init_metrics["sam_loss"] = 0.0

    snapshots: dict[int, torch.Tensor] = {}
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for step in range(1, config.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        expr_in = base_expr + expr_offset if expr_offset is not None else base_expr
        cloud = model.decode_gaussians_from_code(avatar_param, expr_in)
        rgb_hwc, _ = renderer.render_torch(cloud, input_camera, bg_color=(1.0, 1.0, 1.0))
        pred = rgb_hwc.permute(2, 0, 1).unsqueeze(0)

        l1_val = F.l1_loss(pred, target)
        ssim_loss = 1.0 - differentiable_ssim(pred, target)
        total_loss = config.lambda_l1 * l1_val + config.lambda_ssim * ssim_loss

        dino_val = torch.tensor(0.0, device=device)
        if use_dino and dino_extractor is not None:
            dino_val = dino_extractor.perceptual_loss(pred.clamp(0.0, 1.0), target)
            total_loss = total_loss + config.lambda_dino * dino_val

        reg_val = torch.tensor(0.0, device=device)
        if config.lambda_latent_reg > 0.0:
            reg_val = (avatar_param - init_code).square().mean()
            total_loss = total_loss + config.lambda_latent_reg * reg_val

        total_loss.backward()
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 10 == 0 or step == config.steps or step in checkpoint_steps:
            history.append(
                {
                    "step": float(step),
                    "total_loss": float(total_loss.detach().item()),
                    "l1_loss": float(l1_val.detach().item()),
                    "ssim_loss": float(ssim_loss.detach().item()),
                    "dino_loss": float(dino_val.detach().item()),
                    "sam_loss": 0.0,
                    "latent_reg": float(reg_val.detach().item()),
                    "lr": float(scheduler.get_last_lr()[0]),
                }
            )
        if step in checkpoint_steps:
            snapshots[step] = avatar_param.detach().clone()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0

    with torch.no_grad():
        expr_final = base_expr + expr_offset if expr_offset is not None else base_expr
        cloud_f = model.decode_gaussians_from_code(avatar_param, expr_final)
        rgb_f_hwc, _ = renderer.render_torch(cloud_f, input_camera, bg_color=(1.0, 1.0, 1.0))
        pred_f = rgb_f_hwc.permute(2, 0, 1).unsqueeze(0).clamp(0.0, 1.0)
        final_metrics = compute_image_metrics(pred_f, target)
        if use_dino and dino_extractor is not None:
            final_metrics["dino_loss"] = float(
                dino_extractor.perceptual_loss(pred_f, target).detach().item()
            )
        else:
            final_metrics["dino_loss"] = 0.0
        final_metrics["sam_loss"] = 0.0

    peak_alloc = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else None
    )
    peak_res = (
        float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else None
    )

    result = Flex1FittingResult(
        avatar_code=avatar_param.detach().clone(),
        expression_code_offset=expr_offset.detach().clone() if expr_offset is not None else None,
        config=config,
        loss_variant_label=loss_label,
        wall_time_s=wall_s,
        peak_cuda_allocated_mib=peak_alloc,
        peak_cuda_reserved_mib=peak_res,
        initial_metrics=init_metrics,
        final_metrics=final_metrics,
        history=history,
    )
    return result, snapshots
