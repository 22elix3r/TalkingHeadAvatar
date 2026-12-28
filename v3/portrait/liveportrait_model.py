"""Clean, auditable PyTorch implementation of LivePortrait (Human) modules and safe loader.

Attribution:
    Network architectures and camera/keypoint transforms follow KlingAIResearch/LivePortrait
    (commit 9b294b3d0536135442ea73cb01e6cb3ca7029dd3, MIT License, Copyright (c) 2024
    Kuaishou Visual Generation and Interaction Center), human-only modules (F, M, W, G, S).
    InsightFace detection models are explicitly excluded.

Safety:
    Every `.pth` checkpoint undergoes SHA-256 verification (when pinned), zip-archive
    pickle-opcode static auditing via `pickletools.genops` BEFORE deserialization,
    `torch.load(..., weights_only=True)`, and strict key/shape/dtype verification.
"""

from __future__ import annotations

import collections
import math
import pickletools
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
import torch.nn.functional as F
import torch.nn.utils.spectral_norm as spectral_norm

from .contracts import UnsafeCheckpointError, sha256_file

# Strict allowlist of (module, name) globals permitted inside a PyTorch zip tensor archive.
_ALLOWED_PICKLE_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("collections", "OrderedDict"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch._utils", "_rebuild_parameter"),
        ("torch", "FloatStorage"),
        ("torch", "HalfStorage"),
        ("torch", "BFloat16Storage"),
        ("torch", "DoubleStorage"),
        ("torch", "LongStorage"),
        ("torch", "IntStorage"),
        ("torch", "ShortStorage"),
        ("torch", "CharStorage"),
        ("torch", "ByteStorage"),
        ("torch", "BoolStorage"),
        ("torch", "Size"),
    }
)

_FORBIDDEN_PICKLE_OPCODES: frozenset[str] = frozenset(
    {"INST", "OBJ", "EXT1", "EXT2", "EXT4", "PERSID"}
)


def audit_pickle_stream(data: bytes, source_name: str = "<bytes>") -> list[tuple[str, str]]:
    """Statically inspect a pickle byte stream and reject any non-allowlisted globals/opcodes."""
    stack_strings: list[str | None] = []
    seen_globals: list[tuple[str, str]] = []

    try:
        ops = list(pickletools.genops(data))
    except Exception as exc:
        raise UnsafeCheckpointError(f"Invalid pickle stream in {source_name}: {exc}") from exc

    for op, arg, pos in ops:
        name = op.name
        if name in _FORBIDDEN_PICKLE_OPCODES:
            raise UnsafeCheckpointError(
                f"Forbidden pickle opcode {name} at byte {pos} in {source_name}"
            )
        if name == "GLOBAL":
            if not isinstance(arg, str) or " " not in arg:
                raise UnsafeCheckpointError(
                    f"Malformed GLOBAL opcode {arg!r} at byte {pos} in {source_name}"
                )
            mod, attr = arg.split(" ", 1)
            pair = (mod, attr)
            if pair not in _ALLOWED_PICKLE_GLOBALS:
                raise UnsafeCheckpointError(
                    f"Disallowed pickle global {mod}.{attr} at byte {pos} in {source_name}"
                )
            seen_globals.append(pair)
            stack_strings.append(None)
        elif name == "STACK_GLOBAL":
            if len(stack_strings) < 2 or stack_strings[-2] is None or stack_strings[-1] is None:
                raise UnsafeCheckpointError(
                    f"Unresolvable STACK_GLOBAL at byte {pos} in {source_name}"
                )
            attr = stack_strings.pop()
            mod = stack_strings.pop()
            assert mod is not None and attr is not None
            pair = (mod, attr)
            if pair not in _ALLOWED_PICKLE_GLOBALS:
                raise UnsafeCheckpointError(
                    f"Disallowed pickle STACK_GLOBAL {mod}.{attr} at byte {pos} in {source_name}"
                )
            seen_globals.append(pair)
            stack_strings.append(None)
        elif name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "SHORT_BINSTRING", "BINSTRING"):
            stack_strings.append(str(arg))
        elif name in ("MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT", "PROTO", "FRAME"):
            # Metadata opcodes that do not pop string arguments.
            continue
        elif name in ("BINGET", "LONG_BINGET", "GET"):
            # Memo loads could push strings, but conservatively treat as non-string unless resolved.
            stack_strings.append(None)
        else:
            # Conservative stack reset for non-string values so STACK_GLOBAL cannot be smuggled.
            if name in ("POP", "POP_MARK"):
                if stack_strings:
                    stack_strings.pop()
            elif name == "STOP":
                break
            else:
                stack_strings.append(None)

    return seen_globals


def audit_torch_checkpoint_archive(
    path: Path,
    *,
    expected_sha256: str | None = None,
    expected_size_bytes: int | None = None,
) -> dict[str, Any]:
    """Verify SHA-256, zip format, and pickle opcodes BEFORE calling torch.load."""
    if not path.is_file():
        raise UnsafeCheckpointError(f"Checkpoint file does not exist: {path}")

    size = path.stat().st_size
    if expected_size_bytes is not None and size != expected_size_bytes:
        raise UnsafeCheckpointError(
            f"Checkpoint size mismatch for {path}: got {size}, expected {expected_size_bytes}"
        )

    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise UnsafeCheckpointError(
            f"Checkpoint SHA-256 mismatch for {path}: got {digest}, expected {expected_sha256}"
        )

    if not zipfile.is_zipfile(path):
        raise UnsafeCheckpointError(
            f"Checkpoint {path} is not a PyTorch zip tensor archive; legacy raw pickle files are rejected."
        )

    audited_globals: list[tuple[str, str]] = []
    pkl_entries: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        for entry in names:
            if entry.endswith(".pkl"):
                pkl_entries.append(entry)
                stream = zf.read(entry)
                audited_globals.extend(audit_pickle_stream(stream, f"{path.name}:{entry}"))
    if not pkl_entries:
        raise UnsafeCheckpointError(f"Checkpoint zip archive {path} contains no data.pkl entry.")

    return {
        "path": str(path),
        "size_bytes": size,
        "sha256": digest,
        "pkl_entries": pkl_entries,
        "unique_globals": sorted({f"{m}.{a}" for m, a in audited_globals}),
    }


def safe_load_state_dict(
    path: Path,
    *,
    expected_sha256: str | None = None,
    expected_size_bytes: int | None = None,
) -> dict[str, Any]:
    """Audit and load a PyTorch checkpoint strictly with weights_only=True."""
    audit_torch_checkpoint_archive(
        path,
        expected_sha256=expected_sha256,
        expected_size_bytes=expected_size_bytes,
    )
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise UnsafeCheckpointError(f"torch.load(weights_only=True) rejected {path}: {exc}") from exc
    if not isinstance(loaded, Mapping):
        raise UnsafeCheckpointError(f"Expected mapping state_dict in {path}, got {type(loaded).__name__}")
    return dict(loaded)


def _strip_module_prefix(state_dict: Mapping[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    cleaned: OrderedDict[str, torch.Tensor] = OrderedDict()
    for k, v in state_dict.items():
        new_k = k[7:] if k.startswith("module.") else k
        cleaned[new_k] = v
    return cleaned


def load_verified_module_state(
    module: nn.Module,
    state_dict: Mapping[str, Any],
    *,
    module_name: str,
    strip_ddp_prefix: bool = False,
) -> None:
    """Strictly validate tensor names, shapes, and dtypes before loading into `module`."""
    raw = _strip_module_prefix(state_dict) if strip_ddp_prefix else OrderedDict(state_dict)
    expected = module.state_dict()
    expected_keys = set(expected.keys())
    actual_keys = set(raw.keys())

    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    if missing or unexpected:
        raise UnsafeCheckpointError(
            f"State dict key mismatch for {module_name}: "
            f"missing={missing[:8]} (total {len(missing)}), unexpected={unexpected[:8]} (total {len(unexpected)})"
        )

    for key, exp_tensor in expected.items():
        got = raw[key]
        if not isinstance(got, torch.Tensor):
            raise UnsafeCheckpointError(
                f"Non-tensor entry {key!r} ({type(got).__name__}) in {module_name}"
            )
        if tuple(got.shape) != tuple(exp_tensor.shape):
            raise UnsafeCheckpointError(
                f"Tensor shape mismatch for {module_name}.{key}: "
                f"checkpoint={tuple(got.shape)} != expected={tuple(exp_tensor.shape)} "
                "(silent padding/truncation forbidden)."
            )
        if got.is_floating_point() != exp_tensor.is_floating_point():
            raise UnsafeCheckpointError(
                f"Tensor dtype family mismatch for {module_name}.{key}: "
                f"checkpoint={got.dtype} != expected={exp_tensor.dtype}"
            )
        if got.is_floating_point() and not torch.isfinite(got).all():
            raise UnsafeCheckpointError(f"Non-finite weights detected in {module_name}.{key}")

    module.load_state_dict(raw, strict=True)


# ---------------------------------------------------------------------------
# Camera / pose & keypoint geometry (Euler ZYX applied once)
# ---------------------------------------------------------------------------


def headpose_pred_to_degree(pred: torch.Tensor) -> torch.Tensor:
    """Convert 66-bin head pose logits to degrees, or pass through scalar degrees."""
    if pred.ndim > 1 and pred.shape[1] == 66:
        idx = torch.arange(66, device=pred.device, dtype=pred.dtype)
        probs = F.softmax(pred, dim=1)
        return torch.sum(probs * idx, dim=1) * 3.0 - 97.5
    return pred


def get_rotation_matrix(
    pitch_deg: torch.Tensor, yaw_deg: torch.Tensor, roll_deg: torch.Tensor
) -> torch.Tensor:
    """Build transposed right-handed Euler ZYX rotation matrix for row-vector `kp @ R`."""
    deg2rad = math.pi / 180.0
    x = pitch_deg * deg2rad
    y = yaw_deg * deg2rad
    z = roll_deg * deg2rad

    if x.ndim == 1:
        x = x.unsqueeze(1)
    if y.ndim == 1:
        y = y.unsqueeze(1)
    if z.ndim == 1:
        z = z.unsqueeze(1)

    bs = x.shape[0]
    ones = torch.ones((bs, 1), device=x.device, dtype=x.dtype)
    zeros = torch.zeros((bs, 1), device=x.device, dtype=x.dtype)

    cx, sx = torch.cos(x), torch.sin(x)
    cy, sy = torch.cos(y), torch.sin(y)
    cz, sz = torch.cos(z), torch.sin(z)

    rot_x = torch.cat([ones, zeros, zeros, zeros, cx, -sx, zeros, sx, cx], dim=1).reshape(bs, 3, 3)
    rot_y = torch.cat([cy, zeros, sy, zeros, ones, zeros, -sy, zeros, cy], dim=1).reshape(bs, 3, 3)
    rot_z = torch.cat([cz, -sz, zeros, sz, cz, zeros, zeros, zeros, ones], dim=1).reshape(bs, 3, 3)

    rot = rot_z @ rot_y @ rot_x
    return rot.permute(0, 2, 1)


def transform_keypoint(
    kp_canonical: torch.Tensor,
    pitch_deg: torch.Tensor,
    yaw_deg: torch.Tensor,
    roll_deg: torch.Tensor,
    exp: torch.Tensor,
    scale: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    """Apply LivePortrait Eqn. 2 once: s * (x_c @ R^T + exp) + [tx, ty, 0]."""
    bs = kp_canonical.shape[0]
    kp = kp_canonical.view(bs, -1, 3)
    exp_v = exp.view(bs, kp.shape[1], 3)
    rot_mat = get_rotation_matrix(
        headpose_pred_to_degree(pitch_deg),
        headpose_pred_to_degree(yaw_deg),
        headpose_pred_to_degree(roll_deg),
    )
    out = kp @ rot_mat + exp_v
    out = out * scale.view(bs, 1, 1)
    out = out.clone()
    out[:, :, 0:2] = out[:, :, 0:2] + t[:, None, 0:2]
    return out


# ---------------------------------------------------------------------------
# Building blocks matching LivePortrait human checkpoint parameter names
# ---------------------------------------------------------------------------


def make_coordinate_grid(spatial_size: tuple[int, int, int], ref: torch.Tensor) -> torch.Tensor:
    d, h, w = spatial_size
    x = torch.arange(w, device=ref.device, dtype=ref.dtype)
    y = torch.arange(h, device=ref.device, dtype=ref.dtype)
    z = torch.arange(d, device=ref.device, dtype=ref.dtype)

    x = 2.0 * (x / (w - 1)) - 1.0
    y = 2.0 * (y / (h - 1)) - 1.0
    z = 2.0 * (z / (d - 1)) - 1.0

    yy = y.view(1, -1, 1).repeat(d, 1, w)
    xx = x.view(1, 1, -1).repeat(d, h, 1)
    zz = z.view(-1, 1, 1).repeat(1, h, w)
    return torch.stack([xx, yy, zz], dim=3)


def kp2gaussian(
    kp: torch.Tensor,
    spatial_size: tuple[int, int, int],
    kp_variance: float,
    coordinate_grid: torch.Tensor | None = None,
) -> torch.Tensor:
    if coordinate_grid is None:
        coordinate_grid = make_coordinate_grid(spatial_size, kp)
    lead = len(kp.shape) - 1
    grid = coordinate_grid.view(*((1,) * lead), *coordinate_grid.shape)
    mean = kp.view(*kp.shape[:lead], 1, 1, 1, 3)
    diff = grid - mean
    return torch.exp(-0.5 * (diff * diff).sum(dim=-1) / kp_variance)


class ResBlock3d(nn.Module):
    def __init__(self, in_features: int, kernel_size: int = 3, padding: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_features, in_features, kernel_size=kernel_size, padding=padding)
        self.conv2 = nn.Conv3d(in_features, in_features, kernel_size=kernel_size, padding=padding)
        self.norm1 = nn.BatchNorm3d(in_features, affine=True)
        self.norm2 = nn.BatchNorm3d(in_features, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.norm1(x)))
        out = self.conv2(F.relu(self.norm2(out)))
        return out + x


class UpBlock3d(nn.Module):
    def __init__(self, in_features: int, out_features: int, kernel_size: int = 3, padding: int = 1, groups: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_features, out_features, kernel_size=kernel_size, padding=padding, groups=groups)
        self.norm = nn.BatchNorm3d(out_features, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.interpolate(x, scale_factor=(1, 2, 2))
        out = self.conv(out)
        out = self.norm(out)
        return F.relu(out)


class DownBlock2d(nn.Module):
    def __init__(self, in_features: int, out_features: int, kernel_size=(3, 3), padding=(1, 1), groups: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_features, out_features, kernel_size=kernel_size, padding=padding, groups=groups)
        self.norm = nn.BatchNorm2d(out_features, affine=True)
        self.pool = nn.AvgPool2d(kernel_size=(2, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(F.relu(self.norm(self.conv(x))))


class DownBlock3d(nn.Module):
    def __init__(self, in_features: int, out_features: int, kernel_size: int = 3, padding: int = 1, groups: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_features, out_features, kernel_size=kernel_size, padding=padding, groups=groups)
        self.norm = nn.BatchNorm3d(out_features, affine=True)
        self.pool = nn.AvgPool3d(kernel_size=(1, 2, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(F.relu(self.norm(self.conv(x))))


class SameBlock2d(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        groups: int = 1,
        kernel_size=(3, 3),
        padding=(1, 1),
        lrelu: bool = False,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_features, out_features, kernel_size=kernel_size, padding=padding, groups=groups)
        self.norm = nn.BatchNorm2d(out_features, affine=True)
        self.ac: nn.Module = nn.LeakyReLU() if lrelu else nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ac(self.norm(self.conv(x)))


class HourglassEncoder(nn.Module):
    def __init__(self, block_expansion: int, in_features: int, num_blocks: int = 3, max_features: int = 256) -> None:
        super().__init__()
        self.down_blocks = nn.ModuleList(
            [
                DownBlock3d(
                    in_features if i == 0 else min(max_features, block_expansion * (2**i)),
                    min(max_features, block_expansion * (2 ** (i + 1))),
                    kernel_size=3,
                    padding=1,
                )
                for i in range(num_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outs = [x]
        for down in self.down_blocks:
            outs.append(down(outs[-1]))
        return outs


class HourglassDecoder(nn.Module):
    def __init__(self, block_expansion: int, in_features: int, num_blocks: int = 3, max_features: int = 256) -> None:
        super().__init__()
        up_blocks = []
        for i in range(num_blocks - 1, -1, -1):
            in_filters = (1 if i == num_blocks - 1 else 2) * min(max_features, block_expansion * (2 ** (i + 1)))
            out_filters = min(max_features, block_expansion * (2**i))
            up_blocks.append(UpBlock3d(in_filters, out_filters, kernel_size=3, padding=1))
        self.up_blocks = nn.ModuleList(up_blocks)
        self.out_filters = block_expansion + in_features
        self.conv = nn.Conv3d(self.out_filters, self.out_filters, kernel_size=3, padding=1)
        self.norm = nn.BatchNorm3d(self.out_filters, affine=True)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        out = x.pop()
        for up in self.up_blocks:
            out = up(out)
            skip = x.pop()
            out = torch.cat([out, skip], dim=1)
        return F.relu(self.norm(self.conv(out)))


class Hourglass(nn.Module):
    def __init__(self, block_expansion: int, in_features: int, num_blocks: int = 3, max_features: int = 256) -> None:
        super().__init__()
        self.encoder = HourglassEncoder(block_expansion, in_features, num_blocks, max_features)
        self.decoder = HourglassDecoder(block_expansion, in_features, num_blocks, max_features)
        self.out_filters = self.decoder.out_filters

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class GRN(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-6, data_format: str = "channels_last") -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        self.normalized_shape = (normalized_shape,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class ConvNeXtV2Block(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.grn = GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.drop_path = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.pwconv2(self.grn(self.act(self.pwconv1(self.norm(x)))))
        x = x.permute(0, 3, 1, 2)
        return residual + self.drop_path(x)


class ConvNeXtV2(nn.Module):
    def __init__(
        self,
        in_chans: int = 3,
        depths: tuple[int, ...] = (3, 3, 9, 3),
        dims: tuple[int, ...] = (96, 192, 384, 768),
        num_bins: int = 66,
        num_kp: int = 21,
    ) -> None:
        super().__init__()
        self.depths = list(depths)
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(
            nn.Sequential(
                nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
                LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
            )
        )
        for i in range(3):
            self.downsample_layers.append(
                nn.Sequential(
                    LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                    nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
                )
            )
        self.stages = nn.ModuleList(
            [nn.Sequential(*[ConvNeXtV2Block(dim=dims[i]) for _ in range(depths[i])]) for i in range(4)]
        )
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.fc_kp = nn.Linear(dims[-1], 3 * num_kp)
        self.fc_scale = nn.Linear(dims[-1], 1)
        self.fc_pitch = nn.Linear(dims[-1], num_bins)
        self.fc_yaw = nn.Linear(dims[-1], num_bins)
        self.fc_roll = nn.Linear(dims[-1], num_bins)
        self.fc_t = nn.Linear(dims[-1], 3)
        self.fc_exp = nn.Linear(dims[-1], 3 * num_kp)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        for i in range(4):
            x = self.stages[i](self.downsample_layers[i](x))
        feat = self.norm(x.mean([-2, -1]))
        return {
            "pitch": self.fc_pitch(feat),
            "yaw": self.fc_yaw(feat),
            "roll": self.fc_roll(feat),
            "t": self.fc_t(feat),
            "exp": self.fc_exp(feat),
            "scale": self.fc_scale(feat),
            "kp": self.fc_kp(feat),
        }


class SPADE(nn.Module):
    def __init__(self, norm_nc: int, label_nc: int) -> None:
        super().__init__()
        self.param_free_norm = nn.InstanceNorm2d(norm_nc, affine=False)
        nhidden = 128
        self.mlp_shared = nn.Sequential(
            nn.Conv2d(label_nc, nhidden, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.mlp_gamma = nn.Conv2d(nhidden, norm_nc, kernel_size=3, padding=1)
        self.mlp_beta = nn.Conv2d(nhidden, norm_nc, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, segmap: torch.Tensor) -> torch.Tensor:
        normalized = self.param_free_norm(x)
        seg = F.interpolate(segmap, size=x.shape[2:], mode="nearest")
        actv = self.mlp_shared(seg)
        return normalized * (1.0 + self.mlp_gamma(actv)) + self.mlp_beta(actv)


class SPADEResnetBlock(nn.Module):
    def __init__(self, fin: int, fout: int, label_nc: int, use_spectral: bool = True) -> None:
        super().__init__()
        self.learned_shortcut = fin != fout
        fmiddle = min(fin, fout)
        c0 = nn.Conv2d(fin, fmiddle, kernel_size=3, padding=1)
        c1 = nn.Conv2d(fmiddle, fout, kernel_size=3, padding=1)
        self.conv_0 = spectral_norm(c0) if use_spectral else c0
        self.conv_1 = spectral_norm(c1) if use_spectral else c1
        if self.learned_shortcut:
            cs = nn.Conv2d(fin, fout, kernel_size=1, bias=False)
            self.conv_s = spectral_norm(cs) if use_spectral else cs
        self.norm_0 = SPADE(fin, label_nc)
        self.norm_1 = SPADE(fmiddle, label_nc)
        if self.learned_shortcut:
            self.norm_s = SPADE(fin, label_nc)

    def forward(self, x: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        x_s = self.conv_s(self.norm_s(x, seg)) if self.learned_shortcut else x
        dx = self.conv_0(F.leaky_relu(self.norm_0(x, seg), 0.2))
        dx = self.conv_1(F.leaky_relu(self.norm_1(dx, seg), 0.2))
        return x_s + dx


# ---------------------------------------------------------------------------
# Top-level 5 LivePortrait Human Modules (F, M, W, G, S)
# ---------------------------------------------------------------------------


class AppearanceFeatureExtractor(nn.Module):
    def __init__(
        self,
        image_channel: int = 3,
        block_expansion: int = 64,
        num_down_blocks: int = 2,
        max_features: int = 512,
        reshape_channel: int = 32,
        reshape_depth: int = 16,
        num_resblocks: int = 6,
    ) -> None:
        super().__init__()
        self.reshape_channel = reshape_channel
        self.reshape_depth = reshape_depth
        self.first = SameBlock2d(image_channel, block_expansion, kernel_size=(3, 3), padding=(1, 1))
        down_blocks = []
        out_features = block_expansion
        for i in range(num_down_blocks):
            in_features = min(max_features, block_expansion * (2**i))
            out_features = min(max_features, block_expansion * (2 ** (i + 1)))
            down_blocks.append(DownBlock2d(in_features, out_features, kernel_size=(3, 3), padding=(1, 1)))
        self.down_blocks = nn.ModuleList(down_blocks)
        self.second = nn.Conv2d(out_features, max_features, kernel_size=1, stride=1)
        self.resblocks_3d = nn.Sequential()
        for i in range(num_resblocks):
            self.resblocks_3d.add_module(f"3dr{i}", ResBlock3d(reshape_channel, kernel_size=3, padding=1))

    def forward(self, source_image: torch.Tensor) -> torch.Tensor:
        out = self.first(source_image)
        for block in self.down_blocks:
            out = block(out)
        out = self.second(out)
        bs, _, h, w = out.shape
        f_s = out.view(bs, self.reshape_channel, self.reshape_depth, h, w)
        return self.resblocks_3d(f_s)


class MotionExtractor(nn.Module):
    def __init__(
        self,
        num_kp: int = 21,
        backbone: str = "convnextv2_tiny",
        depths: tuple[int, ...] = (3, 3, 9, 3),
        dims: tuple[int, ...] = (96, 192, 384, 768),
    ) -> None:
        super().__init__()
        if backbone != "convnextv2_tiny":
            raise ValueError(f"Unsupported LivePortrait MotionExtractor backbone: {backbone!r}")
        self.detector = ConvNeXtV2(depths=depths, dims=dims, num_kp=num_kp, num_bins=66)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.detector(x)


class DenseMotionNetwork(nn.Module):
    def __init__(
        self,
        block_expansion: int,
        num_blocks: int,
        max_features: int,
        num_kp: int,
        feature_channel: int,
        reshape_depth: int,
        compress: int,
        estimate_occlusion_map: bool = True,
    ) -> None:
        super().__init__()
        self.hourglass = Hourglass(
            block_expansion=block_expansion,
            in_features=(num_kp + 1) * (compress + 1),
            max_features=max_features,
            num_blocks=num_blocks,
        )
        self.mask = nn.Conv3d(self.hourglass.out_filters, num_kp + 1, kernel_size=7, padding=3)
        self.compress = nn.Conv3d(feature_channel, compress, kernel_size=1)
        self.norm = nn.BatchNorm3d(compress, affine=True)
        self.num_kp = num_kp
        self.flag_estimate_occlusion_map = estimate_occlusion_map
        if self.flag_estimate_occlusion_map:
            self.occlusion: nn.Module | None = nn.Conv2d(
                self.hourglass.out_filters * reshape_depth, 1, kernel_size=7, padding=3
            )
        else:
            self.occlusion = None

    def precompute_source_cache(self, feature: torch.Tensor, kp_source: torch.Tensor) -> dict[str, torch.Tensor]:
        """Precompute source-only 3D tensors ONCE for a fixed character."""
        bs, _, d, h, w = feature.shape
        feat = F.relu(self.norm(self.compress(feature)))
        feat_rep = (
            feat.unsqueeze(1)
            .repeat(1, self.num_kp + 1, 1, 1, 1, 1)
            .view(bs * (self.num_kp + 1), -1, d, h, w)
            .contiguous()
        )
        base_grid = make_coordinate_grid((d, h, w), ref=feat)
        id_grid_6d = base_grid.view(1, 1, d, h, w, 3).repeat(bs, 1, 1, 1, 1, 1).contiguous()
        kp_src_cast = kp_source.to(dtype=feat.dtype)
        g_src = kp2gaussian(kp_src_cast, spatial_size=(d, h, w), kp_variance=0.01, coordinate_grid=base_grid)
        zeros_bg = torch.zeros((bs, 1, d, h, w), device=feat.device, dtype=feat.dtype)
        return {
            "feat_rep": feat_rep,
            "base_grid": base_grid,
            "id_grid_6d": id_grid_6d,
            "g_src": g_src,
            "zeros_bg": zeros_bg,
            "kp_src_cast": kp_src_cast,
        }

    def _create_sparse_motions(
        self,
        feature: torch.Tensor,
        kp_driving: torch.Tensor,
        kp_source: torch.Tensor,
        id_grid_6d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bs, _, d, h, w = feature.shape
        if id_grid_6d is None:
            identity_grid = make_coordinate_grid((d, h, w), ref=kp_source).view(1, 1, d, h, w, 3)
            id_rep = identity_grid.repeat(bs, 1, 1, 1, 1, 1)
        else:
            identity_grid = id_grid_6d[:1]
            id_rep = id_grid_6d
        kp_d = kp_driving.to(dtype=identity_grid.dtype)
        kp_s = kp_source.to(dtype=identity_grid.dtype)
        driving_to_source = (
            identity_grid
            - kp_d.view(bs, self.num_kp, 1, 1, 1, 3)
            + kp_s.view(bs, self.num_kp, 1, 1, 1, 3)
        )
        return torch.cat([id_rep, driving_to_source], dim=1)

    def _create_deformed_feature(
        self,
        feature: torch.Tensor,
        sparse_motions: torch.Tensor,
        feat_rep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bs, _, d, h, w = feature.shape
        if feat_rep is None:
            feat_rep = (
                feature.unsqueeze(1)
                .repeat(1, self.num_kp + 1, 1, 1, 1, 1)
                .view(bs * (self.num_kp + 1), -1, d, h, w)
            )
        grid = sparse_motions.view(bs * (self.num_kp + 1), d, h, w, 3).to(dtype=feat_rep.dtype)
        deformed = F.grid_sample(feat_rep, grid, align_corners=False)
        return deformed.view(bs, self.num_kp + 1, -1, d, h, w)

    def _create_heatmaps(
        self,
        spatial_size: tuple[int, int, int],
        kp_driving: torch.Tensor,
        kp_source: torch.Tensor,
        source_cache: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if source_cache is not None:
            base_grid = source_cache["base_grid"]
            kp_d = kp_driving.to(dtype=base_grid.dtype)
            g_dri = kp2gaussian(kp_d, spatial_size=spatial_size, kp_variance=0.01, coordinate_grid=base_grid)
            diff = g_dri - source_cache["g_src"]
            zeros = source_cache["zeros_bg"]
        else:
            g_dri = kp2gaussian(kp_driving, spatial_size=spatial_size, kp_variance=0.01)
            g_src = kp2gaussian(kp_source, spatial_size=spatial_size, kp_variance=0.01)
            diff = g_dri - g_src
            zeros = torch.zeros(
                (diff.shape[0], 1, spatial_size[0], spatial_size[1], spatial_size[2]),
                device=diff.device,
                dtype=diff.dtype,
            )
        return torch.cat([zeros, diff], dim=1).unsqueeze(2)

    def forward(
        self,
        feature: torch.Tensor,
        kp_driving: torch.Tensor,
        kp_source: torch.Tensor,
        source_cache: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        bs, _, d, h, w = feature.shape
        if source_cache is not None:
            sparse_motion = self._create_sparse_motions(
                feature, kp_driving, source_cache["kp_src_cast"], id_grid_6d=source_cache["id_grid_6d"]
            )
            deformed = self._create_deformed_feature(feature, sparse_motion, feat_rep=source_cache["feat_rep"])
            heatmap = self._create_heatmaps((d, h, w), kp_driving, source_cache["kp_src_cast"], source_cache=source_cache)
        else:
            feat = F.relu(self.norm(self.compress(feature)))
            sparse_motion = self._create_sparse_motions(feat, kp_driving, kp_source)
            deformed = self._create_deformed_feature(feat, sparse_motion)
            heatmap = self._create_heatmaps((d, h, w), kp_driving, kp_source)

        inp = torch.cat([heatmap, deformed], dim=2).view(bs, -1, d, h, w)
        pred = self.hourglass(inp)

        mask = F.softmax(self.mask(pred), dim=1)
        deformation = (sparse_motion.permute(0, 1, 5, 2, 3, 4) * mask.unsqueeze(2)).sum(dim=1)
        deformation = deformation.permute(0, 2, 3, 4, 1)

        out: dict[str, torch.Tensor] = {"mask": mask, "deformation": deformation}
        if self.flag_estimate_occlusion_map and self.occlusion is not None:
            pred_2d = pred.view(bs, -1, h, w)
            out["occlusion_map"] = torch.sigmoid(self.occlusion(pred_2d))
        return out


class WarpingNetwork(nn.Module):
    def __init__(
        self,
        num_kp: int = 21,
        block_expansion: int = 64,
        max_features: int = 512,
        num_down_blocks: int = 2,
        reshape_channel: int = 32,
        estimate_occlusion_map: bool = True,
        dense_motion_params: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.flag_use_occlusion_map = True
        self.estimate_occlusion_map = estimate_occlusion_map
        self.dense_motion_network: DenseMotionNetwork | None = None
        if dense_motion_params is not None:
            self.dense_motion_network = DenseMotionNetwork(
                num_kp=num_kp,
                feature_channel=reshape_channel,
                estimate_occlusion_map=estimate_occlusion_map,
                **dict(dense_motion_params),
            )
        ch = block_expansion * (2**num_down_blocks)
        self.third = SameBlock2d(max_features, ch, kernel_size=(3, 3), padding=(1, 1), lrelu=True)
        self.fourth = nn.Conv2d(ch, ch, kernel_size=1, stride=1)

    def precompute_source_cache(self, feature_3d: torch.Tensor, kp_source: torch.Tensor) -> dict[str, torch.Tensor]:
        assert self.dense_motion_network is not None
        return self.dense_motion_network.precompute_source_cache(feature_3d, kp_source)

    def forward(
        self,
        feature_3d: torch.Tensor,
        kp_driving: torch.Tensor,
        kp_source: torch.Tensor,
        source_cache: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor | None]:
        assert self.dense_motion_network is not None
        dense = self.dense_motion_network(
            feature=feature_3d,
            kp_driving=kp_driving,
            kp_source=kp_source,
            source_cache=source_cache,
        )
        occ = dense.get("occlusion_map")
        deformation = dense["deformation"]
        out = F.grid_sample(feature_3d, deformation.to(dtype=feature_3d.dtype), align_corners=False)
        bs, c, d, h, w = out.shape
        out = self.fourth(self.third(out.view(bs, c * d, h, w)))
        if self.flag_use_occlusion_map and occ is not None:
            out = out * occ
        return {"occlusion_map": occ, "deformation": deformation, "out": out}


class SPADEDecoder(nn.Module):
    def __init__(
        self,
        upscale: int = 2,
        max_features: int = 512,
        block_expansion: int = 64,
        out_channels: int = 64,
        num_down_blocks: int = 2,
    ) -> None:
        super().__init__()
        input_channels = block_expansion
        for i in range(num_down_blocks):
            input_channels = min(max_features, block_expansion * (2 ** (i + 1)))
        self.upscale = upscale
        self.fc = nn.Conv2d(input_channels, 2 * input_channels, 3, padding=1)
        self.G_middle_0 = SPADEResnetBlock(2 * input_channels, 2 * input_channels, input_channels)
        self.G_middle_1 = SPADEResnetBlock(2 * input_channels, 2 * input_channels, input_channels)
        self.G_middle_2 = SPADEResnetBlock(2 * input_channels, 2 * input_channels, input_channels)
        self.G_middle_3 = SPADEResnetBlock(2 * input_channels, 2 * input_channels, input_channels)
        self.G_middle_4 = SPADEResnetBlock(2 * input_channels, 2 * input_channels, input_channels)
        self.G_middle_5 = SPADEResnetBlock(2 * input_channels, 2 * input_channels, input_channels)
        self.up_0 = SPADEResnetBlock(2 * input_channels, input_channels, input_channels)
        self.up_1 = SPADEResnetBlock(input_channels, out_channels, input_channels)
        self.up = nn.Upsample(scale_factor=2)
        if self.upscale is None or self.upscale <= 1:
            self.conv_img: nn.Module = nn.Conv2d(out_channels, 3, 3, padding=1)
        else:
            self.conv_img = nn.Sequential(
                nn.Conv2d(out_channels, 3 * (2 * 2), kernel_size=3, padding=1),
                nn.PixelShuffle(upscale_factor=2),
            )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        seg = feature
        x = self.fc(feature)
        x = self.G_middle_0(x, seg)
        x = self.G_middle_1(x, seg)
        x = self.G_middle_2(x, seg)
        x = self.G_middle_3(x, seg)
        x = self.G_middle_4(x, seg)
        x = self.G_middle_5(x, seg)
        x = self.up_0(self.up(x), seg)
        x = self.up_1(self.up(x), seg)
        return torch.sigmoid(self.conv_img(F.leaky_relu(x, 0.2)))


class StitchingRetargetingNetwork(nn.Module):
    def __init__(self, input_size: int, hidden_sizes: list[int], output_size: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_size
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU(inplace=True))
            prev = h
        layers.append(nn.Linear(prev, output_size))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


@dataclass
class LivePortraitHumanBundle:
    """Loaded, verified set of LivePortrait Human neural modules."""

    appearance_feature_extractor: AppearanceFeatureExtractor
    motion_extractor: MotionExtractor
    warping_module: WarpingNetwork
    spade_generator: SPADEDecoder
    stitching: StitchingRetargetingNetwork
    retarget_lip: StitchingRetargetingNetwork
    retarget_eye: StitchingRetargetingNetwork
    device: torch.device
    audit_records: dict[str, dict[str, Any]]

    def to_eval(self) -> "LivePortraitHumanBundle":
        for mod in (
            self.appearance_feature_extractor,
            self.motion_extractor,
            self.warping_module,
            self.spade_generator,
            self.stitching,
            self.retarget_lip,
            self.retarget_eye,
        ):
            mod.to(self.device)
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)
        return self


def build_liveportrait_human_modules(model_params: Mapping[str, Any]) -> tuple[
    AppearanceFeatureExtractor,
    MotionExtractor,
    WarpingNetwork,
    SPADEDecoder,
    StitchingRetargetingNetwork,
    StitchingRetargetingNetwork,
    StitchingRetargetingNetwork,
]:
    f_net = AppearanceFeatureExtractor(**dict(model_params["appearance_feature_extractor"]))
    m_net = MotionExtractor(**dict(model_params["motion_extractor"]))
    w_net = WarpingNetwork(**dict(model_params["warping_module"]))
    g_net = SPADEDecoder(**dict(model_params["spade_generator"]))
    s_cfg = model_params["stitching_retargeting_module"]
    s_stitch = StitchingRetargetingNetwork(**dict(s_cfg["stitching"]))
    s_lip = StitchingRetargetingNetwork(**dict(s_cfg["lip"]))
    s_eye = StitchingRetargetingNetwork(**dict(s_cfg["eye"]))
    return f_net, m_net, w_net, g_net, s_stitch, s_lip, s_eye


def load_liveportrait_human_bundle(
    manifest: Mapping[str, Any],
    repo_root: Path,
    device: str | torch.device = "cuda",
) -> LivePortraitHumanBundle:
    """Audit and load all five pinned LivePortrait Human checkpoints."""
    pm = manifest["portrait_model"]
    wsrc = pm["weights_source"]
    wroot = Path(wsrc["local_root"])
    if not wroot.is_absolute():
        wroot = repo_root / wroot
    files = wsrc["files"]

    f_net, m_net, w_net, g_net, s_stitch, s_lip, s_eye = build_liveportrait_human_modules(pm["model_params"])
    audits: dict[str, dict[str, Any]] = {}

    for key, mod in (
        ("appearance_feature_extractor", f_net),
        ("motion_extractor", m_net),
        ("warping_module", w_net),
        ("spade_generator", g_net),
    ):
        spec = files[key]
        ckpt_path = wroot / spec["relative_path"]
        audits[key] = audit_torch_checkpoint_archive(
            ckpt_path,
            expected_sha256=spec["sha256"],
            expected_size_bytes=int(spec["size_bytes"]),
        )
        sd = safe_load_state_dict(
            ckpt_path,
            expected_sha256=spec["sha256"],
            expected_size_bytes=int(spec["size_bytes"]),
        )
        load_verified_module_state(mod, sd, module_name=key)

    s_spec = files["stitching_retargeting_module"]
    s_path = wroot / s_spec["relative_path"]
    audits["stitching_retargeting_module"] = audit_torch_checkpoint_archive(
        s_path,
        expected_sha256=s_spec["sha256"],
        expected_size_bytes=int(s_spec["size_bytes"]),
    )
    s_sd = safe_load_state_dict(
        s_path,
        expected_sha256=s_spec["sha256"],
        expected_size_bytes=int(s_spec["size_bytes"]),
    )
    for subkey, mod in (
        ("retarget_shoulder", s_stitch),
        ("retarget_mouth", s_lip),
        ("retarget_eye", s_eye),
    ):
        if subkey not in s_sd:
            raise UnsafeCheckpointError(f"Missing sub-checkpoint {subkey!r} in {s_path}")
        load_verified_module_state(mod, s_sd[subkey], module_name=f"stitching.{subkey}", strip_ddp_prefix=True)

    dev = torch.device(device)
    bundle = LivePortraitHumanBundle(
        appearance_feature_extractor=f_net,
        motion_extractor=m_net,
        warping_module=w_net,
        spade_generator=g_net,
        stitching=s_stitch,
        retarget_lip=s_lip,
        retarget_eye=s_eye,
        device=dev,
        audit_records=audits,
    )
    return bundle.to_eval()
