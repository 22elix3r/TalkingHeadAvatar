"""Audited UIKA model loader, canonical head caching split, and 3DGS rasterizer wrapper.

Loads reconstruction modules from pinned ant-research/UIKA@c539f41df842ff21faba49cd60e65e73774e8fbd
without modifying upstream files, without executing any pickle, and without requiring
pytorch3d, timm, pytorch_lightning, xformers, VGGHead, or StyleMatte.
"""

from __future__ import annotations

import contextlib
import gc
import json
import math
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from . import (
    UIKA_CHECKPOINT_SHA256,
    UIKA_CHECKPOINT_SIZE_BYTES,
    UIKA_CODE_COMMIT,
    UIKA_DEFAULT_EXPR_DIM,
    UIKA_DEFAULT_SHAPE_DIM,
    UIKA_DEFAULT_UV_MAP_SIZE,
    UIKA_DEFAULT_UV_TOKEN_SIZE,
    UIKA_HF_REVISION,
)
from .geometry import (
    CanonicalGaussians,
    FlameSkinningEngine,
    PoseMode,
    matrix_to_quaternion_wxyz,
)
from .safety import (
    FlameBasisAuditReport,
    UIKASafetyError,
    load_obj_faces,
    validate_flame_basis_tensors,
    verify_uika_checkpoint,
)


def uv_reproject(
    rgb_image: torch.Tensor,
    mask: torch.Tensor,
    uv_map: torch.Tensor,
    per_view_uv_size: int,
    aggregated_uv_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch equivalent of ant-research/UIKA uika.models.uv_modules.uv_reproject."""
    B, V, _, H, W = rgb_image.shape
    device = rgb_image.device
    bv_batch_size = B * V

    rgb_permuted = rgb_image.reshape(bv_batch_size, 3, H, W).permute(0, 2, 3, 1)
    mask_squeezed = mask.reshape(bv_batch_size, H, W)
    uv_permuted = uv_map.reshape(bv_batch_size, 2, H, W).permute(0, 2, 3, 1)

    valid_mask = mask_squeezed > 0
    if not torch.any(valid_mask):
        return (
            torch.zeros((B, V, 3, per_view_uv_size, per_view_uv_size), dtype=rgb_image.dtype, device=device),
            torch.zeros((B, 4, aggregated_uv_size, aggregated_uv_size), dtype=rgb_image.dtype, device=device),
        )

    source_colors = rgb_permuted[valid_mask].float()
    valid_uvs = torch.clamp(uv_permuted[valid_mask], 0.0, 1.0)
    batch_indices = torch.arange(bv_batch_size, device=device).view(bv_batch_size, 1, 1).expand(-1, H, W)
    valid_bv_indices = batch_indices[valid_mask]

    # Path 1: per-view UV planes
    target_indices1 = (valid_uvs * (per_view_uv_size - 1)).round().long()
    target_u1 = torch.clamp(target_indices1[:, 0], 0, per_view_uv_size - 1)
    target_v1 = torch.clamp(target_indices1[:, 1], 0, per_view_uv_size - 1)
    flat_indices1 = (
        valid_bv_indices * (per_view_uv_size * per_view_uv_size)
        + target_v1 * per_view_uv_size
        + target_u1
    )

    flat_color_sum1 = torch.zeros(
        bv_batch_size * per_view_uv_size * per_view_uv_size, 3, dtype=torch.float32, device=device
    )
    flat_count1 = torch.zeros(
        bv_batch_size * per_view_uv_size * per_view_uv_size, dtype=torch.int32, device=device
    )
    flat_color_sum1.index_add_(0, flat_indices1, source_colors)
    flat_count1.index_add_(0, flat_indices1, torch.ones_like(flat_indices1, dtype=torch.int32))

    color_sum1 = flat_color_sum1.view(bv_batch_size, per_view_uv_size, per_view_uv_size, 3)
    count1 = flat_count1.view(bv_batch_size, per_view_uv_size, per_view_uv_size, 1)
    avg_colors1 = color_sum1 / count1.float().clamp(min=1)
    per_view_planes = (
        torch.where(count1 > 0, avg_colors1, torch.zeros_like(avg_colors1))
        .view(B, V, per_view_uv_size, per_view_uv_size, 3)
        .permute(0, 1, 4, 2, 3)
    )

    # Path 2: batch-aggregated UV plane
    valid_b_indices = valid_bv_indices // V
    target_indices2 = (valid_uvs * (aggregated_uv_size - 1)).round().long()
    target_u2 = torch.clamp(target_indices2[:, 0], 0, aggregated_uv_size - 1)
    target_v2 = torch.clamp(target_indices2[:, 1], 0, aggregated_uv_size - 1)
    flat_indices2 = (
        valid_b_indices * (aggregated_uv_size * aggregated_uv_size)
        + target_v2 * aggregated_uv_size
        + target_u2
    )

    flat_color_sum2 = torch.zeros(
        B * aggregated_uv_size * aggregated_uv_size, 3, dtype=torch.float32, device=device
    )
    flat_count2 = torch.zeros(
        B * aggregated_uv_size * aggregated_uv_size, dtype=torch.int32, device=device
    )
    flat_color_sum2.index_add_(0, flat_indices2, source_colors)
    flat_count2.index_add_(0, flat_indices2, torch.ones_like(flat_indices2, dtype=torch.int32))

    color_sum2 = flat_color_sum2.view(B, aggregated_uv_size, aggregated_uv_size, 3)
    count2 = flat_count2.view(B, aggregated_uv_size, aggregated_uv_size, 1)
    avg_colors2 = color_sum2 / count2.float().clamp(min=1)
    aggregated_rgb = torch.where(count2 > 0, avg_colors2, torch.zeros_like(avg_colors2))

    aggregated_rgb_chw = aggregated_rgb.permute(0, 3, 1, 2)
    aggregated_count_chw = count2.float().permute(0, 3, 1, 2)
    log_scaled = torch.log1p(aggregated_count_chw)
    max_vals, _ = torch.max(log_scaled.flatten(1), dim=1, keepdim=True)
    max_vals = max_vals.view(log_scaled.shape[0], 1, 1, 1).clamp(min=1e-6)
    aggregated_count_chw = log_scaled / max_vals
    aggregated_plane = torch.cat([aggregated_rgb_chw, aggregated_count_chw], dim=1)

    return per_view_planes.to(rgb_image.dtype), aggregated_plane.to(rgb_image.dtype)


@contextlib.contextmanager
def _upstream_uika_import_context(uika_repo_root: Path):
    """Temporarily add pinned UIKA source to sys.path with lightweight shims for unused imports.

    Only shims optional packages that UIKA inference does not execute:
      - `pytorch3d.transforms.matrix_to_quaternion` (unused when fix_rotation=False; backed by our exact function)
      - `uika.models.uv_modules.p3dmm` (training-only Pixel3DMM wrapper pulling timm/lightning)
      - `plyfile` (only used when saving/loading .ply files)
      - `jaxtyping` / `typeguard` (type-annotation-only helpers if absent)
    """
    repo_str = str(uika_repo_root.resolve())
    added_path = False
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
        added_path = True

    installed_shims: list[str] = []

    def _install_stub(name: str, module: types.ModuleType) -> None:
        if name not in sys.modules:
            sys.modules[name] = module
            installed_shims.append(name)

    try:
        # Avoid torch.compile overhead / inductor cache writes matching configs/infer_uika.yaml (compile: false)
        torch._dynamo.config.disable = True

        # Register lightweight package containers pointing to pinned upstream dirs so importing
        # individual submodules does not execute barrel __init__.py files that pull training-only
        # or pytorch3d/trimesh/timm/lightning imports.
        for pkg_name, rel_parts in (
            ("uika", ("uika",)),
            ("uika.models", ("uika", "models")),
            ("uika.models.rendering", ("uika", "models", "rendering")),
            ("uika.models.uv_modules", ("uika", "models", "uv_modules")),
        ):
            pkg_dir = uika_repo_root.joinpath(*rel_parts)
            pkg_mod = types.ModuleType(pkg_name)
            pkg_mod.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
            pkg_mod.__package__ = pkg_name
            _install_stub(pkg_name, pkg_mod)

        # Shim pytorch3d.transforms if pytorch3d is not installed
        try:
            import pytorch3d.transforms  # noqa: F401
        except ImportError:
            p3d = types.ModuleType("pytorch3d")
            p3d_tf = types.ModuleType("pytorch3d.transforms")
            p3d_tf.matrix_to_quaternion = matrix_to_quaternion_wxyz  # type: ignore[attr-defined]
            p3d.transforms = p3d_tf  # type: ignore[attr-defined]
            _install_stub("pytorch3d", p3d)
            _install_stub("pytorch3d.transforms", p3d_tf)

        # Shim plyfile if absent (only used in GaussianModel.save_ply/load_ply)
        try:
            import plyfile  # noqa: F401
        except ImportError:
            ply_mod = types.ModuleType("plyfile")
            ply_mod.PlyData = object  # type: ignore[attr-defined]
            ply_mod.PlyElement = object  # type: ignore[attr-defined]
            _install_stub("plyfile", ply_mod)

        # Shim jaxtyping / typeguard if absent (annotations only in typing.py)
        try:
            import jaxtyping  # noqa: F401
        except ImportError:
            class _GenericAliasProxy:
                def __getitem__(self, _item):
                    return Any

            jt_mod = types.ModuleType("jaxtyping")
            for name in ("Bool", "Complex", "Float", "Inexact", "Int", "Integer", "Num", "Shaped", "UInt"):
                setattr(jt_mod, name, _GenericAliasProxy())
            _install_stub("jaxtyping", jt_mod)

        try:
            import typeguard  # noqa: F401
        except ImportError:
            tg_mod = types.ModuleType("typeguard")
            tg_mod.typechecked = lambda fn: fn  # type: ignore[attr-defined]
            _install_stub("typeguard", tg_mod)

        # Provide PixelUVWrapper placeholder on uika.models.uv_modules for modeling_fuvt import
        sys.modules["uika.models.uv_modules"].PixelUVWrapper = None  # type: ignore[attr-defined]
        sys.modules["uika.models.uv_modules"].uv_reproject = uv_reproject  # type: ignore[attr-defined]

        yield
    finally:
        if added_path and repo_str in sys.path:
            sys.path.remove(repo_str)


def _get_projection_matrix(
    *,
    znear: float,
    zfar: float,
    fov_x: float,
    fov_y: float,
    K: torch.Tensor,
    h: int,
    w: int,
) -> torch.Tensor:
    """Exact match to ant-research/UIKA uika.models.rendering.camera.getProjectionMatrix."""
    near_fx = znear / float(K[0, 0].item())
    near_fy = znear / float(K[1, 1].item())
    left = -(w - float(K[0, 2].item())) * near_fx
    right = float(K[0, 2].item()) * near_fx
    bottom = (float(K[1, 2].item()) - h) * near_fy
    top = float(K[1, 2].item()) * near_fy

    P = torch.zeros((4, 4), dtype=torch.float32)
    z_sign = 1.0
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


class GaussianRasterizer3DGS:
    """Wrapper around ashawkey/diff-gaussian-rasterization matching UIKA's UVGSRenderer."""

    def __init__(self, *, scaling_modifier: float = 1.0) -> None:
        from diff_gaussian_rasterization import (  # type: ignore[import-not-found]
            GaussianRasterizationSettings,
            GaussianRasterizer,
        )

        self._settings_cls = GaussianRasterizationSettings
        self._rasterizer_cls = GaussianRasterizer
        self.scaling_modifier = float(scaling_modifier)

    def render_view(
        self,
        *,
        gs: CanonicalGaussians,
        c2w: torch.Tensor,
        intrinsic: torch.Tensor,
        height: int,
        width: int,
        background_color: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        device = gs.xyz.device
        c2w_f = c2w.to(device=device, dtype=torch.float32)
        intr_f = intrinsic.to(device=device, dtype=torch.float32)
        bg = background_color.to(device=device, dtype=torch.float32)

        w2c = torch.linalg.inv(c2w_f)
        fov_x = float(2.0 * math.atan2(width, 2.0 * float(intr_f[0, 0].item())))
        fov_y = float(2.0 * math.atan2(height, 2.0 * float(intr_f[1, 1].item())))
        tanfovx = math.tan(fov_x * 0.5)
        tanfovy = math.tan(fov_y * 0.5)

        world_view_transform = w2c.transpose(0, 1).contiguous()
        proj_mat = _get_projection_matrix(
            znear=0.01,
            zfar=100.0,
            fov_x=fov_x,
            fov_y=fov_y,
            K=intr_f.cpu(),
            h=height,
            w=width,
        ).transpose(0, 1).to(device=device, dtype=torch.float32).contiguous()
        full_proj_transform = torch.matmul(world_view_transform, proj_mat).contiguous()
        camera_center = torch.linalg.inv(world_view_transform)[3, :3].contiguous()

        settings = self._settings_cls(
            image_height=int(height),
            image_width=int(width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=bg,
            scale_modifier=self.scaling_modifier,
            viewmatrix=world_view_transform,
            projmatrix=full_proj_transform,
            sh_degree=0,
            campos=camera_center,
            prefiltered=False,
            debug=False,
        )
        rasterizer = self._rasterizer_cls(raster_settings=settings)

        means2d = torch.zeros_like(gs.xyz, dtype=torch.float32, device=device)
        colors_precomp = gs.shs.squeeze(1) if gs.shs.ndim == 3 else gs.shs
        with torch.amp.autocast(device_type=device.type, enabled=False):
            rendered_image, radii, rendered_depth, rendered_alpha = rasterizer(
                means3D=gs.xyz.float().contiguous(),
                means2D=means2d,
                shs=None,
                colors_precomp=colors_precomp.float().contiguous(),
                opacities=gs.opacity.float().contiguous(),
                scales=gs.scaling.float().contiguous(),
                rotations=gs.rotation.float().contiguous(),
                cov3D_precomp=None,
            )

        return {
            "comp_rgb": rendered_image,      # [3, H, W]
            "comp_mask": rendered_alpha,     # [1, H, W]
            "comp_depth": rendered_depth,    # [1, H, W]
            "radii": radii,
        }


class SafeUIKAReconstructionModel(nn.Module):
    """Exact UIKA reconstruction + rendering stack with pickle-free FLAME engine."""

    def __init__(
        self,
        *,
        uika_repo_root: Path,
        flame_buffers: Mapping[str, torch.Tensor],
        faces: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.uv_token_size = UIKA_DEFAULT_UV_TOKEN_SIZE
        self.uv_attr_map_size = UIKA_DEFAULT_UV_MAP_SIZE
        self.encoder_feat_dim = 1024
        self.cano_shape = True

        self.flame_engine = FlameSkinningEngine(
            flame_buffers,
            faces=faces,
            n_shape_params=UIKA_DEFAULT_SHAPE_DIM,
            n_expr_params=UIKA_DEFAULT_EXPR_DIM,
        )

        with _upstream_uika_import_context(uika_repo_root):
            from uika.models.encoders.dino_fusion_wrapper import Dinov3FusionWrapper
            from uika.models.mm_transformer import MMTransformer
            from uika.models.modeling_fuvt import FUVTWrapper
            from uika.models.uvgs_decoder import UVGSDecoder

            self.encoder = Dinov3FusionWrapper(
                model_name="dinov3_vitl16",
                freeze=True,
                pretrained=False,
                encoder_feat_dim=1024,
                dual_fusion=True,
                use_clstoken=False,
            )
            self.uv_wrapper = FUVTWrapper(
                ckpt_path=None,
                load_pretrained=False,
                pretrained_patch_embed=False,
            )
            self.transformer = MMTransformer(
                num_layers=12,
                num_heads=16,
                inner_dim=1024,
                cond_dim=1024,
                cond_dim2=1024,
                gradient_checkpointing=False,
                use_dual_attention=True,
                uv_token_size=UIKA_DEFAULT_UV_TOKEN_SIZE,
            )
            self.gs_decoder = UVGSDecoder(
                uv_valid_mask_flatten=self.flame_engine.valid_mask_flatten,
                uv_token_size=UIKA_DEFAULT_UV_TOKEN_SIZE,
                uv_token_dim=1024,
                uv_attr_map_size=UIKA_DEFAULT_UV_MAP_SIZE,
                inner_dim=256,
                decode_dim=512,
                use_reproj_rgb=True,
                use_rgb=True,
                sh_degree=0,
                xyz_offset_max_step=0.2,
                clip_scaling=0.01,
                mlp_network_config={
                    "n_neurons": 512,
                    "n_hidden_layers": 2,
                    "activation": "silu",
                },
                scale_sphere=False,
                fix_opacity=False,
                fix_rotation=False,
                gs_type="3dgs",
                rot_type="quat",
            )

    def load_verified_safetensors(self, state_dict: Mapping[str, torch.Tensor]) -> dict[str, int]:
        """Strictly load all reconstruction tensors from uika.safetensors (0 missing/unexpected)."""
        remapped: dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            if k.startswith("renderer.flame_model."):
                short = k[len("renderer.flame_model.") :]
                remapped[f"flame_engine.{short}"] = v
            else:
                remapped[k] = v

        model_state = self.state_dict()
        loaded = 0
        missing = sorted(set(model_state.keys()) - set(remapped.keys()))
        unexpected = sorted(set(remapped.keys()) - set(model_state.keys()))
        mismatched: list[str] = []

        for key, value in remapped.items():
            if key not in model_state:
                continue
            if tuple(model_state[key].shape) != tuple(value.shape):
                mismatched.append(
                    f"{key}: ckpt{tuple(value.shape)} != model{tuple(model_state[key].shape)}"
                )
                continue
            model_state[key].copy_(value)
            loaded += 1

        if missing or unexpected or mismatched:
            raise UIKASafetyError(
                f"Strict UIKA state_dict load failed: loaded={loaded}, "
                f"missing={len(missing)} ({missing[:5]}), "
                f"unexpected={len(unexpected)} ({unexpected[:5]}), "
                f"mismatched={len(mismatched)} ({mismatched[:5]})"
            )
        self.eval()
        return {
            "loaded": loaded,
            "missing": 0,
            "unexpected": 0,
            "mismatched": 0,
        }

    @torch.no_grad()
    def reconstruct_canonical_head(
        self,
        image: torch.Tensor,  # [1, V, 3, 512, 512]
        mask: torch.Tensor,   # [1, V, 1, 512, 512]
    ) -> CanonicalGaussians:
        """Run exact UIKA stock reconstruction once to produce the canonical Gaussian head."""
        B, V, C, H, W = image.shape
        if B != 1:
            raise ValueError(f"Expected B=1 for single-character reconstruction, got B={B}")
        device = image.device

        # Step 1: FUVT UV projection (matches ModelUIKA.forward_uv_projection)
        pixel_uv = self.uv_wrapper(image)
        per_view_uv, aggregated_uv = uv_reproject(
            rgb_image=image,
            mask=mask,
            uv_map=pixel_uv,
            per_view_uv_size=int(W),
            aggregated_uv_size=self.uv_attr_map_size,
        )

        # Step 2: Dual DINOv3-L fusion + MMTransformer (matches ModelUIKA.forward_uv_token)
        image_feats = self.encoder(image.view(B * V, C, H, W), True).view(B, -1, self.encoder_feat_dim)
        uv_feats = self.encoder(per_view_uv.view(B * V, C, H, W), False).view(B, -1, self.encoder_feat_dim)
        uv_token_list = self.transformer(cond=image_feats, cond2=uv_feats.to(image_feats.dtype))

        # Step 3: Canonical shaped vertices + UVGSDecoder
        betas = torch.zeros((1, UIKA_DEFAULT_SHAPE_DIM), dtype=torch.float32, device=device)
        v_cano = self.flame_engine.get_cano_verts(betas)
        gs_list = self.gs_decoder(uv_token_list, v_cano, aggregated_uv)
        gs0 = gs_list[0]

        return CanonicalGaussians(
            xyz=gs0.xyz.detach().float().contiguous(),
            opacity=gs0.opacity.detach().float().contiguous(),
            rotation=gs0.rotation.detach().float().contiguous(),
            scaling=gs0.scaling.detach().float().contiguous(),
            shs=gs0.shs.detach().float().contiguous(),
            offset=gs0.offset.detach().float().contiguous(),
            betas=betas[0].detach().float().contiguous(),
        )


@dataclass(frozen=True)
class CachedHeadMetadata:
    """Provenance sidecar written alongside the cached canonical Gaussian head."""

    backend: str
    uika_code_commit: str
    uika_hf_revision: str
    checkpoint_sha256: str
    basis_sha256: str
    character_id: str
    character_revision: str
    source_image_sha256: str
    source_matte_sha256: str
    num_gaussians: int
    uv_attr_map_size: int
    shape_param_dim: int
    expr_param_dim: int


def save_canonical_gaussian_cache(
    cache_safetensors_path: Path,
    cano_gs: CanonicalGaussians,
    metadata: CachedHeadMetadata,
) -> Path:
    """Persist cached canonical Gaussians as pure safetensors + JSON metadata sidecar."""
    cache_safetensors_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save_file(cano_gs.state_dict_tensors(), str(cache_safetensors_path))
    meta_path = cache_safetensors_path.with_suffix(".json")
    meta_dict = {
        "backend": metadata.backend,
        "uika_code_commit": metadata.uika_code_commit,
        "uika_hf_revision": metadata.uika_hf_revision,
        "checkpoint_sha256": metadata.checkpoint_sha256,
        "basis_sha256": metadata.basis_sha256,
        "character_id": metadata.character_id,
        "character_revision": metadata.character_revision,
        "source_image_sha256": metadata.source_image_sha256,
        "source_matte_sha256": metadata.source_matte_sha256,
        "num_gaussians": metadata.num_gaussians,
        "uv_attr_map_size": metadata.uv_attr_map_size,
        "shape_param_dim": metadata.shape_param_dim,
        "expr_param_dim": metadata.expr_param_dim,
    }
    meta_path.write_text(json.dumps(meta_dict, indent=2) + "\n", encoding="utf-8")
    return meta_path


def load_canonical_gaussian_cache(
    cache_safetensors_path: Path,
    *,
    expected_character_revision: str | None = None,
    expected_basis_sha256: str | None = None,
    expected_checkpoint_sha256: str | None = None,
) -> tuple[CanonicalGaussians, CachedHeadMetadata]:
    """Load cached canonical Gaussians and strictly verify character/basis/checkpoint hashes."""
    meta_path = cache_safetensors_path.with_suffix(".json")
    if not cache_safetensors_path.is_file() or not meta_path.is_file():
        raise UIKASafetyError(
            f"Incomplete canonical Gaussian cache: {cache_safetensors_path} / {meta_path}"
        )
    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta = CachedHeadMetadata(**raw_meta)

    if expected_character_revision is not None and meta.character_revision != expected_character_revision:
        raise UIKASafetyError(
            f"Cache character_revision mismatch: {meta.character_revision!r} != {expected_character_revision!r}"
        )
    if expected_basis_sha256 is not None and meta.basis_sha256 != expected_basis_sha256:
        raise UIKASafetyError(
            f"Cache basis_sha256 mismatch: {meta.basis_sha256} != {expected_basis_sha256}"
        )
    if expected_checkpoint_sha256 is not None and meta.checkpoint_sha256 != expected_checkpoint_sha256:
        raise UIKASafetyError(
            f"Cache checkpoint_sha256 mismatch: {meta.checkpoint_sha256} != {expected_checkpoint_sha256}"
        )

    tensors = safetensors_load_file(str(cache_safetensors_path), device="cpu")
    cano_gs = CanonicalGaussians.from_tensors(tensors)
    if cano_gs.xyz.shape[0] != meta.num_gaussians:
        raise UIKASafetyError(
            f"Cache Gaussian count mismatch: tensor={cano_gs.xyz.shape[0]} != meta={meta.num_gaussians}"
        )
    return cano_gs, meta


class CachedUIKARenderer:
    """Lightweight live renderer holding ONLY FLAME skinning buffers + cached canonical Gaussians.

    Excludes DINOv3-L encoder, FUVT UV predictor, MMTransformer, and UVGSDecoder.
    """

    def __init__(
        self,
        *,
        flame_engine: FlameSkinningEngine,
        cano_gs: CanonicalGaussians,
        rasterizer: GaussianRasterizer3DGS | None = None,
        device: torch.device | str = "cuda",
    ) -> None:
        self.device = torch.device(device)
        self.flame_engine = flame_engine.to(self.device).eval()
        self.cano_gs = cano_gs.to(self.device)
        self.rasterizer = rasterizer if rasterizer is not None else GaussianRasterizer3DGS()

    @torch.no_grad()
    def render_sequence(
        self,
        *,
        flame_data: Mapping[str, torch.Tensor],
        c2ws: torch.Tensor,
        intrinsics: torch.Tensor,
        height: int = 512,
        width: int = 512,
        background_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
        pose_mode: PoseMode = "covariance_corrected_pose",
    ) -> dict[str, Any]:
        """Animate cached Gaussians and rasterize views under the requested pose mode."""
        posed_list, eff_c2ws, G_head = self.flame_engine.prepare_posed_gaussians_and_cameras(
            cano_gs=self.cano_gs,
            flame_data=flame_data,
            c2ws=c2ws,
            pose_mode=pose_mode,
        )
        bg = torch.tensor(background_color, dtype=torch.float32, device=self.device)
        intrs_dev = intrinsics.to(device=self.device, dtype=torch.float32)

        rgbs: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        depths: list[torch.Tensor] = []
        frame_times_ms: list[float] = []

        for idx, gs_frame in enumerate(posed_list):
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            out = self.rasterizer.render_view(
                gs=gs_frame,
                c2w=eff_c2ws[idx],
                intrinsic=intrs_dev[idx],
                height=height,
                width=width,
                background_color=bg,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            frame_times_ms.append((time.perf_counter() - t0) * 1000.0)
            rgbs.append(out["comp_rgb"].detach().cpu())
            masks.append(out["comp_mask"].detach().cpu())
            depths.append(out["comp_depth"].detach().cpu())

        return {
            "comp_rgb": torch.stack(rgbs, dim=0),      # [V, 3, H, W]
            "comp_mask": torch.stack(masks, dim=0),    # [V, 1, H, W]
            "comp_depth": torch.stack(depths, dim=0),  # [V, 1, H, W]
            "effective_c2ws": eff_c2ws.detach().cpu(),
            "G_head": G_head.detach().cpu(),
            "frame_times_ms": frame_times_ms,
        }


def load_verified_flame_engine_from_checkpoint(
    checkpoint_path: Path,
    *,
    flame_obj_path: Path | None = None,
    verify_hash: bool = True,
) -> tuple[FlameSkinningEngine, FlameBasisAuditReport, dict[str, Any]]:
    """Extract and validate ONLY the embedded FLAME 2023 buffers from uika.safetensors."""
    ckpt_report: dict[str, Any]
    if verify_hash:
        ckpt_report = verify_uika_checkpoint(
            checkpoint_path,
            expected_sha256=UIKA_CHECKPOINT_SHA256,
            expected_size_bytes=UIKA_CHECKPOINT_SIZE_BYTES,
        )
    else:
        ckpt_report = {"path": str(checkpoint_path), "hash_verified": False}

    faces = None
    if flame_obj_path is not None and flame_obj_path.is_file():
        faces, _, _ = load_obj_faces(flame_obj_path)

    # Use safe_open so we only read the 18 FLAME tensors (~450 MB) without loading the full 4.86 GB!
    from safetensors import safe_open

    flame_buffers: dict[str, torch.Tensor] = {}
    with safe_open(str(checkpoint_path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if key.startswith("renderer.flame_model."):
                flame_buffers[key] = handle.get_tensor(key)

    audit = validate_flame_basis_tensors(flame_buffers, faces=faces)
    engine = FlameSkinningEngine(
        flame_buffers,
        faces=faces,
        n_shape_params=UIKA_DEFAULT_SHAPE_DIM,
        n_expr_params=UIKA_DEFAULT_EXPR_DIM,
    )
    return engine, audit, ckpt_report


def unload_cuda_module(module: nn.Module | None) -> None:
    """Release a GPU module and reclaim CUDA allocator memory for isolated live measurement."""
    if module is not None:
        module.to("cpu")
        del module
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def compute_parity_metrics(
    stock_rgb: torch.Tensor,
    stock_mask: torch.Tensor,
    cached_rgb: torch.Tensor,
    cached_mask: torch.Tensor,
) -> dict[str, float]:
    """Compare Stock UIKA vs Cached UIKA rendered float32 RGB/alpha and uint8 quantized images."""
    s_rgb = stock_rgb.detach().cpu().float()
    c_rgb = cached_rgb.detach().cpu().float()
    s_msk = stock_mask.detach().cpu().float()
    c_msk = cached_mask.detach().cpu().float()

    rgb_diff = (s_rgb - c_rgb).abs()
    msk_diff = (s_msk - c_msk).abs()
    mse = float(((s_rgb - c_rgb) ** 2).mean().item())
    psnr = float("inf") if mse == 0.0 else float(10.0 * math.log10(1.0 / mse))

    s_u8 = (s_rgb.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    c_u8 = (c_rgb.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    u8_max = int((s_u8.int() - c_u8.int()).abs().max().item())
    u8_exact_rate = float((s_u8 == c_u8).float().mean().item())

    return {
        "rgb_max_abs_diff": float(rgb_diff.max().item()),
        "rgb_mean_abs_diff": float(rgb_diff.mean().item()),
        "mask_max_abs_diff": float(msk_diff.max().item()),
        "mask_mean_abs_diff": float(msk_diff.mean().item()),
        "rgb_psnr_db": psnr,
        "uint8_max_abs_diff": float(u8_max),
        "uint8_exact_pixel_match_rate": u8_exact_rate,
    }


def make_runtime_provenance_record(
    *,
    checkpoint_sha256: str,
    basis_audit: FlameBasisAuditReport,
    diff_gs_commit: str | None = None,
) -> dict[str, Any]:
    return {
        "uika_code_commit": UIKA_CODE_COMMIT,
        "uika_hf_revision": UIKA_HF_REVISION,
        "uika_checkpoint_sha256": checkpoint_sha256,
        "diff_gaussian_rasterization_commit": diff_gs_commit,
        "flame_basis_sha256": basis_audit.basis_sha256,
        "flame_basis_source": "embedded_in_uika_safetensors_no_pickle_executed",
        "flame_license_note": (
            "uika.safetensors embeds 18 persistent renderer.flame_model.* FLAME 2023 "
            "buffers; Max Planck FLAME 2023 non-commercial research terms apply separately "
            "from UIKA MIT code/checkpoint license."
        ),
    }
