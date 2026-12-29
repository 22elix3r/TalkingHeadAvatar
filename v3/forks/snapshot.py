"""In-memory reproducible branch-point snapshots and strict state/reset verification.

No pickle, torch.save, torch.load, or untrusted serialization is used anywhere in this module.
All tensor snapshots are held strictly as contiguous CPU clones in process memory and verified
by SHA-256 digests before and after every branch restore.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from .constants import (
    FRESH,
    HISTORY_PREFIX_16K,
    STEP,
    TICK,
    sha256_array,
    sha256_tensor,
)


def _hash_timesteps(timesteps: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"timesteps:{len(timesteps)}:".encode("ascii"))
    for item in timesteps:
        hasher.update(sha256_tensor(item).encode("ascii"))
    return hasher.hexdigest()


def _normalize_device(pipe: Any) -> torch.device:
    dev = getattr(pipe, "device", "cpu")
    return torch.device(dev)


def _generator_device(pipe: Any) -> torch.device:
    gen = getattr(pipe, "generator", None)
    if isinstance(gen, torch.Generator):
        return torch.device(gen.device)
    return _normalize_device(pipe)


def _capture_cuda_rng(device: torch.device) -> torch.Tensor | None:
    if device.type != "cuda":
        return None
    idx = 0 if device.index is None else int(device.index)
    return torch.cuda.get_rng_state(idx).detach().cpu().clone()


def _restore_cuda_rng(device: torch.device, state: torch.Tensor | None) -> None:
    if device.type != "cuda" or state is None:
        return
    idx = 0 if device.index is None else int(device.index)
    torch.cuda.set_rng_state(state.clone(), idx)


@dataclass(frozen=True)
class SnapshotHashes:
    """Cryptographic digests covering every state component of a saved branch point."""

    latent_motion_frames_sha256: str
    ref_img_latent_sha256: str
    original_color_reference_sha256: str
    timesteps_sha256: str
    generator_state_sha256: str
    torch_cpu_rng_state_sha256: str
    torch_cuda_rng_state_sha256: str | None
    audio_history_16k_sha256: str
    prefix_pcm_48k_sha256: str
    prefix_audio_16k_sha256: str
    prefix_frames_rgb_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BranchSnapshot:
    """Complete in-memory branch point for FlashHead Pro (zero untrusted serialization)."""

    base_seed: int
    branch_group: int
    branch_frame: int
    branch_sample_48k: int
    branch_sample_16k: int
    person_name: str
    frame_num: int
    motion_frames_num: int
    color_correction_strength: float
    target_h: int
    target_w: int
    lat_h: int
    lat_w: int
    device: str
    param_dtype: str
    latent_motion_frames_cpu: torch.Tensor
    ref_img_latent_cpu: torch.Tensor
    original_color_reference_cpu: torch.Tensor
    timesteps_cpu: tuple[torch.Tensor, ...]
    generator_state_cpu: torch.Tensor
    generator_device: str
    torch_cpu_rng_state: torch.Tensor
    torch_cuda_rng_state: torch.Tensor | None
    audio_history_16k: np.ndarray
    prefix_pcm_48k: np.ndarray
    prefix_audio_16k: np.ndarray
    prefix_frames_rgb: np.ndarray
    prefix_chunk_records: tuple[dict[str, Any], ...]
    hashes: SnapshotHashes
    capture_checks: dict[str, Any]


@dataclass(frozen=True)
class StateCheckReport:
    """Structured state/reset verification report recorded on every branch restore."""

    noise_mode: str
    effective_noise_seed: int | None
    config_matched: bool
    eval_modes_verified: dict[str, bool]
    vae_cache_clean: bool
    vae_cache_details: dict[str, Any]
    immutable_conditioning_unchanged: bool
    latent_motion_frames_restored_exact: bool
    generator_state_verified: bool
    snapshot_integrity_verified: bool
    restored_latent_motion_frames_sha256: str
    restored_generator_state_sha256: str
    snapshot_generator_state_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_pipeline_eval_and_caches(
    pipe: Any,
    *,
    clear_vae_cache: bool = True,
) -> tuple[dict[str, bool], bool, dict[str, Any]]:
    """Verify neural components are in eval mode and WanVAE temporal caches are clean."""
    eval_modes: dict[str, bool] = {}
    for attr in ("model", "audio_encoder"):
        module = getattr(pipe, attr, None)
        if module is not None and hasattr(module, "training"):
            is_eval = not bool(module.training)
            eval_modes[attr] = is_eval
            if not is_eval:
                raise RuntimeError(
                    f"Pipeline component {attr!r} is in training mode; eval mode is required."
                )

    vae = getattr(pipe, "vae", None)
    vae_model = getattr(vae, "model", None) if vae is not None else None
    if vae_model is not None and hasattr(vae_model, "training"):
        is_eval = not bool(vae_model.training)
        eval_modes["vae.model"] = is_eval
        if not is_eval:
            raise RuntimeError(
                "Pipeline component 'vae.model' is in training mode; eval mode is required."
            )

    vae_details: dict[str, Any] = {"has_vae_model": vae_model is not None}
    vae_clean = True
    if vae_model is not None:
        had_dirty_dec = False
        had_dirty_enc = False
        feat_map = getattr(vae_model, "_feat_map", None)
        enc_feat_map = getattr(vae_model, "_enc_feat_map", None)
        if feat_map is not None:
            had_dirty_dec = any(item is not None for item in feat_map)
        if enc_feat_map is not None:
            had_dirty_enc = any(item is not None for item in enc_feat_map)
        vae_details["had_dirty_decoder_cache_before_clear"] = had_dirty_dec
        vae_details["had_dirty_encoder_cache_before_clear"] = had_dirty_enc

        if clear_vae_cache and hasattr(vae_model, "clear_cache"):
            vae_model.clear_cache()
            vae_details["clear_cache_called"] = True
        else:
            vae_details["clear_cache_called"] = False

        feat_after = getattr(vae_model, "_feat_map", None)
        enc_after = getattr(vae_model, "_enc_feat_map", None)
        conv_idx = getattr(vae_model, "_conv_idx", None)
        enc_conv_idx = getattr(vae_model, "_enc_conv_idx", None)

        dec_clean = feat_after is None or all(item is None for item in feat_after)
        enc_clean = enc_after is None or all(item is None for item in enc_after)
        dec_idx_clean = conv_idx is None or list(conv_idx) == [0]
        enc_idx_clean = enc_conv_idx is None or list(enc_conv_idx) == [0]
        vae_clean = dec_clean and enc_clean and dec_idx_clean and enc_idx_clean
        vae_details.update(
            {
                "decoder_cache_clean": dec_clean,
                "encoder_cache_clean": enc_clean,
                "decoder_idx_reset": dec_idx_clean,
                "encoder_idx_reset": enc_idx_clean,
            }
        )
        if not vae_clean:
            raise RuntimeError(f"WanVAE temporal caches not clean after reset: {vae_details}")

    return eval_modes, vae_clean, vae_details


def _validate_snapshot_integrity(snapshot: BranchSnapshot) -> bool:
    checks = (
        sha256_tensor(snapshot.latent_motion_frames_cpu)
        == snapshot.hashes.latent_motion_frames_sha256,
        sha256_tensor(snapshot.ref_img_latent_cpu) == snapshot.hashes.ref_img_latent_sha256,
        sha256_tensor(snapshot.original_color_reference_cpu)
        == snapshot.hashes.original_color_reference_sha256,
        _hash_timesteps(snapshot.timesteps_cpu) == snapshot.hashes.timesteps_sha256,
        sha256_tensor(snapshot.generator_state_cpu) == snapshot.hashes.generator_state_sha256,
        sha256_array(snapshot.audio_history_16k) == snapshot.hashes.audio_history_16k_sha256,
        sha256_array(snapshot.prefix_pcm_48k) == snapshot.hashes.prefix_pcm_48k_sha256,
        sha256_array(snapshot.prefix_audio_16k) == snapshot.hashes.prefix_audio_16k_sha256,
        sha256_array(snapshot.prefix_frames_rgb) == snapshot.hashes.prefix_frames_rgb_sha256,
    )
    if not all(checks):
        raise RuntimeError("In-memory BranchSnapshot failed cryptographic integrity check")
    return True


def capture_branch_snapshot(
    pipe: Any,
    *,
    base_seed: int,
    branch_group: int,
    prefix_pcm_48k: np.ndarray,
    prefix_audio_16k: np.ndarray,
    audio_history_16k: np.ndarray,
    prefix_frames_rgb: np.ndarray,
    prefix_chunk_records: tuple[dict[str, Any], ...] = (),
) -> BranchSnapshot:
    """Capture a complete, immutable in-memory FlashHead Pro branch point."""
    if branch_group < 0:
        raise ValueError(f"branch_group must be >= 0, got {branch_group}")
    branch_frame = branch_group * FRESH
    branch_sample_48k = branch_frame * TICK
    branch_sample_16k = branch_group * STEP

    if len(prefix_pcm_48k) != branch_sample_48k:
        raise ValueError(
            f"prefix_pcm_48k length {len(prefix_pcm_48k)} != {branch_sample_48k}"
        )
    if len(prefix_audio_16k) != branch_sample_16k:
        raise ValueError(
            f"prefix_audio_16k length {len(prefix_audio_16k)} != {branch_sample_16k}"
        )
    if len(audio_history_16k) != HISTORY_PREFIX_16K:
        raise ValueError(
            f"audio_history_16k length {len(audio_history_16k)} != {HISTORY_PREFIX_16K}"
        )
    if prefix_frames_rgb.shape[0] != branch_frame:
        raise ValueError(
            f"prefix_frames_rgb count {prefix_frames_rgb.shape[0]} != {branch_frame}"
        )

    for required in (
        "latent_motion_frames",
        "ref_img_latent",
        "original_color_reference",
        "timesteps",
        "generator",
        "person_name",
        "frame_num",
        "motion_frames_num",
        "color_correction_strength",
        "target_h",
        "target_w",
        "lat_h",
        "lat_w",
    ):
        if not hasattr(pipe, required):
            raise AttributeError(f"Pipeline missing required state attribute {required!r}")

    eval_modes, vae_clean, vae_details = check_pipeline_eval_and_caches(
        pipe, clear_vae_cache=True
    )

    device = _normalize_device(pipe)
    gen_device = _generator_device(pipe)

    latent_cpu = pipe.latent_motion_frames.detach().contiguous().cpu().clone()
    ref_latent_cpu = pipe.ref_img_latent.detach().contiguous().cpu().clone()
    color_ref_cpu = pipe.original_color_reference.detach().contiguous().cpu().clone()
    timesteps_cpu = tuple(t.detach().contiguous().cpu().clone() for t in pipe.timesteps)
    gen_state_cpu = pipe.generator.get_state().detach().contiguous().cpu().clone()
    cpu_rng = torch.get_rng_state().detach().contiguous().cpu().clone()
    cuda_rng = _capture_cuda_rng(device)

    ro_history = np.ascontiguousarray(audio_history_16k, dtype=np.float32).copy()
    ro_history.setflags(write=False)
    ro_pcm = np.ascontiguousarray(prefix_pcm_48k, dtype=np.float32).copy()
    ro_pcm.setflags(write=False)
    ro_prefix_16k = np.ascontiguousarray(prefix_audio_16k, dtype=np.float32).copy()
    ro_prefix_16k.setflags(write=False)
    ro_frames = np.ascontiguousarray(prefix_frames_rgb, dtype=np.uint8).copy()
    ro_frames.setflags(write=False)

    hashes = SnapshotHashes(
        latent_motion_frames_sha256=sha256_tensor(latent_cpu),
        ref_img_latent_sha256=sha256_tensor(ref_latent_cpu),
        original_color_reference_sha256=sha256_tensor(color_ref_cpu),
        timesteps_sha256=_hash_timesteps(timesteps_cpu),
        generator_state_sha256=sha256_tensor(gen_state_cpu),
        torch_cpu_rng_state_sha256=sha256_tensor(cpu_rng),
        torch_cuda_rng_state_sha256=sha256_tensor(cuda_rng) if cuda_rng is not None else None,
        audio_history_16k_sha256=sha256_array(ro_history),
        prefix_pcm_48k_sha256=sha256_array(ro_pcm),
        prefix_audio_16k_sha256=sha256_array(ro_prefix_16k),
        prefix_frames_rgb_sha256=sha256_array(ro_frames),
    )

    return BranchSnapshot(
        base_seed=int(base_seed),
        branch_group=int(branch_group),
        branch_frame=branch_frame,
        branch_sample_48k=branch_sample_48k,
        branch_sample_16k=branch_sample_16k,
        person_name=str(pipe.person_name),
        frame_num=int(pipe.frame_num),
        motion_frames_num=int(pipe.motion_frames_num),
        color_correction_strength=float(pipe.color_correction_strength),
        target_h=int(pipe.target_h),
        target_w=int(pipe.target_w),
        lat_h=int(pipe.lat_h),
        lat_w=int(pipe.lat_w),
        device=str(device),
        param_dtype=str(getattr(pipe, "param_dtype", latent_cpu.dtype)),
        latent_motion_frames_cpu=latent_cpu,
        ref_img_latent_cpu=ref_latent_cpu,
        original_color_reference_cpu=color_ref_cpu,
        timesteps_cpu=timesteps_cpu,
        generator_state_cpu=gen_state_cpu,
        generator_device=str(gen_device),
        torch_cpu_rng_state=cpu_rng,
        torch_cuda_rng_state=cuda_rng,
        audio_history_16k=ro_history,
        prefix_pcm_48k=ro_pcm,
        prefix_audio_16k=ro_prefix_16k,
        prefix_frames_rgb=ro_frames,
        prefix_chunk_records=tuple(dict(rec) for rec in prefix_chunk_records),
        hashes=hashes,
        capture_checks={
            "eval_modes": eval_modes,
            "vae_cache_clean": vae_clean,
            "vae_cache_details": vae_details,
            "latent_motion_frames_shape": list(latent_cpu.shape),
            "latent_motion_frames_dtype": str(latent_cpu.dtype),
            "generator_state_bytes": int(gen_state_cpu.numel()),
            "serialization": "in_memory_only_no_pickle",
        },
    )


def restore_branch_snapshot(
    pipe: Any,
    snapshot: BranchSnapshot,
    *,
    noise_seed: int | None = None,
) -> StateCheckReport:
    """Restore saved branch state into pipe and verify hashes, eval mode, VAE caches, and RNG."""
    snapshot_ok = _validate_snapshot_integrity(snapshot)

    # 1. Verify immutable pipeline geometry/config matches snapshot.
    config_pairs = (
        ("person_name", str(pipe.person_name), snapshot.person_name),
        ("frame_num", int(pipe.frame_num), snapshot.frame_num),
        ("motion_frames_num", int(pipe.motion_frames_num), snapshot.motion_frames_num),
        ("target_h", int(pipe.target_h), snapshot.target_h),
        ("target_w", int(pipe.target_w), snapshot.target_w),
        ("lat_h", int(pipe.lat_h), snapshot.lat_h),
        ("lat_w", int(pipe.lat_w), snapshot.lat_w),
    )
    for name, got, expected in config_pairs:
        if got != expected:
            raise RuntimeError(
                f"Pipeline config drift on {name}: expected {expected!r}, got {got!r}"
            )
    if not np.isclose(float(pipe.color_correction_strength), snapshot.color_correction_strength):
        raise RuntimeError(
            f"Pipeline color_correction_strength drifted: {pipe.color_correction_strength} != "
            f"{snapshot.color_correction_strength}"
        )

    # 2. Verify immutable conditioning tensors did not mutate in place across branches.
    ref_hash = sha256_tensor(pipe.ref_img_latent)
    color_hash = sha256_tensor(pipe.original_color_reference)
    ts_hash = _hash_timesteps(pipe.timesteps)
    if ref_hash != snapshot.hashes.ref_img_latent_sha256:
        raise RuntimeError("ref_img_latent mutated between branches")
    if color_hash != snapshot.hashes.original_color_reference_sha256:
        raise RuntimeError("original_color_reference mutated between branches")
    if ts_hash != snapshot.hashes.timesteps_sha256:
        raise RuntimeError("timesteps mutated between branches")

    # 3. Verify eval mode and clean/reset VAE caches.
    eval_modes, vae_clean, vae_details = check_pipeline_eval_and_caches(
        pipe, clear_vae_cache=True
    )

    # 4. Restore motion latents on exact device & dtype and hash-verify.
    target_device = _normalize_device(pipe)
    target_dtype = getattr(pipe, "param_dtype", snapshot.latent_motion_frames_cpu.dtype)
    pipe.latent_motion_frames = (
        snapshot.latent_motion_frames_cpu.to(device=target_device, dtype=target_dtype)
        .contiguous()
        .clone()
    )
    restored_latent_hash = sha256_tensor(pipe.latent_motion_frames)
    if restored_latent_hash != snapshot.hashes.latent_motion_frames_sha256:
        raise RuntimeError("Restored latent_motion_frames hash mismatch")

    # 5. Restore global RNG state, then restore or reseed pipe.generator.
    torch.set_rng_state(snapshot.torch_cpu_rng_state.clone())
    _restore_cuda_rng(target_device, snapshot.torch_cuda_rng_state)

    gen_device = _generator_device(pipe)
    fresh_gen = torch.Generator(device=gen_device)
    if noise_seed is None:
        fresh_gen.set_state(snapshot.generator_state_cpu.clone())
        pipe.generator = fresh_gen
        restored_gen_hash = sha256_tensor(pipe.generator.get_state())
        if restored_gen_hash != snapshot.hashes.generator_state_sha256:
            raise RuntimeError("Restored matched torch.Generator state hash mismatch")
        noise_mode = "matched"
        effective_seed: int | None = None
    else:
        fresh_gen.manual_seed(int(noise_seed))
        pipe.generator = fresh_gen
        restored_gen_hash = sha256_tensor(pipe.generator.get_state())
        if restored_gen_hash == snapshot.hashes.generator_state_sha256:
            raise RuntimeError(
                f"Alternate noise_seed={noise_seed} produced identical generator state to snapshot"
            )
        noise_mode = "alt_noise"
        effective_seed = int(noise_seed)

    return StateCheckReport(
        noise_mode=noise_mode,
        effective_noise_seed=effective_seed,
        config_matched=True,
        eval_modes_verified=eval_modes,
        vae_cache_clean=vae_clean,
        vae_cache_details=vae_details,
        immutable_conditioning_unchanged=True,
        latent_motion_frames_restored_exact=True,
        generator_state_verified=True,
        snapshot_integrity_verified=snapshot_ok,
        restored_latent_motion_frames_sha256=restored_latent_hash,
        restored_generator_state_sha256=restored_gen_hash,
        snapshot_generator_state_sha256=snapshot.hashes.generator_state_sha256,
    )


def inspect_post_run_state(pipe: Any, snapshot: BranchSnapshot) -> dict[str, Any]:
    """Verify immutable conditioning stayed intact while mutable state advanced cleanly."""
    eval_modes, vae_clean, vae_details = check_pipeline_eval_and_caches(
        pipe, clear_vae_cache=False
    )
    ref_ok = sha256_tensor(pipe.ref_img_latent) == snapshot.hashes.ref_img_latent_sha256
    color_ok = (
        sha256_tensor(pipe.original_color_reference)
        == snapshot.hashes.original_color_reference_sha256
    )
    ts_ok = _hash_timesteps(pipe.timesteps) == snapshot.hashes.timesteps_sha256
    if not (ref_ok and color_ok and ts_ok):
        raise RuntimeError("Immutable conditioning tensors changed during branch generation")

    final_latent_hash = sha256_tensor(pipe.latent_motion_frames)
    final_gen_hash = sha256_tensor(pipe.generator.get_state())
    return {
        "eval_modes_verified": eval_modes,
        "vae_cache_clean_after_generate": vae_clean,
        "vae_cache_details": vae_details,
        "immutable_conditioning_unchanged": True,
        "final_latent_motion_frames_sha256": final_latent_hash,
        "final_generator_state_sha256": final_gen_hash,
        "generator_advanced_from_snapshot": (
            final_gen_hash != snapshot.hashes.generator_state_sha256
        ),
        "latent_motion_frames_changed_from_snapshot": (
            final_latent_hash != snapshot.hashes.latent_motion_frames_sha256
        ),
    }
