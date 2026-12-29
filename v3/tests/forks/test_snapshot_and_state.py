"""CPU unit tests for in-memory branch-point snapshots, RNG/latent restore, and state/reset checks."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from v3.forks.constants import FRESH, HISTORY_PREFIX_16K, OVERLAP, STEP, TICK, WINDOW
from v3.forks.snapshot import (
    capture_branch_snapshot,
    inspect_post_run_state,
    restore_branch_snapshot,
)


class _DummyModule:
    def __init__(self, training: bool = False) -> None:
        self.training = training


class _DummyWanVAEModel(_DummyModule):
    def __init__(self) -> None:
        super().__init__(training=False)
        self._feat_map: list[object] = [None, None]
        self._enc_feat_map: list[object] = [None, None]
        self._conv_idx: list[int] = [0]
        self._enc_conv_idx: list[int] = [0]

    def clear_cache(self) -> None:
        self._feat_map = [None, None]
        self._enc_feat_map = [None, None]
        self._conv_idx = [0]
        self._enc_conv_idx = [0]


class _DummyVAE:
    def __init__(self) -> None:
        self.model = _DummyWanVAEModel()


class _MinimalPipe:
    def __init__(self, seed: int = 77) -> None:
        self.device = "cpu"
        self.param_dtype = torch.bfloat16
        self.person_name = "master-720"
        self.frame_num = WINDOW
        self.motion_frames_num = OVERLAP
        self.color_correction_strength = 1.0
        self.target_h = 32
        self.target_w = 32
        self.lat_h = 4
        self.lat_w = 4
        self.model = _DummyModule(training=False)
        self.audio_encoder = _DummyModule(training=False)
        self.vae = _DummyVAE()

        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.timesteps = [torch.tensor([float(t)]) for t in (1000.0, 750.0, 500.0, 250.0, 0.0)]
        self.ref_img_latent = torch.randn(16, 9, 4, 4, generator=self.generator).to(torch.bfloat16)
        self.original_color_reference = torch.randn(
            1, 3, 1, 32, 32, generator=self.generator
        ).to(torch.bfloat16)
        self.latent_motion_frames = torch.randn(16, 2, 4, 4, generator=self.generator).to(
            torch.bfloat16
        )


def _capture(pipe: _MinimalPipe, branch_group: int = 2):
    branch_frame = branch_group * FRESH
    return capture_branch_snapshot(
        pipe,
        base_seed=77,
        branch_group=branch_group,
        prefix_pcm_48k=np.zeros(branch_frame * TICK, dtype=np.float32),
        prefix_audio_16k=np.zeros(branch_group * STEP, dtype=np.float32),
        audio_history_16k=np.zeros(HISTORY_PREFIX_16K, dtype=np.float32),
        prefix_frames_rgb=np.zeros((branch_frame, 32, 32, 3), dtype=np.uint8),
    )


def test_snapshot_capture_and_restore_matched_and_alt_noise():
    pipe = _MinimalPipe(seed=77)
    snap = _capture(pipe, branch_group=2)
    assert snap.capture_checks["serialization"] == "in_memory_only_no_pickle"
    assert snap.latent_motion_frames_cpu.dtype == torch.bfloat16

    # Snapshot arrays must be immutable (read-only).
    with pytest.raises(ValueError):
        snap.audio_history_16k[0] = 1.0
    with pytest.raises(ValueError):
        snap.prefix_frames_rgb[0, 0, 0, 0] = 9

    # Simulate branch 1 advancing mutable state.
    draw_a = torch.randn(8, generator=pipe.generator)
    pipe.latent_motion_frames = pipe.latent_motion_frames + 1.0

    # Restore matched noise -> identical RNG draw and exact bfloat16 latent restoration.
    rep_matched = restore_branch_snapshot(pipe, snap, noise_seed=None)
    assert rep_matched.noise_mode == "matched"
    assert rep_matched.latent_motion_frames_restored_exact is True
    assert rep_matched.generator_state_verified is True
    assert rep_matched.immutable_conditioning_unchanged is True
    assert rep_matched.restored_generator_state_sha256 == snap.hashes.generator_state_sha256
    assert torch.equal(pipe.latent_motion_frames, snap.latent_motion_frames_cpu)
    draw_b = torch.randn(8, generator=pipe.generator)
    assert torch.equal(draw_a, draw_b)

    # Post-run state inspection confirms generator advanced while immutable tensors stayed fixed.
    pipe.latent_motion_frames = pipe.latent_motion_frames + 0.5
    post = inspect_post_run_state(pipe, snap)
    assert post["immutable_conditioning_unchanged"] is True
    assert post["generator_advanced_from_snapshot"] is True
    assert post["latent_motion_frames_changed_from_snapshot"] is True

    # Restore alternate noise -> distinct RNG draw, identical motion latents!
    rep_alt = restore_branch_snapshot(pipe, snap, noise_seed=1077)
    assert rep_alt.noise_mode == "alt_noise"
    assert rep_alt.effective_noise_seed == 1077
    assert rep_alt.restored_generator_state_sha256 != snap.hashes.generator_state_sha256
    assert torch.equal(pipe.latent_motion_frames, snap.latent_motion_frames_cpu)
    draw_alt = torch.randn(8, generator=pipe.generator)
    assert not torch.equal(draw_a, draw_alt)


def test_state_checks_catch_dirty_vae_cache_training_mode_and_conditioning_drift():
    pipe = _MinimalPipe(seed=77)
    snap = _capture(pipe, branch_group=1)

    # 1. Dirty VAE caches are detected, cleared, and reported cleanly.
    pipe.vae.model._feat_map[0] = torch.ones(1)
    pipe.vae.model._enc_feat_map[1] = torch.ones(1)
    pipe.vae.model._conv_idx = [3]
    rep = restore_branch_snapshot(pipe, snap, noise_seed=None)
    assert rep.vae_cache_clean is True
    assert rep.vae_cache_details["had_dirty_decoder_cache_before_clear"] is True
    assert rep.vae_cache_details["had_dirty_encoder_cache_before_clear"] is True
    assert rep.vae_cache_details["decoder_cache_clean"] is True
    assert rep.vae_cache_details["encoder_cache_clean"] is True
    assert pipe.vae.model._conv_idx == [0]

    # 2. Training mode on any neural component is fatal.
    pipe.audio_encoder.training = True
    with pytest.raises(RuntimeError, match="training mode"):
        restore_branch_snapshot(pipe, snap, noise_seed=None)
    pipe.audio_encoder.training = False

    pipe.model.training = True
    with pytest.raises(RuntimeError, match="training mode"):
        restore_branch_snapshot(pipe, snap, noise_seed=None)
    pipe.model.training = False

    pipe.vae.model.training = True
    with pytest.raises(RuntimeError, match="training mode"):
        restore_branch_snapshot(pipe, snap, noise_seed=None)
    pipe.vae.model.training = False

    # 3. Mutated immutable conditioning tensors are fatally caught.
    orig_ref = pipe.ref_img_latent.clone()
    pipe.ref_img_latent = pipe.ref_img_latent + 1.0
    with pytest.raises(RuntimeError, match="ref_img_latent mutated"):
        restore_branch_snapshot(pipe, snap, noise_seed=None)
    pipe.ref_img_latent = orig_ref

    orig_color = pipe.original_color_reference.clone()
    pipe.original_color_reference = pipe.original_color_reference * 0.5
    with pytest.raises(RuntimeError, match="original_color_reference mutated"):
        restore_branch_snapshot(pipe, snap, noise_seed=None)
    pipe.original_color_reference = orig_color

    orig_ts = [t.clone() for t in pipe.timesteps]
    pipe.timesteps[0] = pipe.timesteps[0] + 1.0
    with pytest.raises(RuntimeError, match="timesteps mutated"):
        restore_branch_snapshot(pipe, snap, noise_seed=None)
    pipe.timesteps = orig_ts


def test_no_untrusted_serialization_in_forks_package():
    """Static AST check: v3/forks must never import or call pickle/dill/marshal/torch.save/load."""
    forks_dir = Path(__file__).resolve().parents[2] / "forks"
    banned_modules = {"pickle", "_pickle", "cPickle", "dill", "marshal", "shelve", "joblib"}
    py_files = sorted(forks_dir.glob("*.py"))
    assert py_files, "Expected Python modules in v3/forks"

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in banned_modules, (
                        f"Forbidden serialization import {alias.name} in {path}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in banned_modules, (
                    f"Forbidden serialization import {node.module} in {path}"
                )
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "torch" and node.attr in {"save", "load"}:
                    pytest.fail(f"Forbidden torch.{node.attr} in {path}")
