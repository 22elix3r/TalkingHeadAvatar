"""Offline CPU tests for LivePortrait Human PyTorch modules, single-rotation geometry, and feature caching."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import torch

from v3.portrait.contracts import PoseBounds
from v3.portrait.liveportrait_model import (
    AppearanceFeatureExtractor,
    LivePortraitHumanBundle,
    MotionExtractor,
    SPADEDecoder,
    StitchingRetargetingNetwork,
    WarpingNetwork,
    get_rotation_matrix,
    headpose_pred_to_degree,
    transform_keypoint,
)
from v3.portrait.render import LivePortraitRenderer, build_synthetic_fixture_pack


def _build_tiny_liveportrait_bundle() -> LivePortraitHumanBundle:
    """Compact CPU-fast LivePortrait-compatible bundle exercising exact forward dataflow."""
    f_net = AppearanceFeatureExtractor(
        image_channel=3,
        block_expansion=8,
        num_down_blocks=2,
        max_features=32,
        reshape_channel=8,
        reshape_depth=4,
        num_resblocks=1,
    )
    m_net = MotionExtractor(num_kp=21, backbone="convnextv2_tiny", depths=(1, 1, 1, 1), dims=(16, 32, 48, 64))
    w_net = WarpingNetwork(
        num_kp=21,
        block_expansion=8,
        max_features=32,
        num_down_blocks=2,
        reshape_channel=8,
        estimate_occlusion_map=True,
        dense_motion_params={
            "block_expansion": 8,
            "max_features": 32,
            "num_blocks": 2,
            "reshape_depth": 4,
            "compress": 2,
        },
    )
    g_net = SPADEDecoder(upscale=2, max_features=32, block_expansion=8, out_channels=16, num_down_blocks=2)
    s_stitch = StitchingRetargetingNetwork(input_size=126, hidden_sizes=[32], output_size=65)
    s_lip = StitchingRetargetingNetwork(input_size=65, hidden_sizes=[32], output_size=63)
    s_eye = StitchingRetargetingNetwork(input_size=66, hidden_sizes=[32], output_size=63)

    return LivePortraitHumanBundle(
        appearance_feature_extractor=f_net,
        motion_extractor=m_net,
        warping_module=w_net,
        spade_generator=g_net,
        stitching=s_stitch,
        retarget_lip=s_lip,
        retarget_eye=s_eye,
        device=torch.device("cpu"),
        audit_records={},
    ).to_eval()


def test_headpose_bins_and_rotation_applied_once() -> None:
    # Exact one-hot bin 33 -> 33*3 - 97.5 = +1.5 deg; bin 32 -> -1.5 deg; equal split -> 0.0 deg
    logits = torch.full((1, 66), -50.0)
    logits[0, 32] = 0.0
    logits[0, 33] = 0.0
    deg = headpose_pred_to_degree(logits)
    assert abs(float(deg.item()) - 0.0) < 1e-4

    # Orthogonality and determinant +1 for ZYX Euler matrix
    R = get_rotation_matrix(torch.tensor([[5.0]]), torch.tensor([[-12.0]]), torch.tensor([[3.5]]))
    eye = R @ R.transpose(1, 2)
    assert torch.allclose(eye, torch.eye(3).unsqueeze(0), atol=1e-5)
    assert abs(float(torch.det(R[0]).item()) - 1.0) < 1e-5

    # Zero pose, zero exp, unit scale, zero t -> exact identity on canonical keypoints
    kp = torch.randn(1, 21, 3)
    out = transform_keypoint(
        kp,
        torch.zeros(1, 1),
        torch.zeros(1, 1),
        torch.zeros(1, 1),
        torch.zeros(1, 21, 3),
        torch.ones(1, 1),
        torch.zeros(1, 3),
    )
    assert torch.allclose(out, kp, atol=1e-6)


def test_liveportrait_renderer_caches_source_features_and_rotates_3_surfaces() -> None:
    torch.manual_seed(42)
    bundle = _build_tiny_liveportrait_bundle()
    pack = build_synthetic_fixture_pack()
    renderer = LivePortraitRenderer(
        bundle,
        pose_bounds=PoseBounds(-12.0, 12.0, -7.0, 7.0, -5.0, 5.0),
        use_fp16=False,
        surface_ring_size=3,
    )

    # Track calls to appearance feature extractor to prove it runs ONCE and is cached.
    f_calls = {"count": 0}
    orig_forward = bundle.appearance_feature_extractor.forward

    def counted_forward(*args, **kwargs):
        f_calls["count"] += 1
        return orig_forward(*args, **kwargs)

    bundle.appearance_feature_extractor.forward = counted_forward  # type: ignore[method-assign]

    cache = renderer.prepare_source(pack.source_crop_512, pack.character_revision)
    assert f_calls["count"] == 1
    assert cache.extract_feature_calls == 1
    assert cache.feature_3d is not None and cache.feature_3d.shape == (1, 8, 4, 64, 64)

    # Query learned retargeting tangents
    eye_t = renderer.retarget_eye_tangent()
    lip_t = renderer.retarget_lip_tangent()
    assert eye_t.shape == (63,) and np.all(np.isfinite(eye_t))
    assert lip_t.shape == (63,) and np.all(np.isfinite(lip_t))

    # Render 4 frames: feature extractor call count MUST remain 1; surfaces rotate 0,1,2,0; pose clamped!
    slots = []
    for i in range(4):
        reg = renderer.render_delta_exp(
            np.zeros((21, 3), dtype=np.float32),
            yaw_deg=25.0 if i == 0 else -5.0,
            pitch_deg=-15.0 if i == 0 else 2.0,
            roll_deg=12.0 if i == 0 else -1.0,
            use_stitching=True,
        )
        assert reg.rgb_512.shape == (512, 512, 3)
        assert reg.rgb_512.dtype == np.uint8
        slots.append(reg.surface_idx)
        if i == 0:
            assert reg.applied_pose_deg == (12.0, -7.0, 5.0)
    # Camera-right control yaw decreases native yaw relative to the source.
    with patch("v3.portrait.render.transform_keypoint", wraps=transform_keypoint) as transform:
        renderer.render_delta_exp(np.zeros((21, 3), np.float32), yaw_deg=8.0)
        native_yaw = transform.call_args.args[2]
        assert abs(native_yaw.item() - (cache.yaw_neutral_deg - 8.0)) < 1e-5
    assert slots == [0, 1, 2, 0]
    assert f_calls["count"] == 1
