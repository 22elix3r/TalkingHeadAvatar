"""Offline CPU tests for UIKA caching split, covariance pose math, and expression fitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from v3.uika.expressions import (
    CHIN_INDEX,
    LEFT_EYE_LOWER,
    LEFT_EYE_UPPER,
    MOUTH_ALL,
    NOSE_TIP_INDEX,
    RIGHT_EYE_LOWER,
    RIGHT_EYE_UPPER,
    build_grid_expression_presets,
)
from v3.uika.geometry import (
    CanonicalGaussians,
    FlameSkinningEngine,
    batch_rodrigues,
    check_alpha_compositing_consistency,
    compute_gaussian_cov3d,
    make_frontal_camera,
    matrix_to_axis_angle,
    matrix_to_quaternion_wxyz,
    polar_rotation_from_linear,
    premultiplied_to_straight_rgba,
    project_points_pinhole,
    quaternion_multiply_wxyz,
    quaternion_to_matrix_wxyz,
    yaw_pitch_roll_deg_to_axis_angle,
)
from v3.uika.model_runtime import (
    CachedHeadMetadata,
    compute_parity_metrics,
    load_canonical_gaussian_cache,
    save_canonical_gaussian_cache,
    uv_reproject,
)
from v3.uika.safety import UIKASafetyError


def _build_compact_flame_engine(n_verts: int = 80, n_gauss: int = 64) -> FlameSkinningEngine:
    """Create a tiny anatomically-structured FLAME-compatible engine for fast CPU tests."""
    torch.manual_seed(7)
    n_shape, n_expr, n_joints = 10, 12, 5

    # Construct 70 anatomically ordered landmarks directly in the first 70 vertices.
    v_template = torch.zeros((n_verts, 3), dtype=torch.float32)
    # Jaw contour 0..16
    angles = torch.linspace(-1.2, 1.2, 17)
    v_template[0:17, 0] = 0.06 * torch.sin(angles)
    v_template[0:17, 1] = -0.06 - 0.03 * torch.cos(angles)
    v_template[0:17, 2] = 0.04 * torch.cos(angles)
    v_template[CHIN_INDEX] = torch.tensor([0.0, -0.095, 0.055])
    # Brows 17..26
    v_template[17:22, 0] = torch.linspace(-0.045, -0.015, 5)
    v_template[17:22, 1] = 0.045
    v_template[17:22, 2] = 0.06
    v_template[22:27, 0] = torch.linspace(0.015, 0.045, 5)
    v_template[22:27, 1] = 0.045
    v_template[22:27, 2] = 0.06
    # Nose 27..35
    v_template[27:36, 1] = torch.linspace(0.03, -0.005, 9)
    v_template[27:36, 2] = 0.075
    v_template[NOSE_TIP_INDEX] = torch.tensor([0.0, 0.005, 0.095])
    # Right eye (-X) 36..41
    for i, (x, y) in enumerate([(-0.042, 0.028), (-0.034, 0.033), (-0.026, 0.033), (-0.018, 0.028), (-0.026, 0.023), (-0.034, 0.023)]):
        v_template[36 + i] = torch.tensor([x, y, 0.065])
    # Left eye (+X) 42..47
    for i, (x, y) in enumerate([(0.018, 0.028), (0.026, 0.033), (0.034, 0.033), (0.042, 0.028), (0.034, 0.023), (0.026, 0.023)]):
        v_template[42 + i] = torch.tensor([x, y, 0.065])
    # Outer lips 48..59
    v_template[48] = torch.tensor([-0.026, -0.038, 0.070])
    v_template[54] = torch.tensor([+0.026, -0.038, 0.070])
    for idx, x in zip((49, 50, 51, 52, 53), (-0.018, -0.009, 0.0, 0.009, 0.018)):
        v_template[idx] = torch.tensor([x, -0.032, 0.076])
    for idx, x in zip((59, 58, 57, 56, 55), (-0.018, -0.009, 0.0, 0.009, 0.018)):
        v_template[idx] = torch.tensor([x, -0.044, 0.074])
    # Inner lips 60..67
    v_template[60] = torch.tensor([-0.022, -0.038, 0.070])
    v_template[64] = torch.tensor([+0.022, -0.038, 0.070])
    for idx, x in zip((61, 62, 63), (-0.009, 0.0, 0.009)):
        v_template[idx] = torch.tensor([x, -0.036, 0.074])
    for idx, x in zip((67, 66, 65), (-0.009, 0.0, 0.009)):
        v_template[idx] = torch.tensor([x, -0.040, 0.074])
    # Iris 68..69
    v_template[68] = torch.tensor([-0.030, 0.028, 0.066])
    v_template[69] = torch.tensor([+0.030, 0.028, 0.066])
    # Extra head points 70..n_verts-1
    v_template[70:] = torch.randn((n_verts - 70, 3)) * 0.04

    # Construct orthogonal expression basis covering blink, seal, open, round cleanly
    shapedirs = torch.zeros((n_verts, 3, n_shape + n_expr), dtype=torch.float32)
    # expr 0: upper eyelids down (blink)
    for idx in RIGHT_EYE_UPPER + LEFT_EYE_UPPER:
        shapedirs[idx, 1, n_shape + 0] = -0.010
    # expr 1: lower eyelids up
    for idx in RIGHT_EYE_LOWER + LEFT_EYE_LOWER:
        shapedirs[idx, 1, n_shape + 1] = +0.004
    # expr 2: upper lip vertical
    for idx in (50, 51, 52, 61, 62, 63):
        shapedirs[idx, 1, n_shape + 2] = +0.005
    # expr 3: lower lip vertical
    for idx in (56, 57, 58, 65, 66, 67):
        shapedirs[idx, 1, n_shape + 3] = -0.005
    # expr 4: mouth corners horizontal narrowing
    for idx in (48, 60):
        shapedirs[idx, 0, n_shape + 4] = +0.006
    for idx in (54, 64):
        shapedirs[idx, 0, n_shape + 4] = -0.006
    # expr 5: lip forward protrusion (+Z)
    for idx in MOUTH_ALL:
        shapedirs[idx, 2, n_shape + 5] = +0.006

    # Simple 5-joint regressor (non-origin root pivot J0 = [0.01, -0.02, -0.03] to test pivot math!)
    J_regressor = torch.zeros((n_joints, n_verts), dtype=torch.float32)
    v_template[70] = torch.tensor([0.01, -0.02, -0.03])  # root joint J0
    v_template[71] = torch.tensor([0.00, -0.01, -0.02])  # neck joint J1
    v_template[72] = torch.tensor([0.00, -0.025, 0.01])  # jaw joint J2
    v_template[73] = torch.tensor([0.03, 0.028, 0.04])   # left eye J3
    v_template[74] = torch.tensor([-0.03, 0.028, 0.04])  # right eye J4
    for j in range(5):
        J_regressor[j, 70 + j] = 1.0

    lbs_weights = torch.zeros((n_verts, n_joints), dtype=torch.float32)
    lbs_weights[:, 1] = 1.0
    # Lower jaw & lower lips follow jaw joint (index 2)
    for idx in list(range(3, 14)) + [55, 56, 57, 58, 59, 65, 66, 67]:
        lbs_weights[idx, 1] = 0.0
        lbs_weights[idx, 2] = 1.0

    # Faces: trivial triangles where vertex i is corner 0 of face i
    faces = torch.stack(
        [
            torch.arange(70, dtype=torch.int64),
            torch.full((70,), 70, dtype=torch.int64),
            torch.full((70,), 71, dtype=torch.int64),
        ],
        dim=-1,
    )
    full_lmk_faces_idx = torch.arange(70, dtype=torch.int64).unsqueeze(0)
    full_lmk_bary = torch.zeros((1, 70, 3), dtype=torch.float32)
    full_lmk_bary[:, :, 0] = 1.0

    # Gaussian UV buffers (sample first n_gauss vertices)
    v_pix = v_template[:n_gauss].clone()
    lbs_pix = lbs_weights[:n_gauss].clone()
    sd_pix = shapedirs[:n_gauss].clone()
    valid_mask = torch.zeros(n_gauss, dtype=torch.bool)
    valid_mask[:] = True

    bufs = {
        "v_template": v_template,
        "shapedirs": shapedirs,
        "posedirs": torch.zeros((36, n_verts * 3), dtype=torch.float32),
        "J_regressor": J_regressor,
        "parents": torch.tensor([-1, 0, 1, 1, 1], dtype=torch.int64),
        "lbs_weights": lbs_weights,
        "neck_kin_chain": torch.tensor([1, 0], dtype=torch.int64),
        "full_lmk_faces_idx": full_lmk_faces_idx,
        "full_lmk_bary_coords": full_lmk_bary,
        "valid_mask_flatten": valid_mask,
        "pix_to_v_idx_flatten": torch.zeros((n_gauss, 3), dtype=torch.int64),
        "pix_bary_flatten": torch.full((n_gauss, 3), 1.0 / 3.0, dtype=torch.float32),
        "uv_color_flatten": torch.zeros((n_gauss, 3), dtype=torch.float32),
        "v_template_pix": v_pix,
        "lbs_weights_pix": lbs_pix,
        "J_regressor_pix": torch.zeros((n_joints, n_gauss), dtype=torch.float32),
        "posedirs_pix": torch.zeros((36, n_gauss * 3), dtype=torch.float32),
        "shapedirs_pix": sd_pix,
    }
    return FlameSkinningEngine(bufs, faces=faces, n_shape_params=n_shape, n_expr_params=n_expr)


def test_quaternion_and_rotation_identities() -> None:
    torch.manual_seed(42)
    vecs = torch.randn(32, 3) * 0.8
    R1 = batch_rodrigues(vecs)
    q1 = matrix_to_quaternion_wxyz(R1)
    R1_rec = quaternion_to_matrix_wxyz(q1)
    assert torch.allclose(R1, R1_rec, atol=1e-5)

    vecs_rec = matrix_to_axis_angle(R1)
    R1_from_aa = batch_rodrigues(vecs_rec)
    assert torch.allclose(R1, R1_from_aa, atol=1e-5)

    # Verify Hamilton composition matches matrix multiplication
    R2 = batch_rodrigues(torch.randn(32, 3) * 0.6)
    q2 = matrix_to_quaternion_wxyz(R2)
    q12 = quaternion_multiply_wxyz(q1, q2)
    assert torch.allclose(quaternion_to_matrix_wxyz(q12), R1 @ R2, atol=1e-5)

    # Verify polar rotation extracts exact SO(3) from noisy scaled rotation
    M = R1 * 1.15
    assert torch.allclose(polar_rotation_from_linear(M), R1, atol=1e-5)


def test_yaw_sign_convention_positive_moves_subject_left_camera_right() -> None:
    c2w, intr = make_frontal_camera(
        render_size=512, distance=0.80, focal_px=1295.0, look_at=(0.0, 0.0, 0.0)
    )
    nose = torch.tensor([[0.0, 0.0, 0.10]], dtype=torch.float32)

    R_pos = batch_rodrigues(yaw_pitch_roll_deg_to_axis_angle(+12.0).unsqueeze(0))[0]
    R_neg = batch_rodrigues(yaw_pitch_roll_deg_to_axis_angle(-12.0).unsqueeze(0))[0]

    nose_pos = (R_pos @ nose.T).T
    nose_neg = (R_neg @ nose.T).T

    uv_zero, _ = project_points_pinhole(nose, c2w, intr)
    uv_pos, _ = project_points_pinhole(nose_pos, c2w, intr)
    uv_neg, _ = project_points_pinhole(nose_neg, c2w, intr)

    # Positive yaw moves nose toward camera-right (+u), negative toward camera-left (-u)
    assert float(uv_pos[0, 0]) > float(uv_zero[0, 0]) + 25.0
    assert float(uv_neg[0, 0]) < float(uv_zero[0, 0]) - 25.0
    assert abs(float(uv_pos[0, 1]) - float(uv_zero[0, 1])) < 1e-3


def test_covariance_corrected_pose_matches_inverse_camera_while_original_diverges() -> None:
    """Core UIKA geometry test from docs/v3/GAUSSIAN_DECISION.md item 5."""
    engine = _build_compact_flame_engine()
    n_g = int(engine.v_template_pix.shape[0])
    torch.manual_seed(123)

    # Highly anisotropic Gaussians (flat surfels like hair strands / lip edges)
    cano_gs = CanonicalGaussians(
        xyz=engine.v_template_pix.clone() + torch.randn(n_g, 3) * 0.002,
        opacity=torch.full((n_g, 1), 0.9),
        rotation=torch.nn.functional.normalize(torch.randn(n_g, 4), dim=-1),
        scaling=torch.tensor([0.009, 0.002, 0.0005]).unsqueeze(0).repeat(n_g, 1),
        shs=torch.rand(n_g, 3),
        offset=torch.zeros(n_g, 3),
        betas=torch.zeros(engine.n_shape_params),
    )

    yaws = [-20.0, -12.0, 0.0, 12.0, 20.0]
    n_v = len(yaws)
    c2w0, _ = make_frontal_camera()
    c2ws = c2w0.unsqueeze(0).repeat(n_v, 1, 1)

    # Include non-zero expression, jaw opening, neck pose, eyes, and translation!
    flame_data = {
        "betas": torch.zeros((1, engine.n_shape_params)),
        "expr": torch.randn((1, engine.n_expr_params)).repeat(n_v, 1) * 0.5,
        "rotation": torch.stack([yaw_pitch_roll_deg_to_axis_angle(y, 3.0, -2.0) for y in yaws], dim=0),
        "neck_pose": torch.tensor([[0.03, -0.02, 0.01]]).repeat(n_v, 1),
        "jaw_pose": torch.tensor([[0.22, 0.0, 0.0]]).repeat(n_v, 1),
        "eyes_pose": torch.tensor([[0.05, -0.05, 0.0, 0.05, -0.05, 0.0]]).repeat(n_v, 1),
        "translation": torch.tensor([[0.01, -0.005, 0.02]]).repeat(n_v, 1),
    }

    gs_orig, c2w_orig, _ = engine.prepare_posed_gaussians_and_cameras(
        cano_gs=cano_gs, flame_data=flame_data, c2ws=c2ws, pose_mode="original_pose"
    )
    gs_cov, c2w_cov, _ = engine.prepare_posed_gaussians_and_cameras(
        cano_gs=cano_gs, flame_data=flame_data, c2ws=c2ws, pose_mode="covariance_corrected_pose"
    )
    gs_inv, c2w_inv, _ = engine.prepare_posed_gaussians_and_cameras(
        cano_gs=cano_gs, flame_data=flame_data, c2ws=c2ws, pose_mode="inverse_camera"
    )

    for idx, yaw in enumerate(yaws):
        w2c_orig = torch.linalg.inv(c2w_orig[idx])
        w2c_cov = torch.linalg.inv(c2w_cov[idx])
        w2c_inv = torch.linalg.inv(c2w_inv[idx])

        # 1. Camera-space Gaussian centers must agree across all three modes!
        p_cam_orig = gs_orig[idx].xyz @ w2c_orig[:3, :3].T + w2c_orig[:3, 3]
        p_cam_cov = gs_cov[idx].xyz @ w2c_cov[:3, :3].T + w2c_cov[:3, 3]
        p_cam_inv = gs_inv[idx].xyz @ w2c_inv[:3, :3].T + w2c_inv[:3, 3]
        assert torch.allclose(p_cam_orig, p_cam_inv, atol=1e-5)
        assert torch.allclose(p_cam_cov, p_cam_inv, atol=1e-5)

        # 2. Camera-space 3D covariances:
        #    covariance_corrected_pose MUST match inverse_camera identically!
        #    original_pose MUST diverge whenever yaw != 0!
        R_orig = w2c_orig[:3, :3]
        R_cov = w2c_cov[:3, :3]
        R_inv = w2c_inv[:3, :3]

        cov_cam_orig = R_orig @ compute_gaussian_cov3d(gs_orig[idx].scaling, gs_orig[idx].rotation) @ R_orig.T
        cov_cam_cov = R_cov @ compute_gaussian_cov3d(gs_cov[idx].scaling, gs_cov[idx].rotation) @ R_cov.T
        cov_cam_inv = R_inv @ compute_gaussian_cov3d(gs_inv[idx].scaling, gs_inv[idx].rotation) @ R_inv.T

        cov_err_corrected = float((cov_cam_cov - cov_cam_inv).abs().max().item())
        cov_err_original = float((cov_cam_orig - cov_cam_inv).abs().max().item())

        assert cov_err_corrected < 1e-8
        if abs(yaw) >= 12.0:
            assert cov_err_original > 1e-5  # substantial covariance distortion in stock UIKA


def test_canonical_gaussian_cache_roundtrip_and_hash_guards(tmp_path: Path) -> None:
    torch.manual_seed(99)
    n_g = 32
    cano = CanonicalGaussians(
        xyz=torch.randn(n_g, 3),
        opacity=torch.rand(n_g, 1),
        rotation=torch.nn.functional.normalize(torch.randn(n_g, 4), dim=-1),
        scaling=torch.rand(n_g, 3) * 0.01,
        shs=torch.rand(n_g, 3),
        offset=torch.randn(n_g, 3) * 0.005,
        betas=torch.zeros(300),
    )
    meta = CachedHeadMetadata(
        backend="uika_canonical_3dgs",
        uika_code_commit="c539f41df842ff21faba49cd60e65e73774e8fbd",
        uika_hf_revision="8ee9cb54a4b444845d389046e7c459b8e3ad0f2b",
        checkpoint_sha256="a" * 64,
        basis_sha256="b" * 64,
        character_id="v3_original_adult_01",
        character_revision="banana01-gemini-v1",
        source_image_sha256="c" * 64,
        source_matte_sha256="d" * 64,
        num_gaussians=n_g,
        uv_attr_map_size=384,
        shape_param_dim=300,
        expr_param_dim=100,
    )
    cache_file = tmp_path / "head.safetensors"
    save_canonical_gaussian_cache(cache_file, cano, meta)

    loaded, loaded_meta = load_canonical_gaussian_cache(
        cache_file,
        expected_character_revision="banana01-gemini-v1",
        expected_basis_sha256="b" * 64,
        expected_checkpoint_sha256="a" * 64,
    )
    assert loaded_meta == meta
    assert torch.equal(loaded.xyz, cano.xyz)
    assert torch.equal(loaded.rotation, cano.rotation)
    assert torch.equal(loaded.shs, cano.shs)

    with pytest.raises(UIKASafetyError, match="character_revision"):
        load_canonical_gaussian_cache(cache_file, expected_character_revision="wrong-rev")
    with pytest.raises(UIKASafetyError, match="basis_sha256"):
        load_canonical_gaussian_cache(cache_file, expected_basis_sha256="f" * 64)


def test_straight_alpha_rgba_extraction_and_compositing_check() -> None:
    straight = np.array([[[0.8, 0.4, 0.2], [0.5, 0.6, 0.7]]], dtype=np.float32)
    alpha = np.array([[0.5, 0.0]], dtype=np.float32)
    premul_black = straight * alpha[:, :, None]
    comp_white = premul_black + (1.0 - alpha[:, :, None]) * 1.0

    consistency = check_alpha_compositing_consistency(premul_black, comp_white, alpha)
    assert consistency["max_abs_err"] < 1e-6

    rgba = premultiplied_to_straight_rgba(premul_black, alpha)
    assert rgba.dtype == np.uint8
    assert rgba.shape == (1, 2, 4)
    # Pixel 0 recovers exact straight RGB (204, 102, 51) at alpha ~128 without dark halo!
    assert abs(int(rgba[0, 0, 0]) - 204) <= 1
    assert abs(int(rgba[0, 0, 1]) - 102) <= 1
    assert abs(int(rgba[0, 0, 2]) - 51) <= 1
    assert abs(int(rgba[0, 0, 3]) - 128) <= 1
    # Transparent pixel 1 has zeroed RGB and alpha 0
    assert tuple(int(x) for x in rgba[0, 1]) == (0, 0, 0, 0)


def test_expression_presets_achieve_distinct_3d_shapes() -> None:
    engine = _build_compact_flame_engine()
    presets = build_grid_expression_presets(engine)
    assert set(presets.keys()) == {"neutral", "blink", "seal", "open", "round"}

    # Blink closes eyes without moving mouth
    assert presets["blink"].diagnostics["eye_aperture_ratio"] < 0.25
    assert presets["blink"].diagnostics["mouth_mean_disp_mm"] < 0.5

    # Seal closes inner mouth gap
    assert presets["seal"].diagnostics["inner_mouth_gap_mm"] < presets["neutral"].diagnostics["inner_mouth_gap_mm"]

    # Open substantially increases inner mouth gap without closing eyes
    assert presets["open"].diagnostics["inner_mouth_gap_delta_mm"] > 8.0
    assert presets["open"].diagnostics["eye_aperture_ratio"] > 0.85

    # Round narrows mouth width and protrudes lips forward (+Z)
    assert presets["round"].diagnostics["mouth_width_ratio"] < 0.85
    assert presets["round"].diagnostics["lip_protrusion_delta_mm"] > 3.0


def test_uv_reproject_and_parity_metrics() -> None:
    rgb = torch.ones((1, 1, 3, 16, 16), dtype=torch.float32) * 0.5
    msk = torch.ones((1, 1, 1, 16, 16), dtype=torch.float32)
    uv = torch.full((1, 1, 2, 16, 16), 0.5, dtype=torch.float32)
    per_view, agg = uv_reproject(rgb, msk, uv, per_view_uv_size=16, aggregated_uv_size=8)
    assert per_view.shape == (1, 1, 3, 16, 16)
    assert agg.shape == (1, 4, 8, 8)
    assert float(agg[0, 3].max().item()) == pytest.approx(1.0, abs=1e-5)

    p_same = compute_parity_metrics(rgb[0], msk[0], rgb[0], msk[0])
    assert p_same["rgb_max_abs_diff"] == 0.0
    assert p_same["uint8_exact_pixel_match_rate"] == 1.0
    assert p_same["rgb_psnr_db"] == float("inf")
