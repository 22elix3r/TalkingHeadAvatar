"""Offline CPU tests for 135-D controls, camera/pose conventions, PnP, and FLEX-1 model."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from v3.flex1.contracts import Flex1ContractError, Flex1UnsafeAssetError
from v3.flex1.controls import (
    FLEX1_CONTROL_DIM,
    IDENTITY_ROT_6D,
    Flex1ControlVector,
    PoseApplicationMode,
    build_calibrated_orbit_camera,
    euler_xyz_to_matrix_np,
    matrix_to_rotation_6d_np,
    pixel3dmm_camera_and_head_pose_to_flex1_camera,
    rotation_6d_to_matrix_np,
    rotation_matrix_angle_deg,
    verify_global_pose_applied_once,
)
from v3.flex1.fitting import Flex1FittingConfig, compute_image_metrics, differentiable_ssim, fit_avatar_code
from v3.flex1.model import Flex1Model, prepare_camera_tensors
from v3.flex1.renderer import premultiplied_to_straight_rgba_u8, summarize_rgba_integrity
from v3.flex1.tracking import (
    CANONICAL_MP_ANCHORS_3D,
    align_approved_character_to_flex1,
    measure_facial_metrics_from_landmarks,
    solve_head_centric_pnp,
)


def _write_minimal_head_obj(path: Path) -> Path:
    """Create a tiny valid UV-mapped triangulated quad OBJ in head-centric FLAME bounds."""
    obj_text = "\n".join(
        [
            "v -0.08 -0.08 0.02",
            "v  0.08 -0.08 0.02",
            "v  0.08  0.08 0.02",
            "v -0.08  0.08 0.02",
            "v  0.00  0.00 0.07",
            "vt 0.15 0.15",
            "vt 0.85 0.15",
            "vt 0.85 0.85",
            "vt 0.15 0.85",
            "vt 0.50 0.50",
            "f 1/1 2/2 5/5",
            "f 2/2 3/3 5/5",
            "f 3/3 4/4 5/5",
            "f 4/4 1/1 5/5",
        ]
    )
    path.write_text(obj_text + "\n", encoding="utf-8")
    return path


def test_135d_control_vector_strict_partitions_and_no_padding() -> None:
    c = Flex1ControlVector.canonical_neutral()
    arr = c.to_array()
    assert arr.shape == (FLEX1_CONTROL_DIM,)
    assert np.allclose(arr[100:106], IDENTITY_ROT_6D)
    assert np.allclose(arr[106:112], IDENTITY_ROT_6D)
    assert np.allclose(arr[112:114], [0.0, 0.0])
    assert np.allclose(arr[114:120], IDENTITY_ROT_6D)
    assert np.allclose(arr[120:126], IDENTITY_ROT_6D)
    assert np.allclose(arr[126:132], IDENTITY_ROT_6D)
    assert np.allclose(arr[132:135], [0.0, 0.0, 0.0])

    # Roundtrip
    c2 = Flex1ControlVector.from_array(arr)
    assert np.array_equal(c2.to_array(), arr)

    # Reject wrong dimensions (12-D FlexAvatar++, 63-D LivePortrait, 134, 136)
    for bad_dim in (12, 63, 100, 134, 136):
        with pytest.raises(Flex1ContractError, match="135"):
            Flex1ControlVector.from_array(np.zeros(bad_dim, dtype=np.float32))

    # Reject non-finite values
    bad = arr.copy()
    bad[5] = float("nan")
    with pytest.raises(Flex1ContractError, match="Non-finite"):
        Flex1ControlVector.from_array(bad)

    # Exact Pixel3DMM tracking dict extraction order
    tracking = {
        "flame": {
            "exp": np.full((1, 100), 0.1, dtype=np.float32),
            "eyes": np.full((1, 12), 0.2, dtype=np.float32),
            "eyelids": np.array([[0.3, 0.4]], dtype=np.float32),
            "neck": np.full((1, 6), 0.5, dtype=np.float32),
            "jaw": np.full((1, 6), 0.6, dtype=np.float32),
            "R": np.full((1, 6), 0.7, dtype=np.float32),
            "t": np.array([[0.8, 0.9, 1.0]], dtype=np.float32),
        }
    }
    parsed = Flex1ControlVector.from_pixel3dmm_tracking(tracking)
    p_arr = parsed.to_array()
    assert np.allclose(p_arr[0:100], 0.1)
    assert np.allclose(p_arr[100:112], 0.2)
    assert np.allclose(p_arr[112:114], [0.3, 0.4])
    assert np.allclose(p_arr[114:120], 0.5)
    assert np.allclose(p_arr[120:126], 0.6)
    assert np.allclose(p_arr[126:132], 0.7)
    assert np.allclose(p_arr[132:135], [0.8, 0.9, 1.0])


def test_rotation_6d_and_pose_sign_convention() -> None:
    mat = euler_xyz_to_matrix_np(math.radians(8.0), math.radians(-12.0), math.radians(4.0))
    d6 = matrix_to_rotation_6d_np(mat)
    mat_rec = rotation_6d_to_matrix_np(d6)
    assert np.allclose(mat, mat_rec, atol=1e-5)
    assert abs(float(np.linalg.det(mat_rec)) - 1.0) < 1e-5

    # Camera sign convention: positive yaw = subject left toward camera right (+u in image)
    base_cam = build_calibrated_orbit_camera(yaw_deg=0.0, distance=1.0, focal_px=1500.0, pivot_world=(0.0, 0.0, 0.0))
    cam_pos = build_calibrated_orbit_camera(yaw_deg=12.0, base_camera=base_cam, pivot_world=(0.0, 0.0, 0.0))
    cam_neg = build_calibrated_orbit_camera(yaw_deg=-12.0, base_camera=base_cam, pivot_world=(0.0, 0.0, 0.0))
    cam_pitch_pos = build_calibrated_orbit_camera(pitch_deg=7.0, base_camera=base_cam, pivot_world=(0.0, 0.0, 0.0))
    cam_roll_pos = build_calibrated_orbit_camera(roll_deg=5.0, base_camera=base_cam, pivot_world=(0.0, 0.0, 0.0))

    nose_world = np.array([[0.0, 0.0, 0.076]], dtype=np.float32)
    forehead_world = np.array([[0.0, 0.08, 0.04]], dtype=np.float32)

    u0, v0 = base_cam.project_points(nose_world)[0]
    u_pos, _ = cam_pos.project_points(nose_world)[0]
    u_neg, _ = cam_neg.project_points(nose_world)[0]
    _, v_pitch = cam_pitch_pos.project_points(nose_world)[0]
    u_fh0, _ = base_cam.project_points(forehead_world)[0]
    u_fh_roll, _ = cam_roll_pos.project_points(forehead_world)[0]

    assert abs(u0 - 256.0) < 1e-3
    assert u_pos > u0 + 15.0  # +12 deg yaw shifts nose to camera right
    assert u_neg < u0 - 15.0  # -12 deg yaw shifts nose to camera left
    assert v_pitch > v0 + 10.0  # +7 deg pitch (chin down) shifts nose down (+v)
    assert u_fh_roll > u_fh0 + 5.0  # +5 deg roll (clockwise in image) shifts forehead right (+u)


def test_global_pose_applied_once_guard_blocks_double_application() -> None:
    base_cam = build_calibrated_orbit_camera(yaw_deg=0.0, distance=1.0, focal_px=1500.0)
    cam_12 = build_calibrated_orbit_camera(yaw_deg=12.0, base_camera=base_cam)
    neutral = Flex1ControlVector.canonical_neutral()

    # Valid: orbit camera owns +12 deg, control vector has canonical identity global pose
    res = verify_global_pose_applied_once(
        requested_yaw_deg=12.0,
        requested_pitch_deg=0.0,
        requested_roll_deg=0.0,
        camera=cam_12,
        base_camera=base_cam,
        control=neutral,
        mode=PoseApplicationMode.CAMERA_ORBIT_CANONICAL_CODE,
    )
    assert res["applied_once_verified"] is True
    assert abs(res["camera_delta_deg"] - 12.0) < 0.05

    # Invalid: BOTH camera and head_rot_6d carry yaw -> must fail loudly
    r_head = matrix_to_rotation_6d_np(euler_xyz_to_matrix_np(0.0, math.radians(12.0), 0.0))
    doubled = Flex1ControlVector(
        exp=neutral.exp,
        left_eye_6d=neutral.left_eye_6d,
        right_eye_6d=neutral.right_eye_6d,
        eyelids=neutral.eyelids,
        neck_6d=IDENTITY_ROT_6D,
        jaw_6d=IDENTITY_ROT_6D,
        head_rot_6d=r_head,
        head_trans=np.zeros(3, dtype=np.float32),
    )
    with pytest.raises(Flex1ContractError, match="double-application"):
        verify_global_pose_applied_once(
            requested_yaw_deg=12.0,
            requested_pitch_deg=0.0,
            requested_roll_deg=0.0,
            camera=cam_12,
            base_camera=base_cam,
            control=doubled,
            mode=PoseApplicationMode.CAMERA_ORBIT_CANONICAL_CODE,
        )

    # Valid in code-pose mode only if camera stays fixed
    res_code = verify_global_pose_applied_once(
        requested_yaw_deg=12.0,
        requested_pitch_deg=0.0,
        requested_roll_deg=0.0,
        camera=base_cam,
        base_camera=base_cam,
        control=doubled,
        mode=PoseApplicationMode.CODE_POSE_FIXED_CAMERA,
    )
    assert res_code["applied_once_verified"] is True
    with pytest.raises(Flex1ContractError, match="double-application"):
        verify_global_pose_applied_once(
            requested_yaw_deg=12.0,
            requested_pitch_deg=0.0,
            requested_roll_deg=0.0,
            camera=cam_12,
            base_camera=base_cam,
            control=doubled,
            mode=PoseApplicationMode.CODE_POSE_FIXED_CAMERA,
        )


def test_pnp_recovers_frontal_and_turned_cameras_without_z_flip() -> None:
    pts3d = np.array([v[1] for v in CANONICAL_MP_ANCHORS_3D.values()], dtype=np.float64)
    for yaw, pitch in ((0.0, 0.0), (12.0, -4.0), (-15.0, 5.0)):
        gt_cam = build_calibrated_orbit_camera(
            yaw_deg=yaw, pitch_deg=pitch, distance=1.0, focal_px=1650.0, pivot_world=(0.0, 0.0, 0.0)
        )
        pts2d = gt_cam.project_points(pts3d)
        est_cam, reproj = solve_head_centric_pnp(pts3d, pts2d, focal_px=1650.0, cx_px=256.0, cy_px=256.0)
        rot_err = rotation_matrix_angle_deg(
            est_cam.cam2world_opencv[:3, :3] @ gt_cam.cam2world_opencv[:3, :3].T
        )
        pos_err = float(np.linalg.norm(est_cam.cam2world_opencv[:3, 3] - gt_cam.cam2world_opencv[:3, 3]))
        assert reproj < 0.05
        assert rot_err < 0.05
        assert pos_err < 1e-3


def test_pixel3dmm_camera_conversion_matches_frontal_identity() -> None:
    tracking = {
        "flame": {
            "R": IDENTITY_ROT_6D[None, :],
            "t": np.zeros((1, 3), dtype=np.float32),
        },
        "camera": {
            "R_base_0": np.eye(3, dtype=np.float32)[None, :, :],
            "t_base_0": np.array([[0.0, 0.0, -1.0]], dtype=np.float32),
            "fl": np.array([[3.6]], dtype=np.float32),
            "pp": np.array([[0.0, 0.0]], dtype=np.float32),
        },
        "joint_transforms": np.broadcast_to(np.eye(4, dtype=np.float32), (1, 5, 4, 4)).copy(),
    }
    cam, _ = pixel3dmm_camera_and_head_pose_to_flex1_camera(
        tracking, crop_ymin_ymax_xmin_xmax=[100, 500, 100, 500], orig_image_height=720
    )
    # Camera sits at (0, 0, +1) looking down -Z with +Y_cv pointing down
    assert np.allclose(cam.cam2world_opencv[:3, 3], [0.0, 0.0, 1.0], atol=1e-5)
    assert np.allclose(cam.cam2world_opencv[:3, :3], np.diag([1.0, -1.0, -1.0]), atol=1e-5)
    # Enlargement scales focal length by 512 / (512 * 1.2) = 1 / 1.2
    assert abs(float(cam.intrinsics_px[0, 0]) - (3.6 * 512.0 / 1.2)) < 1e-3


def test_flex1_model_cpu_stock_vs_cached_parity_and_encoder_unload(tmp_path: Path) -> None:
    torch.manual_seed(0)
    obj = _write_minimal_head_obj(tmp_path / "tiny_head.obj")
    model = Flex1Model(template_obj_path=obj, use_bfloat16=False).eval()

    # Strict state_dict verification rejects corruption & shape mismatch
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_verified_state_dict(sd)

    bad_sd = dict(sd)
    bad_sd.pop("_conv_patchify.weight")
    with pytest.raises(Flex1UnsafeAssetError, match="key mismatch"):
        model.load_verified_state_dict(bad_sd)

    nan_sd = {k: v.clone() for k, v in sd.items()}
    nan_sd["_conv_patchify.weight"].fill_(float("nan"))
    with pytest.raises(Flex1UnsafeAssetError, match="Non-finite"):
        model.load_verified_state_dict(nan_sd)

    # Stock feed-forward vs cached identity with encoder unloaded
    cam = build_calibrated_orbit_camera(yaw_deg=0.0)
    c2w, k_norm = prepare_camera_tensors(cam, "cpu")
    img = torch.rand(1, 1, 3, 512, 512)
    feat = torch.randn(1, 1, 768, 16, 16)
    expr = Flex1ControlVector.canonical_neutral().to_tensor("cpu")

    with torch.no_grad():
        cloud_stock, code = model.forward_stock(img, feat, c2w, k_norm, expr)
    assert code.shape == (1024, 1, 768)
    assert cloud_stock.means.shape[0] == 1
    assert cloud_stock.means.shape[1] == model._gaussian_decoder.num_gaussians
    assert float(cloud_stock.scales.max()) <= 0.010001
    assert float(cloud_stock.opacities.min()) >= 0.0 and float(cloud_stock.opacities.max()) <= 1.0

    removed = model.unload_encoder()
    assert removed > 0
    assert model.encoder_loaded is False

    with pytest.raises(Flex1ContractError, match="unload_encoder"):
        model.encode_identity(img, feat, c2w, k_norm)

    with torch.no_grad():
        cloud_cached = model.decode_gaussians_from_code(code, expr)

    assert float((cloud_stock.means - cloud_cached.means).abs().max()) == 0.0
    assert float((cloud_stock.scales - cloud_cached.scales).abs().max()) == 0.0
    assert float((cloud_stock.rotations - cloud_cached.rotations).abs().max()) == 0.0
    assert float((cloud_stock.shs - cloud_cached.shs).abs().max()) == 0.0
    assert float((cloud_stock.opacities - cloud_cached.opacities).abs().max()) == 0.0


def test_straight_alpha_unpremultiplication_and_ssim_metrics() -> None:
    alpha = torch.zeros(32, 32, 1)
    alpha[8:24, 8:24, 0] = 0.5
    alpha[12:20, 12:20, 0] = 1.0
    straight_color = torch.tensor([0.8, 0.4, 0.2]).view(1, 1, 3)
    premul = straight_color * alpha

    rgba_u8, white_u8, alpha_np, stats = premultiplied_to_straight_rgba_u8(premul, alpha)
    integrity = summarize_rgba_integrity(rgba_u8)
    assert integrity["transparent_rgb_max"] == 0
    assert abs(float(rgba_u8[10, 10, 0]) / 255.0 - 0.8) < 0.01
    assert abs(float(rgba_u8[10, 10, 3]) / 255.0 - 0.5) < 0.01
    assert white_u8[0, 0].tolist() == [255, 255, 255]
    assert stats["semi_transparent_fraction"] > 0.0

    # Differentiable SSIM sanity
    x = torch.rand(1, 3, 32, 32, requires_grad=True)
    y = x.detach().clone()
    s_same = differentiable_ssim(x, y)
    assert abs(float(s_same.item()) - 1.0) < 1e-4
    loss = 1.0 - differentiable_ssim(x, torch.zeros_like(y))
    loss.backward()
    assert x.grad is not None and float(x.grad.abs().sum()) > 0.0

    m = compute_image_metrics(y, y)
    assert m["l1"] == 0.0 and m["ssim"] > 0.9999 and m["psnr_db"] > 90.0


def test_align_approved_character_synthetic_manifest(tmp_path: Path) -> None:
    import json

    import cv2

    from v3.flex1.contracts import sha256_file

    img = np.full((720, 1280, 3), 120, dtype=np.uint8)
    matte = np.zeros((720, 1280), dtype=np.uint16)
    cv2.circle(matte, (640, 300), 190, 65535, -1)
    p_img = tmp_path / "master-720.png"
    p_mat = tmp_path / "alpha.png"
    assert cv2.imwrite(str(p_img), img)
    assert cv2.imwrite(str(p_mat), matte)

    manifest = {
        "schema_version": 1,
        "character_id": "synthetic_test_char",
        "character_revision": "test-rev-1",
        "character_status": "fictional_appearance_approved",
        "vetted_by_human": True,
        "character_pack": {
            "local_root": str(tmp_path),
            "assets": {
                "source_portrait": {"path": p_img.name, "sha256": sha256_file(p_img)},
                "subject_matte": {"path": p_mat.name, "sha256": sha256_file(p_mat)},
                "face_crop_transform": {
                    "center_xy_px": [640, 293],
                    "crop_size_px": 512.0,
                },
                "roi_anchors_512": {
                    "left_eye": [189, 246],
                    "right_eye": [322, 246],
                    "nose_tip": [256, 324],
                    "mouth_left": [196, 382],
                    "mouth_right": [312, 382],
                    "chin": [256, 469],
                    "left_cheek": [171, 318],
                    "right_cheek": [342, 318],
                },
            },
        },
    }
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")

    aligned = align_approved_character_to_flex1(manifest_path=m_path, repo_root=tmp_path)
    assert aligned.tracking_method == "template_pnp_gghead_fallback"
    assert aligned.rgb_masked_white_512.shape == (512, 512, 3)
    assert aligned.alpha_512 is not None and aligned.alpha_512.shape == (512, 512)
    # Corners outside matte must be pure white
    assert aligned.rgb_masked_white_512[0, 0].tolist() == [255, 255, 255]
    assert aligned.reprojection_error_px is not None and aligned.reprojection_error_px < 15.0
    assert aligned.metadata["pixel3dmm_used"] is False


def test_facial_landmark_metrics_and_bounded_fitting_freezes_weights(tmp_path: Path) -> None:
    # Synthetic 478-landmark array checking lip gap, eye aperture, iris gaze, and nose_dx
    lms = np.zeros((478, 2), dtype=np.float32)
    lms[33] = [180.0, 240.0]
    lms[133] = [230.0, 240.0]
    lms[362] = [282.0, 240.0]
    lms[263] = [332.0, 240.0]
    lms[468] = [215.0, 240.0]  # +10 px right of left eye center (205) -> +0.20
    lms[473] = [317.0, 240.0]  # +10 px right of right eye center (307) -> +0.20
    lms[159] = [210.0, 234.0]
    lms[145] = [210.0, 246.0]
    lms[386] = [302.0, 234.0]
    lms[374] = [302.0, 246.0]
    lms[13] = [256.0, 350.0]
    lms[14] = [256.0, 370.0]
    lms[61] = [220.0, 360.0]
    lms[291] = [292.0, 360.0]
    lms[1] = [270.0, 310.0]
    lms[152] = [256.0, 440.0]

    m = measure_facial_metrics_from_landmarks(lms)
    assert abs(m["eye_span_px"] - 152.0) < 1e-4
    assert abs(m["lip_gap_px"] - 20.0) < 1e-4
    assert m["nose_dx_px"] > 10.0  # Nose right of eye midpoint
    assert abs(m["pupil_dx_norm"] - 0.2) < 1e-4

    # Verify fit_avatar_code freezes model weights and updates ONLY avatar_code when optimize_expression_code=False
    class _ToyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def decode_gaussians_from_code(self, code: torch.Tensor, expr: torch.Tensor):
            return code * self.w + 0.0 * expr.sum()

    class _ToyRenderer:
        def render_torch(self, cloud: torch.Tensor, camera, *, bg_color=None, batch_index: int = 0):
            # Map code mean to a 32x32 RGB image smoothly
            c = torch.sigmoid(cloud.mean(dim=(0, 1))[:3]).view(1, 1, 3).expand(32, 32, 3)
            return c, torch.ones(32, 32, 1)

    toy_model = _ToyModel()
    init_code = torch.zeros(4, 1, 8)
    target = torch.full((1, 3, 32, 32), 0.75)
    cam = build_calibrated_orbit_camera()
    cfg = Flex1FittingConfig(steps=6, lr=0.5, lr_min=0.1, lambda_dino=0.0, optimize_expression_code=False)
    res, snaps = fit_avatar_code(
        model=toy_model,  # type: ignore[arg-type]
        renderer=_ToyRenderer(),  # type: ignore[arg-type]
        initial_avatar_code=init_code,
        target_rgb_white_bchw=target,
        input_camera=cam,
        input_control=Flex1ControlVector.canonical_neutral(),
        config=cfg,
        checkpoint_steps=(3, 6),
    )
    assert toy_model.w.requires_grad is False
    assert toy_model.w.grad is None
    assert res.expression_code_offset is None
    assert res.loss_variant_label == "reduced_loss_l1_ssim_only_no_dino_no_sam"
    assert res.final_metrics["l1"] < res.initial_metrics["l1"]
    assert 3 in snaps and 6 in snaps


def test_blend_semantic_to_flex1_control_enforces_priorities_and_canonical_pose() -> None:
    from v3.flex1.experiment import blend_semantic_to_flex1_control

    n = Flex1ControlVector.canonical_neutral()
    jaw_open = matrix_to_rotation_6d_np(euler_xyz_to_matrix_np(math.radians(20.0), 0.0, 0.0))
    open_c = Flex1ControlVector(
        exp=n.exp,
        left_eye_6d=n.left_eye_6d,
        right_eye_6d=n.right_eye_6d,
        eyelids=n.eyelids,
        neck_6d=IDENTITY_ROT_6D,
        jaw_6d=jaw_open,
        head_rot_6d=IDENTITY_ROT_6D,
        head_trans=np.zeros(3, dtype=np.float32),
    )
    blink_c = Flex1ControlVector(
        exp=n.exp,
        left_eye_6d=n.left_eye_6d,
        right_eye_6d=n.right_eye_6d,
        eyelids=np.array([1.0, 1.0], dtype=np.float32),
        neck_6d=IDENTITY_ROT_6D,
        jaw_6d=IDENTITY_ROT_6D,
        head_rot_6d=IDENTITY_ROT_6D,
        head_trans=np.zeros(3, dtype=np.float32),
    )
    gaze_r = Flex1ControlVector(
        exp=n.exp,
        left_eye_6d=matrix_to_rotation_6d_np(euler_xyz_to_matrix_np(0.0, math.radians(18.0), 0.0)),
        right_eye_6d=matrix_to_rotation_6d_np(euler_xyz_to_matrix_np(0.0, math.radians(18.0), 0.0)),
        eyelids=n.eyelids,
        neck_6d=IDENTITY_ROT_6D,
        jaw_6d=IDENTITY_ROT_6D,
        head_rot_6d=IDENTITY_ROT_6D,
        head_trans=np.zeros(3, dtype=np.float32),
    )
    basis = {
        "neutral": n,
        "seal": n,
        "open": open_c,
        "round": n,
        "smile": n,
        "blink": blink_c,
        "gaze_right": gaze_r,
        "gaze_left": n,
    }

    # Seal must strongly suppress jaw opening; global pose remains canonical identity
    out_open = blend_semantic_to_flex1_control({"jaw": 0.8, "seal": 0.0}, basis)
    out_sealed = blend_semantic_to_flex1_control({"jaw": 0.8, "seal": 0.32}, basis)
    assert out_open.jaw_angle_deg() > 15.0
    assert out_sealed.jaw_angle_deg() < 4.0
    assert out_sealed.head_pose_angle_deg() < 1e-4

    # Full blink must attenuate gaze to neutral
    out_blink_gaze = blend_semantic_to_flex1_control({"blink_l": 1.0, "blink_r": 1.0, "gaze_x": 1.0}, basis)
    assert np.allclose(out_blink_gaze.left_eye_6d, IDENTITY_ROT_6D, atol=1e-5)
    assert float(out_blink_gaze.eyelids[0]) > 0.99
