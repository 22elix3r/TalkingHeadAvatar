"""CPU invariants for the fixed-identity offline FLEX-1 call probe."""

import numpy as np
import torch

from v3.flex1.call_probe import anchor_neck, direct, resize_camera, solve_brows
from v3.flex1.controls import Flex1ControlVector, build_calibrated_orbit_camera
from v3.motion.directed import build_take


def test_camera_supersampling_preserves_pose_and_framing():
    camera = build_calibrated_orbit_camera(yaw_deg=8, pitch_deg=2)
    high = resize_camera(camera, 1270)
    np.testing.assert_array_equal(high.cam2world_opencv, camera.cam2world_opencv)
    np.testing.assert_allclose(
        high.intrinsics_normalized, camera.intrinsics_normalized, atol=1e-6
    )


def test_neck_anchor_in_camera_space_leaves_chin_mobile():
    base = build_calibrated_orbit_camera()
    turn = build_calibrated_orbit_camera(base_camera=base, yaw_deg=9, roll_deg=3)
    pixels = np.array([[256.0, 420.0, 1.0], [334.0, 406.0, 1.0], [256.0, 244.0, 1.0]])
    xyz = pixels @ np.linalg.inv(base.intrinsics_px).T
    rest = torch.tensor(
        xyz @ base.cam2world_opencv[:3, :3].T + base.cam2world_opencv[:3, 3]
    )[None]
    posed = rest + 0.003
    out = anchor_neck(posed, rest, turn, base)
    torch.testing.assert_close(out[:, [0, 2]], posed[:, [0, 2]])
    np.testing.assert_allclose(
        turn.project_points(out[0, 1:].numpy())[0], pixels[1, :2], atol=1e-3
    )


def test_weak_brow_axes_are_regularized():
    jac = np.zeros((12, 100))
    jac[0, 1] = 1e-8
    jac[1, 2] = 3
    response = solve_brows(jac)
    assert abs(response[1]) < 1e-6 and 0 < response[2] < 10 / 3


def test_expression_lift_does_not_replace_jaw_or_rotate_head():
    c = build_take(expressive=True)[60].controls
    neutral = Flex1ControlVector.canonical_neutral()
    bank = dict.fromkeys(
        ["neutral", "seal", "open", "smile", "round", "blink"], neutral
    )
    brow = np.ones(100, dtype=np.float32)
    a = direct(c, bank, brow, [4, 1, 0])
    b = direct(
        {**c, "brow_raise": 0.0, "brow_furrow": 0.0, "blink_l": 1.0},
        bank,
        brow,
        [4, 1, 0],
    )
    assert np.linalg.norm(a.exp - b.exp) > 0 and b.eyelids[0] == 1
    assert a.head_pose_angle_deg() == 0 and a.neck_angle_deg() == 0
    np.testing.assert_array_equal(a.jaw_6d, b.jaw_6d)
