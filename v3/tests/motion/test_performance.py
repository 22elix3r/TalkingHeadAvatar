"""CPU contracts for the offline reference-performance study."""

import numpy as np
import pytest
import torch

from v3.motion.performance import (
    bound_pose,
    hybrid_tracks,
    motion_tracks,
    resample,
    speech_support,
)
from v3.portrait.contracts import KinematicLimits, VIDEO_FPS, SAMPLES_PER_FRAME
from v3.portrait.placement import SubjectPlacement, place_subject


def test_placement_moves_foreground_without_dragging_plate():
    y, x = torch.meshgrid(
        torch.arange(32).float(), torch.arange(60).float(), indexing="ij"
    )
    plate = (x / 60)[None, None].expand(1, 3, -1, -1)
    matte = torch.zeros_like(plate[:, :1])
    matte[:, :, 9:19, 11:21] = 1
    shot = matte * 0.85 + (1 - matte) * plate
    shifted, alpha = place_subject(
        shot, plate, matte, SubjectPlacement(15, 0, 1, 0), (x, y), (30, 16)
    )
    torch.testing.assert_close(alpha, torch.roll(matte, 15, dims=3))
    torch.testing.assert_close(shifted[:, :, :, :21], plate[:, :, :, :21])
    torch.testing.assert_close(
        shifted[:, :, 10:18, 27:35], torch.full((1, 3, 8, 8), 0.85)
    )
    with pytest.raises(ValueError):
        SubjectPlacement(np.nan, 0, 1, 0)


def test_pose_projection_is_local_and_preserves_timebase():
    pose = np.zeros((100, 3))
    pose[45:55] = [8, -4, 3]
    out = bound_pose(pose, KinematicLimits())
    assert out.shape == pose.shape
    assert (np.abs(np.diff(out, axis=0)) * VIDEO_FPS <= [45, 30, 25]).all()
    assert np.abs(np.diff(out, n=2, axis=0)).max() * VIDEO_FPS**2 <= 240
    np.testing.assert_allclose(out[:10], 0)
    np.testing.assert_allclose(out, out[::-1], atol=1e-6)
    with pytest.raises(ValueError):
        bound_pose(pose * np.nan, KinematicLimits())


def test_transfer_uses_closed_mouth_neutral_and_no_silent_opening():
    n = 550
    lm = np.zeros((n, 478, 2))
    lm[:, 263, 0] = 100
    lm[:, 291, 0] = 57
    lm[:, 159, 1] = lm[:, 386, 1] = 10
    data = dict(
        lm=lm,
        exp=np.ones((n, 63)),
        yaw=np.zeros(n),
        pitch=np.zeros(n),
        roll=np.zeros(n),
        scale=np.ones(n),
    )
    tracks = motion_tracks(data)
    sample = resample(tracks[0], np.arange(660) / 30)
    assert sample.shape == (660, 63)
    np.testing.assert_allclose(sample[:, 0], 0)
    pcm = np.zeros(368 * SAMPLES_PER_FRAME)
    np.testing.assert_array_equal(speech_support(pcm), 0)
    delta, pose, placement = hybrid_tracks(data, tracks, pcm)
    assert (
        delta.shape == (368, 63)
        and pose.shape == (368, 3)
        and placement.shape == (368, 4)
    )
    np.testing.assert_allclose(delta[155:165, 58], 0, atol=1e-5)
    lm[:, 14, 1] = 14
    with pytest.raises(ValueError, match="neutral"):
        motion_tracks(data)
