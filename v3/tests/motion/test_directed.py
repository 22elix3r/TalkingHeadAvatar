"""The offline acting studies keep authored contacts and a continuous head track."""

import numpy as np
import pytest

from v3.motion.directed import B_LINES, build_take, pilot_retake, assemble_wav
from v3.portrait.contracts import VIDEO_FPS


@pytest.mark.parametrize("make_track, count", [(build_take, 368), (pilot_retake, 192)])
def test_directed_motion_bounds(make_track, count):
    states = make_track()
    assert [s.frame_id for s in states] == list(range(count))
    angles = np.array([(s.yaw_deg, s.pitch_deg, s.roll_deg) for s in states])
    assert np.abs(angles).max() < 3
    assert np.abs(np.diff(angles, axis=0)).max() * VIDEO_FPS < 8
    assert np.abs(np.diff(angles, n=2, axis=0)).max() * VIDEO_FPS**2 < 100
    controls = np.array([s.control_array() for s in states])
    assert np.abs(np.diff(controls, axis=0)).max() <= 12 / VIDEO_FPS
    jaw = np.array([s.controls["jaw"] for s in states])
    np.testing.assert_allclose(jaw[[0, -1]], 0, atol=1e-8)
    assert jaw.max() > 0.3
    assert np.abs(np.diff(jaw)).max() < 0.21


def test_b_contacts_and_pause():
    states = build_take()
    for offset, _, _, score in B_LINES:
        for t in score["contacts"]:
            ctrl = states[int((t + offset) * VIDEO_FPS)].controls
            assert ctrl["jaw"] < 0.01
            assert ctrl["seal"] > 0.28
    assert max(s.controls["jaw"] for s in states[155:168]) < 1e-5


def test_never_apply_b_timing_to_a_different_recording(tmp_path):
    (tmp_path / B_LINES[0][1]).write_bytes(b"different")
    with pytest.raises(ValueError, match="realign"):
        assemble_wav(tmp_path, tmp_path / "out.wav")


def test_expressive_take_preserves_timing_and_varies_the_upper_face():
    original = build_take()
    revised = build_take(expressive=True)
    assert [s.frame_id for s in revised] == [s.frame_id for s in original]
    for before, after in zip(original, revised, strict=True):
        assert after.controls["seal"] == before.controls["seal"]
        if before.controls["jaw"] < 0.005:
            assert after.controls["jaw"] < 0.01
    assert 0.6 < max(s.controls["jaw"] for s in revised) < 0.75
    assert revised[60].controls["brow_raise"] > 0.6
    assert revised[142].controls["squint"] > 0.3
    assert revised[249].controls["brow_furrow"] > 0.35
    angles = np.array([(s.yaw_deg, s.pitch_deg, s.roll_deg) for s in revised])
    assert np.abs(angles).max() < 4
    assert np.abs(np.diff(angles, axis=0)).max() * VIDEO_FPS < 15
    assert np.abs(np.diff(angles, n=2, axis=0)).max() * VIDEO_FPS**2 < 240
    controls = np.array([s.control_array() for s in revised])
    assert np.abs(np.diff(controls, axis=0)).max() <= 12 / VIDEO_FPS
