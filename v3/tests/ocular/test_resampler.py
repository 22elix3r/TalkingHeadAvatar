"""Synthetic CPU unit tests for exact integer 48 kHz 25 Hz -> 30 Hz Hermite resampling."""

from __future__ import annotations

import math

import numpy as np
import pytest

from v3.ocular.contracts import (
    NATIVE_TICK_48K,
    OcularGeometryConfig,
    RENDER_FPS_30,
    RENDER_TICK_48K,
)
from v3.ocular.controller import OcularController
from v3.ocular.geometry import eye_centers_head_m
from v3.ocular.resampler import StreamingResampler25To30, resample_track_25_to_30
from v3.tests.ocular.test_controller import make_obs


def test_exact_48k_cadence_25hz_to_30hz_no_repeated_frames_and_padding_trim() -> None:
    ctrl = OcularController()
    # 5 native 25 Hz frames = 9,600 samples = EXACTLY 6 frames at 30 Hz (1,600 samples each)
    obs = [make_obs(i, yaw_deg=float(i) * 1.2) for i in range(5)]
    samples_25 = ctrl.process_sequence(obs)
    samples_30 = resample_track_25_to_30(samples_25)

    assert len(samples_30) == 6
    for m, s in enumerate(samples_30):
        assert s.cadence_hz == RENDER_FPS_30
        assert s.first_sample_48k == m * RENDER_TICK_48K
        assert s.end_sample_48k == (m + 1) * RENDER_TICK_48K
        assert s.center_sample_48k == m * RENDER_TICK_48K + RENDER_TICK_48K // 2
        assert s.valid_samples_48k == RENDER_TICK_48K
        assert s.resample is not None
        assert s.resample.source_rate_hz == 25

    # Distinct interpolated motion across interior 30 Hz frames (never duplicated frames!)
    yaws = [s.corrected.version_yaw_rad for s in samples_30]
    assert len(set(round(y, 7) for y in yaws[1:5])) == 4

    # 307 frames at 25 Hz with 640 padded samples (like b_77_512) -> exact 368 frames at 30 Hz!
    ctrl_b = OcularController()
    obs_b = [make_obs(i) for i in range(307)]
    s25_b = ctrl_b.process_sequence(obs_b)
    s30_b = resample_track_25_to_30(
        s25_b, total_valid_samples_48k=307 * NATIVE_TICK_48K - 640
    )
    assert len(s30_b) == 368
    assert s30_b[-1].end_sample_48k == 588800
    assert s30_b[-1].valid_samples_48k == RENDER_TICK_48K


def test_hermite_resampler_has_zero_overshoot_and_exact_3d_binocular_rays() -> None:
    cfg = OcularGeometryConfig()
    ctrl = OcularController()
    # Combine a fast saccade AND a crisp blink
    obs = []
    for i in range(20):
        cl = 0.0 if i < 6 or i > 10 else (0.96 if i in (7, 8) else 0.55)
        yaw = -8.0 if i < 12 else +8.0
        obs.append(make_obs(i, closure=cl, yaw_deg=yaw, pitch_deg=3.0))
    s25 = ctrl.process_sequence(obs)
    s30 = resample_track_25_to_30(s25, geometry=cfg)

    left_c, right_c = eye_centers_head_m(cfg)
    max_25_cl = max(s.corrected.left_lid_closure for s in s25)
    min_25_cl = min(s.corrected.left_lid_closure for s in s25)
    max_25_yaw = max(s.corrected.version_yaw_rad for s in s25)
    min_25_yaw = min(s.corrected.version_yaw_rad for s in s25)

    for s in s30:
        c = s.corrected
        # Strictly no overshoot past native bounds
        assert min_25_cl - 1e-9 <= c.left_lid_closure <= max_25_cl + 1e-9
        assert min_25_yaw - 1e-9 <= c.version_yaw_rad <= max_25_yaw + 1e-9
        # Exact 3D binocular ray intersection at every 30 Hz sample
        fix = np.array(c.fixation_point_head_m)
        ul = np.array(c.left_gaze_vec_head)
        ur = np.array(c.right_gaze_vec_head)
        np.testing.assert_allclose(left_c + np.linalg.norm(fix - left_c) * ul, fix, atol=1e-7)
        np.testing.assert_allclose(right_c + np.linalg.norm(fix - right_c) * ur, fix, atol=1e-7)
        # Raw occluded iris must stay None on every 30 Hz frame touching an occluded native bracket
        if s.raw.left_iris_occluded:
            assert s.raw.left_gaze_yaw_rad is None
            assert s.raw.version_yaw_rad is None


def test_resampler_prohibits_interpolation_across_explicit_discontinuity() -> None:
    ctrl = OcularController()
    obs = [
        make_obs(0, yaw_deg=-10.0),
        make_obs(1, yaw_deg=-10.0),
        make_obs(2, yaw_deg=+10.0, discontinuity=True),
        make_obs(3, yaw_deg=+10.0),
    ]
    s25 = ctrl.process_sequence(obs)
    s30 = resample_track_25_to_30(s25)

    disc_samples = [
        s for s in s30 if s.resample and s.resample.interpolation_method == "hold_discontinuity_boundary"
    ]
    assert disc_samples, "Expected discontinuity boundary to disable cross-boundary interpolation"
    for s in disc_samples:
        # Must snap strictly to left or right side, never an artificial halfway blend!
        yaw_deg = math.degrees(s.corrected.version_yaw_rad)
        assert abs(yaw_deg - (-10.0)) < 0.2 or abs(yaw_deg - (+10.0)) < 0.2


def test_streaming_resampler_matches_batch_resampler_and_skips_stale_epochs() -> None:
    ctrl = OcularController()
    obs = [
        make_obs(0, yaw_deg=-4.0, epoch=0),
        make_obs(1, yaw_deg=-2.0, epoch=0),
        make_obs(2, yaw_deg=0.0, epoch=0),
        make_obs(3, yaw_deg=4.0, epoch=1),
        make_obs(4, yaw_deg=6.0, epoch=1),
    ]
    s25 = []
    for idx, o in enumerate(obs):
        if idx == 3:
            ctrl.cancel_speech(new_epoch=1, cutoff_sample_48k=o.first_sample_48k)
            # Inject a stale epoch-0 frame right after cancellation
            s25.append(ctrl.step(make_obs(3, yaw_deg=-25.0, epoch=0)))
        s25.append(ctrl.step(o))

    batch_30 = resample_track_25_to_30(s25)

    streamer = StreamingResampler25To30()
    stream_30 = []
    for item in s25:
        stream_30.extend(streamer.push(item))
    stream_30.extend(streamer.flush())

    assert len(stream_30) == len(batch_30) == 6
    for a, b in zip(stream_30, batch_30, strict=True):
        assert a.first_sample_48k == b.first_sample_48k
        assert a.end_sample_48k == b.end_sample_48k
        assert a.epoch == b.epoch
        assert a.corrected.version_yaw_rad == pytest.approx(b.corrected.version_yaw_rad, abs=1e-9)
        assert a.corrected.left_lid_closure == pytest.approx(b.corrected.left_lid_closure, abs=1e-9)
        assert a.outcome == "ok"
