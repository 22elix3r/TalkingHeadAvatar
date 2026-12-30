"""Unit tests for the V3.5 shared 76-D causal control contract and legacy adapters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from v3.character_intake.contracts import (
    CONTROL_DIM_76D,
    EXP_IDX_BROW_INNER_UP,
    EXP_IDX_CHEEK_SQUINT_LEFT,
    EXP_IDX_CHEEK_SQUINT_RIGHT,
    EXP_IDX_LABIODENTAL_FV,
    EXP_IDX_LIP_ROUND_U,
    EXP_IDX_LIP_SPREAD_PHONETIC,
    IDENTITY_ROT_6D,
    SAMPLES_PER_FRAME,
    ControlContractError,
    ControlFrame76D,
    ControlSequence76D,
    adapt_76d_to_flex1,
    adapt_76d_to_liveportrait,
    adapt_76d_to_uika,
)
from v3.portrait.contracts import ALL_CONTROL_NAMES


def _sample_frame(frame_id: int = 0, **overrides) -> ControlFrame76D:
    kwargs = dict(
        frame_id=frame_id,
        pts_48k=frame_id * SAMPLES_PER_FRAME,
        character_revision="char-v35-test",
        epoch=1,
        beat_tag="C0",
        flame_exp=np.linspace(-0.2, 0.2, 50, dtype=np.float32),
        jaw_pose=np.array([0.22, 0.01, 0.05], dtype=np.float32),
        head_neck_pose=np.array([8.0, -3.0, 12.5, 3.0, -1.0, 5.0], dtype=np.float32),
        shoulder_collar=np.array([2.0, 4.0, 0.05, 0.01, 0.1, 0.25], dtype=np.float32),
        binocular_gaze=np.array([-5.0, 2.0, -6.0, 2.0], dtype=np.float32),
        eyelids=np.array([0.15, 0.20], dtype=np.float32),
        oral_interior=np.array([0.3, 0.4, 0.0], dtype=np.float32),
        affect_expressiveness=np.array([0.65, 1.0], dtype=np.float32),
    )
    kwargs.update(overrides)
    return ControlFrame76D(**kwargs)


def test_76d_packing_and_jsonl_roundtrip(tmp_path: Path) -> None:
    f0 = _sample_frame(0)
    f1 = _sample_frame(1, epoch=2, interrupt_cut=True, beat_tag="C2")
    vec = f0.to_vector_76d()
    assert vec.shape == (CONTROL_DIM_76D,)
    assert f0.source_sample_start == 0
    assert f0.source_sample_end == 1600
    assert f1.source_sample_start == 1600
    assert f1.source_sample_end == 3200

    rebuilt = ControlFrame76D.from_vector_76d(
        vec,
        frame_id=f0.frame_id,
        pts_48k=f0.pts_48k,
        character_revision=f0.character_revision,
        basis_revision=f0.basis_revision,
    )
    np.testing.assert_allclose(rebuilt.to_vector_76d(), vec, atol=1e-6)

    seq = ControlSequence76D(frames=(f0, f1))
    out = tmp_path / "seq.jsonl"
    sha_saved = seq.save_jsonl(out)
    loaded = ControlSequence76D.load_jsonl(out)
    assert loaded.sha256() == sha_saved == seq.sha256()
    assert loaded.total_samples_48k == 3200
    np.testing.assert_allclose(loaded.to_matrix(), seq.to_matrix(), atol=1e-5)


def test_strict_validation_forbids_padding_truncation_and_bad_bounds() -> None:
    # Wrong expression dim (silent padding/truncation forbidden)
    with pytest.raises(ControlContractError):
        _sample_frame(flame_exp=np.zeros(49, dtype=np.float32))
    with pytest.raises(ControlContractError):
        _sample_frame(flame_exp=np.zeros(51, dtype=np.float32))

    # Wrong packed 76-D vector dim
    with pytest.raises(ControlContractError):
        ControlFrame76D.from_vector_76d(
            np.zeros(75, dtype=np.float32),
            frame_id=0,
            pts_48k=0,
            character_revision="c",
        )

    # Non-finite value rejected
    bad_exp = np.zeros(50, dtype=np.float32)
    bad_exp[3] = np.nan
    with pytest.raises(ControlContractError):
        _sample_frame(flame_exp=bad_exp)

    # Non-exact 48 kHz PTS rejected
    with pytest.raises(ControlContractError):
        _sample_frame(frame_id=1, pts_48k=1599)

    # ±14° roll is explicitly supported; ±15° rejected
    ok_roll = _sample_frame(
        head_neck_pose=np.array([0.0, 0.0, -14.0, 0.0, 0.0, -5.0], dtype=np.float32)
    )
    assert float(ok_roll.head_neck_pose[2]) == -14.0
    with pytest.raises(ControlContractError):
        _sample_frame(
            head_neck_pose=np.array([0.0, 0.0, 14.5, 0.0, 0.0, 0.0], dtype=np.float32)
        )

    # Regressing epoch rejected in sequence
    f0 = _sample_frame(0, epoch=2)
    f1 = _sample_frame(1, epoch=1)
    with pytest.raises(ControlContractError):
        ControlSequence76D(frames=(f0, f1))


def test_causal_velocities_have_zero_future_leakage() -> None:
    frames_a = tuple(
        _sample_frame(
            i,
            jaw_pose=np.array([0.05 * i, 0.0, 0.0], dtype=np.float32),
        )
        for i in range(6)
    )
    frames_b = list(frames_a)
    frames_b[4] = _sample_frame(4, jaw_pose=np.array([0.45, 0.0, 0.0], dtype=np.float32))
    frames_b[5] = _sample_frame(5, jaw_pose=np.array([0.0, 0.0, 0.0], dtype=np.float32))

    va = ControlSequence76D(frames=frames_a).compute_causal_velocities()
    vb = ControlSequence76D(frames=tuple(frames_b)).compute_causal_velocities()

    # Frames 0..3 must be bit-identical despite mutating frames 4..5
    np.testing.assert_array_equal(va[:4], vb[:4])
    assert not np.allclose(va[4], vb[4])


def test_legacy_adapters_flex1_uika_and_liveportrait() -> None:
    fe = np.zeros(50, dtype=np.float32)
    fe[EXP_IDX_LIP_SPREAD_PHONETIC] = 0.4
    fe[EXP_IDX_LIP_ROUND_U] = 0.2
    fe[EXP_IDX_LABIODENTAL_FV] = 0.1
    fe[EXP_IDX_CHEEK_SQUINT_LEFT] = 0.5
    fe[EXP_IDX_CHEEK_SQUINT_RIGHT] = 0.5
    fe[EXP_IDX_BROW_INNER_UP] = 0.6

    frame_open = _sample_frame(0, flame_exp=fe, oral_interior=np.array([0.0, 0.0, 0.0], dtype=np.float32))
    frame_seal = _sample_frame(0, flame_exp=fe, oral_interior=np.array([0.0, 0.0, 1.0], dtype=np.float32))

    # FLEX-1 adapter: exact 135-D, single-application pose, seal overrides jaw
    fl_cam = adapt_76d_to_flex1(frame_open, apply_head_pose_in_camera=True)
    assert fl_cam.vector_135.shape == (135,)
    assert np.all(np.isfinite(fl_cam.vector_135))
    assert fl_cam.explicit_flame_50_to_100_projection is True
    np.testing.assert_allclose(fl_cam.head_rot_6d, IDENTITY_ROT_6D, atol=1e-6)
    assert fl_cam.camera_roll_deg == pytest.approx(12.5)
    np.testing.assert_allclose(fl_cam.exp_100[:50], fe)
    np.testing.assert_allclose(fl_cam.exp_100[50:], np.zeros(50, dtype=np.float32))

    fl_head = adapt_76d_to_flex1(frame_open, apply_head_pose_in_camera=False)
    assert fl_head.camera_yaw_deg == 0.0 and fl_head.camera_roll_deg == 0.0
    assert not np.allclose(fl_head.head_rot_6d, IDENTITY_ROT_6D)

    fl_seal = adapt_76d_to_flex1(frame_seal)
    np.testing.assert_allclose(fl_seal.jaw_6d, IDENTITY_ROT_6D, atol=1e-6)

    # UIKA adapter: exact FLAME 2023 shapes, seal zeroes jaw
    u_open = adapt_76d_to_uika(frame_open)
    assert u_open.expr.shape == (100,)
    assert u_open.jaw_pose.shape == (3,)
    assert u_open.neck_pose.shape == (3,)
    assert u_open.eyes_pose.shape == (6,)
    assert u_open.global_pose.shape == (3,)
    assert float(u_open.jaw_pose[0]) == pytest.approx(0.22, abs=1e-5)

    u_seal = adapt_76d_to_uika(frame_seal)
    assert float(u_seal.jaw_pose[0]) == pytest.approx(0.0, abs=1e-6)

    # LivePortrait adapter: all 13 semantic control keys + optional legacy ±5° roll clamp
    lp_unclamped = adapt_76d_to_liveportrait(frame_open, clamp_legacy_roll_5deg=False)
    assert set(lp_unclamped["controls"].keys()) == set(ALL_CONTROL_NAMES)
    assert lp_unclamped["roll_deg"] == pytest.approx(12.5)
    assert lp_unclamped["controls"]["spread"] == pytest.approx(0.65)

    lp_clamped = adapt_76d_to_liveportrait(frame_open, clamp_legacy_roll_5deg=True)
    assert lp_clamped["roll_deg"] == pytest.approx(5.0)
