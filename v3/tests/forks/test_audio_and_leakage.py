"""CPU unit tests for 48 kHz causal cutoffs, resampling leakage accounting, and shifted-boundary schedules."""

from __future__ import annotations

import numpy as np
import pytest

from v3.flashhead.probe import FRESH, HISTORY, STEP, TICK, audio_windows
from v3.forks.audio import (
    BranchAudioSpec,
    build_branch_audio,
    build_group_window_16k,
    build_shifted_audio,
    classify_frame_causality,
    extract_branch_history_16k,
    pad_audio_16k_for_windows,
    resample_48k_to_16k,
)
from v3.forks.constants import (
    DECIMATION_FACTOR,
    HISTORY_PREFIX_16K,
    PERMITTED_LEAD_SAMPLES_48K,
    RESAMPLE_POLY_HALF_LEN_16K,
    TICK_16K,
)


def _synthetic_speech_48k(num_samples: int = 588_800, seed: int = 123) -> np.ndarray:
    """Deterministic multi-tone synthetic speech-like signal (no private audio)."""
    rng = np.random.default_rng(seed)
    t = np.arange(num_samples, dtype=np.float64) / 48_000.0
    env = 0.25 + 0.15 * np.sin(2.0 * np.pi * 2.3 * t)
    sig = env * (
        0.5 * np.sin(2.0 * np.pi * 210.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 640.0 * t + 0.4)
        + 0.2 * rng.standard_normal(num_samples)
    )
    # Match B master's leading digital silence (first 0.5 s = 24,000 samples).
    sig[:24_000] = 0.0
    # Quantize through int16 round-trip like a 48 kHz 16-bit WAV.
    q = np.clip(np.rint(sig * 32768.0), -32768, 32767).astype(np.int16)
    return (q.astype(np.float32) / 32768.0).copy()


@pytest.mark.parametrize("samples", [FRESH * TICK, FRESH * TICK * 3 + 1234, 588_800])
def test_group_windows_match_flashhead_probe_bit_exact(samples: int):
    pcm = _synthetic_speech_48k(samples)
    a16 = resample_48k_to_16k(pcm)
    padded = pad_audio_16k_for_windows(a16)
    probe_windows = list(audio_windows(pcm))
    for g, (first_frame, _, probe_win) in enumerate(probe_windows):
        assert first_frame == g * FRESH
        fork_win = build_group_window_16k(padded, g)
        assert fork_win.shape == (HISTORY,)
        np.testing.assert_array_equal(fork_win, probe_win)


@pytest.mark.parametrize("mod3_offset", [0, 1, 2])
@pytest.mark.parametrize("fade_samples", [0, 240])
def test_sample_accurate_causal_cutoffs_for_all_interventions(
    mod3_offset: int, fade_samples: int
):
    pcm = _synthetic_speech_48k()
    base_16k = resample_48k_to_16k(pcm)
    padded_16k = pad_audio_16k_for_windows(base_16k)
    branch_group = 2
    post_groups = 1
    branch_s48 = branch_group * FRESH * TICK
    # Sub-frame cutoff inside group 2, testing mod-3 remainders 0, 1, and 2.
    cutoff_s48 = branch_s48 + 10 * TICK + 510 + mod3_offset
    donor_start_48k = 191 * TICK

    snap_prefix_16k, snap_history_16k = extract_branch_history_16k(
        base_16k, padded_16k, branch_group
    )
    assert len(snap_history_16k) == HISTORY_PREFIX_16K

    for cond in ("continue", "controlled_stop", "different_suffix"):
        spec = BranchAudioSpec(
            speech_condition=cond,  # type: ignore[arg-type]
            branch_group=branch_group,
            post_groups=post_groups,
            cutoff_sample_48k=cutoff_s48,
            donor_start_48k=donor_start_48k if cond == "different_suffix" else None,
            stop_fade_samples_48k=fade_samples,
            splice_fade_samples_48k=fade_samples,
        )
        prep = build_branch_audio(
            pcm,
            baseline_audio_16k=base_16k,
            snapshot_prefix_audio_16k=snap_prefix_16k,
            snapshot_audio_history_16k=snap_history_16k,
            spec=spec,
        )

        # Strict 48 kHz causality: bit-exact before cutoff_s48.
        np.testing.assert_array_equal(prep.pcm_48k[:cutoff_s48], pcm[:cutoff_s48])
        assert prep.leakage.measured["pcm_48k_pre_cutoff_exact_match"] is True
        assert prep.leakage.measured["pre_branch_history_exact_match"] is True
        assert prep.leakage.estimated["evidence_status"] == "estimated"
        assert prep.leakage.measured["evidence_status"] == "measured"
        assert prep.leakage.estimated["cutoff_mod3_remainder"] == mod3_offset

        if cond == "continue":
            assert prep.leakage.measured["pcm_48k_first_diff_sample"] is None
            assert prep.leakage.measured["effective_16k_first_diff_sample"] is None
            assert prep.leakage.measured["measured_pre_cutoff_leakage_samples_16k"] == 0
            assert prep.post_group_windows[0]["matches_baseline_window"] is True
        else:
            first_48 = prep.leakage.measured["pcm_48k_first_diff_sample"]
            assert first_48 is not None and first_48 >= cutoff_s48
            assert prep.leakage.measured["within_theoretical_fir_bound"] is True
            assert (
                prep.leakage.measured["measured_pre_cutoff_leakage_samples_16k"]
                <= RESAMPLE_POLY_HALF_LEN_16K
            )
            assert prep.post_group_windows[0]["matches_baseline_window"] is False
            if cond == "controlled_stop":
                assert np.all(prep.pcm_48k[cutoff_s48 + fade_samples :] == 0.0)
            if cond == "different_suffix":
                assert prep.donor_range_48k is not None
                assert prep.donor_rms is not None and prep.donor_rms > 0.0
                # Pure donor section after optional crossfade matches donor slice bit-for-bit.
                check_len = 5000
                np.testing.assert_array_equal(
                    prep.pcm_48k[cutoff_s48 + fade_samples : cutoff_s48 + fade_samples + check_len],
                    pcm[donor_start_48k + fade_samples : donor_start_48k + fade_samples + check_len],
                )


def test_resampling_leakage_and_frozen_pre_branch_history_guard():
    pcm = _synthetic_speech_48k()
    base_16k = resample_48k_to_16k(pcm)
    padded_16k = pad_audio_16k_for_windows(base_16k)
    branch_group = 2
    branch_s48 = branch_group * FRESH * TICK
    branch_s16 = branch_group * STEP
    snap_prefix_16k, snap_history_16k = extract_branch_history_16k(
        base_16k, padded_16k, branch_group
    )

    # 1. Inside-group cutoff (well past FIR half-length of 30 samples):
    # Pre-branch history is naturally unaffected, while inside-group pre-cutoff leakage is measured (~10 samples).
    interior_cutoff = branch_s48 + 10 * TICK
    prep_interior = build_branch_audio(
        pcm,
        baseline_audio_16k=base_16k,
        snapshot_prefix_audio_16k=snap_prefix_16k,
        snapshot_audio_history_16k=snap_history_16k,
        spec=BranchAudioSpec(
            speech_condition="controlled_stop",
            branch_group=branch_group,
            post_groups=1,
            cutoff_sample_48k=interior_cutoff,
            stop_fade_samples_48k=0,
        ),
    )
    assert prep_interior.leakage.estimated["theoretical_unfrozen_crosses_branch_boundary"] is False
    assert prep_interior.leakage.measured["pre_branch_unfrozen_diff_samples_16k"] == 0
    assert 1 <= prep_interior.leakage.measured["measured_pre_cutoff_leakage_samples_16k"] <= 10
    assert (
        prep_interior.leakage.measured["measured_pre_cutoff_leakage_48k_equiv"]
        == prep_interior.leakage.measured["measured_pre_cutoff_leakage_samples_16k"]
        * DECIMATION_FACTOR
    )

    # 2. Boundary cutoff RIGHT AT branch_sample_48k (offset = 0):
    # Unfrozen resample_poly WOULD leak <= 10 samples before branch_sample_16k; frozen history blocks it
    # and explicitly reports pre_branch_unfrozen_diff_samples_16k > 0.
    prep_edge = build_branch_audio(
        pcm,
        baseline_audio_16k=base_16k,
        snapshot_prefix_audio_16k=snap_prefix_16k,
        snapshot_audio_history_16k=snap_history_16k,
        spec=BranchAudioSpec(
            speech_condition="controlled_stop",
            branch_group=branch_group,
            post_groups=1,
            cutoff_sample_48k=branch_s48,
            stop_fade_samples_48k=0,
        ),
    )
    assert prep_edge.leakage.estimated["theoretical_unfrozen_crosses_branch_boundary"] is True
    assert 1 <= prep_edge.leakage.measured["pre_branch_unfrozen_diff_samples_16k"] <= 10
    assert prep_edge.leakage.measured["pre_branch_unfrozen_max_abs_diff_16k"] > 0.0
    assert prep_edge.leakage.measured["pre_branch_history_exact_match"] is True
    assert prep_edge.leakage.measured["effective_16k_first_diff_sample"] >= branch_s16
    np.testing.assert_array_equal(prep_edge.effective_audio_16k[:branch_s16], snap_prefix_16k)


def test_different_suffix_validation_rejects_overlap_and_short_donor():
    pcm = _synthetic_speech_48k()
    base_16k = resample_48k_to_16k(pcm)
    padded_16k = pad_audio_16k_for_windows(base_16k)
    branch_group = 2
    branch_s48 = branch_group * FRESH * TICK
    cutoff_s48 = branch_s48 + 10 * TICK
    snap_prefix_16k, snap_history_16k = extract_branch_history_16k(
        base_16k, padded_16k, branch_group
    )

    # Overlapping donor slice must be rejected.
    with pytest.raises(ValueError, match="overlaps target suffix"):
        build_branch_audio(
            pcm,
            baseline_audio_16k=base_16k,
            snapshot_prefix_audio_16k=snap_prefix_16k,
            snapshot_audio_history_16k=snap_history_16k,
            spec=BranchAudioSpec(
                speech_condition="different_suffix",
                branch_group=branch_group,
                post_groups=1,
                cutoff_sample_48k=cutoff_s48,
                donor_start_48k=cutoff_s48 + TICK,
            ),
        )

    # Donor too close to EOF to cover rendered suffix + FIR margin must be rejected.
    with pytest.raises(ValueError, match="lacks"):
        build_branch_audio(
            pcm,
            baseline_audio_16k=base_16k,
            snapshot_prefix_audio_16k=snap_prefix_16k,
            snapshot_audio_history_16k=snap_history_16k,
            spec=BranchAudioSpec(
                speech_condition="different_suffix",
                branch_group=branch_group,
                post_groups=1,
                cutoff_sample_48k=cutoff_s48,
                donor_start_48k=len(pcm) - 1000,
            ),
        )


def test_causality_zone_classification_exact_80ms_boundary():
    branch_frame = 56
    # Frame-aligned cutoff at frame 66 (126,720):
    # permitted lead = 80 ms = 3,840 samples = 2 frames -> frames 64, 65 are within_permitted_lead.
    cutoff_aligned = 66 * TICK
    assert (
        classify_frame_causality(55, branch_frame=branch_frame, cutoff_sample_48k=cutoff_aligned)
        == "pre_branch"
    )
    assert (
        classify_frame_causality(63, branch_frame=branch_frame, cutoff_sample_48k=cutoff_aligned)
        == "pre_permitted_lead"
    )
    assert (
        classify_frame_causality(64, branch_frame=branch_frame, cutoff_sample_48k=cutoff_aligned)
        == "within_permitted_lead"
    )
    assert (
        classify_frame_causality(65, branch_frame=branch_frame, cutoff_sample_48k=cutoff_aligned)
        == "within_permitted_lead"
    )
    assert (
        classify_frame_causality(66, branch_frame=branch_frame, cutoff_sample_48k=cutoff_aligned)
        == "post_cutoff"
    )

    # Sub-frame cutoff mid-frame 66 (66 * 1920 + 960):
    # Frame 66 straddles cutoff; lead start = 66*1920 + 960 - 3840 = 64*1920 + 960 -> frame 64 end (65*1920) > lead_start!
    cutoff_sub = 66 * TICK + 960
    assert (
        classify_frame_causality(63, branch_frame=branch_frame, cutoff_sample_48k=cutoff_sub)
        == "pre_permitted_lead"
    )
    assert (
        classify_frame_causality(64, branch_frame=branch_frame, cutoff_sample_48k=cutoff_sub)
        == "within_permitted_lead"
    )
    assert (
        classify_frame_causality(66, branch_frame=branch_frame, cutoff_sample_48k=cutoff_sub)
        == "straddling_cutoff"
    )
    assert (
        classify_frame_causality(67, branch_frame=branch_frame, cutoff_sample_48k=cutoff_sub)
        == "post_cutoff"
    )
    assert PERMITTED_LEAD_SAMPLES_48K == 3_840


def test_shifted_audio_plan_shift_invariance_and_boundary_map():
    pcm = _synthetic_speech_48k(588_800)
    plan0 = build_shifted_audio(pcm, lead_pad_frames=0, end_frame=280, focus_range=(252, 254))
    plan7 = build_shifted_audio(pcm, lead_pad_frames=7, end_frame=280, focus_range=(252, 254))
    plan14 = build_shifted_audio(pcm, lead_pad_frames=14, end_frame=280, focus_range=(252, 254))

    for p, expected_in_group_252, expected_groups in (
        (plan0, 0, 10),
        (plan7, 7, 11),
        (plan14, 14, 11),
    ):
        assert p.num_groups == expected_groups
        assert p.lead_pad_samples_48k == p.lead_pad_frames * TICK
        assert p.lead_pad_samples_16k == p.lead_pad_frames * TICK_16K
        assert p.shift_invariance["aligned_16k_exact_match"] is True
        assert p.shift_invariance["aligned_16k_max_abs_diff"] == 0.0
        # Because leading 0.5 s is digital silence (like B master), no pre-ringing into lead pad.
        assert p.shift_invariance["lead_pad_16k_nonzero_samples"] == 0
        assert p.trimmed_leading_frames == p.lead_pad_frames
        assert p.generated_shifted_frames - p.trimmed_leading_frames - p.trimmed_trailing_frames == 280
        # Mux PCM is identical unshifted original B master across all offsets!
        assert p.mux_pcm_48k_sha256 == plan0.mux_pcm_48k_sha256

        pos252 = [
            row for row in p.boundary_map["focus_margin_positions"] if row["orig_frame"] == 252
        ][0]
        assert pos252["in_group_index"] == expected_in_group_252
        assert pos252["is_group_boundary"] is (expected_in_group_252 == 0)
        assert pos252["shifted_frame"] == 252 + p.lead_pad_frames
