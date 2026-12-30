"""Pure-CPU offline unit tests for Stage 1C perf_data guards, QA filters, streaming, and models."""

from __future__ import annotations

import io
from pathlib import Path
import zipfile

import numpy as np
import pytest
import torch

from v3.perf_data.articulation import (
    CausalArticulatorNet,
    synthesize_kinematic_targets_from_alignment,
    verify_prefix_invariance_counterfactual,
)
from v3.perf_data.audio_features import (
    FEATURE_DIM,
    compute_bleed_db,
    compute_modal_gaze_stats,
    compute_vad_mouth_lag_ms,
    extract_causal_audio_features,
    suppress_cross_channel_bleed,
)
from v3.perf_data.dots_corpus import (
    NUM_PHONEME_CLASSES,
    build_train_sentences,
    ctc_viterbi_align,
    fallback_uniform_align,
    get_eval_sentences_clean,
    load_forbidden_texts,
    text_to_aligned_grapheme_classes,
)
from v3.perf_data.dualtalk import select_diverse_train_stems
from v3.perf_data.dyadic_cfm import (
    BFI2_DIM,
    MOTION_DIM,
    DyadicCFMDirector,
    apply_dyadic_kinematic_governor,
    build_condition_tensor,
    verify_dyadic_zero_future_causality,
)
from v3.perf_data.guards import (
    DiskGuardError,
    ProvenanceGuardError,
    SplitHygieneError,
    assert_disjoint_texts,
    assert_no_mp4,
    assert_train_only_split,
    assert_zero_nora_reuse,
    ensure_cache_budget,
    ensure_disk_headroom,
)
from v3.perf_data.seamless import evaluate_pair_qa, identify_bfi2_temperament_cohort


# ---------------------------------------------------------------------------
# 1. Disk, Split Hygiene, Zero-MP4, Disjoint Text, and Zero-Nora Guards
# ---------------------------------------------------------------------------


def test_disk_guard_aborts_below_threshold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("v3.perf_data.guards.free_disk_gib", lambda _p=".": 7.99)
    with pytest.raises(DiskGuardError, match="Hard disk guard triggered"):
        ensure_disk_headroom(tmp_path, min_free_gib=8.0)


def test_cache_budget_aborts_over_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "dummy.bin").write_bytes(b"x" * 2048)
    monkeypatch.setattr("v3.perf_data.guards.free_disk_gib", lambda _p=".": 20.0)
    with pytest.raises(DiskGuardError, match="Cache budget exceeded"):
        ensure_cache_budget(tmp_path, max_gib=1e-9, min_free_gib=8.0)


def test_split_hygiene_blocks_sealed_test_and_ood() -> None:
    assert_train_only_split("train/clip_001.npz", split="train")
    for bad in ("test.zip", "ood.zip", "https://hf.co/foo/test.zip", "foo/ood/bar", "dev"):
        with pytest.raises(SplitHygieneError):
            assert_train_only_split(bad)
    with pytest.raises(SplitHygieneError):
        assert_train_only_split("V00_S0001_I0001", split="test")


def test_zero_mp4_and_zero_nora_guards() -> None:
    assert_no_mp4("seamless_interaction/improvised/train/movement_v4/FAUValue/x.npy")
    with pytest.raises(ProvenanceGuardError):
        assert_no_mp4("seamless_interaction/improvised/train/video/x.mp4")
    with pytest.raises(ProvenanceGuardError):
        assert_no_mp4("https://dl.fbaipublicfiles.com/seamless_interaction/a/video/b.bin")

    assert_zero_nora_reuse("v3/.local/voice_audition/references/warm_grounded.wav")
    for bad in ("nora_clip.mp4", "v3/artifacts/performance/ref.npz", "dd7a3eb3b5eaa9d5.mp4"):
        with pytest.raises(ProvenanceGuardError):
            assert_zero_nora_reuse(bad)


def test_dots_corpus_sentences_strictly_disjoint_from_held_out() -> None:
    train = build_train_sentences()
    ev = get_eval_sentences_clean()
    forb = load_forbidden_texts()
    assert len(train) == 180
    assert len(ev) >= 30
    assert_disjoint_texts(train, forb + ev)
    assert_disjoint_texts(ev, forb + train)
    # Verify overlapping text is rejected
    with pytest.raises(ProvenanceGuardError):
        assert_disjoint_texts(["Bob packed my blue mug before Monday morning!"], forb)
    # Verify zero "nora" token anywhere in corpus
    for s in train + ev:
        assert "nora" not in s.lower()


# ---------------------------------------------------------------------------
# 2. QA Filters: Bleed, VAD-FAU Sync Lag, Validity, Gaze Parallax, BFI-2 Cohort
# ---------------------------------------------------------------------------


def test_bleed_and_suppression_filters() -> None:
    sr = 16_000
    rng = np.random.default_rng(7)
    t = np.arange(sr * 4, dtype=np.float32) / sr
    # Partner active in [0.5, 2.0] s, self active in [2.5, 3.8] s
    partner = np.zeros_like(t)
    partner[int(0.5 * sr) : int(2.0 * sr)] = 0.25 * np.sin(2 * np.pi * 220 * t[int(0.5 * sr) : int(2.0 * sr)])
    self_clean = np.zeros_like(t)
    self_clean[int(2.5 * sr) : int(3.8 * sr)] = 0.25 * np.sin(2 * np.pi * 310 * t[int(2.5 * sr) : int(3.8 * sr)])
    self_clean += 0.002 * rng.standard_normal(len(t)).astype(np.float32)  # ~ -40 dB floor
    self_leaky = self_clean + 0.35 * partner  # ~ -9 dB bleed!

    n50 = len(t) // 320
    pv = np.zeros(n50, dtype=bool)
    sv = np.zeros(n50, dtype=bool)
    pv[25:100] = True
    sv[125:190] = True

    b_clean = compute_bleed_db(self_clean, partner, sv, pv, sr)
    b_leaky = compute_bleed_db(self_leaky, partner, sv, pv, sr)
    assert b_clean["bleed_vs_partner_db"] < -25.0
    assert b_leaky["bleed_vs_partner_db"] > -12.0

    suppressed = suppress_cross_channel_bleed(self_leaky, partner, sv, pv, sr)
    b_after = compute_bleed_db(suppressed, partner, sv, pv, sr)
    assert b_after["bleed_vs_partner_db"] < b_leaky["bleed_vs_partner_db"] - 15.0


def test_vad_mouth_sync_lag_and_modal_gaze_qa() -> None:
    n = 600
    t = np.arange(n) / 30.0
    env = (np.sin(2 * np.pi * 0.8 * t) > 0.2).astype(np.float32)
    # 1 frame lag (33.3 ms) vs 4 frame lag (133.3 ms)
    m_good = np.roll(env, 1)
    m_bad = np.roll(env, 4)
    lag_good = compute_vad_mouth_lag_ms(env, m_good, fps=30.0)
    lag_bad = compute_vad_mouth_lag_ms(env, m_bad, fps=30.0)
    assert abs(lag_good["lag_ms"] - 33.333) < 1.0
    assert abs(lag_bad["lag_ms"] - 133.333) < 1.0

    # Modal gaze centering removes 15 deg parallax and preserves tight cluster std
    rng = np.random.default_rng(11)
    gaze = np.array([15.0, -4.0], dtype=np.float32)[None, :] + rng.normal(0.0, 1.8, size=(n, 2)).astype(np.float32)
    pv = np.ones(n, dtype=bool)
    valid = np.ones(n, dtype=bool)
    gs = compute_modal_gaze_stats(gaze, pv, valid)
    assert abs(gs["modal_az_deg"] - 15.0) < 0.5
    assert gs["cluster_std_deg"] < 6.0
    assert abs(float(np.median(gs["delta_gaze_deg"][:, 0]))) < 0.3

    qa_pass = evaluate_pair_qa(
        {"bleed_vs_partner_db": -28.0},
        {"bleed_vs_partner_db": -24.0},
        {"lag_ms": 0.0},
        {"lag_ms": -33.3},
        0.95,
        0.91,
        2.1,
        3.4,
    )
    assert qa_pass["passed"] is True
    qa_fail = evaluate_pair_qa(
        {"bleed_vs_partner_db": -12.0},
        {"bleed_vs_partner_db": -24.0},
        {"lag_ms": 100.0},
        {"lag_ms": 0.0},
        0.70,
        0.91,
        7.5,
        3.4,
    )
    assert qa_fail["passed"] is False
    assert set(qa_fail["fail_reasons"]) == {"bleed", "sync", "validity", "gaze_std"}


def test_bfi2_cohort_selection_finds_coherent_speakers() -> None:
    rows = []
    for i in range(16):
        rows.append(
            {
                "participant_ids": [f"P{2*i:03d}", f"P{2*i+1:03d}"],
                "bfi2": [
                    [3.3 + 0.03 * i, 4.1, 3.8, 2.0, 4.0],
                    [1.5, 2.0, 2.0, 4.5, 2.0],
                ],
            }
        )
    cohort = identify_bfi2_temperament_cohort(rows)
    assert cohort["cohort_speaker_count"] >= 10
    assert cohort["total_unique_bfi2_speakers"] == 32


# ---------------------------------------------------------------------------
# 3. HTTP-Range DualTalk Zip Member Selection & In-Memory Zip Streaming
# ---------------------------------------------------------------------------


def test_dualtalk_diverse_train_stem_selection_and_in_memory_zip() -> None:
    stems = [
        f"train/vid{v:02d}_sub_video_{k}_speaker1"
        for v in range(10)
        for k in range(5)
    ]
    sel = select_diverse_train_stems(stems, max_clips=12, max_per_video=2, seed=42)
    assert len(sel) == 12
    # Check max 2 clips per video ID
    counts: dict[str, int] = {}
    for s in sel:
        vid = s.split("/")[-1].split("_sub_video_")[0]
        counts[vid] = counts.get(vid, 0) + 1
    assert max(counts.values()) <= 2

    # Verify in-memory zipfile reading (same pattern used with fsspec HTTP Range)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        bio = io.BytesIO()
        np.savez(bio, exp=np.zeros((50, 50), dtype=np.float32), pose=np.zeros((50, 6), dtype=np.float32))
        zf.writestr("train/sample_speaker1.npz", bio.getvalue())
        zf.writestr("train/sample_speaker1.txt", "hello world")
    buf.seek(0)
    with zipfile.ZipFile(buf, "r") as zf:
        with np.load(io.BytesIO(zf.read("train/sample_speaker1.npz")), allow_pickle=False) as d:
            assert d["exp"].shape == (50, 50)
            assert d["pose"].shape == (50, 6)


# ---------------------------------------------------------------------------
# 4. Strict Causal Prefix-Invariance & CTC Alignment (P0.2)
# ---------------------------------------------------------------------------


def test_audio_feature_and_system_a_exact_zero_prefix_invariance() -> None:
    sr = 16_000
    rng = np.random.default_rng(99)
    wav_a = (0.2 * rng.standard_normal(sr * 3)).astype(np.float32)
    wav_b = (0.2 * rng.standard_normal(sr * 3)).astype(np.float32)

    # First check raw feature causality at cutoff = 1.60 s (frame 80)
    cut_s = 1.60
    cut_n = int(round(cut_s * sr))
    branch_2 = np.concatenate([wav_a[:cut_n], wav_b[cut_n:]])
    f1 = extract_causal_audio_features(wav_a, sr)["features"]
    f2 = extract_causal_audio_features(branch_2, sr)["features"]
    assert f1.shape[1] == FEATURE_DIM
    assert float(np.max(np.abs(f1[:79] - f2[:79]))) == 0.0
    assert float(np.max(np.abs(f1[81:] - f2[81:]))) > 0.1

    # Check System A exact 0.0 pre-80ms counterfactual prefix invariance!
    torch.manual_seed(0)
    for la_ms, use_ph in [(0, False), (40, False), (80, True)]:
        model = CausalArticulatorNet(lookahead_ms=la_ms, use_phonemes=use_ph, hidden_dim=32)
        cf = verify_prefix_invariance_counterfactual(model, wav_a, wav_b, sr, cutoff_s=cut_s)
        assert cf["exact_zero_prefix_invariance"] is True
        assert cf["max_abs_diff_pre_horizon"] == 0.0
        assert cf["max_abs_diff_post_cutoff"] > 1e-4


def test_ctc_viterbi_and_grapheme_viseme_mapping() -> None:
    s, cls = text_to_aligned_grapheme_classes("Phone bump five!")
    assert "P" in s and "B" in s and "M" in s and "F" in s and "V" in s
    # "PH" -> LABIODENTAL (2), not BILABIAL (1)!
    assert cls[0] == 2 and cls[1] == 2
    assert len(s) == len(cls)

    # Synthetic sharp CTC log-probs
    t_len, vocab_sz = 30, 10
    lp = np.full((t_len, vocab_sz), -5.0, dtype=np.float32)
    lp[:, 0] = -0.1  # blank default
    lp[5:7, 2] = -0.05
    lp[15:18, 4] = -0.05
    lp[24:26, 7] = -0.05
    spans = ctc_viterbi_align(lp, [2, 4, 7], blank_id=0)
    assert len(spans) == 3
    assert spans[0][1] <= 6 <= spans[0][2]
    assert spans[1][1] <= 16 <= spans[1][2]
    assert spans[2][1] <= 25 <= spans[2][2]

    # Target synthesis shapes
    af = np.zeros((40, FEATURE_DIM), dtype=np.float32)
    vad = np.ones(40, dtype=bool)
    ph_oh, _, _ = fallback_uniform_align("Pam bumped my map", vad)
    assert ph_oh.shape == (40, NUM_PHONEME_CLASSES)
    tgts = synthesize_kinematic_targets_from_alignment(af, vad, ph_oh)
    assert tgts["closure"].shape == (40,)
    assert tgts["closure"].sum() > 0


# ---------------------------------------------------------------------------
# 5. P0.3 Dyadic CFM 4-Step Budget, 0-ms Future Causality & Kinematic Governor
# ---------------------------------------------------------------------------


def test_dyadic_cfm_zero_future_causality_and_4step_budget() -> None:
    torch.manual_seed(42)
    model = DyadicCFMDirector(hidden_dim=32, persona_dim=16, num_steps=4)
    assert model.num_steps == 4

    rng = np.random.default_rng(123)
    c_a = build_condition_tensor(
        rng.standard_normal((120, FEATURE_DIM)).astype(np.float32),
        np.ones(120, dtype=bool),
        np.zeros(120, dtype=bool),
    )
    c_b = build_condition_tensor(
        rng.standard_normal((120, FEATURE_DIM)).astype(np.float32),
        np.zeros(120, dtype=bool),
        np.zeros(120, dtype=bool),
    )
    bfi = np.array([3.4, 4.2, 3.8, 2.0, 4.0], dtype=np.float32)
    assert bfi.shape == (BFI2_DIM,)

    res = verify_dyadic_zero_future_causality(model, c_a, c_b, bfi, cutoff_frame=60)
    assert res["exact_zero_future_causality"] is True
    assert res["max_abs_diff_pre_cutoff_0ms_future"] == 0.0
    assert res["max_abs_diff_post_cutoff"] > 1e-4


def test_dyadic_kinematic_governor_enforces_accel_and_zero_lip_bleed() -> None:
    raw = np.zeros((90, MOTION_DIM), dtype=np.float32)
    # Huge sudden step jump at frame 30 + caller-driven lip bleed during listening
    raw[30:, 0] = 25.0
    raw[30:, 2] = -25.0
    raw[:, 14] = 0.15
    listen = np.ones(90, dtype=bool)

    gov = apply_dyadic_kinematic_governor(raw, listen)
    assert np.max(np.abs(gov[:, 0])) <= 12.0 + 1e-4
    assert np.max(np.abs(gov[:, 2])) <= 14.0 + 1e-4
    # Zero lip bleed during listening!
    assert float(np.max(np.abs(gov[:, 14]))) == 0.0
    # Acceleration strictly <= 240 deg/s^2
    acc_yaw = np.abs(np.diff(gov[:, 0], n=2)) * (30.0**2)
    acc_roll = np.abs(np.diff(gov[:, 2], n=2)) * (30.0**2)
    assert float(acc_yaw.max()) <= 240.5
    assert float(acc_roll.max()) <= 240.5
