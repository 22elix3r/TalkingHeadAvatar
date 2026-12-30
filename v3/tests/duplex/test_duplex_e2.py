"""Unit tests for v3/duplex (RA-REG echo gate, O(1) VAP-GRU, Smart Turn v3.2, Floor Gate, ECHO)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from v3.duplex import (
    CausalVAPGRU,
    ClauseMeta,
    DEFAULT_SMART_TURN_ONNX,
    DeterministicContextProbe,
    DualChannelFeatureExtractor,
    FloorAction,
    MIC_SAMPLE_RATE_HZ,
    OverlapAcousticSummary,
    RAREG_FRAME_SAMPLES,
    ReferenceAwareEchoGate,
    SmartTurnOutput,
    SmartTurnV32Runner,
    TwoStageFloorGate,
    VAP_FRAME_SAMPLES,
    VAPOutput,
)
from v3.duplex.echo_bench import (
    build_echo_benchmark_trials,
    run_echo_benchmark,
)


def _synth_voice(n_samples: int, f0_hz: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float32) / float(MIC_SAMPLE_RATE_HZ)
    f0 = f0_hz + 18.0 * np.sin(2.0 * math.pi * 1.9 * t)
    ph = 2.0 * math.pi * np.cumsum(f0) / float(MIC_SAMPLE_RATE_HZ)
    env = 0.55 + 0.45 * np.sin(2.0 * math.pi * 3.7 * t)
    sig = 0.20 * env * (
        0.55 * np.sin(ph)
        + 0.30 * np.sin(2.0 * ph)
        + 0.15 * np.sin(3.0 * ph)
        + 0.08 * rng.standard_normal(n_samples).astype(np.float32)
    )
    return sig.astype(np.float32)


def test_ra_reg_suppresses_speakerphone_bleed_and_detects_double_talk() -> None:
    """RA-REG detects delayed nonlinear speakerphone echo vs concurrent double-talk."""
    sr = MIC_SAMPLE_RATE_HZ
    n_total = int(1.6 * sr)  # 1.6 s = 160 frames of 10 ms
    delay = 240  # 15 ms loudspeaker-to-mic acoustic propagation delay

    agent_ref = _synth_voice(n_total, f0_hz=185.0, seed=11)
    # Delayed + nonlinearly saturated (tanh) speakerphone echo bleed
    delayed = np.zeros(n_total, dtype=np.float32)
    delayed[delay:] = agent_ref[:-delay]
    echo_bleed = (0.55 * np.tanh(2.2 * delayed)).astype(np.float32)

    # Caller double-talk starts at 0.80 s with distinct pitch and independent speech
    caller_speech = np.zeros(n_total, dtype=np.float32)
    dt_start = int(0.80 * sr)
    caller_speech[dt_start:] = 1.15 * _synth_voice(n_total - dt_start, f0_hz=128.0, seed=99)

    mic = (echo_bleed + caller_speech).astype(np.float32)

    gate = ReferenceAwareEchoGate()
    echo_only_p_echo = []
    echo_only_p_dt = []
    dt_p_dt = []
    delays = []
    latencies = []

    for k in range(n_total // RAREG_FRAME_SAMPLES):
        s = k * RAREG_FRAME_SAMPLES
        out = gate.step(mic[s : s + RAREG_FRAME_SAMPLES], agent_ref[s : s + RAREG_FRAME_SAMPLES])
        assert out.u_clean.shape == (RAREG_FRAME_SAMPLES,)
        latencies.append(out.service_ms)
        if 30 <= k < 78:  # steady pure speakerphone echo window (0.30..0.78 s)
            echo_only_p_echo.append(out.p_echo)
            echo_only_p_dt.append(out.p_dt)
            delays.append(out.est_delay_samples)
        elif k >= 95:  # steady double-talk window (0.95..1.60 s)
            dt_p_dt.append(out.p_dt)

    # 1. Delay estimated accurately within +-8 samples (0.5 ms) of true 240-sample delay
    assert abs(float(np.median(delays)) - delay) <= 8.0
    # 2. Pure nonlinear speakerphone bleed triggers high p_echo and low p_dt
    assert float(np.mean(echo_only_p_echo)) >= 0.70
    assert float(np.mean(echo_only_p_dt)) <= 0.35
    # 3. True double-talk rises clearly above pure echo
    assert float(np.mean(dt_p_dt)) >= 0.65
    assert float(np.mean(dt_p_dt)) > float(np.mean(echo_only_p_dt)) + 0.30
    # 4. Fast CPU execution (<< 10 ms frame budget)
    assert float(np.percentile(latencies, 95)) < 3.0


def test_ra_reg_detects_rhythmic_caller_laughter() -> None:
    sr = MIC_SAMPLE_RATE_HZ
    n = int(1.2 * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    # 5.2 Hz rhythmic "ha-ha-ha" laughter envelope
    mod = (np.maximum(0.0, np.sin(2.0 * math.pi * 5.2 * t)) ** 2.6).astype(np.float32)
    ph = 2.0 * math.pi * np.cumsum(215.0 + 30.0 * np.sin(2.0 * math.pi * 5.2 * t)) / float(sr)
    laugh_pcm = (0.18 * mod * (0.6 * np.sin(ph) + 0.3 * np.sin(2.0 * ph))).astype(np.float32)
    zero_ref = np.zeros(RAREG_FRAME_SAMPLES, dtype=np.float32)

    gate = ReferenceAwareEchoGate()
    probs = [
        gate.step(laugh_pcm[k * RAREG_FRAME_SAMPLES : (k + 1) * RAREG_FRAME_SAMPLES], zero_ref).p_laugh
        for k in range(n // RAREG_FRAME_SAMPLES)
    ]
    assert max(probs) >= 0.60


def test_ra_reg_does_not_false_trigger_laughter_on_single_word_or_speech() -> None:
    """Single-word backchannels and steady speech must never trigger laughter."""
    sr = MIC_SAMPLE_RATE_HZ
    zero_ref = np.zeros(RAREG_FRAME_SAMPLES, dtype=np.float32)

    # 1. Single 200 ms spoken backchannel surrounded by silence
    n = int(1.0 * sr)
    word_pcm = np.zeros(n, dtype=np.float32)
    i0, i1 = int(0.40 * sr), int(0.60 * sr)
    t = np.arange(i1 - i0, dtype=np.float32) / float(sr)
    word_pcm[i0:i1] = (0.14 * np.sin(2.0 * math.pi * 170.0 * t)).astype(np.float32)
    gate = ReferenceAwareEchoGate()
    probs_word = [
        gate.step(word_pcm[k * RAREG_FRAME_SAMPLES : (k + 1) * RAREG_FRAME_SAMPLES], zero_ref).p_laugh
        for k in range(n // RAREG_FRAME_SAMPLES)
    ]
    assert max(probs_word) < 0.25

    # 2. Steady multi-syllable held-pause speech (3.1 Hz shallow envelope, no deep valleys)
    speech_pcm = _synth_voice(int(1.4 * sr), f0_hz=165.0, seed=7)
    gate.reset()
    probs_speech = [
        gate.step(speech_pcm[k * RAREG_FRAME_SAMPLES : (k + 1) * RAREG_FRAME_SAMPLES], zero_ref).p_laugh
        for k in range(len(speech_pcm) // RAREG_FRAME_SAMPLES)
    ]
    assert max(probs_speech) < 0.25


def test_vap_gru_is_o1_fast_and_snapshot_deterministic() -> None:
    vap = CausalVAPGRU(seed=42)
    ext = DualChannelFeatureExtractor()
    rng = np.random.default_rng(123)
    u = rng.standard_normal(VAP_FRAME_SAMPLES).astype(np.float32) * 0.05
    a = rng.standard_normal(VAP_FRAME_SAMPLES).astype(np.float32) * 0.08

    times_early = []
    times_late = []
    snap = None
    out_at_snap_next = None
    for k in range(1000):
        feats = ext.extract(u, a)
        out = vap.step(feats)
        assert 0.0 <= out.p_shift_200 <= 1.0
        assert 0.0 <= out.p_shift_500 <= 1.0
        assert 0.0 <= out.p_hold <= 1.0
        assert 0.0 <= out.p_bc_invite <= 1.0
        if k == 200:
            snap = vap.snapshot_state()
        elif k == 201:
            out_at_snap_next = out
        if 20 <= k < 120:
            times_early.append(out.service_ms)
        elif k >= 900:
            times_late.append(out.service_ms)

    assert float(np.percentile(times_early + times_late, 95)) < 0.8
    # O(1) verification: late frames (k>=900) are NOT slower than early frames
    assert float(np.median(times_late)) <= float(np.median(times_early)) * 2.0 + 0.15

    # Exact snapshot restore
    assert snap is not None and out_at_snap_next is not None
    vap.restore_state(snap)
    ext2 = DualChannelFeatureExtractor()
    for _ in range(202):
        feats2 = ext2.extract(u, a)
    out_replayed = vap.step(feats2)
    assert math.isclose(out_replayed.p_shift_200, out_at_snap_next.p_shift_200, abs_tol=1e-6)


def test_two_stage_floor_gate_separates_identical_word_opposite_contexts() -> None:
    gate = TwoStageFloorGate(stage2_probe=DeterministicContextProbe())
    vap_mid = VAPOutput(0.48, 0.50, 0.45, 0.55, 0.05)
    st_mid = SmartTurnOutput(0.60, 1.0, 15.0, 16.0)

    keep_clause = ClauseMeta(
        avatar_utterance="Avatar midway through explaining astronomy (no question)",
        pending_question=False,
        allow_backchannel=True,
        explicit_context="Avatar midway through explaining astronomy (no question)",
    )
    yield_clause = ClauseMeta(
        avatar_utterance="Avatar asked left or right then started elaborating",
        pending_question=True,
        expected_answer_tokens=("left", "right"),
        question_type="choice",
        allow_backchannel=False,
        explicit_context="Avatar asked left or right then started elaborating",
    )

    sm_keep = OverlapAcousticSummary(
        caller_text="Right.",
        avatar_speaking=True,
        burst_duration_ms=220.0,
        pause_after_ms=140.0,
        rel_loudness_db=-1.0,
        f0_slope_st_s=-0.4,
        p_echo=0.05,
        p_dt=0.90,
        p_laugh=0.02,
        vap=vap_mid,
        smart_turn=st_mid,
    )
    sm_yield = OverlapAcousticSummary(
        caller_text="Right.",
        avatar_speaking=True,
        burst_duration_ms=340.0,
        pause_after_ms=140.0,
        rel_loudness_db=3.5,
        f0_slope_st_s=3.2,
        p_echo=0.05,
        p_dt=0.92,
        p_laugh=0.02,
        vap=vap_mid,
        smart_turn=st_mid,
    )

    d_keep = gate.decide(clause=keep_clause, summary=sm_keep)
    d_yield = gate.decide(clause=yield_clause, summary=sm_yield)
    assert d_keep.action == FloorAction.KEEP
    assert d_yield.action == FloorAction.YIELD


def test_echo_benchmark_dataset_and_deterministic_ablation(tmp_path: Path) -> None:
    trials = build_echo_benchmark_trials()
    assert len(trials) == 140
    keeps = [t for t in trials if t.category == "keep_overlap"]
    yields = [t for t in trials if t.category == "yield_overlap"]
    assert len(keeps) == 50 and len(yields) == 50
    # Verify exact identical caller_text across every matched pair!
    for k, y in zip(keeps, yields, strict=True):
        assert k.pair_id == y.pair_id
        assert k.caller_text == y.caller_text
        assert k.expected_action == FloorAction.KEEP
        assert y.expected_action == FloorAction.YIELD

    if not DEFAULT_SMART_TURN_ONNX.is_file():
        pytest.skip("Staged smart-turn-v3.2-cpu.onnx absent in checkout.")

    # Verify SmartTurnV32Runner SHA-256 + inference directly
    runner = SmartTurnV32Runner(model_path=DEFAULT_SMART_TURN_ONNX)
    out = runner.predict(np.zeros(MIC_SAMPLE_RATE_HZ, dtype=np.float32))
    assert 0.0 <= out.p_complete <= 1.0

    # Run offline deterministic Stage-2 unit check (real LLM benchmark runs via CLI)
    rep = run_echo_benchmark(
        smart_turn_path=DEFAULT_SMART_TURN_ONNX,
        use_real_llm_stage2=False,
        out_path=tmp_path / "echo_det.json",
    )
    assert rep["verdict"] == "GO", f"Deterministic ECHO failed: {rep['hard_go_criteria']}"
    assert rep["ablations"]["3_vap_gru_smart_turn_plus_two_stage_floor_gate"]["pasr"] >= 0.90
