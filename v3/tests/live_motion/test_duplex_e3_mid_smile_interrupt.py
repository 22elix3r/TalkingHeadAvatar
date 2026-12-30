"""Tests for SPIS-Duplex v2 split-coupled spread arbitration, roll unlock, and DUPLEX E3."""

from __future__ import annotations

from pathlib import Path

from v3.eval.profile import DEFAULT_PROFILE_PATH, load_profile
from v3.live_motion import AffectState, Motion, MotionConfig, TICK_SAMPLES
from v3.live_motion.duplex_e3 import DEFAULT_PAIRED02_PCM, run_duplex_e3
from v3.portrait.contracts import (
    PoseBounds,
    SPLIT_SPREAD_CHANNELS,
    arbitrate_split_oral_controls,
    enforce_control_priorities,
)

from .synthetic_audio import float32_to_pcm16_ticks, silence_tick, synth_open_aa


def test_split_spread_arbitration_preserves_closed_lip_smile_while_seal_dominates_jaw() -> None:
    assert SPLIT_SPREAD_CHANNELS == ("spread_phonetic", "spread_affect")

    # Closed-lip smile at resting seal (seal=0.22): jaw suppressed, broad smile preserved (~90%)
    jaw_eff, spread_eff, cheek_eff = arbitrate_split_oral_controls(
        jaw_phonetic=0.50,
        seal=0.22,
        round_phonetic=0.0,
        labiodental=0.0,
        spread_phonetic=0.0,
        spread_affect=0.50,
        cheek=0.65,
    )
    assert jaw_eff < 0.40
    assert spread_eff > 0.42
    assert cheek_eff == 0.65

    # Active bilabial /m/ (seal=1.0): jaw forced to 0.0, phonetic spread suppressed, warm smile corners remain
    jaw_m, spread_m, cheek_m = arbitrate_split_oral_controls(
        jaw_phonetic=0.80,
        seal=1.0,
        round_phonetic=0.0,
        labiodental=0.0,
        spread_phonetic=0.50,
        spread_affect=0.50,
        cheek=0.65,
    )
    assert jaw_m == 0.0
    assert 0.35 <= spread_m <= 0.50
    assert cheek_m < 0.15

    # Legacy single-spread mode remains backward compatible for R1 calibration tests
    legacy = enforce_control_priorities(
        {"seal": 1.0, "jaw": 0.8, "cheek": 0.9, "spread": 0.8, "blink_l": 1.0, "gaze_x": 0.9, "gaze_y": 0.9}
    )
    assert legacy["jaw"] == 0.0
    assert legacy["cheek"] < 0.2
    assert legacy["spread"] < 0.2


def test_roll_deg_limit_relaxed_to_14_deg_in_profile_and_defaults() -> None:
    profile = load_profile(DEFAULT_PROFILE_PATH)
    assert float(profile.raw["shot"]["roll_deg_limit"]) == 14.0

    pb = PoseBounds()
    assert pb.roll_min == -14.0
    assert pb.roll_max == 14.0

    # Explicit legacy +-5 deg bounds still clamp strictly
    legacy_pb = PoseBounds(roll_min=-5.0, roll_max=5.0)
    assert legacy_pb.clamp(0.0, 0.0, 12.0) == (0.0, 0.0, 5.0)


def test_mid_smile_interrupt_on_synthetic_vowel_and_snapshot_roundtrip() -> None:
    motion = Motion(config=MotionConfig(seed=42))
    ticks = float32_to_pcm16_ticks(synth_open_aa(18, target_rms=0.22))
    affect = AffectState(cheek=0.65, spread_affect=0.50)

    for idx, pcm in enumerate(ticks):
        st = motion.step(pts=idx * TICK_SAMPLES, pcm=pcm, listening=False, affect=affect)

    assert st.controls["jaw"] >= 0.45
    assert st.spread_affect is not None and st.spread_affect >= 0.45
    assert st.controls["spread"] >= 0.42
    assert st.controls["cheek"] >= 0.55

    snap = motion.snapshot()
    motion.interrupt()
    post = [motion.step(pts=j * TICK_SAMPLES, pcm=silence_tick(), listening=True) for j in range(18)]

    # At 100 ms (frame index 2), smile is still clearly preserved (unlike 44 ms snap to ~0.03)
    assert post[2].controls["spread"] >= 0.25
    # Smooth decay settles near resting spread by ~450-550 ms
    assert post[15].controls["spread"] < 0.08
    # Jaw delta strictly <= 0.12/frame
    jaws = [st.controls["jaw"]] + [s.controls["jaw"] for s in post]
    assert max(abs(b - a) for a, b in zip(jaws[:-1], jaws[1:], strict=True)) <= 0.12

    # Snapshot restore reproduces identical post-interrupt curve
    motion.restore(snap)
    motion.interrupt()
    post_replay = [motion.step(pts=j * TICK_SAMPLES, pcm=silence_tick(), listening=True) for j in range(18)]
    assert post_replay == post


def test_duplex_e3_paired02_mid_smile_and_mid_blink_hard_go(tmp_path: Path) -> None:
    if not DEFAULT_PAIRED02_PCM.is_file():
        return
    out_json = tmp_path / "duplex_e3.json"
    report = run_duplex_e3(pcm_path=DEFAULT_PAIRED02_PCM, out_path=out_json)
    assert out_json.is_file()
    assert report["verdict"] == "GO", f"DUPLEX E3 failed: {report['hard_go_criteria']} / {report['metrics']}"
    assert report["metrics"]["leaked_phonemes_past_pts_ack"] == 0
    assert report["metrics"]["blink_completed_035_to_10"] is True
    assert report["metrics"]["max_abs_delta_jaw_per_frame"] <= 0.12
    assert 280.0 <= report["metrics"]["spread_eff_decay_90_ms"] <= 450.0
    assert report["metrics"]["spread_eff_at_100ms"] > 3.0 * report["legacy_merged_spread_baseline"]["spread_at_100ms"]
