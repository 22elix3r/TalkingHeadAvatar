"""CPU tests for causal acoustic/spectral differentiation, lip contacts, coarticulation, and prosody."""

from __future__ import annotations

import numpy as np

from v3.live_motion import TICK_SAMPLES, Motion

from .synthetic_audio import (
    float32_to_pcm16_ticks,
    synth_bilabial_nasal_m,
    synth_formant_vowel,
    synth_labiodental_f,
    synth_open_aa,
    synth_round_uw,
    synth_sibilant_s,
    synth_spread_iy,
)


def _run_steady(audio: np.ndarray, *, seed: int = 314) -> list:
    motion = Motion(seed=seed)
    ticks = float32_to_pcm16_ticks(audio)
    return [motion.step(pts=i * TICK_SAMPLES, pcm=pcm, listening=False) for i, pcm in enumerate(ticks)]


def test_matched_rms_spectral_vowel_and_sibilant_separation_not_energy_flapping() -> None:
    """At IDENTICAL RMS, /a/, /i/, /u/, and /s/ must produce distinct mouth shapes (no RMS flapping)."""
    rms = 0.16
    states_aa = _run_steady(synth_open_aa(14, target_rms=rms))
    states_iy = _run_steady(synth_spread_iy(14, target_rms=rms))
    states_uw = _run_steady(synth_round_uw(14, target_rms=rms))
    states_s = _run_steady(synth_sibilant_s(14, target_rms=rms))

    # Compare steady-state averages (ticks 6..13).
    jaw_aa = float(np.mean([s.controls["jaw"] for s in states_aa[6:]]))
    jaw_iy = float(np.mean([s.controls["jaw"] for s in states_iy[6:]]))
    jaw_uw = float(np.mean([s.controls["jaw"] for s in states_uw[6:]]))
    jaw_s = float(np.mean([s.controls["jaw"] for s in states_s[6:]]))

    spread_aa = float(np.mean([s.controls["spread"] for s in states_aa[6:]]))
    spread_iy = float(np.mean([s.controls["spread"] for s in states_iy[6:]]))
    spread_uw = float(np.mean([s.controls["spread"] for s in states_uw[6:]]))

    round_aa = float(np.mean([s.controls["round"] for s in states_aa[6:]]))
    round_iy = float(np.mean([s.controls["round"] for s in states_iy[6:]]))
    round_uw = float(np.mean([s.controls["round"] for s in states_uw[6:]]))

    # /a/ opens wide; /i/, /u/, and especially /s/ stay much narrower despite identical RMS!
    assert jaw_aa >= 0.45, f"Expected open /a/ jaw >= 0.45, got {jaw_aa:.3f}"
    assert jaw_aa > jaw_iy + 0.18, f"Expected /a/ jaw ({jaw_aa:.3f}) > /i/ jaw ({jaw_iy:.3f})"
    assert jaw_aa > jaw_uw + 0.18, f"Expected /a/ jaw ({jaw_aa:.3f}) > /u/ jaw ({jaw_uw:.3f})"
    assert jaw_s < 0.16, f"Sibilant /s/ flapped jaw open at matched RMS: {jaw_s:.3f}"

    # /i/ produces strong lateral spread; /u/ and /a/ do not.
    assert spread_iy >= 0.35, f"Expected spread /i/ >= 0.35, got {spread_iy:.3f}"
    assert spread_iy > spread_aa + 0.20
    assert spread_iy > spread_uw + 0.30

    # /u/ produces clear lip rounding; /i/ and /a/ stay unrounded.
    assert round_uw >= 0.35, f"Expected rounded /u/ >= 0.35, got {round_uw:.3f}"
    assert round_uw > round_iy + 0.28
    assert round_uw > round_aa + 0.20

    # Harmonic formant /u/ and /oU/ (F2 ~860-920 Hz) must also round cleanly rather than opening like /a/,
    # while /ae/ opens wide AND spreads.
    states_u_harm = _run_steady(
        synth_formant_vowel(num_ticks=14, f0_hz=150.0, formants_hz=((330.0, 65.0), (860.0, 95.0)), target_rms=rms)
    )
    states_ou_harm = _run_steady(
        synth_formant_vowel(num_ticks=14, f0_hz=150.0, formants_hz=((480.0, 80.0), (920.0, 100.0)), target_rms=rms)
    )
    states_ae_harm = _run_steady(
        synth_formant_vowel(num_ticks=14, f0_hz=155.0, formants_hz=((700.0, 90.0), (1850.0, 140.0)), target_rms=rms)
    )
    assert float(np.mean([s.controls["round"] for s in states_u_harm[6:]])) >= 0.40
    assert float(np.mean([s.controls["jaw"] for s in states_u_harm[6:]])) < 0.30
    assert float(np.mean([s.controls["round"] for s in states_ou_harm[6:]])) >= 0.40
    assert 0.20 <= float(np.mean([s.controls["jaw"] for s in states_ou_harm[6:]])) <= 0.48
    assert float(np.mean([s.controls["jaw"] for s in states_ae_harm[6:]])) >= 0.50
    assert float(np.mean([s.controls["spread"] for s in states_ae_harm[6:]])) >= 0.30


def test_lip_contacts_labiodental_nasal_and_intra_speech_stop_occlusion() -> None:
    """Verify causal /f/ labiodental contact, /m/ nasal seal, and intra-speech stop closure."""
    # 1. Labiodental /f/ and voiced /v/ vs sibilant /s/.
    states_f = _run_steady(synth_labiodental_f(14, target_rms=0.06))
    t_v = np.arange(14 * TICK_SAMPLES, dtype=np.float32) / 48000.0
    voiced_v = synth_labiodental_f(14, target_rms=0.045) + 0.04 * np.sin(2.0 * np.pi * 150.0 * t_v).astype(np.float32)
    states_v = _run_steady(voiced_v)
    states_s = _run_steady(synth_sibilant_s(14, target_rms=0.12))
    labio_f = float(np.mean([s.controls["labiodental"] for s in states_f[5:]]))
    labio_v = float(np.mean([s.controls["labiodental"] for s in states_v[5:]]))
    jaw_f = float(np.mean([s.controls["jaw"] for s in states_f[5:]]))
    labio_s = float(np.mean([s.controls["labiodental"] for s in states_s[5:]]))
    assert labio_f >= 0.35, f"Expected /f/ labiodental >= 0.35, got {labio_f:.3f}"
    assert labio_v >= 0.35, f"Expected voiced /v/ labiodental >= 0.35, got {labio_v:.3f}"
    assert jaw_f < 0.15, f"Expected /f/ jaw < 0.15, got {jaw_f:.3f}"
    assert labio_f > labio_s + 0.25

    # 2. Bilabial nasal /m/ between open vowels (/a/ -> /m/ -> /a/) triggers seal & suppresses jaw.
    ama = np.concatenate(
        [
            synth_open_aa(10, target_rms=0.18),
            synth_bilabial_nasal_m(5, target_rms=0.032),
            synth_open_aa(10, target_rms=0.18),
        ]
    )
    states_ama = _run_steady(ama)
    peak_seal_m = max(s.controls["seal"] for s in states_ama[10:16])
    min_jaw_m = min(s.controls["jaw"] for s in states_ama[11:16])
    assert peak_seal_m >= 0.55, f"Expected /m/ nasal seal >= 0.55, got {peak_seal_m:.3f}"
    assert min_jaw_m <= 0.22, f"Expected /m/ to close jaw, got min_jaw={min_jaw_m:.3f}"

    # 3. Brief intra-speech stop occlusion (/a/ -> 75 ms silent occlusion -> /a/) closes lips and reopens.
    apa = np.concatenate(
        [
            synth_open_aa(10, target_rms=0.18),
            np.zeros(3 * TICK_SAMPLES, dtype=np.float32),  # 100 ms occlusion
            synth_open_aa(10, target_rms=0.18),
        ]
    )
    states_apa = _run_steady(apa)
    peak_seal_p = max(s.controls["seal"] for s in states_apa[10:14])
    min_jaw_p = min(s.controls["jaw"] for s in states_apa[11:15])
    reopen_jaw = max(s.controls["jaw"] for s in states_apa[16:22])
    assert peak_seal_p >= 0.50, f"Expected stop occlusion seal >= 0.50, got {peak_seal_p:.3f}"
    assert min_jaw_p < 0.25
    assert reopen_jaw >= 0.45


def test_causal_coarticulation_carryover_and_unrounding() -> None:
    """Rounding carries smoothly into a brief following segment and unrounds cleanly on /i/."""
    # /u/ (10 ticks) -> brief low-energy consonant gap (2 ticks) -> /i/ (10 ticks)
    seq = np.concatenate(
        [
            synth_round_uw(10, target_rms=0.17),
            synth_sibilant_s(2, target_rms=0.06),
            synth_spread_iy(10, target_rms=0.17),
        ]
    )
    states = _run_steady(seq)
    # On the tick immediately following /u/ (tick 10), carryover keeps rounding smoothly elevated
    # (no abrupt 1-frame snap to 0), then /i/ actively unrounds lips and raises spread.
    assert states[9].controls["round"] >= 0.35
    assert states[10].controls["round"] >= 0.20
    assert states[-1].controls["round"] < 0.08
    assert states[-1].controls["spread"] >= 0.35


def test_prosodic_cheeks_and_brows_refractory_not_syllable_bobbing() -> None:
    """Prosodic stress elevates brows/cheeks smoothly and enforces phrase-level refractory pacing."""
    # 5 rapid alternating syllables over 1.2 s with rising pitch on the first stressed vowel.
    syllables = np.concatenate(
        [
            np.zeros(8 * TICK_SAMPLES, dtype=np.float32),  # brief initial pause
            synth_open_aa(6, target_rms=0.20, f0_hz=155.0, f0_end_hz=230.0),
            np.zeros(2 * TICK_SAMPLES, dtype=np.float32),
            synth_open_aa(6, target_rms=0.20, f0_hz=160.0, f0_end_hz=235.0),
            np.zeros(2 * TICK_SAMPLES, dtype=np.float32),
            synth_open_aa(6, target_rms=0.20, f0_hz=160.0, f0_end_hz=235.0),
            np.zeros(2 * TICK_SAMPLES, dtype=np.float32),
            synth_open_aa(6, target_rms=0.20, f0_hz=160.0, f0_end_hz=235.0),
        ]
    )
    states = _run_steady(syllables, seed=77)
    brows = np.array([s.controls["brow_raise"] for s in states], dtype=np.float64)
    cheeks = np.array([s.controls["cheek"] for s in states], dtype=np.float64)

    # Phrase onset + pitch rise should visibly engage brows & cheeks above quiet baseline.
    assert float(np.max(brows[8:])) >= 0.12
    assert float(np.max(cheeks[8:])) >= 0.10

    # Count distinct brow local maxima > 0.10 during the ~1.0 s rapid-syllable burst:
    # phrase-level refractory gating must prevent firing on every syllable (at most 2 peaks, not 4!).
    speech_brows = brows[8:]
    peaks = [
        i
        for i in range(1, len(speech_brows) - 1)
        if speech_brows[i] > 0.10
        and speech_brows[i] > speech_brows[i - 1]
        and speech_brows[i] >= speech_brows[i + 1]
    ]
    assert len(peaks) <= 2, f"Expected phrase-level refractory brows, found {len(peaks)} syllable peaks"


def test_listening_strictly_gates_out_speech_pcm() -> None:
    """Even if non-zero loud vowel bytes are passed while listening=True, lips stay closed."""
    motion = Motion(seed=11)
    loud_ticks = float32_to_pcm16_ticks(synth_open_aa(18, target_rms=0.28))
    for i, pcm in enumerate(loud_ticks):
        st = motion.step(pts=i * TICK_SAMPLES, pcm=pcm, listening=True)
        assert st.controls["jaw"] == 0.0
        assert st.controls["round"] == 0.0
        assert st.controls["labiodental"] == 0.0
        assert motion.last_acoustic_evidence is not None
        assert motion.last_acoustic_evidence.listening_gated is True
