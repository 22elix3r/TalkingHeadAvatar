"""Pure-CPU unit tests for voice audition acoustic, transcript, and blind-hygiene diagnostics."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from v3.speech.audition_diagnostics import (
    analyze_waveform_diagnostics,
    check_critical_items,
    compute_word_error_metrics,
    detect_repeated_words,
    inspect_wav_chunks,
    normalize_spoken_tokens,
    read_wav_mono_float32,
    verify_blind_pack_hygiene,
    write_clean_pcm16_wav,
)


def _tone(freq_hz: float, duration_s: float, *, amp: float = 0.25, sr: int = 48_000) -> np.ndarray:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_waveform_diagnostics_detects_clipping_silences_and_f0() -> None:
    sr = 48_000
    lead_sil = np.zeros(int(sr * 0.12), dtype=np.float32)
    seg1 = _tone(210.0, 0.50, amp=0.25, sr=sr)
    mid_gap = np.zeros(int(sr * 0.95), dtype=np.float32)
    seg2 = _tone(215.0, 0.50, amp=0.25, sr=sr)
    # Inject a clipped burst (10 consecutive saturated samples)
    seg2[1000:1010] = 1.0
    trail_sil = np.zeros(int(sr * 0.15), dtype=np.float32)
    pcm = np.concatenate([lead_sil, seg1, mid_gap, seg2, trail_sil])

    diag = analyze_waveform_diagnostics(pcm, sample_rate=sr, reference_word_count=6)
    assert diag.clipping_flag is True
    assert diag.clipped_samples_0999 == 10
    assert diag.max_consecutive_clipped_0999 == 10
    assert 100.0 <= diag.initial_silence_ms <= 140.0
    assert 130.0 <= diag.trailing_silence_ms <= 170.0
    assert diag.internal_silence_count == 1
    assert diag.max_internal_silence_ms >= 900.0
    assert diag.long_silence_flag is True
    assert diag.abrupt_tail_flag is False
    assert diag.f0_median_hz is not None
    assert 195.0 <= diag.f0_median_hz <= 230.0
    assert diag.non_finite_samples == 0


def test_waveform_diagnostics_flags_abrupt_tail_cutoff() -> None:
    sr = 48_000
    # Ends at full speech amplitude with zero trailing decay
    pcm = np.concatenate([np.zeros(int(sr * 0.05), dtype=np.float32), _tone(190.0, 0.80, amp=0.30, sr=sr)])
    diag = analyze_waveform_diagnostics(pcm, sample_rate=sr)
    assert diag.abrupt_tail_flag is True
    assert diag.clipping_flag is False


def test_spoken_number_normalization_and_wer_accuracy() -> None:
    ref = "The two tickets came to $18.75 total, and the doors open at 6:45 p.m. in room 204, not 240."
    hyp = "The two tickets came to eighteen dollars and seventy-five cents total, and the doors open at 6:45 PM in room two oh four, not 240."

    metrics = compute_word_error_metrics(ref, hyp)
    assert metrics["wer"] == 0.0
    assert metrics["trailing_truncation_suspected"] is False

    # Whisper dot-time format without space ("6.45pm") should match "6:45 p.m."
    hyp_dot_time = "The two tickets came to $18.75 total, and the doors open at 6.45pm in room 204, not 240."
    dot_metrics = compute_word_error_metrics(ref, hyp_dot_time)
    assert dot_metrics["wer"] == 0.0

    # Missing final word should trigger trailing truncation flag
    hyp_trunc = "The two tickets came to $18.75 total, and the doors open at 6:45 p.m. in room 204, not"
    trunc_metrics = compute_word_error_metrics(ref, hyp_trunc)
    assert trunc_metrics["trailing_truncation_suspected"] is True
    assert len(trunc_metrics["trailing_deleted_words"]) >= 1

    # Contraction equivalence
    assert normalize_spoken_tokens("I'd rather not, it's late.") == normalize_spoken_tokens(
        "I would rather not, it is late."
    )


def test_repeated_word_and_phrase_detector() -> None:
    ref = "Let's meet at the courtyard behind the library."
    clean = detect_repeated_words("Let's meet at the courtyard behind the library.", ref)
    assert clean["repeated_word_flag"] is False
    assert clean["repeated_event_count"] == 0

    stutter_word = detect_repeated_words("Let's meet at the the courtyard behind the library.", ref)
    assert stutter_word["repeated_word_flag"] is True
    assert stutter_word["repeated_events"][0]["phrase"] == "the"

    stutter_bigram = detect_repeated_words(
        "Let's meet at the courtyard behind the behind the library.", ref
    )
    assert stutter_bigram["repeated_word_flag"] is True
    assert any(ev["phrase"] == "behind the" for ev in stutter_bigram["repeated_events"])

    # Intentional repetition in reference should NOT false-positive
    intentional_ref = "No no, wait a second."
    intentional = detect_repeated_words("No no, wait a second.", intentional_ref)
    assert intentional["repeated_word_flag"] is False


def test_critical_items_check_accepts_spoken_and_numeric_variants() -> None:
    critical = (
        ("$18.75", ("$18.75", "18.75", "eighteen dollars and seventy five cents")),
        ("6:45 p.m.", ("6:45 p.m.", "6:45 pm", "six forty five p m")),
        ("204", ("204", "two oh four", "two hundred four")),
    )
    ok = check_critical_items(
        "Tickets were eighteen dollars and seventy five cents at six forty five pm in room two oh four.",
        critical,
    )
    assert ok["all_critical_matched"] is True
    assert ok["matched_critical_items"] == 3

    miss = check_critical_items("Tickets were eighteen dollars at six thirty pm in room 205.", critical)
    assert miss["all_critical_matched"] is False
    assert miss["matched_critical_items"] == 0


def test_clean_wav_roundtrip_and_blind_pack_hygiene_enforcement(tmp_path: Path) -> None:
    blind_dir = tmp_path / "blind"
    wav_path = blind_dir / "part1_voices" / "voice_a" / "01_quiet_aside.wav"
    pcm = _tone(200.0, 0.25, amp=0.2)
    meta = write_clean_pcm16_wav(wav_path, pcm)
    assert meta["sample_rate"] == 48_000
    assert inspect_wav_chunks(wav_path) == ["fmt ", "data"]

    loaded, sr = read_wav_mono_float32(wav_path)
    assert sr == 48_000
    assert len(loaded) == len(pcm)
    assert float(np.max(np.abs(loaded - pcm))) < 1e-4

    (blind_dir / "README.md").write_text("# Blind Pack\nListen to voice_a.\n", encoding="utf-8")
    assert verify_blind_pack_hygiene(blind_dir)["ok"] is True

    # Inject a condition leak into text and verify hygiene rejects it
    (blind_dir / "leak.md").write_text("This clip used fulltext mode.\n", encoding="utf-8")
    report = verify_blind_pack_hygiene(blind_dir)
    assert report["ok"] is False
    assert any("fulltext" in issue for issue in report["issues"])
    (blind_dir / "leak.md").unlink()

    # Inject an INFO metadata chunk into a WAV and verify hygiene rejects it
    dirty_wav = blind_dir / "part1_voices" / "voice_a" / "02_dirty.wav"
    with wave.open(str(dirty_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(48_000)
        wf.writeframes(np.zeros(4800, dtype="<i2").tobytes())
    raw = bytearray(dirty_wav.read_bytes())
    info_chunk = b"LIST" + (16).to_bytes(4, "little") + b"INFOINAM" + (4).to_bytes(4, "little") + b"dots"
    raw.extend(info_chunk)
    riff_size = len(raw) - 8
    raw[4:8] = riff_size.to_bytes(4, "little")
    dirty_wav.write_bytes(bytes(raw))

    dirty_report = verify_blind_pack_hygiene(blind_dir)
    assert dirty_report["ok"] is False
    assert any("LIST" in issue for issue in dirty_report["issues"])
