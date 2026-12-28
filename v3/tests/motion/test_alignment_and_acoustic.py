"""Offline CPU tests for 48 kHz audio timeline padding, acoustic features, and alignment contracts."""

from __future__ import annotations

import hashlib
import wave
from pathlib import Path

import numpy as np
import pytest

from v3.motion.acoustic import (
    HOP_SAMPLES_10MS,
    MUX_GRID_SAMPLES,
    WINDOW_SAMPLES_25MS,
    extract_acoustic_track,
    load_wav_48k_mono,
    pad_pcm_to_timeline_grid,
    write_wav_48k_mono,
)
from v3.motion.alignment import (
    ARTICULATION_S14_RELATIVE_PATH,
    ARTICULATION_S14_SHA256,
    ARTICULATION_S14_TOTAL_SAMPLES,
    ARTICULATION_S14_TRANSCRIPT,
    AlignmentMetadata,
    PhonemeAlignment,
    PhonemeSegment,
    build_articulation_s14_alignment,
)
from v3.portrait.contracts import SAMPLE_RATE_HZ, SAMPLES_PER_FRAME

REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_synthetic_phonetic_pcm(total_ms: int = 800) -> tuple[np.ndarray, PhonemeAlignment]:
    """Build deterministic 48 kHz synthetic PCM with distinct bilabial, vowel, fricative, and pause acoustics."""
    n = total_ms * 48
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE_HZ)
    pcm = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(12345)

    # 0-120 ms: quiet pause (digital silence)
    # 120-200 ms: bilabial nasal /M/ (160 Hz low voice bar, -32 dB)
    s_m0, s_m1 = 120 * 48, 200 * 48
    pcm[s_m0:s_m1] = 0.035 * np.sin(2.0 * np.pi * 160.0 * t[s_m0:s_m1])

    # 200-420 ms: open vowel /AA/ (F0=150 Hz + strong F1=700 Hz + F2=1150 Hz, loud -16 dB)
    s_a0, s_a1 = 200 * 48, 420 * 48
    ta = t[s_a0:s_a1]
    pcm[s_a0:s_a1] = (
        0.12 * np.sin(2.0 * np.pi * 150.0 * ta)
        + 0.24 * np.sin(2.0 * np.pi * 700.0 * ta)
        + 0.14 * np.sin(2.0 * np.pi * 1150.0 * ta)
    )

    # 420-580 ms: crisp alveolar fricative /S/ (4.5-8 kHz sibilant band)
    s_s0, s_s1 = 420 * 48, 580 * 48
    ts = t[s_s0:s_s1]
    env = 0.7 + 0.3 * rng.uniform(-1.0, 1.0, size=s_s1 - s_s0).astype(np.float32)
    pcm[s_s0:s_s1] = 0.04 * env * (
        np.sin(2.0 * np.pi * 5200.0 * ts) + np.sin(2.0 * np.pi * 6800.0 * ts) + np.sin(2.0 * np.pi * 7900.0 * ts)
    )

    # 580-700 ms: rounded vowel /UW/ (F0=150 Hz + F1=360 Hz + weak F2=900 Hz)
    s_u0, s_u1 = 580 * 48, 700 * 48
    tu = t[s_u0:s_u1]
    pcm[s_u0:s_u1] = (
        0.14 * np.sin(2.0 * np.pi * 150.0 * tu)
        + 0.16 * np.sin(2.0 * np.pi * 360.0 * tu)
        + 0.05 * np.sin(2.0 * np.pi * 900.0 * tu)
    )
    # 700-800 ms: trailing silence

    segs = (
        PhonemeSegment(0, "<sil0>", "SIL", "pause", 0, 120 * 48, 0.0),
        PhonemeSegment(1, "ma", "M", "bilabial", 120 * 48, 200 * 48, 0.9),
        PhonemeSegment(2, "ma", "AA", "open_vowel", 200 * 48, 420 * 48, 0.95),
        PhonemeSegment(3, "sue", "S", "alveolar_fricative", 420 * 48, 580 * 48, 0.7),
        PhonemeSegment(4, "sue", "UW", "rounded_vowel", 580 * 48, 700 * 48, 0.85),
        PhonemeSegment(5, "<sil1>", "SIL", "pause", 700 * 48, 800 * 48, 0.0),
    )
    meta = AlignmentMetadata(
        alignment_id="synthetic_unit_test_v1",
        alignment_mode="offline_synthetic_unit_fixture",
        voice_provenance="synthetic_oscillator_unit_fixture",
        transcript="ma sue",
        transcript_verification="unit_test_fixture",
        source_wav_relative_path="synthetic.wav",
        source_wav_sha256="0" * 64,
    )
    return pcm, PhonemeAlignment(metadata=meta, total_samples=n, segments=segs)


def test_wav_48k_roundtrip_and_strict_validation(tmp_path: Path) -> None:
    pcm = (np.sin(2.0 * np.pi * 440.0 * np.arange(4800) / SAMPLE_RATE_HZ) * 0.5).astype(np.float32)
    wav_path = tmp_path / "tone_48k.wav"
    meta_w = write_wav_48k_mono(wav_path, pcm)
    loaded, meta_r = load_wav_48k_mono(wav_path)

    assert meta_w.sha256 == meta_r.sha256 == hashlib.sha256(wav_path.read_bytes()).hexdigest()
    assert meta_r.sample_rate_hz == SAMPLE_RATE_HZ
    assert meta_r.num_samples == 4800
    assert np.max(np.abs(loaded - pcm)) < 1.0 / 32768.0 + 1e-6

    # Reject non-48 kHz WAVs loudly instead of silently resampling
    bad_sr = tmp_path / "bad_16k.wav"
    with wave.open(str(bad_sr), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(1600, dtype="<i2").tobytes())
    with pytest.raises(ValueError, match="Expected 48000 Hz"):
        load_wav_48k_mono(bad_sr)


def test_pad_pcm_to_mux_grid_preserves_speech_bit_identically(tmp_path: Path) -> None:
    pcm, _ = _make_synthetic_phonetic_pcm(800)
    wav_path = tmp_path / "src.wav"
    write_wav_48k_mono(wav_path, pcm)
    loaded, meta = load_wav_48k_mono(wav_path)

    padded = pad_pcm_to_timeline_grid(loaded, meta, lead_in_frames=12, min_tail_frames=15, align_to_mux_grid=True)
    assert padded.lead_in_samples == 12 * SAMPLES_PER_FRAME
    assert padded.speech_first_sample == 12 * SAMPLES_PER_FRAME
    assert padded.speech_end_sample == 12 * SAMPLES_PER_FRAME + len(loaded)
    assert padded.total_samples % SAMPLES_PER_FRAME == 0
    assert padded.total_samples % MUX_GRID_SAMPLES == 0
    assert padded.total_frames == padded.total_samples // SAMPLES_PER_FRAME
    assert np.array_equal(padded.pcm[padded.speech_first_sample : padded.speech_end_sample], loaded)
    assert float(np.max(np.abs(padded.pcm[: padded.speech_first_sample]))) == 0.0
    assert float(np.max(np.abs(padded.pcm[padded.speech_end_sample :]))) == 0.0


def test_alignment_contiguity_roundtrip_and_waveform_verification(tmp_path: Path) -> None:
    pcm, align = _make_synthetic_phonetic_pcm(800)
    wav_path = tmp_path / "synth.wav"
    meta = write_wav_48k_mono(wav_path, pcm)
    loaded, meta = load_wav_48k_mono(wav_path)
    track = extract_acoustic_track(loaded)

    assert track.hop_samples == HOP_SAMPLES_10MS
    assert track.window_samples == WINDOW_SAMPLES_25MS
    assert track.log_mel_24.shape == (track.num_frames, 24)
    assert np.all(np.isfinite(track.log_mel_24))

    # Update expected SHA-256 to match our synthetic test WAV and verify acoustics pass
    align_matched = PhonemeAlignment(
        metadata=AlignmentMetadata(**{**align.metadata.__dict__, "source_wav_sha256": meta.sha256}),
        total_samples=align.total_samples,
        segments=align.segments,
    )
    ver = align_matched.verify_against_waveform(meta, track, require_sha256_match=True)
    assert ver.ok, f"Unexpected verification issues: {ver.issues}"
    assert ver.sha256_matched
    assert ver.consistent_segments == len(align_matched.segments)

    # JSON save/load roundtrip preserves intervals and honesty labels
    json_path = tmp_path / "align.json"
    align_matched.save(json_path)
    reloaded = PhonemeAlignment.load(json_path)
    assert reloaded == align_matched
    assert reloaded.metadata.uses_future_audio is True
    assert reloaded.metadata.streaming_claimed is False
    assert reloaded.metadata.final_closure_score_claimed is False

    # Shifting onto padded master timeline prepends lead-in and appends tail without gaps
    shifted = align_matched.shift_onto_master_timeline(
        lead_in_samples=1600 * 10,
        total_timeline_samples=1600 * 60,
    )
    assert shifted.segments[0].word == "<lead_in>"
    assert shifted.segments[-1].word == "<tail_rest>"
    assert shifted.word_spans()[0].word == "ma"
    assert shifted.word_spans()[0].start_sample == 1600 * 10 + 120 * 48

    # Misaligning a bilabial onto the loud open vowel must FAIL waveform verification
    bad_segs = list(align_matched.segments)
    bad_segs[2] = PhonemeSegment(2, "ma", "B", "bilabial", 200 * 48, 420 * 48, 0.9)
    bad_align = PhonemeAlignment(
        metadata=align_matched.metadata,
        total_samples=align_matched.total_samples,
        segments=tuple(bad_segs),
    )
    bad_ver = bad_align.verify_against_waveform(meta, track, require_sha256_match=True)
    assert not bad_ver.ok
    assert any("bilabial" in issue for issue in bad_ver.issues)

    # Gap/overlap must raise ValueError immediately
    with pytest.raises(ValueError, match="Gap or overlap"):
        PhonemeAlignment(
            metadata=align_matched.metadata,
            total_samples=align_matched.total_samples,
            segments=(
                PhonemeSegment(0, "a", "AA", "open_vowel", 0, 1000, 0.5),
                PhonemeSegment(1, "b", "B", "bilabial", 1200, align_matched.total_samples, 0.5),
            ),
        )


def test_builtin_articulation_s14_alignment_contract_and_optional_local_wav() -> None:
    align = build_articulation_s14_alignment()
    assert align.total_samples == ARTICULATION_S14_TOTAL_SAMPLES
    assert align.metadata.transcript == ARTICULATION_S14_TRANSCRIPT
    assert align.metadata.source_wav_sha256 == ARTICULATION_S14_SHA256
    assert align.metadata.uses_future_audio is True
    assert align.metadata.streaming_claimed is False
    assert align.metadata.final_closure_score_claimed is False

    manners = {s.manner for s in align.segments}
    assert {"bilabial", "labiodental", "rounded_vowel", "rounded_glide", "open_vowel", "pause"} <= manners
    words = [w.word for w in align.word_spans()]
    assert words == [
        "Bob", "packed", "my", "blue", "mug",
        "Five", "very", "fine", "violets",
        "We", "owe", "you", "two",
    ]

    # When the local R2 audition WAV is present in the workspace, verify 100% waveform agreement
    local_wav = REPO_ROOT / ARTICULATION_S14_RELATIVE_PATH
    if local_wav.is_file():
        pcm, meta = load_wav_48k_mono(local_wav)
        track = extract_acoustic_track(pcm)
        ver = align.verify_against_waveform(meta, track, require_sha256_match=True)
        assert ver.ok, f"Local articulation_s14.wav verification failed: {ver.issues}"
        assert ver.sha256_matched
        assert ver.consistent_segments == ver.total_segments
