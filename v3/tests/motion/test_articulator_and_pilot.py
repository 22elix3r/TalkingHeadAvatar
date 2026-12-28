"""Offline CPU tests for coarticulated speech motion timeline and voiced pilot mux verification."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from v3.eval.schema import read_jsonl, validate_trace_events
from v3.motion.acoustic import (
    extract_acoustic_track,
    load_wav_48k_mono,
    pad_pcm_to_timeline_grid,
    write_wav_48k_mono,
)
from v3.motion.alignment import (
    AlignmentMetadata,
    PhonemeAlignment,
    PhonemeSegment,
    build_articulation_s14_alignment,
)
from v3.motion.articulator import ArticulationConfig, build_voiced_pilot_timeline
from v3.motion.pilot import run_voiced_pilot
from v3.portrait.contracts import (
    EVIDENCE_FIXTURE_ANALYTIC,
    KinematicLimits,
    PoseBounds,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
    VIDEO_FPS,
    frame_sample_interval,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = REPO_ROOT / "v3/character/manifest.json"


def _make_short_synthetic_utterance(tmp_path: Path) -> tuple[Path, Path]:
    """Create a short 1.6 s synthetic 48 kHz WAV + verified alignment covering all oral classes."""
    sr = SAMPLE_RATE_HZ
    total_ms = 1600
    n = total_ms * 48
    t = np.arange(n, dtype=np.float32) / float(sr)
    pcm = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(7)

    # 0-60 ms: /B/ bilabial closure (quiet low voice bar)
    pcm[20 * 48 : 60 * 48] = 0.02 * np.sin(2 * np.pi * 150 * t[20 * 48 : 60 * 48])
    # 60-240 ms: /AA/ open vowel
    s0, s1 = 60 * 48, 240 * 48
    pcm[s0:s1] = 0.14 * np.sin(2 * np.pi * 155 * t[s0:s1]) + 0.24 * np.sin(2 * np.pi * 720 * t[s0:s1]) + 0.12 * np.sin(2 * np.pi * 1150 * t[s0:s1])
    # 240-310 ms: /M/ bilabial nasal
    s0, s1 = 240 * 48, 310 * 48
    pcm[s0:s1] = 0.03 * np.sin(2 * np.pi * 155 * t[s0:s1])
    # 310-490 ms: /UW/ rounded vowel
    s0, s1 = 310 * 48, 490 * 48
    pcm[s0:s1] = 0.15 * np.sin(2 * np.pi * 150 * t[s0:s1]) + 0.16 * np.sin(2 * np.pi * 350 * t[s0:s1])
    # 490-610 ms: pause
    # 610-700 ms: /F/ labiodental fricative
    s0, s1 = 610 * 48, 700 * 48
    hp = np.diff(rng.normal(0.0, 1.0, size=s1 - s0).astype(np.float32), n=2, prepend=[0.0, 0.0])
    hp /= float(np.std(hp) + 1e-6)
    pcm[s0:s1] = 0.025 * hp
    # 700-960 ms: /AY/ stressed open diphthong
    s0, s1 = 700 * 48, 960 * 48
    pcm[s0:s1] = 0.15 * np.sin(2 * np.pi * 160 * t[s0:s1]) + 0.26 * np.sin(2 * np.pi * 760 * t[s0:s1]) + 0.15 * np.sin(2 * np.pi * 1450 * t[s0:s1])
    # 960-1140 ms: /S/ sibilant (4.5-8 kHz band; must NOT flap jaw open!)
    s0, s1 = 960 * 48, 1140 * 48
    ts = t[s0:s1]
    env = 0.7 + 0.3 * rng.uniform(-1.0, 1.0, size=s1 - s0).astype(np.float32)
    pcm[s0:s1] = 0.04 * env * (
        np.sin(2 * np.pi * 5300 * ts) + np.sin(2 * np.pi * 6700 * ts) + np.sin(2 * np.pi * 7800 * ts)
    )
    # 1140-1260 ms: pause
    # 1260-1440 ms: /OW/ rounded diphthong
    s0, s1 = 1260 * 48, 1440 * 48
    pcm[s0:s1] = 0.14 * np.sin(2 * np.pi * 150 * t[s0:s1]) + 0.18 * np.sin(2 * np.pi * 500 * t[s0:s1])
    # 1440-1600 ms: trailing silence

    wav_path = tmp_path / "short_synth_48k.wav"
    meta = write_wav_48k_mono(wav_path, pcm)
    segs = (
        PhonemeSegment(0, "bam", "B", "bilabial", 0, 60 * 48, 0.9),
        PhonemeSegment(1, "bam", "AA", "open_vowel", 60 * 48, 240 * 48, 0.95),
        PhonemeSegment(2, "moo", "M", "bilabial", 240 * 48, 310 * 48, 0.9),
        PhonemeSegment(3, "moo", "UW", "rounded_vowel", 310 * 48, 490 * 48, 0.85),
        PhonemeSegment(4, "<p1>", "SIL", "pause", 490 * 48, 610 * 48, 0.0),
        PhonemeSegment(5, "fice", "F", "labiodental", 610 * 48, 700 * 48, 0.85),
        PhonemeSegment(6, "fice", "AY", "open_vowel", 700 * 48, 960 * 48, 0.95),
        PhonemeSegment(7, "fice", "S", "alveolar_fricative", 960 * 48, 1140 * 48, 0.75),
        PhonemeSegment(8, "<p2>", "SIL", "pause", 1140 * 48, 1260 * 48, 0.0),
        PhonemeSegment(9, "owe", "OW", "rounded_vowel", 1260 * 48, 1440 * 48, 0.9),
        PhonemeSegment(10, "<sil>", "SIL", "pause", 1440 * 48, 1600 * 48, 0.0),
    )
    align = PhonemeAlignment(
        metadata=AlignmentMetadata(
            alignment_id="short_synth_unit_v1",
            alignment_mode="offline_synthetic_unit_fixture",
            voice_provenance="synthetic_oscillator_unit_fixture",
            transcript="bam moo fice owe",
            transcript_verification="unit_test_fixture",
            source_wav_relative_path=str(wav_path),
            source_wav_sha256=meta.sha256,
        ),
        total_samples=n,
        segments=segs,
    )
    align_path = tmp_path / "short_align.json"
    align.save(align_path)
    return wav_path, align_path


def test_coarticulated_timeline_anticipatory_closures_yaw_sweep_and_no_flapping(tmp_path: Path) -> None:
    wav_path, align_path = _make_short_synthetic_utterance(tmp_path)
    pcm, meta = load_wav_48k_mono(wav_path)
    align = PhonemeAlignment.load(align_path)
    padded = pad_pcm_to_timeline_grid(pcm, meta, lead_in_frames=36, min_tail_frames=45, align_to_mux_grid=True)
    master_track = extract_acoustic_track(padded.pcm)

    pb = PoseBounds(-12.0, 12.0, -7.0, 7.0, -5.0, 5.0)
    lim = KinematicLimits()
    cfg = ArticulationConfig()
    tl = build_voiced_pilot_timeline(
        padded_audio=padded,
        source_alignment=align,
        master_acoustic=master_track,
        character_revision="rev-test",
        basis_revision="basis-test",
        pose_bounds=pb,
        kinematic_limits=lim,
        config=cfg,
    )

    # Exact 48 kHz integer sample clock
    assert tl.total_samples == tl.total_frames * SAMPLES_PER_FRAME
    assert len(tl.states) == tl.total_frames
    assert tl.diagnostics["pose_bound_violations"] == 0
    assert tl.diagnostics["max_future_lookahead_ms"] == cfg.max_future_lookahead_ms

    # Quiet lead-in (first 0.9 s) & post-speech settled rest (final 0.8 s): zero jaw quiver, living blinks/gaze
    lead_states = tl.states[:27]
    assert max(st.controls["jaw"] for st in lead_states) == 0.0
    assert max(st.controls["blink_l"] for st in tl.states[:36]) > 0.7
    assert max(abs(st.controls["gaze_x"]) for st in tl.states[:36]) > 0.10
    tail_states = tl.states[-24:]
    assert max(st.controls["jaw"] for st in tail_states) == 0.0

    # Anticipatory bilabial closure starts BEFORE acoustic onset (frame 35 = 1.183 s < 1.200 s speech start)
    assert tl.states[35].controls["seal"] > cfg.rest_seal_level + 0.15

    # Every bilabial closure hits strong lip contact (seal >= 0.90, jaw == 0.0) within ±1 frame
    for chk in tl.diagnostics["bilabial_closure_checks"]:
        assert chk["peak_seal"] >= 0.90, f"Weak bilabial seal: {chk}"
        assert chk["jaw_at_peak"] <= 0.02, f"Jaw leaked during bilabial seal: {chk}"

    # Rounded vowels, labiodentals, and open vowels reach distinct restrained targets
    assert 0.48 <= tl.diagnostics["max_round"] <= 0.68
    assert 0.60 <= tl.diagnostics["max_labiodental"] <= 0.85
    assert 0.50 <= tl.diagnostics["max_jaw"] <= 0.80

    # Sibilant /S/ (master time 2.16-2.34 s) must NOT flap jaw open
    s_frames = [st for st in tl.states if 2.18 <= (st.frame_id + 0.5) / VIDEO_FPS <= 2.32]
    assert s_frames
    assert max(st.controls["jaw"] for st in s_frames) < 0.25

    # Gentle yaw sweep through speech exercises both negative and positive yaw smoothly
    speech_yaws = [st.yaw_deg for st in tl.states[36 : 36 + 48]]
    assert min(speech_yaws) <= -4.5
    assert max(speech_yaws) >= 6.0
    assert tl.diagnostics["max_yaw_vel_deg_s"] < lim.max_yaw_vel_deg_s * 0.6


def test_articulation_s14_timeline_bilabial_coverage_cpu() -> None:
    """Pure-CPU check of the canonical articulation_s14 alignment on synthetic silent-safe PCM."""
    align = build_articulation_s14_alignment()
    pcm = np.zeros(align.total_samples, dtype=np.float32)
    from v3.motion.acoustic import WavMetadata

    meta = WavMetadata("dummy", SAMPLE_RATE_HZ, 1, 2, align.total_samples, align.total_samples / SAMPLE_RATE_HZ, align.metadata.source_wav_sha256)
    padded = pad_pcm_to_timeline_grid(pcm, meta, lead_in_frames=36, min_tail_frames=45, align_to_mux_grid=True)
    assert padded.total_samples == 307_200
    assert padded.total_frames == 192
    master_track = extract_acoustic_track(padded.pcm)
    tl = build_voiced_pilot_timeline(
        padded_audio=padded,
        source_alignment=align,
        master_acoustic=master_track,
        character_revision="banana01-gemini-v1",
        basis_revision="basis-test",
        pose_bounds=PoseBounds(-12.0, 12.0, -7.0, 7.0, -5.0, 5.0),
        kinematic_limits=KinematicLimits(),
    )
    assert len(tl.diagnostics["bilabial_closure_checks"]) == 6
    for chk in tl.diagnostics["bilabial_closure_checks"]:
        assert chk["peak_seal"] >= 0.90
        assert chk["jaw_at_peak"] == 0.0


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe required")
def test_voiced_pilot_end_to_end_cpu_fixture_and_exact_mux_verification(tmp_path: Path) -> None:
    wav_path, align_path = _make_short_synthetic_utterance(tmp_path)

    # Use a temporary unvetted copy of manifest so we never rely on GPU weights in CPU tests
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["vetted_by_human"] = False
    manifest["portrait_model"]["weights_source"]["local_root"] = str(tmp_path / "no_weights")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Without --allow-synthetic-fixture, runner must refuse unvetted portrait / missing weights
    with pytest.raises(RuntimeError, match="V3 R1 preflight failed"):
        run_voiced_pilot(
            manifest_path=manifest_path,
            wav_path=wav_path,
            alignment_path=align_path,
            repo_root=REPO_ROOT,
            out_dir=tmp_path / "should_fail",
            lead_in_frames=12,
            min_tail_frames=12,
            allow_synthetic_fixture=False,
        )

    out_dir = tmp_path / "pilot_cpu"
    report = run_voiced_pilot(
        manifest_path=manifest_path,
        wav_path=wav_path,
        alignment_path=align_path,
        repo_root=REPO_ROOT,
        out_dir=out_dir,
        lead_in_frames=12,
        min_tail_frames=12,
        allow_synthetic_fixture=True,
        analytic_only=True,
        device="cpu",
        prefer_nvenc=False,
        compile_models=False,
    )

    assert report["evidence_class"] == EVIDENCE_FIXTURE_ANALYTIC
    assert report["honesty_labels"]["uses_future_audio"] is True
    assert report["honesty_labels"]["streaming_claimed"] is False
    assert report["honesty_labels"]["final_closure_score_claimed"] is False
    assert report["waveform_verification"]["ok"] is True

    # Verify exact decoded A/V start, duration, frame count, and sample-level mux lag
    mux = report["mux_verification"]
    assert mux["ok"] is True, f"Mux verification failed: {mux}"
    assert abs(mux["av_start_delta_ms"]) <= 0.1
    assert abs(mux["av_duration_delta_ms"]) <= 2.0
    assert mux["audio"]["sample_count_diff"] == 0
    assert abs(mux["audio"]["cross_corr_lag_samples"]) <= 2
    assert mux["video"]["opencv_decoded_frames"] == report["shot_contract"]["total_frames"]

    # Verify all review artifacts exist
    for key in (
        "voiced_mp4",
        "silent_mp4",
        "master_audio_wav",
        "target_frames_sheet_png",
        "target_mouth_crops_sheet_png",
        "alignment_curves_png",
        "alignment_json",
        "timeline_json",
        "trace_jsonl",
        "events_jsonl",
    ):
        assert Path(report["artifacts"][key]).is_file(), f"Missing artifact {key}"

    # Validate canonical R0 events.jsonl schema
    events = read_jsonl(Path(report["artifacts"]["events_jsonl"]))
    res = validate_trace_events(events)
    assert res.ok, f"Invalid events.jsonl: {res.issues}"
    assert len(events) == report["shot_contract"]["total_frames"]
    s_last0, s_last1 = frame_sample_interval(len(events) - 1)
    assert events[-1]["first_sample"] == s_last0
    assert events[-1]["end_sample"] == s_last1
