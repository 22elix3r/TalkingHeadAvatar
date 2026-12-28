"""Reproducible V3 R1 voiced diagnostic & R3 timing pilot runner.

Renders a short, playable, AI-disclosed 720p30 video of the vetted fictional portrait
saying a verified local synthetic dots utterance (`articulation_s14.wav`) using:
- Existing `LivePortraitRenderer` (or offline CPU `AnalyticFixtureRenderer` in fixture mode)
- Existing `WholeShotCompositor` with whole-head blend and fixed yaw sign
- Existing `v3/character/manifest.json` and `v3/artifacts/r1/rotation_final/calibration.json`
- Exact 48 kHz integer sample clock (`1,600` samples/frame @ 30 fps) and exact mux timing
  verified via `ffprobe` + decoded PCM cross-correlation + decoded H.264 frame inspection.

All GPU runs must be serialized with `flock v3/.gpu.lock`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

from v3.eval.probe_trace import export_events
from v3.portrait.calibrate import AnalyticFixtureObserver, calibrate_portrait
from v3.portrait.compose import (
    WholeShotCompositor,
    build_raw_vs_compressed_panel,
    extract_diagnostic_crops,
)
from v3.portrait.contracts import (
    CalibrationPack,
    EVIDENCE_FIXTURE_ANALYTIC,
    EVIDENCE_FIXTURE_REAL_WEIGHTS,
    MOVING_REGION_SIZE,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
    TraceEvent,
    VIDEO_FPS,
    frame_sample_interval,
    kinematic_limits_from_manifest,
    load_manifest,
    pose_bounds_from_manifest,
    run_preflight,
)
from v3.portrait.liveportrait_model import load_liveportrait_human_bundle
from v3.portrait.render import (
    AnalyticFixtureRenderer,
    CharacterSourcePack,
    LivePortraitRenderer,
    build_synthetic_fixture_pack,
    load_vetted_character_pack,
)

from .acoustic import (
    extract_acoustic_track,
    load_wav_48k_mono,
    pad_pcm_to_timeline_grid,
    write_wav_48k_mono,
)
from .alignment import (
    ARTICULATION_S14_RELATIVE_PATH,
    PhonemeAlignment,
    build_articulation_s14_alignment,
)
from .articulator import (
    ArticulationConfig,
    CoarticulatedTimelineResult,
    build_voiced_pilot_timeline,
)

DEFAULT_CALIBRATION_PATH = Path("v3/artifacts/r1/rotation_final/calibration.json")
DEFAULT_MANIFEST_PATH = Path("v3/character/manifest.json")
DEFAULT_WAV_PATH = Path(ARTICULATION_S14_RELATIVE_PATH)
DEFAULT_OUT_DIR = Path("v3/artifacts/voiced_pilot")


def _query_nvidia_smi_used_mib() -> float | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


def _pick_h264_encoder(prefer_nvenc: bool = True) -> tuple[str, list[str]]:
    if prefer_nvenc and shutil.which("ffmpeg"):
        try:
            enc_list = subprocess.check_output(
                ["ffmpeg", "-hide_banner", "-encoders"], text=True, timeout=5
            )
            if "h264_nvenc" in enc_list:
                probe = subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "color=c=black:s=256x256:d=0.05:r=30",
                        "-c:v",
                        "h264_nvenc",
                        "-bf",
                        "0",
                        "-f",
                        "null",
                        "-",
                    ],
                    capture_output=True,
                    timeout=8,
                )
                if probe.returncode == 0:
                    return (
                        "h264_nvenc",
                        [
                            "-c:v",
                            "h264_nvenc",
                            "-preset",
                            "p4",
                            "-tune",
                            "ll",
                            "-bf",
                            "0",
                            "-g",
                            str(VIDEO_FPS),
                            "-rc",
                            "vbr",
                            "-b:v",
                            "6000k",
                            "-maxrate",
                            "8000k",
                            "-bufsize",
                            "3000k",
                        ],
                    )
        except Exception:
            pass
    return (
        "libx264",
        [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-tune",
            "zerolatency",
            "-bf",
            "0",
            "-g",
            str(VIDEO_FPS),
            "-crf",
            "18",
        ],
    )


def _percentiles_ms(values_ns: Sequence[int]) -> dict[str, float]:
    if not values_ns:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}
    arr = np.asarray(values_ns, dtype=np.float64) / 1e6
    return {
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
    }


def _decode_video_frames(mp4_path: Path, frame_indices: Sequence[int]) -> tuple[dict[int, np.ndarray], int]:
    """Decode requested 0-based RGB frames and count exact total decoded frames."""
    want = set(int(i) for i in frame_indices)
    out: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open encoded MP4: {mp4_path}")
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx in want:
                out[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()
    return out, idx


def verify_muxed_av(
    mp4_path: Path,
    reference_wav_path: Path,
    *,
    expected_frames: int,
    expected_samples: int,
    speech_first_sample: int,
    speech_end_sample: int,
    max_lag_search_samples: int = 1600,
) -> dict[str, Any]:
    """Verify exact decoded A/V start, duration, frame count, and sample-level mux lag."""
    if shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None:
        raise RuntimeError("ffprobe and ffmpeg are required to verify muxed A/V timing.")

    probe_raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(mp4_path),
        ],
        text=True,
        timeout=15,
    )
    probe = json.loads(probe_raw)
    v_stream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "audio"), None)
    if v_stream is None or a_stream is None:
        raise RuntimeError(f"Expected both video and audio streams in {mp4_path}")

    # Decode audio stream back to 48 kHz mono PCM_16 for exact sample count & lag check
    dec_bytes = subprocess.check_output(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(mp4_path),
            "-map",
            "0:a:0",
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE_HZ),
            "-",
        ],
        timeout=30,
    )
    dec_pcm = np.frombuffer(dec_bytes, dtype="<i2").astype(np.float64) / 32768.0
    ref_pcm_f32, _ = load_wav_48k_mono(reference_wav_path)
    ref_pcm = ref_pcm_f32.astype(np.float64)

    # Cross-correlate over the speech span to detect any mux priming offset or drift
    s0 = max(0, int(speech_first_sample))
    s1 = min(len(ref_pcm), int(speech_end_sample))
    ref_seg = ref_pcm[s0:s1]
    ref_norm = float(np.linalg.norm(ref_seg)) + 1e-12
    best_lag = 0
    best_corr = -1.0
    # Coarse search every 4 samples, then exact ±8 sample fine search
    for lag in range(-max_lag_search_samples, max_lag_search_samples + 1, 4):
        a0 = s0 + lag
        a1 = s1 + lag
        if a0 < 0 or a1 > len(dec_pcm):
            continue
        seg = dec_pcm[a0:a1]
        corr = float(np.dot(ref_seg, seg)) / (ref_norm * (float(np.linalg.norm(seg)) + 1e-12))
        if corr > best_corr:
            best_corr = corr
            best_lag = lag
    coarse_best = best_lag
    for lag in range(coarse_best - 8, coarse_best + 9):
        a0 = s0 + lag
        a1 = s1 + lag
        if a0 < 0 or a1 > len(dec_pcm):
            continue
        seg = dec_pcm[a0:a1]
        corr = float(np.dot(ref_seg, seg)) / (ref_norm * (float(np.linalg.norm(seg)) + 1e-12))
        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    expected_dur_s = expected_samples / float(SAMPLE_RATE_HZ)
    v_start = float(v_stream.get("start_time", 0.0))
    a_start = float(a_stream.get("start_time", 0.0))
    v_dur = float(v_stream.get("duration", 0.0))
    a_dur = float(a_stream.get("duration", 0.0))
    v_nb_frames = int(v_stream.get("nb_frames", 0))
    a_sr = int(a_stream.get("sample_rate", 0))
    sample_diff = int(len(dec_pcm) - expected_samples)
    lag_ms = best_lag * 1000.0 / float(SAMPLE_RATE_HZ)

    ok = (
        abs(v_start) <= 1e-5
        and abs(a_start) <= 1e-5
        and abs(v_dur - expected_dur_s) <= 0.002
        and abs(a_dur - expected_dur_s) <= 0.002
        and v_nb_frames == expected_frames
        and int(v_stream.get("width", 0)) == OUTPUT_WIDTH
        and int(v_stream.get("height", 0)) == OUTPUT_HEIGHT
        and a_sr == SAMPLE_RATE_HZ
        and abs(sample_diff) <= 4
        and abs(best_lag) <= 4
        and best_corr >= 0.99
    )

    return {
        "ok": bool(ok),
        "expected_duration_s": round(expected_dur_s, 6),
        "expected_frames": expected_frames,
        "expected_audio_samples_48k": expected_samples,
        "video": {
            "codec": v_stream.get("codec_name"),
            "width": int(v_stream.get("width", 0)),
            "height": int(v_stream.get("height", 0)),
            "avg_frame_rate": v_stream.get("avg_frame_rate"),
            "nb_frames": v_nb_frames,
            "start_time_s": round(v_start, 6),
            "duration_s": round(v_dur, 6),
        },
        "audio": {
            "codec": a_stream.get("codec_name"),
            "sample_rate_hz": a_sr,
            "channels": int(a_stream.get("channels", 0)),
            "start_time_s": round(a_start, 6),
            "duration_s": round(a_dur, 6),
            "decoded_samples_48k": int(len(dec_pcm)),
            "sample_count_diff": sample_diff,
            "cross_corr_lag_samples": int(best_lag),
            "cross_corr_lag_ms": round(lag_ms, 4),
            "cross_corr_pearson": round(best_corr, 6),
        },
        "av_start_delta_ms": round((a_start - v_start) * 1000.0, 4),
        "av_duration_delta_ms": round((a_dur - v_dur) * 1000.0, 4),
    }


def _render_alignment_curves_plot(
    timeline: CoarticulatedTimelineResult,
    padded_pcm: np.ndarray,
    out_path: Path,
) -> str:
    """Render an auditable waveform + phonetic boundary + oral/pose curve plot."""
    W = 1600
    dur = timeline.total_samples / float(SAMPLE_RATE_HZ)

    def t_to_x(t_s: float) -> int:
        return int(np.clip(round((t_s / max(1e-6, dur)) * (W - 80)) + 60, 60, W - 20))

    # Panels: header(42) + waveform(130) + oral controls(190) + head/gaze/blink(160) + footer(34)
    H_hdr, H_wav, H_oral, H_head, H_ftr = 42, 130, 190, 160, 34
    H = H_hdr + H_wav + H_oral + H_head + H_ftr
    img = np.full((H, W, 3), 20, dtype=np.uint8)

    # Header
    hdr_txt = (
        f"Voiced Pilot Alignment & Governed Curves | offline alignment (future lookahead <= "
        f"{timeline.config.max_future_lookahead_ms:.0f} ms) | synthetic dots voice | 48 kHz / 30 fps"
    )
    cv2.putText(img, hdr_txt, (16, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (238, 242, 248), 1, cv2.LINE_AA)

    y_wav0 = H_hdr
    y_oral0 = y_wav0 + H_wav
    y_head0 = y_oral0 + H_oral
    y_ftr0 = y_head0 + H_head

    # Subtle panel separators & time ticks every 0.5 s
    for y in (y_wav0, y_oral0, y_head0, y_ftr0):
        cv2.line(img, (60, y), (W - 20, y), (55, 58, 66), 1)
    for half_s in range(0, int(dur * 2) + 1):
        ts = half_s * 0.5
        x = t_to_x(ts)
        cv2.line(img, (x, y_wav0), (x, y_ftr0), (36, 38, 44), 1)
        cv2.putText(img, f"{ts:.1f}s", (x - 14, y_ftr0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 185, 195), 1, cv2.LINE_AA)

    # Shade phonetic word spans and highlight bilabials/rounded/labiodental
    manner_colors = {
        "bilabial": (75, 42, 42),
        "labiodental": (42, 68, 46),
        "rounded_vowel": (42, 54, 82),
        "rounded_glide": (42, 54, 82),
    }
    for seg in timeline.master_alignment.segments:
        col = manner_colors.get(seg.manner)
        if col is not None:
            x0, x1 = t_to_x(seg.start_s), max(t_to_x(seg.start_s) + 2, t_to_x(seg.end_s))
            img[y_oral0 + 2 : y_head0 - 2, x0:x1] = col

    # Word labels above waveform
    for idx, wsp in enumerate(timeline.master_alignment.word_spans()):
        x0 = t_to_x(wsp.start_s)
        x1 = t_to_x(wsp.end_s)
        cv2.line(img, (x0, y_wav0), (x0, y_wav0 + H_wav), (64, 68, 78), 1)
        y_lbl = y_wav0 + (18 if idx % 2 == 0 else 32)
        cv2.putText(img, wsp.word, (x0 + 2, y_lbl), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 224, 232), 1, cv2.LINE_AA)

    # Waveform
    mid_w = y_wav0 + H_wav // 2 + 12
    for px in range(60, W - 20):
        u0 = (px - 60) / float(W - 80)
        u1 = (px - 59) / float(W - 80)
        s0 = int(u0 * len(padded_pcm))
        s1 = max(s0 + 1, int(u1 * len(padded_pcm)))
        seg = padded_pcm[s0:min(len(padded_pcm), s1)]
        if len(seg) > 0:
            y_hi = int(mid_w - float(np.max(seg)) * 48)
            y_lo = int(mid_w - float(np.min(seg)) * 48)
            cv2.line(img, (px, max(y_wav0 + 36, y_hi)), (px, min(y_oral0 - 4, y_lo)), (120, 210, 255), 1)

    # Oral curves (governed 30 fps)
    ft = timeline.frame_times_s
    oral_specs = (
        ("seal", (255, 95, 95), "seal (bilabial)"),
        ("jaw", (255, 215, 85), "jaw"),
        ("round", (105, 175, 255), "round (/u oU w/)"),
        ("labiodental", (110, 235, 130), "labiodental (/f v/)"),
        ("spread", (210, 145, 255), "spread"),
    )
    for idx, (cname, bgr, legend) in enumerate(oral_specs):
        vals = timeline.governed_frame_curves[cname]
        pts = np.array(
            [
                [t_to_x(float(ft[i])), int(y_head0 - 16 - np.clip((float(vals[i]) + 0.15) / 1.20, 0.0, 1.0) * (H_oral - 38))]
                for i in range(len(ft))
            ],
            dtype=np.int32,
        )
        cv2.polylines(img, [pts], False, bgr, 2, cv2.LINE_AA)
        cv2.putText(img, legend, (72 + idx * 170, y_oral0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, bgr, 1, cv2.LINE_AA)

    # Head pose (yaw scaled to [-12, +12]), gaze_x, blink
    yaw_vals = timeline.governed_frame_curves["yaw_deg"]
    gaze_vals = timeline.governed_frame_curves["gaze_x"]
    blink_vals = timeline.governed_frame_curves["blink_l"]
    head_mid = y_head0 + H_head // 2 + 6
    cv2.line(img, (60, head_mid), (W - 20, head_mid), (52, 56, 64), 1)
    head_specs = (
        (yaw_vals / 12.0, (90, 225, 245), "yaw / 12 deg"),
        (gaze_vals, (245, 180, 90), "gaze_x"),
        (blink_vals, (235, 110, 195), "blink"),
    )
    for idx, (arr, bgr, legend) in enumerate(head_specs):
        pts = np.array(
            [
                [t_to_x(float(ft[i])), int(head_mid - np.clip(float(arr[i]), -1.0, 1.0) * (H_head * 0.36))]
                for i in range(len(ft))
            ],
            dtype=np.int32,
        )
        cv2.polylines(img, [pts], False, bgr, 2, cv2.LINE_AA)
        cv2.putText(img, legend, (72 + idx * 170, y_head0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, bgr, 1, cv2.LINE_AA)

    # Left axis labels
    cv2.putText(img, "PCM", (10, y_wav0 + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 215, 225), 1, cv2.LINE_AA)
    cv2.putText(img, "ORAL", (8, y_oral0 + 95), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 215, 225), 1, cv2.LINE_AA)
    cv2.putText(img, "HEAD", (8, y_head0 + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 215, 225), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    return str(out_path)


def _render_target_contact_sheets(
    decoded_frames: dict[int, np.ndarray],
    timeline: CoarticulatedTimelineResult,
    src_pack: CharacterSourcePack,
    out_dir: Path,
) -> tuple[str, str]:
    """Build full-frame 4x3 contact sheet and zoomed 4x3 mouth-crop inspection sheet."""
    ordered = sorted(timeline.key_event_frames.items(), key=lambda kv: kv[0])
    cols = 4
    rows = int(np.ceil(len(ordered) / float(cols)))
    tile_w, tile_h = 384, 216
    crop_w, crop_h = 360, 240

    def _active_word_phoneme(t_s: float) -> str:
        sample = int(round(t_s * SAMPLE_RATE_HZ))
        for seg in timeline.master_alignment.segments:
            if seg.start_sample <= sample < seg.end_sample:
                return f"{seg.word} /{seg.phoneme}/"
        return "rest"

    full_grid_rows: list[np.ndarray] = []
    crop_grid_rows: list[np.ndarray] = []
    for r in range(rows):
        row_full = []
        row_crop = []
        for c in range(cols):
            idx = r * cols + c
            if idx >= len(ordered):
                row_full.append(np.full((tile_h, tile_w, 3), 24, dtype=np.uint8))
                row_crop.append(np.full((crop_h, crop_w, 3), 24, dtype=np.uint8))
                continue
            tag, fidx = ordered[idx]
            frame = decoded_frames[fidx]
            st = timeline.states[fidx]
            t_s = (fidx + 0.5) / float(VIDEO_FPS)
            wp = _active_word_phoneme(t_s)

            # Full 720p tile
            tile = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            line1 = f"{tag} | f{fidx:03d} ({t_s:.2f}s)"
            line2 = f"{wp} | yaw={st.yaw_deg:+.1f}d s={st.controls['seal']:.2f} j={st.controls['jaw']:.2f} r={st.controls['round']:.2f} f={st.controls['labiodental']:.2f}"
            cv2.rectangle(tile, (0, 0), (tile_w, 34), (18, 20, 24), -1)
            cv2.putText(tile, line1, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (245, 247, 250), 1, cv2.LINE_AA)
            cv2.putText(tile, line2, (6, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (190, 225, 255), 1, cv2.LINE_AA)
            row_full.append(tile)

            # Zoomed mouth crop from decoded H.264 720p frame
            m_crop = extract_diagnostic_crops(frame, src_pack.crop_transform, src_pack.roi_anchors)["mouth"]
            mc = cv2.resize(m_crop, (crop_w, crop_h), interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(mc, (0, 0), (crop_w, 36), (18, 20, 24), -1)
            cv2.putText(mc, line1, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 247, 250), 1, cv2.LINE_AA)
            cv2.putText(mc, line2, (6, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (190, 225, 255), 1, cv2.LINE_AA)
            row_crop.append(mc)
        full_grid_rows.append(np.hstack(row_full))
        crop_grid_rows.append(np.hstack(row_crop))

    hdr_f = np.full((38, tile_w * cols, 3), 24, dtype=np.uint8)
    cv2.putText(
        hdr_f,
        f"Voiced Pilot Decoded H.264 Target Frames (1280x720@30fps) | {src_pack.character_revision} | offline alignment + synthetic dots voice",
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (242, 244, 248),
        1,
        cv2.LINE_AA,
    )
    full_sheet = np.vstack([hdr_f, *full_grid_rows])

    hdr_c = np.full((38, crop_w * cols, 3), 24, dtype=np.uint8)
    cv2.putText(
        hdr_c,
        "Voiced Pilot Decoded H.264 Mouth Crops (2x zoom) | Check bilabial seal, rounding, labiodental, yaw lip-drift fix",
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (242, 244, 248),
        1,
        cv2.LINE_AA,
    )
    crop_sheet = np.vstack([hdr_c, *crop_grid_rows])

    p_full = out_dir / "target_frames_sheet.png"
    p_crop = out_dir / "target_mouth_crops_sheet.png"
    cv2.imwrite(str(p_full), cv2.cvtColor(full_sheet, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(p_crop), cv2.cvtColor(crop_sheet, cv2.COLOR_RGB2BGR))
    return str(p_full), str(p_crop)


def run_voiced_pilot(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    calibration_path: Path = DEFAULT_CALIBRATION_PATH,
    wav_path: Path = DEFAULT_WAV_PATH,
    alignment_path: Path | None = None,
    repo_root: Path = Path("."),
    out_dir: Path = DEFAULT_OUT_DIR,
    lead_in_frames: int = 36,
    min_tail_frames: int = 45,
    allow_synthetic_fixture: bool = False,
    analytic_only: bool = False,
    device: str = "cuda",
    prefer_nvenc: bool = True,
    compile_models: bool = True,
    config: ArticulationConfig | None = None,
) -> dict[str, Any]:
    """Execute the end-to-end R1 voiced diagnostic pilot and verify muxed A/V integrity."""
    repo_root = repo_root.resolve()
    manifest_path = manifest_path if manifest_path.is_absolute() else repo_root / manifest_path
    calibration_path = calibration_path if calibration_path.is_absolute() else repo_root / calibration_path
    wav_path = wav_path if wav_path.is_absolute() else repo_root / wav_path
    out_dir = out_dir if out_dir.is_absolute() else repo_root / out_dir

    manifest = load_manifest(manifest_path)
    pf = run_preflight(manifest, repo_root, verify_weight_hashes=True)
    if analytic_only and not allow_synthetic_fixture:
        raise RuntimeError("Preflight failed: --analytic-only requires --allow-synthetic-fixture")
    if not pf.ok_for_qualifying_run and not allow_synthetic_fixture:
        raise RuntimeError(pf.format_failure())

    out_dir.mkdir(parents=True, exist_ok=True)
    pose_bounds = pose_bounds_from_manifest(manifest)
    kin_limits = kinematic_limits_from_manifest(manifest)

    # 1. Load source speech PCM + verify offline phonetic alignment against real waveform
    src_pcm, src_wav_meta = load_wav_48k_mono(wav_path)
    src_acoustic = extract_acoustic_track(src_pcm)
    if alignment_path is not None:
        ap = alignment_path if alignment_path.is_absolute() else repo_root / alignment_path
        source_alignment = PhonemeAlignment.load(ap)
    else:
        source_alignment = build_articulation_s14_alignment()

    ver_report = source_alignment.verify_against_waveform(
        src_wav_meta,
        src_acoustic,
        require_sha256_match=(alignment_path is None),
    )
    if not ver_report.ok:
        raise RuntimeError(f"Offline alignment failed waveform verification: {ver_report.issues}")

    # 2. Embed untouched speech PCM onto exact 48 kHz master timeline & write reference WAV
    padded = pad_pcm_to_timeline_grid(
        src_pcm,
        src_wav_meta,
        lead_in_frames=lead_in_frames,
        min_tail_frames=min_tail_frames,
        align_to_mux_grid=True,
    )
    master_wav_path = out_dir / "voiced_pilot_audio_48k.wav"
    master_wav_meta = write_wav_48k_mono(master_wav_path, padded.pcm, sample_rate_hz=SAMPLE_RATE_HZ)
    master_acoustic = extract_acoustic_track(padded.pcm)

    # 3. Load approved character pack, renderer, and calibration (strict revision check!)
    use_real_weights = bool(pf.weights_verified and not analytic_only)
    gpu_used_before = _query_nvidia_smi_used_mib()
    if pf.portrait_vetted and use_real_weights:
        src_pack = load_vetted_character_pack(manifest, repo_root)
    else:
        ev = EVIDENCE_FIXTURE_REAL_WEIGHTS if use_real_weights else EVIDENCE_FIXTURE_ANALYTIC
        src_pack = build_synthetic_fixture_pack(evidence_class=ev)

    if use_real_weights:
        use_dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        if use_dev.startswith("cuda"):
            os.environ.setdefault(
                "TORCHINDUCTOR_CACHE_DIR",
                str((repo_root / "v3/.local/r1/inductor_cache").resolve()),
            )
            torch.cuda.reset_peak_memory_stats()
        bundle = load_liveportrait_human_bundle(manifest, repo_root, device=use_dev)
        renderer: LivePortraitRenderer | AnalyticFixtureRenderer = LivePortraitRenderer(
            bundle,
            pose_bounds=pose_bounds,
            use_fp16=use_dev.startswith("cuda"),
            compile_models=(compile_models and use_dev.startswith("cuda")),
            evidence_class=src_pack.evidence_class,
        )
        cache = renderer.prepare_source(src_pack.source_crop_512, src_pack.character_revision)
        if not calibration_path.is_file():
            raise FileNotFoundError(f"Expected calibration file at {calibration_path}")
        calibration = CalibrationPack.load(calibration_path)
        calibration.verify_revision(src_pack.character_revision)
        comp_device = use_dev
    else:
        renderer = AnalyticFixtureRenderer(pose_bounds=pose_bounds)
        cache = renderer.prepare_source(src_pack.source_crop_512, src_pack.character_revision)
        calibration = calibrate_portrait(
            renderer,
            src_pack,
            observer=AnalyticFixtureObserver(renderer),
            pose_bounds=pose_bounds,
            probe_eps=0.025,
            lambda_leak=8.0,
            lambda_reg=1e-2,
            max_latent_norm=1.5,
        )
        comp_device = "cpu"

    # 4. Build coarticulated speech + continuous listening/yaw timeline
    timeline = build_voiced_pilot_timeline(
        padded_audio=padded,
        source_alignment=source_alignment,
        master_acoustic=master_acoustic,
        character_revision=calibration.character_revision,
        basis_revision=calibration.basis_revision,
        pose_bounds=pose_bounds,
        kinematic_limits=kin_limits,
        control_bounds=calibration.bounds_map(),
        config=config,
    )

    # Save auditable alignment + timeline JSON + curves plot
    alignment_out = out_dir / "alignment.json"
    alignment_payload = timeline.master_alignment.to_dict()
    alignment_payload["waveform_verification"] = ver_report.to_dict()
    alignment_payload["master_timeline_mapping"] = {
        "lead_in_samples": padded.lead_in_samples,
        "speech_first_sample": padded.speech_first_sample,
        "speech_end_sample": padded.speech_end_sample,
        "tail_pad_samples": padded.tail_pad_samples,
        "total_samples": padded.total_samples,
        "total_frames": padded.total_frames,
    }
    alignment_out.write_text(json.dumps(alignment_payload, indent=2) + "\n", encoding="utf-8")

    timeline_out = out_dir / "timeline.json"
    timeline_out.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "character_revision": calibration.character_revision,
                "basis_revision": calibration.basis_revision,
                "sample_rate_hz": SAMPLE_RATE_HZ,
                "fps": VIDEO_FPS,
                "total_frames": timeline.total_frames,
                "total_samples": timeline.total_samples,
                "diagnostics": timeline.diagnostics,
                "key_event_frames": timeline.key_event_frames,
                "frames": [
                    {
                        "frame_id": st.frame_id,
                        "first_sample": frame_sample_interval(st.frame_id)[0],
                        "end_sample": frame_sample_interval(st.frame_id)[1],
                        "time_mid_s": round((st.frame_id + 0.5) / float(VIDEO_FPS), 4),
                        "label": st.label,
                        "yaw_deg": round(st.yaw_deg, 4),
                        "pitch_deg": round(st.pitch_deg, 4),
                        "roll_deg": round(st.roll_deg, 4),
                        "controls": {k: round(float(v), 4) for k, v in st.controls.items()},
                    }
                    for st in timeline.states
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    curves_png = _render_alignment_curves_plot(timeline, padded.pcm, out_dir / "alignment_curves.png")

    # 5. Render all frames through WholeShotCompositor and encode H.264 low-delay BT.709
    disclosure_label = str(manifest["disclosure"]["label"])
    compositor = WholeShotCompositor(
        src_pack,
        fps=VIDEO_FPS,
        oral_atlas=None,
        enable_oral_interior=False,
        disclosure_label=disclosure_label,
        device=comp_device,
    )

    # Warmup 4 frames so CUDA graphs / cuDNN settle before timed pass
    compositor.reset_dynamics()
    for _ in range(4):
        reg_w = renderer.render_state(
            timeline.states[0],
            calibration,
            use_stitching=True,
            return_cpu_rgb=not compositor.use_cuda,
        )
        compositor.compose(
            reg_w.rgb_512,
            timeline.states[0],
            stamp_disclosure=True,
            evidence_class=renderer.evidence_class,
            face_gpu_512=reg_w.rgb_512_gpu,
        )

    silent_mp4 = out_dir / "voiced_pilot_720p30_silent.mp4"
    voiced_mp4 = out_dir / "voiced_pilot_720p30.mp4"
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to encode and mux voiced_pilot_720p30.mp4")

    encoder_name, enc_args = _pick_h264_encoder(prefer_nvenc=prefer_nvenc and use_real_weights)
    enc_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}",
        "-r",
        str(VIDEO_FPS),
        "-i",
        "-",
        *enc_args,
        "-pix_fmt",
        "yuv420p",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-movflags",
        "+faststart",
        str(silent_mp4),
    ]
    ffmpeg_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    compositor.reset_dynamics()
    run_id = f"r1-voiced-pilot-{int(time.time())}"
    session_id = "r1-voiced-pilot-s14"
    trace_path = out_dir / "trace.jsonl"

    key_idx_to_tag = {fidx: tag for tag, fidx in timeline.key_event_frames.items()}
    raw_keyframes: dict[int, np.ndarray] = {}
    render_ns_list: list[int] = []
    compose_ns_list: list[int] = []
    pipe_ns_list: list[int] = []
    frame_times_ns: list[int] = []
    seam_list: list[float] = []
    bg_restore_list: list[float] = []
    prev_u8: np.ndarray | None = None
    temporal_diffs: list[float] = []

    t_stream0 = time.perf_counter()
    with trace_path.open("w", encoding="utf-8") as tf:
        for seq, st in enumerate(timeline.states):
            s_start, s_end = frame_sample_interval(st.frame_id)
            t_f0 = time.perf_counter_ns()
            reg = renderer.render_state(
                st,
                calibration,
                use_stitching=True,
                return_cpu_rgb=not compositor.use_cuda,
            )
            frame_720p, diag = compositor.compose(
                reg.rgb_512,
                st,
                stamp_disclosure=True,
                evidence_class=renderer.evidence_class,
                face_gpu_512=reg.rgb_512_gpu,
            )
            assert ffmpeg_proc.stdin is not None
            ffmpeg_proc.stdin.write(frame_720p.tobytes())
            total_ns = time.perf_counter_ns() - t_f0

            render_ns_list.append(reg.render_ns)
            compose_ns_list.append(diag.compose_ns)
            pipe_ns_list.append(total_ns)
            seam_list.append(diag.boundary_seam_l1_linear)
            bg_restore_list.append(diag.background_restoration_l1_u8)
            if prev_u8 is not None:
                temporal_diffs.append(
                    float(np.mean(np.abs(frame_720p.astype(np.float32) - prev_u8.astype(np.float32))))
                )
            prev_u8 = frame_720p

            if st.frame_id in key_idx_to_tag:
                raw_keyframes[st.frame_id] = frame_720p.copy()

            ev = TraceEvent(
                run=run_id,
                session=session_id,
                turn=st.turn,
                epoch=st.epoch,
                seq=seq,
                event="frame_composed",
                clock_id="master_48khz_monotonic",
                monotonic_ns=time.monotonic_ns(),
                capture_sample=s_start,
                source_sample_start=s_start,
                source_sample_end=s_end,
                rate_hz=SAMPLE_RATE_HZ,
                media_pts=s_start,
                frame_id=st.frame_id,
                queue_age_ns=0,
                service_ns=total_ns,
                uncertainty_ns=0,
                outcome="ok",
                synthetic_or_measured="measured" if use_real_weights else "synthetic",
                evidence_class=renderer.evidence_class,
                character_revision=calibration.character_revision,
                basis_revision=calibration.basis_revision,
                details={
                    "label": st.label,
                    "render_ns": reg.render_ns,
                    "compose_ns": diag.compose_ns,
                    "surface_idx": reg.surface_idx,
                    "yaw_deg": round(st.yaw_deg, 3),
                    "pitch_deg": round(st.pitch_deg, 3),
                    "roll_deg": round(st.roll_deg, 3),
                    "seal": round(st.controls["seal"], 3),
                    "jaw": round(st.controls["jaw"], 3),
                    "round": round(st.controls["round"], 3),
                    "labiodental": round(st.controls["labiodental"], 3),
                    "seam_l1_linear": round(diag.boundary_seam_l1_linear, 5),
                },
            )
            frame_times_ns.append(ev.monotonic_ns)
            tf.write(ev.to_json_line() + "\n")

    stream_elapsed_s = time.perf_counter() - t_stream0
    assert ffmpeg_proc.stdin is not None
    ffmpeg_proc.stdin.close()
    rc = ffmpeg_proc.wait(timeout=60)
    if rc != 0:
        raise RuntimeError(f"ffmpeg H.264 encode failed with exit code {rc}")

    # 6. Mux exact 48 kHz audio onto bit-identical H.264 video stream
    mux_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(silent_mp4),
        "-i",
        str(master_wav_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        str(SAMPLE_RATE_HZ),
        "-ac",
        "1",
        "-movflags",
        "+faststart",
        str(voiced_mp4),
    ]
    subprocess.run(mux_cmd, check=True, timeout=60)

    # 7. Verify decoded A/V timing + decode target frames from final muxed MP4
    mux_verification = verify_muxed_av(
        voiced_mp4,
        master_wav_path,
        expected_frames=timeline.total_frames,
        expected_samples=timeline.total_samples,
        speech_first_sample=padded.speech_first_sample,
        speech_end_sample=padded.speech_end_sample,
    )
    decoded_targets, decoded_total_frames = _decode_video_frames(
        voiced_mp4, sorted(raw_keyframes.keys())
    )
    mux_verification["video"]["opencv_decoded_frames"] = decoded_total_frames
    if decoded_total_frames != timeline.total_frames:
        mux_verification["ok"] = False

    target_sheet_png, mouth_crops_png = _render_target_contact_sheets(
        decoded_targets, timeline, src_pack, out_dir
    )

    # Save raw vs H.264 diagnostic comparison panels on 4 representative frames
    comparison_tags = (
        "02_anticipatory_bilabial_onset",
        "06_rounded_u_blue",
        "07_labiodental_f_pos_yaw",
        "08_open_vowel_peak_pos_yaw",
    )
    compression_panels: dict[str, Any] = {}
    for tag in comparison_tags:
        fidx = timeline.key_event_frames.get(tag)
        if fidx is not None and fidx in raw_keyframes and fidx in decoded_targets:
            panel, metrics = build_raw_vs_compressed_panel(
                raw_keyframes[fidx],
                decoded_targets[fidx],
                src_pack.crop_transform,
                src_pack.roi_anchors,
                title=f"Voiced Pilot Frame {fidx} ({tag}) | {encoder_name} | {renderer.evidence_class}",
            )
            cmp_p = out_dir / f"compare_raw_vs_h264_{fidx:04d}_{tag}.png"
            cv2.imwrite(str(cmp_p), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
            compression_panels[tag] = {
                "frame_id": fidx,
                "time_s": round((fidx + 0.5) / float(VIDEO_FPS), 4),
                "panel_png": str(cmp_p),
                "metrics": metrics,
            }

    events_path = export_events(trace_path)
    gpu_used_after = _query_nvidia_smi_used_mib()
    period_ns = 1_000_000_000 / float(VIDEO_FPS)
    frame_gaps = [b - a for a, b in zip(frame_times_ns, frame_times_ns[1:])]

    review_timestamps = [
        {
            "tag": tag,
            "frame_id": fidx,
            "time_s": round((fidx + 0.5) / float(VIDEO_FPS), 4),
            "first_sample_48k": frame_sample_interval(fidx)[0],
            "yaw_deg": round(timeline.states[fidx].yaw_deg, 2),
            "pitch_deg": round(timeline.states[fidx].pitch_deg, 2),
            "controls": {
                k: round(float(timeline.states[fidx].controls[k]), 3)
                for k in ("seal", "jaw", "round", "labiodental", "spread", "blink_l", "gaze_x")
            },
        }
        for tag, fidx in sorted(timeline.key_event_frames.items())
    ]

    report: dict[str, Any] = {
        "schema_version": 1,
        "role": "r1_voiced_pilot_r3_foundation",
        "run_id": run_id,
        "evidence_class": renderer.evidence_class,
        "honesty_labels": {
            "alignment_mode": source_alignment.metadata.alignment_mode,
            "voice_provenance": source_alignment.metadata.voice_provenance,
            "voice_selection_status": source_alignment.metadata.voice_selection_status,
            "uses_future_audio": True,
            "max_future_lookahead_ms": timeline.config.max_future_lookahead_ms,
            "streaming_claimed": False,
            "final_closure_score_claimed": False,
            "human_motion_approval_status": "OPEN",
            "missing_labels": list(source_alignment.metadata.missing_labels),
            "limitations": list(source_alignment.metadata.limitations),
        },
        "source_speech": {
            "transcript": source_alignment.metadata.transcript,
            "transcript_verification": source_alignment.metadata.transcript_verification,
            "source_wav": asdict(src_wav_meta),
            "master_wav": asdict(master_wav_meta),
            "lead_in_samples_48k": padded.lead_in_samples,
            "speech_first_sample_48k": padded.speech_first_sample,
            "speech_end_sample_48k": padded.speech_end_sample,
            "active_speech_window_s": [
                round(timeline.active_speech_first_sample / float(SAMPLE_RATE_HZ), 4),
                round(timeline.active_speech_end_sample / float(SAMPLE_RATE_HZ), 4),
            ],
        },
        "revisions": {
            "character_id": src_pack.character_id,
            "character_revision": calibration.character_revision,
            "basis_revision": calibration.basis_revision,
            "calibration_path": str(calibration_path) if use_real_weights else "inline_analytic_fixture",
            "liveportrait_weights_revision": manifest["portrait_model"]["weights_source"]["revision"],
        },
        "shot_contract": {
            "output_resolution": [OUTPUT_WIDTH, OUTPUT_HEIGHT],
            "moving_region_resolution": [MOVING_REGION_SIZE, MOVING_REGION_SIZE],
            "fps": VIDEO_FPS,
            "total_frames": timeline.total_frames,
            "duration_s": round(timeline.total_samples / float(SAMPLE_RATE_HZ), 6),
            "master_sample_rate_hz": SAMPLE_RATE_HZ,
            "samples_per_frame": SAMPLES_PER_FRAME,
            "total_samples_48k": timeline.total_samples,
            "encoder": encoder_name,
            "disclosure_label": disclosure_label,
        },
        "waveform_verification": {
            "ok": ver_report.ok,
            "sha256_matched": ver_report.sha256_matched,
            "sample_count_matched": ver_report.sample_count_matched,
            "consistent_segments": ver_report.consistent_segments,
            "total_segments": ver_report.total_segments,
            "issues": ver_report.issues,
        },
        "timeline_diagnostics": timeline.diagnostics,
        "mux_verification": mux_verification,
        "timing_ms": {
            "source_extract_calls": cache.extract_feature_calls,
            "source_extract_ms": round(cache.extract_ns / 1e6, 3),
            "render_512": _percentiles_ms(render_ns_list),
            "compose_720p": _percentiles_ms(compose_ns_list),
            "render_plus_compose_plus_pipe": _percentiles_ms(pipe_ns_list),
            "stream_wall_s": round(stream_elapsed_s, 3),
            "effective_fps": round(timeline.total_frames / max(1e-6, stream_elapsed_s), 2),
            "producer_gap": _percentiles_ms(frame_gaps) if frame_gaps else None,
            "producer_gaps_over_period": sum(g > period_ns for g in frame_gaps),
            "presentation_deadlines_measured": False,
        },
        "memory_mib": {
            "torch_cuda": renderer.memory_stats_mib(),
            "nvidia_smi_used_before_mib": gpu_used_before,
            "nvidia_smi_used_after_mib": gpu_used_after,
        },
        "geometry_and_stability": {
            "pose_bound_violations": timeline.diagnostics["pose_bound_violations"],
            "seam_l1_linear_mean": round(float(np.mean(seam_list)), 5),
            "seam_l1_linear_max": round(float(np.max(seam_list)), 5),
            "bg_restoration_l1_u8_max": round(float(np.max(bg_restore_list)), 5),
            "temporal_frame_diff_mean_u8": round(float(np.mean(temporal_diffs)) if temporal_diffs else 0.0, 4),
        },
        "review_timestamps": review_timestamps,
        "artifacts": {
            "voiced_mp4": str(voiced_mp4),
            "silent_mp4": str(silent_mp4),
            "master_audio_wav": str(master_wav_path),
            "target_frames_sheet_png": target_sheet_png,
            "target_mouth_crops_sheet_png": mouth_crops_png,
            "alignment_curves_png": curves_png,
            "compression_panels": compression_panels,
            "alignment_json": str(alignment_out),
            "timeline_json": str(timeline_out),
            "trace_jsonl": str(trace_path),
            "events_jsonl": str(events_path),
        },
    }

    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run V3 R1 Voiced Diagnostic Pilot & R3 Alignment Foundation."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--wav", type=Path, default=DEFAULT_WAV_PATH)
    parser.add_argument("--alignment", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--lead-in-frames", type=int, default=36)
    parser.add_argument("--min-tail-frames", type=int, default=45)
    parser.add_argument("--allow-synthetic-fixture", action="store_true")
    parser.add_argument("--analytic-only", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-nvenc", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args(argv)

    try:
        report = run_voiced_pilot(
            manifest_path=args.manifest,
            calibration_path=args.calibration,
            wav_path=args.wav,
            alignment_path=args.alignment,
            repo_root=args.repo_root,
            out_dir=args.out_dir,
            lead_in_frames=args.lead_in_frames,
            min_tail_frames=args.min_tail_frames,
            allow_synthetic_fixture=args.allow_synthetic_fixture,
            analytic_only=args.analytic_only,
            device=args.device,
            prefer_nvenc=not args.no_nvenc,
            compile_models=not args.no_compile,
        )
    except RuntimeError as exc:
        print(str(exc))
        return 2

    print(
        json.dumps(
            {
                "report": str((args.repo_root.resolve() / args.out_dir if not args.out_dir.is_absolute() else args.out_dir) / "report.json"),
                "voiced_mp4": report["artifacts"]["voiced_mp4"],
                "mux_verification": report["mux_verification"],
                "waveform_verification": report["waveform_verification"],
                "timing_ms": report["timing_ms"],
                "honesty_labels": {
                    "alignment_mode": report["honesty_labels"]["alignment_mode"],
                    "uses_future_audio": report["honesty_labels"]["uses_future_audio"],
                    "max_future_lookahead_ms": report["honesty_labels"]["max_future_lookahead_ms"],
                    "streaming_claimed": report["honesty_labels"]["streaming_claimed"],
                    "final_closure_score_claimed": report["honesty_labels"]["final_closure_score_claimed"],
                },
            },
            indent=2,
        )
    )
    return 0 if report["mux_verification"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
