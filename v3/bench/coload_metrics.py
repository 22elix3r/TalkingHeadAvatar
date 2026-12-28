"""Metrics, missed-period accounting, PCM continuity, overlap math, and resource sampling for V3 co-load."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Sequence

import numpy as np

from v3.bench.device import (
    DEFAULT_PROFILE_PATH,
    SAMPLING_CAVEAT_SERIES,
    collect_cpu_memory_snapshot,
    load_hardware_budget,
)
from v3.portrait.contracts import SAMPLE_RATE_HZ, VIDEO_FPS

FRAME_PERIOD_NS = 1_000_000_000 / float(VIDEO_FPS)  # 33,333,333.333... ns
FRAME_PERIOD_MS = 1000.0 / float(VIDEO_FPS)  # 33.333... ms


def distribution_stats(values: Sequence[float | int], *, scale: float = 1.0) -> dict[str, float | int | None]:
    """Compute exact distribution percentiles (numpy linear percentile, matching v3.bench.ceiling)."""
    n = len(values)
    if n == 0:
        return {
            "count": 0,
            "min": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
            "mean": None,
        }
    arr = np.asarray(values, dtype=np.float64) * float(scale)
    return {
        "count": n,
        "min": round(float(np.min(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
    }


def merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge half-open integer intervals ``[start, end)`` into sorted disjoint spans."""
    cleaned = sorted((int(a), int(b)) for a, b in intervals if int(b) > int(a))
    if not cleaned:
        return []
    merged: list[tuple[int, int]] = [cleaned[0]]
    for start, end in cleaned[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def total_interval_length(intervals: Sequence[tuple[int, int]]) -> int:
    """Return total merged duration across a sequence of half-open integer intervals."""
    return sum(b - a for a, b in merge_intervals(intervals))


def intersect_interval_sets(
    set_a: Sequence[tuple[int, int]],
    set_b: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return exact intersection of two sets of half-open integer intervals."""
    a_merged = merge_intervals(set_a)
    b_merged = merge_intervals(set_b)
    out: list[tuple[int, int]] = []
    i = 0
    j = 0
    while i < len(a_merged) and j < len(b_merged):
        a0, a1 = a_merged[i]
        b0, b1 = b_merged[j]
        lo = max(a0, b0)
        hi = min(a1, b1)
        if hi > lo:
            out.append((lo, hi))
        if a1 < b1:
            i += 1
        else:
            j += 1
    return out


def interval_overlaps_any(interval: tuple[int, int], sorted_merged: Sequence[tuple[int, int]]) -> bool:
    """Return True iff half-open interval ``[a, b)`` has positive overlap with any span in ``sorted_merged``."""
    a, b = int(interval[0]), int(interval[1])
    if b <= a:
        return False
    for s0, s1 in sorted_merged:
        if s1 <= a:
            continue
        if s0 >= b:
            break
        return True
    return False


def simulate_audio_playout_continuity(
    chunk_arrivals: Sequence[Mapping[str, Any]],
    *,
    startup_lead_ms: float = 160.0,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> dict[str, Any]:
    """Simulate real-time 48 kHz playout buffer continuity from measured TTS chunk arrivals.

    Each entry in ``chunk_arrivals`` must contain:
      - ``monotonic_ns`` (or ``elapsed_ms``): arrival time of the chunk
      - ``cumulative_useful_samples``: total useful speech samples accumulated up to and including this chunk

    Playout starts when ``cumulative_useful_samples`` reaches ``startup_lead_ms`` (or at the final
    chunk if a short utterance ends before reaching ``startup_lead_ms``). This models an ideal
    receiver clock and measures producer-side PCM continuity ONLY—not browser/Opus jitter or speakers.
    """
    if not chunk_arrivals:
        return {
            "startup_lead_ms": float(startup_lead_ms),
            "playout_started": False,
            "reached_startup_lead": False,
            "underrun_count": 0,
            "total_underrun_ms": 0.0,
            "max_single_underrun_ms": 0.0,
            "min_reserve_ms": None,
            "continuous_without_underrun": False,
        }

    def _time_ms(rec: Mapping[str, Any], base_ns: int | None) -> float:
        if "monotonic_ns" in rec and base_ns is not None:
            return (int(rec["monotonic_ns"]) - base_ns) / 1e6
        return float(rec["elapsed_ms"])

    base_ns = int(chunk_arrivals[0]["monotonic_ns"]) if "monotonic_ns" in chunk_arrivals[0] else None
    lead_samples = int(round((float(startup_lead_ms) * float(sample_rate_hz)) / 1000.0))

    start_idx: int | None = None
    reached_lead = False
    for idx, rec in enumerate(chunk_arrivals):
        if int(rec["cumulative_useful_samples"]) >= lead_samples and lead_samples > 0:
            start_idx = idx
            reached_lead = True
            break

    if start_idx is None:
        # Short utterance: playout can only start once useful speech finishes arriving.
        for idx, rec in enumerate(chunk_arrivals):
            if int(rec["cumulative_useful_samples"]) > 0:
                start_idx = len(chunk_arrivals) - 1
                break
        if start_idx is None:
            return {
                "startup_lead_ms": float(startup_lead_ms),
                "playout_started": False,
                "reached_startup_lead": False,
                "underrun_count": 0,
                "total_underrun_ms": 0.0,
                "max_single_underrun_ms": 0.0,
                "min_reserve_ms": None,
                "continuous_without_underrun": False,
            }

    t_play_anchor_ms = _time_ms(chunk_arrivals[start_idx], base_ns)
    buffered_audio_ms = (int(chunk_arrivals[start_idx]["cumulative_useful_samples"]) * 1000.0) / float(sample_rate_hz)
    # Track total playout stalls so subsequent reserve accounts for slipped playback timeline.
    total_underrun_ms = 0.0
    max_single_underrun_ms = 0.0
    underrun_count = 0
    min_reserve_ms = buffered_audio_ms

    for rec in chunk_arrivals[start_idx + 1 :]:
        now_ms = _time_ms(rec, base_ns)
        elapsed_play_ms = max(0.0, (now_ms - t_play_anchor_ms) - total_underrun_ms)
        reserve_before_chunk = buffered_audio_ms - elapsed_play_ms
        if reserve_before_chunk < 0.0:
            stall = -reserve_before_chunk
            underrun_count += 1
            total_underrun_ms += stall
            max_single_underrun_ms = max(max_single_underrun_ms, stall)
            min_reserve_ms = min(min_reserve_ms, reserve_before_chunk)
        else:
            min_reserve_ms = min(min_reserve_ms, reserve_before_chunk)

        new_total_audio_ms = (int(rec["cumulative_useful_samples"]) * 1000.0) / float(sample_rate_hz)
        buffered_audio_ms = max(buffered_audio_ms, new_total_audio_ms)

    return {
        "startup_lead_ms": float(startup_lead_ms),
        "playout_started": True,
        "reached_startup_lead": reached_lead,
        "underrun_count": underrun_count,
        "total_underrun_ms": round(total_underrun_ms, 3),
        "max_single_underrun_ms": round(max_single_underrun_ms, 3),
        "min_reserve_ms": round(min_reserve_ms, 3),
        "continuous_without_underrun": (underrun_count == 0 and reached_lead),
    }


def summarize_video_frames(
    frames: Sequence[Mapping[str, Any]],
    *,
    fps: int = VIDEO_FPS,
    stream_start_ns: int | None = None,
) -> dict[str, Any]:
    """Summarize per-frame render, compose, pipe-enqueue, and completed encoder-output metrics."""
    period_ns = 1_000_000_000.0 / float(fps)
    n = len(frames)
    if n == 0:
        return {
            "enqueued_frames": 0,
            "completed_output_frames": 0,
            "dropped_or_missing_frames": 0,
            "idr_frames": 0,
            "effective_output_fps": 0.0,
            "wall_fps_to_last_encode": 0.0,
            "encoded_bitrate_kbps": 0.0,
            "timing_ms": {},
            "missed_periods": {},
            "in_flight_at_enqueue": distribution_stats([]),
        }

    ordered = sorted(frames, key=lambda r: int(r["frame_id"]))
    completed = [r for r in ordered if r.get("encode_done_ns") is not None]

    render_ns = [int(r["render_ns"]) for r in ordered]
    compose_ns = [int(r["compose_ns"]) for r in ordered]
    pipe_write_ns = [int(r["pipe_write_ns"]) for r in ordered]
    service_to_pipe_ns = [int(r["service_to_pipe_ns"]) for r in ordered]
    in_flight = [int(r["in_flight_at_enqueue"]) for r in ordered]

    pipe_gaps_ns = [
        int(b["pipe_enqueued_ns"]) - int(a["pipe_enqueued_ns"])
        for a, b in zip(ordered, ordered[1:])
        if int(b["frame_id"]) == int(a["frame_id"]) + 1
    ]

    encode_tail_ns = [int(r["encode_tail_after_pipe_ns"]) for r in completed]
    e2e_encode_ns = [int(r["end_to_end_to_encode_ns"]) for r in completed]
    sched_to_pipe_ns = [int(r["schedule_to_pipe_ns"]) for r in ordered if r.get("schedule_to_pipe_ns") is not None]
    sched_to_encode_ns = [int(r["schedule_to_encode_ns"]) for r in completed if r.get("schedule_to_encode_ns") is not None]
    start_lag_ns = [int(r["start_lag_ns"]) for r in ordered if r.get("start_lag_ns") is not None]

    enc_times = [int(r["encode_done_ns"]) for r in completed]
    enc_gaps_ns = [
        int(b["encode_done_ns"]) - int(a["encode_done_ns"])
        for a, b in zip(completed, completed[1:])
        if int(b["frame_id"]) == int(a["frame_id"]) + 1
    ]
    # Relative-to-first-output 30 Hz cadence drift: separates constant encoder buffering delay
    # from real throughput shortfall / cumulative backlog at encoder output.
    output_cadence_drift_ns: list[int] = []
    if completed:
        f0_id = int(completed[0]["frame_id"])
        t0_enc = int(completed[0]["encode_done_ns"])
        for rec in completed:
            rel_idx = int(rec["frame_id"]) - f0_id
            expected_enc = t0_enc + int(round(rel_idx * period_ns))
            output_cadence_drift_ns.append(int(rec["encode_done_ns"]) - expected_enc)

    total_bytes = sum(int(r.get("encoded_bytes") or 0) for r in completed)
    idr_count = sum(1 for r in completed if bool(r.get("is_idr")))

    # Effective output FPS at encoder output computed over contiguous frame intervals
    # (so filtered subsets like TTS-overlapping frames never penalize inter-utterance gaps).
    if enc_gaps_ns and sum(enc_gaps_ns) > 0:
        eff_out_fps = len(enc_gaps_ns) / (sum(enc_gaps_ns) / 1e9)
    else:
        eff_out_fps = 0.0

    origin_ns = int(stream_start_ns) if stream_start_ns is not None else int(ordered[0]["frame_start_ns"])
    if enc_times and enc_times[-1] > origin_ns:
        wall_s = (enc_times[-1] - origin_ns) / 1e9
        wall_fps = len(enc_times) / wall_s
    else:
        wall_s = 0.0
        wall_fps = 0.0

    nominal_dur_s = len(completed) / float(fps) if completed else 0.0
    bitrate_kbps = (total_bytes * 8.0 / 1000.0) / nominal_dur_s if nominal_dur_s > 0 else 0.0

    missed_service_pipe = sum(1 for v in service_to_pipe_ns if v > period_ns)
    missed_service_encode = sum(1 for v in e2e_encode_ns if v > period_ns)
    missed_sched_pipe = sum(1 for v in sched_to_pipe_ns if v > period_ns)
    missed_sched_encode = sum(1 for v in sched_to_encode_ns if v > period_ns)
    pipe_gaps_over = sum(1 for g in pipe_gaps_ns if g > period_ns)
    enc_gaps_over = sum(1 for g in enc_gaps_ns if g > period_ns)
    enc_gaps_over_35ms = sum(1 for g in enc_gaps_ns if g > 35_000_000)
    enc_gaps_over_50ms = sum(1 for g in enc_gaps_ns if g > 50_000_000)
    enc_stalls_over_100ms = sum(1 for g in enc_gaps_ns if g > 100_000_000)
    pipe_deadline_hit_rate = (
        round((len(sched_to_pipe_ns) - missed_sched_pipe) / float(len(sched_to_pipe_ns)), 4)
        if sched_to_pipe_ns
        else None
    )
    deadline_hit_rate = (
        round((len(sched_to_encode_ns) - missed_sched_encode) / float(len(sched_to_encode_ns)), 4)
        if sched_to_encode_ns
        else None
    )

    return {
        "enqueued_frames": n,
        "completed_output_frames": len(completed),
        "dropped_or_missing_frames": n - len(completed),
        "idr_frames": idr_count,
        "encoded_total_bytes": total_bytes,
        "encoded_bitrate_kbps": round(bitrate_kbps, 2),
        "wall_span_to_last_encode_s": round(wall_s, 3),
        "effective_output_fps": round(eff_out_fps, 2),
        "wall_fps_to_last_encode": round(wall_fps, 2),
        "timing_ms": {
            "render_512": distribution_stats(render_ns, scale=1e-6),
            "compose_720p": distribution_stats(compose_ns, scale=1e-6),
            "pipe_write": distribution_stats(pipe_write_ns, scale=1e-6),
            "service_to_pipe": distribution_stats(service_to_pipe_ns, scale=1e-6),
            "schedule_to_pipe": distribution_stats(sched_to_pipe_ns, scale=1e-6),
            "encode_tail_after_pipe": distribution_stats(encode_tail_ns, scale=1e-6),
            "end_to_end_to_encode": distribution_stats(e2e_encode_ns, scale=1e-6),
            "schedule_to_encode": distribution_stats(sched_to_encode_ns, scale=1e-6),
            "output_cadence_drift": distribution_stats(output_cadence_drift_ns, scale=1e-6),
            "start_lag": distribution_stats(start_lag_ns, scale=1e-6),
            "pipe_inter_frame_gap": distribution_stats(pipe_gaps_ns, scale=1e-6),
            "encoder_output_gap": distribution_stats(enc_gaps_ns, scale=1e-6),
        },
        "missed_periods": {
            "period_ms": round(1000.0 / float(fps), 3),
            "service_to_pipe_over_period": missed_service_pipe,
            "service_to_pipe_over_period_pct": round(100.0 * missed_service_pipe / n, 2),
            "schedule_deadline_missed_at_pipe": missed_sched_pipe,
            "schedule_deadline_hit_rate_at_pipe": pipe_deadline_hit_rate,
            "end_to_end_encode_over_period": missed_service_encode,
            "end_to_end_encode_over_period_pct": round(
                100.0 * missed_service_encode / max(1, len(completed)), 2
            ),
            "schedule_deadline_missed_at_encode": missed_sched_encode,
            "schedule_deadline_hit_rate_at_encode": deadline_hit_rate,
            "pipe_gaps_over_period": pipe_gaps_over,
            "encoder_output_gaps_over_period": enc_gaps_over,
            "encoder_output_gaps_over_35ms": enc_gaps_over_35ms,
            "encoder_output_gaps_over_50ms": enc_gaps_over_50ms,
            "encoder_output_stalls_over_100ms": enc_stalls_over_100ms,
        },
        "in_flight_at_enqueue": distribution_stats(in_flight, scale=1.0),
    }


def summarize_tts_utterances(utterances: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate onset, RTF, inter-chunk gaps, and simulated playout continuity across TTS turns."""
    n = len(utterances)
    if n == 0:
        return {
            "utterance_count": 0,
            "completed_utterances": 0,
            "all_timelines_contiguous": True,
            "metrics_ms": {},
            "rtf": {},
            "continuity": {},
        }

    session_starts = [float(u["session_start_ms"]) for u in utterances]
    first_pcm = [float(u["horizons_ms"]["first_pcm_ms"]) for u in utterances if u["horizons_ms"].get("first_pcm_ms") is not None]
    first_useful = [float(u["horizons_ms"]["first_useful_speech_ms"]) for u in utterances if u["horizons_ms"].get("first_useful_speech_ms") is not None]
    u160_start = [float(u["horizons_ms"]["useful_pcm_160ms_arrival_ms"]) for u in utterances if u["horizons_ms"].get("useful_pcm_160ms_arrival_ms") is not None]
    u160_tok1 = [float(u["horizons_from_first_token_ms"]["useful_pcm_160ms_arrival_ms"]) for u in utterances if u["horizons_from_first_token_ms"].get("useful_pcm_160ms_arrival_ms") is not None]
    init_sil = [float(u["initial_silence_ms"]) for u in utterances]
    rtf_tot = [float(u["rtf_total"]) for u in utterances if u.get("rtf_total") is not None]
    rtf_use = [float(u["rtf_useful"]) for u in utterances if u.get("rtf_useful") is not None]

    # Split immediate/complete-feed utterances from paced UTF-8 delta utterances so paced sleep delays
    # are never conflated with raw synthesis latency.
    complete_feed = [u for u in utterances if u.get("feed_mode") == "complete_tokens"]
    paced_feed = [u for u in utterances if u.get("feed_mode") == "paced_utf8"]

    all_gaps: list[float] = []
    complete_gaps: list[float] = []
    for u in utterances:
        gaps = [float(g) for g in u.get("inter_chunk_gaps_ms", [])]
        all_gaps.extend(gaps)
        if u.get("feed_mode") == "complete_tokens":
            complete_gaps.extend(gaps)

    # Check non-overlapping monotonic 48 kHz sample timeline across utterances
    contiguous_ok = True
    prev_end: int | None = None
    for u in utterances:
        f0 = u.get("first_presentation_sample")
        f1 = u.get("end_presentation_sample")
        if f0 is None or f1 is None or int(f1) <= int(f0):
            contiguous_ok = False
            break
        if prev_end is not None and int(f0) < prev_end:
            contiguous_ok = False
            break
        prev_end = int(f1)

    playout_by_lead: dict[str, dict[str, Any]] = {}
    for lead_key in ("80ms", "160ms", "320ms"):
        sims = [u.get("playout_continuity", {}).get(lead_key) for u in utterances]
        sims_valid = [s for s in sims if isinstance(s, Mapping)]
        if not sims_valid:
            continue
        underrun_utts = sum(1 for s in sims_valid if int(s.get("underrun_count", 0)) > 0)
        total_underruns = sum(int(s.get("underrun_count", 0)) for s in sims_valid)
        total_underrun_ms = sum(float(s.get("total_underrun_ms", 0.0)) for s in sims_valid)
        max_single = max((float(s.get("max_single_underrun_ms", 0.0)) for s in sims_valid), default=0.0)
        reserves = [float(s["min_reserve_ms"]) for s in sims_valid if s.get("min_reserve_ms") is not None]
        playout_by_lead[lead_key] = {
            "utterances_evaluated": len(sims_valid),
            "utterances_with_underrun": underrun_utts,
            "total_underrun_events": total_underruns,
            "total_underrun_ms": round(total_underrun_ms, 3),
            "max_single_underrun_ms": round(max_single, 3),
            "min_reserve_ms": round(min(reserves), 3) if reserves else None,
        }

    def _subset_onset(subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(subset),
            "session_start_ms": distribution_stats([float(u["session_start_ms"]) for u in subset]),
            "first_pcm_ms": distribution_stats(
                [float(u["horizons_ms"]["first_pcm_ms"]) for u in subset if u["horizons_ms"].get("first_pcm_ms") is not None]
            ),
            "first_useful_speech_ms": distribution_stats(
                [float(u["horizons_ms"]["first_useful_speech_ms"]) for u in subset if u["horizons_ms"].get("first_useful_speech_ms") is not None]
            ),
            "useful_160ms_from_start_ms": distribution_stats(
                [float(u["horizons_ms"]["useful_pcm_160ms_arrival_ms"]) for u in subset if u["horizons_ms"].get("useful_pcm_160ms_arrival_ms") is not None]
            ),
            "useful_160ms_from_first_token_ms": distribution_stats(
                [float(u["horizons_from_first_token_ms"]["useful_pcm_160ms_arrival_ms"]) for u in subset if u["horizons_from_first_token_ms"].get("useful_pcm_160ms_arrival_ms") is not None]
            ),
            "rtf_total": distribution_stats([float(u["rtf_total"]) for u in subset if u.get("rtf_total") is not None]),
            "rtf_useful": distribution_stats([float(u["rtf_useful"]) for u in subset if u.get("rtf_useful") is not None]),
        }

    return {
        "utterance_count": n,
        "completed_utterances": sum(1 for u in utterances if u.get("outcome") == "completed"),
        "empty_vocoder_returns_total": sum(int(u.get("empty_vocoder_returns", 0)) for u in utterances),
        "prefix_stability_violations_total": sum(int(u.get("prefix_stability_violations", 0)) for u in utterances),
        "total_valid_audio_s": round(sum(int(u.get("total_valid_samples_48k", 0)) for u in utterances) / float(SAMPLE_RATE_HZ), 3),
        "total_useful_speech_s": round(sum(int(u.get("useful_speech_samples_48k", 0)) for u in utterances) / float(SAMPLE_RATE_HZ), 3),
        "all_timelines_contiguous": contiguous_ok,
        "metrics_ms": {
            "session_start": distribution_stats(session_starts),
            "first_pcm": distribution_stats(first_pcm),
            "first_useful_speech": distribution_stats(first_useful),
            "useful_160ms_from_start": distribution_stats(u160_start),
            "useful_160ms_from_first_token": distribution_stats(u160_tok1),
            "initial_silence": distribution_stats(init_sil),
            "inter_chunk_gap_all": distribution_stats(all_gaps),
            "inter_chunk_gap_complete_feed": distribution_stats(complete_gaps),
        },
        "rtf": {
            "total": distribution_stats(rtf_tot),
            "useful": distribution_stats(rtf_use),
        },
        "by_feed_mode": {
            "complete_tokens": _subset_onset(complete_feed),
            "paced_utf8": _subset_onset(paced_feed),
        },
        "continuity": {
            "simulated_playout_by_startup_lead": playout_by_lead,
            "caveat": "Simulated ideal 48 kHz playout consumer from producer PCM timestamps; excludes Opus, WebRTC jitter, and speakers.",
        },
    }


def compute_workload_overlap(
    *,
    video_frames: Sequence[Mapping[str, Any]],
    tts_utterances: Sequence[Mapping[str, Any]],
    tts_compute_spans: Sequence[tuple[int, int]] = (),
    fps: int = VIDEO_FPS,
) -> dict[str, Any]:
    """Compute exact wall-clock and active-compute overlap between video and TTS workloads."""
    video_spans = [
        (int(f["frame_start_ns"]), int(f["encode_done_ns"]))
        for f in video_frames
        if f.get("encode_done_ns") is not None and int(f["encode_done_ns"]) > int(f["frame_start_ns"])
    ]
    tts_utt_spans = [
        (int(u["start_monotonic_ns"]), int(u["end_monotonic_ns"]))
        for u in tts_utterances
        if u.get("start_monotonic_ns") is not None
        and u.get("end_monotonic_ns") is not None
        and int(u["end_monotonic_ns"]) > int(u["start_monotonic_ns"])
    ]

    video_window: list[tuple[int, int]] = (
        [(min(a for a, _ in video_spans), max(b for _, b in video_spans))] if video_spans else []
    )
    tts_window: list[tuple[int, int]] = (
        [(min(a for a, _ in tts_utt_spans), max(b for _, b in tts_utt_spans))] if tts_utt_spans else []
    )

    video_window_ns = total_interval_length(video_window)
    tts_window_ns = total_interval_length(tts_window)
    window_overlap_ns = total_interval_length(intersect_interval_sets(video_window, tts_window))

    tts_utt_merged = merge_intervals(tts_utt_spans)
    tts_utt_total_ns = total_interval_length(tts_utt_merged)
    video_window_x_tts_utt_ns = total_interval_length(intersect_interval_sets(video_window, tts_utt_merged))

    video_active_total_ns = total_interval_length(video_spans)
    video_active_x_tts_utt_ns = total_interval_length(intersect_interval_sets(video_spans, tts_utt_merged))

    tts_step_merged = merge_intervals(tts_compute_spans) if tts_compute_spans else tts_utt_merged
    tts_step_total_ns = total_interval_length(tts_step_merged)
    active_compute_overlap_ns = total_interval_length(intersect_interval_sets(video_spans, tts_step_merged))

    overlapping_frames: list[Mapping[str, Any]] = []
    non_overlapping_frames: list[Mapping[str, Any]] = []
    for frame in video_frames:
        f_end = frame.get("encode_done_ns")
        if f_end is not None and interval_overlaps_any((int(frame["frame_start_ns"]), int(f_end)), tts_utt_merged):
            overlapping_frames.append(frame)
        else:
            non_overlapping_frames.append(frame)

    per_utt_overlap: list[dict[str, Any]] = []
    for utt in tts_utterances:
        u0 = utt.get("start_monotonic_ns")
        u1 = utt.get("end_monotonic_ns")
        if u0 is None or u1 is None or int(u1) <= int(u0):
            continue
        dur = int(u1) - int(u0)
        ov_win = total_interval_length(intersect_interval_sets([(int(u0), int(u1))], video_window))
        ov_act = total_interval_length(intersect_interval_sets([(int(u0), int(u1))], video_spans))
        per_utt_overlap.append(
            {
                "turn": utt.get("turn"),
                "duration_ms": round(dur / 1e6, 3),
                "overlap_with_video_window_ms": round(ov_win / 1e6, 3),
                "overlap_with_video_window_pct": round(100.0 * ov_win / dur, 2),
                "overlap_with_active_video_frames_ms": round(ov_act / 1e6, 3),
                "overlap_with_active_video_frames_pct": round(100.0 * ov_act / dur, 2),
            }
        )

    return {
        "has_actual_overlap": bool(active_compute_overlap_ns > 0 and len(overlapping_frames) > 0),
        "video_window_ms": round(video_window_ns / 1e6, 3),
        "tts_window_ms": round(tts_window_ns / 1e6, 3),
        "window_overlap_ms": round(window_overlap_ns / 1e6, 3),
        "tts_utterance_active_ms": round(tts_utt_total_ns / 1e6, 3),
        "tts_utterances_inside_video_window_ms": round(video_window_x_tts_utt_ns / 1e6, 3),
        "video_window_covered_by_tts_pct": (
            round(100.0 * video_window_x_tts_utt_ns / video_window_ns, 2) if video_window_ns > 0 else 0.0
        ),
        "tts_utterances_covered_by_video_pct": (
            round(100.0 * video_window_x_tts_utt_ns / tts_utt_total_ns, 2) if tts_utt_total_ns > 0 else 0.0
        ),
        "video_active_frame_union_ms": round(video_active_total_ns / 1e6, 3),
        "video_active_x_tts_utterance_ms": round(video_active_x_tts_utt_ns / 1e6, 3),
        "tts_compute_step_union_ms": round(tts_step_total_ns / 1e6, 3),
        "active_compute_overlap_ms": round(active_compute_overlap_ns / 1e6, 3),
        "frames_total": len(video_frames),
        "frames_overlapping_tts_utterance": len(overlapping_frames),
        "frames_overlapping_tts_pct": (
            round(100.0 * len(overlapping_frames) / len(video_frames), 2) if video_frames else 0.0
        ),
        "frames_non_overlapping_tts": len(non_overlapping_frames),
        "per_utterance_overlap": per_utt_overlap,
        "video_summary_tts_overlapping_frames": summarize_video_frames(overlapping_frames, fps=fps),
        "video_summary_non_overlapping_frames": summarize_video_frames(non_overlapping_frames, fps=fps),
    }


def _read_pid_rss_mib(pid: int) -> float | None:
    status_path = Path(f"/proc/{int(pid)}/status")
    if not status_path.exists():
        return None
    try:
        for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split(":", 1)[1].strip().split()
                if parts:
                    return round(int(parts[0]) / 1024.0, 2)
    except OSError:
        return None
    return None


@dataclass
class ResourceSample:
    monotonic_ns: int
    ram_used_mib: int | None
    swap_used_mib: int | None
    gpu_available: bool
    gpu_used_mib: float | None
    gpu_free_mib: float | None
    gpu_total_mib: float | None
    gpu_util_pct: int | None
    mem_util_pct: int | None
    encoder_util_pct: int | None
    gpu_temp_c: int | None
    gpu_power_w: float | None
    gpu_sm_clock_mhz: int | None
    tracked_gpu_mib: dict[str, float | None]
    tracked_cpu_rss_mib: dict[str, float | None]
    tracked_gpu_sum_mib: float
    unattributed_gpu_mib: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResourceSampler:
    """Background NVML + /proc telemetry sampler writing JSONL during a benchmark condition."""

    def __init__(
        self,
        *,
        output_jsonl: Path,
        interval_ms: int = 50,
        cpu_only: bool = False,
        profile_path: Path | None = None,
    ) -> None:
        self.output_jsonl = Path(output_jsonl)
        self.interval_s = max(0.01, float(interval_ms) / 1000.0)
        self.interval_ms = int(interval_ms)
        self.cpu_only = bool(cpu_only)
        self.profile_path = profile_path or DEFAULT_PROFILE_PATH

        self._tracked_pids: dict[str, int] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[dict[str, Any]] = []
        self._nvml_handle: Any = None
        self._nvml_mod: Any = None
        self._telemetry_source = "cpu_only"

    def track_pid(self, label: str, pid: int | None) -> None:
        if pid is None:
            return
        with self._lock:
            self._tracked_pids[label] = int(pid)

    def _init_nvml(self) -> None:
        if self.cpu_only:
            self._telemetry_source = "cpu_only"
            return
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._nvml_mod = pynvml
            self._telemetry_source = "pynvml"
        except Exception:
            self._nvml_handle = None
            self._nvml_mod = None
            self._telemetry_source = "unavailable"

    def _collect_one(self) -> ResourceSample:
        mono = time.monotonic_ns()
        cpu_snap = collect_cpu_memory_snapshot()
        with self._lock:
            pids = dict(self._tracked_pids)

        tracked_rss = {label: _read_pid_rss_mib(pid) for label, pid in pids.items()}
        tracked_gpu: dict[str, float | None] = {label: None for label in pids}

        gpu_avail = False
        used_mib = free_mib = total_mib = power_w = None
        gpu_util = mem_util = enc_util = temp_c = sm_clk = None

        if self._nvml_handle is not None and self._nvml_mod is not None:
            nvml = self._nvml_mod
            handle = self._nvml_handle
            try:
                gpu_avail = True
                mem = nvml.nvmlDeviceGetMemoryInfo(handle)
                used_mib = round(mem.used / (1024.0 * 1024.0), 2)
                free_mib = round(mem.free / (1024.0 * 1024.0), 2)
                total_mib = round(mem.total / (1024.0 * 1024.0), 2)
                util = nvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_util = int(util.gpu)
                mem_util = int(util.memory)
                try:
                    enc_u, _ = nvml.nvmlDeviceGetEncoderUtilization(handle)
                    enc_util = int(enc_u)
                except Exception:
                    enc_util = None
                try:
                    temp_c = int(nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU))
                except Exception:
                    temp_c = None
                try:
                    power_w = round(nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 2)
                except Exception:
                    power_w = None
                try:
                    sm_clk = int(nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_SM))
                except Exception:
                    sm_clk = None

                pid_mem: dict[int, float] = {}
                for fn_name in (
                    "nvmlDeviceGetComputeRunningProcesses",
                    "nvmlDeviceGetGraphicsRunningProcesses",
                ):
                    fn = getattr(nvml, fn_name, None)
                    if fn is None:
                        continue
                    try:
                        for p in fn(handle):
                            if p.usedGpuMemory is not None and int(p.usedGpuMemory) > 0:
                                mib = round(p.usedGpuMemory / (1024.0 * 1024.0), 2)
                                pid_mem[int(p.pid)] = max(pid_mem.get(int(p.pid), 0.0), mib)
                    except Exception:
                        pass
                for label, pid in pids.items():
                    if pid in pid_mem:
                        tracked_gpu[label] = pid_mem[pid]
            except Exception:
                gpu_avail = False

        tracked_sum = round(sum(v for v in tracked_gpu.values() if v is not None), 2)
        unattributed = round(max(0.0, used_mib - tracked_sum), 2) if used_mib is not None else None

        return ResourceSample(
            monotonic_ns=mono,
            ram_used_mib=cpu_snap.ram_used_mib,
            swap_used_mib=cpu_snap.swap_used_mib,
            gpu_available=gpu_avail,
            gpu_used_mib=used_mib,
            gpu_free_mib=free_mib,
            gpu_total_mib=total_mib,
            gpu_util_pct=gpu_util,
            mem_util_pct=mem_util,
            encoder_util_pct=enc_util,
            gpu_temp_c=temp_c,
            gpu_power_w=power_w,
            gpu_sm_clock_mhz=sm_clk,
            tracked_gpu_mib=tracked_gpu,
            tracked_cpu_rss_mib=tracked_rss,
            tracked_gpu_sum_mib=tracked_sum,
            unattributed_gpu_mib=unattributed,
        )

    def start(self) -> None:
        self._init_nvml()
        self.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, name="coload-resource-sampler", daemon=True)
        self._thread.start()

    def _run_loop(self) -> None:
        with self.output_jsonl.open("w", encoding="utf-8") as fp:
            while not self._stop.is_set():
                t0 = time.monotonic()
                rec = self._collect_one().to_dict()
                self._samples.append(rec)
                fp.write(json.dumps(rec, sort_keys=True) + "\n")
                fp.flush()
                wait_s = max(0.0, self.interval_s - (time.monotonic() - t0))
                if wait_s > 0:
                    self._stop.wait(timeout=wait_s)
            # Final sample on stop
            rec = self._collect_one().to_dict()
            self._samples.append(rec)
            fp.write(json.dumps(rec, sort_keys=True) + "\n")
            fp.flush()

    def stop_and_summarize(self, *, active_window_ns: tuple[int, int] | None = None) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        return summarize_resource_samples(
            self._samples,
            interval_ms=self.interval_ms,
            telemetry_source=self._telemetry_source,
            profile_path=self.profile_path,
            active_window_ns=active_window_ns,
        )


def summarize_resource_samples(
    samples: Sequence[Mapping[str, Any]],
    *,
    interval_ms: int = 50,
    telemetry_source: str = "pynvml",
    profile_path: Path | None = None,
    active_window_ns: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Summarize sampled VRAM, GPU utilization, RAM, swap, and per-process peaks."""
    budget = load_hardware_budget(profile_path)
    ceiling = budget.get("vram_operating_ceiling_mib") if budget else None

    if active_window_ns is not None:
        w0, w1 = int(active_window_ns[0]), int(active_window_ns[1])
        window_samples = [s for s in samples if w0 <= int(s["monotonic_ns"]) <= w1]
        if not window_samples:
            window_samples = list(samples)
    else:
        window_samples = list(samples)

    def _collect_vals(rows: Sequence[Mapping[str, Any]], key: str) -> list[float]:
        return [float(r[key]) for r in rows if r.get(key) is not None]

    used_all = _collect_vals(samples, "gpu_used_mib")
    used_win = _collect_vals(window_samples, "gpu_used_mib")
    free_all = _collect_vals(samples, "gpu_free_mib")
    gpu_util = _collect_vals(window_samples, "gpu_util_pct")
    mem_util = _collect_vals(window_samples, "mem_util_pct")
    enc_util = _collect_vals(window_samples, "encoder_util_pct")
    power_w = _collect_vals(window_samples, "gpu_power_w")
    temp_c = _collect_vals(window_samples, "gpu_temp_c")
    ram_all = _collect_vals(samples, "ram_used_mib")
    swap_all = _collect_vals(samples, "swap_used_mib")
    unattr_all = _collect_vals(samples, "unattributed_gpu_mib")

    tracked_labels: set[str] = set()
    for s in samples:
        tracked_labels.update((s.get("tracked_gpu_mib") or {}).keys())
        tracked_labels.update((s.get("tracked_cpu_rss_mib") or {}).keys())

    per_process_gpu_max: dict[str, float | None] = {}
    per_process_rss_max: dict[str, float | None] = {}
    for lbl in sorted(tracked_labels):
        gvals = [
            float(s["tracked_gpu_mib"][lbl])
            for s in samples
            if isinstance(s.get("tracked_gpu_mib"), Mapping) and s["tracked_gpu_mib"].get(lbl) is not None
        ]
        rvals = [
            float(s["tracked_cpu_rss_mib"][lbl])
            for s in samples
            if isinstance(s.get("tracked_cpu_rss_mib"), Mapping) and s["tracked_cpu_rss_mib"].get(lbl) is not None
        ]
        per_process_gpu_max[lbl] = round(max(gvals), 2) if gvals else None
        per_process_rss_max[lbl] = round(max(rvals), 2) if rvals else None

    peak_vram_all = round(max(used_all), 2) if used_all else None
    peak_vram_win = round(max(used_win), 2) if used_win else None
    within_ceiling: bool | None = None
    headroom_mib: float | None = None
    if ceiling is not None and peak_vram_all is not None:
        headroom_mib = round(float(ceiling) - peak_vram_all, 2)
        within_ceiling = peak_vram_all <= float(ceiling)

    return {
        "telemetry_source": telemetry_source,
        "sample_count": len(samples),
        "window_sample_count": len(window_samples),
        "interval_ms": int(interval_ms),
        "gpu_total_mib": round(float(samples[0]["gpu_total_mib"]), 2)
        if samples and samples[0].get("gpu_total_mib") is not None
        else None,
        "vram_used_mib": distribution_stats(used_all),
        "vram_used_active_window_mib": distribution_stats(used_win),
        "vram_peak_mib": peak_vram_all,
        "vram_active_window_peak_mib": peak_vram_win,
        "vram_free_min_mib": round(min(free_all), 2) if free_all else None,
        "vram_unattributed_max_mib": round(max(unattr_all), 2) if unattr_all else None,
        "per_process_gpu_peak_mib": per_process_gpu_max,
        "per_process_cpu_rss_peak_mib": per_process_rss_max,
        "gpu_util_pct": distribution_stats(gpu_util),
        "mem_util_pct": distribution_stats(mem_util),
        "encoder_util_pct": distribution_stats(enc_util),
        "gpu_power_w": distribution_stats(power_w),
        "gpu_temp_max_c": round(max(temp_c), 1) if temp_c else None,
        "ram_used_max_mib": round(max(ram_all), 2) if ram_all else None,
        "swap_used_max_mib": round(max(swap_all), 2) if swap_all else None,
        "budget_ceiling_mib": ceiling,
        "headroom_to_ceiling_mib": headroom_mib,
        "within_vram_ceiling": within_ceiling,
        "sampling_caveat": (
            f"{SAMPLING_CAVEAT_SERIES} Sampled every {interval_ms} ms via {telemetry_source}; "
            f"compare against per-worker torch.cuda.max_memory_reserved/allocated for allocator spikes."
        ),
    }


def _safe_delta(coload_val: float | None, iso_val: float | None) -> dict[str, float | None]:
    if coload_val is None or iso_val is None:
        return {"isolated": iso_val, "coload": coload_val, "delta": None, "ratio": None}
    delta = round(float(coload_val) - float(iso_val), 3)
    ratio = round(float(coload_val) / float(iso_val), 3) if abs(float(iso_val)) > 1e-9 else None
    return {
        "isolated": round(float(iso_val), 3),
        "coload": round(float(coload_val), 3),
        "delta": delta,
        "ratio": ratio,
    }


def compare_isolated_vs_coload(
    *,
    isolated_video: Mapping[str, Any],
    isolated_tts: Mapping[str, Any],
    coload_video_all: Mapping[str, Any],
    coload_video_overlapping: Mapping[str, Any],
    coload_tts: Mapping[str, Any],
    isolated_video_mem: Mapping[str, Any],
    isolated_tts_mem: Mapping[str, Any],
    coload_mem: Mapping[str, Any],
    profile_ceiling_mib: float = 14080.0,
) -> dict[str, Any]:
    """Build structured isolated-vs-coload deltas and engineering target checks (no fabricated passes)."""
    iv_t = isolated_video.get("timing_ms", {})
    cv_all_t = coload_video_all.get("timing_ms", {})
    cv_ov_t = coload_video_overlapping.get("timing_ms", {})

    it_c = isolated_tts.get("by_feed_mode", {}).get("complete_tokens", {})
    ct_c = coload_tts.get("by_feed_mode", {}).get("complete_tokens", {})

    def _g(d: Mapping[str, Any], k1: str, k2: str) -> float | None:
        sub = d.get(k1)
        if not isinstance(sub, Mapping):
            return None
        val = sub.get(k2)
        return None if val is None else float(val)

    video_deltas_overlapping = {
        "render_512_p50_ms": _safe_delta(_g(cv_ov_t, "render_512", "p50"), _g(iv_t, "render_512", "p50")),
        "render_512_p95_ms": _safe_delta(_g(cv_ov_t, "render_512", "p95"), _g(iv_t, "render_512", "p95")),
        "compose_720p_p95_ms": _safe_delta(_g(cv_ov_t, "compose_720p", "p95"), _g(iv_t, "compose_720p", "p95")),
        "service_to_pipe_p95_ms": _safe_delta(_g(cv_ov_t, "service_to_pipe", "p95"), _g(iv_t, "service_to_pipe", "p95")),
        "encode_tail_after_pipe_p95_ms": _safe_delta(
            _g(cv_ov_t, "encode_tail_after_pipe", "p95"), _g(iv_t, "encode_tail_after_pipe", "p95")
        ),
        "end_to_end_to_encode_p50_ms": _safe_delta(
            _g(cv_ov_t, "end_to_end_to_encode", "p50"), _g(iv_t, "end_to_end_to_encode", "p50")
        ),
        "end_to_end_to_encode_p95_ms": _safe_delta(
            _g(cv_ov_t, "end_to_end_to_encode", "p95"), _g(iv_t, "end_to_end_to_encode", "p95")
        ),
        "end_to_end_to_encode_p99_ms": _safe_delta(
            _g(cv_ov_t, "end_to_end_to_encode", "p99"), _g(iv_t, "end_to_end_to_encode", "p99")
        ),
        "schedule_to_encode_p95_ms": _safe_delta(
            _g(cv_ov_t, "schedule_to_encode", "p95"), _g(iv_t, "schedule_to_encode", "p95")
        ),
        "encoder_output_gap_p95_ms": _safe_delta(
            _g(cv_ov_t, "encoder_output_gap", "p95"), _g(iv_t, "encoder_output_gap", "p95")
        ),
        "encoder_output_gap_max_ms": _safe_delta(
            _g(cv_ov_t, "encoder_output_gap", "max"), _g(iv_t, "encoder_output_gap", "max")
        ),
    }

    video_deltas_all = {
        "end_to_end_to_encode_p95_ms": _safe_delta(
            _g(cv_all_t, "end_to_end_to_encode", "p95"), _g(iv_t, "end_to_end_to_encode", "p95")
        ),
        "end_to_end_to_encode_p99_ms": _safe_delta(
            _g(cv_all_t, "end_to_end_to_encode", "p99"), _g(iv_t, "end_to_end_to_encode", "p99")
        ),
        "effective_output_fps": _safe_delta(
            coload_video_all.get("effective_output_fps"), isolated_video.get("effective_output_fps")
        ),
    }

    tts_deltas_complete = {
        "session_start_p50_ms": _safe_delta(_g(ct_c, "session_start_ms", "p50"), _g(it_c, "session_start_ms", "p50")),
        "first_pcm_p50_ms": _safe_delta(_g(ct_c, "first_pcm_ms", "p50"), _g(it_c, "first_pcm_ms", "p50")),
        "first_useful_speech_p50_ms": _safe_delta(
            _g(ct_c, "first_useful_speech_ms", "p50"), _g(it_c, "first_useful_speech_ms", "p50")
        ),
        "useful_160ms_from_start_p50_ms": _safe_delta(
            _g(ct_c, "useful_160ms_from_start_ms", "p50"), _g(it_c, "useful_160ms_from_start_ms", "p50")
        ),
        "useful_160ms_from_start_max_ms": _safe_delta(
            _g(ct_c, "useful_160ms_from_start_ms", "max"), _g(it_c, "useful_160ms_from_start_ms", "max")
        ),
        "useful_160ms_from_first_token_p50_ms": _safe_delta(
            _g(ct_c, "useful_160ms_from_first_token_ms", "p50"),
            _g(it_c, "useful_160ms_from_first_token_ms", "p50"),
        ),
        "rtf_total_p50": _safe_delta(_g(ct_c, "rtf_total", "p50"), _g(it_c, "rtf_total", "p50")),
        "rtf_total_max": _safe_delta(_g(ct_c, "rtf_total", "max"), _g(it_c, "rtf_total", "max")),
        "rtf_useful_p50": _safe_delta(_g(ct_c, "rtf_useful", "p50"), _g(it_c, "rtf_useful", "p50")),
        "inter_chunk_gap_p95_ms": _safe_delta(
            _g(coload_tts.get("metrics_ms", {}), "inter_chunk_gap_complete_feed", "p95"),
            _g(isolated_tts.get("metrics_ms", {}), "inter_chunk_gap_complete_feed", "p95"),
        ),
        "inter_chunk_gap_max_ms": _safe_delta(
            _g(coload_tts.get("metrics_ms", {}), "inter_chunk_gap_complete_feed", "max"),
            _g(isolated_tts.get("metrics_ms", {}), "inter_chunk_gap_complete_feed", "max"),
        ),
    }

    memory_comparison = {
        "isolated_video_device_vram_peak_mib": isolated_video_mem.get("vram_peak_mib"),
        "isolated_tts_device_vram_peak_mib": isolated_tts_mem.get("vram_peak_mib"),
        "coload_device_vram_peak_mib": coload_mem.get("vram_peak_mib"),
        "coload_headroom_to_14080_mib": (
            round(profile_ceiling_mib - float(coload_mem["vram_peak_mib"]), 2)
            if coload_mem.get("vram_peak_mib") is not None
            else None
        ),
        "coload_swap_max_mib": coload_mem.get("swap_used_max_mib"),
    }

    # Engineering target evaluation against docs/v3/TRIALS.md & v3/eval/profile.toml
    ov_e2e_p95 = _g(cv_ov_t, "end_to_end_to_encode", "p95")
    ov_e2e_p99 = _g(cv_ov_t, "end_to_end_to_encode", "p99")
    ov_hit_rate = coload_video_overlapping.get("missed_periods", {}).get("schedule_deadline_hit_rate_at_encode")
    tts_max_rtf = _g(ct_c, "rtf_total", "max")
    tts_u160_max = _g(ct_c, "useful_160ms_from_start_ms", "max")
    coload_vram_peak = coload_mem.get("vram_peak_mib")

    def _status(cond: bool | None) -> str:
        if cond is None:
            return "UNMEASURED"
        return "MET" if cond else "MISSED"

    engineering_targets = {
        "render_compose_encode_p95_le_25ms_at_coload": {
            "target": "<= 25.0 ms",
            "observed_overlapping_ms": ov_e2e_p95,
            "status": _status(None if ov_e2e_p95 is None else ov_e2e_p95 <= 25.0),
        },
        "render_compose_encode_p99_le_33_33ms_at_coload": {
            "target": "<= 33.33 ms",
            "observed_overlapping_ms": ov_e2e_p99,
            "status": _status(None if ov_e2e_p99 is None else ov_e2e_p99 <= 33.333),
        },
        "frame_schedule_deadline_hit_rate_ge_99pct_at_coload": {
            "target": ">= 0.99",
            "observed_overlapping_rate": ov_hit_rate,
            "status": _status(None if ov_hit_rate is None else float(ov_hit_rate) >= 0.99),
        },
        "tts_complete_feed_rtf_lt_0_7_at_coload": {
            "target": "< 0.70",
            "observed_max_rtf": tts_max_rtf,
            "status": _status(None if tts_max_rtf is None else tts_max_rtf < 0.7),
        },
        "tts_useful_160ms_le_250ms_at_coload": {
            "target": "<= 250.0 ms (note: small cohort, not 1,000-turn p95)",
            "observed_max_ms": tts_u160_max,
            "status": _status(None if tts_u160_max is None else tts_u160_max <= 250.0),
        },
        "device_vram_peak_le_14080_mib": {
            "target": f"<= {profile_ceiling_mib:.0f} MiB (lower bound via periodic NVML sampling)",
            "observed_peak_mib": coload_vram_peak,
            "status": _status(None if coload_vram_peak is None else float(coload_vram_peak) <= profile_ceiling_mib),
        },
    }

    return {
        "video_deltas_tts_overlapping_vs_isolated": video_deltas_overlapping,
        "video_deltas_all_frames_vs_isolated": video_deltas_all,
        "tts_deltas_complete_feed_vs_isolated": tts_deltas_complete,
        "memory_comparison": memory_comparison,
        "engineering_targets": engineering_targets,
    }


def is_finite_dict(obj: Any) -> bool:
    """Return False if any nested float is NaN or infinite."""
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, Mapping):
        return all(is_finite_dict(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(is_finite_dict(v) for v in obj)
    return True


def write_json_strict(path: Path, payload: Mapping[str, Any]) -> None:
    """Write strict JSON (rejecting NaN/Infinity) atomically to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
