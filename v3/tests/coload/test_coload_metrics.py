"""Offline CPU tests for co-load overlap math, missed periods, playout continuity, and comparisons."""

from __future__ import annotations

from v3.bench.coload_metrics import (
    compare_isolated_vs_coload,
    compute_workload_overlap,
    intersect_interval_sets,
    merge_intervals,
    simulate_audio_playout_continuity,
    summarize_tts_utterances,
    summarize_video_frames,
)


def test_interval_merge_and_intersection_exact() -> None:
    assert merge_intervals([(10, 20), (15, 30), (40, 50), (30, 35)]) == [(10, 35), (40, 50)]
    inter = intersect_interval_sets([(0, 100), (200, 300)], [(50, 250)])
    assert inter == [(50, 100), (200, 250)]


def test_video_summary_separates_pipe_enqueue_from_encoder_output_and_counts_missed_periods() -> None:
    # 4 frames at 30 fps (33.333ms period); frame 2 takes 40ms to pipe and 55ms to encode.
    t0 = 1_000_000_000
    period = 33_333_333
    frames = []
    # Simulate constant 15ms encode tail + slow frame 2
    svc_pipe_ms = [20, 21, 40, 22]
    enc_tail_ms = [10, 10, 15, 10]
    for i in range(4):
        sched = t0 + i * period
        start = sched if i != 3 else sched + 7_000_000  # 7ms start lag from slow frame 2
        p_done = start + svc_pipe_ms[i] * 1_000_000
        e_done = p_done + enc_tail_ms[i] * 1_000_000
        frames.append(
            {
                "frame_id": i,
                "scheduled_release_ns": sched,
                "frame_start_ns": start,
                "start_lag_ns": max(0, start - sched),
                "render_ns": (svc_pipe_ms[i] - 3) * 1_000_000,
                "compose_ns": 2_000_000,
                "pipe_write_ns": 1_000_000,
                "pipe_enqueued_ns": p_done,
                "service_to_pipe_ns": p_done - start,
                "schedule_to_pipe_ns": p_done - sched,
                "encode_done_ns": e_done,
                "encode_tail_after_pipe_ns": e_done - p_done,
                "end_to_end_to_encode_ns": e_done - start,
                "schedule_to_encode_ns": e_done - sched,
                "in_flight_at_enqueue": 2,
                "encoded_bytes": 10_000,
                "is_idr": (i == 0),
            }
        )

    rep = summarize_video_frames(frames, fps=30, stream_start_ns=t0)
    assert rep["enqueued_frames"] == 4
    assert rep["completed_output_frames"] == 4
    assert rep["dropped_or_missing_frames"] == 0
    assert rep["idr_frames"] == 1
    assert rep["missed_periods"]["service_to_pipe_over_period"] == 1
    assert rep["missed_periods"]["end_to_end_encode_over_period"] == 1
    # Frame 2 (55ms) and Frame 3 (7ms start lag + 32ms = 39ms) both miss the 33.33ms schedule deadline at encode
    assert rep["missed_periods"]["schedule_deadline_missed_at_encode"] == 2
    assert rep["timing_ms"]["encode_tail_after_pipe"]["min"] == 10.0
    assert rep["timing_ms"]["encode_tail_after_pipe"]["max"] == 15.0
    assert rep["in_flight_at_enqueue"]["p50"] == 2.0


def test_playout_continuity_detects_clean_stream_and_buffer_underrun() -> None:
    # Clean stream: 160 ms useful chunks arriving every 80 ms -> zero underrun at 160 ms lead.
    clean = [
        {"monotonic_ns": 0, "cumulative_useful_samples": 7680},        # 160ms at t=0
        {"monotonic_ns": 80_000_000, "cumulative_useful_samples": 15360},  # +160ms at t=80ms
        {"monotonic_ns": 160_000_000, "cumulative_useful_samples": 23040}, # +160ms at t=160ms
    ]
    res_clean = simulate_audio_playout_continuity(clean, startup_lead_ms=160.0)
    assert res_clean["continuous_without_underrun"] is True
    assert res_clean["underrun_count"] == 0
    assert res_clean["min_reserve_ms"] == 80.0

    # Stalled stream: 160 ms buffered at t=0, next chunk delayed to t=240 ms -> 80 ms underrun!
    stalled = [
        {"monotonic_ns": 0, "cumulative_useful_samples": 7680},
        {"monotonic_ns": 240_000_000, "cumulative_useful_samples": 15360},
    ]
    res_stall = simulate_audio_playout_continuity(stalled, startup_lead_ms=160.0)
    assert res_stall["continuous_without_underrun"] is False
    assert res_stall["underrun_count"] == 1
    assert res_stall["total_underrun_ms"] == 80.0
    assert res_stall["max_single_underrun_ms"] == 80.0
    assert res_stall["min_reserve_ms"] == -80.0


def test_workload_overlap_partitions_frames_and_ignores_non_adjacent_subset_gaps() -> None:
    # 10 video frames from t=0ms..333ms; TTS turn 1 overlaps frames 1..3, turn 2 overlaps frames 6..8.
    period = 33_333_333
    v_frames = []
    for i in range(10):
        s = i * period
        p = s + 20_000_000
        e = p + 5_000_000
        v_frames.append(
            {
                "frame_id": i,
                "scheduled_release_ns": s,
                "frame_start_ns": s,
                "start_lag_ns": 0,
                "render_ns": 18_000_000,
                "compose_ns": 1_500_000,
                "pipe_write_ns": 500_000,
                "pipe_enqueued_ns": p,
                "service_to_pipe_ns": 20_000_000,
                "schedule_to_pipe_ns": 20_000_000,
                "encode_done_ns": e,
                "encode_tail_after_pipe_ns": 5_000_000,
                "end_to_end_to_encode_ns": 25_000_000,
                "schedule_to_encode_ns": 25_000_000,
                "in_flight_at_enqueue": 1,
                "encoded_bytes": 5000,
                "is_idr": i == 0,
            }
        )
    utts = [
        {"turn": "t1", "start_monotonic_ns": 1 * period, "end_monotonic_ns": 3 * period + 10_000_000},
        {"turn": "t2", "start_monotonic_ns": 6 * period, "end_monotonic_ns": 8 * period + 10_000_000},
    ]
    ov = compute_workload_overlap(video_frames=v_frames, tts_utterances=utts, fps=30)
    assert ov["has_actual_overlap"] is True
    assert ov["frames_overlapping_tts_utterance"] == 6  # frames 1,2,3 and 6,7,8
    assert ov["frames_non_overlapping_tts"] == 4        # frames 0,4,5,9
    # Crucial check: the gap between frame 3 and frame 6 (~100ms) MUST NOT count as a fake stall!
    ov_vid = ov["video_summary_tts_overlapping_frames"]
    assert ov_vid["missed_periods"]["encoder_output_stalls_over_100ms"] == 0
    assert ov_vid["timing_ms"]["encoder_output_gap"]["max"] < 35.0


def test_tts_summary_and_isolated_vs_coload_target_evaluation() -> None:
    def _mk_utt(turn: str, f0: int, u160: float, rtf: float) -> dict:
        return {
            "turn": turn,
            "outcome": "completed",
            "feed_mode": "complete_tokens",
            "session_start_ms": 55.0,
            "initial_silence_ms": 100.0,
            "empty_vocoder_returns": 0,
            "prefix_stability_violations": 0,
            "total_valid_samples_48k": 96_000,
            "useful_speech_samples_48k": 91_200,
            "first_presentation_sample": f0,
            "end_presentation_sample": f0 + 96_000,
            "rtf_total": rtf,
            "rtf_useful": rtf + 0.03,
            "inter_chunk_gaps_ms": [80.0, 90.0],
            "horizons_ms": {
                "first_pcm_ms": 140.0,
                "first_useful_speech_ms": 220.0,
                "useful_pcm_160ms_arrival_ms": u160,
            },
            "horizons_from_first_token_ms": {
                "useful_pcm_160ms_arrival_ms": u160 - 55.0,
            },
            "playout_continuity": {
                "80ms": {"underrun_count": 0, "total_underrun_ms": 0.0, "max_single_underrun_ms": 0.0, "min_reserve_ms": 10.0},
                "160ms": {"underrun_count": 0, "total_underrun_ms": 0.0, "max_single_underrun_ms": 0.0, "min_reserve_ms": 80.0},
                "320ms": {"underrun_count": 0, "total_underrun_ms": 0.0, "max_single_underrun_ms": 0.0, "min_reserve_ms": 240.0},
            },
        }

    iso_tts = summarize_tts_utterances([_mk_utt("t1", 0, 310.0, 0.55)])
    co_tts = summarize_tts_utterances([_mk_utt("t1", 0, 420.0, 0.82)])
    assert iso_tts["all_timelines_contiguous"] is True
    assert co_tts["all_timelines_contiguous"] is True

    dummy_vid_iso = {
        "effective_output_fps": 30.0,
        "timing_ms": {
            "render_512": {"p50": 25.0, "p95": 26.0},
            "compose_720p": {"p95": 1.8},
            "service_to_pipe": {"p95": 29.0},
            "encode_tail_after_pipe": {"p95": 66.0},
            "end_to_end_to_encode": {"p50": 93.0, "p95": 95.0, "p99": 97.0},
            "schedule_to_encode": {"p95": 96.0},
            "encoder_output_gap": {"p95": 33.6, "max": 35.0},
        },
        "missed_periods": {"schedule_deadline_hit_rate_at_encode": 0.0},
    }
    dummy_vid_co = {
        "effective_output_fps": 22.0,
        "timing_ms": {
            "render_512": {"p50": 38.0, "p95": 45.0},
            "compose_720p": {"p95": 2.4},
            "service_to_pipe": {"p95": 49.0},
            "encode_tail_after_pipe": {"p95": 88.0},
            "end_to_end_to_encode": {"p50": 120.0, "p95": 135.0, "p99": 148.0},
            "schedule_to_encode": {"p95": 400.0},
            "encoder_output_gap": {"p95": 48.0, "max": 62.0},
        },
        "missed_periods": {"schedule_deadline_hit_rate_at_encode": 0.0},
    }

    comp = compare_isolated_vs_coload(
        isolated_video=dummy_vid_iso,
        isolated_tts=iso_tts,
        coload_video_all=dummy_vid_co,
        coload_video_overlapping=dummy_vid_co,
        coload_tts=co_tts,
        isolated_video_mem={"vram_peak_mib": 2500.0},
        isolated_tts_mem={"vram_peak_mib": 7400.0},
        coload_mem={"vram_peak_mib": 9100.0, "swap_used_max_mib": 0.0},
    )
    assert comp["video_deltas_tts_overlapping_vs_isolated"]["end_to_end_to_encode_p95_ms"]["delta"] == 40.0
    assert comp["tts_deltas_complete_feed_vs_isolated"]["rtf_total_p50"]["delta"] == 0.27
    assert comp["engineering_targets"]["render_compose_encode_p95_le_25ms_at_coload"]["status"] == "MISSED"
    assert comp["engineering_targets"]["tts_complete_feed_rtf_lt_0_7_at_coload"]["status"] == "MISSED"
    assert comp["engineering_targets"]["device_vram_peak_le_14080_mib"]["status"] == "MET"
