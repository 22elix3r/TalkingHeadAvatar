"""Reproducible R2 speech probe for dots-studio/dots.tts-mf-2steps-stts.

Run from the repository root:
    python -m v3.speech.probe --backend fixture --output-dir v3/artifacts/r2/fixture_check
    flock v3/.gpu.lock v3/.local/r2/.venv/bin/python -m v3.speech.probe \
        --backend dots --model-dir v3/.local/r2/models/dots.tts-mf-2steps-stts \
        --output-dir v3/artifacts/r2/dots_gpu_run

Experiments covered (docs/v3/RESEARCH.md §4, docs/v3/TRIALS.md §2-3):
1. Cold vs warm baseline and complete-text reference vs paced streaming.
2. Actual withheld continuation at 3, 4, 6, and 10 TTS tokens (default holds: 500 ms, 1500 ms).
3. Delayed incremental UTF-8 text (LLM cadence + numbers/prices/abbreviations/articulation).
4. Short replies (< initial_lookahead tokens) drained once via finish_text().
5. Mid-utterance cancel WITHOUT finish_text() drain, stale callback rejection, and clean
   next utterance on the continuous 48 kHz presentation timeline.
6. Audition WAVs (48 kHz) + blind audition manifest (never declaring an unmeasured winner).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
import wave
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from v3.speech.contracts import (
    PRESENTATION_SAMPLE_RATE,
    AudioSpan,
    JsonlTraceWriter,
    TimelineClock,
    TraceEvent,
    monotonic_ns,
    samples_to_ms,
)
from v3.speech.dots import (
    DOTS_DEFAULT_LOCAL_MODEL,
    DOTS_DEFAULT_LOCAL_SOURCE,
    DOTS_LICENSE,
    DOTS_MODEL_REPO,
    DOTS_MODEL_REVISION,
    DOTS_SOURCE_COMMIT,
    DotsBackendProtocol,
    DotsFixtureBackend,
    DotsIncrementalUtterance,
    DotsNativeBackend,
    expected_decoded_patches_for_tokens,
    sample_system_resources,
)

# ---------------------------------------------------------------------------
# Standard probe texts (grounded in docs/v3/scenes.json and TRIALS.md)
# ---------------------------------------------------------------------------

WITHHOLD_PROBE_TEXT: str = (
    "We could plan a quiet stargazing evening outside town on Thursday, "
    "and bring warm cider if the sky stays clear after sunset."
)

COLD_WARM_TEXT: str = (
    "That sounds good. Let us keep the evening quiet and head out right after dinner."
)

DELAYED_TEXT_DELTAS: tuple[tuple[str, float], ...] = (
    ("The ", 0.02),
    ("total ", 0.03),
    ("is $12", 0.04),
    (".50 at ", 0.05),
    ("3:15 ", 0.05),
    ("p.m., ", 0.12),
    ("Dr. ", 0.04),
    ("Reed, ", 0.05),
    ("and we can ", 0.04),
    ("meet on ", 0.04),
    ("Thursday.", 0.03),
)

ARTICULATION_TEXT: str = (
    "Bob packed my blue mug. Five very fine violets. We owe you two."
)

SHORT_REPLY_TEXTS: tuple[str, ...] = (
    "Yes.",
    "No.",
    "Right.",
    "Wait, Thursday.",
)

CANCEL_FIRST_TEXT: str = (
    "We could go on Tuesday afternoon and check the astronomy exhibit right after lunch, "
    "then walk over to the park before dinner."
)

CANCEL_NEXT_TEXT: str = (
    "Got it, Thursday afternoon works much better."
)


# ---------------------------------------------------------------------------
# Helpers: WAV export, hardware metadata, audition manifest
# ---------------------------------------------------------------------------


def write_wav_48k(path: Path, pcm: np.ndarray, sample_rate: int = PRESENTATION_SAMPLE_RATE) -> dict[str, Any]:
    """Write mono float32 PCM to a 48 kHz PCM_16 WAV file and return digest metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0)
    try:
        import soundfile as sf

        sf.write(str(path), clipped, int(sample_rate), subtype="PCM_16")
    except Exception:
        int16_pcm = (clipped * 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(int16_pcm.tobytes())

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "path": str(path),
        "sample_rate": int(sample_rate),
        "samples": int(len(arr)),
        "duration_ms": round(samples_to_ms(len(arr), sample_rate), 3),
        "sha256": digest,
    }


def _collect_hardware_metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "git_head": None,
        "gpu_name": None,
        "gpu_driver": None,
        "gpu_total_mib": None,
    }
    try:
        meta["git_head"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, timeout=2.0
        ).strip()
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 3:
                meta["gpu_name"] = parts[0]
                meta["gpu_driver"] = parts[1]
                meta["gpu_total_mib"] = float(parts[2])
    except Exception:
        pass
    return meta


@dataclass
class WithheldTrialResult:
    """Measured outcome of withholding continuation after K TTS tokens for hold_ms."""

    threshold_tokens: int
    requested_hold_ms: float
    actual_hold_ms: float
    total_text_tokens: int
    expected_patches_before_resume: int
    decoded_patches_before_resume: int
    empty_vocoder_returns_before_resume: int
    pcm_emitted_before_resume: bool
    pcm_samples_before_resume_48k: int
    pcm_ms_before_resume: float
    useful_speech_emitted_before_resume: bool
    useful_speech_samples_before_resume_48k: int
    useful_speech_ms_before_resume: float
    first_pcm_before_resume_ms: float | None
    first_useful_speech_before_resume_ms: float | None
    utterance_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_withheld_continuation_trial(
    backend: DotsBackendProtocol,
    clock: TimelineClock,
    *,
    run_id: str,
    session_id: str,
    turn_id: str,
    text: str,
    threshold_tokens: int,
    hold_ms: float,
    cold_or_warm: str = "warm",
    prompt_audio_path: str | None = None,
    prompt_text: str | None = None,
    trace_writer: JsonlTraceWriter | None = None,
    audition_wav_path: Path | None = None,
) -> tuple[WithheldTrialResult, dict[str, Any] | None]:
    """Push `threshold_tokens` TTS tokens, ACTUALLY WITHHOLD the rest for `hold_ms`, then finish."""
    tokens = [int(t) for t in backend.tokenizer.encode(text, add_special_tokens=False)]
    if len(tokens) <= threshold_tokens:
        raise ValueError(
            f"Withheld trial text produced only {len(tokens)} TTS tokens; need > {threshold_tokens}."
        )

    utt = DotsIncrementalUtterance(
        backend,
        clock,
        run_id=run_id,
        session_id=session_id,
        turn_id=turn_id,
        cold_or_warm=cold_or_warm,
        prompt_audio_path=prompt_audio_path,
        prompt_text=prompt_text,
        trace_writer=trace_writer,
    )

    for tid in tokens[:threshold_tokens]:
        utt.push_text_token(tid)

    # Snapshot state BEFORE actual withhold wait, then hold back continuation in wall time.
    pre_hold_summary = utt.summary()
    if trace_writer is not None:
        trace_writer.write(
            TraceEvent(
                run=run_id,
                session=session_id,
                turn=turn_id,
                epoch=utt.epoch,
                seq=clock.next_sequence(),
                event="withhold_start",
                clock_id=clock.clock_id,
                monotonic_ns=monotonic_ns(),
                trace_kind=backend.trace_kind,
                rate_hz=backend.sample_rate,
                target_rate_hz=clock.sample_rate,
                detail={
                    "threshold_tokens": threshold_tokens,
                    "requested_hold_ms": hold_ms,
                    "pcm_samples_before_hold_48k": pre_hold_summary.total_valid_samples_48k,
                    "useful_samples_before_hold_48k": pre_hold_summary.useful_speech_samples_48k,
                },
            )
        )

    hold_t0 = monotonic_ns()
    if hold_ms > 0:
        time.sleep(hold_ms / 1000.0)
    actual_hold_ms = (monotonic_ns() - hold_t0) / 1e6

    before_resume = utt.summary()
    if trace_writer is not None:
        trace_writer.write(
            TraceEvent(
                run=run_id,
                session=session_id,
                turn=turn_id,
                epoch=utt.epoch,
                seq=clock.next_sequence(),
                event="withhold_resume",
                clock_id=clock.clock_id,
                monotonic_ns=monotonic_ns(),
                trace_kind=backend.trace_kind,
                rate_hz=backend.sample_rate,
                target_rate_hz=clock.sample_rate,
                service_ns=int(actual_hold_ms * 1e6),
                detail={
                    "threshold_tokens": threshold_tokens,
                    "actual_hold_ms": round(actual_hold_ms, 3),
                    "pcm_samples_before_resume_48k": before_resume.total_valid_samples_48k,
                    "useful_samples_before_resume_48k": before_resume.useful_speech_samples_48k,
                },
            )
        )

    # Resume remaining tokens and drain finish_text() ONCE.
    for tid in tokens[threshold_tokens:]:
        utt.push_text_token(tid)
    utt.finish_text()
    final_summary = utt.summary()

    wav_info = None
    if audition_wav_path is not None:
        wav_info = write_wav_48k(
            audition_wav_path,
            utt.concatenated_valid_pcm(),
            sample_rate=clock.sample_rate,
        )

    result = WithheldTrialResult(
        threshold_tokens=threshold_tokens,
        requested_hold_ms=round(float(hold_ms), 3),
        actual_hold_ms=round(actual_hold_ms, 3),
        total_text_tokens=len(tokens),
        expected_patches_before_resume=expected_decoded_patches_for_tokens(
            threshold_tokens,
            interleave_mode=utt.interleave_mode,
            initial_lookahead=utt.initial_lookahead,
            ta_per_tta=utt.ta_per_tta,
            warmup_ta=utt.warmup_ta,
        ),
        decoded_patches_before_resume=before_resume.decoded_patches,
        empty_vocoder_returns_before_resume=before_resume.empty_vocoder_returns,
        pcm_emitted_before_resume=before_resume.total_valid_samples_48k > 0,
        pcm_samples_before_resume_48k=before_resume.total_valid_samples_48k,
        pcm_ms_before_resume=round(
            samples_to_ms(before_resume.total_valid_samples_48k, clock.sample_rate), 3
        ),
        useful_speech_emitted_before_resume=before_resume.useful_speech_samples_48k > 0,
        useful_speech_samples_before_resume_48k=before_resume.useful_speech_samples_48k,
        useful_speech_ms_before_resume=before_resume.useful_speech_ms,
        first_pcm_before_resume_ms=before_resume.horizons_ms.get("first_pcm_ms"),
        first_useful_speech_before_resume_ms=before_resume.horizons_ms.get(
            "first_useful_speech_ms"
        ),
        utterance_summary=final_summary.to_dict(),
    )
    return result, wav_info


def run_cancel_and_clean_next_trial(
    backend: DotsBackendProtocol,
    clock: TimelineClock,
    *,
    run_id: str,
    session_id: str,
    cancel_after_tokens: int = 6,
    first_text: str = CANCEL_FIRST_TEXT,
    next_text: str = CANCEL_NEXT_TEXT,
    prompt_audio_path: str | None = None,
    prompt_text: str | None = None,
    trace_writer: JsonlTraceWriter | None = None,
    cancelled_wav_path: Path | None = None,
    next_wav_path: Path | None = None,
) -> dict[str, Any]:
    """Prove cancel without drain, stale callback rejection, and clean next utterance."""
    received_by_sink: list[AudioSpan] = []

    def _sink(span: AudioSpan) -> None:
        received_by_sink.append(span)

    tokens_1 = [int(t) for t in backend.tokenizer.encode(first_text, add_special_tokens=False)]
    utt1 = DotsIncrementalUtterance(
        backend,
        clock,
        run_id=run_id,
        session_id=session_id,
        turn_id="cancel_victim",
        cold_or_warm="warm",
        prompt_audio_path=prompt_audio_path,
        prompt_text=prompt_text,
        trace_writer=trace_writer,
        on_audio=_sink,
    )

    cut_at = min(len(tokens_1) - 1, max(1, int(cancel_after_tokens)))
    for tid in tokens_1[:cut_at]:
        utt1.push_text_token(tid)

    spans_before_cancel = len(received_by_sink)
    receipt = utt1.cancel(reason="caller_redirect")

    # Attempt post-cancel token push AND simulated stale provider callback on old epoch.
    post_cancel_token_spans = utt1.push_text_token(tokens_1[cut_at])
    stale_pcm = np.full(1920, 0.25, dtype=np.float32)
    stale_accepted = utt1.inject_late_callback(stale_pcm, epoch=utt1.epoch)

    finish_blocked = False
    try:
        utt1.finish_text()
    except RuntimeError:
        finish_blocked = True

    spans_after_cancel_checks = len(received_by_sink)
    utt1_summary = utt1.summary()

    # Keep 48 kHz logical timeline continuous with a 40 ms neutral handover silence span.
    handover_span = clock.advance_silence(
        1920,
        session=session_id,
        turn="cancel_handover",
        kind="synthetic_silence",
    )

    # Immediately launch clean next utterance on a fresh epoch.
    tokens_2 = [int(t) for t in backend.tokenizer.encode(next_text, add_special_tokens=False)]
    utt2 = DotsIncrementalUtterance(
        backend,
        clock,
        run_id=run_id,
        session_id=session_id,
        turn_id="post_cancel_clean_next",
        cold_or_warm="warm",
        prompt_audio_path=prompt_audio_path,
        prompt_text=prompt_text,
        trace_writer=trace_writer,
        on_audio=_sink,
    )
    for tid in tokens_2:
        utt2.push_text_token(tid)
    # Even while utt2 is active, a late callback from utt1's old epoch MUST be rejected.
    late_after_next_accepted = utt2.inject_late_callback(stale_pcm, epoch=utt1.epoch)
    utt2.finish_text()
    utt2_summary = utt2.summary()

    cancelled_wav = None
    next_wav = None
    if cancelled_wav_path is not None:
        cancelled_wav = write_wav_48k(
            cancelled_wav_path, utt1.concatenated_valid_pcm(), sample_rate=clock.sample_rate
        )
    if next_wav_path is not None:
        next_wav = write_wav_48k(
            next_wav_path, utt2.concatenated_valid_pcm(), sample_rate=clock.sample_rate
        )

    utt2_timeline_after_handover = (
        utt2_summary.first_presentation_sample is not None
        and utt2_summary.first_presentation_sample >= handover_span.end_sample
    )

    return {
        "cancel_receipt": asdict(receipt),
        "finish_text_called_on_cancelled": utt1_summary.finish_text_calls,
        "finish_text_blocked_after_cancel": finish_blocked,
        "post_cancel_token_spans": len(post_cancel_token_spans),
        "stale_callback_accepted_on_cancelled": stale_accepted,
        "stale_callback_accepted_during_next": late_after_next_accepted,
        "zero_post_cancel_sink_leak": spans_after_cancel_checks == spans_before_cancel,
        "stale_callbacks_rejected_total": (
            utt1_summary.stale_callbacks_rejected + utt2_summary.stale_callbacks_rejected
        ),
        "epoch_strictly_advanced": utt2_summary.epoch > utt1_summary.epoch,
        "timeline_contiguous_across_cancel": utt2_timeline_after_handover,
        "cancelled_utterance": utt1_summary.to_dict(),
        "clean_next_utterance": utt2_summary.to_dict(),
        "cancelled_wav": cancelled_wav,
        "clean_next_wav": next_wav,
    }


def run_probe_suite(
    backend: DotsBackendProtocol,
    *,
    output_dir: Path,
    run_id: str,
    withhold_thresholds: Sequence[int] = (3, 4, 6, 10),
    withhold_ms_list: Sequence[float] = (500.0, 1500.0),
    prompt_audio_path: str | None = None,
    prompt_text: str | None = None,
    prompt_provenance: str = "unconditional_no_prompt",
    seed: int = 42,
    delayed_scale: float = 1.0,
    write_audition: bool = True,
    suite: str = "full",
) -> dict[str, Any]:
    """Execute the complete reproducible R2 speech probe and emit traces, summary, and audition pack."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audition_dir = output_dir / "audition"
    trace_path = output_dir / "trace.jsonl"
    summary_path = output_dir / "summary.json"

    clock = TimelineClock(clock_id="presentation_48k", sample_rate=PRESENTATION_SAMPLE_RATE)
    hardware = _collect_hardware_metadata()
    conditioning_mode = (
        "tts_interleave_pair"
        if (prompt_audio_path and prompt_text)
        else ("ref_audio_only" if prompt_audio_path else "unconditional_no_prompt")
    )

    header_metadata: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "trace_kind": backend.trace_kind,
        "backend_name": backend.backend_name,
        "model_repo": backend.model_repo,
        "model_revision": backend.model_revision,
        "code_revision": backend.code_revision,
        "license": DOTS_LICENSE,
        "source_sample_rate_hz": backend.sample_rate,
        "target_sample_rate_hz": clock.sample_rate,
        "conditioning_mode": conditioning_mode,
        "prompt_provenance": prompt_provenance,
        "has_prompt_audio": prompt_audio_path is not None,
        "has_prompt_text": bool(prompt_text),
        "seed": seed,
        "units": {
            "time": "ms (summary) / ns (trace)",
            "audio_timeline": "48000 Hz integer half-open samples [first_sample, end_sample)",
            "memory": "MiB",
        },
        "hardware": hardware,
    }

    audition_entries: list[dict[str, Any]] = []
    session_id = f"r2_probe_{run_id}"

    with JsonlTraceWriter(trace_path, metadata=header_metadata) as trace:
        # 1. Cold first utterance vs Warm second utterance (same text)
        cold_warm_tokens = [
            int(t) for t in backend.tokenizer.encode(COLD_WARM_TEXT, add_special_tokens=False)
        ]

        utt_cold = DotsIncrementalUtterance(
            backend,
            clock,
            run_id=run_id,
            session_id=session_id,
            turn_id="cold_complete_feed",
            cold_or_warm="cold",
            prompt_audio_path=prompt_audio_path,
            prompt_text=prompt_text,
            trace_writer=trace,
        )
        for tid in cold_warm_tokens:
            utt_cold.push_text_token(tid)
        utt_cold.finish_text()
        cold_summary = utt_cold.summary()
        if write_audition:
            wav = write_wav_48k(
                audition_dir / "cold_complete_feed.wav",
                utt_cold.concatenated_valid_pcm(),
                sample_rate=clock.sample_rate,
            )
            audition_entries.append(
                {
                    "condition": "cold_complete_feed",
                    "text": COLD_WARM_TEXT,
                    "cold_or_warm": "cold",
                    "wav": wav,
                }
            )

        clock.advance_silence(4800, session=session_id, turn="inter_turn_gap_1")

        utt_warm = DotsIncrementalUtterance(
            backend,
            clock,
            run_id=run_id,
            session_id=session_id,
            turn_id="warm_complete_feed",
            cold_or_warm="warm",
            prompt_audio_path=prompt_audio_path,
            prompt_text=prompt_text,
            trace_writer=trace,
        )
        for tid in cold_warm_tokens:
            utt_warm.push_text_token(tid)
        utt_warm.finish_text()
        warm_summary = utt_warm.summary()
        if write_audition:
            wav = write_wav_48k(
                audition_dir / "warm_complete_feed.wav",
                utt_warm.concatenated_valid_pcm(),
                sample_rate=clock.sample_rate,
            )
            audition_entries.append(
                {
                    "condition": "warm_complete_feed",
                    "text": COLD_WARM_TEXT,
                    "cold_or_warm": "warm",
                    "wav": wav,
                }
            )

        # 2. Withheld continuation falsification at 3, 4, 6, 10 TTS tokens
        withheld_results: list[dict[str, Any]] = []
        holds_to_run = list(withhold_ms_list) if suite == "full" else [float(withhold_ms_list[0])]
        for hold_ms in holds_to_run:
            for k_tokens in withhold_thresholds:
                clock.advance_silence(2400, session=session_id, turn=f"gap_withhold_{k_tokens}")
                turn_name = f"withhold_k{k_tokens}_hold{int(hold_ms)}ms"
                wav_path = (
                    audition_dir / f"{turn_name}.wav"
                    if (write_audition and hold_ms == holds_to_run[0])
                    else None
                )
                trial_res, wav_info = run_withheld_continuation_trial(
                    backend,
                    clock,
                    run_id=run_id,
                    session_id=session_id,
                    turn_id=turn_name,
                    text=WITHHOLD_PROBE_TEXT,
                    threshold_tokens=int(k_tokens),
                    hold_ms=float(hold_ms),
                    cold_or_warm="warm",
                    prompt_audio_path=prompt_audio_path,
                    prompt_text=prompt_text,
                    trace_writer=trace,
                    audition_wav_path=wav_path,
                )
                withheld_results.append(trial_res.to_dict())
                if wav_info is not None:
                    audition_entries.append(
                        {
                            "condition": turn_name,
                            "text": WITHHOLD_PROBE_TEXT,
                            "cold_or_warm": "warm",
                            "threshold_tokens": int(k_tokens),
                            "hold_ms": float(hold_ms),
                            "wav": wav_info,
                        }
                    )

        # 3. Delayed incremental UTF-8 text (numbers/prices/times/abbreviations) + articulation
        clock.advance_silence(2400, session=session_id, turn="gap_delayed_text")
        utt_delayed = DotsIncrementalUtterance(
            backend,
            clock,
            run_id=run_id,
            session_id=session_id,
            turn_id="delayed_utf8_numbers_s16",
            cold_or_warm="warm",
            prompt_audio_path=prompt_audio_path,
            prompt_text=prompt_text,
            trace_writer=trace,
        )
        for delta, sleep_s in DELAYED_TEXT_DELTAS:
            if sleep_s > 0 and delayed_scale > 0:
                time.sleep(sleep_s * delayed_scale)
            utt_delayed.push_text_delta(delta)
        utt_delayed.finish_text()
        delayed_summary = utt_delayed.summary()
        delayed_full_text = "".join(d for d, _ in DELAYED_TEXT_DELTAS)
        if write_audition:
            wav = write_wav_48k(
                audition_dir / "delayed_utf8_numbers_s16.wav",
                utt_delayed.concatenated_valid_pcm(),
                sample_rate=clock.sample_rate,
            )
            audition_entries.append(
                {
                    "condition": "delayed_utf8_numbers_s16",
                    "text": delayed_full_text,
                    "cold_or_warm": "warm",
                    "wav": wav,
                }
            )

        articulation_summary_dict: dict[str, Any] | None = None
        if suite == "full":
            clock.advance_silence(2400, session=session_id, turn="gap_articulation")
            utt_art = DotsIncrementalUtterance(
                backend,
                clock,
                run_id=run_id,
                session_id=session_id,
                turn_id="articulation_s14",
                cold_or_warm="warm",
                prompt_audio_path=prompt_audio_path,
                prompt_text=prompt_text,
                trace_writer=trace,
            )
            for word in ARTICULATION_TEXT.split(" "):
                if delayed_scale > 0:
                    time.sleep(0.02 * delayed_scale)
                utt_art.push_text_delta(word + " ")
            utt_art.finish_text()
            art_summary = utt_art.summary()
            articulation_summary_dict = art_summary.to_dict()
            if write_audition:
                wav = write_wav_48k(
                    audition_dir / "articulation_s14.wav",
                    utt_art.concatenated_valid_pcm(),
                    sample_rate=clock.sample_rate,
                )
                audition_entries.append(
                    {
                        "condition": "articulation_s14",
                        "text": ARTICULATION_TEXT,
                        "cold_or_warm": "warm",
                        "wav": wav,
                    }
                )

        # 4. Short replies (< initial_lookahead tokens)
        short_reply_summaries: list[dict[str, Any]] = []
        replies_to_run = SHORT_REPLY_TEXTS if suite == "full" else SHORT_REPLY_TEXTS[:2]
        for idx, short_text in enumerate(replies_to_run):
            clock.advance_silence(2400, session=session_id, turn=f"gap_short_{idx}")
            utt_short = DotsIncrementalUtterance(
                backend,
                clock,
                run_id=run_id,
                session_id=session_id,
                turn_id=f"short_reply_{idx}",
                cold_or_warm="warm",
                prompt_audio_path=prompt_audio_path,
                prompt_text=prompt_text,
                trace_writer=trace,
            )
            short_tokens = [
                int(t) for t in backend.tokenizer.encode(short_text, add_special_tokens=False)
            ]
            for tid in short_tokens:
                utt_short.push_text_token(tid)
            utt_short.finish_text(right_pad_to_10ms_frame=True)
            s_sum = utt_short.summary()
            short_reply_summaries.append(
                {
                    "text": short_text,
                    "tts_token_count": len(short_tokens),
                    "summary": s_sum.to_dict(),
                }
            )
            if write_audition and idx < 2:
                wav = write_wav_48k(
                    audition_dir / f"short_reply_{idx}.wav",
                    utt_short.concatenated_valid_pcm(),
                    sample_rate=clock.sample_rate,
                )
                audition_entries.append(
                    {
                        "condition": f"short_reply_{idx}",
                        "text": short_text,
                        "cold_or_warm": "warm",
                        "wav": wav,
                    }
                )

        # 5. Cancel without drain + stale callback rejection + clean next utterance
        clock.advance_silence(2400, session=session_id, turn="gap_cancel")
        cancel_result = run_cancel_and_clean_next_trial(
            backend,
            clock,
            run_id=run_id,
            session_id=session_id,
            cancel_after_tokens=6,
            prompt_audio_path=prompt_audio_path,
            prompt_text=prompt_text,
            trace_writer=trace,
            cancelled_wav_path=(audition_dir / "cancel_victim_clipped.wav" if write_audition else None),
            next_wav_path=(audition_dir / "post_cancel_clean_next.wav" if write_audition else None),
        )
        if write_audition and cancel_result["clean_next_wav"] is not None:
            audition_entries.append(
                {
                    "condition": "post_cancel_clean_next",
                    "text": CANCEL_NEXT_TEXT,
                    "cold_or_warm": "warm",
                    "wav": cancel_result["clean_next_wav"],
                }
            )

    # Prepare blind audition manifest + separate unblinded key
    audition_manifest_path: str | None = None
    audition_key_path: str | None = None
    if write_audition and audition_entries:
        rng = random.Random(seed)
        shuffled = list(audition_entries)
        rng.shuffle(shuffled)
        blind_items: list[dict[str, Any]] = []
        key_items: list[dict[str, Any]] = []
        for idx, entry in enumerate(shuffled, start=1):
            blind_id = f"clip_{idx:03d}"
            blind_items.append(
                {
                    "blind_id": blind_id,
                    "wav_path": entry["wav"]["path"],
                    "duration_ms": entry["wav"]["duration_ms"],
                    "sample_rate": entry["wav"]["sample_rate"],
                    "sha256": entry["wav"]["sha256"],
                    "prompt_text_for_intelligibility_check": entry["text"],
                }
            )
            key_items.append(
                {
                    "blind_id": blind_id,
                    "condition": entry["condition"],
                    "cold_or_warm": entry["cold_or_warm"],
                    "trace_kind": backend.trace_kind,
                    "conditioning_mode": conditioning_mode,
                    "prompt_provenance": prompt_provenance,
                    "wav_path": entry["wav"]["path"],
                }
            )
        manifest_obj = {
            "run_id": run_id,
            "trace_kind": backend.trace_kind,
            "model_repo": backend.model_repo,
            "model_revision": backend.model_revision,
            "conditioning_mode": conditioning_mode,
            "prompt_provenance": prompt_provenance,
            "blind_human_rating_status": "pending_independent_listeners",
            "voice_winner_claimed": False,
            "clips": blind_items,
        }
        m_path = audition_dir / "audition_manifest.json"
        k_path = audition_dir / "unblinded_key.json"
        m_path.write_text(json.dumps(manifest_obj, indent=2, sort_keys=True), encoding="utf-8")
        k_path.write_text(
            json.dumps({"run_id": run_id, "key": key_items}, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        audition_manifest_path = str(m_path)
        audition_key_path = str(k_path)

    missing_inputs: list[str] = []
    if backend.trace_kind == "synthetic_fixture":
        missing_inputs.append("real_dots_model_weights_not_exercised_in_fixture_mode")
    if prompt_provenance != "approved_character_voice":
        missing_inputs.append("approved_fictional_character_voice_prompt_and_transcript")

    open_gates: list[str] = [
        "blind_human_voice_audition_sound_only_and_face_plus_voice",
        "opus_transport_audition_parity",
        "matched_comparator_qwen3_tts_base_and_moss_tts_realtime",
        "co_loaded_gpu_trace_with_portrait_llm_asr_browser",
    ]
    if backend.trace_kind == "synthetic_fixture":
        open_gates.insert(0, "real_gpu_dots_stts_measurement")

    summary: dict[str, Any] = {
        "schema_version": 1,
        "header": header_metadata,
        "trace_path": str(trace_path),
        "audition_manifest_path": audition_manifest_path,
        "audition_key_path": audition_key_path,
        "final_timeline_sample_48k": clock.next_sample,
        "final_timeline_epoch": clock.active_epoch,
        "cold_vs_warm": {
            "cold": cold_summary.to_dict(),
            "warm": warm_summary.to_dict(),
        },
        "withheld_continuation": withheld_results,
        "delayed_utf8_numbers": delayed_summary.to_dict(),
        "articulation_s14": articulation_summary_dict,
        "short_replies": short_reply_summaries,
        "cancel_and_clean_next": cancel_result,
        "final_resources": backend.sample_resources(),
        "voice_winner_claimed": False,
        "missing_inputs": missing_inputs,
        "open_gates": open_gates,
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def _parse_float_csv(raw: str) -> tuple[float, ...]:
    return tuple(float(part.strip()) for part in raw.split(",") if part.strip())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducible R2 speech probe for dots-studio/dots.tts-mf-2steps-stts."
    )
    parser.add_argument(
        "--backend",
        choices=("dots", "fixture"),
        default="fixture",
        help="Use 'dots' for the real native model or 'fixture' for deterministic offline CPU validation.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DOTS_DEFAULT_LOCAL_MODEL,
        help="Verified local directory containing pinned dots-studio/dots.tts-mf-2steps-stts artifacts.",
    )
    parser.add_argument(
        "--dots-src-dir",
        type=Path,
        default=DOTS_DEFAULT_LOCAL_SOURCE,
        help="Pinned studio-dots-ai/dots.tts src/ directory (commit 4cf7d6b1...).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory under ignored v3/artifacts/r2/.",
    )
    parser.add_argument("--run-id", default=None, help="Optional explicit run identifier.")
    parser.add_argument("--precision", default="bfloat16", help="Inference precision for real dots backend.")
    parser.add_argument("--optimize", action="store_true", help="Enable dots torch.compile / StaticCache optimization.")
    parser.add_argument("--warmup-on-optimize", action="store_true", help="Run dots internal warmup when --optimize is set.")
    parser.add_argument("--max-generate-length", type=int, default=500, help="Maximum decoded audio patches.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--prompt-audio", default=None, help="Optional cleared reference voice WAV path.")
    parser.add_argument("--prompt-text", default=None, help="Optional exact transcript for --prompt-audio (enables tts_interleave_pair).")
    parser.add_argument(
        "--prompt-provenance",
        default="unconditional_no_prompt",
        help="Explicit provenance tag for voice conditioning.",
    )
    parser.add_argument(
        "--withhold-thresholds",
        default="3,4,6,10",
        help="Comma-separated TTS token counts before withholding continuation.",
    )
    parser.add_argument(
        "--withhold-ms",
        default="500,1500",
        help="Comma-separated withhold durations in milliseconds.",
    )
    parser.add_argument(
        "--delayed-scale",
        type=float,
        default=1.0,
        help="Scale factor for simulated LLM token-arrival delays (0 for fast CPU tests).",
    )
    parser.add_argument(
        "--source-sample-rate",
        type=int,
        default=48_000,
        help="Fixture backend source sample rate (e.g. 24000 or 44100 to exercise StatefulResampler).",
    )
    parser.add_argument(
        "--suite",
        choices=("full", "quick"),
        default="full",
        help="Run full probe suite or quick subset.",
    )
    parser.add_argument("--skip-audition", action="store_true", help="Skip writing audition WAVs.")
    parser.add_argument(
        "--no-verify-hashes",
        action="store_true",
        help="Skip SHA-256 verification (not recommended; config and pickle safety checks still run).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.prompt_text and not args.prompt_audio:
        raise SystemExit("--prompt-text requires --prompt-audio.")

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or (Path("v3/artifacts/r2") / f"{args.backend}_{run_id}")

    if args.backend == "dots":
        backend: DotsBackendProtocol = DotsNativeBackend(
            args.model_dir,
            dots_src_dir=args.dots_src_dir,
            precision=args.precision,
            optimize=args.optimize,
            max_generate_length=args.max_generate_length,
            warmup_on_optimize=args.warmup_on_optimize,
            verify_hashes=not args.no_verify_hashes,
            seed=args.seed,
        )
    else:
        backend = DotsFixtureBackend(sample_rate=args.source_sample_rate)

    summary = run_probe_suite(
        backend,
        output_dir=output_dir,
        run_id=run_id,
        withhold_thresholds=_parse_int_csv(args.withhold_thresholds),
        withhold_ms_list=_parse_float_csv(args.withhold_ms),
        prompt_audio_path=args.prompt_audio,
        prompt_text=args.prompt_text,
        prompt_provenance=args.prompt_provenance,
        seed=args.seed,
        delayed_scale=args.delayed_scale,
        write_audition=not args.skip_audition,
        suite=args.suite,
    )
    print(
        json.dumps(
            {
                "run_id": run_id,
                "trace_kind": summary["header"]["trace_kind"],
                "conditioning_mode": summary["header"]["conditioning_mode"],
                "output_dir": str(output_dir),
                "summary_path": str(output_dir / "summary.json"),
                "cold_horizons_ms": summary["cold_vs_warm"]["cold"]["horizons_ms"],
                "warm_horizons_ms": summary["cold_vs_warm"]["warm"]["horizons_ms"],
                "withheld_early_pcm": [
                    {
                        "k": item["threshold_tokens"],
                        "hold_ms": item["requested_hold_ms"],
                        "pcm_before_resume": item["pcm_emitted_before_resume"],
                        "pcm_ms_before_resume": item["pcm_ms_before_resume"],
                        "useful_before_resume": item["useful_speech_emitted_before_resume"],
                        "useful_ms_before_resume": item["useful_speech_ms_before_resume"],
                    }
                    for item in summary["withheld_continuation"]
                ],
                "cancel_ok": (
                    summary["cancel_and_clean_next"]["finish_text_called_on_cancelled"] == 0
                    and summary["cancel_and_clean_next"]["zero_post_cancel_sink_leak"]
                    and not summary["cancel_and_clean_next"]["stale_callback_accepted_on_cancelled"]
                    and not summary["cancel_and_clean_next"]["stale_callback_accepted_during_next"]
                ),
                "missing_inputs": summary["missing_inputs"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
