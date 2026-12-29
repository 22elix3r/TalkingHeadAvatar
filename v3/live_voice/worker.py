"""Persistent separate R2 speech worker hosting pinned v3.speech dots streaming backend.

Launched by v3.live_voice.Voice over dedicated inherited IPC pipes (--ctrl-fd, --data-fd)
so noisy library stdout/stderr cannot corrupt binary PCM framing.

Threading model:
- Main thread owns ALL backend loading, warmup, tokenization, DotsIncrementalUtterance
  synthesis, finish_text() tail flush, and abort_session() teardown (single CUDA thread).
- Background ControlReaderThread reads small JSON commands (start_utterance, credit,
  cancel, shutdown) from ctrl_fd so cancellation wakes credit backpressure immediately.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any

from v3.live_voice.config import (
    DEFAULT_MAX_FRAME_SAMPLES,
    PCM_CHANNELS,
    PCM_SAMPLE_RATE,
    PCM_SAMPLE_WIDTH_BYTES,
    TECHNICAL_SYNTHETIC_PROMPT_TEXT,
    VerifiedVoicePrompt,
    VoicePromptConfig,
    verify_voice_prompt_policy,
)
from v3.live_voice.errors import ProtocolError, VoiceAssetPolicyError
from v3.live_voice.protocol import (
    CMD_CANCEL,
    CMD_CREDIT,
    CMD_INIT,
    CMD_SHUTDOWN,
    CMD_START_UTTERANCE,
    EVT_CANCELLED,
    EVT_EOF,
    EVT_ERROR,
    EVT_READY,
    EVT_SHUTDOWN_ACK,
    MAX_PCM_FRAME_SAMPLES,
    PCM_FLAG_FROM_FINISH,
    PCM_FLAG_USEFUL_SPEECH,
    PROTOCOL_VERSION,
    read_frame,
    write_json_frame,
    write_pcm_frame,
)


class _UtteranceCancelled(Exception):
    """Internal control-flow sentinel unwinding synthesis promptly without draining."""


class _WorkerState:
    """Thread-safe shared control state between ControlReaderThread and main thread."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.pending_start: dict[str, Any] | None = None
        self.active_epoch: int | None = None
        self.credit_samples: int = 0
        self.cancelled_up_to_epoch: int = -1
        self.cancel_reason: str = "cancelled"
        self.shutdown_requested: bool = False
        self.ctrl_error: str | None = None

    def is_cancelled(self, epoch: int) -> bool:
        with self.lock:
            return self.shutdown_requested or epoch <= self.cancelled_up_to_epoch

    def current_cancel_reason(self) -> str:
        with self.lock:
            return "shutdown" if self.shutdown_requested else self.cancel_reason

    def wait_for_credit_or_cancel(self, epoch: int) -> int:
        with self.lock:
            while (
                self.credit_samples <= 0
                and not self.shutdown_requested
                and epoch > self.cancelled_up_to_epoch
            ):
                self.cv.wait()
            if self.shutdown_requested or epoch <= self.cancelled_up_to_epoch:
                raise _UtteranceCancelled()
            return self.credit_samples

    def consume_credit(self, epoch: int, n_samples: int) -> None:
        with self.lock:
            if self.active_epoch != epoch or self.credit_samples < n_samples:
                raise _UtteranceCancelled()
            self.credit_samples -= n_samples


def _float32_to_pcm16le(pcm_f32: Any) -> bytes:
    """Convert 1D finite float32 PCM in [-1, 1] to mono signed 16-bit LE bytes."""
    import numpy as np

    arr = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return b""
    if not bool(np.isfinite(arr).all()):
        raise ValueError("Speech backend produced non-finite PCM sample(s).")
    clipped = np.clip(arr, -1.0, 1.0)
    return np.round(clipped * 32767.0).astype("<i2").tobytes()


def _verify_init_prompt(
    raw_prompt: dict[str, Any] | None,
    *,
    backend_mode: str,
    repo_root: Path,
) -> VerifiedVoicePrompt | None:
    if raw_prompt is None:
        if backend_mode == "dots":
            raise VoiceAssetPolicyError(
                "Real dots worker requires an explicit verified voice prompt "
                "(default technical synthetic prompt or explicitly authorized custom prompt)."
            )
        return None
    if not isinstance(raw_prompt, dict):
        raise VoiceAssetPolicyError("CMD_INIT prompt must be a dict or None.")
    prompt_cfg = VoicePromptConfig.authorized_custom(
        audio_path=str(raw_prompt["audio_path"]),
        transcript=str(raw_prompt["transcript"]),
        provenance=str(raw_prompt["provenance"]),
        expected_sha256=str(raw_prompt["expected_sha256"]),
        template_name=str(raw_prompt.get("template_name") or "tts_interleave_pair"),
    )
    return verify_voice_prompt_policy(prompt_cfg, repo_root=repo_root)


def _ctrl_reader_loop(ctrl_fd: int, state: _WorkerState) -> None:
    try:
        while True:
            frame = read_frame(ctrl_fd)
            if frame is None:
                with state.lock:
                    state.shutdown_requested = True
                    state.cv.notify_all()
                return
            msg_type, payload = frame
            if not isinstance(payload, dict):
                with state.lock:
                    state.ctrl_error = f"Expected JSON control frame, got {type(payload).__name__}"
                    state.shutdown_requested = True
                    state.cv.notify_all()
                return

            if msg_type == CMD_START_UTTERANCE:
                with state.lock:
                    state.pending_start = payload
                    state.cv.notify_all()
            elif msg_type == CMD_CREDIT:
                epoch = int(payload.get("epoch", -1))
                samples = int(payload.get("samples", 0))
                if samples > 0:
                    with state.lock:
                        if state.active_epoch == epoch:
                            state.credit_samples += samples
                            state.cv.notify_all()
            elif msg_type == CMD_CANCEL:
                epoch = int(payload.get("epoch", -1))
                reason = str(payload.get("reason") or "cancelled")
                with state.lock:
                    if epoch > state.cancelled_up_to_epoch:
                        state.cancelled_up_to_epoch = epoch
                        state.cancel_reason = reason
                    state.cv.notify_all()
            elif msg_type == CMD_SHUTDOWN:
                with state.lock:
                    state.shutdown_requested = True
                    state.cancel_reason = str(payload.get("reason") or "shutdown")
                    state.cv.notify_all()
                return
            else:
                with state.lock:
                    state.ctrl_error = f"Unexpected control msg_type=0x{msg_type:02x}"
                    state.shutdown_requested = True
                    state.cv.notify_all()
                return
    except Exception as exc:
        with state.lock:
            state.ctrl_error = str(exc)
            state.shutdown_requested = True
            state.cv.notify_all()
    finally:
        try:
            os.close(ctrl_fd)
        except OSError:
            pass


def _run_worker(ctrl_fd: int, data_fd: int) -> int:
    # Ensure offline mode inside worker too.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    data_lock = threading.Lock()

    def send_json(msg_type: int, payload: dict[str, Any]) -> None:
        with data_lock:
            write_json_frame(data_fd, msg_type, payload)

    def send_pcm(
        *,
        epoch: int,
        first_sample: int,
        end_sample: int,
        pcm: bytes,
        flags: int,
    ) -> None:
        with data_lock:
            write_pcm_frame(
                data_fd,
                epoch=epoch,
                first_sample=first_sample,
                end_sample=end_sample,
                pcm=pcm,
                flags=flags,
            )

    state = _WorkerState()

    def _on_signal(_signum: int, _frame: Any) -> None:
        with state.lock:
            state.shutdown_requested = True
            state.cancel_reason = "signal"
            state.cv.notify_all()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    # 1. Read CMD_INIT synchronously before starting background control thread.
    try:
        init_frame = read_frame(ctrl_fd)
        if init_frame is None:
            return 0
        msg_type, init_payload = init_frame
        if msg_type != CMD_INIT or not isinstance(init_payload, dict):
            raise ProtocolError(
                f"Expected CMD_INIT (0x{CMD_INIT:02x}) as first worker frame, got 0x{msg_type:02x}."
            )
        if int(init_payload.get("protocol_version", -1)) != PROTOCOL_VERSION:
            raise ProtocolError(
                f"Protocol version mismatch: got {init_payload.get('protocol_version')}, "
                f"expected {PROTOCOL_VERSION}."
            )

        backend_mode = str(init_payload.get("backend") or "dots")
        if backend_mode not in ("dots", "synthetic_fixture"):
            raise ValueError(f"Unsupported worker backend={backend_mode!r}.")

        repo_root = Path(str(init_payload.get("repo_root") or os.getcwd())).resolve()
        session_id = str(init_payload.get("session_id") or "live-voice")
        max_frame_samples = int(init_payload.get("max_frame_samples") or DEFAULT_MAX_FRAME_SAMPLES)
        max_frame_samples = max(1, min(max_frame_samples, MAX_PCM_FRAME_SAMPLES))
        warmup_enabled = bool(init_payload.get("warmup_enabled", True))

        verified_prompt = _verify_init_prompt(
            init_payload.get("prompt"),
            backend_mode=backend_mode,
            repo_root=repo_root,
        )

        # Lazily import v3.speech inside the R2 worker process.
        from v3.speech.contracts import AudioSpan, TimelineClock
        from v3.speech.dots import (
            DotsBackendProtocol,
            DotsFixtureBackend,
            DotsIncrementalUtterance,
            DotsNativeBackend,
        )

        t_load0 = time.monotonic_ns()
        if backend_mode == "dots":
            backend: DotsBackendProtocol = DotsNativeBackend(
                model_dir=Path(str(init_payload["dots_model_dir"])),
                dots_src_dir=Path(str(init_payload["dots_src_dir"])),
                precision=str(init_payload.get("precision") or "bfloat16"),
                optimize=bool(init_payload.get("optimize", False)),
                max_generate_length=int(init_payload.get("max_generate_length") or 500),
                max_sequence_length=int(init_payload.get("max_sequence_length") or 2048),
                seed=int(init_payload.get("seed", 42)),
            )
        else:
            backend = DotsFixtureBackend(
                sample_rate=int(init_payload.get("fixture_sample_rate") or PCM_SAMPLE_RATE),
                step_sleep_s=float(init_payload.get("fixture_step_sleep_s") or 0.0),
            )
        load_elapsed_ms = (time.monotonic_ns() - t_load0) / 1e6

        prompt_audio_path = (
            None if verified_prompt is None else str(verified_prompt.audio_path)
        )
        prompt_text = None if verified_prompt is None else verified_prompt.transcript
        prompt_template = (
            "tts_interleave"
            if verified_prompt is None
            else verified_prompt.template_name
        )
        prompt_provenance = (
            "synthetic_fixture_no_prompt"
            if verified_prompt is None
            else verified_prompt.provenance
        )
        prompt_sha256 = None if verified_prompt is None else verified_prompt.sha256

        # 2. Warm backend (mirrors v3/bench/coload.py) before reporting READY.
        t_warm0 = time.monotonic_ns()
        if warmup_enabled:
            warm_clock = TimelineClock(
                clock_id="live-voice-warmup-48k", sample_rate=PCM_SAMPLE_RATE
            )
            warm_tokens = [
                int(t)
                for t in backend.tokenizer.encode(
                    TECHNICAL_SYNTHETIC_PROMPT_TEXT, add_special_tokens=False
                )
            ]
            utt_warm = DotsIncrementalUtterance(
                backend,
                warm_clock,
                run_id=f"{session_id}-warmup",
                session_id=f"{session_id}-warmup",
                turn_id="warmup_cold",
                cold_or_warm="cold",
                prompt_audio_path=prompt_audio_path,
                prompt_text=prompt_text,
                template_name=prompt_template,
            )
            for tid in warm_tokens:
                utt_warm.push_text_token(tid)
            utt_warm.finish_text(right_pad_to_10ms_frame=False)
        warmup_elapsed_ms = (time.monotonic_ns() - t_warm0) / 1e6

        send_json(
            EVT_READY,
            {
                "protocol_version": PROTOCOL_VERSION,
                "pid": os.getpid(),
                "python_executable": sys.executable,
                "sys_prefix": sys.prefix,
                "backend": backend_mode,
                "backend_name": backend.backend_name,
                "trace_kind": backend.trace_kind,
                "sample_rate": PCM_SAMPLE_RATE,
                "source_sample_rate": backend.sample_rate,
                "channels": PCM_CHANNELS,
                "sample_width_bytes": PCM_SAMPLE_WIDTH_BYTES,
                "model_repo": backend.model_repo,
                "model_revision": backend.model_revision,
                "code_revision": backend.code_revision,
                "prompt_provenance": prompt_provenance,
                "prompt_audio_sha256": prompt_sha256,
                "load_elapsed_ms": round(load_elapsed_ms, 3),
                "warmup_elapsed_ms": round(warmup_elapsed_ms, 3),
                "warmed": warmup_enabled,
            },
        )
    except Exception as exc:
        try:
            send_json(
                EVT_ERROR,
                {
                    "epoch": None,
                    "code": type(exc).__name__,
                    "message": str(exc),
                    "fatal": True,
                },
            )
        except OSError:
            pass
        try:
            os.close(ctrl_fd)
        except OSError:
            pass
        try:
            os.close(data_fd)
        except OSError:
            pass
        return 2

    # 3. Start background control reader thread and serve persistent utterances on main thread.
    ctrl_thread = threading.Thread(
        target=_ctrl_reader_loop,
        args=(ctrl_fd, state),
        name="v3-live-voice-worker-ctrl",
        daemon=True,
    )
    ctrl_thread.start()

    clock = TimelineClock(clock_id="live-voice-worker-48k", sample_rate=PCM_SAMPLE_RATE)
    exit_code = 0

    try:
        while True:
            with state.lock:
                while state.pending_start is None and not state.shutdown_requested:
                    state.cv.wait()
                if state.shutdown_requested:
                    break
                req = state.pending_start
                state.pending_start = None
                assert req is not None
                epoch = int(req["epoch"])
                turn_id = str(req.get("turn_id") or f"e{epoch}")
                text = str(req.get("text") or "")
                initial_credit = int(req.get("initial_credit_samples") or max_frame_samples)

                if epoch <= state.cancelled_up_to_epoch:
                    cancel_reason = state.cancel_reason
                    pre_cancelled = True
                else:
                    pre_cancelled = False
                    state.active_epoch = epoch
                    state.credit_samples = max(1, initial_credit)

            if pre_cancelled:
                send_json(
                    EVT_CANCELLED,
                    {
                        "epoch": epoch,
                        "emitted_samples": 0,
                        "drained_finish_text": False,
                        "cancel_to_stop_ms": 0.0,
                        "reason": cancel_reason,
                    },
                )
                continue

            utt_start_ns = time.monotonic_ns()
            utt_sample_cursor = 0
            tail_samples_sent = 0
            chunks_sent = 0
            utt: DotsIncrementalUtterance | None = None

            def _on_audio(span: AudioSpan) -> None:
                nonlocal utt_sample_cursor, tail_samples_sent, chunks_sent
                n_valid = int(span.valid_samples)
                if n_valid <= 0:
                    return
                if state.is_cancelled(epoch):
                    raise _UtteranceCancelled()

                pcm_bytes = _float32_to_pcm16le(span.pcm[:n_valid])
                flags = 0
                if span.from_finish:
                    flags |= PCM_FLAG_FROM_FINISH
                if span.is_useful_speech:
                    flags |= PCM_FLAG_USEFUL_SPEECH

                offset = 0
                while offset < n_valid:
                    avail = state.wait_for_credit_or_cancel(epoch)
                    take = min(n_valid - offset, max_frame_samples, avail)
                    slice_bytes = pcm_bytes[
                        offset * PCM_SAMPLE_WIDTH_BYTES : (offset + take) * PCM_SAMPLE_WIDTH_BYTES
                    ]
                    first_s = utt_sample_cursor
                    end_s = first_s + take
                    state.consume_credit(epoch, take)
                    send_pcm(
                        epoch=epoch,
                        first_sample=first_s,
                        end_sample=end_s,
                        pcm=slice_bytes,
                        flags=flags,
                    )
                    utt_sample_cursor = end_s
                    chunks_sent += 1
                    if span.from_finish:
                        tail_samples_sent += take
                    offset += take

            try:
                tokens = [
                    int(t) for t in backend.tokenizer.encode(text, add_special_tokens=False)
                ]
                if not tokens:
                    with state.lock:
                        if state.active_epoch == epoch:
                            state.active_epoch = None
                            state.credit_samples = 0
                    send_json(
                        EVT_EOF,
                        {
                            "epoch": epoch,
                            "total_samples": 0,
                            "tail_samples": 0,
                            "chunks": 0,
                            "elapsed_ms": round((time.monotonic_ns() - utt_start_ns) / 1e6, 3),
                        },
                    )
                    continue

                if state.is_cancelled(epoch):
                    raise _UtteranceCancelled()

                utt = DotsIncrementalUtterance(
                    backend,
                    clock,
                    run_id=session_id,
                    session_id=session_id,
                    turn_id=turn_id,
                    cold_or_warm="warm",
                    prompt_audio_path=prompt_audio_path,
                    prompt_text=prompt_text,
                    template_name=prompt_template,
                    on_audio=_on_audio,
                )

                if state.is_cancelled(epoch):
                    raise _UtteranceCancelled()

                for tid in tokens:
                    state.wait_for_credit_or_cancel(epoch)
                    utt.push_text_token(tid)

                state.wait_for_credit_or_cancel(epoch)
                utt.finish_text(right_pad_to_10ms_frame=False)

                with state.lock:
                    if state.active_epoch == epoch:
                        state.active_epoch = None
                        state.credit_samples = 0

                send_json(
                    EVT_EOF,
                    {
                        "epoch": epoch,
                        "total_samples": utt_sample_cursor,
                        "tail_samples": tail_samples_sent,
                        "chunks": chunks_sent,
                        "elapsed_ms": round((time.monotonic_ns() - utt_start_ns) / 1e6, 3),
                    },
                )
            except _UtteranceCancelled:
                cancel_t0 = time.monotonic_ns()
                reason = state.current_cancel_reason()
                cancel_to_stop_ms = 0.0
                if utt is not None and not utt.is_finished and not utt.is_cancelled:
                    receipt = utt.cancel(reason=reason)
                    cancel_to_stop_ms = float(receipt.cancel_to_stop_ms)
                else:
                    cancel_to_stop_ms = round((time.monotonic_ns() - cancel_t0) / 1e6, 3)

                with state.lock:
                    if state.active_epoch == epoch:
                        state.active_epoch = None
                        state.credit_samples = 0
                    shutting_down = state.shutdown_requested

                if not shutting_down:
                    send_json(
                        EVT_CANCELLED,
                        {
                            "epoch": epoch,
                            "emitted_samples": utt_sample_cursor,
                            "drained_finish_text": False,
                            "cancel_to_stop_ms": cancel_to_stop_ms,
                            "reason": reason,
                        },
                    )
            except BrokenPipeError:
                with state.lock:
                    state.shutdown_requested = True
                break
            except Exception as exc:
                if utt is not None and not utt.is_finished and not utt.is_cancelled:
                    try:
                        utt.cancel(reason="worker_exception")
                    except Exception:
                        pass
                with state.lock:
                    if state.active_epoch == epoch:
                        state.active_epoch = None
                        state.credit_samples = 0
                    shutting_down = state.shutdown_requested
                if not shutting_down:
                    try:
                        send_json(
                            EVT_ERROR,
                            {
                                "epoch": epoch,
                                "code": type(exc).__name__,
                                "message": str(exc),
                                "fatal": False,
                            },
                        )
                    except OSError:
                        break
    finally:
        try:
            send_json(EVT_SHUTDOWN_ACK, {"ok": state.ctrl_error is None})
        except OSError:
            pass
        try:
            os.close(data_fd)
        except OSError:
            pass
        ctrl_thread.join(timeout=1.0)
        if state.ctrl_error is not None:
            exit_code = 1

    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Persistent R2 speech worker for v3.live_voice."
    )
    parser.add_argument("--ctrl-fd", type=int, required=True)
    parser.add_argument("--data-fd", type=int, required=True)
    args = parser.parse_args(argv)
    return _run_worker(ctrl_fd=args.ctrl_fd, data_fd=args.data_fd)


if __name__ == "__main__":
    sys.exit(main())
