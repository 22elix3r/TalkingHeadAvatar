"""Deterministic CPU-only stub worker speaking exact v3.live_voice.protocol for tests.

Uses zero GPU, zero torch, zero downloads. Supports scripted scenarios via JSON-encoded
utterance text or plain text defaults, and optionally logs worker-side lifecycle events
to `--events-file` so tests can verify output before EOF, backpressure stalls, cancel
without tail drain, stale-epoch framing, and persistent worker reuse.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any

from v3.live_voice.config import (
    PCM_CHANNELS,
    PCM_SAMPLE_RATE,
    PCM_SAMPLE_WIDTH_BYTES,
)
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
    PCM_FLAG_FROM_FINISH,
    PCM_FLAG_USEFUL_SPEECH,
    PROTOCOL_VERSION,
    read_frame,
    write_json_frame,
    write_pcm_frame,
)


class _Cancelled(Exception):
    pass


def _make_pcm_samples(epoch: int, first_sample: int, count: int, *, is_tail: bool = False) -> bytes:
    """Build deterministic signed 16-bit LE PCM samples uniquely tagging epoch and sample index."""
    base = 20000 if is_tail else ((epoch % 10) + 1) * 1000
    values = [
        max(-32767, min(32767, base + ((first_sample + i) % 997) - 498))
        for i in range(count)
    ]
    return struct.pack(f"<{count}h", *values)


class _StubState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.pending_start: dict[str, Any] | None = None
        self.active_epoch: int | None = None
        self.credit_samples: int = 0
        self.cancelled_up_to_epoch: int = -1
        self.cancel_reason: str = "cancelled"
        self.shutdown_requested: bool = False


def _append_event(events_path: Path | None, event: str, **fields: Any) -> None:
    if events_path is None:
        return
    row = {
        "pid": os.getpid(),
        "monotonic_ns": time.monotonic_ns(),
        "event": event,
        **fields,
    }
    with events_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(row, sort_keys=True) + "\n")
        fp.flush()


def _parse_directive(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {
        "chunks": 3,
        "chunk_samples": 1600,
        "tail_samples": 800,
        "step_sleep_s": 0.0,
    }


def _ctrl_loop(ctrl_fd: int, state: _StubState, *, ignore_shutdown: bool) -> None:
    try:
        while True:
            frame = read_frame(ctrl_fd)
            if frame is None:
                if not ignore_shutdown:
                    with state.lock:
                        state.shutdown_requested = True
                        state.cv.notify_all()
                return
            msg_type, payload = frame
            if not isinstance(payload, dict):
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
                if not ignore_shutdown:
                    with state.lock:
                        state.shutdown_requested = True
                        state.cv.notify_all()
                    return
    except Exception:
        with state.lock:
            state.shutdown_requested = True
            state.cv.notify_all()
    finally:
        try:
            os.close(ctrl_fd)
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthetic stub worker for v3.live_voice tests.")
    parser.add_argument("--ctrl-fd", type=int, required=True)
    parser.add_argument("--data-fd", type=int, required=True)
    parser.add_argument("--startup-mode", default="ok")
    parser.add_argument("--events-file", type=Path, default=None)
    parser.add_argument("--ignore-shutdown", action="store_true")
    parser.add_argument("--noisy-stdout", action="store_true")
    args = parser.parse_args(argv)

    ctrl_fd = args.ctrl_fd
    data_fd = args.data_fd
    events_path: Path | None = args.events_file

    if args.noisy_stdout:
        # Prove stdout/stderr noise never corrupts the dedicated IPC pipes.
        print("noisy third-party startup banner on stdout", flush=True)
        print("noisy third-party warning on stderr", file=sys.stderr, flush=True)

    init_frame = read_frame(ctrl_fd)
    if init_frame is None:
        return 0
    msg_type, init_payload = init_frame
    assert msg_type == CMD_INIT and isinstance(init_payload, dict)

    mode = str(args.startup_mode)
    if mode == "exit_nonzero":
        print("simulated missing dependency failure in stub", file=sys.stderr, flush=True)
        return 3
    if mode == "error_event":
        write_json_frame(
            data_fd,
            EVT_ERROR,
            {
                "epoch": None,
                "code": "StubStartupError",
                "message": "Simulated fatal startup error",
                "fatal": True,
            },
        )
        return 2
    if mode == "hang":
        time.sleep(30.0)
        return 0
    if mode == "bad_magic":
        os.write(data_fd, b"NOPE12345678")
        return 1
    if mode == "bad_format":
        write_json_frame(
            data_fd,
            EVT_READY,
            {
                "protocol_version": PROTOCOL_VERSION,
                "pid": os.getpid(),
                "backend": "synthetic_stub",
                "backend_name": "stub_bad_format",
                "trace_kind": "synthetic",
                "sample_rate": 24_000,
                "channels": PCM_CHANNELS,
                "sample_width_bytes": PCM_SAMPLE_WIDTH_BYTES,
            },
        )
        time.sleep(1.0)
        return 0

    max_frame_samples = int(init_payload.get("max_frame_samples") or 7680)
    write_json_frame(
        data_fd,
        EVT_READY,
        {
            "protocol_version": PROTOCOL_VERSION,
            "pid": os.getpid(),
            "backend": "synthetic_stub",
            "backend_name": "synthetic_stub_worker",
            "trace_kind": "synthetic",
            "sample_rate": PCM_SAMPLE_RATE,
            "source_sample_rate": PCM_SAMPLE_RATE,
            "channels": PCM_CHANNELS,
            "sample_width_bytes": PCM_SAMPLE_WIDTH_BYTES,
            "prompt_provenance": "synthetic_stub_test_only",
            "prompt_audio_sha256": None,
            "load_elapsed_ms": 0.1,
            "warmup_elapsed_ms": 0.1,
            "warmed": True,
        },
    )
    _append_event(events_path, "ready")

    state = _StubState()
    ctrl_t = threading.Thread(
        target=_ctrl_loop,
        args=(ctrl_fd, state),
        kwargs={"ignore_shutdown": bool(args.ignore_shutdown)},
        daemon=True,
    )
    ctrl_t.start()

    def wait_credit(epoch: int) -> int:
        with state.lock:
            logged_block = False
            while (
                state.credit_samples <= 0
                and not state.shutdown_requested
                and epoch > state.cancelled_up_to_epoch
            ):
                if not logged_block:
                    logged_block = True
                    _append_event(events_path, "blocked_on_credit", epoch=epoch)
                state.cv.wait()
            if state.shutdown_requested or epoch <= state.cancelled_up_to_epoch:
                raise _Cancelled()
            return state.credit_samples

    def is_cancelled(epoch: int) -> bool:
        with state.lock:
            return state.shutdown_requested or epoch <= state.cancelled_up_to_epoch

    def consume_credit(epoch: int, n: int) -> None:
        with state.lock:
            if state.active_epoch != epoch or state.credit_samples < n:
                raise _Cancelled()
            state.credit_samples -= n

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
                text = str(req.get("text") or "")
                initial_credit = int(req.get("initial_credit_samples") or max_frame_samples)
                if epoch <= state.cancelled_up_to_epoch:
                    pre_cancelled = True
                    cancel_reason = state.cancel_reason
                else:
                    pre_cancelled = False
                    state.active_epoch = epoch
                    state.credit_samples = initial_credit

            if pre_cancelled:
                _append_event(events_path, "pre_cancelled", epoch=epoch)
                write_json_frame(
                    data_fd,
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

            directive = _parse_directive(text)
            _append_event(events_path, "utterance_start", epoch=epoch)

            n_chunks = int(directive.get("chunks", 3))
            chunk_samples = int(directive.get("chunk_samples", 1600))
            tail_samples = int(directive.get("tail_samples", 800))
            step_sleep_s = float(directive.get("step_sleep_s", 0.0))
            gate_file = directive.get("gate_file")
            crash_after = directive.get("crash_after_chunk")
            error_after = directive.get("error_after_chunk")
            inject_stale = bool(directive.get("inject_stale_after_cancel", False))
            overflow_credit = bool(directive.get("overflow_credit", False))
            non_contiguous = bool(directive.get("non_contiguous", False))

            cursor = 0
            chunks_sent = 0
            tail_sent = 0

            def send_samples(n_samples: int, *, is_tail: bool) -> None:
                nonlocal cursor, chunks_sent, tail_sent
                remaining = n_samples
                while remaining > 0:
                    if overflow_credit:
                        take = min(remaining, max_frame_samples)
                    else:
                        avail = wait_credit(epoch)
                        take = min(remaining, max_frame_samples, avail)
                        consume_credit(epoch, take)
                    start_s = cursor + (16 if (non_contiguous and chunks_sent == 1) else 0)
                    end_s = start_s + take
                    pcm = _make_pcm_samples(epoch, cursor, take, is_tail=is_tail)
                    flags = PCM_FLAG_USEFUL_SPEECH | (PCM_FLAG_FROM_FINISH if is_tail else 0)
                    write_pcm_frame(
                        data_fd,
                        epoch=epoch,
                        first_sample=start_s,
                        end_sample=end_s,
                        pcm=pcm,
                        flags=flags,
                    )
                    cursor = end_s
                    chunks_sent += 1
                    if is_tail:
                        tail_sent += take
                    _append_event(
                        events_path,
                        "tail_sent" if is_tail else "chunk_sent",
                        epoch=epoch,
                        first_sample=start_s,
                        end_sample=end_s,
                        chunks_sent=chunks_sent,
                    )
                    remaining -= take

            try:
                for idx in range(n_chunks):
                    if not overflow_credit:
                        wait_credit(epoch)
                    if step_sleep_s > 0 and idx > 0:
                        deadline = time.monotonic() + step_sleep_s
                        while time.monotonic() < deadline:
                            if is_cancelled(epoch):
                                raise _Cancelled()
                            time.sleep(min(0.005, max(0.0, deadline - time.monotonic())))
                    if is_cancelled(epoch):
                        raise _Cancelled()
                    send_samples(chunk_samples, is_tail=False)

                    if args.noisy_stdout and idx == 0:
                        print("noisy mid-stream stdout line", flush=True)

                    if crash_after is not None and idx == int(crash_after):
                        _append_event(events_path, "crashing", epoch=epoch)
                        print("simulated worker crash mid-utterance", file=sys.stderr, flush=True)
                        os._exit(9)

                    if error_after is not None and idx == int(error_after):
                        with state.lock:
                            state.active_epoch = None
                            state.credit_samples = 0
                        _append_event(events_path, "error_sent", epoch=epoch)
                        write_json_frame(
                            data_fd,
                            EVT_ERROR,
                            {
                                "epoch": epoch,
                                "code": "SimulatedSynthesisError",
                                "message": "Recoverable synthesis error after first chunk",
                                "fatal": False,
                            },
                        )
                        cursor = -1  # mark handled
                        break

                    if gate_file and idx == 0:
                        gate = Path(str(gate_file))
                        _append_event(events_path, "waiting_gate", epoch=epoch)
                        while not gate.is_file():
                            if is_cancelled(epoch):
                                raise _Cancelled()
                            time.sleep(0.005)
                        _append_event(events_path, "gate_released", epoch=epoch)

                if cursor == -1:
                    continue

                if tail_samples > 0:
                    if not overflow_credit:
                        wait_credit(epoch)
                    send_samples(tail_samples, is_tail=True)

                with state.lock:
                    state.active_epoch = None
                    state.credit_samples = 0

                _append_event(
                    events_path,
                    "eof_sent",
                    epoch=epoch,
                    total_samples=cursor,
                    tail_samples=tail_sent,
                )
                write_json_frame(
                    data_fd,
                    EVT_EOF,
                    {
                        "epoch": epoch,
                        "total_samples": cursor,
                        "tail_samples": tail_sent,
                        "chunks": chunks_sent,
                        "elapsed_ms": 1.0,
                    },
                )
            except _Cancelled:
                if inject_stale:
                    stale_pcm = _make_pcm_samples(epoch, cursor, 480, is_tail=True)
                    write_pcm_frame(
                        data_fd,
                        epoch=epoch,
                        first_sample=cursor,
                        end_sample=cursor + 480,
                        pcm=stale_pcm,
                        flags=PCM_FLAG_FROM_FINISH,
                    )
                    _append_event(events_path, "stale_pcm_injected", epoch=epoch)
                with state.lock:
                    state.active_epoch = None
                    state.credit_samples = 0
                    shutting_down = state.shutdown_requested
                    reason = state.cancel_reason
                _append_event(
                    events_path,
                    "cancelled",
                    epoch=epoch,
                    emitted_samples=cursor,
                    drained_finish_text=False,
                )
                if not shutting_down:
                    write_json_frame(
                        data_fd,
                        EVT_CANCELLED,
                        {
                            "epoch": epoch,
                            "emitted_samples": cursor,
                            "drained_finish_text": False,
                            "cancel_to_stop_ms": 0.2,
                            "reason": reason,
                        },
                    )
    finally:
        _append_event(events_path, "shutdown")
        try:
            write_json_frame(data_fd, EVT_SHUTDOWN_ACK, {"ok": True})
        except OSError:
            pass
        try:
            os.close(data_fd)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
