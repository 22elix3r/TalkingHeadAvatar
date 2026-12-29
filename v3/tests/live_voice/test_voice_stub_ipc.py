"""Synthetic CPU tests for v3.live_voice.Voice using an isolated stub worker process.

Verifies:
- Incremental PCM output BEFORE worker EOF (no whole-utterance buffering)
- Contiguous mono signed 16-bit LE 48000 Hz PCM & tail flush on EOF
- Bounded local IPC backpressure (worker stalls at cap, resumes cleanly with zero drops,
  and cancels promptly even while blocked on backpressure)
- Cross-thread cancellation, stale epoch fencing, stale cancel protection, and stale PCM drop
- Persistent single-worker reuse across normal, cancelled, early-break, and error turns
- One-active-utterance enforcement, startup errors, mid-utterance crash, teardown, and privacy
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any

import pytest

from v3 import REPO_ROOT
from v3.live_voice import (
    ProtocolError,
    Voice,
    VoiceBusyError,
    VoiceClosedError,
    VoiceStartupError,
    VoiceTimeoutError,
    VoiceWorkerError,
)
from v3.tests.live_voice.stub_worker import _make_pcm_samples

STUB_SCRIPT = Path(__file__).resolve().parent / "stub_worker.py"


def _stub_cmd(
    *,
    startup_mode: str = "ok",
    events_file: Path | None = None,
    ignore_shutdown: bool = False,
    noisy_stdout: bool = False,
) -> list[str]:
    cmd = [sys.executable, "-u", str(STUB_SCRIPT), "--startup-mode", startup_mode]
    if events_file is not None:
        cmd.extend(["--events-file", str(events_file)])
    if ignore_shutdown:
        cmd.append("--ignore-shutdown")
    if noisy_stdout:
        cmd.append("--noisy-stdout")
    return cmd


def _read_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _wait_until(predicate: Any, *, timeout_s: float = 3.0, interval_s: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return bool(predicate())


def test_output_arrives_before_eof_with_contiguous_pcm_and_tail_flush(tmp_path: Path) -> None:
    events_file = tmp_path / "stub_events.jsonl"
    gate_file = tmp_path / "release_after_first.flag"
    trace_file = tmp_path / "parent_trace.jsonl"

    voice = Voice(
        backend="synthetic_stub",
        repo_root=REPO_ROOT,
        worker_command=_stub_cmd(events_file=events_file, noisy_stdout=True),
        max_buffered_samples=6_400,
        max_frame_samples=1_600,
        trace_path=trace_file,
    )
    try:
        voice.start()
        assert voice.is_started
        assert voice.worker_info["sample_rate"] == 48_000
        assert voice.worker_info["trace_kind"] == "synthetic"

        directive = json.dumps(
            {
                "chunks": 3,
                "chunk_samples": 1600,
                "tail_samples": 800,
                "gate_file": str(gate_file),
            }
        )
        stream = voice.stream(text=directive, epoch=1)

        # First chunk MUST arrive while the worker is still gated before chunk 2 and EOF!
        first_chunk = next(stream)
        assert len(first_chunk) == 1600 * 2
        assert first_chunk == _make_pcm_samples(1, 0, 1600, is_tail=False)

        assert _wait_until(
            lambda: any(e["event"] == "waiting_gate" for e in _read_events(events_file))
        )
        events_before_release = _read_events(events_file)
        assert not any(e["event"] == "eof_sent" for e in events_before_release)
        assert not any(e["event"] == "tail_sent" for e in events_before_release)

        # Now release gate and drain remaining chunks + tail flush.
        gate_file.write_text("go", encoding="utf-8")
        rest = list(stream)
        all_pcm = b"".join([first_chunk, *rest])

        expected = b"".join(
            [
                _make_pcm_samples(1, 0, 1600, is_tail=False),
                _make_pcm_samples(1, 1600, 1600, is_tail=False),
                _make_pcm_samples(1, 3200, 1600, is_tail=False),
                _make_pcm_samples(1, 4800, 800, is_tail=True),
            ]
        )
        assert len(all_pcm) == (3 * 1600 + 800) * 2
        assert all_pcm == expected
        # Verify signed 16-bit LE decodability
        unpacked = struct.unpack(f"<{len(all_pcm) // 2}h", all_pcm)
        assert len(unpacked) == 5600

        # Verify trace contains timing/sample events and ZERO raw text or PCM bytes.
        trace_text = trace_file.read_text(encoding="utf-8")
        assert "release_after_first" not in trace_text
        assert "utterance_eof" in trace_text
        assert "pcm_chunk" in trace_text
        assert voice.stats["utterances_completed"] == 1
        assert voice.stats["last_utterance_metrics"]["tail_samples"] == 800
    finally:
        voice.close()


def test_backpressure_throttles_worker_and_resumes_without_drops(tmp_path: Path) -> None:
    events_file = tmp_path / "bp_events.jsonl"
    # Tight cap: only 3,200 samples (2 chunks of 1,600) may be buffered unread.
    voice = Voice(
        backend="synthetic_stub",
        repo_root=REPO_ROOT,
        worker_command=_stub_cmd(events_file=events_file),
        max_buffered_samples=3_200,
        max_frame_samples=1_600,
    )
    try:
        voice.start()
        directive = json.dumps(
            {
                "chunks": 10,
                "chunk_samples": 1600,
                "tail_samples": 800,
            }
        )
        stream = voice.stream(text=directive, epoch=1)

        # Wait without consuming ANY chunks: worker must block after 2 chunks (3,200 samples).
        assert _wait_until(
            lambda: any(e["event"] == "blocked_on_credit" for e in _read_events(events_file))
        )
        # Wait an extra 100 ms to confirm worker stays throttled rather than running ahead.
        time.sleep(0.1)
        sent_while_paused = [
            e for e in _read_events(events_file) if e["event"] in ("chunk_sent", "tail_sent")
        ]
        assert len(sent_while_paused) == 2
        assert sent_while_paused[-1]["end_sample"] == 3200
        assert not any(e["event"] == "eof_sent" for e in _read_events(events_file))

        # Consume 1 chunk -> releases 1,600 samples of credit -> worker advances by 1 chunk only.
        c0 = next(stream)
        assert c0 == _make_pcm_samples(1, 0, 1600)
        assert _wait_until(
            lambda: sum(1 for e in _read_events(events_file) if e["event"] == "chunk_sent") == 3
        )
        time.sleep(0.08)
        sent_after_one = [
            e for e in _read_events(events_file) if e["event"] in ("chunk_sent", "tail_sent")
        ]
        assert len(sent_after_one) == 3

        # Drain the rest and verify exact contiguity with zero dropped samples.
        all_pcm = b"".join([c0, *list(stream)])
        assert len(all_pcm) == (10 * 1600 + 800) * 2
        expected = b"".join(
            [_make_pcm_samples(1, i * 1600, 1600) for i in range(10)]
            + [_make_pcm_samples(1, 16000, 800, is_tail=True)]
        )
        assert all_pcm == expected
    finally:
        voice.close()


def test_cancel_while_blocked_on_backpressure_unblocks_promptly_without_tail_drain(
    tmp_path: Path,
) -> None:
    events_file = tmp_path / "bp_cancel_events.jsonl"
    voice = Voice(
        backend="synthetic_stub",
        repo_root=REPO_ROOT,
        worker_command=_stub_cmd(events_file=events_file),
        max_buffered_samples=3_200,
        max_frame_samples=1_600,
    )
    try:
        voice.start()
        directive = json.dumps(
            {
                "chunks": 20,
                "chunk_samples": 1600,
                "tail_samples": 1600,
            }
        )
        stream = voice.stream(text=directive, epoch=1)

        # Wait until worker is stalled on backpressure credit.
        assert _wait_until(
            lambda: any(e["event"] == "blocked_on_credit" for e in _read_events(events_file))
        )

        # Cancel from another thread: must wake blocked worker AND stop stream cleanly.
        t0 = time.monotonic()
        cancel_thread = threading.Thread(target=lambda: voice.cancel(epoch=1))
        cancel_thread.start()
        cancel_thread.join(timeout=2.0)
        assert not cancel_thread.is_alive()

        # Stream must immediately stop yielding (all unread buffered chunks purged!).
        remaining = list(stream)
        assert remaining == []
        assert (time.monotonic() - t0) < 1.0

        assert _wait_until(
            lambda: any(e["event"] == "cancelled" for e in _read_events(events_file))
        )
        events = _read_events(events_file)
        assert not any(e["event"] == "tail_sent" for e in events)
        assert not any(e["event"] == "eof_sent" for e in events)

        # Immediately reuse the SAME worker for epoch 2.
        next_chunks = list(
            voice.stream(
                text=json.dumps({"chunks": 2, "chunk_samples": 1600, "tail_samples": 400}),
                epoch=2,
            )
        )
        assert sum(len(c) for c in next_chunks) == (2 * 1600 + 400) * 2
    finally:
        voice.close()


def test_cross_thread_cancel_unblocks_waiting_stream_and_drops_stale_pcm(
    tmp_path: Path,
) -> None:
    events_file = tmp_path / "cancel_events.jsonl"
    voice = Voice(
        backend="synthetic_stub",
        repo_root=REPO_ROOT,
        worker_command=_stub_cmd(events_file=events_file),
        max_buffered_samples=16_000,
        max_frame_samples=1_600,
    )
    try:
        voice.start()
        # 40 chunks * 40ms = 1.6s full utterance; cancel right after chunk 0 while waiting on chunk 1!
        directive = json.dumps(
            {
                "chunks": 40,
                "chunk_samples": 1600,
                "tail_samples": 1600,
                "step_sleep_s": 0.04,
                "inject_stale_after_cancel": True,
            }
        )
        got_first = threading.Event()
        collected: list[bytes] = []
        done_time: list[float] = []

        def consumer() -> None:
            for chunk in voice.stream(text=directive, epoch=1):
                collected.append(chunk)
                got_first.set()
            done_time.append(time.monotonic())

        t = threading.Thread(target=consumer)
        t.start()
        assert got_first.wait(timeout=2.0)

        t_cancel = time.monotonic()
        voice.cancel(epoch=1)
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert len(done_time) == 1
        assert (done_time[0] - t_cancel) < 0.25
        # Must NOT have received the full utterance or the injected stale post-cancel frame.
        assert 1 <= len(collected) <= 3

        assert _wait_until(
            lambda: any(e["event"] == "stale_pcm_injected" for e in _read_events(events_file))
        )
        assert _wait_until(lambda: voice.stats["stale_chunks_dropped"] >= 1)
    finally:
        voice.close()


def test_stale_epoch_fencing_and_stale_cancel_protection(tmp_path: Path) -> None:
    events_file = tmp_path / "stale_events.jsonl"
    gate_file = tmp_path / "gate_e2.flag"
    voice = Voice(
        backend="synthetic_stub",
        repo_root=REPO_ROOT,
        worker_command=_stub_cmd(events_file=events_file),
    )
    try:
        voice.start()

        # 1. Pre-cancelled epoch yields nothing and never touches the worker.
        voice.cancel(epoch=1)
        assert list(voice.stream(text="should not run", epoch=1)) == []
        assert voice.stats["stale_epochs_rejected"] == 1
        assert not any(
            e["event"] == "utterance_start" and e.get("epoch") == 1
            for e in _read_events(events_file)
        )

        # 2. Active epoch 2 must NOT be cancelled by a delayed cancel(epoch=1).
        stream2 = voice.stream(
            text=json.dumps(
                {
                    "chunks": 2,
                    "chunk_samples": 1600,
                    "tail_samples": 400,
                    "gate_file": str(gate_file),
                }
            ),
            epoch=2,
        )
        c0 = next(stream2)
        assert len(c0) == 3200
        voice.cancel(epoch=1)  # stale!
        assert voice.stats["stale_cancels_rejected"] == 1
        gate_file.write_text("go", encoding="utf-8")
        rest = list(stream2)
        assert sum(len(c) for c in [c0, *rest]) == (2 * 1600 + 400) * 2

        # 3. Replaying an old epoch (<= highest_started_epoch) is cleanly fenced.
        assert list(voice.stream(text="stale replay", epoch=2)) == []
        assert list(voice.stream(text="older replay", epoch=0)) == []
        assert voice.stats["stale_epochs_rejected"] == 3
    finally:
        voice.close()


def test_persistent_worker_reuse_across_normal_cancel_break_and_recoverable_error(
    tmp_path: Path,
) -> None:
    events_file = tmp_path / "reuse_events.jsonl"
    voice = Voice(
        backend="synthetic_stub",
        repo_root=REPO_ROOT,
        worker_command=_stub_cmd(events_file=events_file),
        max_buffered_samples=6_400,
        max_frame_samples=1_600,
    )
    try:
        voice.start()
        initial_pid = voice.worker_pid
        assert initial_pid is not None

        # Turn 1: normal EOF
        out1 = b"".join(
            voice.stream(
                text=json.dumps({"chunks": 2, "chunk_samples": 1600, "tail_samples": 400}),
                epoch=1,
            )
        )
        assert len(out1) == (2 * 1600 + 400) * 2

        # Turn 2: consumer breaks early after 1 chunk (implicit cancel cleanup)
        got = 0
        for _chunk in voice.stream(
            text=json.dumps({"chunks": 10, "chunk_samples": 1600, "tail_samples": 800, "step_sleep_s": 0.02}),
            epoch=2,
        ):
            got += 1
            break
        assert got == 1

        # Turn 3: iterator closed BEFORE first next()
        s3 = voice.stream(
            text=json.dumps({"chunks": 5, "chunk_samples": 1600, "tail_samples": 400}),
            epoch=3,
        )
        s3.close()

        # Turn 4: whitespace-only text completes cleanly with 0 bytes
        assert list(voice.stream(text="   \n\t ", epoch=4)) == []

        # Turn 5: recoverable non-fatal worker error after chunk 0
        with pytest.raises(VoiceWorkerError, match="SimulatedSynthesisError"):
            list(
                voice.stream(
                    text=json.dumps(
                        {"chunks": 4, "chunk_samples": 1600, "error_after_chunk": 0}
                    ),
                    epoch=5,
                )
            )

        # Turn 6: worker is STILL alive with the exact same PID and streams cleanly!
        assert voice.worker_pid == initial_pid
        out6 = b"".join(
            voice.stream(
                text=json.dumps({"chunks": 3, "chunk_samples": 1600, "tail_samples": 600}),
                epoch=6,
            )
        )
        assert len(out6) == (3 * 1600 + 600) * 2
        assert out6 == b"".join(
            [
                _make_pcm_samples(6, 0, 1600),
                _make_pcm_samples(6, 1600, 1600),
                _make_pcm_samples(6, 3200, 1600),
                _make_pcm_samples(6, 4800, 600, is_tail=True),
            ]
        )

        # All worker-side events came from the single persistent worker PID.
        pids = {e["pid"] for e in _read_events(events_file)}
        assert pids == {initial_pid}
    finally:
        voice.close()


def test_one_active_utterance_enforced(tmp_path: Path) -> None:
    gate_file = tmp_path / "busy_gate.flag"
    voice = Voice(
        backend="synthetic_stub",
        repo_root=REPO_ROOT,
        worker_command=_stub_cmd(),
    )
    try:
        voice.start()
        s1 = voice.stream(
            text=json.dumps({"chunks": 2, "chunk_samples": 1600, "gate_file": str(gate_file)}),
            epoch=1,
        )
        _ = next(s1)
        with pytest.raises(VoiceBusyError, match="Only one active utterance"):
            voice.stream(text="concurrent", epoch=2)
        gate_file.write_text("go", encoding="utf-8")
        list(s1)
    finally:
        voice.close()


@pytest.mark.parametrize(
    ("startup_mode", "exc_cls", "match"),
    [
        ("exit_nonzero", VoiceStartupError, "simulated missing dependency failure"),
        ("error_event", VoiceStartupError, "StubStartupError"),
        ("hang", VoiceTimeoutError, "Timed out"),
        ("bad_format", VoiceStartupError, "incompatible PCM format"),
        ("bad_magic", VoiceStartupError, "Invalid IPC magic"),
    ],
)
def test_startup_errors_fail_cleanly_without_leaking_worker(
    startup_mode: str,
    exc_cls: type[BaseException],
    match: str,
) -> None:
    voice = Voice(
        backend="synthetic_stub",
        repo_root=REPO_ROOT,
        worker_command=_stub_cmd(startup_mode=startup_mode),
        startup_timeout_s=0.4,
        close_timeout_s=0.5,
    )
    with pytest.raises(exc_cls, match=match):
        voice.start()
    assert not voice.is_started
    assert voice.worker_pid is None
    voice.close()


def test_mid_utterance_worker_crash_surfaces_error_never_silent_eof() -> None:
    voice = Voice(
        backend="synthetic_stub",
        repo_root=REPO_ROOT,
        worker_command=_stub_cmd(),
    )
    try:
        voice.start()
        stream = voice.stream(
            text=json.dumps({"chunks": 4, "chunk_samples": 1600, "crash_after_chunk": 0}),
            epoch=1,
        )
        first = next(stream)
        assert len(first) == 3200
        with pytest.raises(VoiceWorkerError, match="exited unexpectedly"):
            next(stream)
        with pytest.raises(VoiceWorkerError, match="unavailable"):
            voice.stream(text="after crash", epoch=2)
    finally:
        voice.close()


def test_protocol_violations_credit_overflow_and_non_contiguous_samples() -> None:
    # 1. Worker ignoring credit cap is rejected with ProtocolError
    v1 = Voice(
        backend="synthetic_stub",
        repo_root=REPO_ROOT,
        worker_command=_stub_cmd(),
        max_buffered_samples=1_600,
        max_frame_samples=1_600,
    )
    try:
        v1.start()
        s = v1.stream(
            text=json.dumps({"chunks": 4, "chunk_samples": 1600, "overflow_credit": True}),
            epoch=1,
        )
        time.sleep(0.1)
        with pytest.raises(ProtocolError, match="credit window"):
            list(s)
    finally:
        v1.close()

    # 2. Non-contiguous sample interval is rejected with ProtocolError
    v2 = Voice(
        backend="synthetic_stub",
        repo_root=REPO_ROOT,
        worker_command=_stub_cmd(),
    )
    try:
        v2.start()
        with pytest.raises(ProtocolError, match="Non-contiguous PCM"):
            list(
                v2.stream(
                    text=json.dumps({"chunks": 3, "chunk_samples": 1600, "non_contiguous": True}),
                    epoch=1,
                )
            )
    finally:
        v2.close()


def test_close_unblocks_blocked_stream_kills_unresponsive_worker_and_is_idempotent(
    tmp_path: Path,
) -> None:
    gate_file = tmp_path / "never_released.flag"
    voice = Voice(
        backend="synthetic_stub",
        repo_root=REPO_ROOT,
        worker_command=_stub_cmd(ignore_shutdown=True),
        close_timeout_s=0.3,
    )
    voice.start()
    stream = voice.stream(
        text=json.dumps({"chunks": 3, "chunk_samples": 1600, "gate_file": str(gate_file)}),
        epoch=1,
    )
    _ = next(stream)

    unblocked = threading.Event()

    def blocked_reader() -> None:
        list(stream)
        unblocked.set()

    t = threading.Thread(target=blocked_reader)
    t.start()
    time.sleep(0.05)
    assert not unblocked.is_set()

    voice.close()
    assert unblocked.wait(timeout=2.0)
    t.join(timeout=2.0)
    assert not voice.is_started
    assert voice.worker_pid is None

    # Idempotent close and rejected operations after close
    voice.close()
    with pytest.raises(VoiceClosedError):
        voice.start()
    with pytest.raises(VoiceClosedError):
        voice.stream(text="closed", epoch=2)
    # Late cancel after close is a safe no-op
    voice.cancel(epoch=2)


def test_epoch_zero_start_idempotent_and_cancel_before_old_iterator_consumed(
    tmp_path: Path,
) -> None:
    gate_file = tmp_path / "hold_e0.flag"
    voice = Voice(
        backend="synthetic_stub",
        repo_root=REPO_ROOT,
        worker_command=_stub_cmd(),
    )
    try:
        voice.start()
        pid = voice.worker_pid
        # start() is idempotent on an already-running worker
        voice.start()
        assert voice.worker_pid == pid

        # Argument validation on stream/cancel
        with pytest.raises(TypeError):
            voice.stream(text="bad epoch", epoch=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            voice.stream(text="neg epoch", epoch=-1)
        with pytest.raises(TypeError):
            voice.stream(text=123, epoch=0)  # type: ignore[arg-type]

        # Epoch 0 is valid as the first epoch; cancel while consumer still holds s0 reference.
        s0 = voice.stream(
            text=json.dumps({"chunks": 3, "chunk_samples": 1600, "gate_file": str(gate_file)}),
            epoch=0,
        )
        c0 = next(s0)
        assert len(c0) == 3200

        voice.cancel(epoch=0)
        # Immediately start epoch 1 BEFORE old iterator s0 is drained or closed.
        out1 = b"".join(
            voice.stream(
                text=json.dumps({"chunks": 2, "chunk_samples": 1600, "tail_samples": 400}),
                epoch=1,
            )
        )
        assert len(out1) == (2 * 1600 + 400) * 2

        # Old cancelled iterator yields nothing and never disturbs epoch 1/2.
        assert list(s0) == []
        assert voice.worker_pid == pid
    finally:
        voice.close()
