"""End-to-end CPU tests running the real v3.live_voice.worker in synthetic_fixture mode.

Exercises the actual v3.live_voice.worker + v3.speech.dots.DotsFixtureBackend +
DotsIncrementalUtterance + StatefulResampler across a separate Python subprocess
without GPU or downloads.
"""

from __future__ import annotations

import sys
import threading
import time

from v3 import REPO_ROOT
from v3.live_voice import PCM_SAMPLE_RATE, Voice


def test_fixture_worker_incremental_streaming_tail_flush_short_reply_and_reuse() -> None:
    voice = Voice(
        backend="synthetic_fixture",
        python_executable=sys.executable,
        repo_root=REPO_ROOT,
        max_buffered_samples=7_680,
        max_frame_samples=3_840,
        fixture_sample_rate=PCM_SAMPLE_RATE,
        fixture_step_sleep_s=0.01,
        warmup_enabled=True,
    )
    try:
        voice.start()
        pid = voice.worker_pid
        assert pid is not None
        assert voice.worker_info["backend"] == "synthetic_fixture"
        assert voice.worker_info["trace_kind"] == "synthetic_fixture"
        assert voice.worker_info["sample_rate"] == 48_000
        assert voice.worker_info["warmed"] is True

        # 1. Multi-chunk utterance: verify first chunk arrives incrementally BEFORE final EOF.
        chunks_t0: list[float] = []
        chunks: list[bytes] = []
        for chunk in voice.stream(
            text=(
                "We could plan a quiet stargazing evening outside town on Thursday, "
                "and bring warm cider if the sky stays clear after sunset."
            ),
            epoch=1,
        ):
            chunks_t0.append(time.monotonic())
            assert len(chunk) > 0
            assert len(chunk) % 2 == 0
            chunks.append(chunk)

        assert len(chunks) >= 4
        # First chunk arrived earlier than final tail chunk (proving streaming, not buffered).
        assert chunks_t0[-1] > chunks_t0[0]
        assert voice.stats["last_utterance_metrics"]["tail_samples"] > 0

        # 2. Short reply below dots initial_lookahead=3 still flushes cleanly on EOF.
        short_pcm = b"".join(voice.stream(text="Yes.", epoch=2))
        assert len(short_pcm) > 0
        assert len(short_pcm) % 2 == 0
        assert voice.stats["last_utterance_metrics"]["tail_samples"] > 0

        # 3. Cancel mid-utterance from another thread and reuse same worker PID.
        got_first = threading.Event()
        cancelled_chunks: list[bytes] = []

        def consume() -> None:
            for c in voice.stream(
                text=(
                    "We could go on Tuesday afternoon and check the astronomy exhibit right after "
                    "lunch, then walk over to the park before dinner and stay until sunset."
                ),
                epoch=3,
            ):
                cancelled_chunks.append(c)
                got_first.set()

        t = threading.Thread(target=consume)
        t.start()
        assert got_first.wait(timeout=3.0)
        voice.cancel(epoch=3)
        t.join(timeout=3.0)
        assert not t.is_alive()
        assert len(cancelled_chunks) >= 1

        # 4. Clean utterance after cancel on the EXACT same persistent worker PID.
        recovered_pcm = b"".join(
            voice.stream(text="Got it, Thursday afternoon works much better.", epoch=4)
        )
        assert len(recovered_pcm) > 0
        assert len(recovered_pcm) % 2 == 0
        assert voice.worker_pid == pid
    finally:
        voice.close()


def test_fixture_worker_non_48k_source_resamples_to_48k_with_tail_flush() -> None:
    voice = Voice(
        backend="synthetic_fixture",
        python_executable=sys.executable,
        repo_root=REPO_ROOT,
        fixture_sample_rate=24_000,
        max_buffered_samples=15_360,
        max_frame_samples=3_840,
        warmup_enabled=False,
    )
    try:
        voice.start()
        assert voice.worker_info["source_sample_rate"] == 24_000
        assert voice.worker_info["sample_rate"] == 48_000

        pcm = b"".join(
            voice.stream(
                text="The total is $12.50 at 3:15 p.m., Dr. Reed, and we meet Thursday.",
                epoch=1,
            )
        )
        assert len(pcm) > 0
        assert len(pcm) % 2 == 0
        assert voice.stats["last_utterance_metrics"]["tail_samples"] > 0
    finally:
        voice.close()
