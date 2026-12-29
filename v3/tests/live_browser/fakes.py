"""Deterministic thread-safe fake Session test doubles for CPU-only server tests."""

from __future__ import annotations

from collections import deque
import struct
import threading
import time
from typing import Any

from v3.live_browser.protocol import PCM_BYTES_PER_TICK, SAMPLES_PER_TICK


def make_test_pcm(amplitude: int = 0) -> bytes:
    if amplitude == 0:
        return b"\x00" * PCM_BYTES_PER_TICK
    sample = max(-32768, min(32767, int(amplitude)))
    return struct.pack("<h", sample) * SAMPLES_PER_TICK


def make_test_jpeg(tag: str) -> bytes:
    # Minimal deterministic SOI..EOI byte payload with distinct content per tag.
    return b"\xff\xd8\xff\xe0" + tag.encode("utf-8") + b"\xff\xd9"


class FakeSession:
    """Thread-safe test double adhering to docs/v3/LIVE_SLICE.md Session contract."""

    def __init__(
        self,
        *,
        start_delay_s: float = 0.0,
        speak_delay_s: float = 0.0,
        interrupt_delay_s: float = 0.0,
        tick_interval_s: float = 0.002,
        speech_ticks_per_turn: int = 3,
        tail_valid_samples: int = 640,
        fail_on: dict[str, Exception] | None = None,
        inject_stale_tick_on_interrupt: bool = False,
        return_bad_epoch: int | None = None,
        return_malformed_tick: bool = False,
        block_start_event: threading.Event | None = None,
        start_entered_event: threading.Event | None = None,
    ) -> None:
        self.start_delay_s = start_delay_s
        self.speak_delay_s = speak_delay_s
        self.interrupt_delay_s = interrupt_delay_s
        self.tick_interval_s = tick_interval_s
        self.speech_ticks_per_turn = speech_ticks_per_turn
        self.tail_valid_samples = tail_valid_samples
        self.fail_on = dict(fail_on or {})
        self.inject_stale_tick_on_interrupt = inject_stale_tick_on_interrupt
        self.return_bad_epoch = return_bad_epoch
        self.return_malformed_tick = return_malformed_tick
        self.block_start_event = block_start_event
        self.start_entered_event = start_entered_event

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)

        self.started = False
        self.closed = False
        self.close_count = 0
        self.epoch = 0
        self.next_pts = 0
        self.speech_remaining = 0

        self.spoken_texts: list[str] = []
        self.interrupt_count = 0
        self.acks: list[tuple[int, int]] = []
        self._forced_queue: deque[dict[str, Any]] = deque()

    def start(self) -> None:
        if self.start_entered_event is not None:
            self.start_entered_event.set()
        if self.block_start_event is not None:
            self.block_start_event.wait(timeout=5.0)
        if self.start_delay_s > 0:
            time.sleep(self.start_delay_s)
        if "start" in self.fail_on:
            raise self.fail_on["start"]
        with self._cond:
            self.started = True
            self.epoch = 0
            self.next_pts = 0
            self.speech_remaining = 0
            self._cond.notify_all()

    def speak(self, *, text: str) -> int:
        if self.speak_delay_s > 0:
            time.sleep(self.speak_delay_s)
        if "speak" in self.fail_on:
            raise self.fail_on["speak"]
        with self._cond:
            self.spoken_texts.append(text)
            if self.return_bad_epoch is not None:
                return self.return_bad_epoch
            self.epoch += 1
            self.next_pts = 0
            self.speech_remaining = self.speech_ticks_per_turn
            self._cond.notify_all()
            return self.epoch

    def interrupt(self) -> int:
        if self.interrupt_delay_s > 0:
            time.sleep(self.interrupt_delay_s)
        if "interrupt" in self.fail_on:
            raise self.fail_on["interrupt"]
        with self._cond:
            prev_epoch = self.epoch
            self.interrupt_count += 1
            if self.return_bad_epoch is not None:
                return self.return_bad_epoch
            if self.inject_stale_tick_on_interrupt:
                # Simulate a stale tick racing out of a producer right at epoch flip.
                self._forced_queue.append(
                    {
                        "epoch": prev_epoch,
                        "pts": self.next_pts,
                        "pcm": make_test_pcm(9000),
                        "jpeg": make_test_jpeg(f"stale-e{prev_epoch}-p{self.next_pts}"),
                        "listening": False,
                        "valid_samples": SAMPLES_PER_TICK,
                    }
                )
            self.epoch += 1
            self.next_pts = 0
            self.speech_remaining = 0
            self._cond.notify_all()
            return self.epoch

    def ack(self, *, epoch: int, pts: int) -> None:
        if "ack" in self.fail_on:
            raise self.fail_on["ack"]
        with self._cond:
            self.acks.append((epoch, pts))
            self._cond.notify_all()

    def pull(self, *, timeout: float) -> dict[str, Any] | None:
        if "pull" in self.fail_on:
            raise self.fail_on["pull"]
        if self.tick_interval_s > 0:
            time.sleep(min(self.tick_interval_s, max(0.0, timeout)))
        with self._cond:
            if self.closed or not self.started:
                return None
            if self.return_malformed_tick:
                return {"epoch": self.epoch, "pts": 0}
            if self._forced_queue:
                return self._forced_queue.popleft()

            epoch = self.epoch
            pts = self.next_pts
            self.next_pts += SAMPLES_PER_TICK

            if self.speech_remaining > 0:
                is_tail = self.speech_remaining == 1
                valid_samples = self.tail_valid_samples if is_tail else SAMPLES_PER_TICK
                self.speech_remaining -= 1
                listening = False
                pcm = make_test_pcm(1200)
            else:
                listening = True
                valid_samples = 0
                pcm = make_test_pcm(0)

            return {
                "epoch": epoch,
                "pts": pts,
                "pcm": pcm,
                "jpeg": make_test_jpeg(f"e{epoch}-p{pts}-{'L' if listening else 'S'}"),
                "listening": listening,
                "valid_samples": valid_samples,
            }

    def close(self) -> None:
        with self._cond:
            self.closed = True
            self.close_count += 1
            self._cond.notify_all()
