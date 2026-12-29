"""Deterministic injected CPU test doubles for v3.live_session tests."""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, field
import json
import struct
import threading
import time
from typing import Any, Callable, Iterator

from v3.live_session.contracts import BYTES_PER_TICK, SILENCE_TICK_PCM
from v3.portrait.contracts import ControlState


def make_pcm_pattern(
    num_samples: int,
    *,
    start_index: int = 0,
    epoch_tag: int = 1,
) -> bytes:
    """Build deterministic signed 16-bit LE PCM where every sample encodes (epoch_tag, index)."""
    if num_samples < 0:
        raise ValueError("num_samples must be >= 0")
    out = bytearray(num_samples * 2)
    tag_hi = (epoch_tag & 0x0F) << 11
    for i in range(num_samples):
        idx = (start_index + i) & 0x07FF
        # Non-zero signed 16-bit value distinguishable from silence and unique per (tag, idx % 2048).
        val = ((tag_hi | idx) ^ 0x4000) - 0x4000
        if val == 0:
            val = 1
        struct.pack_into("<h", out, i * 2, val)
    return bytes(out)


def decode_fake_jpeg(jpeg: bytes) -> dict[str, Any]:
    """Decode synthetic JPEG payload emitted by FakeRenderer."""
    assert jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")
    return json.loads(jpeg[2:-2].decode("utf-8"))


@dataclass
class VoiceScript:
    """Deterministic behavior script for one voice.stream() invocation."""

    chunks: list[Any] = field(default_factory=list)
    chunk_delay_s: float = 0.0
    gates_before_chunk: dict[int, threading.Event] = field(default_factory=dict)
    on_chunk_yielded: dict[int, threading.Event] = field(default_factory=dict)
    on_stream_enter: threading.Event | None = None
    pre_register_delay_s: float = 0.0
    emit_stale_after_cancel: list[bytes] = field(default_factory=list)
    raise_on_chunk_index: tuple[int, Exception] | None = None
    raise_on_cancel_exit: Exception | None = None
    ignore_cancel_until_close: bool = False
    hang_forever_event: threading.Event | None = None
    wait_for_cancel_after_chunks: bool = False


class FakeVoice:
    """Injected VoiceProvider with concurrency detection, cancellation tracking, and fault hooks."""

    def __init__(
        self,
        *,
        scripts: list[VoiceScript] | None = None,
        script_factory: Callable[[str, int], VoiceScript] | None = None,
        fail_on_start: Exception | None = None,
        fail_on_cancel: Exception | None = None,
        start_delay_s: float = 0.0,
    ) -> None:
        self._scripts: deque[VoiceScript] = deque(scripts or [])
        self._script_factory = script_factory
        self._fail_on_start = fail_on_start
        self._fail_on_cancel = fail_on_cancel
        self._start_delay_s = start_delay_s

        self._lock = threading.Lock()
        self.started = False
        self.start_count = 0
        self.closed = False
        self.close_count = 0
        self.stream_calls: list[tuple[int, str]] = []
        self.cancelled_epochs: list[int] = []
        self.active_streams = 0
        self.max_concurrent_streams = 0
        self.concurrency_violation = False

        self._cancel_events: dict[int, threading.Event] = {}
        self._registered_epochs: set[int] = set()
        self._close_event = threading.Event()

    def start(self) -> None:
        if self._start_delay_s > 0:
            time.sleep(self._start_delay_s)
        if self._fail_on_start is not None:
            raise self._fail_on_start
        with self._lock:
            self.started = True
            self.start_count += 1

    def cancel(self, *, epoch: int) -> None:
        if self._fail_on_cancel is not None:
            raise self._fail_on_cancel
        with self._lock:
            self.cancelled_epochs.append(epoch)
            # Only signal cancel if already registered (models backends that miss pre-entry cancel).
            if epoch in self._registered_epochs:
                ev = self._cancel_events.setdefault(epoch, threading.Event())
                ev.set()

    def close(self) -> None:
        with self._lock:
            self.closed = True
            self.close_count += 1
            self._close_event.set()
            for ev in self._cancel_events.values():
                ev.set()

    def stream(self, *, text: str, epoch: int) -> Iterator[bytes]:
        with self._lock:
            assert self.started, "voice.stream() called before voice.start()"
            self.stream_calls.append((epoch, text))
            self.active_streams += 1
            if self.active_streams > self.max_concurrent_streams:
                self.max_concurrent_streams = self.active_streams
            if self.active_streams > 1:
                self.concurrency_violation = True

            if self._script_factory is not None:
                script = self._script_factory(text, epoch)
            elif self._scripts:
                script = self._scripts.popleft()
            else:
                script = VoiceScript(chunks=[make_pcm_pattern(3200, epoch_tag=epoch)])

        try:
            if script.pre_register_delay_s > 0:
                time.sleep(script.pre_register_delay_s)

            with self._lock:
                self._registered_epochs.add(epoch)
                cancel_ev = self._cancel_events.setdefault(epoch, threading.Event())

            if script.on_stream_enter is not None:
                script.on_stream_enter.set()

            if script.hang_forever_event is not None:
                script.hang_forever_event.wait()
                return

            if script.ignore_cancel_until_close:
                self._close_event.wait()
                return

            for idx, chunk in enumerate(script.chunks):
                if cancel_ev.is_set() or self._close_event.is_set():
                    for stale in script.emit_stale_after_cancel:
                        yield stale
                    if script.raise_on_cancel_exit is not None:
                        raise script.raise_on_cancel_exit
                    return

                gate = script.gates_before_chunk.get(idx)
                if gate is not None:
                    while not gate.is_set() and not cancel_ev.is_set() and not self._close_event.is_set():
                        gate.wait(timeout=0.005)
                    if cancel_ev.is_set() or self._close_event.is_set():
                        for stale in script.emit_stale_after_cancel:
                            yield stale
                        if script.raise_on_cancel_exit is not None:
                            raise script.raise_on_cancel_exit
                        return

                if script.chunk_delay_s > 0:
                    if cancel_ev.wait(timeout=script.chunk_delay_s) or self._close_event.is_set():
                        for stale in script.emit_stale_after_cancel:
                            yield stale
                        if script.raise_on_cancel_exit is not None:
                            raise script.raise_on_cancel_exit
                        return

                if script.raise_on_chunk_index is not None and idx == script.raise_on_chunk_index[0]:
                    raise script.raise_on_chunk_index[1]

                yield chunk
                ev_after = script.on_chunk_yielded.get(idx)
                if ev_after is not None:
                    ev_after.set()

            if script.wait_for_cancel_after_chunks:
                while not cancel_ev.is_set() and not self._close_event.is_set():
                    cancel_ev.wait(timeout=0.005)
                if cancel_ev.is_set():
                    for stale in script.emit_stale_after_cancel:
                        yield stale
                    if script.raise_on_cancel_exit is not None:
                        raise script.raise_on_cancel_exit
        finally:
            with self._lock:
                self.active_streams -= 1


class FakeMotion:
    """Injected MotionProvider tracking inertia, blink/gaze continuity, and single-thread safety."""

    def __init__(
        self,
        *,
        character_revision: str = "char-test-v1",
        basis_revision: str = "basis-test-v1",
        step_delay_s: float = 0.0,
        fail_on_step_count: int | None = None,
        fail_on_restore: bool = False,
        fail_on_initial_snapshot: bool = False,
        return_none_on_step: int | None = None,
        mutate_restored_state: bool = False,
    ) -> None:
        self._character_revision = character_revision
        self._basis_revision = basis_revision
        self._step_delay_s = step_delay_s
        self._fail_on_step_count = fail_on_step_count
        self._fail_on_restore = fail_on_restore
        self._fail_on_initial_snapshot = fail_on_initial_snapshot
        self._return_none_on_step = return_none_on_step
        self._mutate_restored_state = mutate_restored_state

        self._owner_lock = threading.Lock()
        self._in_call = False
        self.concurrency_violation = False

        # Internal physical & phonetic state.
        self._state: dict[str, Any] = {
            "step_count": 0,
            "yaw_deg": 0.0,
            "blink_phase": 0.0,
            "gaze_x": 0.1,
            "jaw_open": 0.0,
        }

        self.step_history: list[dict[str, Any]] = []
        self.interrupt_count = 0
        self.restore_history: list[dict[str, Any]] = []
        self.snapshot_count = 0

    def _enter(self) -> None:
        with self._owner_lock:
            if self._in_call:
                self.concurrency_violation = True
            self._in_call = True

    def _exit(self) -> None:
        with self._owner_lock:
            self._in_call = False

    def step(self, *, pts: int, pcm: bytes, listening: bool) -> Any:
        self._enter()
        try:
            assert len(pcm) == BYTES_PER_TICK, f"Expected {BYTES_PER_TICK} bytes, got {len(pcm)}"
            if listening:
                assert pcm == SILENCE_TICK_PCM, "Expected silence PCM when listening=True"

            if self._step_delay_s > 0:
                time.sleep(self._step_delay_s)

            next_step = self._state["step_count"] + 1
            if self._fail_on_step_count is not None and next_step == self._fail_on_step_count:
                raise RuntimeError(f"Injected motion failure at step {next_step}")
            if self._return_none_on_step is not None and next_step == self._return_none_on_step:
                return None

            self._state["step_count"] = next_step
            # Physical inertia evolves smoothly on every step and survives interrupt().
            self._state["yaw_deg"] = round(self._state["yaw_deg"] + 0.5, 4)
            self._state["blink_phase"] = round((self._state["blink_phase"] + 0.125) % 1.0, 4)
            self._state["gaze_x"] = round(self._state["gaze_x"] + 0.02, 4)

            if listening or pcm == SILENCE_TICK_PCM:
                self._state["jaw_open"] = 0.0
            else:
                first_sample = abs(struct.unpack_from("<h", pcm, 0)[0])
                self._state["jaw_open"] = round(min(1.0, 0.2 + (first_sample / 32768.0) * 0.7), 4)

            self.step_history.append(
                {
                    "pts": pts,
                    "listening": listening,
                    "step_count": self._state["step_count"],
                    "yaw_deg": self._state["yaw_deg"],
                    "jaw_open": self._state["jaw_open"],
                }
            )

            controls = {
                "jaw": float(self._state["jaw_open"]),
                "seal": 0.0,
                "spread": 0.0,
                "round": 0.0,
                "labiodental": 0.0,
                "cheek": 0.0,
                "blink_l": float(self._state["blink_phase"]),
                "blink_r": float(self._state["blink_phase"]),
                "squint": 0.0,
                "brow_raise": 0.0,
                "brow_furrow": 0.0,
                "gaze_x": float(self._state["gaze_x"]),
                "gaze_y": 0.0,
            }
            return ControlState(
                yaw_deg=float(self._state["yaw_deg"]),
                pitch_deg=0.0,
                roll_deg=0.0,
                controls=controls,
                character_revision=self._character_revision,
                basis_revision=self._basis_revision,
                frame_id=int(self._state["step_count"]),
            )
        finally:
            self._exit()

    def interrupt(self) -> None:
        self._enter()
        try:
            self.interrupt_count += 1
            # Clear phonetics while preserving physical inertia, blink, and gaze.
            self._state["jaw_open"] = 0.0
        finally:
            self._exit()

    def snapshot(self) -> dict[str, Any]:
        self._enter()
        try:
            if self._fail_on_initial_snapshot and self.snapshot_count == 0:
                raise RuntimeError("Injected initial snapshot failure")
            self.snapshot_count += 1
            return copy.deepcopy(self._state)
        finally:
            self._exit()

    def restore(self, state: dict[str, Any]) -> None:
        self._enter()
        try:
            if self._fail_on_restore:
                raise RuntimeError("Injected restore failure")
            self.restore_history.append(copy.deepcopy(state))
            if self._mutate_restored_state:
                # Deliberately alias passed dict to test Session defensive copying.
                self._state = state
            else:
                self._state = copy.deepcopy(state)
        finally:
            self._exit()


class FakeRenderer:
    """Injected RendererProvider with slow-render gates, concurrency detection, and fault hooks."""

    def __init__(
        self,
        *,
        render_delay_s: float = 0.0,
        fail_on_start: Exception | None = None,
        fail_on_epoch: int | None = None,
        fail_on_render_count: int | None = None,
        return_empty_on_render_count: int | None = None,
        gate_on_epoch: int | None = None,
        gate_on_pts: int | None = None,
        on_gate_enter: threading.Event | None = None,
        gate_release: threading.Event | None = None,
        hang_forever_event: threading.Event | None = None,
    ) -> None:
        self._render_delay_s = render_delay_s
        self._fail_on_start = fail_on_start
        self._fail_on_epoch = fail_on_epoch
        self._fail_on_render_count = fail_on_render_count
        self._return_empty_on_render_count = return_empty_on_render_count
        self._gate_on_epoch = gate_on_epoch
        self._gate_on_pts = gate_on_pts
        self._on_gate_enter = on_gate_enter
        self._gate_release = gate_release
        self._hang_forever_event = hang_forever_event

        self._lock = threading.Lock()
        self._in_render = False
        self.concurrency_violation = False
        self.started = False
        self.start_count = 0
        self.closed = False
        self.close_count = 0
        self.render_count = 0
        self.render_history: list[tuple[int, int]] = []

    def start(self) -> None:
        if self._fail_on_start is not None:
            raise self._fail_on_start
        with self._lock:
            self.started = True
            self.start_count += 1

    def render(self, *, state: Any, pts: int, epoch: int) -> bytes:
        with self._lock:
            assert self.started, "renderer.render() called before renderer.start()"
            if self._in_render:
                self.concurrency_violation = True
            self._in_render = True
            self.render_count += 1
            seq = self.render_count
            self.render_history.append((epoch, pts))

        try:
            if self._hang_forever_event is not None:
                self._hang_forever_event.wait()

            if (
                self._gate_release is not None
                and (self._gate_on_epoch is None or epoch == self._gate_on_epoch)
                and (self._gate_on_pts is None or pts == self._gate_on_pts)
            ):
                if self._on_gate_enter is not None:
                    self._on_gate_enter.set()
                self._gate_release.wait(timeout=5.0)

            if self._render_delay_s > 0:
                time.sleep(self._render_delay_s)

            if self._fail_on_epoch is not None and epoch == self._fail_on_epoch:
                raise RuntimeError(f"Injected renderer failure on epoch {epoch}")
            if self._fail_on_render_count is not None and seq == self._fail_on_render_count:
                raise RuntimeError(f"Injected renderer failure at render {seq}")
            if (
                self._return_empty_on_render_count is not None
                and seq == self._return_empty_on_render_count
            ):
                return b""

            payload = {
                "epoch": epoch,
                "pts": pts,
                "render_seq": seq,
                "step_count": getattr(state, "frame_id", None),
                "yaw_deg": getattr(state, "yaw_deg", 0.0),
                "jaw_open": getattr(state, "controls", {}).get("jaw", 0.0),
                "blink_phase": getattr(state, "controls", {}).get("blink_l", 0.0),
                "gaze_x": getattr(state, "controls", {}).get("gaze_x", 0.0),
            }
            return b"\xff\xd8" + json.dumps(payload, sort_keys=True).encode("utf-8") + b"\xff\xd9"
        finally:
            with self._lock:
                self._in_render = False

    def close(self) -> None:
        with self._lock:
            self.closed = True
            self.close_count += 1
