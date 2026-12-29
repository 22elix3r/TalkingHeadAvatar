"""Loopback-only single-client binary WebSocket server for v3.live_browser."""

from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from .protocol import (
    MAX_UNACKED_TICKS_DEFAULT,
    MAX_UNACKED_TICKS_LIMIT,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_TICK,
    VIDEO_FPS,
    ProtocolError,
    TickPacket,
    encode_tick_frame,
    is_allowed_origin,
    validate_client_message,
    validate_loopback_host,
    validate_tick_dict,
)
from .providers import ProviderCompositionError, SessionFactory, SessionProtocol, create_real_session
from .telemetry import SessionTelemetry

LOGGER = logging.getLogger("v3.live_browser")
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _require_aiohttp() -> Any:
    try:
        from aiohttp import WSMsgType, web
    except ImportError as exc:
        raise RuntimeError(
            "v3.live_browser requires 'aiohttp' in the R1 Python environment "
            "(tested with aiohttp 3.13.3 on Python 3.14). Install it in your R1 environment."
        ) from exc
    return web, WSMsgType


@dataclass(frozen=True)
class LiveBrowserConfig:
    """Validated runtime configuration for LiveBrowserServer."""

    host: str = "127.0.0.1"
    port: int = 8765
    max_unacked_ticks: int = MAX_UNACKED_TICKS_DEFAULT
    pull_timeout_s: float = 0.05
    ws_send_timeout_s: float = 10.0
    telemetry_interval_s: float = 0.5
    trace_out: Path | None = None
    run_id: str = "v3-live-browser"

    def __post_init__(self) -> None:
        normalized_host = validate_loopback_host(self.host)
        object.__setattr__(self, "host", normalized_host)
        if not isinstance(self.port, int) or isinstance(self.port, bool) or not (0 <= self.port <= 65535):
            raise ValueError(f"port must be an int in 0..65535, got {self.port!r}")
        if (
            not isinstance(self.max_unacked_ticks, int)
            or isinstance(self.max_unacked_ticks, bool)
            or not (1 <= self.max_unacked_ticks <= MAX_UNACKED_TICKS_LIMIT)
        ):
            raise ValueError(
                f"max_unacked_ticks must be an int in 1..{MAX_UNACKED_TICKS_LIMIT}, "
                f"got {self.max_unacked_ticks!r}"
            )
        if not (0.005 <= self.pull_timeout_s <= 1.0):
            raise ValueError(f"pull_timeout_s must be in [0.005, 1.0], got {self.pull_timeout_s!r}")
        if not (0.5 <= self.ws_send_timeout_s <= 60.0):
            raise ValueError(f"ws_send_timeout_s must be in [0.5, 60.0], got {self.ws_send_timeout_s!r}")
        if not (0.1 <= self.telemetry_interval_s <= 10.0):
            raise ValueError(
                f"telemetry_interval_s must be in [0.1, 10.0], got {self.telemetry_interval_s!r}"
            )


class _ActiveSessionBridge:
    """Owns one connected browser client's session lifecycle, threads, fencing, and bounded queues."""

    def __init__(
        self,
        *,
        ws: Any,
        loop: asyncio.AbstractEventLoop,
        session_factory: SessionFactory,
        config: LiveBrowserConfig,
    ) -> None:
        self._ws = ws
        self._loop = loop
        self._session_factory = session_factory
        self._config = config

        self.session_id = f"live-{uuid.uuid4().hex[:12]}"
        self.telemetry = self._new_telemetry(self.session_id)

        self._session: SessionProtocol | None = None
        self._state: str = "idle"  # idle | starting | running | error | closing | closed

        self._control_lock = asyncio.Lock()
        self._ws_send_lock = asyncio.Lock()
        self._state_lock = threading.Lock()
        self._capacity_cond = threading.Condition(self._state_lock)

        self._active_epoch: int = 0
        self._fenced_up_to_epoch: int = -1
        self._pending_fence: bool = False
        self._pending_transitions: int = 0
        self._start_aborted: bool = False
        self._outbound: deque[tuple[TickPacket, int]] = deque()
        self._in_flight_pts: set[int] = set()
        self._sent_pts_in_epoch: set[int] = set()
        self._last_acked_pts: int | None = None
        self._server_seq: int = 0
        self._closing: bool = False
        self._closed_once: bool = False

        self._outbound_ready = asyncio.Event()
        self._stop_pull = threading.Event()
        self._pull_thread: threading.Thread | None = None
        self._sender_task: asyncio.Task[None] | None = None
        self._telemetry_task: asyncio.Task[None] | None = None
        self._start_future: asyncio.Future[Any] | None = None
        self._last_ack_future: asyncio.Future[Any] | None = None
        self._control_tasks: set[asyncio.Task[Any]] = set()

        self._control_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="v3-live-ctrl",
        )
        self._ack_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="v3-live-ack",
        )

    def _new_telemetry(self, session_id: str) -> SessionTelemetry:
        return SessionTelemetry(
            run_id=self._config.run_id,
            session_id=session_id,
            trace_path=self._config.trace_out,
        )

    @property
    def state(self) -> str:
        with self._state_lock:
            return self._state

    def status_snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            in_flight = len(self._in_flight_pts)
            outbound = len(self._outbound)
            state = self._state
            epoch = self._active_epoch
        snap = self.telemetry.snapshot(
            in_flight_ticks=in_flight,
            outbound_queue_ticks=outbound,
            max_unacked_ticks=self._config.max_unacked_ticks,
        )
        snap["state"] = state
        snap["active_epoch"] = epoch
        return snap

    def dispatch_control(self, coro: Any) -> asyncio.Task[Any]:
        """Run a control coroutine off the WS receive loop so ping/ack/end/interrupt stay responsive."""
        task = self._loop.create_task(coro)
        self._control_tasks.add(task)
        task.add_done_callback(self._control_tasks.discard)
        return task

    def request_abort_start(self) -> None:
        with self._state_lock:
            if self._state == "starting":
                self._start_aborted = True

    def request_immediate_fence(self) -> bool:
        """Synchronously fence outbound ticks the moment interrupt/speak arrives on WS."""
        with self._state_lock:
            if self._state == "running" and not self._closing:
                self._pending_transitions += 1
                self._pending_fence = True
                self._fenced_up_to_epoch = max(self._fenced_up_to_epoch, self._active_epoch)
                return True
            return False

    async def _send_json_locked(self, payload: dict[str, Any]) -> None:
        if self._ws.closed:
            return
        await asyncio.wait_for(
            self._ws.send_json(payload),
            timeout=self._config.ws_send_timeout_s,
        )

    async def send_json(self, payload: dict[str, Any]) -> None:
        async with self._ws_send_lock:
            await self._send_json_locked(payload)

    async def send_error(
        self,
        *,
        code: str,
        message: str,
        stage: str,
        recoverable: bool = True,
    ) -> None:
        self.telemetry.record_error(code=code, stage=stage)
        try:
            await self.send_json(
                {
                    "type": "error",
                    "code": code,
                    "stage": stage,
                    "message": message,
                    "recoverable": recoverable,
                    "server_monotonic_ns": time.monotonic_ns(),
                }
            )
        except Exception:
            pass

    async def handle_start(self) -> None:
        async with self._control_lock:
            with self._state_lock:
                if self._closing:
                    return
                if self._state in ("starting", "running"):
                    already = True
                else:
                    already = False
                    self._state = "starting"
                    self._start_aborted = False
                    self._pending_transitions = 0

            if already:
                await self.send_error(
                    code="already_started",
                    stage="start",
                    message="Session is already active.",
                    recoverable=True,
                )
                return

            # Start each call with a fresh session_id / clean R0 trace epoch timeline.
            old_telemetry = self.telemetry
            self.session_id = f"live-{uuid.uuid4().hex[:12]}"
            self.telemetry = self._new_telemetry(self.session_id)
            old_telemetry.close()

            await self.send_json(
                {
                    "type": "status",
                    "state": "starting",
                    "session_id": self.session_id,
                    "server_monotonic_ns": time.monotonic_ns(),
                }
            )

            def _create_and_start() -> SessionProtocol:
                session = self._session_factory()
                try:
                    session.start()
                except Exception:
                    try:
                        session.close()
                    except Exception:
                        pass
                    raise
                return session

            fut = self._loop.run_in_executor(self._control_executor, _create_and_start)
            self._start_future = fut
            try:
                session = await fut
            except ProviderCompositionError as exc:
                with self._state_lock:
                    if not self._closing:
                        self._state = "error"
                await self.send_error(
                    code="provider_unavailable",
                    stage="start",
                    message=str(exc),
                    recoverable=True,
                )
                return
            except Exception as exc:
                with self._state_lock:
                    if not self._closing:
                        self._state = "error"
                await self.send_error(
                    code="session_start_failed",
                    stage="start",
                    message=f"Failed to start live session: {type(exc).__name__}: {exc}",
                    recoverable=True,
                )
                return
            finally:
                self._start_future = None

            with self._state_lock:
                if self._closing:
                    # close() owns teardown of the started session via _start_future.
                    return
                aborted = self._start_aborted
                if not aborted:
                    self._session = session
                    self._active_epoch = 0
                    self._fenced_up_to_epoch = -1
                    self._pending_fence = False
                    self._outbound.clear()
                    self._in_flight_pts.clear()
                    self._sent_pts_in_epoch.clear()
                    self._last_acked_pts = None
                    self._state = "running"

            if aborted:
                try:
                    await self._loop.run_in_executor(self._control_executor, session.close)
                except Exception:
                    pass
                with self._state_lock:
                    if not self._closing:
                        self._state = "idle"
                        self._start_aborted = False
                return

            self.telemetry.record_session_started()

            await self.send_json(
                {
                    "type": "started",
                    "session_id": self.session_id,
                    "epoch": 0,
                    "sample_rate": SAMPLE_RATE_HZ,
                    "samples_per_tick": SAMPLES_PER_TICK,
                    "fps": VIDEO_FPS,
                    "max_unacked_ticks": self._config.max_unacked_ticks,
                    "server_monotonic_ns": time.monotonic_ns(),
                }
            )

            self._outbound_ready.clear()
            self._stop_pull.clear()
            self._sender_task = self._loop.create_task(
                self._sender_loop(), name=f"sender-{self.session_id}"
            )
            self._telemetry_task = self._loop.create_task(
                self._telemetry_loop(), name=f"telemetry-{self.session_id}"
            )
            self._pull_thread = threading.Thread(
                target=self._pull_worker,
                name=f"pull-{self.session_id}",
                daemon=False,
            )
            self._pull_thread.start()

    async def handle_speak(self, *, text: str, client_seq: int, prefenced: bool = False) -> None:
        await self._handle_epoch_transition(
            reason="speak", text=text, client_seq=client_seq, prefenced=prefenced
        )

    async def handle_interrupt(self, *, client_seq: int, prefenced: bool = False) -> None:
        await self._handle_epoch_transition(
            reason="interrupt", text=None, client_seq=client_seq, prefenced=prefenced
        )

    async def _handle_epoch_transition(
        self,
        *,
        reason: str,
        text: str | None,
        client_seq: int,
        prefenced: bool,
    ) -> None:
        decrement_pending = prefenced
        try:
            async with self._control_lock:
                with self._state_lock:
                    if self._closing or self._state != "running" or self._session is None:
                        not_running = True
                    else:
                        not_running = False
                        session = self._session
                        self._fenced_up_to_epoch = max(self._fenced_up_to_epoch, self._active_epoch)
                        self._pending_fence = True

                        purged = 0
                        retained: deque[tuple[TickPacket, int]] = deque()
                        while self._outbound:
                            item = self._outbound.popleft()
                            if item[0].epoch <= self._fenced_up_to_epoch:
                                purged += 1
                            else:
                                retained.append(item)
                        self._outbound = retained
                        self._in_flight_pts.clear()
                        self._sent_pts_in_epoch.clear()
                        self._last_acked_pts = None
                        self._capacity_cond.notify_all()

                if not_running:
                    await self.send_error(
                        code="session_not_running",
                        stage=reason,
                        message="Start the call before speaking or interrupting.",
                        recoverable=True,
                    )
                    return

                # Flush any ack already accepted prior to this fence so Session rewinds
                # to the exact latest acknowledged motion snapshot on interrupt/speak.
                ack_fut = self._last_ack_future
                if ack_fut is not None and not ack_fut.done():
                    try:
                        await ack_fut
                    except Exception:
                        pass

                call_start_ns = time.monotonic_ns()
                try:
                    if reason == "speak":
                        assert text is not None
                        new_epoch = await self._loop.run_in_executor(
                            self._control_executor,
                            lambda: session.speak(text=text),
                        )
                    else:
                        new_epoch = await self._loop.run_in_executor(
                            self._control_executor,
                            session.interrupt,
                        )
                except Exception as exc:
                    await self.send_error(
                        code="provider_error",
                        stage=reason,
                        message=f"Provider {reason} failed: {type(exc).__name__}: {exc}",
                        recoverable=True,
                    )
                    await self._stop_session_for_error()
                    return
                service_ns = max(0, time.monotonic_ns() - call_start_ns)

                if (
                    not isinstance(new_epoch, int)
                    or isinstance(new_epoch, bool)
                    or new_epoch <= self._fenced_up_to_epoch
                ):
                    await self.send_error(
                        code="invalid_epoch_transition",
                        stage=reason,
                        message=(
                            f"Session.{reason}() returned non-advancing epoch {new_epoch!r} "
                            f"(previous fenced epoch: {self._fenced_up_to_epoch})."
                        ),
                        recoverable=True,
                    )
                    await self._stop_session_for_error()
                    return

                # Atomically emit JSON epoch transition BEFORE unblocking binary tick sender.
                async with self._ws_send_lock:
                    with self._state_lock:
                        if self._closing:
                            return
                        self._active_epoch = new_epoch
                        if decrement_pending:
                            self._pending_transitions = max(0, self._pending_transitions - 1)
                            decrement_pending = False
                        more_queued = self._pending_transitions > 0

                        kept: deque[tuple[TickPacket, int]] = deque()
                        while self._outbound:
                            item = self._outbound.popleft()
                            if not more_queued and item[0].epoch == new_epoch:
                                kept.append(item)
                            else:
                                purged += 1
                        self._outbound = kept
                        self._in_flight_pts.clear()
                        self._sent_pts_in_epoch.clear()
                        self._last_acked_pts = None

                    self.telemetry.record_epoch_transition(
                        new_epoch=new_epoch,
                        reason=reason,
                        purged_ticks=purged,
                        text_chars=len(text) if text is not None else None,
                        service_ns=service_ns,
                    )

                    await self._send_json_locked(
                        {
                            "type": "epoch",
                            "epoch": new_epoch,
                            "reason": reason,
                            "client_seq": client_seq,
                            "purged_ticks": purged,
                            "server_monotonic_ns": time.monotonic_ns(),
                        }
                    )

                    with self._state_lock:
                        if self._pending_transitions == 0:
                            self._pending_fence = False
                        self._capacity_cond.notify_all()
                    if self._pending_transitions == 0:
                        self._outbound_ready.set()
        finally:
            if decrement_pending:
                with self._state_lock:
                    self._pending_transitions = max(0, self._pending_transitions - 1)
                    if self._pending_transitions == 0 and self._state == "running" and not self._closing:
                        self._pending_fence = False
                        self._capacity_cond.notify_all()
                        self._outbound_ready.set()

    async def handle_ack(self, message: dict[str, Any]) -> None:
        epoch = message["epoch"]
        pts = message["pts"]
        client_metrics = {
            k: message[k]
            for k in (
                "queued_audio_samples",
                "queued_video_frames",
                "played_sample",
                "underruns",
                "av_skew_ms",
                "decode_ms",
                "clock_drift_ppm",
            )
            if k in message
        }

        session_to_ack: SessionProtocol | None = None
        with self._state_lock:
            if self._closing or self._state != "running" or self._session is None:
                return
            if self._pending_fence or epoch != self._active_epoch:
                self.telemetry.record_ack(epoch=epoch, pts=pts, accepted=False, reason="stale_epoch")
                return
            if pts not in self._sent_pts_in_epoch:
                self.telemetry.record_ack(epoch=epoch, pts=pts, accepted=False, reason="unknown_pts")
                return
            if self._last_acked_pts is not None and pts <= self._last_acked_pts:
                return

            self._last_acked_pts = pts
            self._in_flight_pts = {p for p in self._in_flight_pts if p > pts}
            session_to_ack = self._session
            self._capacity_cond.notify_all()

        self.telemetry.record_ack(
            epoch=epoch,
            pts=pts,
            accepted=True,
            client_metrics=client_metrics,
        )

        if session_to_ack is not None:
            self._last_ack_future = self._loop.run_in_executor(
                self._ack_executor,
                self._run_session_ack,
                session_to_ack,
                epoch,
                pts,
            )

    def _run_session_ack(self, session: SessionProtocol, epoch: int, pts: int) -> None:
        with self._state_lock:
            if self._closing or self._session is not session:
                return
        try:
            session.ack(epoch=epoch, pts=pts)
        except Exception as exc:
            err_msg = f"Session.ack failed: {type(exc).__name__}: {exc}"
            self._loop.call_soon_threadsafe(
                lambda msg=err_msg: self._loop.create_task(self._handle_worker_error("ack", msg))
            )

    async def handle_client_event(self, message: dict[str, Any]) -> None:
        self.telemetry.record_client_event(message)

    async def handle_ping(self, client_mono_ms: float) -> None:
        await self.send_json(
            {
                "type": "pong",
                "client_mono_ms": client_mono_ms,
                "server_monotonic_ns": time.monotonic_ns(),
            }
        )

    def _pull_worker(self) -> None:
        """Dedicated synchronous worker polling Session.pull() with bounded backpressure."""
        while not self._stop_pull.is_set():
            with self._capacity_cond:
                while not self._stop_pull.is_set() and not self._closing:
                    outstanding = len(self._in_flight_pts) + len(self._outbound)
                    if outstanding < self._config.max_unacked_ticks:
                        break
                    self._capacity_cond.wait(timeout=0.02)
                if self._stop_pull.is_set() or self._closing or self._session is None:
                    break
                session = self._session

            try:
                raw_tick = session.pull(timeout=self._config.pull_timeout_s)
            except Exception as exc:
                if self._stop_pull.is_set():
                    break
                err_msg = f"Session.pull failed: {type(exc).__name__}: {exc}"
                self._loop.call_soon_threadsafe(
                    lambda msg=err_msg: self._loop.create_task(self._handle_worker_error("pull", msg))
                )
                break

            if raw_tick is None:
                self.telemetry.record_pull_empty()
                continue

            pulled_ns = time.monotonic_ns()
            try:
                packet = validate_tick_dict(raw_tick)
            except ProtocolError as exc:
                err_msg = f"Invalid tick payload from Session.pull: {exc}"
                self._loop.call_soon_threadsafe(
                    lambda msg=err_msg: self._loop.create_task(self._handle_worker_error("pull", msg))
                )
                break

            self.telemetry.record_tick_pulled()

            fenced = False
            with self._state_lock:
                if self._closing or self._stop_pull.is_set():
                    break
                if packet.epoch <= self._fenced_up_to_epoch:
                    fenced = True
                elif not self._pending_fence and packet.epoch != self._active_epoch:
                    fenced = True
                else:
                    self._outbound.append((packet, pulled_ns))

            if fenced:
                self.telemetry.record_fenced_stale_tick(
                    tick_epoch=packet.epoch,
                    pts=packet.pts,
                    stage="pull_worker",
                )
                continue

            self._loop.call_soon_threadsafe(self._outbound_ready.set)

    async def _sender_loop(self) -> None:
        """Asyncio coroutine transmitting validated binary tick frames in strict epoch order."""
        try:
            while True:
                await self._outbound_ready.wait()
                self._outbound_ready.clear()

                while True:
                    async with self._ws_send_lock:
                        with self._state_lock:
                            if self._closing:
                                return
                            if self._pending_fence or not self._outbound:
                                break
                            packet, pulled_ns = self._outbound.popleft()
                            if packet.epoch != self._active_epoch or packet.epoch <= self._fenced_up_to_epoch:
                                self._capacity_cond.notify_all()
                                stale_pkt = packet
                                packet = None
                            else:
                                stale_pkt = None
                                self._server_seq += 1
                                seq = self._server_seq

                        if stale_pkt is not None:
                            self.telemetry.record_fenced_stale_tick(
                                tick_epoch=stale_pkt.epoch,
                                pts=stale_pkt.pts,
                                stage="sender_loop",
                            )
                            continue

                        assert packet is not None
                        frame_bytes = encode_tick_frame(packet, server_seq=seq)
                        if self._ws.closed:
                            return
                        await asyncio.wait_for(
                            self._ws.send_bytes(frame_bytes),
                            timeout=self._config.ws_send_timeout_s,
                        )
                        sent_ns = time.monotonic_ns()
                        with self._state_lock:
                            if not self._pending_fence and packet.epoch == self._active_epoch:
                                self._in_flight_pts.add(packet.pts)
                                self._sent_pts_in_epoch.add(packet.pts)
                                in_flight_after = len(self._in_flight_pts)
                            else:
                                in_flight_after = len(self._in_flight_pts)

                        self.telemetry.record_tick_sent(
                            epoch=packet.epoch,
                            pts=packet.pts,
                            valid_samples=packet.valid_samples,
                            listening=packet.listening,
                            jpeg_bytes=packet.jpeg,
                            pulled_monotonic_ns=pulled_ns,
                            sent_monotonic_ns=sent_ns,
                            in_flight_after=in_flight_after,
                        )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self._closing:
                LOGGER.warning("WebSocket sender stopped: %s: %s", type(exc).__name__, exc)
                await self._stop_session_for_error()

    async def _telemetry_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self._config.telemetry_interval_s)
                if self._ws.closed:
                    return
                with self._state_lock:
                    if self._closing or self._state != "running":
                        return
                await self.send_json(
                    {
                        "type": "telemetry",
                        "server_monotonic_ns": time.monotonic_ns(),
                        "metrics": self.status_snapshot(),
                    }
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    async def _handle_worker_error(self, stage: str, message: str) -> None:
        if self._closing:
            return
        await self.send_error(code="provider_error", stage=stage, message=message, recoverable=True)
        await self._stop_session_for_error()

    async def _stop_session_for_error(self) -> None:
        await self._shutdown_session(target_state="error", reason="provider_error")

    async def handle_end(self) -> None:
        async with self._control_lock:
            await self._shutdown_session(target_state="idle", reason="user_end")
            if not self._closing:
                await self.send_json(
                    {
                        "type": "ended",
                        "session_id": self.session_id,
                        "server_monotonic_ns": time.monotonic_ns(),
                    }
                )

    async def _shutdown_session(self, *, target_state: str, reason: str) -> None:
        with self._capacity_cond:
            self._stop_pull.set()
            self._pending_fence = True
            self._outbound.clear()
            self._in_flight_pts.clear()
            self._sent_pts_in_epoch.clear()
            self._last_acked_pts = None
            self._capacity_cond.notify_all()
        self._outbound_ready.set()

        for task in (self._sender_task, self._telemetry_task):
            if task is not None and not task.done():
                task.cancel()
        for task in (self._sender_task, self._telemetry_task):
            if task is not None:
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        self._sender_task = None
        self._telemetry_task = None

        if self._pull_thread is not None:
            pull_thread = self._pull_thread
            self._pull_thread = None
            await self._loop.run_in_executor(None, pull_thread.join, 5.0)

        ack_fut = self._last_ack_future
        self._last_ack_future = None
        if ack_fut is not None and not ack_fut.done():
            try:
                await ack_fut
            except Exception:
                pass

        with self._state_lock:
            session = self._session
            self._session = None

        if session is not None:
            try:
                await self._loop.run_in_executor(self._control_executor, session.close)
            except Exception as exc:
                LOGGER.warning("Session.close() raised during %s: %s: %s", reason, type(exc).__name__, exc)
            self.telemetry.record_session_closed(reason=reason)

        with self._state_lock:
            if not self._closing:
                self._state = target_state

    async def close(self, *, reason: str = "disconnect") -> None:
        with self._capacity_cond:
            if self._closed_once:
                return
            self._closed_once = True
            self._closing = True
            self._start_aborted = True
            self._state = "closing"
            self._stop_pull.set()
            self._pending_fence = True
            self._outbound.clear()
            self._in_flight_pts.clear()
            self._sent_pts_in_epoch.clear()
            self._capacity_cond.notify_all()
        self._outbound_ready.set()

        # Wait for an in-flight start() future so a newly created session is never leaked.
        start_fut = self._start_future
        if start_fut is not None:
            try:
                started_session = await start_fut
                with self._state_lock:
                    if self._session is None and started_session is not None:
                        self._session = started_session
            except Exception:
                pass

        pending_ctrl = list(self._control_tasks)
        for task in pending_ctrl:
            if not task.done():
                task.cancel()
        if pending_ctrl:
            await asyncio.gather(*pending_ctrl, return_exceptions=True)

        await self._shutdown_session(target_state="closed", reason=reason)
        self._control_executor.shutdown(wait=True, cancel_futures=True)
        self._ack_executor.shutdown(wait=True, cancel_futures=True)
        self.telemetry.close()
        with self._state_lock:
            self._state = "closed"


class LiveBrowserServer:
    """Loopback-only single-client local HTTP + binary WebSocket server for V3."""

    def __init__(
        self,
        config: LiveBrowserConfig | None = None,
        *,
        session_factory: SessionFactory | None = None,
    ) -> None:
        self.config = config or LiveBrowserConfig()
        self._session_factory: SessionFactory = session_factory or create_real_session

        self._app: Any = None
        self._runner: Any = None
        self._site: Any = None
        self._bound_port: int | None = None

        self._client_lock = asyncio.Lock()
        self._active_ws: Any = None
        self._active_bridge: _ActiveSessionBridge | None = None
        self._client_busy: bool = False

    @property
    def bound_port(self) -> int:
        if self._bound_port is None:
            raise RuntimeError("Server is not started.")
        return self._bound_port

    @property
    def base_url(self) -> str:
        host = f"[{self.config.host}]" if ":" in self.config.host else self.config.host
        return f"http://{host}:{self.bound_port}"

    def _security_headers(self) -> dict[str, str]:
        port = self._bound_port if self._bound_port is not None else self.config.port
        connect_ports = f"ws://127.0.0.1:{port} ws://localhost:{port} ws://[::1]:{port}"
        csp = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self'; "
            f"connect-src 'self' {connect_ports}; "
            "img-src 'self' blob: data:; "
            "media-src 'self'; "
            "font-src 'self'; "
            "worker-src 'self'; "
            "object-src 'none'; "
            "frame-ancestors 'none'; "
            "base-uri 'none'"
        )
        return {
            "Content-Security-Policy": csp,
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store",
        }

    def build_app(self) -> Any:
        web, _ = _require_aiohttp()

        @web.middleware
        async def security_headers_middleware(request: Any, handler: Any) -> Any:
            response = await handler(request)
            if not isinstance(response, web.WebSocketResponse):
                for key, val in self._security_headers().items():
                    response.headers.setdefault(key, val)
            return response

        app = web.Application(middlewares=[security_headers_middleware])
        app.router.add_get("/", self._handle_index)
        app.router.add_get("/health", self._handle_health)
        app.router.add_get("/api/status", self._handle_status)
        app.router.add_get("/static/{filename}", self._handle_static)
        app.router.add_get("/ws", self._handle_ws)
        self._app = app
        return app

    async def start(self) -> None:
        web, _ = _require_aiohttp()
        app = self.build_app()
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, host=self.config.host, port=self.config.port)
        await self._site.start()
        sockets = self._site._server.sockets if self._site._server else ()
        if not sockets:
            raise RuntimeError("Failed to determine bound loopback TCP port.")
        self._bound_port = int(sockets[0].getsockname()[1])

    async def stop(self) -> None:
        ws = self._active_ws
        bridge = self._active_bridge
        if ws is not None and not ws.closed:
            try:
                await ws.close(code=1001, message=b"server shutdown")
            except Exception:
                pass
        if bridge is not None:
            await bridge.close(reason="server_shutdown")
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        self._site = None
        self._bound_port = None

    async def _handle_index(self, request: Any) -> Any:
        web, _ = _require_aiohttp()
        index_path = STATIC_DIR / "index.html"
        return web.Response(
            text=index_path.read_text(encoding="utf-8"),
            content_type="text/html",
            charset="utf-8",
        )

    async def _handle_static(self, request: Any) -> Any:
        web, _ = _require_aiohttp()
        allowed: dict[str, tuple[str, str]] = {
            "styles.css": ("styles.css", "text/css"),
            "app.js": ("app.js", "application/javascript"),
            "playout_core.js": ("playout_core.js", "application/javascript"),
            "worklet_processor.js": ("worklet_processor.js", "application/javascript"),
        }
        name = request.match_info.get("filename", "")
        if name not in allowed:
            raise web.HTTPNotFound(text="Not found")
        rel_name, content_type = allowed[name]
        asset_path = STATIC_DIR / rel_name
        return web.Response(
            text=asset_path.read_text(encoding="utf-8"),
            content_type=content_type,
            charset="utf-8",
        )

    async def _handle_health(self, request: Any) -> Any:
        web, _ = _require_aiohttp()
        return web.json_response(
            {
                "ok": True,
                "loopback_only": True,
                "busy": self._client_busy,
                "server_monotonic_ns": time.monotonic_ns(),
            }
        )

    async def _handle_status(self, request: Any) -> Any:
        web, _ = _require_aiohttp()
        bridge = self._active_bridge
        return web.json_response(
            {
                "ok": True,
                "busy": self._client_busy,
                "session": bridge.status_snapshot() if bridge is not None else None,
                "server_monotonic_ns": time.monotonic_ns(),
            }
        )

    async def _handle_ws(self, request: Any) -> Any:
        web, WSMsgType = _require_aiohttp()
        origin = request.headers.get("Origin")
        request_host = request.host
        bound_port = self._bound_port if self._bound_port is not None else self.config.port

        # Enforce same-origin loopback check BEFORE disclosing client busy state.
        if not is_allowed_origin(origin, request_host=request_host, bound_port=bound_port):
            return web.json_response(
                {
                    "code": "forbidden_origin",
                    "message": "WebSocket Origin must exactly match this loopback server.",
                },
                status=403,
            )

        async with self._client_lock:
            if self._client_busy:
                return web.json_response(
                    {
                        "code": "client_busy",
                        "message": "Another browser client is already connected.",
                    },
                    status=409,
                )
            self._client_busy = True

        ws = web.WebSocketResponse(
            max_msg_size=64 * 1024,
            heartbeat=20.0,
        )
        bridge: _ActiveSessionBridge | None = None
        try:
            await ws.prepare(request)
            loop = asyncio.get_running_loop()
            bridge = _ActiveSessionBridge(
                ws=ws,
                loop=loop,
                session_factory=self._session_factory,
                config=self.config,
            )
            self._active_ws = ws
            self._active_bridge = bridge

            await bridge.send_json(
                {
                    "type": "ready",
                    "session_id": bridge.session_id,
                    "sample_rate": SAMPLE_RATE_HZ,
                    "samples_per_tick": SAMPLES_PER_TICK,
                    "fps": VIDEO_FPS,
                    "max_unacked_ticks": self.config.max_unacked_ticks,
                    "server_monotonic_ns": time.monotonic_ns(),
                }
            )

            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        parsed = json.loads(msg.data)
                        validated = validate_client_message(parsed)
                    except (json.JSONDecodeError, ProtocolError) as exc:
                        await bridge.send_error(
                            code="invalid_message",
                            stage="control",
                            message=str(exc),
                            recoverable=True,
                        )
                        continue

                    mtype = validated["type"]
                    if mtype == "start":
                        bridge.dispatch_control(bridge.handle_start())
                    elif mtype == "end":
                        bridge.request_abort_start()
                        bridge.dispatch_control(bridge.handle_end())
                    elif mtype == "speak":
                        prefenced = bridge.request_immediate_fence()
                        bridge.dispatch_control(
                            bridge.handle_speak(
                                text=validated["text"],
                                client_seq=validated["client_seq"],
                                prefenced=prefenced,
                            )
                        )
                    elif mtype == "interrupt":
                        prefenced = bridge.request_immediate_fence()
                        bridge.dispatch_control(
                            bridge.handle_interrupt(
                                client_seq=validated["client_seq"],
                                prefenced=prefenced,
                            )
                        )
                    elif mtype == "ack":
                        await bridge.handle_ack(validated)
                    elif mtype == "client_event":
                        await bridge.handle_client_event(validated)
                    elif mtype == "ping":
                        await bridge.handle_ping(validated["client_mono_ms"])
                elif msg.type == WSMsgType.BINARY:
                    await bridge.send_error(
                        code="unexpected_binary",
                        stage="control",
                        message="Client-to-server binary WebSocket frames are not accepted.",
                        recoverable=True,
                    )
                elif msg.type == WSMsgType.ERROR:
                    LOGGER.warning("WebSocket error: %s", ws.exception())
                    break
        finally:
            if bridge is not None:
                await bridge.close(reason="ws_disconnect")
            async with self._client_lock:
                self._active_ws = None
                self._active_bridge = None
                self._client_busy = False

        return ws


def create_app(
    config: LiveBrowserConfig | None = None,
    *,
    session_factory: SessionFactory | None = None,
) -> tuple[LiveBrowserServer, Any]:
    """Build a LiveBrowserServer and its aiohttp.web.Application."""
    server = LiveBrowserServer(config=config, session_factory=session_factory)
    return server, server.build_app()
