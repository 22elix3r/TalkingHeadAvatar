"""Threaded real-time live session coordinator for V3 (v3.live_session).

Owns injected voice, motion, and renderer providers and their lifecycles:
- Single scheduler thread owns motion + renderer exclusively (no concurrent access).
- Single voice worker thread enforces one active utterance at a time.
- Exact 48 kHz / 30 Hz (1,600 samples/tick) integer sample clock with drift-free pacing.
- Continuous paced listening ticks before, between, and after utterances.
- Sample-exact TTS byte buffering with partial-tail zero right-padding and EOF accounting.
- Transport backpressure capping unacknowledged lead (default 6 ticks) and sample queues.
- Ack-based bounded motion snapshot history with rewind + motion.interrupt() on cancel/speak.
- Non-blocking epoch-fenced cancellation, stale output rejection, error surfacing,
  bounded shutdown, and privacy-safe telemetry / R0-compatible JSONL tracing.
"""

from __future__ import annotations

from collections import OrderedDict, deque
import copy
import logging
import math
import threading
import time
from typing import Any

from v3.live_session.clock import (
    BoundedLatencyTracker,
    CAPTURE_SAMPLE_RATE_HZ,
    ClockMapping,
    ClockMappingEstimator,
    EpochPacer,
    pts_for_tick,
    sample_offset_ns,
)
from v3.live_session.contracts import (
    BYTES_PER_SAMPLE,
    BYTES_PER_TICK,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_TICK,
    SILENCE_TICK_PCM,
    MotionProvider,
    MotionProviderError,
    RendererProvider,
    RendererProviderError,
    RevisionMismatchError,
    SessionClosedError,
    SessionConfig,
    SessionError,
    SessionPacket,
    SessionStateError,
    VoiceProvider,
    VoiceProviderError,
    validate_providers,
)
from v3.live_session.telemetry import (
    ErrorRecord,
    SessionTelemetry,
    SessionTraceRecorder,
    UnderrunRecord,
)

LOGGER = logging.getLogger("v3.live_session")

_NS_PER_SECOND: int = 1_000_000_000


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _safe_copy_snapshot(snapshot: Any) -> Any:
    """Return an isolated copy of a motion snapshot when deepcopy is supported."""
    if snapshot is None:
        return None
    try:
        return copy.deepcopy(snapshot)
    except Exception:
        return snapshot


class Session:
    """Thread-safe synchronous coordinator for one live V3 avatar session.

    Signature matches docs/v3/LIVE_SLICE.md:
        Session(*, voice, motion, renderer)
    Optional runtime tuning and tracing are passed via `config=SessionConfig(...)`.
    """

    def __init__(
        self,
        *,
        voice: VoiceProvider,
        motion: MotionProvider,
        renderer: RendererProvider,
        config: SessionConfig | None = None,
    ) -> None:
        validate_providers(voice=voice, motion=motion, renderer=renderer)
        if config is not None and not isinstance(config, SessionConfig):
            raise TypeError(f"config must be SessionConfig or None, got {type(config).__name__}")

        self._voice: VoiceProvider = voice
        self._motion: MotionProvider = motion
        self._renderer: RendererProvider = renderer
        self._config: SessionConfig = config or SessionConfig()

        # Lock hierarchy (strict acyclic order):
        #   _lifecycle_lock -> _state_lock (leaf) | _voice_cancel_lock (leaf)
        self._lifecycle_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._voice_cancel_lock = threading.Lock()

        self._sched_cond = threading.Condition(self._state_lock)
        self._voice_cond = threading.Condition(self._state_lock)
        self._pull_cond = threading.Condition(self._state_lock)
        self._pcm_cond = threading.Condition(self._state_lock)

        self._state: str = "created"  # created | running | faulted | closed
        self._closing: bool = False
        self._voice_started: bool = False
        self._renderer_started: bool = False

        # Epoch, turn, and continuous session sample/frame ledgers.
        self._epoch: int = 0
        self._turn_index: int = 0
        self._active_turn: str = "idle"
        self._epoch_mode: str = "listening"  # listening | speaking
        self._session_sample_cursor: int = 0
        self._session_frame_id: int = 0

        # Per-epoch tick accounting and output packet queue.
        self._produced_ticks_in_epoch: int = 0
        self._pulled_ticks_in_epoch: int = 0
        self._acked_ticks_in_epoch: int = 0
        self._last_acked_epoch: int | None = None
        self._last_acked_pts: int | None = None
        self._last_acked_pts_in_epoch: int | None = None
        self._max_output_queue_ticks: int = self._config.effective_output_queue_ticks
        self._output_queue: deque[SessionPacket] = deque()

        # Bounded motion snapshots keyed by (epoch, pts) and pending rewind directive.
        self._epoch_snapshots: OrderedDict[tuple[int, int], Any] = OrderedDict()
        self._last_acked_snapshot: Any = None
        self._pending_rewind_epoch: int | None = None
        self._pending_rewind_snapshot: Any = None

        # Per-epoch TTS byte buffer and utterance state.
        self._pcm_buf = bytearray()
        self._max_pcm_bytes: int = self._config.max_pcm_queue_samples * BYTES_PER_SAMPLE
        self._epoch_speech_started: bool = False
        self._epoch_eof_received: bool = False
        self._epoch_speech_finished: bool = True

        # Single voice worker request/running state (enforces strictly one active utterance).
        self._desired_voice_epoch: int | None = None
        self._desired_voice_text: str | None = None
        self._running_voice_epoch: int | None = None
        self._last_voice_cancel_ns: int = 0

        # Error state: fatal stops scheduler; voice error is epoch-scoped and recoverable via new epoch.
        self._fatal_error: SessionError | None = None
        self._epoch_voice_error: VoiceProviderError | None = None
        self._errors_count: int = 0
        self._last_error_record: ErrorRecord | None = None
        self._last_underrun_record: UnderrunRecord | None = None

        # Pacer (with browser AudioWorklet drift servo) and separate capture ClockMapping.
        self._pacer = EpochPacer(
            tick_period_s=self._config.tick_period_s,
            max_catchup_ticks=self._config.max_catchup_ticks,
            enable_drift_servo=self._config.enable_drift_servo,
            target_lead_samples=self._config.drift_servo_target_lead_samples,
            max_drift_ppm=self._config.drift_servo_max_ppm,
        )
        self._capture_clock_estimator = ClockMappingEstimator(
            source_clock_id="capture-mic-16k",
            target_clock_id="host-monotonic",
        )
        self._motion_latency = BoundedLatencyTracker()
        self._render_latency = BoundedLatencyTracker()
        self._tick_service_latency = BoundedLatencyTracker()

        self._max_unacked_ticks_observed: int = 0
        self._max_pcm_buffer_samples_observed: int = 0
        self._ticks_emitted: int = 0
        self._listening_ticks_emitted: int = 0
        self._speech_ticks_emitted: int = 0
        self._speech_bytes_received: int = 0
        self._speech_samples_emitted: int = 0
        self._padding_samples_emitted: int = 0
        self._purged_speech_samples: int = 0
        self._invalidated_output_packets: int = 0
        self._eof_count: int = 0
        self._speak_count: int = 0
        self._interrupt_count: int = 0
        self._rewind_count: int = 0
        self._underrun_count: int = 0
        self._underrun_samples: int = 0
        self._stale_chunks_dropped: int = 0
        self._stale_acks_ignored: int = 0
        self._stale_frames_discarded: int = 0
        self._ack_backpressure_wait_count: int = 0
        self._ack_backpressure_wait_ns: int = 0
        self._pcm_backpressure_wait_count: int = 0
        self._pcm_backpressure_wait_ns: int = 0
        self._pacing_late_ticks: int = 0
        self._max_pacing_lateness_ns: int = 0
        self._shutdown_duration_ns: int | None = None
        self._shutdown_timed_out: bool = False

        # Trace recorder (written under _state_lock; observer callbacks dispatched outside lock).
        self._trace = SessionTraceRecorder(
            run_id=self._config.run_id,
            session_id=self._config.session_id,
            clock_id=self._config.clock_id,
            trace_kind=self._config.trace_kind,
            trace_path=self._config.trace_path,
            on_event=None,
        )
        self._on_event = self._config.on_event

        # Worker threads (created on start()).
        self._voice_thread: threading.Thread | None = None
        self._scheduler_thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Context manager and read-only status properties
    # ------------------------------------------------------------------

    def __enter__(self) -> Session:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def state(self) -> str:
        with self._state_lock:
            return self._state

    @property
    def active_epoch(self) -> int:
        with self._state_lock:
            return self._epoch

    @property
    def last_error(self) -> ErrorRecord | None:
        with self._state_lock:
            return self._last_error_record

    @property
    def playout_clock_mapping(self) -> ClockMapping:
        with self._state_lock:
            return self._pacer.playout_clock_mapping

    @property
    def capture_clock_mapping(self) -> ClockMapping:
        with self._state_lock:
            return self._capture_clock_estimator.mapping

    def update_capture_clock(
        self,
        *,
        capture_sample: int,
        capture_rate_hz: int = CAPTURE_SAMPLE_RATE_HZ,
        host_monotonic_ns: int | None = None,
    ) -> ClockMapping:
        """Update the separate caller-mic capture ClockMapping independently of playout."""
        if not _is_exact_int(capture_sample) or capture_sample < 0:
            raise ValueError(f"capture_sample must be a non-negative int, got {capture_sample!r}")
        if not _is_exact_int(capture_rate_hz) or capture_rate_hz <= 0:
            raise ValueError(f"capture_rate_hz must be a positive int, got {capture_rate_hz!r}")
        t_ns = time.monotonic_ns() if host_monotonic_ns is None else int(host_monotonic_ns)
        src_ns = sample_offset_ns(capture_sample, capture_rate_hz)
        with self._state_lock:
            return self._capture_clock_estimator.update(source_ns=src_ns, target_ns=t_ns)

    # ------------------------------------------------------------------
    # Public lifecycle and control methods (docs/v3/LIVE_SLICE.md)
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Warm providers and start the voice worker and paced scheduler threads."""
        events_to_notify: list[dict[str, Any]] = []
        with self._lifecycle_lock:
            with self._state_lock:
                if self._state == "closed":
                    raise SessionClosedError("Cannot start a closed session")
                if self._state == "running":
                    return
                if self._state == "faulted":
                    raise self._fatal_error or SessionStateError("Session is in a faulted state")

            voice_started = False
            renderer_started = False
            try:
                self._voice.start()
                voice_started = True
                self._renderer.start()
                renderer_started = True
                initial_snapshot = self._motion.snapshot()
            except Exception as exc:
                if renderer_started:
                    self._safe_close_provider("renderer", self._renderer.close)
                if voice_started:
                    self._safe_close_provider("voice", self._voice.close)
                if not voice_started:
                    raise VoiceProviderError(f"voice.start() failed: {exc}") from exc
                if not renderer_started:
                    raise RendererProviderError(f"renderer.start() failed: {exc}") from exc
                raise MotionProviderError(f"Initial motion.snapshot() failed: {exc}") from exc

            with self._state_lock:
                self._voice_started = True
                self._renderer_started = True
                self._last_acked_snapshot = _safe_copy_snapshot(initial_snapshot)
                self._pacer.reset()
                self._state = "running"
                self._closing = False
                events_to_notify.append(
                    self._emit_trace_locked(
                        event="session.start",
                        turn=self._active_turn,
                        epoch=self._epoch,
                        outcome="ok",
                        metadata={
                            "max_unacked_ticks": self._config.max_unacked_ticks,
                            "max_pcm_queue_samples": self._config.max_pcm_queue_samples,
                            "startup_lead_samples": self._config.startup_lead_samples,
                        },
                    )
                )

                self._voice_thread = threading.Thread(
                    target=self._voice_loop,
                    name=f"v3-live-voice-{self._config.session_id}",
                    daemon=True,
                )
                self._scheduler_thread = threading.Thread(
                    target=self._scheduler_loop,
                    name=f"v3-live-sched-{self._config.session_id}",
                    daemon=True,
                )
                self._voice_thread.start()
                self._scheduler_thread.start()

        self._dispatch_events(events_to_notify)

    def speak(self, *, text: str) -> int:
        """Start a new speaking epoch, invalidating queued output and cancelling old work."""
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        return self._transition_epoch(mode="speaking", text=text)

    def interrupt(self) -> int:
        """Interrupt active speech/queues, rewind motion to last acked state, and listen."""
        return self._transition_epoch(mode="listening", text=None)

    def ack(
        self,
        *,
        epoch: int,
        pts: int,
        played_sample: int | None = None,
        queued_samples: int | None = None,
        clock_drift_ppm: float | None = None,
        ack_monotonic_ns: int | None = None,
    ) -> None:
        """Record presentation acknowledgment for the tick starting at `pts` in `epoch`.

        When browser AudioWorklet `played_sample` / `queued_samples` feedback is supplied
        (or inferred from `pts + SAMPLES_PER_TICK`), updates the playout drift servo so host
        production locks to the audio DAC crystal while keeping exact 1,600 samples/tick.
        """
        if not _is_exact_int(epoch) or epoch < 0:
            raise ValueError(f"epoch must be a non-negative int, got {epoch!r}")
        if not _is_exact_int(pts) or pts < 0:
            raise ValueError(f"pts must be a non-negative int, got {pts!r}")
        if pts % SAMPLES_PER_TICK != 0:
            raise ValueError(
                f"ack pts must be a multiple of {SAMPLES_PER_TICK}, got {pts}"
            )
        if played_sample is not None and (not _is_exact_int(played_sample) or played_sample < 0):
            raise ValueError(f"played_sample must be a non-negative int, got {played_sample!r}")
        if queued_samples is not None and (not _is_exact_int(queued_samples) or queued_samples < 0):
            raise ValueError(f"queued_samples must be a non-negative int, got {queued_samples!r}")

        events_to_notify: list[dict[str, Any]] = []
        with self._state_lock:
            if self._state == "created":
                raise SessionStateError("Session has not been started")
            if self._state == "closed" or self._closing:
                return

            if epoch < self._epoch:
                self._stale_acks_ignored += 1
                events_to_notify.append(
                    self._emit_trace_locked(
                        event="playback.ack",
                        turn=self._active_turn,
                        epoch=epoch,
                        outcome="rejected_stale_epoch",
                        media_pts=pts,
                        metadata={"active_epoch": self._epoch},
                    )
                )
            elif epoch > self._epoch:
                self._stale_acks_ignored += 1
                events_to_notify.append(
                    self._emit_trace_locked(
                        event="playback.ack",
                        turn=self._active_turn,
                        epoch=epoch,
                        outcome="rejected_invalid_epoch",
                        media_pts=pts,
                        metadata={"active_epoch": self._epoch},
                    )
                )
            else:
                tick_index = pts // SAMPLES_PER_TICK
                if tick_index >= self._produced_ticks_in_epoch:
                    self._stale_acks_ignored += 1
                    events_to_notify.append(
                        self._emit_trace_locked(
                            event="playback.ack",
                            turn=self._active_turn,
                            epoch=epoch,
                            outcome="rejected_invalid_epoch",
                            media_pts=pts,
                            metadata={
                                "produced_ticks_in_epoch": self._produced_ticks_in_epoch,
                            },
                        )
                    )
                elif (
                    self._last_acked_pts_in_epoch is not None
                    and pts <= self._last_acked_pts_in_epoch
                ):
                    self._stale_acks_ignored += 1
                    events_to_notify.append(
                        self._emit_trace_locked(
                            event="playback.ack",
                            turn=self._active_turn,
                            epoch=epoch,
                            outcome="rejected_stale_epoch",
                            media_pts=pts,
                            metadata={
                                "last_acked_pts": self._last_acked_pts_in_epoch,
                            },
                        )
                    )
                else:
                    self._last_acked_epoch = epoch
                    self._last_acked_pts = pts
                    self._last_acked_pts_in_epoch = pts
                    self._acked_ticks_in_epoch = tick_index + 1

                    ack_now_ns = (
                        time.monotonic_ns()
                        if ack_monotonic_ns is None
                        else int(ack_monotonic_ns)
                    )
                    effective_played = (
                        pts + SAMPLES_PER_TICK
                        if played_sample is None
                        else int(played_sample)
                    )
                    produced_samples = self._produced_ticks_in_epoch * SAMPLES_PER_TICK
                    servo_rate_ppm = self._pacer.observe_playout_ack(
                        ack_monotonic_ns=ack_now_ns,
                        played_sample=effective_played,
                        produced_samples=produced_samples,
                        queued_samples=queued_samples,
                        reported_drift_ppm=clock_drift_ppm,
                    )

                    # Update rewind anchor to exact acknowledged snapshot and prune older entries.
                    snap = self._epoch_snapshots.get((epoch, pts))
                    if snap is not None:
                        self._last_acked_snapshot = snap
                    stale_keys = [
                        key
                        for key in self._epoch_snapshots
                        if key[0] < epoch or (key[0] == epoch and key[1] <= pts)
                    ]
                    for key in stale_keys:
                        self._epoch_snapshots.pop(key, None)

                    events_to_notify.append(
                        self._emit_trace_locked(
                            event="playback.ack",
                            turn=self._active_turn,
                            epoch=epoch,
                            outcome="ok",
                            monotonic_ns=ack_now_ns,
                            media_pts=pts,
                            presented_sample=effective_played,
                            metadata={
                                "unacked_ticks": max(
                                    0,
                                    self._produced_ticks_in_epoch - self._acked_ticks_in_epoch,
                                ),
                                "servo_rate_adjust_ppm": round(servo_rate_ppm, 3),
                                "playout_drift_ppm": self._pacer.playout_clock_mapping.drift_ppm,
                            },
                        )
                    )
                    self._sched_cond.notify_all()

        self._dispatch_events(events_to_notify)

    def pull(self, *, timeout: float) -> SessionPacket | None:
        """Pull the next paired tick dict for the active epoch, or None on timeout/close."""
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or not math.isfinite(float(timeout))
            or float(timeout) < 0.0
        ):
            raise ValueError(f"timeout must be a finite number >= 0, got {timeout!r}")

        timeout_s = float(timeout)
        deadline = time.monotonic() + timeout_s

        with self._state_lock:
            while True:
                if self._state == "created":
                    raise SessionStateError("Session has not been started")
                if self._fatal_error is not None:
                    raise self._fatal_error
                if self._epoch_voice_error is not None:
                    raise self._epoch_voice_error

                while self._output_queue:
                    pkt = self._output_queue.popleft()
                    if pkt["epoch"] != self._epoch:
                        self._invalidated_output_packets += 1
                        continue
                    self._pulled_ticks_in_epoch += 1
                    self._sched_cond.notify_all()
                    return pkt

                if self._closing or self._state == "closed":
                    return None

                if timeout_s == 0.0:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._pull_cond.wait(timeout=remaining)

    def close(self) -> None:
        """Stop worker threads and release providers within a bounded timeout (idempotent)."""
        events_to_notify: list[dict[str, Any]] = []
        with self._lifecycle_lock:
            with self._state_lock:
                if self._state == "closed":
                    return
                was_created_only = self._state == "created"
                if was_created_only:
                    self._state = "closed"
                    self._closing = True
                    self._trace.close()
                    return

                shutdown_start_ns = time.monotonic_ns()
                self._closing = True
                self._epoch += 1
                self._desired_voice_epoch = None
                self._desired_voice_text = None
                self._invalidated_output_packets += len(self._output_queue)
                self._output_queue.clear()
                self._purged_speech_samples += len(self._pcm_buf) // BYTES_PER_SAMPLE
                self._pcm_buf.clear()
                running_voice_epoch = self._running_voice_epoch
                voice_thread = self._voice_thread
                sched_thread = self._scheduler_thread
                self._sched_cond.notify_all()
                self._voice_cond.notify_all()
                self._pull_cond.notify_all()
                self._pcm_cond.notify_all()

            budget_s = float(self._config.shutdown_timeout_s)
            deadline = time.monotonic() + budget_s
            voice_closed = False

            if running_voice_epoch is not None:
                self._invoke_voice_cancel(running_voice_epoch, swallow_errors=True)

            # Join voice worker first, periodically retrying cancel if still stuck.
            if voice_thread is not None and voice_thread.is_alive():
                half_deadline = min(deadline, time.monotonic() + budget_s * 0.5)
                self._join_voice_until(voice_thread, half_deadline)

            # If voice worker is still stuck (e.g. provider ignored cancel), close voice to unblock it.
            if self._voice_started and voice_thread is not None and voice_thread.is_alive():
                self._safe_close_provider("voice", self._voice.close)
                voice_closed = True
                remaining = max(0.0, deadline - time.monotonic())
                if remaining > 0.0:
                    voice_thread.join(timeout=remaining)

            if self._voice_started and not voice_closed:
                self._safe_close_provider("voice", self._voice.close)

            # Join scheduler thread within the remaining bounded shutdown budget.
            if sched_thread is not None and sched_thread.is_alive():
                remaining = max(0.0, deadline - time.monotonic())
                if remaining > 0.0:
                    sched_thread.join(timeout=remaining)

            voice_alive = voice_thread is not None and voice_thread.is_alive()
            sched_alive = sched_thread is not None and sched_thread.is_alive()
            timed_out = voice_alive or sched_alive

            # Close renderer only when the scheduler thread is no longer executing render().
            if self._renderer_started and not sched_alive:
                self._safe_close_provider("renderer", self._renderer.close)
            elif self._renderer_started and sched_alive:
                LOGGER.warning(
                    "Session %s bounded shutdown timed out with scheduler still in render; "
                    "skipping concurrent renderer.close()",
                    self._config.session_id,
                )

            shutdown_duration_ns = max(0, time.monotonic_ns() - shutdown_start_ns)
            with self._state_lock:
                self._shutdown_duration_ns = shutdown_duration_ns
                self._shutdown_timed_out = timed_out
                self._state = "closed"
                self._voice_thread = None
                self._scheduler_thread = None
                self._pull_cond.notify_all()
                events_to_notify.append(
                    self._emit_trace_locked(
                        event="session.close",
                        turn=self._active_turn,
                        epoch=self._epoch,
                        outcome="error" if timed_out else "ok",
                        service_ns=shutdown_duration_ns,
                        metadata={
                            "shutdown_timed_out": timed_out,
                            "voice_thread_alive": voice_alive,
                            "scheduler_thread_alive": sched_alive,
                        },
                    )
                )
                self._trace.close()

        self._dispatch_events(events_to_notify)

    def telemetry(self) -> SessionTelemetry:
        """Return a thread-safe point-in-time telemetry snapshot."""
        with self._state_lock:
            unacked = max(0, self._produced_ticks_in_epoch - self._acked_ticks_in_epoch)
            return SessionTelemetry(
                state=self._state,
                active_epoch=self._epoch,
                active_turn=self._active_turn,
                next_pts=pts_for_tick(self._produced_ticks_in_epoch),
                session_sample_cursor=self._session_sample_cursor,
                last_acked_epoch=self._last_acked_epoch,
                last_acked_pts=self._last_acked_pts,
                unacked_ticks=unacked,
                max_unacked_ticks_observed=self._max_unacked_ticks_observed,
                output_queue_packets=len(self._output_queue),
                pcm_buffer_samples=len(self._pcm_buf) // BYTES_PER_SAMPLE,
                max_pcm_buffer_samples_observed=self._max_pcm_buffer_samples_observed,
                motion_snapshots_retained=len(self._epoch_snapshots),
                ticks_emitted=self._ticks_emitted,
                listening_ticks_emitted=self._listening_ticks_emitted,
                speech_ticks_emitted=self._speech_ticks_emitted,
                speech_samples_received=self._speech_bytes_received // BYTES_PER_SAMPLE,
                speech_samples_emitted=self._speech_samples_emitted,
                padding_samples_emitted=self._padding_samples_emitted,
                purged_speech_samples=self._purged_speech_samples,
                invalidated_output_packets=self._invalidated_output_packets,
                eof_count=self._eof_count,
                speak_count=self._speak_count,
                interrupt_count=self._interrupt_count,
                rewind_count=self._rewind_count,
                underrun_count=self._underrun_count,
                underrun_samples=self._underrun_samples,
                stale_chunks_dropped=self._stale_chunks_dropped,
                stale_acks_ignored=self._stale_acks_ignored,
                stale_frames_discarded=self._stale_frames_discarded,
                ack_backpressure_wait_count=self._ack_backpressure_wait_count,
                ack_backpressure_wait_ns=self._ack_backpressure_wait_ns,
                pcm_backpressure_wait_count=self._pcm_backpressure_wait_count,
                pcm_backpressure_wait_ns=self._pcm_backpressure_wait_ns,
                pacing_late_ticks=self._pacing_late_ticks,
                max_pacing_lateness_ns=self._max_pacing_lateness_ns,
                motion_latency_ns=self._motion_latency.snapshot(),
                render_latency_ns=self._render_latency.snapshot(),
                tick_service_latency_ns=self._tick_service_latency.snapshot(),
                errors_count=self._errors_count,
                last_error=self._last_error_record,
                last_underrun=self._last_underrun_record,
                shutdown_duration_ns=self._shutdown_duration_ns,
                shutdown_timed_out=self._shutdown_timed_out,
                playout_clock_drift_ppm=self._pacer.playout_clock_mapping.drift_ppm,
                capture_clock_drift_ppm=self._capture_clock_estimator.mapping.drift_ppm,
                max_irreversible_sender_samples=self._config.max_irreversible_sender_samples,
            )

    # ------------------------------------------------------------------
    # Internal epoch transition & voice cancellation helpers
    # ------------------------------------------------------------------

    def _transition_epoch(self, *, mode: str, text: str | None) -> int:
        events_to_notify: list[dict[str, Any]] = []
        with self._state_lock:
            if self._state == "created":
                raise SessionStateError("Session has not been started")
            if self._state == "closed" or self._closing:
                raise SessionClosedError("Session is closed")
            if self._fatal_error is not None:
                raise self._fatal_error

            old_epoch = self._epoch
            new_epoch = old_epoch + 1
            self._epoch = new_epoch
            self._turn_index += 1
            self._active_turn = (
                f"turn-{self._turn_index:04d}"
                if mode == "speaking"
                else f"listen-{self._turn_index:04d}"
            )
            self._epoch_mode = mode

            # Invalidate queued output packets and purge unpublished speech samples.
            invalidated = len(self._output_queue)
            self._invalidated_output_packets += invalidated
            self._output_queue.clear()

            purged_samples = len(self._pcm_buf) // BYTES_PER_SAMPLE
            self._purged_speech_samples += purged_samples
            self._pcm_buf.clear()

            # Reset epoch-local counters so the new epoch always starts at pts 0.
            self._produced_ticks_in_epoch = 0
            self._pulled_ticks_in_epoch = 0
            self._acked_ticks_in_epoch = 0
            self._last_acked_pts_in_epoch = None
            self._epoch_snapshots.clear()

            # Schedule motion rewind to the last acknowledged motion snapshot + interrupt().
            self._pending_rewind_epoch = new_epoch
            self._pending_rewind_snapshot = self._last_acked_snapshot

            # Clear prior epoch voice error; prepare utterance state for new epoch.
            self._epoch_voice_error = None
            if mode == "speaking":
                self._speak_count += 1
                self._epoch_speech_started = False
                self._epoch_eof_received = False
                self._epoch_speech_finished = False
                self._desired_voice_epoch = new_epoch
                self._desired_voice_text = text
                event_name = "turn.start"
                event_outcome = "ok"
            else:
                self._interrupt_count += 1
                self._epoch_speech_started = False
                self._epoch_eof_received = False
                self._epoch_speech_finished = True
                self._desired_voice_epoch = None
                self._desired_voice_text = None
                event_name = "cancel.commit"
                event_outcome = "cancelled"

            self._pacer.reset()
            running_voice_epoch = self._running_voice_epoch
            self._last_voice_cancel_ns = time.monotonic_ns()

            events_to_notify.append(
                self._emit_trace_locked(
                    event=event_name,
                    turn=self._active_turn,
                    epoch=new_epoch,
                    outcome=event_outcome,
                    metadata={
                        "previous_epoch": old_epoch,
                        "invalidated_packets": invalidated,
                        "purged_speech_samples": purged_samples,
                        "mode": mode,
                    },
                )
            )

            # Wake scheduler, voice worker, blocked PCM producer, and pull() waiters immediately.
            self._sched_cond.notify_all()
            self._voice_cond.notify_all()
            self._pcm_cond.notify_all()
            self._pull_cond.notify_all()

        self._dispatch_events(events_to_notify)

        # Cancel any running voice stream OUTSIDE _state_lock so epoch transition never blocks.
        if running_voice_epoch is not None and running_voice_epoch < new_epoch:
            self._invoke_voice_cancel(running_voice_epoch, swallow_errors=False)

        return new_epoch

    def _invoke_voice_cancel(self, epoch: int, *, swallow_errors: bool) -> None:
        with self._voice_cancel_lock:
            try:
                self._voice.cancel(epoch=epoch)
            except Exception as exc:
                err = VoiceProviderError(
                    f"voice.cancel(epoch={epoch}) failed: {exc}",
                    epoch=epoch,
                )
                err.__cause__ = exc
                events_to_notify: list[dict[str, Any]] = []
                with self._state_lock:
                    events_to_notify.append(
                        self._record_error_locked(err, stage="voice_cancel", epoch=epoch, pts=None)
                    )
                self._dispatch_events(events_to_notify)
                if not swallow_errors:
                    raise err from exc

    def _join_voice_until(self, thread: threading.Thread, deadline: float) -> None:
        retry_interval_s = float(self._config.cancel_retry_interval_s)
        while thread.is_alive():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return
            thread.join(timeout=min(remaining, retry_interval_s))
            if not thread.is_alive():
                return
            with self._state_lock:
                running_epoch = self._running_voice_epoch
            if running_epoch is not None:
                self._invoke_voice_cancel(running_epoch, swallow_errors=True)

    def _safe_close_provider(self, stage: str, close_fn: Any) -> None:
        try:
            close_fn()
        except Exception as exc:
            LOGGER.warning("Provider %s.close() raised %s: %s", stage, type(exc).__name__, exc)

    # ------------------------------------------------------------------
    # Dedicated Voice Worker Thread (enforces strictly one active utterance)
    # ------------------------------------------------------------------

    def _voice_loop(self) -> None:
        while True:
            with self._state_lock:
                while (
                    not self._closing
                    and self._fatal_error is None
                    and (
                        self._desired_voice_epoch is None
                        or self._desired_voice_epoch != self._epoch
                    )
                ):
                    self._voice_cond.wait()

                if self._closing or self._fatal_error is not None:
                    return

                epoch = self._desired_voice_epoch
                text = self._desired_voice_text
                self._desired_voice_epoch = None
                self._desired_voice_text = None
                if epoch is None or text is None or epoch != self._epoch:
                    continue

                self._running_voice_epoch = epoch

            try:
                self._run_one_utterance(epoch=epoch, text=text)
            finally:
                with self._state_lock:
                    if self._running_voice_epoch == epoch:
                        self._running_voice_epoch = None
                    self._sched_cond.notify_all()
                    self._voice_cond.notify_all()

    def _run_one_utterance(self, *, epoch: int, text: str) -> None:
        stream_iter: Any = None
        cancelled_or_stale = False
        try:
            stream_iter = self._voice.stream(text=text, epoch=epoch)
            # Check cancellation immediately after obtaining the iterator before pulling chunks.
            with self._state_lock:
                if self._closing or epoch != self._epoch or self._fatal_error is not None:
                    cancelled_or_stale = True
                    return

            for raw_chunk in stream_iter:
                if not isinstance(raw_chunk, (bytes, bytearray, memoryview)):
                    raise VoiceProviderError(
                        f"voice.stream yielded non-bytes type {type(raw_chunk).__name__}",
                        epoch=epoch,
                    )
                chunk = bytes(raw_chunk)
                if not chunk:
                    # Empty chunk is NOT EOF; check cancellation and keep reading.
                    with self._state_lock:
                        if self._closing or epoch != self._epoch or self._fatal_error is not None:
                            cancelled_or_stale = True
                            return
                    continue

                if not self._enqueue_pcm_chunk(epoch=epoch, chunk=chunk):
                    cancelled_or_stale = True
                    return

            # Normal iterator exhaustion: validate sample alignment and mark EOF.
            events_to_notify: list[dict[str, Any]] = []
            with self._state_lock:
                if self._closing or epoch != self._epoch or self._fatal_error is not None:
                    cancelled_or_stale = True
                    return
                if len(self._pcm_buf) % BYTES_PER_SAMPLE != 0:
                    raise VoiceProviderError(
                        "voice.stream ended with odd byte count (truncated 16-bit PCM sample)",
                        epoch=epoch,
                    )
                self._epoch_eof_received = True
                self._sched_cond.notify_all()
            self._dispatch_events(events_to_notify)

        except Exception as exc:
            events_to_notify = []
            with self._state_lock:
                is_stale = self._closing or epoch != self._epoch or self._fatal_error is not None
                if is_stale:
                    # Exceptions from already-cancelled/closing epochs do not fault the new epoch.
                    events_to_notify.append(
                        self._emit_trace_locked(
                            event="voice.cancel_exit",
                            turn=self._active_turn,
                            epoch=epoch,
                            outcome="cancelled",
                            metadata={"error_type": type(exc).__name__},
                        )
                    )
                else:
                    err = (
                        exc
                        if isinstance(exc, VoiceProviderError)
                        else VoiceProviderError(
                            f"voice.stream(epoch={epoch}) failed: {exc}",
                            epoch=epoch,
                        )
                    )
                    if err is not exc:
                        err.__cause__ = exc
                    self._epoch_voice_error = err
                    events_to_notify.append(
                        self._record_error_locked(err, stage="voice", epoch=epoch, pts=None)
                    )
                    self._pull_cond.notify_all()
                    self._sched_cond.notify_all()
            self._dispatch_events(events_to_notify)
        finally:
            close_iter = getattr(stream_iter, "close", None)
            if callable(close_iter):
                try:
                    close_iter()
                except Exception:
                    pass
            if cancelled_or_stale:
                LOGGER.debug("Voice worker exited stale/cancelled epoch %d", epoch)

    def _enqueue_pcm_chunk(self, *, epoch: int, chunk: bytes) -> bool:
        """Append chunk bytes into the bounded sample queue; returns False if epoch became stale."""
        offset = 0
        total_len = len(chunk)
        events_to_notify: list[dict[str, Any]] = []

        while offset < total_len:
            with self._state_lock:
                if self._closing or epoch != self._epoch or self._fatal_error is not None:
                    dropped_samples = (total_len - offset) // BYTES_PER_SAMPLE
                    self._stale_chunks_dropped += 1
                    events_to_notify.append(
                        self._emit_trace_locked(
                            event="tts.chunk",
                            turn=self._active_turn,
                            epoch=epoch,
                            outcome="rejected_stale_epoch",
                            first_sample=0,
                            end_sample=dropped_samples,
                            sample_rate=SAMPLE_RATE_HZ,
                            valid_samples=dropped_samples,
                            kind="cancellation",
                            metadata={"active_epoch": self._epoch},
                        )
                    )
                    self._dispatch_events(events_to_notify)
                    return False

                space_bytes = self._max_pcm_bytes - len(self._pcm_buf)
                if space_bytes <= 0:
                    wait_start_ns = time.monotonic_ns()
                    self._pcm_backpressure_wait_count += 1
                    while (
                        not self._closing
                        and epoch == self._epoch
                        and self._fatal_error is None
                        and len(self._pcm_buf) >= self._max_pcm_bytes
                    ):
                        self._pcm_cond.wait()
                    self._pcm_backpressure_wait_ns += max(0, time.monotonic_ns() - wait_start_ns)
                    continue

                take = min(space_bytes, total_len - offset)
                self._pcm_buf.extend(chunk[offset : offset + take])
                offset += take
                self._speech_bytes_received += take
                buffered_samples = len(self._pcm_buf) // BYTES_PER_SAMPLE
                if buffered_samples > self._max_pcm_buffer_samples_observed:
                    self._max_pcm_buffer_samples_observed = buffered_samples
                self._sched_cond.notify_all()

        self._dispatch_events(events_to_notify)
        return True

    # ------------------------------------------------------------------
    # Dedicated Scheduler Thread (exclusive owner of motion & renderer)
    # ------------------------------------------------------------------

    def _scheduler_loop(self) -> None:
        woke_from_backpressure = False
        while True:
            retry_voice_epoch: int | None = None
            pending_rewind: tuple[int, str, Any] | None = None
            tick_work: dict[str, Any] | None = None
            events_to_notify: list[dict[str, Any]] = []

            with self._state_lock:
                if self._closing or self._fatal_error is not None:
                    return

                # Check whether a stale voice stream needs a cancel watchdog retry.
                retry_voice_epoch = self._check_cancel_watchdog_locked()
                if retry_voice_epoch is None:
                    # 1. Pause scheduler if the active epoch has an unrecovered voice error.
                    if self._epoch_voice_error is not None:
                        self._sched_cond.wait(timeout=self._config.cancel_retry_interval_s)
                        continue

                    # 2. Apply any pending ack-based motion rewind before stepping the new epoch.
                    if self._pending_rewind_epoch == self._epoch:
                        pending_rewind = (
                            self._epoch,
                            self._active_turn,
                            self._pending_rewind_snapshot,
                        )
                        self._pending_rewind_epoch = None
                        self._pending_rewind_snapshot = None
                        woke_from_backpressure = False
                    else:
                        # 3. Enforce unacknowledged lead limit (6 ticks) and output queue cap.
                        unacked = self._produced_ticks_in_epoch - self._acked_ticks_in_epoch
                        queue_full = len(self._output_queue) >= self._max_output_queue_ticks
                        if unacked >= self._config.max_unacked_ticks or queue_full:
                            wait_start_ns = time.monotonic_ns()
                            self._ack_backpressure_wait_count += 1
                            wait_timeout = (
                                self._config.cancel_retry_interval_s
                                if self._has_stale_voice_locked()
                                else None
                            )
                            self._sched_cond.wait(timeout=wait_timeout)
                            self._ack_backpressure_wait_ns += max(
                                0, time.monotonic_ns() - wait_start_ns
                            )
                            woke_from_backpressure = True
                            continue

                        # 4. Enforce drift-free 48 kHz / 30 Hz tick pacing.
                        tick_index = self._produced_ticks_in_epoch
                        now_ns = time.monotonic_ns()
                        deadline_ns = self._pacer.deadline_ns(tick_index)
                        if woke_from_backpressure:
                            if now_ns > deadline_ns:
                                self._pacer.reanchor_for_tick(tick_index, now_ns)
                                deadline_ns = now_ns
                            woke_from_backpressure = False

                        if now_ns < deadline_ns:
                            wait_s = (deadline_ns - now_ns) / _NS_PER_SECOND
                            if self._has_stale_voice_locked():
                                wait_s = min(wait_s, float(self._config.cancel_retry_interval_s))
                            self._sched_cond.wait(timeout=wait_s)
                            continue

                        # 5. Select exact tick audio payload atomically under _state_lock.
                        lateness_ns = self._pacer.evaluate_lateness(tick_index, now_ns)
                        if lateness_ns > self._max_pacing_lateness_ns:
                            self._max_pacing_lateness_ns = lateness_ns
                        if (
                            tick_index > 0
                            and self._pacer.nominal_period_ns > 0
                            and lateness_ns >= self._pacer.nominal_period_ns
                        ):
                            self._pacing_late_ticks += 1

                        tick_work, tick_pre_events = self._prepare_tick_locked(
                            tick_index=tick_index,
                            now_ns=now_ns,
                        )
                        events_to_notify.extend(tick_pre_events)

            self._dispatch_events(events_to_notify)

            if retry_voice_epoch is not None:
                self._invoke_voice_cancel(retry_voice_epoch, swallow_errors=True)
                continue

            if pending_rewind is not None:
                self._execute_motion_rewind(*pending_rewind)
                continue

            if tick_work is not None:
                self._execute_and_commit_tick(tick_work)

    def _has_stale_voice_locked(self) -> bool:
        return self._running_voice_epoch is not None and (
            self._running_voice_epoch < self._epoch or self._closing
        )

    def _check_cancel_watchdog_locked(self) -> int | None:
        if not self._has_stale_voice_locked():
            return None
        now_ns = time.monotonic_ns()
        retry_ns = int(round(float(self._config.cancel_retry_interval_s) * _NS_PER_SECOND))
        if now_ns - self._last_voice_cancel_ns >= retry_ns:
            self._last_voice_cancel_ns = now_ns
            return self._running_voice_epoch
        return None

    def _execute_motion_rewind(self, rewind_epoch: int, rewind_turn: str, snapshot: Any) -> None:
        try:
            if snapshot is not None:
                self._motion.restore(_safe_copy_snapshot(snapshot))
            self._motion.interrupt()
        except Exception as exc:
            err = MotionProviderError(
                f"motion rewind/interrupt failed on epoch {rewind_epoch}: {exc}",
                epoch=rewind_epoch,
                pts=0,
            )
            err.__cause__ = exc
            self._fault_session(err, stage="motion", epoch=rewind_epoch, pts=0)
            return

        events_to_notify: list[dict[str, Any]] = []
        with self._state_lock:
            self._rewind_count += 1
            if rewind_epoch == self._epoch and not self._closing:
                self._pacer.reset()
                events_to_notify.append(
                    self._emit_trace_locked(
                        event="motion.rewind",
                        turn=rewind_turn,
                        epoch=rewind_epoch,
                        outcome="ok",
                        metadata={"restored_snapshot": snapshot is not None},
                    )
                )
        self._dispatch_events(events_to_notify)

    def _prepare_tick_locked(
        self,
        *,
        tick_index: int,
        now_ns: int,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Slice exact 1600-sample tick audio under _state_lock without silent speech loss."""
        work_epoch = self._epoch
        work_turn = self._active_turn
        pts = pts_for_tick(tick_index)
        pre_events: list[dict[str, Any]] = []

        pcm_bytes = SILENCE_TICK_PCM
        listening = True
        valid_samples = 0
        padding_samples = 0
        is_underrun = False
        buffered_on_underrun = 0
        eof_after_tick = False

        if self._epoch_mode == "speaking" and not self._epoch_speech_finished:
            avail_samples = len(self._pcm_buf) // BYTES_PER_SAMPLE

            if not self._epoch_speech_started:
                if self._epoch_eof_received and avail_samples == 0:
                    # Empty 0-sample utterance: complete cleanly without a bogus speaking tick.
                    self._epoch_speech_finished = True
                    self._eof_count += 1
                    pre_events.append(
                        self._emit_trace_locked(
                            event="audio.eof",
                            turn=work_turn,
                            epoch=work_epoch,
                            outcome="ok",
                            monotonic_ns=now_ns,
                            first_sample=self._session_sample_cursor,
                            end_sample=self._session_sample_cursor,
                            sample_rate=SAMPLE_RATE_HZ,
                            valid_samples=0,
                            kind="eof",
                            media_pts=pts,
                            metadata={"empty_utterance": True},
                        )
                    )
                elif avail_samples >= self._config.startup_lead_samples or (
                    self._epoch_eof_received and avail_samples > 0
                ):
                    self._epoch_speech_started = True

            if self._epoch_speech_started and not self._epoch_speech_finished:
                avail_samples = len(self._pcm_buf) // BYTES_PER_SAMPLE
                if avail_samples >= SAMPLES_PER_TICK:
                    pcm_bytes = bytes(self._pcm_buf[:BYTES_PER_TICK])
                    del self._pcm_buf[:BYTES_PER_TICK]
                    listening = False
                    valid_samples = SAMPLES_PER_TICK
                    self._pcm_cond.notify_all()
                    if self._epoch_eof_received and len(self._pcm_buf) == 0:
                        self._epoch_speech_finished = True
                        eof_after_tick = True
                elif self._epoch_eof_received:
                    if avail_samples > 0:
                        valid_bytes = avail_samples * BYTES_PER_SAMPLE
                        tail = bytes(self._pcm_buf[:valid_bytes])
                        del self._pcm_buf[:valid_bytes]
                        padding_samples = SAMPLES_PER_TICK - avail_samples
                        pcm_bytes = tail + (b"\x00" * (padding_samples * BYTES_PER_SAMPLE))
                        listening = False
                        valid_samples = avail_samples
                        self._epoch_speech_finished = True
                        eof_after_tick = True
                        self._pcm_cond.notify_all()
                    else:
                        # Exact tick boundary reached before EOF flag arrived; close utterance now.
                        self._epoch_speech_finished = True
                        self._eof_count += 1
                        pre_events.append(
                            self._emit_trace_locked(
                                event="audio.eof",
                                turn=work_turn,
                                epoch=work_epoch,
                                outcome="ok",
                                monotonic_ns=now_ns,
                                first_sample=self._session_sample_cursor,
                                end_sample=self._session_sample_cursor,
                                sample_rate=SAMPLE_RATE_HZ,
                                valid_samples=0,
                                kind="eof",
                                media_pts=pts,
                            )
                        )
                else:
                    # Starvation: hold any partial <1600 samples intact (never drop speech).
                    is_underrun = True
                    buffered_on_underrun = avail_samples
                    pcm_bytes = SILENCE_TICK_PCM
                    listening = False
                    valid_samples = 0

        work = {
            "epoch": work_epoch,
            "turn": work_turn,
            "tick_index": tick_index,
            "pts": pts,
            "pcm": pcm_bytes,
            "listening": listening,
            "valid_samples": valid_samples,
            "padding_samples": padding_samples,
            "is_underrun": is_underrun,
            "buffered_on_underrun": buffered_on_underrun,
            "eof_after_tick": eof_after_tick,
        }
        return work, pre_events

    def _execute_and_commit_tick(self, work: dict[str, Any]) -> None:
        work_epoch: int = work["epoch"]
        work_turn: str = work["turn"]
        pts: int = work["pts"]
        pcm: bytes = work["pcm"]
        listening: bool = work["listening"]
        valid_samples: int = work["valid_samples"]
        padding_samples: int = work["padding_samples"]
        is_underrun: bool = work["is_underrun"]
        buffered_on_underrun: int = work["buffered_on_underrun"]
        eof_after_tick: bool = work["eof_after_tick"]

        tick_start_ns = time.monotonic_ns()

        # 1. Step motion and capture post-tick snapshot (exclusive scheduler ownership).
        try:
            motion_start_ns = time.monotonic_ns()
            control_state = self._motion.step(pts=pts, pcm=pcm, listening=listening)
            if control_state is None:
                raise MotionProviderError(
                    "motion.step() returned None",
                    epoch=work_epoch,
                    pts=pts,
                )
            post_snapshot = self._motion.snapshot()
            motion_ns = max(0, time.monotonic_ns() - motion_start_ns)
        except Exception as exc:
            err = (
                exc
                if isinstance(exc, MotionProviderError)
                else MotionProviderError(
                    f"motion.step/snapshot failed at epoch={work_epoch} pts={pts}: {exc}",
                    epoch=work_epoch,
                    pts=pts,
                )
            )
            if err is not exc:
                err.__cause__ = exc
            self._fault_session(err, stage="motion", epoch=work_epoch, pts=pts)
            return

        # Optional fatal revision verification when revisions are configured.
        char_rev = getattr(control_state, "character_revision", None)
        basis_rev = getattr(control_state, "basis_revision", None)
        if not self._verify_revisions(
            work_epoch=work_epoch,
            work_turn=work_turn,
            pts=pts,
            char_rev=char_rev,
            basis_rev=basis_rev,
        ):
            return

        # Early stale check before spending renderer compute.
        with self._state_lock:
            if self._closing or work_epoch != self._epoch:
                self._stale_frames_discarded += 1
                self._purged_speech_samples += valid_samples
                return

        # 2. Render frame JPEG (exclusive scheduler ownership).
        try:
            render_start_ns = time.monotonic_ns()
            raw_jpeg = self._renderer.render(state=control_state, pts=pts, epoch=work_epoch)
            render_ns = max(0, time.monotonic_ns() - render_start_ns)
            if not isinstance(raw_jpeg, (bytes, bytearray, memoryview)) or len(raw_jpeg) == 0:
                raise RendererProviderError(
                    "renderer.render() must return non-empty bytes",
                    epoch=work_epoch,
                    pts=pts,
                )
            jpeg = bytes(raw_jpeg)
        except Exception as exc:
            err = (
                exc
                if isinstance(exc, RendererProviderError)
                else RendererProviderError(
                    f"renderer.render failed at epoch={work_epoch} pts={pts}: {exc}",
                    epoch=work_epoch,
                    pts=pts,
                )
            )
            if err is not exc:
                err.__cause__ = exc
            self._fault_session(err, stage="renderer", epoch=work_epoch, pts=pts)
            return

        service_ns = max(0, time.monotonic_ns() - tick_start_ns)

        # 3. Commit atomically if epoch is still current; otherwise discard stale render.
        events_to_notify: list[dict[str, Any]] = []
        with self._state_lock:
            if self._closing or work_epoch != self._epoch or self._fatal_error is not None:
                self._stale_frames_discarded += 1
                self._purged_speech_samples += valid_samples
                return

            self._motion_latency.record(motion_ns)
            self._render_latency.record(render_ns)
            self._tick_service_latency.record(service_ns)

            # Retain bounded motion snapshots keyed by (epoch, pts) BEFORE enqueueing packet.
            self._epoch_snapshots[(work_epoch, pts)] = _safe_copy_snapshot(post_snapshot)
            max_snaps = self._config.effective_max_motion_snapshots
            while len(self._epoch_snapshots) > max_snaps:
                self._epoch_snapshots.popitem(last=False)

            packet: SessionPacket = {
                "epoch": work_epoch,
                "pts": pts,
                "pcm": pcm,
                "jpeg": jpeg,
                "listening": listening,
                "valid_samples": valid_samples,
            }
            self._output_queue.append(packet)
            self._produced_ticks_in_epoch += 1

            unacked = self._produced_ticks_in_epoch - self._acked_ticks_in_epoch
            if unacked > self._max_unacked_ticks_observed:
                self._max_unacked_ticks_observed = unacked

            self._ticks_emitted += 1
            if listening:
                self._listening_ticks_emitted += 1
            else:
                self._speech_ticks_emitted += 1
            self._speech_samples_emitted += valid_samples
            self._padding_samples_emitted += padding_samples

            s0 = self._session_sample_cursor
            s1 = s0 + SAMPLES_PER_TICK
            self._session_sample_cursor = s1
            frame_id = self._session_frame_id
            self._session_frame_id += 1
            now_ns = time.monotonic_ns()

            if is_underrun:
                self._underrun_count += 1
                self._underrun_samples += SAMPLES_PER_TICK
                self._last_underrun_record = UnderrunRecord(
                    epoch=work_epoch,
                    pts=pts,
                    buffered_samples=buffered_on_underrun,
                    monotonic_ns=now_ns,
                )
                LOGGER.warning(
                    "Speech underrun on session=%s epoch=%d pts=%d buffered_samples=%d",
                    self._config.session_id,
                    work_epoch,
                    pts,
                    buffered_on_underrun,
                )
                events_to_notify.append(
                    self._emit_trace_locked(
                        event="media.starvation",
                        turn=work_turn,
                        epoch=work_epoch,
                        outcome="starvation",
                        monotonic_ns=now_ns,
                        first_sample=s0,
                        end_sample=s1,
                        sample_rate=SAMPLE_RATE_HZ,
                        valid_samples=0,
                        kind="starvation",
                        media_pts=pts,
                        metadata={"buffered_samples": buffered_on_underrun},
                    )
                )

            trace_char_rev = char_rev if isinstance(char_rev, str) and char_rev.strip() else None
            trace_basis_rev = (
                basis_rev if isinstance(basis_rev, str) and basis_rev.strip() else None
            )
            events_to_notify.append(
                self._emit_trace_locked(
                    event="video.frame",
                    turn=work_turn,
                    epoch=work_epoch,
                    outcome="ok",
                    monotonic_ns=now_ns,
                    first_sample=s0,
                    end_sample=s1,
                    sample_rate=SAMPLE_RATE_HZ,
                    valid_samples=valid_samples,
                    kind="video_frame",
                    media_pts=pts,
                    frame_id=frame_id,
                    service_ns=service_ns,
                    character_revision=trace_char_rev,
                    basis_revision=trace_basis_rev,
                    metadata={
                        "listening": listening,
                        "epoch_pts": pts,
                        "padding_samples": padding_samples,
                        "is_underrun": is_underrun,
                        "motion_ns": motion_ns,
                        "render_ns": render_ns,
                        "pcm_buffer_samples": len(self._pcm_buf) // BYTES_PER_SAMPLE,
                        "unacked_ticks": unacked,
                        "output_queue_packets": len(self._output_queue),
                    },
                )
            )

            if eof_after_tick:
                self._eof_count += 1
                eof_session_sample = s0 + valid_samples
                events_to_notify.append(
                    self._emit_trace_locked(
                        event="audio.eof",
                        turn=work_turn,
                        epoch=work_epoch,
                        outcome="ok",
                        monotonic_ns=now_ns,
                        first_sample=eof_session_sample,
                        end_sample=eof_session_sample,
                        sample_rate=SAMPLE_RATE_HZ,
                        valid_samples=0,
                        kind="eof",
                        media_pts=pts + valid_samples,
                        metadata={"right_padding_samples": padding_samples},
                    )
                )

            self._pull_cond.notify_all()

        self._dispatch_events(events_to_notify)

    def _verify_revisions(
        self,
        *,
        work_epoch: int,
        work_turn: str,
        pts: int,
        char_rev: Any,
        basis_rev: Any,
    ) -> bool:
        exp_char = self._config.expected_character_revision
        exp_basis = self._config.expected_basis_revision
        if exp_char is None and exp_basis is None:
            return True

        mismatch_reasons: list[str] = []
        if exp_char is not None and char_rev != exp_char:
            mismatch_reasons.append(f"character_revision={char_rev!r} != {exp_char!r}")
        if exp_basis is not None and basis_rev != exp_basis:
            mismatch_reasons.append(f"basis_revision={basis_rev!r} != {exp_basis!r}")
        if not mismatch_reasons:
            return True

        msg = "Fatal pose revision mismatch: " + ", ".join(mismatch_reasons)
        err = RevisionMismatchError(msg, epoch=work_epoch, pts=pts)
        events_to_notify: list[dict[str, Any]] = []
        with self._state_lock:
            events_to_notify.append(
                self._emit_trace_locked(
                    event="pose.revision",
                    turn=work_turn,
                    epoch=work_epoch,
                    outcome="rejected_revision_mismatch",
                    media_pts=pts,
                    character_revision=(
                        str(char_rev) if isinstance(char_rev, str) and char_rev.strip() else "missing"
                    ),
                    basis_revision=(
                        str(basis_rev)
                        if isinstance(basis_rev, str) and basis_rev.strip()
                        else "missing"
                    ),
                    metadata={"expected_character_revision": exp_char, "expected_basis_revision": exp_basis},
                )
            )
            self._fatal_error = err
            self._state = "faulted"
            events_to_notify.append(
                self._record_error_locked(err, stage="motion", epoch=work_epoch, pts=pts)
            )
            self._pull_cond.notify_all()
            self._sched_cond.notify_all()
            self._voice_cond.notify_all()
            self._pcm_cond.notify_all()
        self._dispatch_events(events_to_notify)
        return False

    def _fault_session(
        self,
        err: SessionError,
        *,
        stage: str,
        epoch: int | None,
        pts: int | None,
    ) -> None:
        events_to_notify: list[dict[str, Any]] = []
        with self._state_lock:
            if self._closing:
                return
            if self._fatal_error is None:
                self._fatal_error = err
                self._state = "faulted"
            events_to_notify.append(
                self._record_error_locked(err, stage=stage, epoch=epoch, pts=pts)
            )
            self._pull_cond.notify_all()
            self._sched_cond.notify_all()
            self._voice_cond.notify_all()
            self._pcm_cond.notify_all()
        self._dispatch_events(events_to_notify)

    # ------------------------------------------------------------------
    # Telemetry & trace helpers
    # ------------------------------------------------------------------

    def _record_error_locked(
        self,
        err: Exception,
        *,
        stage: str,
        epoch: int | None,
        pts: int | None,
    ) -> dict[str, Any]:
        now_ns = time.monotonic_ns()
        self._errors_count += 1
        self._last_error_record = ErrorRecord(
            stage=stage,
            error_type=type(err).__name__,
            message=str(err),
            epoch=epoch,
            pts=pts,
            monotonic_ns=now_ns,
        )
        LOGGER.error(
            "Session %s error in stage=%s epoch=%s pts=%s type=%s",
            self._config.session_id,
            stage,
            epoch,
            pts,
            type(err).__name__,
        )
        return self._emit_trace_locked(
            event="session.error",
            turn=self._active_turn,
            epoch=self._epoch if epoch is None else epoch,
            outcome="error",
            monotonic_ns=now_ns,
            media_pts=pts,
            metadata={"stage": stage, "error_type": type(err).__name__},
        )

    def _emit_trace_locked(self, **kwargs: Any) -> dict[str, Any]:
        return self._trace.emit(**kwargs)

    def _dispatch_events(self, events: list[dict[str, Any]]) -> None:
        if self._on_event is None or not events:
            return
        for ev in events:
            try:
                self._on_event(dict(ev))
            except Exception:
                # Never allow an observer callback to disrupt real-time scheduling.
                pass
