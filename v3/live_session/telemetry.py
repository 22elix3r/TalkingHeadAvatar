"""Thread-safe session telemetry and privacy-safe R0-compatible JSONL tracing.

Never writes raw utterance text, raw PCM bytes, or raw JPEG frame bytes into
logs, telemetry snapshots, or JSONL traces.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable

from v3.live_session.clock import LatencyStats

EVENT_SCHEMA_VERSION: int = 1


@dataclass(frozen=True)
class ErrorRecord:
    """Privacy-safe structured error summary."""

    stage: str
    error_type: str
    message: str
    epoch: int | None
    pts: int | None
    monotonic_ns: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class UnderrunRecord:
    """Structured record of one speech starvation tick."""

    epoch: int
    pts: int
    buffered_samples: int
    monotonic_ns: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SessionTelemetry:
    """Point-in-time snapshot of live session scheduling, buffers, sync, and faults."""

    state: str
    active_epoch: int
    active_turn: str
    next_pts: int
    session_sample_cursor: int
    last_acked_epoch: int | None
    last_acked_pts: int | None
    unacked_ticks: int
    max_unacked_ticks_observed: int
    output_queue_packets: int
    pcm_buffer_samples: int
    max_pcm_buffer_samples_observed: int
    motion_snapshots_retained: int

    ticks_emitted: int
    listening_ticks_emitted: int
    speech_ticks_emitted: int
    speech_samples_received: int
    speech_samples_emitted: int
    padding_samples_emitted: int
    purged_speech_samples: int
    invalidated_output_packets: int

    eof_count: int
    speak_count: int
    interrupt_count: int
    rewind_count: int
    underrun_count: int
    underrun_samples: int
    stale_chunks_dropped: int
    stale_acks_ignored: int
    stale_frames_discarded: int

    ack_backpressure_wait_count: int
    ack_backpressure_wait_ns: int
    pcm_backpressure_wait_count: int
    pcm_backpressure_wait_ns: int

    pacing_late_ticks: int
    max_pacing_lateness_ns: int
    motion_latency_ns: LatencyStats
    render_latency_ns: LatencyStats
    tick_service_latency_ns: LatencyStats

    errors_count: int
    last_error: ErrorRecord | None
    last_underrun: UnderrunRecord | None
    shutdown_duration_ns: int | None
    shutdown_timed_out: bool
    playout_clock_drift_ppm: float = 0.0
    capture_clock_drift_ppm: float = 0.0
    max_irreversible_sender_samples: int = 1_920

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SessionTraceRecorder:
    """Canonical V3 JSONL event writer compatible with v3.eval.schema.validate_trace_events.

    Caller must serialize calls (Session invokes this only under its internal lock
    or during synchronized lifecycle teardown).
    """

    def __init__(
        self,
        *,
        run_id: str,
        session_id: str,
        clock_id: str,
        trace_kind: str,
        trace_path: Path | str | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._run_id = run_id
        self._session_id = session_id
        self._clock_id = clock_id
        self._trace_kind = trace_kind
        self._on_event = on_event
        self._sequence = 0
        self._last_monotonic_ns = 0
        self._fp: Any = None
        self._path: Path | None = Path(trace_path) if trace_path is not None else None
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = self._path.open("w", encoding="utf-8")

    @property
    def sequence(self) -> int:
        return self._sequence

    def emit(
        self,
        *,
        event: str,
        turn: str,
        epoch: int,
        outcome: str = "ok",
        monotonic_ns: int | None = None,
        first_sample: int | None = None,
        end_sample: int | None = None,
        sample_rate: int | None = None,
        valid_samples: int | None = None,
        kind: str | None = None,
        media_pts: int | None = None,
        frame_id: int | None = None,
        service_ns: int | None = None,
        presented_sample: int | None = None,
        sent_sample: int | None = None,
        prepared_sample: int | None = None,
        character_revision: str | None = None,
        basis_revision: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record one canonical trace event and return its serialized dict."""
        now_ns = time.monotonic_ns() if monotonic_ns is None else int(monotonic_ns)
        if now_ns < self._last_monotonic_ns:
            now_ns = self._last_monotonic_ns
        self._last_monotonic_ns = now_ns
        self._sequence += 1

        record: dict[str, Any] = {
            "schema_version": EVENT_SCHEMA_VERSION,
            "run": self._run_id,
            "session": self._session_id,
            "turn": turn,
            "epoch": int(epoch),
            "sequence": self._sequence,
            "event": event,
            "clock_id": self._clock_id,
            "monotonic_ns": now_ns,
            "trace_kind": self._trace_kind,
            "outcome": outcome,
        }
        optional = {
            "first_sample": first_sample,
            "end_sample": end_sample,
            "sample_rate": sample_rate,
            "valid_samples": valid_samples,
            "kind": kind,
            "media_pts": media_pts,
            "frame_id": frame_id,
            "service_ns": service_ns,
            "presented_sample": presented_sample,
            "sent_sample": sent_sample,
            "prepared_sample": prepared_sample,
            "character_revision": character_revision,
            "basis_revision": basis_revision,
            "metadata": metadata,
        }
        for key, value in optional.items():
            if value is not None:
                record[key] = value

        if self._fp is not None and not self._fp.closed:
            self._fp.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            self._fp.flush()

        if self._on_event is not None:
            # Deliver a shallow copy so observer hooks cannot mutate trace records.
            try:
                self._on_event(dict(record))
            except Exception:
                # Never allow telemetry observers to crash real-time media threads.
                pass

        return record

    def close(self) -> None:
        if self._fp is not None and not self._fp.closed:
            self._fp.flush()
            self._fp.close()
