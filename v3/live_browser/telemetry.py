"""Privacy-safe structured telemetry and R0-compatible JSONL event tracing for v3.live_browser.

Strictly enforces V3 logging hygiene:
- Never writes raw user text, raw PCM audio, or raw JPEG bytes to logs or traces.
- Tracks session/turn/epoch/sequence, 48 kHz half-open [first_sample, end_sample) intervals,
  distinct frame hashes (in-memory digest comparison only), backlog, underruns, stale fences,
  and honest client/server measurements without fabricating unmeasured values.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from typing import Any

from .protocol import SAMPLE_RATE_HZ, SAMPLES_PER_TICK

SCHEMA_VERSION = 1
SERVER_CLOCK_ID = "server_monotonic"


def _finite_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(ordered[lo])
    frac = idx - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


@dataclass
class SessionTelemetry:
    """Thread-safe bounded metrics & optional JSONL trace recorder for one live call session."""

    run_id: str
    session_id: str
    trace_path: Path | None = None
    trace_kind: str = "measured"
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _seq: int = field(default=0, init=False, repr=False)
    _last_monotonic_ns: int = field(default=0, init=False, repr=False)
    _turn: int = field(default=0, init=False, repr=False)
    _epoch: int = field(default=0, init=False, repr=False)
    _trace_file: Any = field(default=None, init=False, repr=False)

    # Server counters
    ticks_pulled: int = field(default=0, init=False)
    ticks_sent: int = field(default=0, init=False)
    ticks_acked: int = field(default=0, init=False)
    speech_ticks_sent: int = field(default=0, init=False)
    listening_ticks_sent: int = field(default=0, init=False)
    server_fenced_stale_ticks: int = field(default=0, init=False)
    server_purged_ticks: int = field(default=0, init=False)
    stale_acks_rejected: int = field(default=0, init=False)
    pull_empty_timeouts: int = field(default=0, init=False)
    distinct_frame_count: int = field(default=0, init=False)
    identical_adjacent_frames: int = field(default=0, init=False)
    _last_frame_digest: bytes | None = field(default=None, init=False, repr=False)
    _seen_frame_digests: set[bytes] = field(default_factory=set, init=False, repr=False)
    _last_send_ns: int | None = field(default=None, init=False, repr=False)
    _send_intervals_ms: deque[float] = field(default_factory=lambda: deque(maxlen=600), init=False, repr=False)
    _pull_to_send_ms: deque[float] = field(default_factory=lambda: deque(maxlen=600), init=False, repr=False)
    _jpeg_bytes_window: deque[int] = field(default_factory=lambda: deque(maxlen=300), init=False, repr=False)

    # Latest client-reported metrics (honest null until reported)
    client_queued_audio_samples: int | None = field(default=None, init=False)
    client_queued_video_frames: int | None = field(default=None, init=False)
    client_played_sample: int | None = field(default=None, init=False)
    client_underruns: int | None = field(default=None, init=False)
    client_last_av_skew_ms: float | None = field(default=None, init=False)
    client_last_decode_ms: float | None = field(default=None, init=False)
    client_clock_drift_ppm: float | None = field(default=None, init=False)
    client_last_first_paired_ms: float | None = field(default=None, init=False)
    client_last_cutoff_ms: float | None = field(default=None, init=False)
    client_last_handover_ms: float | None = field(default=None, init=False)
    _client_skew_abs_ms: deque[float] = field(default_factory=lambda: deque(maxlen=600), init=False, repr=False)
    _client_decode_ms: deque[float] = field(default_factory=lambda: deque(maxlen=600), init=False, repr=False)

    def __post_init__(self) -> None:
        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            self._trace_file = self.trace_path.open("a", encoding="utf-8")

    def close(self) -> None:
        with self._lock:
            if self._trace_file is not None:
                try:
                    self._trace_file.flush()
                    self._trace_file.close()
                finally:
                    self._trace_file = None

    def _next_mono_ns(self, monotonic_ns: int | None = None) -> int:
        now = time.monotonic_ns() if monotonic_ns is None else int(monotonic_ns)
        if now < self._last_monotonic_ns:
            now = self._last_monotonic_ns
        self._last_monotonic_ns = now
        return now

    def _emit_locked(
        self,
        *,
        event: str,
        outcome: str = "ok",
        epoch: int | None = None,
        turn: int | None = None,
        monotonic_ns: int | None = None,
        media: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self._trace_file is None:
            return
        self._seq += 1
        rec: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run": self.run_id,
            "session": self.session_id,
            "turn": str(self._turn if turn is None else turn),
            "epoch": self._epoch if epoch is None else epoch,
            "sequence": self._seq,
            "event": event,
            "clock_id": SERVER_CLOCK_ID,
            "monotonic_ns": self._next_mono_ns(monotonic_ns),
            "trace_kind": self.trace_kind,
            "outcome": outcome,
        }
        if media is not None:
            rec.update(media)
        if extra is not None:
            rec.update(extra)
        if metadata is not None:
            rec["metadata"] = metadata
        self._trace_file.write(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n")
        self._trace_file.flush()

    def record_session_started(self) -> None:
        with self._lock:
            self._epoch = 0
            self._turn = 0
            self._emit_locked(event="session.start", epoch=0, turn=0)

    def record_session_closed(self, *, reason: str) -> None:
        with self._lock:
            self._emit_locked(event="session.close", metadata={"reason": reason})

    def record_error(self, *, code: str, stage: str) -> None:
        with self._lock:
            self._emit_locked(
                event="session.error",
                outcome="error",
                metadata={"code": code, "stage": stage},
            )

    def record_epoch_transition(
        self,
        *,
        new_epoch: int,
        reason: str,
        purged_ticks: int,
        text_chars: int | None = None,
        service_ns: int | None = None,
    ) -> None:
        with self._lock:
            prev_epoch = self._epoch
            self._epoch = new_epoch
            if reason == "speak":
                self._turn += 1
            self.server_purged_ticks += purged_ticks
            meta: dict[str, Any] = {
                "reason": reason,
                "previous_epoch": prev_epoch,
                "purged_ticks": purged_ticks,
            }
            if text_chars is not None:
                # Privacy invariant: log character count only, never raw user text.
                meta["text_chars"] = int(text_chars)
            extra = {"service_ns": int(service_ns)} if service_ns is not None and service_ns >= 0 else None
            self._emit_locked(
                event="cancel.commit" if reason == "interrupt" else "turn.start",
                outcome="cancelled" if reason == "interrupt" else "ok",
                epoch=new_epoch,
                extra=extra,
                metadata=meta,
            )

    def record_tick_pulled(self) -> None:
        with self._lock:
            self.ticks_pulled += 1

    def record_pull_empty(self) -> None:
        with self._lock:
            self.pull_empty_timeouts += 1

    def record_fenced_stale_tick(self, *, tick_epoch: int, pts: int, stage: str) -> None:
        with self._lock:
            self.server_fenced_stale_ticks += 1
            self._emit_locked(
                event="media.tick_fenced",
                outcome="rejected_stale_epoch",
                epoch=tick_epoch,
                media={
                    "first_sample": pts,
                    "end_sample": pts + SAMPLES_PER_TICK,
                    "sample_rate": SAMPLE_RATE_HZ,
                    "valid_samples": 0,
                    "kind": "cancellation",
                },
                extra={"media_pts": pts, "frame_id": pts // SAMPLES_PER_TICK},
                metadata={"stage": stage, "active_epoch": self._epoch},
            )

    def record_tick_sent(
        self,
        *,
        epoch: int,
        pts: int,
        valid_samples: int,
        listening: bool,
        jpeg_bytes: bytes,
        pulled_monotonic_ns: int,
        sent_monotonic_ns: int,
        in_flight_after: int,
    ) -> None:
        digest = hashlib.blake2b(jpeg_bytes, digest_size=8).digest()
        with self._lock:
            self.ticks_sent += 1
            if listening:
                self.listening_ticks_sent += 1
            else:
                self.speech_ticks_sent += 1

            if self._last_frame_digest == digest:
                self.identical_adjacent_frames += 1
            self._last_frame_digest = digest
            if len(self._seen_frame_digests) < 20_000 and digest not in self._seen_frame_digests:
                self._seen_frame_digests.add(digest)
                self.distinct_frame_count += 1

            if self._last_send_ns is not None:
                interval_ms = max(0.0, (sent_monotonic_ns - self._last_send_ns) / 1_000_000.0)
                self._send_intervals_ms.append(interval_ms)
            self._last_send_ns = sent_monotonic_ns

            queue_age_ns = max(0, sent_monotonic_ns - pulled_monotonic_ns)
            self._pull_to_send_ms.append(queue_age_ns / 1_000_000.0)
            self._jpeg_bytes_window.append(len(jpeg_bytes))

            self._emit_locked(
                event="media.tick_sent",
                outcome="ok",
                epoch=epoch,
                monotonic_ns=sent_monotonic_ns,
                media={
                    "first_sample": pts,
                    "end_sample": pts + SAMPLES_PER_TICK,
                    "sample_rate": SAMPLE_RATE_HZ,
                    "valid_samples": valid_samples,
                    "kind": "synthetic_silence" if listening else "speech",
                },
                extra={
                    "media_pts": pts,
                    "frame_id": pts // SAMPLES_PER_TICK,
                    "queue_age_ns": queue_age_ns,
                    "sent_sample": pts + SAMPLES_PER_TICK,
                },
                metadata={
                    "listening": listening,
                    "jpeg_bytes": len(jpeg_bytes),
                    "in_flight_ticks": in_flight_after,
                },
            )

    def record_ack(
        self,
        *,
        epoch: int,
        pts: int,
        accepted: bool,
        reason: str = "ok",
        client_metrics: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            if not accepted:
                self.stale_acks_rejected += 1
                outcome = "rejected_stale_epoch" if reason == "stale_epoch" else "rejected_invalid_epoch"
                self._emit_locked(
                    event="media.ack",
                    outcome=outcome,
                    epoch=epoch,
                    media={
                        "first_sample": pts,
                        "end_sample": pts + SAMPLES_PER_TICK,
                        "sample_rate": SAMPLE_RATE_HZ,
                        "valid_samples": 0,
                        "kind": "cancellation",
                    },
                    extra={"media_pts": pts},
                    metadata={"reason": reason, "active_epoch": self._epoch},
                )
                return

            self.ticks_acked += 1
            meta: dict[str, Any] = {}
            if client_metrics:
                if "queued_audio_samples" in client_metrics:
                    self.client_queued_audio_samples = int(client_metrics["queued_audio_samples"])
                    meta["queued_audio_samples"] = self.client_queued_audio_samples
                if "queued_video_frames" in client_metrics:
                    self.client_queued_video_frames = int(client_metrics["queued_video_frames"])
                    meta["queued_video_frames"] = self.client_queued_video_frames
                if "played_sample" in client_metrics:
                    self.client_played_sample = int(client_metrics["played_sample"])
                    meta["played_sample"] = self.client_played_sample
                if "underruns" in client_metrics:
                    self.client_underruns = int(client_metrics["underruns"])
                    meta["underruns"] = self.client_underruns
                skew = _finite_or_none(client_metrics.get("av_skew_ms"))
                if skew is not None:
                    self.client_last_av_skew_ms = skew
                    self._client_skew_abs_ms.append(abs(skew))
                    meta["av_skew_ms"] = round(skew, 3)
                dec = _finite_or_none(client_metrics.get("decode_ms"))
                if dec is not None:
                    self.client_last_decode_ms = dec
                    self._client_decode_ms.append(dec)
                    meta["decode_ms"] = round(dec, 3)
                drift = _finite_or_none(client_metrics.get("clock_drift_ppm"))
                if drift is not None:
                    self.client_clock_drift_ppm = drift
                    meta["clock_drift_ppm"] = round(drift, 2)

            self._emit_locked(
                event="media.ack",
                outcome="ok",
                epoch=epoch,
                media={
                    "first_sample": pts,
                    "end_sample": pts + SAMPLES_PER_TICK,
                    "sample_rate": SAMPLE_RATE_HZ,
                    "valid_samples": SAMPLES_PER_TICK,
                    "kind": "video_frame",
                },
                extra={
                    "media_pts": pts,
                    "frame_id": pts // SAMPLES_PER_TICK,
                    "presented_sample": pts + SAMPLES_PER_TICK,
                },
                metadata=meta or None,
            )

    def record_client_event(self, payload: dict[str, Any]) -> None:
        with self._lock:
            kind = payload["event"]
            epoch = payload.get("epoch", self._epoch)
            meta: dict[str, Any] = {"client_event": kind}
            if kind == "first_paired_speech" and "latency_ms" in payload:
                val = _finite_or_none(payload["latency_ms"])
                if val is not None:
                    self.client_last_first_paired_ms = val
                    meta["latency_ms"] = round(val, 3)
            elif kind == "local_flush" and "cutoff_ms" in payload:
                val = _finite_or_none(payload["cutoff_ms"])
                if val is not None:
                    self.client_last_cutoff_ms = val
                    meta["cutoff_ms"] = round(val, 3)
            elif kind == "handover_resumed" and "handover_ms" in payload:
                val = _finite_or_none(payload["handover_ms"])
                if val is not None:
                    self.client_last_handover_ms = val
                    meta["handover_ms"] = round(val, 3)
            for k in ("client_seq", "pts", "queued_audio_ms", "played_sample"):
                if k in payload:
                    meta[k] = payload[k]
            self._emit_locked(
                event=f"client.{kind}",
                outcome="error" if kind == "playout_error" else "ok",
                epoch=epoch,
                metadata=meta,
            )

    def snapshot(self, *, in_flight_ticks: int, outbound_queue_ticks: int, max_unacked_ticks: int) -> dict[str, Any]:
        with self._lock:
            intervals = list(self._send_intervals_ms)
            pull_to_send = list(self._pull_to_send_ms)
            jpegs = list(self._jpeg_bytes_window)
            skews = list(self._client_skew_abs_ms)
            decodes = list(self._client_decode_ms)
            mean_interval = (sum(intervals) / len(intervals)) if intervals else None
            send_fps = (1000.0 / mean_interval) if mean_interval and mean_interval > 0 else None
            return {
                "session_id": self.session_id,
                "epoch": self._epoch,
                "turn": self._turn,
                "ticks_pulled": self.ticks_pulled,
                "ticks_sent": self.ticks_sent,
                "ticks_acked": self.ticks_acked,
                "speech_ticks_sent": self.speech_ticks_sent,
                "listening_ticks_sent": self.listening_ticks_sent,
                "in_flight_ticks": in_flight_ticks,
                "outbound_queue_ticks": outbound_queue_ticks,
                "max_unacked_ticks": max_unacked_ticks,
                "server_fenced_stale_ticks": self.server_fenced_stale_ticks,
                "server_purged_ticks": self.server_purged_ticks,
                "stale_acks_rejected": self.stale_acks_rejected,
                "pull_empty_timeouts": self.pull_empty_timeouts,
                "distinct_frame_count": self.distinct_frame_count,
                "identical_adjacent_frames": self.identical_adjacent_frames,
                "send_fps": round(send_fps, 2) if send_fps is not None else None,
                "send_interval_p95_ms": _round_opt(_percentile(intervals, 95.0)),
                "pull_to_send_p95_ms": _round_opt(_percentile(pull_to_send, 95.0)),
                "mean_jpeg_bytes": round(sum(jpegs) / len(jpegs)) if jpegs else None,
                "client_queued_audio_samples": self.client_queued_audio_samples,
                "client_queued_video_frames": self.client_queued_video_frames,
                "client_played_sample": self.client_played_sample,
                "client_underruns": self.client_underruns,
                "client_last_av_skew_ms": _round_opt(self.client_last_av_skew_ms),
                "client_abs_av_skew_p95_ms": _round_opt(_percentile(skews, 95.0)),
                "client_last_decode_ms": _round_opt(self.client_last_decode_ms),
                "client_decode_p95_ms": _round_opt(_percentile(decodes, 95.0)),
                "client_clock_drift_ppm": _round_opt(self.client_clock_drift_ppm),
                "client_last_first_paired_ms": _round_opt(self.client_last_first_paired_ms),
                "client_last_cutoff_ms": _round_opt(self.client_last_cutoff_ms),
                "client_last_handover_ms": _round_opt(self.client_last_handover_ms),
            }


def _round_opt(val: float | None, digits: int = 2) -> float | None:
    return None if val is None else round(val, digits)
