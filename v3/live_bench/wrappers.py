"""Public-interface injection wrappers and pure-CPU control voice providers for v3.live_bench.

None of these wrappers modify v3.live_session, v3.live_motion, v3.live_render, or
v3.live_voice. They implement the exact public provider protocols from docs/v3/LIVE_SLICE.md
and capture privacy-safe timing, overlap, onset, and cancellation telemetry.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field
import hashlib
import threading
import time
from typing import Any, Iterator, Sequence

from v3.live_bench.contracts import (
    BYTES_PER_SAMPLE,
    SAMPLE_RATE_HZ,
    sanitize_text_metadata,
)
from v3.live_bench.onset import SpeechOnsetDetector, generate_technical_control_pcm, samples_to_ms


@dataclass(frozen=True)
class MotionStepRecord:
    """Privacy-safe timing and kinematic summary for one motion.step() invocation."""

    step_seq: int
    pts: int
    listening: bool
    start_monotonic_ns: int
    end_monotonic_ns: int
    step_perf_ns: int
    snapshot_perf_ns: int | None
    yaw_deg: float | None
    pitch_deg: float | None
    roll_deg: float | None
    jaw: float | None
    seal: float | None
    blink_l: float | None
    blink_r: float | None
    gaze_x: float | None
    gaze_y: float | None
    label: str | None
    character_revision: str | None
    basis_revision: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InstrumentedMotion:
    """Transparent MotionProvider wrapper recording step, snapshot, restore, and interrupt timing."""

    def __init__(self, inner: Any, *, max_state_correlation: int = 256) -> None:
        self._inner = inner
        self._max_corr = max(16, int(max_state_correlation))
        self._lock = threading.Lock()
        self._step_seq = 0
        self._steps: list[MotionStepRecord] = []
        self._steps_by_state_id: OrderedDict[int, MotionStepRecord] = OrderedDict()
        self._last_state_id: int | None = None
        self._snapshot_count = 0
        self._snapshot_perf_ns: list[int] = []
        self._restore_events: list[dict[str, Any]] = []
        self._interrupt_events: list[dict[str, Any]] = []

    def step(self, *, pts: int, pcm: bytes, listening: bool) -> Any:
        start_mono = time.monotonic_ns()
        t0 = time.perf_counter_ns()
        state = self._inner.step(pts=pts, pcm=pcm, listening=listening)
        perf_ns = max(0, time.perf_counter_ns() - t0)
        end_mono = max(start_mono, time.monotonic_ns())

        controls = getattr(state, "controls", None)
        ctrl_map = controls if isinstance(controls, dict) else {}

        with self._lock:
            self._step_seq += 1
            rec = MotionStepRecord(
                step_seq=self._step_seq,
                pts=int(pts),
                listening=bool(listening),
                start_monotonic_ns=start_mono,
                end_monotonic_ns=end_mono,
                step_perf_ns=perf_ns,
                snapshot_perf_ns=None,
                yaw_deg=_opt_float(getattr(state, "yaw_deg", None)),
                pitch_deg=_opt_float(getattr(state, "pitch_deg", None)),
                roll_deg=_opt_float(getattr(state, "roll_deg", None)),
                jaw=_opt_float(ctrl_map.get("jaw")),
                seal=_opt_float(ctrl_map.get("seal")),
                blink_l=_opt_float(ctrl_map.get("blink_l")),
                blink_r=_opt_float(ctrl_map.get("blink_r")),
                gaze_x=_opt_float(ctrl_map.get("gaze_x")),
                gaze_y=_opt_float(ctrl_map.get("gaze_y")),
                label=getattr(state, "label", None),
                character_revision=getattr(state, "character_revision", None),
                basis_revision=getattr(state, "basis_revision", None),
            )
            self._steps.append(rec)
            sid = id(state)
            self._last_state_id = sid
            self._steps_by_state_id[sid] = rec
            while len(self._steps_by_state_id) > self._max_corr:
                self._steps_by_state_id.popitem(last=False)

        return state

    def snapshot(self) -> Any:
        t0 = time.perf_counter_ns()
        snap = self._inner.snapshot()
        perf_ns = max(0, time.perf_counter_ns() - t0)
        with self._lock:
            self._snapshot_count += 1
            self._snapshot_perf_ns.append(perf_ns)
            if self._last_state_id is not None and self._last_state_id in self._steps_by_state_id:
                prev = self._steps_by_state_id[self._last_state_id]
                if prev.snapshot_perf_ns is None:
                    updated = MotionStepRecord(
                        step_seq=prev.step_seq,
                        pts=prev.pts,
                        listening=prev.listening,
                        start_monotonic_ns=prev.start_monotonic_ns,
                        end_monotonic_ns=prev.end_monotonic_ns,
                        step_perf_ns=prev.step_perf_ns,
                        snapshot_perf_ns=perf_ns,
                        yaw_deg=prev.yaw_deg,
                        pitch_deg=prev.pitch_deg,
                        roll_deg=prev.roll_deg,
                        jaw=prev.jaw,
                        seal=prev.seal,
                        blink_l=prev.blink_l,
                        blink_r=prev.blink_r,
                        gaze_x=prev.gaze_x,
                        gaze_y=prev.gaze_y,
                        label=prev.label,
                        character_revision=prev.character_revision,
                        basis_revision=prev.basis_revision,
                    )
                    self._steps_by_state_id[self._last_state_id] = updated
                    if self._steps and self._steps[-1].step_seq == prev.step_seq:
                        self._steps[-1] = updated
        return snap

    def restore(self, state: Any) -> None:
        start_mono = time.monotonic_ns()
        t0 = time.perf_counter_ns()
        self._inner.restore(state)
        perf_ns = max(0, time.perf_counter_ns() - t0)
        with self._lock:
            self._restore_events.append(
                {
                    "monotonic_ns": start_mono,
                    "perf_ns": perf_ns,
                }
            )

    def interrupt(self) -> None:
        start_mono = time.monotonic_ns()
        t0 = time.perf_counter_ns()
        self._inner.interrupt()
        perf_ns = max(0, time.perf_counter_ns() - t0)
        with self._lock:
            self._interrupt_events.append(
                {
                    "monotonic_ns": start_mono,
                    "perf_ns": perf_ns,
                }
            )

    def lookup_step_for_state(self, state: Any, *, pts: int) -> MotionStepRecord | None:
        """Correlate a ControlState passed to Renderer.render() back to its motion.step() record."""
        sid = id(state)
        with self._lock:
            rec = self._steps_by_state_id.get(sid)
            if rec is not None and rec.pts == int(pts):
                return rec
            for item in reversed(self._steps[-8:]):
                if item.pts == int(pts):
                    return item
            return None

    def capabilities_dict(self) -> dict[str, Any] | None:
        cap_fn = getattr(self._inner, "capabilities", None)
        if callable(cap_fn):
            try:
                cap = cap_fn()
                if hasattr(cap, "to_dict"):
                    return dict(cap.to_dict())
                if hasattr(cap, "__dataclass_fields__"):
                    return asdict(cap)
            except Exception:
                return None
        return None

    def snapshot_records(self) -> dict[str, Any]:
        with self._lock:
            return {
                "step_count": len(self._steps),
                "snapshot_count": self._snapshot_count,
                "restore_count": len(self._restore_events),
                "interrupt_count": len(self._interrupt_events),
                "restore_events": list(self._restore_events),
                "interrupt_events": list(self._interrupt_events),
                "snapshot_perf_ns": list(self._snapshot_perf_ns),
                "steps": list(self._steps),
            }


@dataclass(frozen=True)
class RenderedFrameRecord:
    """Paired motion + render_model + compose + JPEG timing for one renderer.render() call."""

    render_seq: int
    epoch: int
    pts: int
    motion_step_seq: int | None
    tick_start_monotonic_ns: int
    render_start_monotonic_ns: int
    render_end_monotonic_ns: int
    motion_perf_ns: int | None
    motion_snapshot_perf_ns: int | None
    render_model_ns: int | None
    compose_ns: int | None
    render_backend_ns: int | None
    jpeg_encode_ns: int | None
    renderer_total_ns: int
    render_call_perf_ns: int
    tick_service_perf_ns: int
    jpeg_bytes: int
    jpeg_sha256_prefix: str
    distinct_from_previous: bool
    surface_idx: int | None
    seam_l1_linear: float | None
    character_revision: str | None
    basis_revision: str | None
    motion_label: str | None
    yaw_deg: float | None
    jaw: float | None
    seal: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InstrumentedRenderer:
    """Transparent RendererProvider wrapper extracting independent render/compose/JPEG timings."""

    def __init__(
        self,
        inner: Any,
        *,
        motion_wrapper: InstrumentedMotion | None = None,
    ) -> None:
        self._inner = inner
        self._motion = motion_wrapper
        self._lock = threading.Lock()
        self._start_elapsed_ms: float | None = None
        self._render_seq: int = 0
        self._last_jpeg_digest: str | None = None
        self._frames: list[RenderedFrameRecord] = []
        self._frames_by_key: dict[tuple[int, int], RenderedFrameRecord] = {}
        self._closed_stats_snapshot: dict[str, Any] | None = None
        self._closed_metadata_snapshot: dict[str, Any] | None = None

    def start(self) -> None:
        t0 = time.perf_counter()
        self._inner.start()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._start_elapsed_ms = round(elapsed_ms, 3)

    def render(self, *, state: Any, pts: int, epoch: int) -> bytes:
        motion_rec = (
            self._motion.lookup_step_for_state(state, pts=int(pts))
            if self._motion is not None
            else None
        )
        render_start_mono = time.monotonic_ns()
        t0 = time.perf_counter_ns()
        jpeg = self._inner.render(state=state, pts=pts, epoch=epoch)
        call_perf_ns = max(0, time.perf_counter_ns() - t0)
        render_end_mono = max(render_start_mono, time.monotonic_ns())

        jpeg_bytes_obj = bytes(jpeg)
        timing = getattr(self._inner, "last_timing", None)
        use_timing = (
            timing is not None
            and getattr(timing, "epoch", None) == int(epoch)
            and getattr(timing, "pts", None) == int(pts)
        )

        if use_timing:
            render_model_ns = _opt_int(getattr(timing, "render_model_ns", None))
            compose_ns = _opt_int(getattr(timing, "compose_ns", None))
            render_backend_ns = _opt_int(getattr(timing, "render_ns", None))
            jpeg_encode_ns = _opt_int(getattr(timing, "encode_ns", None))
            renderer_total_ns = _opt_int(getattr(timing, "total_ns", None)) or call_perf_ns
            digest_prefix = str(getattr(timing, "jpeg_sha256_prefix", "")) or (
                hashlib.sha256(jpeg_bytes_obj).hexdigest()[:16]
            )
            surface_idx = _opt_int(getattr(timing, "surface_idx", None))
            seam_l1 = _opt_float(getattr(timing, "seam_l1_linear", None))
            char_rev = getattr(timing, "character_revision", None)
            basis_rev = getattr(timing, "basis_revision", None)
        else:
            render_model_ns = None
            compose_ns = None
            render_backend_ns = None
            jpeg_encode_ns = None
            renderer_total_ns = call_perf_ns
            digest_prefix = hashlib.sha256(jpeg_bytes_obj).hexdigest()[:16]
            surface_idx = None
            seam_l1 = None
            char_rev = getattr(state, "character_revision", None)
            basis_rev = getattr(state, "basis_revision", None)

        tick_start_mono = (
            motion_rec.start_monotonic_ns if motion_rec is not None else render_start_mono
        )
        motion_perf = motion_rec.step_perf_ns if motion_rec is not None else None
        motion_snap_perf = motion_rec.snapshot_perf_ns if motion_rec is not None else None
        tick_service_perf_ns = (
            (motion_perf or 0) + (motion_snap_perf or 0) + call_perf_ns
        )

        with self._lock:
            self._render_seq += 1
            distinct = (
                True
                if self._last_jpeg_digest is None
                else (digest_prefix != self._last_jpeg_digest)
            )
            self._last_jpeg_digest = digest_prefix
            rec = RenderedFrameRecord(
                render_seq=self._render_seq,
                epoch=int(epoch),
                pts=int(pts),
                motion_step_seq=motion_rec.step_seq if motion_rec is not None else None,
                tick_start_monotonic_ns=tick_start_mono,
                render_start_monotonic_ns=render_start_mono,
                render_end_monotonic_ns=render_end_mono,
                motion_perf_ns=motion_perf,
                motion_snapshot_perf_ns=motion_snap_perf,
                render_model_ns=render_model_ns,
                compose_ns=compose_ns,
                render_backend_ns=render_backend_ns,
                jpeg_encode_ns=jpeg_encode_ns,
                renderer_total_ns=renderer_total_ns,
                render_call_perf_ns=call_perf_ns,
                tick_service_perf_ns=tick_service_perf_ns,
                jpeg_bytes=len(jpeg_bytes_obj),
                jpeg_sha256_prefix=digest_prefix,
                distinct_from_previous=distinct,
                surface_idx=surface_idx,
                seam_l1_linear=seam_l1,
                character_revision=char_rev,
                basis_revision=basis_rev,
                motion_label=motion_rec.label if motion_rec is not None else None,
                yaw_deg=motion_rec.yaw_deg if motion_rec is not None else None,
                jaw=motion_rec.jaw if motion_rec is not None else None,
                seal=motion_rec.seal if motion_rec is not None else None,
            )
            self._frames.append(rec)
            self._frames_by_key[(int(epoch), int(pts))] = rec

        return jpeg

    def close(self) -> None:
        # Capture final stats/metadata before close() releases CUDA allocator references.
        stats_snap = self.provider_stats()
        meta_snap = self.provider_metadata()
        with self._lock:
            self._closed_stats_snapshot = stats_snap
            self._closed_metadata_snapshot = meta_snap
        self._inner.close()

    def provider_stats(self) -> dict[str, Any] | None:
        stats_fn = getattr(self._inner, "stats", None)
        if callable(stats_fn):
            try:
                return dict(stats_fn())
            except Exception:
                return None
        return None

    def provider_metadata(self) -> dict[str, Any] | None:
        meta = getattr(self._inner, "metadata", None)
        if meta is not None and hasattr(meta, "to_dict"):
            try:
                return dict(meta.to_dict())
            except Exception:
                return None
        return None

    def lookup_frame(self, epoch: int, pts: int) -> RenderedFrameRecord | None:
        with self._lock:
            return self._frames_by_key.get((int(epoch), int(pts)))

    def snapshot_records(self) -> dict[str, Any]:
        live_stats = self.provider_stats()
        live_meta = self.provider_metadata()
        with self._lock:
            return {
                "start_elapsed_ms": self._start_elapsed_ms,
                "rendered_frames_total": len(self._frames),
                "frames": list(self._frames),
                "provider_stats": self._closed_stats_snapshot or live_stats,
                "provider_metadata": self._closed_metadata_snapshot or live_meta,
            }


@dataclass
class VoiceUtteranceTrace:
    """Privacy-safe per-epoch TTS execution, onset, overlap, and cancellation record."""

    epoch: int
    turn_index: int
    text_meta: dict[str, Any]
    stream_enter_ns: int
    stream_exit_ns: int | None = None
    first_chunk_ns: int | None = None
    first_meaningful_ns: int | None = None
    meaningful_160ms_ns: int | None = None
    initial_silence_samples: int = 0
    total_samples_yielded: int = 0
    meaningful_samples_yielded: int = 0
    total_chunks_yielded: int = 0
    outcome: str = "running"  # running | eof | cancelled | closed_early | error
    error_type: str | None = None
    cancel_call_ns: int | None = None
    # Strictly CUDA-event / provider-reported GPU compute spans (NEVER iterator wait windows!).
    active_compute_spans_ns: list[tuple[int, int]] = field(default_factory=list)
    # Host-side next(inner_iter) wait intervals recorded separately for IPC/queue diagnosis only.
    iterator_wait_spans_ns: list[tuple[int, int]] = field(default_factory=list)
    chunk_arrivals: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        t0 = self.stream_enter_ns
        end_ns = self.stream_exit_ns
        wall_ms = round((end_ns - t0) / 1e6, 3) if end_ns is not None else None
        audio_s = self.total_samples_yielded / float(SAMPLE_RATE_HZ)
        rtf = round((wall_ms / 1000.0) / audio_s, 4) if (wall_ms is not None and audio_s > 0) else None
        cancel_to_exit_ms = (
            round(max(0, end_ns - self.cancel_call_ns) / 1e6, 3)
            if (self.cancel_call_ns is not None and end_ns is not None)
            else None
        )
        return {
            "epoch": self.epoch,
            "turn_index": self.turn_index,
            "text_meta": dict(self.text_meta),
            "stream_enter_ns": self.stream_enter_ns,
            "stream_exit_ns": self.stream_exit_ns,
            "wall_duration_ms": wall_ms,
            "first_chunk_ms": (
                round((self.first_chunk_ns - t0) / 1e6, 3) if self.first_chunk_ns is not None else None
            ),
            "first_meaningful_audio_ms": (
                round((self.first_meaningful_ns - t0) / 1e6, 3)
                if self.first_meaningful_ns is not None
                else None
            ),
            "meaningful_160ms_ms": (
                round((self.meaningful_160ms_ns - t0) / 1e6, 3)
                if self.meaningful_160ms_ns is not None
                else None
            ),
            "initial_silence_samples": self.initial_silence_samples,
            "initial_silence_ms": round(samples_to_ms(self.initial_silence_samples), 3),
            "total_samples_yielded": self.total_samples_yielded,
            "total_audio_duration_s": round(audio_s, 4),
            "meaningful_samples_yielded": self.meaningful_samples_yielded,
            "total_chunks_yielded": self.total_chunks_yielded,
            "voice_rtf_total": rtf,
            "outcome": self.outcome,
            "error_type": self.error_type,
            "cancel_call_ns": self.cancel_call_ns,
            "cancel_to_stream_exit_ms": cancel_to_exit_ms,
            "active_compute_span_count": len(self.active_compute_spans_ns),
            "gpu_compute_span_count": len(self.active_compute_spans_ns),
            "iterator_wait_span_count": len(self.iterator_wait_spans_ns),
            "compute_span_attribution": (
                "cuda_event_provider_spans"
                if self.active_compute_spans_ns
                else "uninstrumented_iterator_waits_excluded"
            ),
        }


class InstrumentedVoice:
    """Transparent VoiceProvider wrapper tracking TTS-active spans, onset, and cancellation.

    Never stores raw utterance text in telemetry, and keeps optional captured PCM strictly
    in memory for same-run matched technical replay (never serialized to logs/JSON).
    """

    def __init__(
        self,
        inner: Any,
        *,
        capture_pcm_in_memory: bool = False,
        tracks_tts_compute: bool = True,
    ) -> None:
        self._inner = inner
        self._capture_pcm_in_memory = bool(capture_pcm_in_memory)
        self._tracks_tts_compute = bool(tracks_tts_compute)
        self._lock = threading.Lock()
        self._start_elapsed_ms: float | None = None
        self._turn_counter: int = 0
        self._utterances: list[VoiceUtteranceTrace] = []
        self._utterances_by_epoch: dict[int, VoiceUtteranceTrace] = {}
        self._cancel_calls: list[dict[str, Any]] = []
        self._captured_pcm_chunks: list[list[bytes]] = []
        self._closed_stats_snapshot: dict[str, Any] | None = None
        self._closed_worker_info: dict[str, Any] | None = None
        self._worker_pid_observed: int | None = None

    @property
    def worker_pid(self) -> int | None:
        pid = getattr(self._inner, "worker_pid", None)
        if isinstance(pid, int):
            with self._lock:
                self._worker_pid_observed = pid
            return pid
        with self._lock:
            return self._worker_pid_observed

    def start(self) -> None:
        t0 = time.perf_counter()
        self._inner.start()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        pid = getattr(self._inner, "worker_pid", None)
        info = self._read_worker_info()
        with self._lock:
            self._start_elapsed_ms = round(elapsed_ms, 3)
            if isinstance(pid, int):
                self._worker_pid_observed = pid
            if info:
                self._closed_worker_info = info

    def stream(self, *, text: str, epoch: int) -> Iterator[bytes]:
        enter_ns = time.monotonic_ns()
        with self._lock:
            self._turn_counter += 1
            turn_idx = self._turn_counter
            rec = VoiceUtteranceTrace(
                epoch=int(epoch),
                turn_index=turn_idx,
                text_meta=sanitize_text_metadata(text),
                stream_enter_ns=enter_ns,
            )
            self._utterances.append(rec)
            self._utterances_by_epoch[int(epoch)] = rec
            captured_list: list[bytes] | None = None
            if self._capture_pcm_in_memory:
                captured_list = []
                self._captured_pcm_chunks.append(captured_list)

        return self._iter_stream(
            rec=rec,
            text=text,
            epoch=int(epoch),
            captured_list=captured_list,
        )

    def _iter_stream(
        self,
        *,
        rec: VoiceUtteranceTrace,
        text: str,
        epoch: int,
        captured_list: list[bytes] | None,
    ) -> Iterator[bytes]:
        detector = SpeechOnsetDetector(sample_rate=SAMPLE_RATE_HZ)
        target_160ms_samples = int(round(0.160 * SAMPLE_RATE_HZ))  # 7,680 samples
        inner_iter: Any = None
        completed_eof = False
        had_error = False
        try:
            inner_iter = iter(self._inner.stream(text=text, epoch=epoch))
            while True:
                wait_start_ns = time.monotonic_ns()
                try:
                    raw_chunk = next(inner_iter)
                except StopIteration:
                    completed_eof = True
                    break
                chunk_ns = max(wait_start_ns, time.monotonic_ns())
                chunk = bytes(raw_chunk) if isinstance(raw_chunk, (bytes, bytearray, memoryview)) else raw_chunk
                if isinstance(chunk, bytes) and len(chunk) > 0:
                    num_samples = len(chunk) // BYTES_PER_SAMPLE
                    obs = detector.observe_pcm16le(chunk, valid_samples=num_samples)
                    with self._lock:
                        if rec.first_chunk_ns is None:
                            rec.first_chunk_ns = chunk_ns
                        if obs.contains_meaningful_speech and rec.first_meaningful_ns is None:
                            rec.first_meaningful_ns = chunk_ns
                        rec.total_samples_yielded += num_samples
                        rec.total_chunks_yielded += 1
                        rec.initial_silence_samples = detector.initial_silence_samples
                        rec.meaningful_samples_yielded = detector.meaningful_speech_samples
                        if (
                            rec.meaningful_160ms_ns is None
                            and rec.meaningful_samples_yielded >= target_160ms_samples
                        ):
                            rec.meaningful_160ms_ns = chunk_ns
                        if chunk_ns > wait_start_ns:
                            # Iterator wait windows (next(inner_iter)) reflect IPC/queue waits and
                            # can miss post-CMD_CREDIT GPU bursts (FEASIBILITY.md §3.1). Record
                            # them separately and NEVER conflate them with active GPU compute spans.
                            rec.iterator_wait_spans_ns.append((wait_start_ns, chunk_ns))
                        self._collect_provider_gpu_spans_locked(rec)
                        rec.chunk_arrivals.append(
                            {
                                "monotonic_ns": chunk_ns,
                                "elapsed_ms": round((chunk_ns - rec.stream_enter_ns) / 1e6, 3),
                                "num_samples": num_samples,
                                "cumulative_valid_samples": rec.total_samples_yielded,
                                "cumulative_meaningful_samples": rec.meaningful_samples_yielded,
                                "contains_meaningful_speech": obs.contains_meaningful_speech,
                            }
                        )
                        if captured_list is not None:
                            captured_list.append(chunk)
                yield raw_chunk
        except BaseException as exc:
            if not isinstance(exc, GeneratorExit):
                had_error = True
                with self._lock:
                    rec.outcome = "error"
                    rec.error_type = type(exc).__name__
            raise
        finally:
            exit_ns = time.monotonic_ns()
            close_fn = getattr(inner_iter, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            with self._lock:
                self._collect_provider_gpu_spans_locked(rec)
                rec.stream_exit_ns = max(rec.stream_enter_ns, exit_ns)
                if not had_error:
                    if rec.cancel_call_ns is not None:
                        rec.outcome = "cancelled"
                    elif completed_eof:
                        rec.outcome = "eof"
                    else:
                        rec.outcome = "closed_early"

    def cancel(self, *, epoch: int) -> None:
        now_ns = time.monotonic_ns()
        with self._lock:
            self._cancel_calls.append({"epoch": int(epoch), "monotonic_ns": now_ns})
            rec = self._utterances_by_epoch.get(int(epoch))
            if rec is not None and rec.cancel_call_ns is None:
                rec.cancel_call_ns = now_ns
        self._inner.cancel(epoch=epoch)

    def close(self) -> None:
        stats_snap = self._read_provider_stats()
        info_snap = self._read_worker_info()
        with self._lock:
            if stats_snap is not None:
                self._closed_stats_snapshot = stats_snap
            if info_snap:
                self._closed_worker_info = info_snap
        self._inner.close()

    def _read_provider_stats(self) -> dict[str, Any] | None:
        stats_attr = getattr(self._inner, "stats", None)
        if isinstance(stats_attr, dict):
            return dict(stats_attr)
        if callable(stats_attr):
            try:
                val = stats_attr()
                return dict(val) if isinstance(val, dict) else None
            except Exception:
                return None
        return None

    def _read_worker_info(self) -> dict[str, Any]:
        info_attr = getattr(self._inner, "worker_info", None)
        if isinstance(info_attr, dict):
            return dict(info_attr)
        return {}

    def captured_turn_chunks(self) -> list[list[bytes]]:
        """Return in-memory captured PCM chunks per speaking turn (for matched replay only)."""
        with self._lock:
            return [list(chunks) for chunks in self._captured_pcm_chunks]

    def active_tts_windows_ns(self) -> list[tuple[int, int]]:
        """Return wall-clock [enter, exit) windows when concurrent TTS was actually executing.

        Returns an empty list when `tracks_tts_compute=False` (e.g., render-only matched replay
        control or idle control) so replay is never attributed as TTS GPU contention.
        """
        if not self._tracks_tts_compute:
            return []
        now_ns = time.monotonic_ns()
        with self._lock:
            out: list[tuple[int, int]] = []
            for rec in self._utterances:
                end = rec.stream_exit_ns if rec.stream_exit_ns is not None else now_ns
                if end > rec.stream_enter_ns:
                    out.append((rec.stream_enter_ns, end))
            return out

    def _collect_provider_gpu_spans_locked(self, rec: VoiceUtteranceTrace) -> None:
        """Pull verified provider/CUDA-event GPU execution spans if the inner provider exposes them."""
        drain_fn = getattr(self._inner, "drain_gpu_compute_spans_ns", None)
        if not callable(drain_fn):
            return
        try:
            spans = drain_fn(epoch=rec.epoch)
        except TypeError:
            try:
                spans = drain_fn()
            except Exception:
                return
        except Exception:
            return
        for span in spans or ():
            if isinstance(span, (tuple, list)) and len(span) == 2:
                s0, s1 = int(span[0]), int(span[1])
                if s1 > s0:
                    rec.active_compute_spans_ns.append((s0, s1))

    def record_gpu_compute_span(self, *, epoch: int, start_ns: int, end_ns: int) -> None:
        """Explicitly attach a measured CUDA-event / worker GPU execution interval to an epoch."""
        s0, s1 = int(start_ns), int(end_ns)
        if s1 <= s0:
            return
        with self._lock:
            rec = self._utterances_by_epoch.get(int(epoch))
            if rec is not None:
                rec.active_compute_spans_ns.append((s0, s1))

    def iterator_wait_spans_ns(self) -> list[tuple[int, int]]:
        """Return host-side iterator wait spans separately from GPU compute spans."""
        with self._lock:
            spans: list[tuple[int, int]] = []
            for rec in self._utterances:
                spans.extend(rec.iterator_wait_spans_ns)
            return spans

    def active_tts_compute_spans_ns(self) -> list[tuple[int, int]]:
        """Return ONLY verified GPU compute spans (never Python iterator wait intervals)."""
        if not self._tracks_tts_compute:
            return []
        with self._lock:
            spans: list[tuple[int, int]] = []
            for rec in self._utterances:
                spans.extend(rec.active_compute_spans_ns)
            return spans

    def snapshot_records(self) -> dict[str, Any]:
        live_stats = self._read_provider_stats()
        live_info = self._read_worker_info()
        with self._lock:
            return {
                "start_elapsed_ms": self._start_elapsed_ms,
                "worker_pid": self._worker_pid_observed,
                "tracks_tts_compute": self._tracks_tts_compute,
                "utterances": [u.to_dict() for u in self._utterances],
                "utterances_raw": list(self._utterances),
                "cancel_calls": list(self._cancel_calls),
                "provider_stats": self._closed_stats_snapshot or live_stats,
                "worker_info": self._closed_worker_info or live_info,
            }


class MatchedPcmReplayVoice:
    """Pure-CPU technical PCM replay VoiceProvider for render-only matched replay control.

    Replays pre-captured 48 kHz mono s16le PCM chunks (from an earlier live_concurrent pass,
    an explicit WAV file, or a deterministic synthetic technical PCM control) with ZERO GPU
    TTS compute. Strictly implements VoiceProvider including prompt epoch cancellation.
    NEVER labeled as live.
    """

    def __init__(
        self,
        *,
        turn_chunks: Sequence[Sequence[bytes]] | None = None,
        fallback_seed: int = 42,
        fallback_duration_s: float = 2.8,
        chunk_samples: int = 7_680,  # 160 ms nominal chunk size
        replay_source: str = "matched_technical_pcm_replay",
    ) -> None:
        self._turn_chunks: list[list[bytes]] = (
            [list(c) for c in turn_chunks] if turn_chunks is not None else []
        )
        self._fallback_seed = int(fallback_seed)
        self._fallback_duration_s = float(fallback_duration_s)
        self._chunk_bytes = max(BYTES_PER_SAMPLE, int(chunk_samples) * BYTES_PER_SAMPLE)
        self.replay_source = str(replay_source)
        self.is_live_tts = False
        self.is_matched_replay = True
        self.worker_pid: int | None = None

        self._lock = threading.Lock()
        self._started = False
        self._closed = False
        self._turn_idx = 0
        self._cancelled_up_to_epoch = -1
        self._cancel_events: dict[int, threading.Event] = {}

    @property
    def worker_info(self) -> dict[str, Any]:
        return {
            "backend_name": "matched_pcm_replay_control",
            "is_live_tts": False,
            "is_matched_replay": True,
            "replay_source": self.replay_source,
            "sample_rate": SAMPLE_RATE_HZ,
        }

    def start(self) -> None:
        with self._lock:
            self._started = True

    def cancel(self, *, epoch: int) -> None:
        with self._lock:
            self._cancelled_up_to_epoch = max(self._cancelled_up_to_epoch, int(epoch))
            for ep, ev in self._cancel_events.items():
                if ep <= int(epoch):
                    ev.set()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for ev in self._cancel_events.values():
                ev.set()

    def stream(self, *, text: str, epoch: int) -> Iterator[bytes]:
        ep = int(epoch)
        with self._lock:
            if not self._started or self._closed or ep <= self._cancelled_up_to_epoch:
                return iter(())
            cancel_ev = self._cancel_events.setdefault(ep, threading.Event())
            idx = self._turn_idx
            self._turn_idx += 1
            if idx < len(self._turn_chunks) and self._turn_chunks[idx]:
                chunks = list(self._turn_chunks[idx])
            else:
                pcm = generate_technical_control_pcm(
                    duration_s=self._fallback_duration_s,
                    seed=self._fallback_seed + idx * 101,
                    sample_rate=SAMPLE_RATE_HZ,
                )
                chunks = [
                    pcm[pos : pos + self._chunk_bytes]
                    for pos in range(0, len(pcm), self._chunk_bytes)
                ]

        def _gen() -> Iterator[bytes]:
            for chunk in chunks:
                with self._lock:
                    if self._closed or cancel_ev.is_set() or ep <= self._cancelled_up_to_epoch:
                        return
                if chunk:
                    yield chunk

        return _gen()


class SilentIdleVoice:
    """Pure-CPU VoiceProvider for the isolated idle control condition (zero speech/TTS)."""

    is_live_tts = False
    is_matched_replay = False
    worker_pid: int | None = None

    def __init__(self) -> None:
        self._started = False
        self._closed = False

    @property
    def worker_info(self) -> dict[str, Any]:
        return {
            "backend_name": "silent_idle_control",
            "is_live_tts": False,
            "is_matched_replay": False,
            "sample_rate": SAMPLE_RATE_HZ,
        }

    def start(self) -> None:
        self._started = True

    def stream(self, *, text: str, epoch: int) -> Iterator[bytes]:
        raise RuntimeError(
            f"SilentIdleVoice.stream(epoch={epoch}) called during idle-only control condition."
        )

    def cancel(self, *, epoch: int) -> None:
        return

    def close(self) -> None:
        self._closed = True


def _opt_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return None


def _opt_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None
