"""Public persistent single-character live Renderer (docs/v3/LIVE_SLICE.md).

Defaults to the real persistent R1 LivePortrait + WholeShotCompositor pipeline for
banana01 with in-memory JPEG encoding, while keeping both render backend and frame
encoder cleanly replaceable via dependency injection.
"""

from __future__ import annotations

from collections import deque
import hashlib
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

from v3.portrait.contracts import ControlState, SAMPLE_RATE_HZ, SAMPLES_PER_FRAME

from .contracts import (
    BackendMetadata,
    DEFAULT_HISTORY_LIMIT,
    DEFAULT_JPEG_QUALITY,
    FRAME_PERIOD_MS,
    FrameEncoder,
    FrameTiming,
    RenderBackend,
    RendererLifecycleError,
    StaleEpochError,
    TARGET_RENDER_ENCODE_P95_MS,
    TimelineError,
    distribution_stats_int,
    distribution_stats_ms,
    is_exact_int,
    validate_and_normalize_control_state,
)
from .jpeg import OpenCVJpegEncoder, validate_jpeg_bytes, validate_jpeg_quality, validate_rgb_frame
from .liveportrait import LivePortraitBackend, LivePortraitConfig

ENV_JPEG_QUALITY = "V3_LIVE_RENDER_JPEG_QUALITY"


def _resolve_jpeg_quality(jpeg_quality: int | None) -> int:
    if jpeg_quality is not None:
        return validate_jpeg_quality(jpeg_quality)
    raw = os.environ.get(ENV_JPEG_QUALITY)
    if raw is None or raw == "":
        return DEFAULT_JPEG_QUALITY
    try:
        parsed = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {ENV_JPEG_QUALITY} must be an integer in [1, 100], got {raw!r}"
        ) from exc
    return validate_jpeg_quality(parsed)


class Renderer:
    """Persistent single-character frame renderer producing complete JPEG bytes per tick.

    Shared interface (docs/v3/LIVE_SLICE.md):
      - `start()` -> warms persistent backend and caches static assets once
      - `render(*, state: ControlState, pts: int, epoch: int) -> bytes`
      - `close()` -> releases backend resources idempotently

    Thread & GPU safety:
      - All lifecycle and render calls are serialized by an internal lock.
      - For optimal CUDA-graph reuse with `torch.compile(mode="reduce-overhead")`, invoke
        `start()` and `render()` from one dedicated render worker thread (or set
        `compile_models=False` / `V3_LIVE_RENDER_COMPILE=0`). Set `strict_thread_affinity=True`
        to enforce single-thread rendering explicitly.
      - Zero per-frame disk I/O and zero offline prepass.
    """

    def __init__(
        self,
        *,
        backend: RenderBackend | None = None,
        encoder: FrameEncoder | None = None,
        config: LivePortraitConfig | None = None,
        manifest_path: Path | str | None = None,
        calibration_path: Path | str | None = None,
        device: str | None = None,
        use_fp16: bool | None = None,
        compile_models: bool | None = None,
        stamp_disclosure: bool | None = None,
        warmup_frames: int | None = None,
        jpeg_quality: int | None = None,
        history_limit: int = DEFAULT_HISTORY_LIMIT,
        strict_thread_affinity: bool = False,
        on_frame: Callable[[FrameTiming], None] | None = None,
    ) -> None:
        has_lp_overrides = any(
            v is not None
            for v in (
                config,
                manifest_path,
                calibration_path,
                device,
                use_fp16,
                compile_models,
                stamp_disclosure,
                warmup_frames,
            )
        )
        if backend is not None and has_lp_overrides:
            raise ValueError(
                "Pass either an explicit `backend` or LivePortrait config arguments, not both."
            )
        if config is not None and any(
            v is not None
            for v in (
                manifest_path,
                calibration_path,
                device,
                use_fp16,
                compile_models,
                stamp_disclosure,
                warmup_frames,
            )
        ):
            raise ValueError(
                "Pass either `config=LivePortraitConfig(...)` or individual LivePortrait overrides, not both."
            )
        if encoder is not None and jpeg_quality is not None:
            raise ValueError("Pass either an explicit `encoder` or `jpeg_quality`, not both.")
        if not is_exact_int(history_limit) or history_limit < 0:
            raise ValueError(f"history_limit must be a non-negative integer, got {history_limit!r}")

        if backend is not None:
            self._backend: RenderBackend = backend
        else:
            lp_cfg = (
                config
                if config is not None
                else LivePortraitConfig.from_env(
                    manifest_path=manifest_path,
                    calibration_path=calibration_path,
                    device=device,
                    use_fp16=use_fp16,
                    compile_models=compile_models,
                    stamp_disclosure=stamp_disclosure,
                    warmup_frames=warmup_frames,
                )
            )
            self._backend = LivePortraitBackend(lp_cfg)

        if encoder is not None:
            self._encoder: FrameEncoder = encoder
        else:
            self._encoder = OpenCVJpegEncoder(quality=_resolve_jpeg_quality(jpeg_quality))

        self._strict_thread_affinity = bool(strict_thread_affinity)
        self._on_frame = on_frame
        self._history_limit = int(history_limit)

        self._lock = threading.RLock()
        self._state = "created"  # "created" | "started" | "closed"
        self._metadata: BackendMetadata | None = None
        self._start_elapsed_ms: float | None = None
        self._start_thread_id: int | None = None
        self._render_thread_ids: set[int] = set()
        self._cross_thread_renders: int = 0

        # Epoch-local timeline tracking (persists smoothly across epoch-local pts resets).
        self._seq: int = 0
        self._current_epoch: int | None = None
        self._last_pts: int | None = None
        self._epoch_frame_index: int = 0
        self._epoch_transitions: int = 0
        self._pts_gap_events: int = 0

        # Bounded per-frame telemetry and exact lifetime counters.
        self._timings: deque[FrameTiming] = deque(maxlen=self._history_limit)
        self._last_timing: FrameTiming | None = None
        self._last_encode_done_mono_ns: int | None = None
        self._last_mono_ns: int = 0
        self._last_jpeg_digest: str | None = None
        self._distinct_adjacent_frames: int = 0
        self._identical_adjacent_frames: int = 0
        self._over_25ms_total_count: int = 0
        self._over_33_33ms_total_count: int = 0

    def __enter__(self) -> Renderer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def is_started(self) -> bool:
        return self._state == "started"

    @property
    def is_closed(self) -> bool:
        return self._state == "closed"

    @property
    def metadata(self) -> BackendMetadata | None:
        return self._metadata

    @property
    def last_timing(self) -> FrameTiming | None:
        with self._lock:
            return self._last_timing

    def recent_timings(self) -> tuple[FrameTiming, ...]:
        """Return a thread-safe snapshot of recent per-frame timing records."""
        with self._lock:
            return tuple(self._timings)

    def start(self) -> None:
        """Initialize and warm the persistent backend once (idempotent while running)."""
        with self._lock:
            if self._state == "closed":
                raise RendererLifecycleError(
                    "Renderer is closed and cannot be restarted; instantiate a new Renderer."
                )
            if self._state == "started":
                return

            t0 = time.perf_counter()
            meta = self._backend.start()
            if not isinstance(meta, BackendMetadata):
                raise RendererLifecycleError(
                    f"RenderBackend.start() must return BackendMetadata, got {type(meta).__name__}"
                )
            self._start_elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._metadata = meta
            self._start_thread_id = threading.get_ident()
            self._state = "started"

    def _validate_epoch_and_pts(self, *, pts: int, epoch: int) -> tuple[bool, int]:
        if not is_exact_int(epoch) or epoch < 0:
            raise TimelineError(f"epoch must be a non-negative integer, got {epoch!r}")
        if not is_exact_int(pts) or pts < 0:
            raise TimelineError(f"pts must be a non-negative integer, got {pts!r}")
        if pts % SAMPLES_PER_FRAME != 0:
            raise TimelineError(
                f"pts must align to {SAMPLES_PER_FRAME}-sample 30 fps ticks at {SAMPLE_RATE_HZ} Hz, "
                f"got pts={pts} (remainder {pts % SAMPLES_PER_FRAME})"
            )

        if self._current_epoch is None:
            return False, 0

        if epoch < self._current_epoch:
            raise StaleEpochError(
                f"Rejected stale epoch {epoch} (< active epoch {self._current_epoch})."
            )
        if epoch > self._current_epoch:
            # Valid epoch transition: pts resets to an epoch-local sample offset (typically 0).
            return True, 0

        # Same epoch: pts must advance strictly.
        assert self._last_pts is not None
        if pts <= self._last_pts:
            raise TimelineError(
                f"pts must strictly increase within epoch {epoch}: got {pts} after {self._last_pts}."
            )
        gap_samples = pts - (self._last_pts + SAMPLES_PER_FRAME)
        return False, gap_samples

    def render(self, *, state: ControlState, pts: int, epoch: int) -> bytes:
        """Render one full-shot frame for `[pts, pts + 1600)` at 48 kHz and return one complete JPEG."""
        with self._lock:
            if self._state == "created":
                raise RendererLifecycleError("Renderer.start() must be called before render().")
            if self._state == "closed":
                raise RendererLifecycleError("Renderer is closed and cannot render further frames.")
            assert self._metadata is not None
            meta = self._metadata

            caller_tid = threading.get_ident()
            if (
                self._strict_thread_affinity
                and self._start_thread_id is not None
                and caller_tid != self._start_thread_id
            ):
                raise RendererLifecycleError(
                    f"strict_thread_affinity=True: render() called on thread {caller_tid}, "
                    f"but Renderer was started on thread {self._start_thread_id}."
                )

            # Validate timeline & controls BEFORE mutating any state or touching the backend.
            epoch_reset, pts_gap_samples = self._validate_epoch_and_pts(pts=pts, epoch=epoch)
            bound_state = validate_and_normalize_control_state(
                state,
                metadata=meta,
                pts=pts,
                epoch=epoch,
            )

            t_call0 = time.perf_counter_ns()
            render_start_mono_ns = max(self._last_mono_ns, time.monotonic_ns())

            t_render0 = time.perf_counter_ns()
            backend_frame = self._backend.render_frame(state=bound_state, pts=pts, epoch=epoch)
            render_ns = time.perf_counter_ns() - t_render0
            render_done_mono_ns = max(render_start_mono_ns, time.monotonic_ns())

            rgb_frame = validate_rgb_frame(
                backend_frame.rgb_frame,
                expected_width=meta.output_width,
                expected_height=meta.output_height,
            )

            t_encode0 = time.perf_counter_ns()
            jpeg_bytes = self._encoder.encode(rgb_frame)
            encode_ns = time.perf_counter_ns() - t_encode0
            encode_done_mono_ns = max(render_done_mono_ns, time.monotonic_ns())
            validate_jpeg_bytes(jpeg_bytes)

            total_ns = time.perf_counter_ns() - t_call0

            # Commit timeline and telemetry state only after completed render + valid encode.
            digest_prefix = hashlib.sha256(jpeg_bytes).hexdigest()[:16]
            if self._last_jpeg_digest is None:
                distinct = True
                self._distinct_adjacent_frames += 1
            elif digest_prefix != self._last_jpeg_digest:
                distinct = True
                self._distinct_adjacent_frames += 1
            else:
                distinct = False
                self._identical_adjacent_frames += 1
            self._last_jpeg_digest = digest_prefix

            if epoch_reset:
                self._epoch_transitions += 1
                self._epoch_frame_index = 0
            elif self._current_epoch is not None:
                self._epoch_frame_index += 1
            if pts_gap_samples > 0:
                self._pts_gap_events += 1

            self._current_epoch = epoch
            self._last_pts = pts
            self._last_mono_ns = encode_done_mono_ns
            self._last_encode_done_mono_ns = encode_done_mono_ns
            self._render_thread_ids.add(caller_tid)
            if self._start_thread_id is not None and caller_tid != self._start_thread_id:
                self._cross_thread_renders += 1

            total_ms = total_ns / 1e6
            if total_ms > TARGET_RENDER_ENCODE_P95_MS:
                self._over_25ms_total_count += 1
            if total_ms > FRAME_PERIOD_MS:
                self._over_33_33ms_total_count += 1

            timing = FrameTiming(
                seq=self._seq,
                epoch=epoch,
                turn=bound_state.turn,
                pts=pts,
                end_sample=pts + SAMPLES_PER_FRAME,
                epoch_frame_index=self._epoch_frame_index,
                epoch_reset=epoch_reset,
                pts_gap_samples=pts_gap_samples,
                render_start_monotonic_ns=render_start_mono_ns,
                render_done_monotonic_ns=render_done_mono_ns,
                encode_done_monotonic_ns=encode_done_mono_ns,
                render_model_ns=int(backend_frame.render_model_ns),
                compose_ns=int(backend_frame.compose_ns),
                render_ns=int(render_ns),
                encode_ns=int(encode_ns),
                total_ns=int(total_ns),
                jpeg_bytes=len(jpeg_bytes),
                jpeg_sha256_prefix=digest_prefix,
                distinct_from_previous=distinct,
                applied_pose_deg=tuple(float(x) for x in backend_frame.applied_pose_deg),
                surface_idx=int(backend_frame.surface_idx),
                seam_l1_linear=float(backend_frame.seam_l1_linear),
                background_restoration_l1_u8=float(backend_frame.background_restoration_l1_u8),
                character_revision=meta.character_revision,
                basis_revision=meta.basis_revision,
                evidence_class=meta.evidence_class,
                synthetic_or_measured=meta.synthetic_or_measured,
                thread_id=caller_tid,
            )
            self._seq += 1
            self._last_timing = timing
            if self._history_limit > 0:
                self._timings.append(timing)

            callback = self._on_frame

        if callback is not None:
            callback(timing)

        return jpeg_bytes

    def close(self) -> None:
        """Release persistent backend resources idempotently."""
        with self._lock:
            if self._state == "closed":
                return
            self._state = "closed"
            self._backend.close()

    def stats(self) -> dict[str, Any]:
        """Return JSON-serializable timing, transport, memory, and thread summary (no raw images)."""
        with self._lock:
            samples = list(self._timings)
            render_model_ns = [s.render_model_ns for s in samples]
            compose_ns = [s.compose_ns for s in samples]
            render_ns = [s.render_ns for s in samples]
            encode_ns = [s.encode_ns for s in samples]
            total_ns = [s.total_ns for s in samples]
            jpeg_sizes = [s.jpeg_bytes for s in samples]
            frame_intervals_ns = [
                samples[i].encode_done_monotonic_ns - samples[i - 1].encode_done_monotonic_ns
                for i in range(1, len(samples))
            ]

            return {
                "state": self._state,
                "startup_ms": round(self._start_elapsed_ms, 3) if self._start_elapsed_ms is not None else None,
                "metadata": self._metadata.to_dict() if self._metadata is not None else None,
                "transport": {
                    "codec": getattr(self._encoder, "encoding", "jpeg"),
                    "encoder_backend": getattr(self._encoder, "backend_name", type(self._encoder).__name__),
                    "quality": getattr(self._encoder, "quality", None),
                    "nvenc_qualified": False,
                    "note": "JPEG is a local measurement transport; does not qualify NVENC.",
                },
                "frames": {
                    "total_frames": self._seq,
                    "retained_history_frames": len(samples),
                    "history_limit": self._history_limit,
                    "distinct_adjacent_frames": self._distinct_adjacent_frames,
                    "identical_adjacent_frames": self._identical_adjacent_frames,
                    "epoch_transitions": self._epoch_transitions,
                    "current_epoch": self._current_epoch,
                    "last_pts": self._last_pts,
                    "pts_gap_events": self._pts_gap_events,
                    "over_25ms_total_count": self._over_25ms_total_count,
                    "over_33_33ms_total_count": self._over_33_33ms_total_count,
                },
                "timing_ms": {
                    "render_model_ms": distribution_stats_ms(render_model_ns),
                    "compose_ms": distribution_stats_ms(compose_ns),
                    "render_ms": distribution_stats_ms(render_ns),
                    "encode_ms": distribution_stats_ms(encode_ns),
                    "total_ms": distribution_stats_ms(total_ns),
                    "frame_interval_ms": distribution_stats_ms(frame_intervals_ns),
                },
                "jpeg_bytes": distribution_stats_int(jpeg_sizes),
                "targets_ms": {
                    "render_through_encode_p95_target_ms": TARGET_RENDER_ENCODE_P95_MS,
                    "frame_period_30fps_ms": round(FRAME_PERIOD_MS, 3),
                },
                "memory_mib": self._backend.memory_stats_mib(),
                "threading": {
                    "strict_thread_affinity": self._strict_thread_affinity,
                    "start_thread_id": self._start_thread_id,
                    "distinct_render_threads": len(self._render_thread_ids),
                    "cross_thread_renders": self._cross_thread_renders,
                },
            }

    def trace_events(
        self,
        *,
        run: str = "live_slice",
        session: str = "live_render",
    ) -> list[dict[str, Any]]:
        """Export retained frame timings as canonical V3 schema event dicts (no raw media)."""
        with self._lock:
            samples = list(self._timings)
            enc_codec = getattr(self._encoder, "encoding", "jpeg")
            enc_backend = getattr(self._encoder, "backend_name", type(self._encoder).__name__)

        events: list[dict[str, Any]] = []
        seq = 0
        for item in samples:
            turn_str = f"turn-{item.turn}"
            if item.epoch_reset:
                events.append(
                    {
                        "schema_version": 1,
                        "run": run,
                        "session": session,
                        "turn": turn_str,
                        "epoch": item.epoch,
                        "sequence": seq,
                        "event": "epoch.advance",
                        "clock_id": "host-monotonic",
                        "monotonic_ns": item.render_start_monotonic_ns,
                        "trace_kind": item.synthetic_or_measured,
                        "outcome": "ok",
                        "character_revision": item.character_revision,
                        "basis_revision": item.basis_revision,
                        "metadata": {
                            "epoch_reset": True,
                            "new_epoch_first_pts": item.pts,
                        },
                    }
                )
                seq += 1

            events.append(
                {
                    "schema_version": 1,
                    "run": run,
                    "session": session,
                    "turn": turn_str,
                    "epoch": item.epoch,
                    "sequence": seq,
                    "event": "video.frame_encoded",
                    "clock_id": "host-monotonic",
                    "monotonic_ns": item.encode_done_monotonic_ns,
                    "trace_kind": item.synthetic_or_measured,
                    "outcome": "ok",
                    "first_sample": item.pts,
                    "end_sample": item.end_sample,
                    "sample_rate": SAMPLE_RATE_HZ,
                    "valid_samples": SAMPLES_PER_FRAME,
                    "kind": "video_frame",
                    "media_pts": item.pts,
                    "frame_id": item.epoch_frame_index,
                    "service_ns": item.total_ns,
                    "uncertainty_ns": 0,
                    "character_revision": item.character_revision,
                    "basis_revision": item.basis_revision,
                    "metadata": {
                        "global_frame_seq": item.seq,
                        "epoch_reset": item.epoch_reset,
                        "pts_gap_samples": item.pts_gap_samples,
                        "render_model_ns": item.render_model_ns,
                        "compose_ns": item.compose_ns,
                        "render_ns": item.render_ns,
                        "encode_ns": item.encode_ns,
                        "total_ns": item.total_ns,
                        "jpeg_bytes": item.jpeg_bytes,
                        "jpeg_sha256_prefix": item.jpeg_sha256_prefix,
                        "distinct_from_previous": item.distinct_from_previous,
                        "applied_pose_deg": list(item.applied_pose_deg),
                        "surface_idx": item.surface_idx,
                        "seam_l1_linear": round(item.seam_l1_linear, 6),
                        "background_restoration_l1_u8": round(item.background_restoration_l1_u8, 6),
                        "evidence_class": item.evidence_class,
                        "transport_codec": enc_codec,
                        "encoder_backend": enc_backend,
                        "nvenc_qualified": False,
                    },
                }
            )
            seq += 1

        return events


__all__ = [
    "ENV_JPEG_QUALITY",
    "Renderer",
]
