"""R1 parent client hosting the persistent separate R2 speech interpreter over bounded local IPC.

Implements the binding v3.live_voice.Voice interface from docs/v3/LIVE_SLICE.md:
- Voice() defaults to the real pinned dots streaming backend in the separate R2 interpreter
  using the existing paired technical synthetic prompt (never loading a user voice by default).
- start() launches the persistent worker, verifies artifacts/policy, warms the backend,
  and completes the READY handshake.
- stream(*, text: str, epoch: int) yields contiguous mono signed 16-bit little-endian
  48000 Hz PCM bytes incrementally until EOF with credit-based backpressure.
- cancel(*, epoch: int) from another thread immediately unblocks stream(), drops unread
  buffered PCM, cancels the worker without draining finish_text(), and fences stale epochs.
- close() tears down the worker, pipes, and helper threads cleanly and idempotently.

Pure standard library so importing v3.live_voice stays CPU-safe in R1 environments.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Iterator, Literal, Sequence

from v3 import REPO_ROOT
from v3.live_voice.config import (
    DEFAULT_DOTS_MODEL_DIR,
    DEFAULT_DOTS_SRC_DIR,
    DEFAULT_MAX_BUFFERED_SAMPLES,
    DEFAULT_MAX_FRAME_SAMPLES,
    DEFAULT_R2_PYTHON,
    PCM_CHANNELS,
    PCM_SAMPLE_RATE,
    PCM_SAMPLE_WIDTH_BYTES,
    REQUIRED_DOTS_MODEL_FILES,
    VerifiedVoicePrompt,
    VoicePromptConfig,
    resolve_interpreter_path,
    resolve_repo_path,
    technical_synthetic_prompt_config,
    verify_voice_prompt_policy,
)
from v3.live_voice.errors import (
    ProtocolError,
    VoiceBusyError,
    VoiceClosedError,
    VoiceError,
    VoiceStartupError,
    VoiceTimeoutError,
    VoiceWorkerError,
)
from v3.live_voice.protocol import (
    CMD_CANCEL,
    CMD_CREDIT,
    CMD_INIT,
    CMD_SHUTDOWN,
    CMD_START_UTTERANCE,
    EVT_CANCELLED,
    EVT_EOF,
    EVT_ERROR,
    EVT_PCM,
    EVT_READY,
    EVT_SHUTDOWN_ACK,
    MAX_PCM_FRAME_SAMPLES,
    MAX_TEXT_UTF8_BYTES,
    PROTOCOL_VERSION,
    PcmChunkFrame,
    read_frame,
    write_json_frame,
)

VoiceBackendMode = Literal["dots", "synthetic_fixture", "synthetic_stub"]

_STDERR_RING_MAX_LINES = 64
_STDERR_LINE_MAX_CHARS = 256


def _validate_epoch(epoch: Any) -> int:
    if isinstance(epoch, bool) or not isinstance(epoch, int):
        raise TypeError(f"epoch must be an int, got {type(epoch).__name__}.")
    if epoch < 0:
        raise ValueError(f"epoch must be non-negative, got {epoch}.")
    return epoch


def _validate_text(text: Any) -> str:
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}.")
    encoded_len = len(text.encode("utf-8"))
    if encoded_len > MAX_TEXT_UTF8_BYTES:
        raise ValueError(
            f"text exceeds maximum IPC length ({encoded_len} > {MAX_TEXT_UTF8_BYTES} UTF-8 bytes)."
        )
    return text


@dataclass
class _UtteranceState:
    epoch: int
    turn_id: str
    started_monotonic_ns: int
    queue: deque[PcmChunkFrame] = field(default_factory=deque)
    queued_samples: int = 0
    expected_next_sample: int = 0
    yielded_samples: int = 0
    yielded_chunks: int = 0
    tail_samples: int = 0
    first_chunk_ns: int | None = None
    worker_eof: bool = False
    eof_delivered: bool = False
    cancelled: bool = False
    error: BaseException | None = None
    eof_detail: dict[str, Any] | None = None


class _UtteranceStream(Iterator[bytes]):
    """Concrete iterator for one streaming utterance; supports close() even before first next()."""

    def __init__(self, voice: "Voice", state: _UtteranceState) -> None:
        self._voice = voice
        self._state = state
        self._done = False

    def __iter__(self) -> "_UtteranceStream":
        return self

    def __enter__(self) -> "_UtteranceStream":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __next__(self) -> bytes:
        if self._done:
            raise StopIteration
        try:
            return self._voice._next_chunk_for_utterance(self._state)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._done:
            return
        self._done = True
        self._voice._finalize_utterance_stream(self._state)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class _PrivacySafeTraceWriter:
    """Append-only JSONL trace writer recording timing and sample counts without text or audio."""

    def __init__(self, path: Path, *, session_id: str) -> None:
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._session_id = session_id
        self._lock = threading.Lock()
        self._seq = 0
        self._fp = self._path.open("w", encoding="utf-8")

    def write(
        self,
        *,
        event: str,
        epoch: int | None,
        turn: str,
        trace_kind: str,
        outcome: str = "ok",
        first_sample: int | None = None,
        end_sample: int | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            if self._fp.closed:
                return
            row = {
                "record_type": "event",
                "session": self._session_id,
                "turn": turn,
                "epoch": epoch,
                "seq": self._seq,
                "event": event,
                "clock_id": "host-monotonic",
                "monotonic_ns": time.monotonic_ns(),
                "sample_rate": PCM_SAMPLE_RATE,
                "first_sample": first_sample,
                "end_sample": end_sample,
                "trace_kind": trace_kind,
                "outcome": outcome,
                "detail": detail or {},
            }
            self._seq += 1
            self._fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            self._fp.flush()

    def close(self) -> None:
        with self._lock:
            if not self._fp.closed:
                self._fp.close()


class Voice:
    """Persistent R2 speech provider exposing incremental 48 kHz mono s16le PCM to R1."""

    def __init__(
        self,
        *,
        backend: VoiceBackendMode = "dots",
        python_executable: str | Path | None = None,
        repo_root: str | Path | None = None,
        dots_model_dir: str | Path | None = None,
        dots_src_dir: str | Path | None = None,
        precision: str = "bfloat16",
        optimize: bool = False,
        seed: int = 42,
        max_generate_length: int = 500,
        max_sequence_length: int = 2048,
        voice_prompt: VoicePromptConfig | None = None,
        max_buffered_samples: int = DEFAULT_MAX_BUFFERED_SAMPLES,
        max_frame_samples: int = DEFAULT_MAX_FRAME_SAMPLES,
        startup_timeout_s: float = 180.0,
        cancel_timeout_s: float = 5.0,
        close_timeout_s: float = 5.0,
        chunk_timeout_s: float | None = None,
        warmup_enabled: bool = True,
        trace_path: str | Path | None = None,
        session_id: str = "live-voice",
        worker_command: Sequence[str] | None = None,
        fixture_sample_rate: int = PCM_SAMPLE_RATE,
        fixture_step_sleep_s: float = 0.0,
    ) -> None:
        if backend not in ("dots", "synthetic_fixture", "synthetic_stub"):
            raise ValueError(
                f"Unsupported backend={backend!r}; expected 'dots', 'synthetic_fixture', or 'synthetic_stub'."
            )
        if worker_command is not None and backend != "synthetic_stub":
            raise ValueError(
                "Custom worker_command is only permitted when backend='synthetic_stub'."
            )
        if backend == "synthetic_stub" and not worker_command:
            raise ValueError(
                "backend='synthetic_stub' requires an explicit worker_command."
            )
        if max_buffered_samples <= 0:
            raise ValueError(f"max_buffered_samples must be positive, got {max_buffered_samples}.")
        if max_frame_samples <= 0 or max_frame_samples > MAX_PCM_FRAME_SAMPLES:
            raise ValueError(
                f"max_frame_samples must be in [1, {MAX_PCM_FRAME_SAMPLES}], got {max_frame_samples}."
            )
        if startup_timeout_s <= 0 or cancel_timeout_s <= 0 or close_timeout_s <= 0:
            raise ValueError("Timeouts must be positive.")
        if chunk_timeout_s is not None and chunk_timeout_s <= 0:
            raise ValueError("chunk_timeout_s must be positive when set.")

        self._backend: VoiceBackendMode = backend
        self._repo_root: Path = (
            REPO_ROOT if repo_root is None else Path(repo_root).expanduser().resolve()
        )
        self._python_executable: Path | None = (
            None
            if backend == "synthetic_stub"
            else resolve_interpreter_path(
                DEFAULT_R2_PYTHON if python_executable is None else python_executable,
                repo_root=self._repo_root,
            )
        )
        self._dots_model_dir: Path = resolve_repo_path(
            DEFAULT_DOTS_MODEL_DIR if dots_model_dir is None else dots_model_dir,
            repo_root=self._repo_root,
        )
        self._dots_src_dir: Path = resolve_repo_path(
            DEFAULT_DOTS_SRC_DIR if dots_src_dir is None else dots_src_dir,
            repo_root=self._repo_root,
        )
        self._precision = str(precision)
        self._optimize = bool(optimize)
        self._seed = int(seed)
        self._max_generate_length = int(max_generate_length)
        self._max_sequence_length = int(max_sequence_length)
        self._voice_prompt_config: VoicePromptConfig | None = voice_prompt
        self._verified_prompt: VerifiedVoicePrompt | None = None

        self._max_buffered_samples: int = int(max_buffered_samples)
        self._max_frame_samples: int = min(int(max_frame_samples), self._max_buffered_samples)
        self._startup_timeout_s: float = float(startup_timeout_s)
        self._cancel_timeout_s: float = float(cancel_timeout_s)
        self._close_timeout_s: float = float(close_timeout_s)
        self._chunk_timeout_s: float | None = (
            None if chunk_timeout_s is None else float(chunk_timeout_s)
        )
        self._warmup_enabled: bool = bool(warmup_enabled)
        self._session_id: str = str(session_id)
        self._worker_command: tuple[str, ...] | None = (
            tuple(str(x) for x in worker_command) if worker_command is not None else None
        )
        self._fixture_sample_rate: int = int(fixture_sample_rate)
        self._fixture_step_sleep_s: float = float(fixture_step_sleep_s)

        self._trace: _PrivacySafeTraceWriter | None = (
            _PrivacySafeTraceWriter(Path(trace_path), session_id=self._session_id)
            if trace_path is not None
            else None
        )
        self._trace_kind: str = "measured" if backend == "dots" else "synthetic"

        # Lock hierarchy: ALWAYS _write_lock BEFORE _lock; NEVER _lock BEFORE _write_lock.
        self._write_lock = threading.Lock()
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._stderr_lock = threading.Lock()

        self._proc: subprocess.Popen[bytes] | None = None
        self._ctrl_w: int | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_tail: deque[str] = deque(maxlen=_STDERR_RING_MAX_LINES)

        self._started: bool = False
        self._closed: bool = False
        self._ready_received: bool = False
        self._ready_info: dict[str, Any] | None = None
        self._startup_error: BaseException | None = None
        self._worker_dead: bool = False
        self._worker_error: BaseException | None = None

        self._active: _UtteranceState | None = None
        self._worker_busy_epoch: int | None = None
        self._highest_started_epoch: int = -1
        self._cancelled_up_to_epoch: int = -1
        self._turn_counter: int = 0

        # Telemetry counters (never containing raw text or audio)
        self._utterances_started: int = 0
        self._utterances_completed: int = 0
        self._utterances_cancelled: int = 0
        self._stale_epochs_rejected: int = 0
        self._stale_cancels_rejected: int = 0
        self._stale_chunks_dropped: int = 0
        self._total_samples_yielded: int = 0
        self._last_utterance_metrics: dict[str, Any] | None = None

    def __enter__(self) -> "Voice":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def is_started(self) -> bool:
        with self._lock:
            return self._started and not self._closed and not self._worker_dead

    @property
    def worker_pid(self) -> int | None:
        with self._lock:
            return None if self._proc is None else self._proc.pid

    @property
    def python_executable(self) -> Path | None:
        """Return the configured worker Python interpreter path with symlinks preserved."""
        return self._python_executable

    @property
    def worker_info(self) -> dict[str, Any]:
        """Return read-only metadata reported by the persistent worker at READY."""
        with self._lock:
            return dict(self._ready_info) if self._ready_info is not None else {}

    @property
    def stats(self) -> dict[str, Any]:
        """Return sanitized runtime counters and last-utterance timing summary."""
        with self._lock:
            return {
                "backend": self._backend,
                "trace_kind": self._trace_kind,
                "started": self._started,
                "closed": self._closed,
                "worker_dead": self._worker_dead,
                "worker_pid": None if self._proc is None else self._proc.pid,
                "sample_rate": PCM_SAMPLE_RATE,
                "channels": PCM_CHANNELS,
                "sample_width_bytes": PCM_SAMPLE_WIDTH_BYTES,
                "max_buffered_samples": self._max_buffered_samples,
                "max_frame_samples": self._max_frame_samples,
                "utterances_started": self._utterances_started,
                "utterances_completed": self._utterances_completed,
                "utterances_cancelled": self._utterances_cancelled,
                "stale_epochs_rejected": self._stale_epochs_rejected,
                "stale_cancels_rejected": self._stale_cancels_rejected,
                "stale_chunks_dropped": self._stale_chunks_dropped,
                "total_samples_yielded": self._total_samples_yielded,
                "last_utterance_metrics": (
                    dict(self._last_utterance_metrics)
                    if self._last_utterance_metrics is not None
                    else None
                ),
            }

    def _emit_trace(
        self,
        *,
        event: str,
        epoch: int | None = None,
        turn: str = "lifecycle",
        outcome: str = "ok",
        first_sample: int | None = None,
        end_sample: int | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        if self._trace is not None:
            self._trace.write(
                event=event,
                epoch=epoch,
                turn=turn,
                trace_kind=self._trace_kind,
                outcome=outcome,
                first_sample=first_sample,
                end_sample=end_sample,
                detail=detail,
            )

    def _stderr_summary(self) -> str:
        with self._stderr_lock:
            if not self._stderr_tail:
                return ""
            return " | ".join(self._stderr_tail)

    def _preflight_before_spawn(self) -> VerifiedVoicePrompt | None:
        if self._backend == "synthetic_stub":
            return None

        assert self._python_executable is not None
        if not self._python_executable.is_file() or not os.access(
            self._python_executable, os.X_OK
        ):
            raise VoiceStartupError(
                f"R2 Python interpreter not found or not executable: {self._python_executable}. "
                "Provision v3/.local/r2/.venv per v3/live_voice/README.md."
            )

        if self._backend == "synthetic_fixture":
            if self._voice_prompt_config is not None:
                return verify_voice_prompt_policy(
                    self._voice_prompt_config, repo_root=self._repo_root
                )
            return None

        # Default real dots mode: strictly enforce technical synthetic prompt (or explicit
        # authorized custom prompt) and pinned model/source presence before spawning R2.
        prompt_cfg = (
            technical_synthetic_prompt_config(self._repo_root)
            if self._voice_prompt_config is None
            else self._voice_prompt_config
        )
        verified_prompt = verify_voice_prompt_policy(prompt_cfg, repo_root=self._repo_root)

        if not self._dots_model_dir.is_dir():
            raise VoiceStartupError(
                f"Pinned dots model directory not found: {self._dots_model_dir}. "
                "Stage verified dots-studio/dots.tts-mf-2steps-stts under v3/.local/r2/models/."
            )
        missing_model = [
            fname
            for fname in REQUIRED_DOTS_MODEL_FILES
            if not (self._dots_model_dir / fname).is_file()
        ]
        if missing_model:
            raise VoiceStartupError(
                f"Pinned dots model directory {self._dots_model_dir} is missing required files: "
                f"{missing_model}"
            )
        if not (self._dots_src_dir / "dots_tts").is_dir():
            raise VoiceStartupError(
                f"Pinned dots_tts runtime source not found at: {self._dots_src_dir}. "
                "Stage verified commit 4cf7d6b13f42066f97784e7d7cf2a9ed5f956997 under v3/.local/r2/src/."
            )
        return verified_prompt

    def start(self) -> None:
        """Launch the persistent R2 worker, load & warm the backend, and await READY."""
        with self._lock:
            if self._closed:
                raise VoiceClosedError("Cannot start() a Voice instance after close().")
            if self._started:
                if self._worker_dead:
                    err = self._worker_error or VoiceWorkerError("Voice worker is no longer running.")
                    raise VoiceStartupError(f"Voice worker already failed: {err}") from err
                return

        verified_prompt = self._preflight_before_spawn()
        self._verified_prompt = verified_prompt

        ctrl_r, ctrl_w = os.pipe()
        data_r, data_w = os.pipe()
        child_fds_closed = False

        try:
            if self._backend == "synthetic_stub":
                assert self._worker_command is not None
                cmd = [
                    *self._worker_command,
                    "--ctrl-fd",
                    str(ctrl_r),
                    "--data-fd",
                    str(data_w),
                ]
            else:
                assert self._python_executable is not None
                cmd = [
                    str(self._python_executable),
                    "-u",
                    "-m",
                    "v3.live_voice.worker",
                    "--ctrl-fd",
                    str(ctrl_r),
                    "--data-fd",
                    str(data_w),
                ]

            env = dict(os.environ)
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            # Ensure repository root is importable regardless of caller cwd.
            existing_pp = env.get("PYTHONPATH", "")
            repo_str = str(self._repo_root)
            if repo_str not in existing_pp.split(os.pathsep):
                env["PYTHONPATH"] = (
                    f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str
                )

            proc = subprocess.Popen(
                cmd,
                cwd=str(self._repo_root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                close_fds=True,
                pass_fds=(ctrl_r, data_w),
            )
        except Exception as exc:
            for fd in (ctrl_r, ctrl_w, data_r, data_w):
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise VoiceStartupError(f"Failed to launch R2 voice worker: {exc}") from exc

        # Close child ends immediately in parent so worker exit delivers EOF cleanly.
        for fd in (ctrl_r, data_w):
            try:
                os.close(fd)
            except OSError:
                pass
        child_fds_closed = True
        assert child_fds_closed

        with self._write_lock:
            with self._lock:
                self._proc = proc
                self._ctrl_w = ctrl_w
                self._ready_received = False
                self._ready_info = None
                self._startup_error = None
                self._worker_dead = False
                self._worker_error = None
                self._stderr_tail.clear()

        self._stderr_thread = threading.Thread(
            target=self._drain_stderr_loop,
            args=(proc,),
            name=f"v3-live-voice-stderr-{proc.pid}",
            daemon=True,
        )
        self._stderr_thread.start()

        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            args=(data_r,),
            name=f"v3-live-voice-ipc-{proc.pid}",
            daemon=True,
        )
        self._reader_thread.start()

        # Send private CMD_INIT over ctrl pipe (never putting transcripts on argv).
        init_payload: dict[str, Any] = {
            "protocol_version": PROTOCOL_VERSION,
            "backend": self._backend,
            "session_id": self._session_id,
            "repo_root": str(self._repo_root),
            "dots_model_dir": str(self._dots_model_dir),
            "dots_src_dir": str(self._dots_src_dir),
            "precision": self._precision,
            "optimize": self._optimize,
            "seed": self._seed,
            "max_generate_length": self._max_generate_length,
            "max_sequence_length": self._max_sequence_length,
            "max_frame_samples": self._max_frame_samples,
            "max_buffered_samples": self._max_buffered_samples,
            "warmup_enabled": self._warmup_enabled,
            "fixture_sample_rate": self._fixture_sample_rate,
            "fixture_step_sleep_s": self._fixture_step_sleep_s,
            "prompt": (
                None
                if verified_prompt is None
                else {
                    "audio_path": str(verified_prompt.audio_path),
                    "transcript": verified_prompt.transcript,
                    "provenance": verified_prompt.provenance,
                    "expected_sha256": verified_prompt.sha256,
                    "template_name": verified_prompt.template_name,
                }
            ),
        }

        try:
            with self._write_lock:
                if self._ctrl_w is None:
                    raise VoiceStartupError("Control pipe closed before CMD_INIT.")
                write_json_frame(self._ctrl_w, CMD_INIT, init_payload)
        except Exception as exc:
            self._teardown_worker_process(reason="init_write_failed")
            stderr_msg = self._stderr_summary()
            suffix = f" Worker stderr: {stderr_msg}" if stderr_msg else ""
            raise VoiceStartupError(f"Failed to send init handshake to worker: {exc}.{suffix}") from exc

        # Wait for EVT_READY or failure / timeout.
        deadline = time.monotonic() + self._startup_timeout_s
        with self._lock:
            while not self._ready_received and self._startup_error is None and not self._worker_dead and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cv.wait(timeout=remaining)

            ready_ok = self._ready_received and self._startup_error is None and not self._worker_dead and not self._closed
            startup_err = self._startup_error or self._worker_error
            ready_info = dict(self._ready_info) if self._ready_info is not None else None
            was_closed = self._closed

        if not ready_ok:
            self._teardown_worker_process(reason="startup_failed")
            stderr_msg = self._stderr_summary()
            suffix = f" Worker stderr: {stderr_msg}" if stderr_msg else ""
            if was_closed:
                raise VoiceClosedError("Voice was closed during startup.")
            if startup_err is not None:
                if isinstance(startup_err, VoiceStartupError):
                    raise startup_err
                raise VoiceStartupError(f"Voice worker failed during startup: {startup_err}.{suffix}") from startup_err
            raise VoiceTimeoutError(
                f"Timed out after {self._startup_timeout_s:.1f}s waiting for R2 voice worker READY.{suffix}"
            )

        assert ready_info is not None
        # Validate worker PCM contract strictly.
        if (
            int(ready_info.get("sample_rate", -1)) != PCM_SAMPLE_RATE
            or int(ready_info.get("channels", -1)) != PCM_CHANNELS
            or int(ready_info.get("sample_width_bytes", -1)) != PCM_SAMPLE_WIDTH_BYTES
        ):
            self._teardown_worker_process(reason="incompatible_ready_format")
            raise VoiceStartupError(
                "Worker reported incompatible PCM format at READY: "
                f"sample_rate={ready_info.get('sample_rate')}, "
                f"channels={ready_info.get('channels')}, "
                f"sample_width_bytes={ready_info.get('sample_width_bytes')} "
                f"(required {PCM_SAMPLE_RATE} Hz, {PCM_CHANNELS} ch, {PCM_SAMPLE_WIDTH_BYTES} B)."
            )

        with self._lock:
            self._started = True
            if ready_info.get("trace_kind") in ("measured", "measured_model"):
                self._trace_kind = "measured"
            else:
                self._trace_kind = "synthetic"

        self._emit_trace(
            event="voice_ready",
            epoch=None,
            detail={
                "worker_pid": ready_info.get("pid"),
                "backend_name": ready_info.get("backend_name"),
                "prompt_provenance": ready_info.get("prompt_provenance"),
                "prompt_audio_sha256": ready_info.get("prompt_audio_sha256"),
                "load_elapsed_ms": ready_info.get("load_elapsed_ms"),
                "warmup_elapsed_ms": ready_info.get("warmup_elapsed_ms"),
            },
        )

    def stream(self, *, text: str, epoch: int) -> Iterator[bytes]:
        """Yield contiguous mono signed 16-bit LE 48000 Hz PCM bytes incrementally until EOF."""
        text_val = _validate_text(text)
        epoch_val = _validate_epoch(epoch)

        with self._lock:
            if self._closed:
                raise VoiceClosedError("Cannot stream() on a closed Voice instance.")
            if not self._started:
                raise VoiceClosedError("Voice.start() must be called before stream().")
            if self._worker_dead:
                err = self._worker_error or VoiceWorkerError("Voice worker has exited.")
                raise VoiceWorkerError(f"Voice worker is unavailable: {err}") from err

            # Fence stale or already-cancelled epochs without disturbing any active newer epoch.
            if epoch_val <= self._cancelled_up_to_epoch or epoch_val <= self._highest_started_epoch:
                self._stale_epochs_rejected += 1
                self._emit_trace(
                    event="stale_epoch_rejected",
                    epoch=epoch_val,
                    outcome="rejected_stale",
                    detail={
                        "highest_started_epoch": self._highest_started_epoch,
                        "cancelled_up_to_epoch": self._cancelled_up_to_epoch,
                    },
                )
                return iter(())

            # Enforce single active utterance: concurrent uncancelled stream fails explicitly.
            if self._active is not None and not self._active.cancelled:
                raise VoiceBusyError(
                    f"Only one active utterance is allowed (active epoch={self._active.epoch}, "
                    f"requested epoch={epoch_val})."
                )

            # Wait briefly if a previously cancelled utterance is finishing teardown on the worker.
            deadline = time.monotonic() + self._cancel_timeout_s
            while (
                (self._worker_busy_epoch is not None or self._active is not None)
                and not self._closed
                and not self._worker_dead
                and epoch_val > self._cancelled_up_to_epoch
            ):
                if self._active is not None and not self._active.cancelled:
                    raise VoiceBusyError(
                        f"Only one active utterance is allowed (active epoch={self._active.epoch})."
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise VoiceTimeoutError(
                        f"Timed out after {self._cancel_timeout_s:.1f}s waiting for prior "
                        f"cancelled utterance (epoch={self._worker_busy_epoch}) to finish worker teardown."
                    )
                self._cv.wait(timeout=remaining)

            if self._closed:
                raise VoiceClosedError("Voice was closed while waiting to start stream().")
            if self._worker_dead:
                err = self._worker_error or VoiceWorkerError("Voice worker exited during teardown.")
                raise VoiceWorkerError(f"Voice worker is unavailable: {err}") from err
            if epoch_val <= self._cancelled_up_to_epoch or epoch_val <= self._highest_started_epoch:
                self._stale_epochs_rejected += 1
                self._emit_trace(
                    event="stale_epoch_rejected",
                    epoch=epoch_val,
                    outcome="rejected_stale",
                )
                return iter(())

            self._turn_counter += 1
            turn_id = f"turn_{self._turn_counter:04d}_e{epoch_val}"
            self._highest_started_epoch = epoch_val

            # Whitespace-only input completes immediately with zero audio.
            if not text_val.strip():
                self._emit_trace(
                    event="utterance_empty_eof",
                    epoch=epoch_val,
                    turn=turn_id,
                    detail={"text_char_len": len(text_val)},
                )
                return iter(())

            state = _UtteranceState(
                epoch=epoch_val,
                turn_id=turn_id,
                started_monotonic_ns=time.monotonic_ns(),
            )
            self._active = state
            self._worker_busy_epoch = epoch_val
            self._utterances_started += 1

        # Acquire _write_lock BEFORE _lock so CMD_START_UTTERANCE can never be reordered
        # after a racing CMD_CANCEL for the same epoch.
        send_error: BaseException | None = None
        cancelled_before_send = False
        with self._write_lock:
            with self._lock:
                if state.cancelled or self._closed:
                    cancelled_before_send = True
                    if self._active is state:
                        self._active = None
                    if self._worker_busy_epoch == epoch_val:
                        self._worker_busy_epoch = None
                    self._cv.notify_all()
                elif self._worker_dead or self._ctrl_w is None:
                    if self._active is state:
                        self._active = None
                    if self._worker_busy_epoch == epoch_val:
                        self._worker_busy_epoch = None
                    self._cv.notify_all()
                    send_error = self._worker_error or VoiceWorkerError(
                        "Voice worker control pipe is closed."
                    )
                else:
                    ctrl_fd = self._ctrl_w
            if not cancelled_before_send and send_error is None:
                try:
                    write_json_frame(
                        ctrl_fd,
                        CMD_START_UTTERANCE,
                        {
                            "epoch": epoch_val,
                            "turn_id": turn_id,
                            "text": text_val,
                            "initial_credit_samples": self._max_buffered_samples,
                        },
                    )
                except OSError as exc:
                    send_error = VoiceWorkerError(
                        f"Failed to send start_utterance for epoch={epoch_val}: {exc}"
                    )
                    with self._lock:
                        if self._active is state:
                            self._active = None
                        if self._worker_busy_epoch == epoch_val:
                            self._worker_busy_epoch = None
                        self._worker_dead = True
                        self._worker_error = send_error
                        self._cv.notify_all()

        if send_error is not None:
            raise send_error
        if cancelled_before_send:
            return iter(())

        self._emit_trace(
            event="utterance_start",
            epoch=epoch_val,
            turn=turn_id,
            detail={
                "text_char_len": len(text_val),
                "initial_credit_samples": self._max_buffered_samples,
            },
        )
        return _UtteranceStream(self, state)

    def _next_chunk_for_utterance(self, state: _UtteranceState) -> bytes:
        chunk: PcmChunkFrame | None = None
        err_to_raise: BaseException | None = None
        eof_now = False
        cancelled_now = False

        deadline = (
            None
            if self._chunk_timeout_s is None
            else time.monotonic() + self._chunk_timeout_s
        )
        with self._lock:
            while True:
                if state.cancelled or self._closed:
                    cancelled_now = True
                    break
                if isinstance(state.error, ProtocolError):
                    err_to_raise = state.error
                    break
                if state.queue:
                    chunk = state.queue.popleft()
                    state.queued_samples -= chunk.num_samples
                    if state.first_chunk_ns is None:
                        state.first_chunk_ns = time.monotonic_ns()
                    state.yielded_samples += chunk.num_samples
                    state.yielded_chunks += 1
                    if chunk.from_finish:
                        state.tail_samples += chunk.num_samples
                    self._total_samples_yielded += chunk.num_samples
                    break
                if state.error is not None:
                    err_to_raise = state.error
                    break
                if state.worker_eof:
                    eof_now = True
                    state.eof_delivered = True
                    self._utterances_completed += 1
                    self._last_utterance_metrics = self._build_utterance_metrics(
                        state, outcome="completed"
                    )
                    break
                if self._worker_dead:
                    err_to_raise = self._worker_error or VoiceWorkerError(
                        "Voice worker exited unexpectedly before EOF."
                    )
                    break

                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        err_to_raise = VoiceTimeoutError(
                            f"Timed out after {self._chunk_timeout_s:.2f}s waiting for PCM "
                            f"in epoch={state.epoch}."
                        )
                        break
                    self._cv.wait(timeout=remaining)
                else:
                    self._cv.wait()

        if cancelled_now:
            raise StopIteration
        if err_to_raise is not None:
            if isinstance(err_to_raise, VoiceTimeoutError):
                self._cancel_internal(state.epoch, reason="chunk_timeout")
            raise err_to_raise
        if eof_now:
            self._emit_trace(
                event="utterance_eof",
                epoch=state.epoch,
                turn=state.turn_id,
                first_sample=0,
                end_sample=state.yielded_samples,
                detail={
                    "yielded_chunks": state.yielded_chunks,
                    "tail_samples": state.tail_samples,
                },
            )
            raise StopIteration

        assert chunk is not None
        # Replenish worker credit immediately after popping from our bounded queue
        # so total unread (in-pipe + parent queue) never exceeds max_buffered_samples.
        self._send_credit_best_effort(state, chunk.num_samples)

        self._emit_trace(
            event="pcm_chunk",
            epoch=state.epoch,
            turn=state.turn_id,
            first_sample=chunk.first_sample,
            end_sample=chunk.end_sample,
            detail={
                "num_samples": chunk.num_samples,
                "from_finish": chunk.from_finish,
                "is_useful_speech": chunk.is_useful_speech,
            },
        )
        return chunk.pcm

    def _finalize_utterance_stream(self, state: _UtteranceState) -> None:
        need_abort_send = False
        with self._lock:
            if (
                not state.eof_delivered
                and not state.cancelled
                and state.error is None
                and not self._closed
            ):
                # Consumer exited early (e.g. `break` or `.close()`):
                # cancel on the worker so it does not stall waiting for credits.
                state.cancelled = True
                state.queue.clear()
                state.queued_samples = 0
                self._cancelled_up_to_epoch = max(self._cancelled_up_to_epoch, state.epoch)
                self._utterances_cancelled += 1
                self._last_utterance_metrics = self._build_utterance_metrics(
                    state, outcome="consumer_closed_early"
                )
                need_abort_send = self._worker_busy_epoch == state.epoch
            if self._active is state:
                self._active = None
            self._cv.notify_all()

        if need_abort_send:
            self._send_cancel_best_effort(state.epoch, reason="consumer_closed_early")

    def cancel(self, *, epoch: int) -> None:
        """Stop delivery promptly for `epoch`, unblock stream(), and cancel worker without drain."""
        epoch_val = _validate_epoch(epoch)
        self._cancel_internal(epoch_val, reason="cancelled")

    def _cancel_internal(self, epoch_val: int, *, reason: str) -> None:
        send_worker_epoch: int | None = None
        turn_id = "cancel"
        discarded_samples = 0

        with self._lock:
            if self._closed:
                return
            active = self._active
            # Stale cancel for an older epoch must never disturb a newer active utterance.
            if active is not None and epoch_val < active.epoch:
                self._stale_cancels_rejected += 1
                self._emit_trace(
                    event="stale_cancel_rejected",
                    epoch=epoch_val,
                    turn=active.turn_id,
                    outcome="rejected_stale",
                    detail={"active_epoch": active.epoch, "reason": reason},
                )
                return
            if active is None and epoch_val < self._highest_started_epoch:
                self._stale_cancels_rejected += 1
                self._emit_trace(
                    event="stale_cancel_rejected",
                    epoch=epoch_val,
                    outcome="rejected_stale",
                    detail={
                        "highest_started_epoch": self._highest_started_epoch,
                        "reason": reason,
                    },
                )
                return

            self._cancelled_up_to_epoch = max(self._cancelled_up_to_epoch, epoch_val)

            if active is not None and active.epoch <= epoch_val:
                turn_id = active.turn_id
                if not active.cancelled:
                    active.cancelled = True
                    discarded_samples = active.queued_samples
                    active.queue.clear()
                    active.queued_samples = 0
                    self._utterances_cancelled += 1
                    self._last_utterance_metrics = self._build_utterance_metrics(
                        active, outcome="cancelled"
                    )
                if self._worker_busy_epoch == active.epoch:
                    send_worker_epoch = active.epoch
                # Detach cancelled utterance immediately so a subsequent stream(new_epoch)
                # waits only for worker teardown (_worker_busy_epoch), not for an old
                # consumer reference to re-enter __next__() or be garbage collected.
                self._active = None
                self._cv.notify_all()
            elif self._worker_busy_epoch is not None and self._worker_busy_epoch <= epoch_val:
                send_worker_epoch = self._worker_busy_epoch
                self._cv.notify_all()
            else:
                self._cv.notify_all()

        self._emit_trace(
            event="cancel_requested",
            epoch=epoch_val,
            turn=turn_id,
            outcome="cancelled",
            detail={
                "reason": reason,
                "discarded_queued_samples": discarded_samples,
                "forwarded_worker_epoch": send_worker_epoch,
            },
        )

        if send_worker_epoch is not None:
            self._send_cancel_best_effort(send_worker_epoch, reason=reason)

    def _send_credit_best_effort(self, state: _UtteranceState, samples: int) -> None:
        if samples <= 0:
            return
        with self._write_lock:
            with self._lock:
                if (
                    self._closed
                    or self._worker_dead
                    or self._ctrl_w is None
                    or state.cancelled
                    or state.worker_eof
                    or self._worker_busy_epoch != state.epoch
                ):
                    return
                ctrl_fd = self._ctrl_w
            try:
                write_json_frame(
                    ctrl_fd,
                    CMD_CREDIT,
                    {"epoch": state.epoch, "samples": int(samples)},
                )
            except OSError:
                pass

    def _send_cancel_best_effort(self, epoch: int, *, reason: str) -> None:
        with self._write_lock:
            with self._lock:
                if self._closed or self._worker_dead or self._ctrl_w is None:
                    return
                ctrl_fd = self._ctrl_w
            try:
                write_json_frame(
                    ctrl_fd,
                    CMD_CANCEL,
                    {"epoch": int(epoch), "reason": reason},
                )
            except OSError:
                pass

    def _build_utterance_metrics(
        self, state: _UtteranceState, *, outcome: str
    ) -> dict[str, Any]:
        now_ns = time.monotonic_ns()
        elapsed_ms = (now_ns - state.started_monotonic_ns) / 1e6
        first_chunk_ms = (
            None
            if state.first_chunk_ns is None
            else round((state.first_chunk_ns - state.started_monotonic_ns) / 1e6, 3)
        )
        return {
            "epoch": state.epoch,
            "turn_id": state.turn_id,
            "outcome": outcome,
            "yielded_samples": state.yielded_samples,
            "yielded_chunks": state.yielded_chunks,
            "tail_samples": state.tail_samples,
            "first_chunk_ms": first_chunk_ms,
            "elapsed_ms": round(elapsed_ms, 3),
            "eof_detail": state.eof_detail,
        }

    def _drain_stderr_loop(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stdout
        if stream is None:
            return
        try:
            for raw_line in stream:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if len(line) > _STDERR_LINE_MAX_CHARS:
                    line = line[: _STDERR_LINE_MAX_CHARS - 3] + "..."
                with self._stderr_lock:
                    self._stderr_tail.append(line)
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _reader_loop(self, data_r: int) -> None:
        try:
            while True:
                frame = read_frame(data_r)
                if frame is None:
                    self._handle_worker_pipe_eof()
                    return
                msg_type, payload = frame
                if msg_type == EVT_PCM:
                    assert isinstance(payload, PcmChunkFrame)
                    self._handle_pcm_frame(payload)
                elif msg_type == EVT_READY:
                    assert isinstance(payload, dict)
                    with self._lock:
                        self._ready_info = payload
                        self._ready_received = True
                        self._cv.notify_all()
                elif msg_type == EVT_EOF:
                    assert isinstance(payload, dict)
                    self._handle_eof_event(payload)
                elif msg_type == EVT_CANCELLED:
                    assert isinstance(payload, dict)
                    self._handle_cancelled_event(payload)
                elif msg_type == EVT_ERROR:
                    assert isinstance(payload, dict)
                    self._handle_error_event(payload)
                elif msg_type == EVT_SHUTDOWN_ACK:
                    with self._lock:
                        self._cv.notify_all()
                    return
                else:
                    raise ProtocolError(f"Unexpected worker msg_type=0x{msg_type:02x}.")
        except Exception as exc:
            self._handle_reader_exception(exc)
        finally:
            try:
                os.close(data_r)
            except OSError:
                pass

    def _handle_pcm_frame(self, frame: PcmChunkFrame) -> None:
        with self._lock:
            active = self._active
            if (
                self._closed
                or active is None
                or active.cancelled
                or frame.epoch != active.epoch
                or frame.epoch <= self._cancelled_up_to_epoch
            ):
                self._stale_chunks_dropped += 1
                self._emit_trace(
                    event="stale_pcm_dropped",
                    epoch=frame.epoch,
                    outcome="dropped_stale",
                    first_sample=frame.first_sample,
                    end_sample=frame.end_sample,
                    detail={"num_samples": frame.num_samples},
                )
                return

            if frame.first_sample != active.expected_next_sample:
                raise ProtocolError(
                    f"Non-contiguous PCM in epoch={frame.epoch}: expected sample "
                    f"{active.expected_next_sample}, got {frame.first_sample}."
                )

            if active.queued_samples + frame.num_samples > self._max_buffered_samples:
                raise ProtocolError(
                    f"Worker exceeded bounded IPC credit window in epoch={frame.epoch}: "
                    f"queued={active.queued_samples} + chunk={frame.num_samples} > "
                    f"cap={self._max_buffered_samples}."
                )

            active.expected_next_sample = frame.end_sample
            active.queued_samples += frame.num_samples
            active.queue.append(frame)
            self._cv.notify_all()

    def _handle_eof_event(self, payload: dict[str, Any]) -> None:
        msg_epoch = payload.get("epoch")
        if not isinstance(msg_epoch, int):
            raise ProtocolError(f"EVT_EOF missing integer epoch: {payload!r}")
        total_samples = payload.get("total_samples")
        with self._lock:
            if self._worker_busy_epoch == msg_epoch:
                self._worker_busy_epoch = None
            active = self._active
            if (
                active is not None
                and active.epoch == msg_epoch
                and not active.cancelled
                and active.error is None
            ):
                if (
                    isinstance(total_samples, int)
                    and total_samples != active.expected_next_sample
                ):
                    active.error = ProtocolError(
                        f"EOF sample count mismatch in epoch={msg_epoch}: "
                        f"worker reported {total_samples}, received {active.expected_next_sample}."
                    )
                else:
                    active.worker_eof = True
                    active.eof_detail = dict(payload)
            self._cv.notify_all()

    def _handle_cancelled_event(self, payload: dict[str, Any]) -> None:
        msg_epoch = payload.get("epoch")
        if not isinstance(msg_epoch, int):
            raise ProtocolError(f"EVT_CANCELLED missing integer epoch: {payload!r}")
        with self._lock:
            if self._worker_busy_epoch == msg_epoch:
                self._worker_busy_epoch = None
            active = self._active
            if active is not None and active.epoch == msg_epoch and not active.cancelled:
                active.cancelled = True
                active.queue.clear()
                active.queued_samples = 0
            self._cv.notify_all()
        self._emit_trace(
            event="worker_cancelled_ack",
            epoch=msg_epoch,
            outcome="cancelled",
            detail={
                "emitted_samples": payload.get("emitted_samples"),
                "drained_finish_text": payload.get("drained_finish_text"),
                "cancel_to_stop_ms": payload.get("cancel_to_stop_ms"),
            },
        )

    def _handle_error_event(self, payload: dict[str, Any]) -> None:
        code = str(payload.get("code") or "worker_error")
        message = str(payload.get("message") or "Unknown worker error")
        fatal = bool(payload.get("fatal", False))
        msg_epoch = payload.get("epoch")

        with self._lock:
            if not self._ready_received:
                self._startup_error = VoiceStartupError(f"[{code}] {message}")
                self._worker_dead = True
                self._worker_error = self._startup_error
                self._cv.notify_all()
                return

            err = VoiceWorkerError(f"[{code}] {message}")
            if isinstance(msg_epoch, int) and self._worker_busy_epoch == msg_epoch:
                self._worker_busy_epoch = None
            if fatal:
                self._worker_dead = True
                if self._worker_error is None:
                    self._worker_error = err
            active = self._active
            if active is not None and not active.cancelled and active.error is None:
                if msg_epoch is None or msg_epoch == active.epoch:
                    active.error = err
            self._cv.notify_all()

        self._emit_trace(
            event="worker_error",
            epoch=msg_epoch if isinstance(msg_epoch, int) else None,
            outcome="error",
            detail={"code": code, "fatal": fatal},
        )

    def _handle_worker_pipe_eof(self) -> None:
        with self._lock:
            if self._closed:
                self._cv.notify_all()
                return
            proc = self._proc
            stderr_t = self._stderr_thread

        rc: int | None = None
        if proc is not None:
            try:
                rc = proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                rc = proc.poll()
        if stderr_t is not None and stderr_t.is_alive():
            stderr_t.join(timeout=0.5)
        stderr_msg = self._stderr_summary()
        suffix = f" Worker stderr: {stderr_msg}" if stderr_msg else ""

        with self._lock:
            if self._closed:
                self._cv.notify_all()
                return
            self._worker_dead = True
            self._worker_busy_epoch = None
            if not self._ready_received:
                if self._startup_error is None:
                    self._startup_error = VoiceStartupError(
                        f"Voice worker exited before READY (returncode={rc}).{suffix}"
                    )
                self._worker_error = self._startup_error
            else:
                if self._worker_error is None:
                    self._worker_error = VoiceWorkerError(
                        f"Voice worker exited unexpectedly (returncode={rc}).{suffix}"
                    )
                if (
                    self._active is not None
                    and not self._active.cancelled
                    and not self._active.worker_eof
                    and self._active.error is None
                ):
                    self._active.error = self._worker_error
            self._cv.notify_all()

    def _handle_reader_exception(self, exc: Exception) -> None:
        with self._lock:
            if self._closed:
                self._cv.notify_all()
                return
            self._worker_dead = True
            self._worker_busy_epoch = None
            err: BaseException = exc if isinstance(exc, VoiceError) else VoiceWorkerError(str(exc))
            if not self._ready_received:
                if self._startup_error is None:
                    self._startup_error = VoiceStartupError(f"IPC error during startup: {err}")
                if self._worker_error is None:
                    self._worker_error = self._startup_error
            else:
                if self._worker_error is None:
                    self._worker_error = err
                if (
                    self._active is not None
                    and not self._active.cancelled
                    and self._active.error is None
                ):
                    self._active.error = err
            self._cv.notify_all()

    def _teardown_worker_process(self, *, reason: str) -> None:
        with self._write_lock:
            ctrl_fd = self._ctrl_w
            self._ctrl_w = None
            if ctrl_fd is not None:
                try:
                    write_json_frame(ctrl_fd, CMD_SHUTDOWN, {"reason": reason})
                except OSError:
                    pass
                try:
                    os.close(ctrl_fd)
                except OSError:
                    pass

        proc = self._proc
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=self._close_timeout_s)
                except subprocess.TimeoutExpired:
                    try:
                        proc.terminate()
                        proc.wait(timeout=min(2.0, self._close_timeout_s))
                    except subprocess.TimeoutExpired:
                        try:
                            proc.kill()
                            proc.wait(timeout=2.0)
                        except Exception:
                            pass
                    except Exception:
                        pass

        reader = self._reader_thread
        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            reader.join(timeout=3.0)
        stderr_t = self._stderr_thread
        if stderr_t is not None and stderr_t.is_alive() and stderr_t is not threading.current_thread():
            stderr_t.join(timeout=2.0)

        with self._lock:
            self._proc = None
            self._reader_thread = None
            self._stderr_thread = None
            self._worker_busy_epoch = None
            self._cv.notify_all()

    def close(self) -> None:
        """Stop active work and release the persistent R2 worker, pipes, and helper threads."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._active is not None:
                self._active.cancelled = True
                self._active.queue.clear()
                self._active.queued_samples = 0
            self._cv.notify_all()

        self._teardown_worker_process(reason="close")
        self._emit_trace(event="voice_closed", epoch=None)
        if self._trace is not None:
            self._trace.close()
