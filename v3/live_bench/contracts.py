"""Typed configuration, constants, and honesty/privacy contracts for v3.live_bench.

Pure Python standard-library module so importing v3.live_bench stays strictly CPU-safe
(zero torch, CUDA, OpenCV, or GPU driver imports at module load time).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
from pathlib import Path
from typing import Any, Literal

SAMPLE_RATE_HZ: int = 48_000
VIDEO_FPS: int = 30
SAMPLES_PER_TICK: int = SAMPLE_RATE_HZ // VIDEO_FPS  # 1,600 exact samples per 30 Hz tick
BYTES_PER_SAMPLE: int = 2  # mono signed 16-bit little-endian PCM
BYTES_PER_TICK: int = SAMPLES_PER_TICK * BYTES_PER_SAMPLE  # 3,200 bytes per tick

FRAME_PERIOD_MS: float = 1000.0 / float(VIDEO_FPS)  # 33.3333... ms
FRAME_PERIOD_NS_EXACT_NUM: int = 1_000_000_000
TARGET_TICK_SERVICE_P95_MS: float = 25.0
TARGET_TICK_SERVICE_P99_MS: float = FRAME_PERIOD_MS
TARGET_VRAM_CEILING_MIB: float = 14_080.0

DEFAULT_STARTUP_BUFFER_MS: float = 160.0  # 7,680 samples = 4.8 ticks at 30 Hz (5 ticks buffered)
DEFAULT_MAX_UNACKED_TICKS: int = 6  # Matches v3.live_session.DEFAULT_MAX_UNACKED_TICKS (200 ms)
DEFAULT_MAX_PCM_QUEUE_SAMPLES: int = 15_360  # 320 ms unified prepared PCM cap (collapsed from 30,720)
DEFAULT_MAX_IRREVERSIBLE_SENDER_SAMPLES: int = 1_920  # 40 ms irreversible sender exposure cap
DEFAULT_STARTUP_LEAD_SAMPLES: int = SAMPLES_PER_TICK  # 1 tick (33.33 ms) session startup lead
DEFAULT_GPU_SAMPLE_INTERVAL_MS: int = 100

ConditionKind = Literal["idle", "live_concurrent", "render_only_replay"]
ConsumerMode = Literal["realtime", "immediate_ack"]

VALID_CONDITION_KINDS: tuple[ConditionKind, ...] = (
    "idle",
    "live_concurrent",
    "render_only_replay",
)
VALID_CONSUMER_MODES: tuple[ConsumerMode, ...] = ("realtime", "immediate_ack")

# Disjoint held-out benchmark lines from v3/eval/held_out_lines.json (H11 & H12),
# strictly disjoint from TECHNICAL_SYNTHETIC_PROMPT_TEXT.
DEFAULT_TURN1_LINE_ID: str = "H11"
DEFAULT_TURN1_TEXT: str = (
    "We could go on Tuesday afternoon—actually, Thursday works better for everyone."
)
DEFAULT_TURN2_LINE_ID: str = "H12"
DEFAULT_TURN2_TEXT: str = (
    "Got it—Thursday evening, quiet spot, under twenty minutes from the station."
)

NOMINAL_PREVIEW_CAVEAT: str = (
    "NOMINAL_30FPS_SAMPLE_TIMING_PREVIEW_ONLY: muxed at nominal 30 fps / 1600 samples per tick; "
    "hides wall-clock render stalls, delivery jitter, and consumer audio deadline misses. "
    "Never use this preview to claim real-time cadence, live throughput, or browser A/V sync."
)


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def sanitize_text_metadata(text: str, *, line_id: str | None = None) -> dict[str, Any]:
    """Return privacy-safe summary metadata for an utterance string without storing raw text."""
    encoded = text.encode("utf-8")
    return {
        "line_id": line_id,
        "char_len": len(text),
        "utf8_bytes": len(encoded),
        "word_count": len(text.split()),
        "sha256_prefix": hashlib.sha256(encoded).hexdigest()[:16],
    }


def condition_classification(
    condition_kind: ConditionKind,
    *,
    synthetic: bool,
    replay_source: str | None = None,
) -> dict[str, Any]:
    """Return explicit, fail-safe provenance labels for a benchmark condition.

    Hard invariants:
    - `render_only_replay` is NEVER labeled live (`is_live_tts=False`, `is_matched_replay=True`).
    - `idle` is NEVER labeled live (`is_live_tts=False`, `is_idle_control=True`).
    - Synthetic runs always set `trace_kind="synthetic"` and `is_real_gpu_live=False`.
    - No condition in v3.live_bench ever claims browser measurements or NVENC qualification.
    """
    if condition_kind not in VALID_CONDITION_KINDS:
        raise ValueError(
            f"Unsupported condition_kind={condition_kind!r}; expected one of {VALID_CONDITION_KINDS}"
        )

    trace_kind = "synthetic" if synthetic else "measured"

    if condition_kind == "render_only_replay":
        src = replay_source or (
            "synthetic_technical_pcm_control" if synthetic else "matched_technical_pcm_replay"
        )
        return {
            "condition_kind": "render_only_replay",
            "condition_label": "render_only_matched_replay_control",
            "trace_kind": trace_kind,
            "is_live_tts": False,
            "is_real_gpu_live": False,
            "is_matched_replay": True,
            "is_idle_control": False,
            "voice_source": src,
            "browser_measurements_claimed": False,
            "nvenc_qualified": False,
            "acceptance_gate_passed": False,
            "evidence_note": (
                "Render-only matched technical PCM replay control (zero concurrent TTS compute). "
                "NEVER label replay as live."
            ),
        }

    if condition_kind == "idle":
        return {
            "condition_kind": "idle",
            "condition_label": "idle_listening_control",
            "trace_kind": trace_kind,
            "is_live_tts": False,
            "is_real_gpu_live": False,
            "is_matched_replay": False,
            "is_idle_control": True,
            "voice_source": "none_idle_control",
            "browser_measurements_claimed": False,
            "nvenc_qualified": False,
            "acceptance_gate_passed": False,
            "evidence_note": (
                "Isolated listening/idle control with zero TTS activity "
                "(producer/local consumer only; excludes browser and NVENC)."
            ),
        }

    # condition_kind == "live_concurrent"
    return {
        "condition_kind": "live_concurrent",
        "condition_label": (
            "synthetic_concurrent_double" if synthetic else "concurrent_fresh_incremental_dots"
        ),
        "trace_kind": trace_kind,
        "is_live_tts": not synthetic,
        "is_real_gpu_live": not synthetic,
        "is_matched_replay": False,
        "is_idle_control": False,
        "voice_source": (
            "synthetic_cpu_streaming_voice_double"
            if synthetic
            else "fresh_incremental_dots_technical_synthetic_prompt"
        ),
        "browser_measurements_claimed": False,
        "nvenc_qualified": False,
        "acceptance_gate_passed": False,
        "evidence_note": (
            "Synthetic CPU concurrent test double (not measured GPU/dots or browser playback)."
            if synthetic
            else (
                "Concurrent fresh incremental dots TTS (technical synthetic prompt, not an "
                "approved character voice) + Motion + Renderer + Session. Excludes browser "
                "AudioWorklet, WebSocket/LiveKit transport, NVENC, and speaker output."
            )
        ),
    }


def measurement_boundary_description(consumer_mode: ConsumerMode, *, synthetic: bool) -> str:
    """Return an explicit, non-overclaiming boundary description for reports."""
    prefix = "Synthetic CPU regression run — " if synthetic else "Local producer-side benchmark — "
    if consumer_mode == "realtime":
        return (
            prefix
            + "Session + Motion + Renderer + Voice with simulated local real-time 48 kHz consumer "
            "(fixed startup buffer, paced acknowledgments, and audio deadline-miss accounting). "
            "Excludes browser AudioWorklet, WebSocket/LiveKit transport, H.264/NVENC, and speaker "
            "acoustic/optical output; never claim browser measurements."
        )
    return (
        prefix
        + "Session + Motion + Renderer + Voice with immediate local consumer acknowledgments "
        "(unconstrained producer throughput; zero producer underruns does not establish "
        "continuous speaker output). Excludes real-time consumer backpressure, browser "
        "AudioWorklet, WebSocket/LiveKit transport, H.264/NVENC, and speaker output."
    )


@dataclass(frozen=True)
class ConsumerConfig:
    """Configuration for selectable local consumer simulation."""

    mode: ConsumerMode = "realtime"
    startup_buffer_ms: float = DEFAULT_STARTUP_BUFFER_MS
    startup_buffer_ticks: int | None = None
    # None uses exact rational 1/30 s real-time cadence; float > 0 overrides for fast CPU tests.
    tick_period_s: float | None = None
    # Optional extra delay per ack (ms) to simulate a slow consumer triggering ack backpressure.
    extra_ack_delay_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in VALID_CONSUMER_MODES:
            raise ValueError(
                f"consumer mode must be one of {VALID_CONSUMER_MODES}, got {self.mode!r}"
            )
        if not _is_finite_real(self.startup_buffer_ms) or float(self.startup_buffer_ms) < 0.0:
            raise ValueError(
                f"startup_buffer_ms must be finite >= 0, got {self.startup_buffer_ms!r}"
            )
        if self.startup_buffer_ticks is not None:
            if not _is_exact_int(self.startup_buffer_ticks) or self.startup_buffer_ticks < 0:
                raise ValueError(
                    f"startup_buffer_ticks must be an int >= 0, got {self.startup_buffer_ticks!r}"
                )
        if self.tick_period_s is not None:
            if not _is_finite_real(self.tick_period_s) or float(self.tick_period_s) <= 0.0:
                raise ValueError(
                    f"consumer tick_period_s must be None or finite > 0, got {self.tick_period_s!r}"
                )
        if not _is_finite_real(self.extra_ack_delay_ms) or float(self.extra_ack_delay_ms) < 0.0:
            raise ValueError(
                f"extra_ack_delay_ms must be finite >= 0, got {self.extra_ack_delay_ms!r}"
            )

    def effective_startup_buffer_ticks(self) -> int:
        """Number of buffered 30 Hz ticks required before playout starts in each epoch."""
        if self.startup_buffer_ticks is not None:
            return int(self.startup_buffer_ticks)
        if self.startup_buffer_ms <= 0.0:
            return 1
        target_samples = int(round((float(self.startup_buffer_ms) * float(SAMPLE_RATE_HZ)) / 1000.0))
        return max(1, int(math.ceil(target_samples / float(SAMPLES_PER_TICK))))

    def effective_startup_buffer_samples(self) -> int:
        if self.startup_buffer_ticks is not None:
            return int(self.startup_buffer_ticks) * SAMPLES_PER_TICK
        return int(round((float(self.startup_buffer_ms) * float(SAMPLE_RATE_HZ)) / 1000.0))

    def nominal_tick_period_ns(self) -> int:
        if self.tick_period_s is None:
            return FRAME_PERIOD_NS_EXACT_NUM // VIDEO_FPS
        return max(1, int(round(float(self.tick_period_s) * 1_000_000_000.0)))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["effective_startup_buffer_ticks"] = self.effective_startup_buffer_ticks()
        payload["effective_startup_buffer_samples"] = self.effective_startup_buffer_samples()
        return payload


@dataclass(frozen=True)
class ScenarioConfig:
    """Deterministic multi-phase scenario exercising idle, speech, interrupt, and recovery."""

    idle_pre_ticks: int = 30
    interrupt_after_speech_ticks: int = 40
    recovery_ticks: int = 20
    post_eof_ticks: int = 20
    idle_control_ticks: int = 60
    turn1_text: str = DEFAULT_TURN1_TEXT
    turn2_text: str = DEFAULT_TURN2_TEXT
    turn1_line_id: str | None = DEFAULT_TURN1_LINE_ID
    turn2_line_id: str | None = DEFAULT_TURN2_LINE_ID
    seed: int = 42
    max_unacked_ticks: int = DEFAULT_MAX_UNACKED_TICKS
    max_pcm_queue_samples: int = DEFAULT_MAX_PCM_QUEUE_SAMPLES
    startup_lead_samples: int = DEFAULT_STARTUP_LEAD_SAMPLES
    # None uses exact rational 30 Hz Session pacing; float >= 0 overrides for fast CPU tests.
    tick_period_s: float | None = None
    pull_timeout_s: float = 2.0
    turn_timeout_s: float = 90.0
    shutdown_timeout_s: float = 10.0

    def __post_init__(self) -> None:
        for name, lo in (
            ("idle_pre_ticks", 0),
            ("interrupt_after_speech_ticks", 1),
            ("recovery_ticks", 1),
            ("post_eof_ticks", 1),
            ("idle_control_ticks", 1),
            ("max_unacked_ticks", 1),
            ("max_pcm_queue_samples", SAMPLES_PER_TICK),
            ("startup_lead_samples", SAMPLES_PER_TICK),
        ):
            val = getattr(self, name)
            if not _is_exact_int(val) or val < lo:
                raise ValueError(f"{name} must be an int >= {lo}, got {val!r}")
        if self.startup_lead_samples > self.max_pcm_queue_samples:
            raise ValueError(
                f"startup_lead_samples ({self.startup_lead_samples}) exceeds "
                f"max_pcm_queue_samples ({self.max_pcm_queue_samples})"
            )
        if not _is_exact_int(self.seed):
            raise ValueError(f"seed must be an int, got {self.seed!r}")
        if self.tick_period_s is not None:
            if not _is_finite_real(self.tick_period_s) or float(self.tick_period_s) < 0.0:
                raise ValueError(
                    f"tick_period_s must be None or finite >= 0, got {self.tick_period_s!r}"
                )
        for name in ("pull_timeout_s", "turn_timeout_s", "shutdown_timeout_s"):
            val = getattr(self, name)
            if not _is_finite_real(val) or float(val) <= 0.0:
                raise ValueError(f"{name} must be finite > 0, got {val!r}")
        if not isinstance(self.turn1_text, str) or not self.turn1_text.strip():
            raise ValueError("turn1_text must be a non-empty string")
        if not isinstance(self.turn2_text, str) or not self.turn2_text.strip():
            raise ValueError("turn2_text must be a non-empty string")

    def sanitized_dict(self) -> dict[str, Any]:
        """Privacy-safe config summary omitting raw utterance text."""
        return {
            "idle_pre_ticks": self.idle_pre_ticks,
            "interrupt_after_speech_ticks": self.interrupt_after_speech_ticks,
            "recovery_ticks": self.recovery_ticks,
            "post_eof_ticks": self.post_eof_ticks,
            "idle_control_ticks": self.idle_control_ticks,
            "turn1": sanitize_text_metadata(self.turn1_text, line_id=self.turn1_line_id),
            "turn2": sanitize_text_metadata(self.turn2_text, line_id=self.turn2_line_id),
            "seed": self.seed,
            "max_unacked_ticks": self.max_unacked_ticks,
            "max_pcm_queue_samples": self.max_pcm_queue_samples,
            "startup_lead_samples": self.startup_lead_samples,
            "tick_period_s": self.tick_period_s,
            "pull_timeout_s": self.pull_timeout_s,
            "turn_timeout_s": self.turn_timeout_s,
            "shutdown_timeout_s": self.shutdown_timeout_s,
        }


@dataclass(frozen=True)
class BenchmarkConfig:
    """Top-level configuration for a repeatable v3.live_bench run."""

    run_id: str
    out_dir: Path
    conditions: tuple[ConditionKind, ...] = ("idle", "live_concurrent", "render_only_replay")
    repeats: int = 1
    consumer: ConsumerConfig = field(default_factory=ConsumerConfig)
    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    synthetic: bool = False
    cpu_only_telemetry: bool = False
    gpu_sample_interval_ms: int = DEFAULT_GPU_SAMPLE_INTERVAL_MS
    save_preview: bool = False
    replay_pcm_wav: Path | None = None
    # Real-provider options passed strictly through public constructors.
    render_device: str | None = None
    render_compile: bool | None = None
    render_fp16: bool | None = None
    render_jpeg_quality: int | None = None
    render_warmup_frames: int | None = None
    voice_python: Path | None = None
    voice_precision: str = "bfloat16"
    voice_optimize: bool = False
    voice_startup_timeout_s: float = 180.0
    collect_git_provenance: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        object.__setattr__(self, "out_dir", Path(self.out_dir))
        if self.replay_pcm_wav is not None:
            object.__setattr__(self, "replay_pcm_wav", Path(self.replay_pcm_wav))
        if self.voice_python is not None:
            object.__setattr__(self, "voice_python", Path(self.voice_python))
        if not self.conditions:
            raise ValueError("conditions must contain at least one condition")
        for cond in self.conditions:
            if cond not in VALID_CONDITION_KINDS:
                raise ValueError(
                    f"Unsupported condition {cond!r}; expected one of {VALID_CONDITION_KINDS}"
                )
        if not _is_exact_int(self.repeats) or self.repeats < 1:
            raise ValueError(f"repeats must be an int >= 1, got {self.repeats!r}")
        if not _is_exact_int(self.gpu_sample_interval_ms) or self.gpu_sample_interval_ms < 10:
            raise ValueError(
                f"gpu_sample_interval_ms must be an int >= 10, got {self.gpu_sample_interval_ms!r}"
            )
        if self.consumer.mode == "realtime":
            buf_ticks = self.consumer.effective_startup_buffer_ticks()
            if buf_ticks > self.scenario.max_unacked_ticks:
                raise ValueError(
                    f"Realtime consumer startup buffer ({buf_ticks} ticks / "
                    f"{self.consumer.startup_buffer_ms:.1f} ms) exceeds Session max_unacked_ticks "
                    f"({self.scenario.max_unacked_ticks} ticks) and would deadlock waiting for acks. "
                    "Lower startup_buffer_ms or increase max_unacked_ticks."
                )

    def sanitized_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "conditions": list(self.conditions),
            "repeats": self.repeats,
            "consumer": self.consumer.to_dict(),
            "scenario": self.scenario.sanitized_dict(),
            "synthetic": self.synthetic,
            "cpu_only_telemetry": self.cpu_only_telemetry,
            "gpu_sample_interval_ms": self.gpu_sample_interval_ms,
            "save_preview": self.save_preview,
            "replay_pcm_wav_provided": self.replay_pcm_wav is not None,
            "render_device": self.render_device,
            "render_compile": self.render_compile,
            "render_fp16": self.render_fp16,
            "render_jpeg_quality": self.render_jpeg_quality,
            "render_warmup_frames": self.render_warmup_frames,
            "voice_precision": self.voice_precision,
            "voice_optimize": self.voice_optimize,
            "voice_startup_timeout_s": self.voice_startup_timeout_s,
        }
