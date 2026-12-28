"""Deterministic 48 kHz sample-clock replay engine and CPU-only CLI for V3 R0.

Implements V3_ONE_AVATAR_PLAN.md §3.1–3.3 and docs/v3/TRIALS.md invariants:
- Single continuous 48 kHz presentation timeline across silence, speech, EOF,
  discontinuities, and epoch transitions (never resets between replies).
- Exact 480-sample (10 ms) audio cadence and 1,600-sample (30 Hz) video cadence.
- Exact integer-ratio stateful resampling (`SourceRateMapper`) with bounded delay,
  arbitrary chunk sizes (including 0-sample and 1-sample chunks), lead-in silence
  tracking, and exact source-to-playout interval ledgers.
- Utterance startup gate (`min(pcm_ready_end, motion_ready_end)` safe lead).
- Strict epoch fencing, retired binding fencing, and fatal pose revision checks.
- Explicit distinction between synthetic_silence, real_silence, speech, padding,
  EOF, starvation (queue-empty != EOF), cancellation, and discontinuity.
- Interruption exposure separation (prepared upstream vs sent/in-flight vs
  presented) and conservative delivered-history accounting.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from fractions import Fraction
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from v3 import REPO_ROOT, V3_ROOT
from v3.eval.manifest import build_run_manifest, validate_run_manifest, write_manifest
from v3.eval.profile import (
    DEFAULT_CHARACTER_MANIFEST_PATH,
    DEFAULT_PROFILE_PATH,
    DEFAULT_SCENES_PATH,
    inspect_assets,
    load_profile,
    load_scenes,
    missing_required_assets,
)
from v3.eval.schema import (
    ClockMapping,
    TraceEvent,
    ValidationResult,
    read_jsonl,
    validate_trace_events,
    write_jsonl,
)

PRESENTATION_RATE_HZ = 48_000
AUDIO_CADENCE_SAMPLES = 480
VIDEO_CADENCE_SAMPLES = 1_600
DEFAULT_ARTIFACTS_DIR = V3_ROOT / "artifacts" / "r0"


@dataclass(frozen=True)
class MappedInterval:
    """Exact source-to-presentation interval record."""

    epoch: int
    turn: str
    source_rate_hz: int
    source_start: int
    source_end: int
    presentation_start: int
    presentation_end: int
    valid_samples: int
    lead_in_silence_samples: int
    clause_id: str | None = None
    flushed_from_eof: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SourceRateMapper:
    """Exact integer-ratio stateful sample-rate mapper onto the 48 kHz clock."""

    def __init__(
        self,
        *,
        source_rate_hz: int,
        target_rate_hz: int = PRESENTATION_RATE_HZ,
        presentation_anchor_sample: int = 0,
        resampler_delay_samples: int = 0,
    ) -> None:
        if source_rate_hz <= 0 or target_rate_hz <= 0:
            raise ValueError("Sample rates must be positive integers")
        if presentation_anchor_sample < 0:
            raise ValueError("presentation_anchor_sample must be non-negative")
        if resampler_delay_samples < 0:
            raise ValueError("resampler_delay_samples must be non-negative")

        ratio = Fraction(target_rate_hz, source_rate_hz)
        self.source_rate_hz = source_rate_hz
        self.target_rate_hz = target_rate_hz
        self.up = ratio.numerator
        self.down = ratio.denominator
        self.presentation_anchor_sample = presentation_anchor_sample
        self.resampler_delay_samples = resampler_delay_samples

        self.source_samples_consumed = 0
        self.output_samples_emitted = 0
        self.flushed = False

    @property
    def next_presentation_sample(self) -> int:
        return self.presentation_anchor_sample + self.output_samples_emitted

    @property
    def expected_exact_output_samples_ceil(self) -> int:
        if self.source_samples_consumed == 0:
            return 0
        return (self.source_samples_consumed * self.up + self.down - 1) // self.down

    def push(self, source_samples: int) -> tuple[int, int, int, int]:
        """Consume `source_samples` and return (src_start, src_end, pres_start, pres_end)."""
        if self.flushed:
            raise RuntimeError("Cannot push source samples after EOF flush")
        if source_samples < 0:
            raise ValueError("source_samples must be non-negative")

        src_start = self.source_samples_consumed
        src_end = src_start + source_samples
        self.source_samples_consumed = src_end

        raw_out = (self.source_samples_consumed * self.up) // self.down
        available = max(0, raw_out - self.resampler_delay_samples)
        delta_out = max(0, available - self.output_samples_emitted)

        pres_start = self.next_presentation_sample
        pres_end = pres_start + delta_out
        self.output_samples_emitted += delta_out
        return src_start, src_end, pres_start, pres_end

    def flush_eof(self) -> tuple[int, int, int, int]:
        """Flush any fractional remainder and resampler group delay ONCE on EOF."""
        if self.flushed:
            raise RuntimeError("SourceRateMapper already flushed")
        self.flushed = True
        target_total = self.expected_exact_output_samples_ceil
        delta_out = max(0, target_total - self.output_samples_emitted)
        pres_start = self.next_presentation_sample
        pres_end = pres_start + delta_out
        self.output_samples_emitted += delta_out
        return (
            self.source_samples_consumed,
            self.source_samples_consumed,
            pres_start,
            pres_end,
        )


@dataclass
class ClauseSpan:
    """Synthesized speech clause mapped onto presentation sample bounds."""

    clause_id: str
    epoch: int
    turn: str
    text: str
    presentation_start: int
    presentation_end: int
    confirmed: bool = False
    withheld: bool = False


@dataclass
class TrackBinding:
    """Authorized media publication binding (session, epoch, audio/video SIDs)."""

    binding_id: str
    session: str
    epoch: int
    audio_sid: str
    video_sid: str
    active: bool = True
    neutral_keyframe_decoded: bool = False
    audio_primed: bool = False
    retired_at_ns: int | None = None

    @property
    def ready_for_playback(self) -> bool:
        return self.active and self.neutral_keyframe_decoded and self.audio_primed


@dataclass(frozen=True)
class ReplayConfig:
    """Deterministic replay session parameters."""

    run_id: str
    session_id: str
    presentation_rate_hz: int = PRESENTATION_RATE_HZ
    audio_cadence_samples: int = AUDIO_CADENCE_SAMPLES
    video_cadence_samples: int = VIDEO_CADENCE_SAMPLES
    startup_pcm_lead_samples: int = 7_680  # 160 ms at 48 kHz
    max_future_acoustic_samples: int = 3_840  # 80 ms at 48 kHz
    prepared_cap_samples: int = 30_720  # 640 ms at 48 kHz
    irreversible_sender_cap_samples: int = 1_920  # 40 ms at 48 kHz
    expected_character_revision: str | None = "char-fixture-v1"
    expected_basis_revision: str | None = "basis-fixture-v1"
    trace_kind: str = "synthetic"
    seed: int = 0
    initial_monotonic_ns: int = 1_000_000_000
    clock_id: str = "presentation-48k"


# --- Structured replay actions ---


@dataclass(frozen=True)
class StartTurn:
    turn: str
    epoch: int
    source_rate_hz: int = 48_000
    lead_in_silence_samples: int = 0
    resampler_delay_samples: int = 0
    binding_id: str | None = None
    audio_sid: str | None = None
    video_sid: str | None = None
    character_revision: str | None = None
    basis_revision: str | None = None


@dataclass(frozen=True)
class PushSourceAudio:
    turn: str
    epoch: int
    source_samples: int
    clause_id: str | None = None
    text_span: str | None = None
    kind: str = "speech"
    queue_age_ns: int = 0
    service_ns: int = 0


@dataclass(frozen=True)
class PushMotionReady:
    turn: str
    epoch: int
    end_sample: int
    character_revision: str
    basis_revision: str
    service_ns: int = 0
    start_sample: int | None = None


@dataclass(frozen=True)
class PushEof:
    turn: str
    epoch: int


@dataclass(frozen=True)
class AdvanceToSample:
    target_sample: int


@dataclass(frozen=True)
class PlaybackAck:
    turn: str
    epoch: int
    presented_sample: int
    sent_sample: int | None = None
    uncertainty_ns: int = 2_000_000


@dataclass(frozen=True)
class ApplyDiscontinuity:
    gap_samples: int
    reason: str
    new_binding_id: str | None = None
    audio_sid: str | None = None
    video_sid: str | None = None
    clock_step_ns: int = 0
    reprime_neutral: bool = True


@dataclass(frozen=True)
class OverlapDecision:
    turn: str
    epoch: int
    caller_text: str
    decision: str  # "keep" | "yield" | "uncertain"
    presented_sample: int | None = None
    sent_sample: int | None = None
    prepared_sample: int | None = None
    caller_partial: str | None = None
    scene_ref: str | None = None


@dataclass(frozen=True)
class AttemptReopenBinding:
    binding_id: str
    epoch: int
    turn: str


@dataclass(frozen=True)
class PrimeAndResume:
    turn: str
    epoch: int
    binding_id: str
    audio_sid: str
    video_sid: str
    character_revision: str
    basis_revision: str


@dataclass(frozen=True)
class RecordCallerCapture:
    turn: str
    capture_sample: int
    capture_monotonic_ns: int
    capture_clock_id: str = "caller-capture-16k"
    uncertainty_ns: int = 1_000_000
    note: str = ""


ReplayAction = (
    StartTurn
    | PushSourceAudio
    | PushMotionReady
    | PushEof
    | AdvanceToSample
    | PlaybackAck
    | ApplyDiscontinuity
    | OverlapDecision
    | AttemptReopenBinding
    | PrimeAndResume
    | RecordCallerCapture
)


@dataclass(frozen=True)
class ReplaySummary:
    """Auditable deterministic replay outcome."""

    run_id: str
    session_id: str
    trace_kind: str
    seed: int
    ok: bool
    fatal_error: str | None
    final_epoch: int
    final_audio_sample: int
    final_video_sample: int
    audio_packets_emitted: int
    video_frames_emitted: int
    valid_speech_samples_emitted: int
    padding_samples_emitted: int
    silence_samples_emitted: int
    safe_lead_min_samples: int | None
    safe_lead_final_samples: int | None
    rejected_stale_events: int
    rejected_retired_binding_events: int
    revision_mismatch_events: int
    starvation_events: int
    discontinuity_events: int
    eof_events: int
    duplicate_eof_events: int
    source_intervals: list[dict[str, Any]]
    interruption_exposures: list[dict[str, Any]]
    overlap_decisions: list[dict[str, Any]]
    delivered_history: list[dict[str, Any]]
    interpolation_barriers: list[dict[str, Any]]
    validation: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SampleClockReplayEngine:
    """Deterministic sample-clock replay engine for V3 R0 verification."""

    def __init__(
        self,
        config: ReplayConfig,
        *,
        clock_mappings: Sequence[ClockMapping] = (),
    ) -> None:
        self.config = config
        self.clock_mappings = tuple(clock_mappings)

        self.events: list[TraceEvent] = []
        self._sequence = 0
        self._monotonic_ns = config.initial_monotonic_ns
        self._monotonic_by_clock: dict[str, int] = {config.clock_id: config.initial_monotonic_ns}

        self.active_epoch = 0
        self.active_turn = "idle"
        self.next_audio_sample = 0
        self.next_video_sample = 0
        self.next_frame_id = 0

        self.bindings: dict[str, TrackBinding] = {}
        self.active_binding_id: str | None = None

        # Active utterance state (single speaking utterance per epoch)
        self._mapper: SourceRateMapper | None = None
        self._utterance_epoch: int | None = None
        self._utterance_turn: str | None = None
        self._utterance_anchor_sample: int = 0
        self._utterance_lead_in_samples: int = 0
        self._pcm_ready_end: int = 0
        self._motion_ready_end: int = 0
        self._utterance_speaking_started: bool = False
        self._utterance_eof_received: bool = False
        self._utterance_finished: bool = True
        self._eof_seen_for_epoch: set[int] = set()

        # Accounting & audit ledgers
        self._clauses: list[ClauseSpan] = []
        self._delivered_history: list[dict[str, Any]] = []
        self._source_intervals: list[MappedInterval] = []
        self._interruption_exposures: list[dict[str, Any]] = []
        self._overlap_decisions: list[dict[str, Any]] = []
        self._interpolation_barriers: list[dict[str, Any]] = []

        self._last_presented_sample = 0
        self._last_sent_sample = 0

        self._audio_packets_emitted = 0
        self._video_frames_emitted = 0
        self._valid_speech_samples_emitted = 0
        self._padding_samples_emitted = 0
        self._silence_samples_emitted = 0
        self._safe_lead_min: int | None = None
        self._safe_lead_final: int | None = None

        self._rejected_stale = 0
        self._rejected_retired = 0
        self._revision_mismatches = 0
        self._starvation_events = 0
        self._discontinuity_events = 0
        self._eof_events = 0
        self._duplicate_eof_events = 0
        self._fatal_error: str | None = None

    def _sample_to_monotonic_ns(self, sample_idx: int) -> int:
        # Exact rational conversion: sample_idx * 1e9 / sample_rate
        return self.config.initial_monotonic_ns + (
            sample_idx * 1_000_000_000
        ) // self.config.presentation_rate_hz

    def _next_mono(self, clock_id: str | None = None, target_ns: int | None = None) -> int:
        cid = clock_id or self.config.clock_id
        prev = self._monotonic_by_clock.get(cid, self.config.initial_monotonic_ns)
        candidate = prev + 1_000 if target_ns is None else max(prev, target_ns)
        if candidate == prev and target_ns is None:
            candidate += 1_000
        self._monotonic_by_clock[cid] = candidate
        if cid == self.config.clock_id:
            self._monotonic_ns = candidate
        return candidate

    def _emit(
        self,
        *,
        event: str,
        turn: str | None = None,
        epoch: int | None = None,
        outcome: str = "ok",
        clock_id: str | None = None,
        monotonic_ns: int | None = None,
        **kwargs: Any,
    ) -> TraceEvent:
        self._sequence += 1
        cid = clock_id or self.config.clock_id
        mono = self._next_mono(cid, monotonic_ns)
        ev = TraceEvent(
            run=self.config.run_id,
            session=self.config.session_id,
            turn=self.active_turn if turn is None else turn,
            epoch=self.active_epoch if epoch is None else epoch,
            sequence=self._sequence,
            event=event,
            clock_id=cid,
            monotonic_ns=mono,
            trace_kind=self.config.trace_kind,
            outcome=outcome,
            **kwargs,
        )
        self.events.append(ev)
        return ev

    def _active_binding(self) -> TrackBinding | None:
        if self.active_binding_id is None:
            return None
        return self.bindings.get(self.active_binding_id)

    def _record_safe_lead(self) -> int:
        lead = min(self._pcm_ready_end, self._motion_ready_end) - self.next_audio_sample
        self._safe_lead_final = lead
        if self._safe_lead_min is None or lead < self._safe_lead_min:
            self._safe_lead_min = lead
        return lead

    def _can_start_speaking(self) -> bool:
        if self._utterance_finished or self._utterance_epoch != self.active_epoch:
            return False
        binding = self._active_binding()
        if binding is not None and not binding.ready_for_playback:
            return False
        if self.next_audio_sample < self._utterance_anchor_sample:
            return False
        if self._utterance_eof_received:
            # Short utterance or empty utterance flushed cleanly before startup lead reached.
            return self._motion_ready_end >= self._pcm_ready_end
        safe_lead = min(self._pcm_ready_end, self._motion_ready_end) - self.next_audio_sample
        return safe_lead >= self.config.startup_pcm_lead_samples

    def _emit_one_audio_tick(self) -> None:
        s0 = self.next_audio_sample
        cadence = self.config.audio_cadence_samples
        s1 = s0 + cadence
        target_ns = self._sample_to_monotonic_ns(s0)
        binding_id = self.active_binding_id

        # Check whether an active utterance can start speaking
        if not self._utterance_finished and not self._utterance_speaking_started:
            if self._can_start_speaking():
                self._utterance_speaking_started = True
                lead = self._record_safe_lead()
                self._emit(
                    event="utterance.start",
                    turn=self._utterance_turn,
                    epoch=self._utterance_epoch,
                    monotonic_ns=target_ns,
                    media_pts=s0,
                    binding_id=binding_id,
                    metadata={"safe_lead_samples": lead},
                )

        if (
            not self._utterance_finished
            and self._utterance_speaking_started
            and self._utterance_epoch == self.active_epoch
        ):
            self._record_safe_lead()
            remaining_pcm = self._pcm_ready_end - s0

            if remaining_pcm >= cadence:
                # Full valid speech packet
                self._emit(
                    event="audio.emit",
                    turn=self._utterance_turn,
                    epoch=self._utterance_epoch,
                    monotonic_ns=target_ns,
                    first_sample=s0,
                    end_sample=s1,
                    sample_rate=self.config.presentation_rate_hz,
                    valid_samples=cadence,
                    kind="speech",
                    media_pts=s0,
                    binding_id=binding_id,
                    sent_sample=s1,
                    prepared_sample=self._pcm_ready_end,
                )
                self._audio_packets_emitted += 1
                self._valid_speech_samples_emitted += cadence
                self.next_audio_sample = s1
                self._last_sent_sample = max(self._last_sent_sample, s1)

                # If EOF already received and we hit exact end_sample, emit EOF marker now.
                if self._utterance_eof_received and self.next_audio_sample == self._pcm_ready_end:
                    self._finish_utterance_eof(self._pcm_ready_end)
                return

            if self._utterance_eof_received:
                if remaining_pcm > 0:
                    # Partial final packet with tagged right padding (only valid_samples playable)
                    pad_samples = cadence - remaining_pcm
                    self._emit(
                        event="audio.emit",
                        turn=self._utterance_turn,
                        epoch=self._utterance_epoch,
                        monotonic_ns=target_ns,
                        first_sample=s0,
                        end_sample=s1,
                        sample_rate=self.config.presentation_rate_hz,
                        valid_samples=remaining_pcm,
                        kind="speech",
                        media_pts=s0,
                        binding_id=binding_id,
                        sent_sample=s0 + remaining_pcm,
                        prepared_sample=self._pcm_ready_end,
                        metadata={"right_padding_samples": pad_samples},
                    )
                    self._emit(
                        event="audio.padding_tag",
                        turn=self._utterance_turn,
                        epoch=self._utterance_epoch,
                        monotonic_ns=target_ns + 100,
                        first_sample=s0 + remaining_pcm,
                        end_sample=s1,
                        sample_rate=self.config.presentation_rate_hz,
                        valid_samples=0,
                        kind="padding",
                        media_pts=s0 + remaining_pcm,
                        binding_id=binding_id,
                    )
                    self._audio_packets_emitted += 1
                    self._valid_speech_samples_emitted += remaining_pcm
                    self._padding_samples_emitted += pad_samples
                    self.next_audio_sample = s1
                    self._last_sent_sample = max(self._last_sent_sample, s0 + remaining_pcm)
                    self._finish_utterance_eof(s0 + remaining_pcm)
                    return

                # Empty utterance or exact-boundary EOF already reached
                self._finish_utterance_eof(s0)
                # Fall through to emit synthetic silence on the continuous 48 kHz timeline!
            else:
                # Queue-empty WITHOUT EOF is starvation, NEVER silent EOF!
                self._starvation_events += 1
                self._emit(
                    event="media.starvation",
                    turn=self._utterance_turn,
                    epoch=self._utterance_epoch,
                    outcome="starvation",
                    monotonic_ns=target_ns,
                    first_sample=s0,
                    end_sample=s1,
                    sample_rate=self.config.presentation_rate_hz,
                    valid_samples=0,
                    kind="starvation",
                    media_pts=s0,
                    binding_id=binding_id,
                    metadata={"remaining_pcm_samples": max(0, remaining_pcm)},
                )
                self._emit(
                    event="audio.emit",
                    turn=self._utterance_turn,
                    epoch=self._utterance_epoch,
                    monotonic_ns=target_ns + 100,
                    first_sample=s0,
                    end_sample=s1,
                    sample_rate=self.config.presentation_rate_hz,
                    valid_samples=cadence,
                    kind="synthetic_silence",
                    media_pts=s0,
                    binding_id=binding_id,
                )
                self._audio_packets_emitted += 1
                self._silence_samples_emitted += cadence
                self.next_audio_sample = s1
                return

        # Idle, lead-in silence, or post-EOF / post-cancel continuous silence on 48 kHz clock
        self._emit(
            event="audio.emit",
            turn=self.active_turn,
            epoch=self.active_epoch,
            monotonic_ns=target_ns,
            first_sample=s0,
            end_sample=s1,
            sample_rate=self.config.presentation_rate_hz,
            valid_samples=cadence,
            kind="synthetic_silence",
            media_pts=s0,
            binding_id=binding_id,
        )
        self._audio_packets_emitted += 1
        self._silence_samples_emitted += cadence
        self.next_audio_sample = s1

    def _finish_utterance_eof(self, eof_sample: int) -> None:
        if self._utterance_finished:
            return
        self._utterance_finished = True
        self._eof_events += 1
        self._emit(
            event="audio.eof",
            turn=self._utterance_turn,
            epoch=self._utterance_epoch,
            monotonic_ns=self._sample_to_monotonic_ns(eof_sample) + 200,
            first_sample=eof_sample,
            end_sample=eof_sample,
            sample_rate=self.config.presentation_rate_hz,
            valid_samples=0,
            kind="eof",
            media_pts=eof_sample,
            binding_id=self.active_binding_id,
        )

    def _emit_one_video_frame(self) -> None:
        v0 = self.next_video_sample
        cadence = self.config.video_cadence_samples
        v1 = v0 + cadence
        target_ns = self._sample_to_monotonic_ns(v0)
        fid = self.next_frame_id
        self.next_frame_id += 1
        self.next_video_sample = v1

        self._emit(
            event="video.frame",
            turn=self.active_turn,
            epoch=self.active_epoch,
            monotonic_ns=target_ns,
            first_sample=v0,
            end_sample=v1,
            sample_rate=self.config.presentation_rate_hz,
            valid_samples=cadence,
            kind="video_frame",
            media_pts=v0,
            frame_id=fid,
            binding_id=self.active_binding_id,
            character_revision=self.config.expected_character_revision,
            basis_revision=self.config.expected_basis_revision,
        )
        self._video_frames_emitted += 1

    def apply(self, action: ReplayAction) -> None:
        """Apply a single deterministic action to the replay timeline."""
        if self._fatal_error is not None:
            raise RuntimeError(f"Replay engine halted after fatal error: {self._fatal_error}")

        if isinstance(action, StartTurn):
            self._handle_start_turn(action)
        elif isinstance(action, PushSourceAudio):
            self._handle_push_source_audio(action)
        elif isinstance(action, PushMotionReady):
            self._handle_push_motion_ready(action)
        elif isinstance(action, PushEof):
            self._handle_push_eof(action)
        elif isinstance(action, AdvanceToSample):
            self._handle_advance_to_sample(action)
        elif isinstance(action, PlaybackAck):
            self._handle_playback_ack(action)
        elif isinstance(action, ApplyDiscontinuity):
            self._handle_discontinuity(action)
        elif isinstance(action, OverlapDecision):
            self._handle_overlap_decision(action)
        elif isinstance(action, AttemptReopenBinding):
            self._handle_reopen_binding(action)
        elif isinstance(action, PrimeAndResume):
            self._handle_prime_and_resume(action)
        elif isinstance(action, RecordCallerCapture):
            self._handle_caller_capture(action)
        else:
            raise TypeError(f"Unsupported replay action: {type(action).__name__}")

    def _handle_start_turn(self, action: StartTurn) -> None:
        if action.epoch < self.active_epoch:
            self._rejected_stale += 1
            self._emit(
                event="turn.start",
                turn=action.turn,
                epoch=action.epoch,
                outcome="rejected_stale_epoch",
                metadata={"active_epoch": self.active_epoch},
            )
            return

        if action.epoch > self.active_epoch:
            self._interpolation_barriers.append(
                {
                    "sample": self.next_audio_sample,
                    "reason": "epoch_advance",
                    "from_epoch": self.active_epoch,
                    "to_epoch": action.epoch,
                    "interpolation_allowed": False,
                }
            )
            self.active_epoch = action.epoch

        self.active_turn = action.turn
        anchor = self.next_audio_sample + action.lead_in_silence_samples
        self._mapper = SourceRateMapper(
            source_rate_hz=action.source_rate_hz,
            target_rate_hz=self.config.presentation_rate_hz,
            presentation_anchor_sample=anchor,
            resampler_delay_samples=action.resampler_delay_samples,
        )
        self._utterance_epoch = action.epoch
        self._utterance_turn = action.turn
        self._utterance_anchor_sample = anchor
        self._utterance_lead_in_samples = action.lead_in_silence_samples
        self._pcm_ready_end = anchor
        self._motion_ready_end = anchor
        self._utterance_speaking_started = False
        self._utterance_eof_received = False
        self._utterance_finished = False

        if action.binding_id is not None:
            existing = self.bindings.get(action.binding_id)
            if existing is not None and not existing.active:
                self._rejected_retired += 1
                self._emit(
                    event="track.bind",
                    turn=action.turn,
                    epoch=action.epoch,
                    outcome="rejected_retired_binding",
                    binding_id=action.binding_id,
                )
                return
            if existing is None:
                binding = TrackBinding(
                    binding_id=action.binding_id,
                    session=self.config.session_id,
                    epoch=action.epoch,
                    audio_sid=action.audio_sid or f"audio-{action.binding_id}",
                    video_sid=action.video_sid or f"video-{action.binding_id}",
                    active=True,
                    neutral_keyframe_decoded=True,
                    audio_primed=True,
                )
                self.bindings[action.binding_id] = binding
                self._emit(
                    event="track.bind",
                    turn=action.turn,
                    epoch=action.epoch,
                    binding_id=action.binding_id,
                    metadata={
                        "audio_sid": binding.audio_sid,
                        "video_sid": binding.video_sid,
                        "neutral_keyframe_decoded": True,
                        "audio_primed": True,
                    },
                )
            self.active_binding_id = action.binding_id

        self._emit(
            event="turn.start",
            turn=action.turn,
            epoch=action.epoch,
            binding_id=self.active_binding_id,
            media_pts=anchor,
            metadata={
                "source_rate_hz": action.source_rate_hz,
                "lead_in_silence_samples": action.lead_in_silence_samples,
                "resampler_delay_samples": action.resampler_delay_samples,
            },
        )

    def _handle_push_source_audio(self, action: PushSourceAudio) -> None:
        if action.epoch < self.active_epoch:
            self._rejected_stale += 1
            self._emit(
                event="tts.chunk",
                turn=action.turn,
                epoch=action.epoch,
                outcome="rejected_stale_epoch",
                first_sample=self.next_audio_sample,
                end_sample=self.next_audio_sample,
                sample_rate=self.config.presentation_rate_hz,
                valid_samples=0,
                kind="cancellation",
                metadata={"active_epoch": self.active_epoch, "dropped_source_samples": action.source_samples},
            )
            return

        if action.epoch > self.active_epoch or self._mapper is None or self._utterance_epoch != action.epoch:
            self._emit(
                event="tts.chunk",
                turn=action.turn,
                epoch=action.epoch,
                outcome="rejected_invalid_epoch",
                first_sample=self.next_audio_sample,
                end_sample=self.next_audio_sample,
                sample_rate=self.config.presentation_rate_hz,
                valid_samples=0,
                kind="cancellation",
            )
            return

        src_s0, src_s1, pres_s0, pres_s1 = self._mapper.push(action.source_samples)
        valid = pres_s1 - pres_s0

        if self._utterance_speaking_started and pres_s1 <= self.next_audio_sample and valid > 0:
            self._emit(
                event="tts.chunk",
                turn=action.turn,
                epoch=action.epoch,
                outcome="dropped",
                first_sample=pres_s0,
                end_sample=pres_s1,
                sample_rate=self.config.presentation_rate_hz,
                valid_samples=valid,
                kind=action.kind,
                source_sample_start=src_s0,
                source_sample_end=src_s1,
                source_rate_hz=self._mapper.source_rate_hz,
                source_clock_id=f"tts-source-{self._mapper.source_rate_hz}hz",
                media_pts=pres_s0,
                clause_id=action.clause_id,
                binding_id=self.active_binding_id,
                metadata={
                    "reason": "late_after_starvation",
                    "next_audio_sample": self.next_audio_sample,
                },
            )
            return

        self._pcm_ready_end = pres_s1

        interval = MappedInterval(
            epoch=action.epoch,
            turn=action.turn,
            source_rate_hz=self._mapper.source_rate_hz,
            source_start=src_s0,
            source_end=src_s1,
            presentation_start=pres_s0,
            presentation_end=pres_s1,
            valid_samples=valid,
            lead_in_silence_samples=self._utterance_lead_in_samples,
            clause_id=action.clause_id,
        )
        self._source_intervals.append(interval)

        if action.clause_id is not None and action.text_span is not None:
            existing_clause = next(
                (c for c in self._clauses if c.clause_id == action.clause_id and c.epoch == action.epoch),
                None,
            )
            if existing_clause is None:
                self._clauses.append(
                    ClauseSpan(
                        clause_id=action.clause_id,
                        epoch=action.epoch,
                        turn=action.turn,
                        text=action.text_span,
                        presentation_start=pres_s0,
                        presentation_end=pres_s1,
                    )
                )
            else:
                existing_clause.presentation_end = max(existing_clause.presentation_end, pres_s1)

        self._emit(
            event="tts.chunk",
            turn=action.turn,
            epoch=action.epoch,
            first_sample=pres_s0,
            end_sample=pres_s1,
            sample_rate=self.config.presentation_rate_hz,
            valid_samples=valid,
            kind=action.kind,
            source_sample_start=src_s0,
            source_sample_end=src_s1,
            source_rate_hz=self._mapper.source_rate_hz,
            source_clock_id=f"tts-source-{self._mapper.source_rate_hz}hz",
            media_pts=pres_s0,
            queue_age_ns=action.queue_age_ns,
            service_ns=action.service_ns,
            clause_id=action.clause_id,
            binding_id=self.active_binding_id,
            prepared_sample=self._pcm_ready_end,
        )

    def _handle_push_motion_ready(self, action: PushMotionReady) -> None:
        if action.epoch < self.active_epoch:
            self._rejected_stale += 1
            self._emit(
                event="pose.update",
                turn=action.turn,
                epoch=action.epoch,
                outcome="rejected_stale_epoch",
                first_sample=self.next_audio_sample,
                end_sample=self.next_audio_sample,
                sample_rate=self.config.presentation_rate_hz,
                valid_samples=0,
                kind="pose",
                character_revision=action.character_revision,
                basis_revision=action.basis_revision,
            )
            return

        # Fatal character/basis revision check (Plan §3.1: "A revision mismatch is fatal.")
        char_mismatch = (
            self.config.expected_character_revision is not None
            and action.character_revision != self.config.expected_character_revision
        )
        basis_mismatch = (
            self.config.expected_basis_revision is not None
            and action.basis_revision != self.config.expected_basis_revision
        )
        if char_mismatch or basis_mismatch:
            self._revision_mismatches += 1
            self._fatal_error = (
                f"Fatal pose revision mismatch: expected "
                f"({self.config.expected_character_revision!r}, {self.config.expected_basis_revision!r}), "
                f"got ({action.character_revision!r}, {action.basis_revision!r})"
            )
            self._emit(
                event="pose.update",
                turn=action.turn,
                epoch=action.epoch,
                outcome="rejected_revision_mismatch",
                first_sample=self.next_audio_sample,
                end_sample=self.next_audio_sample,
                sample_rate=self.config.presentation_rate_hz,
                valid_samples=0,
                kind="pose",
                character_revision=action.character_revision,
                basis_revision=action.basis_revision,
                metadata={"fatal": True, "reason": self._fatal_error},
            )
            return

        m_start = self._motion_ready_end if action.start_sample is None else action.start_sample
        m_end = max(m_start, action.end_sample)
        self._motion_ready_end = max(self._motion_ready_end, m_end)

        self._emit(
            event="pose.update",
            turn=action.turn,
            epoch=action.epoch,
            first_sample=m_start,
            end_sample=m_end,
            sample_rate=self.config.presentation_rate_hz,
            valid_samples=m_end - m_start,
            kind="pose",
            media_pts=m_start,
            service_ns=action.service_ns,
            character_revision=action.character_revision,
            basis_revision=action.basis_revision,
            binding_id=self.active_binding_id,
        )

    def _handle_push_eof(self, action: PushEof) -> None:
        if action.epoch < self.active_epoch:
            self._rejected_stale += 1
            self._emit(
                event="tts.eof",
                turn=action.turn,
                epoch=action.epoch,
                outcome="rejected_stale_epoch",
                first_sample=self.next_audio_sample,
                end_sample=self.next_audio_sample,
                sample_rate=self.config.presentation_rate_hz,
                valid_samples=0,
                kind="eof",
            )
            return

        if action.epoch in self._eof_seen_for_epoch:
            self._duplicate_eof_events += 1
            self._emit(
                event="tts.eof",
                turn=action.turn,
                epoch=action.epoch,
                outcome="duplicate_eof_ignored",
                first_sample=self._pcm_ready_end,
                end_sample=self._pcm_ready_end,
                sample_rate=self.config.presentation_rate_hz,
                valid_samples=0,
                kind="eof",
            )
            return

        self._eof_seen_for_epoch.add(action.epoch)
        self._utterance_eof_received = True

        if self._mapper is not None and not self._mapper.flushed:
            src_s0, src_s1, pres_s0, pres_s1 = self._mapper.flush_eof()
            flushed_valid = pres_s1 - pres_s0
            if flushed_valid > 0:
                self._pcm_ready_end = pres_s1
                self._source_intervals.append(
                    MappedInterval(
                        epoch=action.epoch,
                        turn=action.turn,
                        source_rate_hz=self._mapper.source_rate_hz,
                        source_start=src_s0,
                        source_end=src_s1,
                        presentation_start=pres_s0,
                        presentation_end=pres_s1,
                        valid_samples=flushed_valid,
                        lead_in_silence_samples=self._utterance_lead_in_samples,
                        flushed_from_eof=True,
                    )
                )
                self._emit(
                    event="tts.eof_flush",
                    turn=action.turn,
                    epoch=action.epoch,
                    first_sample=pres_s0,
                    end_sample=pres_s1,
                    sample_rate=self.config.presentation_rate_hz,
                    valid_samples=flushed_valid,
                    kind="speech",
                    source_sample_start=src_s0,
                    source_sample_end=src_s1,
                    source_rate_hz=self._mapper.source_rate_hz,
                    media_pts=pres_s0,
                    prepared_sample=self._pcm_ready_end,
                )

        self._emit(
            event="tts.eof",
            turn=action.turn,
            epoch=action.epoch,
            first_sample=self._pcm_ready_end,
            end_sample=self._pcm_ready_end,
            sample_rate=self.config.presentation_rate_hz,
            valid_samples=0,
            kind="eof",
            media_pts=self._pcm_ready_end,
            prepared_sample=self._pcm_ready_end,
        )

    def _handle_advance_to_sample(self, action: AdvanceToSample) -> None:
        if action.target_sample < self.next_audio_sample and action.target_sample < self.next_video_sample:
            raise ValueError(
                f"Cannot rewind timeline to {action.target_sample} "
                f"(audio={self.next_audio_sample}, video={self.next_video_sample})"
            )

        # Interleave 480-sample audio ticks and 1,600-sample video frames chronologically.
        while (
            self.next_audio_sample + self.config.audio_cadence_samples <= action.target_sample
            or self.next_video_sample + self.config.video_cadence_samples <= action.target_sample
        ):
            audio_due = (
                self.next_audio_sample + self.config.audio_cadence_samples <= action.target_sample
            )
            video_due = (
                self.next_video_sample + self.config.video_cadence_samples <= action.target_sample
            )
            if audio_due and (not video_due or self.next_audio_sample <= self.next_video_sample):
                self._emit_one_audio_tick()
            elif video_due:
                self._emit_one_video_frame()

    def _handle_playback_ack(self, action: PlaybackAck) -> None:
        if action.epoch < self.active_epoch:
            self._rejected_stale += 1
            self._emit(
                event="playback.ack",
                turn=action.turn,
                epoch=action.epoch,
                outcome="rejected_stale_epoch",
                presented_sample=action.presented_sample,
                sent_sample=action.sent_sample,
                uncertainty_ns=action.uncertainty_ns,
            )
            return

        self._last_presented_sample = max(self._last_presented_sample, action.presented_sample)
        if action.sent_sample is not None:
            self._last_sent_sample = max(self._last_sent_sample, action.sent_sample)

        confirmed_now: list[str] = []
        for clause in self._clauses:
            if (
                clause.epoch == action.epoch
                and not clause.confirmed
                and not clause.withheld
                and clause.presentation_end <= action.presented_sample
            ):
                clause.confirmed = True
                confirmed_now.append(clause.clause_id)
                self._delivered_history.append(
                    {
                        "clause_id": clause.clause_id,
                        "epoch": clause.epoch,
                        "turn": clause.turn,
                        "text": clause.text,
                        "presentation_start": clause.presentation_start,
                        "presentation_end": clause.presentation_end,
                        "interrupted_after": False,
                    }
                )

        self._emit(
            event="playback.ack",
            turn=action.turn,
            epoch=action.epoch,
            presented_sample=action.presented_sample,
            sent_sample=self._last_sent_sample,
            prepared_sample=self._pcm_ready_end if not self._utterance_finished else None,
            uncertainty_ns=action.uncertainty_ns,
            binding_id=self.active_binding_id,
            metadata={"confirmed_clauses": confirmed_now},
        )

    def _handle_discontinuity(self, action: ApplyDiscontinuity) -> None:
        if action.gap_samples < 0:
            raise ValueError("Discontinuity gap_samples must be non-negative")

        old_audio = self.next_audio_sample
        old_video = self.next_video_sample
        # Advance both audio and video cursors safely forward across discontinuity boundary.
        new_base = max(old_audio, old_video) + action.gap_samples
        # Align audio to 480-sample cadence and video to 1600-sample cadence at or after new_base.
        audio_rem = new_base % self.config.audio_cadence_samples
        new_audio = new_base if audio_rem == 0 else new_base + (self.config.audio_cadence_samples - audio_rem)
        video_rem = new_base % self.config.video_cadence_samples
        new_video = new_base if video_rem == 0 else new_base + (self.config.video_cadence_samples - video_rem)

        self._discontinuity_events += 1
        self._interpolation_barriers.append(
            {
                "sample": old_audio,
                "resumed_audio_sample": new_audio,
                "resumed_video_sample": new_video,
                "reason": f"discontinuity:{action.reason}",
                "interpolation_allowed": False,
            }
        )

        # Invalidate unfinished utterance across reconnect/discontinuity to avoid stale playback
        if not self._utterance_finished:
            self._utterance_finished = True

        target_ns = self._sample_to_monotonic_ns(new_audio) + action.clock_step_ns
        self._emit(
            event="discontinuity",
            turn=self.active_turn,
            epoch=self.active_epoch,
            outcome="discontinuity",
            monotonic_ns=target_ns,
            first_sample=old_audio,
            end_sample=new_audio,
            sample_rate=self.config.presentation_rate_hz,
            valid_samples=0,
            kind="discontinuity",
            media_pts=old_audio,
            binding_id=self.active_binding_id,
            metadata={
                "reason": action.reason,
                "gap_samples_requested": action.gap_samples,
                "audio_jump_samples": new_audio - old_audio,
                "video_jump_samples": new_video - old_video,
                "interpolation_allowed": False,
            },
        )

        self.next_audio_sample = new_audio
        self.next_video_sample = new_video

        if action.new_binding_id is not None:
            old_binding = self._active_binding()
            if old_binding is not None and old_binding.active:
                old_binding.active = False
                old_binding.retired_at_ns = self._monotonic_ns
                self._emit(
                    event="track.retire",
                    turn=self.active_turn,
                    epoch=self.active_epoch,
                    binding_id=old_binding.binding_id,
                    metadata={"reason": f"discontinuity:{action.reason}"},
                )

            self.active_epoch += 1
            new_binding = TrackBinding(
                binding_id=action.new_binding_id,
                session=self.config.session_id,
                epoch=self.active_epoch,
                audio_sid=action.audio_sid or f"audio-{action.new_binding_id}",
                video_sid=action.video_sid or f"video-{action.new_binding_id}",
                active=True,
                neutral_keyframe_decoded=action.reprime_neutral,
                audio_primed=action.reprime_neutral,
            )
            self.bindings[new_binding.binding_id] = new_binding
            self.active_binding_id = new_binding.binding_id
            self._emit(
                event="track.bind",
                turn=self.active_turn,
                epoch=self.active_epoch,
                binding_id=new_binding.binding_id,
                metadata={
                    "reason": "reconnect_reprime",
                    "neutral_keyframe_decoded": new_binding.neutral_keyframe_decoded,
                    "audio_primed": new_binding.audio_primed,
                },
            )

    def _handle_overlap_decision(self, action: OverlapDecision) -> None:
        if action.decision not in {"keep", "yield", "uncertain"}:
            raise ValueError(f"Invalid overlap decision: {action.decision!r}")

        presented = (
            self._last_presented_sample if action.presented_sample is None else action.presented_sample
        )
        sent = self._last_sent_sample if action.sent_sample is None else action.sent_sample
        prepared = self._pcm_ready_end if action.prepared_sample is None else action.prepared_sample

        if sent < presented:
            raise ValueError(f"sent_sample ({sent}) < presented_sample ({presented})")
        if prepared < sent:
            raise ValueError(f"prepared_sample ({prepared}) < sent_sample ({sent})")

        self._overlap_decisions.append(
            {
                "turn": action.turn,
                "epoch": action.epoch,
                "caller_text": action.caller_text,
                "decision": action.decision,
                "scene_ref": action.scene_ref,
                "presented_sample": presented,
                "sent_sample": sent,
                "prepared_sample": prepared,
            }
        )

        if action.decision in {"keep", "uncertain"}:
            self._emit(
                event="overlap.decision",
                turn=action.turn,
                epoch=self.active_epoch,
                binding_id=self.active_binding_id,
                presented_sample=presented,
                sent_sample=sent,
                prepared_sample=prepared,
                metadata={
                    "decision": action.decision,
                    "caller_text": action.caller_text,
                    "scene_ref": action.scene_ref,
                    "floor_retained": True,
                },
            )
            return

        # Hard interruption (decision == "yield"):
        # 1. Separate exposure bounds: unsent upstream vs already-sent receiver buffer.
        unsent_purged = prepared - sent
        receiver_suppressed = sent - presented
        old_epoch = self.active_epoch
        new_epoch = old_epoch + 1

        self._emit(
            event="cancel.request",
            turn=action.turn,
            epoch=old_epoch,
            presented_sample=presented,
            sent_sample=sent,
            prepared_sample=prepared,
            binding_id=self.active_binding_id,
            metadata={
                "caller_text": action.caller_text,
                "caller_partial": action.caller_partial,
                "scene_ref": action.scene_ref,
                "decision": "yield",
            },
        )

        # 2. Increment epoch BEFORE any blocking drain!
        self.active_epoch = new_epoch
        self._interpolation_barriers.append(
            {
                "sample": self.next_audio_sample,
                "reason": "hard_interruption",
                "from_epoch": old_epoch,
                "to_epoch": new_epoch,
                "interpolation_allowed": False,
            }
        )

        self._emit(
            event="cancel.commit",
            turn=action.turn,
            epoch=new_epoch,
            outcome="cancelled",
            presented_sample=presented,
            sent_sample=sent,
            prepared_sample=prepared,
            binding_id=self.active_binding_id,
            metadata={
                "from_epoch": old_epoch,
                "to_epoch": new_epoch,
                "unsent_purged_samples": unsent_purged,
                "receiver_suppressed_samples": receiver_suppressed,
                "unsent_purged_ms": round(unsent_purged * 1000.0 / self.config.presentation_rate_hz, 3),
                "receiver_suppressed_ms": round(
                    receiver_suppressed * 1000.0 / self.config.presentation_rate_hz, 3
                ),
            },
        )

        # 3. Purge unsent upstream PCM and mouth curves.
        self._emit(
            event="media.purge",
            turn=action.turn,
            epoch=new_epoch,
            outcome="cancelled",
            first_sample=sent,
            end_sample=prepared,
            sample_rate=self.config.presentation_rate_hz,
            valid_samples=0,
            kind="cancellation",
            media_pts=sent,
            binding_id=self.active_binding_id,
            metadata={"purged_samples": unsent_purged, "mouth_curves_purged": True},
        )

        # 4. Retire old track binding to suppress receiver-buffered samples.
        retired_binding_id: str | None = None
        old_binding = self._active_binding()
        if old_binding is not None and old_binding.active:
            old_binding.active = False
            old_binding.retired_at_ns = self._monotonic_ns
            retired_binding_id = old_binding.binding_id
            self._emit(
                event="track.retire",
                turn=action.turn,
                epoch=new_epoch,
                binding_id=retired_binding_id,
                presented_sample=presented,
                sent_sample=sent,
                metadata={
                    "receiver_suppressed_samples": receiver_suppressed,
                    "suppressed_interval": [presented, sent],
                },
            )
            self.active_binding_id = None

        # 5. Conservative delivered-history commit: retain ONLY confirmed clauses before presented_sample.
        retained_clauses: list[str] = []
        withheld_clauses: list[str] = []
        for clause in self._clauses:
            if clause.epoch != old_epoch:
                continue
            if clause.presentation_end <= presented:
                if not clause.confirmed:
                    clause.confirmed = True
                    self._delivered_history.append(
                        {
                            "clause_id": clause.clause_id,
                            "epoch": clause.epoch,
                            "turn": clause.turn,
                            "text": clause.text,
                            "presentation_start": clause.presentation_start,
                            "presentation_end": clause.presentation_end,
                            "interrupted_after": True,
                        }
                    )
                else:
                    # Mark latest confirmed entry from this epoch as interrupted after.
                    for entry in reversed(self._delivered_history):
                        if entry["clause_id"] == clause.clause_id and entry["epoch"] == old_epoch:
                            entry["interrupted_after"] = True
                            break
                retained_clauses.append(clause.clause_id)
            else:
                clause.withheld = True
                withheld_clauses.append(clause.clause_id)

        self._emit(
            event="history.commit",
            turn=action.turn,
            epoch=new_epoch,
            presented_sample=presented,
            metadata={
                "retained_clauses": retained_clauses,
                "withheld_clauses": withheld_clauses,
                "interrupted": True,
            },
        )

        self._interruption_exposures.append(
            {
                "epoch_from": old_epoch,
                "epoch_to": new_epoch,
                "presented_sample": presented,
                "sent_sample": sent,
                "prepared_sample": prepared,
                "unsent_purged_samples": unsent_purged,
                "receiver_suppressed_samples": receiver_suppressed,
                "retired_binding_id": retired_binding_id,
                "retained_clauses": retained_clauses,
                "withheld_clauses": withheld_clauses,
            }
        )

        # Clear active utterance state; continuous 48 kHz clock keeps running.
        self._utterance_finished = True
        self._utterance_speaking_started = False
        self._pcm_ready_end = self.next_audio_sample
        self._motion_ready_end = self.next_audio_sample
        self._mapper = None

    def _handle_reopen_binding(self, action: AttemptReopenBinding) -> None:
        binding = self.bindings.get(action.binding_id)
        if binding is not None and not binding.active:
            self._rejected_retired += 1
            self._emit(
                event="track.bind",
                turn=action.turn,
                epoch=action.epoch,
                outcome="rejected_retired_binding",
                binding_id=action.binding_id,
                metadata={"active_epoch": self.active_epoch},
            )
            return
        if action.epoch < self.active_epoch:
            self._rejected_stale += 1
            self._emit(
                event="track.bind",
                turn=action.turn,
                epoch=action.epoch,
                outcome="rejected_stale_epoch",
                binding_id=action.binding_id,
                metadata={"active_epoch": self.active_epoch},
            )

    def _handle_prime_and_resume(self, action: PrimeAndResume) -> None:
        if action.epoch < self.active_epoch:
            self._rejected_stale += 1
            self._emit(
                event="resume.ready",
                turn=action.turn,
                epoch=action.epoch,
                outcome="rejected_stale_epoch",
                binding_id=action.binding_id,
            )
            return

        existing = self.bindings.get(action.binding_id)
        if existing is not None and not existing.active:
            self._rejected_retired += 1
            self._emit(
                event="track.bind",
                turn=action.turn,
                epoch=action.epoch,
                outcome="rejected_retired_binding",
                binding_id=action.binding_id,
            )
            return

        if (
            self.config.expected_character_revision is not None
            and action.character_revision != self.config.expected_character_revision
        ) or (
            self.config.expected_basis_revision is not None
            and action.basis_revision != self.config.expected_basis_revision
        ):
            self._revision_mismatches += 1
            self._fatal_error = "Fatal revision mismatch on resume neutral keyframe"
            self._emit(
                event="resume.ready",
                turn=action.turn,
                epoch=action.epoch,
                outcome="rejected_revision_mismatch",
                binding_id=action.binding_id,
                character_revision=action.character_revision,
                basis_revision=action.basis_revision,
            )
            return

        if action.epoch > self.active_epoch:
            self.active_epoch = action.epoch

        new_binding = TrackBinding(
            binding_id=action.binding_id,
            session=self.config.session_id,
            epoch=action.epoch,
            audio_sid=action.audio_sid,
            video_sid=action.video_sid,
            active=True,
            neutral_keyframe_decoded=True,
            audio_primed=True,
        )
        self.bindings[new_binding.binding_id] = new_binding
        self.active_binding_id = new_binding.binding_id

        self._emit(
            event="track.bind",
            turn=action.turn,
            epoch=action.epoch,
            binding_id=new_binding.binding_id,
            metadata={
                "audio_sid": new_binding.audio_sid,
                "video_sid": new_binding.video_sid,
                "neutral_keyframe_decoded": True,
                "audio_primed": True,
            },
        )
        self._emit(
            event="resume.ready",
            turn=action.turn,
            epoch=action.epoch,
            binding_id=new_binding.binding_id,
            media_pts=self.next_audio_sample,
            character_revision=action.character_revision,
            basis_revision=action.basis_revision,
            metadata={"fresh_neutral_keyframe": True, "audio_primed": True},
        )

    def _handle_caller_capture(self, action: RecordCallerCapture) -> None:
        mapped_ns: int | None = None
        mapped_unc_ns: int | None = None
        for mapping in self.clock_mappings:
            if (
                mapping.source_clock_id == action.capture_clock_id
                and mapping.target_clock_id == self.config.clock_id
            ):
                mapped_ns, mapped_unc_ns = mapping.map_ns(action.capture_monotonic_ns)
                break

        self._emit(
            event="caller.capture",
            turn=action.turn,
            epoch=self.active_epoch,
            clock_id=action.capture_clock_id,
            monotonic_ns=action.capture_monotonic_ns,
            capture_sample=action.capture_sample,
            uncertainty_ns=action.uncertainty_ns,
            metadata={
                "mapped_presentation_ns": mapped_ns,
                "mapping_uncertainty_ns": mapped_unc_ns,
                "note": action.note,
            },
        )

    def run(self, actions: Sequence[ReplayAction]) -> ReplaySummary:
        """Execute a deterministic sequence of actions and validate the emitted trace."""
        for action in actions:
            if self._fatal_error is not None:
                break
            self.apply(action)

        validation = validate_trace_events(
            self.events,
            expected_character_revision=self.config.expected_character_revision,
            expected_basis_revision=self.config.expected_basis_revision,
            clock_mappings=self.clock_mappings,
            check_presentation_cadence=True,
            audio_cadence_samples=self.config.audio_cadence_samples,
            video_cadence_samples=self.config.video_cadence_samples,
            presentation_sample_rate_hz=self.config.presentation_rate_hz,
        )

        return ReplaySummary(
            run_id=self.config.run_id,
            session_id=self.config.session_id,
            trace_kind=self.config.trace_kind,
            seed=self.config.seed,
            ok=validation.ok and self._fatal_error is None,
            fatal_error=self._fatal_error,
            final_epoch=self.active_epoch,
            final_audio_sample=self.next_audio_sample,
            final_video_sample=self.next_video_sample,
            audio_packets_emitted=self._audio_packets_emitted,
            video_frames_emitted=self._video_frames_emitted,
            valid_speech_samples_emitted=self._valid_speech_samples_emitted,
            padding_samples_emitted=self._padding_samples_emitted,
            silence_samples_emitted=self._silence_samples_emitted,
            safe_lead_min_samples=self._safe_lead_min,
            safe_lead_final_samples=self._safe_lead_final,
            rejected_stale_events=self._rejected_stale,
            rejected_retired_binding_events=self._rejected_retired,
            revision_mismatch_events=self._revision_mismatches,
            starvation_events=self._starvation_events,
            discontinuity_events=self._discontinuity_events,
            eof_events=self._eof_events,
            duplicate_eof_events=self._duplicate_eof_events,
            source_intervals=[i.to_dict() for i in self._source_intervals],
            interruption_exposures=list(self._interruption_exposures),
            overlap_decisions=list(self._overlap_decisions),
            delivered_history=list(self._delivered_history),
            interpolation_barriers=list(self._interpolation_barriers),
            validation=validation.to_dict(),
        )


def replay_trace_file(
    trace_path: Path,
    *,
    expected_character_revision: str | None = None,
    expected_basis_revision: str | None = None,
    check_presentation_cadence: bool = True,
) -> ValidationResult:
    """Read and validate an existing JSONL trace file."""
    records = read_jsonl(trace_path)
    return validate_trace_events(
        records,
        expected_character_revision=expected_character_revision,
        expected_basis_revision=expected_basis_revision,
        check_presentation_cadence=check_presentation_cadence,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m v3.eval.replay",
        description="V3 R0 deterministic sample-clock replay, trace validation, and run manifest CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # fixtures subcommand
    p_fix = sub.add_parser("fixtures", help="List or execute built-in R0 deterministic fixtures.")
    fix_sub = p_fix.add_subparsers(dest="fixtures_cmd", required=True)

    fix_sub.add_parser("list", help="List available R0 fixtures.")

    p_run = fix_sub.add_parser("run", help="Run one or all built-in deterministic fixtures.")
    p_run.add_argument("name", nargs="?", default=None, help="Fixture name to run (omit with --all).")
    p_run.add_argument("--all", action="store_true", help="Run all built-in R0 fixtures.")
    p_run.add_argument("--seed", type=int, default=42, help="Deterministic fixture seed.")
    p_run.add_argument("--cpu-only", action="store_true", help="Skip GPU queries in run manifests.")
    p_run.add_argument("--profile", type=Path, default=DEFAULT_PROFILE_PATH, help="Path to eval/profile.toml.")
    p_run.add_argument("--scenes", type=Path, default=DEFAULT_SCENES_PATH, help="Path to docs/v3/scenes.json.")
    p_run.add_argument(
        "--character-manifest",
        type=Path,
        default=DEFAULT_CHARACTER_MANIFEST_PATH,
        help="Optional R1 character manifest path (allowed absent in R0).",
    )
    p_run.add_argument(
        "--require-character-manifest",
        action="store_true",
        help="Fail explicitly if R1 character manifest is absent.",
    )
    p_run.add_argument(
        "--require-asset",
        type=Path,
        action="append",
        default=[],
        help="Extra asset path that must exist (repeatable).",
    )
    p_run.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Output directory under ignored v3/artifacts/r0/.",
    )
    p_run.add_argument(
        "--deterministic-utc",
        type=str,
        default=None,
        help="Optional fixed UTC string for deterministic manifest snapshots.",
    )

    # validate subcommand
    p_val = sub.add_parser("validate", help="Validate a JSONL event trace against the V3 schema.")
    p_val.add_argument("trace_path", type=Path, help="Path to JSONL trace file.")
    p_val.add_argument("--expected-character-revision", type=str, default=None)
    p_val.add_argument("--expected-basis-revision", type=str, default=None)
    p_val.add_argument("--no-cadence-check", action="store_true", help="Skip 480/1600 cadence continuity check.")
    p_val.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")

    # manifest subcommand
    p_man = sub.add_parser("manifest", help="Generate and validate a V3 run provenance manifest.")
    p_man.add_argument("--run-id", type=str, default="r0-provenance-check")
    p_man.add_argument("--trace-kind", choices=["synthetic", "measured"], default="synthetic")
    p_man.add_argument(
        "--cold-or-warm",
        choices=["synthetic_fixture", "cold", "warm", "unmeasured"],
        default="synthetic_fixture",
    )
    p_man.add_argument("--seed", type=int, default=42)
    p_man.add_argument("--cpu-only", action="store_true", help="Skip GPU queries explicitly.")
    p_man.add_argument("--profile", type=Path, default=DEFAULT_PROFILE_PATH)
    p_man.add_argument("--scenes", type=Path, default=DEFAULT_SCENES_PATH)
    p_man.add_argument("--character-manifest", type=Path, default=DEFAULT_CHARACTER_MANIFEST_PATH)
    p_man.add_argument("--require-character-manifest", action="store_true")
    p_man.add_argument("--require-asset", type=Path, action="append", default=[])
    p_man.add_argument("--trace", type=Path, default=None, help="Optional existing JSONL trace to hash & validate.")
    p_man.add_argument("--output", type=Path, default=None, help="Optional manifest JSON output path.")

    # scenes subcommand
    p_sc = sub.add_parser("scenes", help="Inspect docs/v3/scenes.json read-only.")
    p_sc.add_argument("--scenes", type=Path, default=DEFAULT_SCENES_PATH)
    p_sc.add_argument("--group", type=str, default=None, help="Filter scenes by group.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    # Local import avoids circular dependency between replay.py and fixtures.py
    from v3.eval.fixtures import (
        FIXTURE_REGISTRY,
        evaluate_worked_interruption_pair,
        run_named_fixture,
    )

    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "scenes":
            catalog = load_scenes(args.scenes)
            items = catalog.by_group(args.group) if args.group else list(catalog.scenes)
            payload = {
                "path": str(catalog.path.relative_to(REPO_ROOT))
                if catalog.path.is_relative_to(REPO_ROOT)
                else catalog.path.name,
                "sha256": catalog.sha256,
                "status": catalog.status,
                "total_scenes": len(catalog.scenes),
                "matched_scenes": len(items),
                "scenes": items,
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0

        if args.command == "validate":
            result = replay_trace_file(
                args.trace_path,
                expected_character_revision=args.expected_character_revision,
                expected_basis_revision=args.expected_basis_revision,
                check_presentation_cadence=not args.no_cadence_check,
            )
            payload = result.to_dict()
            text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(text, encoding="utf-8")
            print(text, end="")
            return 0 if result.ok else 1

        if args.command == "manifest":
            profile = load_profile(args.profile)
            assets = inspect_assets(
                profile,
                scenes_path=args.scenes,
                character_manifest_path=args.character_manifest,
                require_character_manifest=args.require_character_manifest,
                extra_required_assets=args.require_asset,
            )
            trace_count: int | None = None
            trace_valid: bool | None = None
            if args.trace is not None:
                val = replay_trace_file(args.trace)
                trace_count = val.event_count
                trace_valid = val.ok

            manifest = build_run_manifest(
                run_id=args.run_id,
                trace_kind=args.trace_kind,
                cold_or_warm=args.cold_or_warm,
                seed=args.seed,
                fixture_or_mode="r0_manifest",
                profile=profile,
                asset_records=assets,
                cpu_only=args.cpu_only,
                trace_path=args.trace,
                trace_event_count=trace_count,
                trace_schema_valid=trace_valid,
            )
            manifest_issues = validate_run_manifest(manifest)
            missing = missing_required_assets(assets)
            if args.output is not None:
                write_manifest(manifest, args.output)
            print(json.dumps(manifest, indent=2, sort_keys=True))
            if manifest_issues:
                for issue in manifest_issues:
                    print(f"manifest validation error: {issue.code}: {issue.message}", file=sys.stderr)
                return 1
            if missing:
                names = ", ".join(f"{m.name} ({m.path}: {m.status})" for m in missing)
                print(f"missing required assets: {names}", file=sys.stderr)
                return 2
            return 0

        if args.command == "fixtures":
            if args.fixtures_cmd == "list":
                listing = [
                    {
                        "name": name,
                        "description": spec.description,
                        "scene_refs": list(spec.scene_refs),
                        "expect_fatal": spec.expect_fatal,
                    }
                    for name, spec in FIXTURE_REGISTRY.items()
                ]
                print(json.dumps({"fixtures": listing}, indent=2, sort_keys=True))
                return 0

            if args.fixtures_cmd == "run":
                if not args.all and not args.name:
                    print("error: specify a fixture name or --all", file=sys.stderr)
                    return 2
                names = list(FIXTURE_REGISTRY.keys()) if args.all else [args.name]
                for name in names:
                    if name not in FIXTURE_REGISTRY:
                        print(f"error: unknown fixture {name!r}", file=sys.stderr)
                        return 2

                profile = load_profile(args.profile)
                assets = inspect_assets(
                    profile,
                    scenes_path=args.scenes,
                    character_manifest_path=args.character_manifest,
                    require_character_manifest=args.require_character_manifest,
                    extra_required_assets=args.require_asset,
                )
                missing = missing_required_assets(assets)

                out_dir: Path = args.output_dir
                out_dir.mkdir(parents=True, exist_ok=True)

                results_map: dict[str, dict[str, Any]] = {}
                summaries_by_name: dict[str, ReplaySummary] = {}
                all_passed = True

                for name in names:
                    spec = FIXTURE_REGISTRY[name]
                    events, summary, clock_mappings = run_named_fixture(name, seed=args.seed)
                    summaries_by_name[name] = summary

                    trace_file = out_dir / f"{name}.jsonl"
                    summary_file = out_dir / f"{name}.summary.json"
                    manifest_file = out_dir / f"{name}.manifest.json"

                    write_jsonl(events, trace_file)
                    summary_file.write_text(
                        json.dumps(summary.to_dict(), indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )

                    manifest = build_run_manifest(
                        run_id=summary.run_id,
                        trace_kind="synthetic",
                        cold_or_warm="synthetic_fixture",
                        seed=args.seed,
                        fixture_or_mode=f"fixture:{name}",
                        profile=profile,
                        asset_records=assets,
                        clock_mappings=clock_mappings,
                        cpu_only=args.cpu_only,
                        trace_path=trace_file,
                        trace_event_count=len(events),
                        trace_schema_valid=summary.validation["ok"],
                        created_utc=args.deterministic_utc,
                        extra_notes=[spec.description],
                    )
                    manifest_issues = validate_run_manifest(manifest)
                    write_manifest(manifest, manifest_file)

                    expected_ok = not spec.expect_fatal
                    fixture_passed = (
                        summary.validation["ok"]
                        and (summary.ok == expected_ok)
                        and len(manifest_issues) == 0
                    )
                    if not fixture_passed:
                        all_passed = False

                    results_map[name] = {
                        "passed": fixture_passed,
                        "expect_fatal": spec.expect_fatal,
                        "replay_ok": summary.ok,
                        "fatal_error": summary.fatal_error,
                        "event_count": len(events),
                        "schema_valid": summary.validation["ok"],
                        "manifest_valid": len(manifest_issues) == 0,
                        "trace_file": str(trace_file),
                        "summary_file": str(summary_file),
                        "manifest_file": str(manifest_file),
                    }

                matched_pair_report: dict[str, Any] | None = None
                if (
                    "worked_interruption_yield" in summaries_by_name
                    and "worked_interruption_keep_control" in summaries_by_name
                ):
                    matched_pair_report = evaluate_worked_interruption_pair(
                        summaries_by_name["worked_interruption_yield"],
                        summaries_by_name["worked_interruption_keep_control"],
                    )
                    if not matched_pair_report["matched_pair_passed"]:
                        all_passed = False

                report = {
                    "all_passed": all_passed and len(missing) == 0,
                    "missing_required_assets": [m.to_dict() for m in missing],
                    "matched_pair_check": matched_pair_report,
                    "fixtures": results_map,
                }
                print(json.dumps(report, indent=2, sort_keys=True))
                if missing:
                    return 2
                return 0 if all_passed else 1

    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
