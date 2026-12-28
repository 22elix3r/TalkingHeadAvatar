"""V3 canonical JSONL event schema, clock mapping, and strict trace validator.

Enforces the contracts in V3_ONE_AVATAR_PLAN.md §3.1, docs/v3/TRIALS.md, and v3/AGENTS.md:
- Required per-event fields: schema_version, run, session, turn, epoch, sequence,
  event, clock_id, monotonic_ns, trace_kind, outcome.
- Half-open integer sample intervals [first_sample, end_sample) with sample_rate,
  valid_samples, and explicit kind distinguishing speech, synthetic_silence,
  real_silence, eof, padding, starvation, cancellation, discontinuity, video_frame, pose.
- Mandatory character_revision and basis_revision on pose events; mismatch is fatal.
- Explicit source-to-presentation interval fields with source_rate_hz.
- Monotonic timestamps per (session, clock_id), strictly increasing sequence per session,
  epoch fencing (no accepted stale epoch media), retired binding fencing, and explicit
  synthetic vs measured separation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

EVENT_SCHEMA_VERSION = 1

TRACE_KINDS = frozenset({"synthetic", "measured"})

MEDIA_KINDS = frozenset(
    {
        "speech",
        "synthetic_silence",
        "real_silence",
        "eof",
        "padding",
        "starvation",
        "cancellation",
        "discontinuity",
        "video_frame",
        "pose",
    }
)

VALID_OUTCOMES = frozenset(
    {
        "ok",
        "rejected_stale_epoch",
        "rejected_retired_binding",
        "rejected_invalid_epoch",
        "rejected_revision_mismatch",
        "cancelled",
        "starvation",
        "discontinuity",
        "duplicate_eof_ignored",
        "error",
        "dropped",
        "pending",
    }
)

MEDIA_EVENT_PREFIXES = ("audio.", "tts.", "video.", "media.")
POSE_EVENT_PREFIXES = ("pose.",)
MEDIA_FIELD_NAMES = ("first_sample", "end_sample", "sample_rate", "valid_samples", "kind")
SOURCE_MAPPING_FIELD_NAMES = ("source_sample_start", "source_sample_end", "source_rate_hz")


def _reject_nonfinite(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {constant}")


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class ClockMapping:
    """Explicit mapping between two clock domains with drift and uncertainty."""

    source_clock_id: str
    target_clock_id: str
    offset_ns: int
    drift_ppm: float = 0.0
    uncertainty_ns: int = 0
    anchor_source_ns: int = 0

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not _is_nonempty_str(self.source_clock_id):
            errors.append("source_clock_id must be a non-empty string")
        if not _is_nonempty_str(self.target_clock_id):
            errors.append("target_clock_id must be a non-empty string")
        if self.source_clock_id == self.target_clock_id:
            errors.append("source_clock_id and target_clock_id must differ")
        if not _is_exact_int(self.offset_ns):
            errors.append("offset_ns must be an exact integer")
        if not _is_exact_int(self.anchor_source_ns):
            errors.append("anchor_source_ns must be an exact integer")
        if not _is_exact_int(self.uncertainty_ns) or self.uncertainty_ns < 0:
            errors.append("uncertainty_ns must be a non-negative integer")
        if not _is_finite_number(self.drift_ppm):
            errors.append("drift_ppm must be a finite number")
        return errors

    def map_ns(self, source_ns: int) -> tuple[int, int]:
        """Map `source_ns` into `target_clock_id` domain; returns (mapped_ns, uncertainty_ns)."""
        if not _is_exact_int(source_ns):
            raise TypeError("source_ns must be an exact integer")
        delta = source_ns - self.anchor_source_ns
        # Exact rational drift adjustment: delta * (1 + drift_ppm / 1_000_000)
        drift_frac = Fraction(delta) * Fraction(str(self.drift_ppm)) / Fraction(1_000_000)
        mapped = source_ns + self.offset_ns + round(drift_frac)
        return int(mapped), self.uncertainty_ns

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def elapsed_mapped_ns(
    start_clock_id: str,
    start_monotonic_ns: int,
    end_clock_id: str,
    end_monotonic_ns: int,
    clock_mappings: Sequence[ClockMapping] = (),
) -> tuple[int, int]:
    """Compute (elapsed_ns, uncertainty_ns) without unmapped cross-clock subtraction."""
    if start_clock_id == end_clock_id:
        return end_monotonic_ns - start_monotonic_ns, 0

    for mapping in clock_mappings:
        if mapping.source_clock_id == start_clock_id and mapping.target_clock_id == end_clock_id:
            mapped_start, unc = mapping.map_ns(start_monotonic_ns)
            return end_monotonic_ns - mapped_start, unc
        if mapping.source_clock_id == end_clock_id and mapping.target_clock_id == start_clock_id:
            mapped_end, unc = mapping.map_ns(end_monotonic_ns)
            return mapped_end - start_monotonic_ns, unc

    raise ValueError(
        f"Refused unmapped cross-clock subtraction between {start_clock_id!r} and {end_clock_id!r}"
    )


@dataclass(frozen=True)
class TraceEvent:
    """Canonical V3 JSONL trace event."""

    run: str
    session: str
    turn: str
    epoch: int
    sequence: int
    event: str
    clock_id: str
    monotonic_ns: int
    trace_kind: str = "synthetic"
    outcome: str = "ok"
    schema_version: int = EVENT_SCHEMA_VERSION

    # Media interval fields: half-open [first_sample, end_sample)
    first_sample: int | None = None
    end_sample: int | None = None
    sample_rate: int | None = None
    valid_samples: int | None = None
    kind: str | None = None

    # Source mapping fields: half-open [source_sample_start, source_sample_end)
    source_sample_start: int | None = None
    source_sample_end: int | None = None
    source_rate_hz: int | None = None
    source_clock_id: str | None = None

    # Presentation & timing fields (explicit units: samples, frames, ns)
    capture_sample: int | None = None
    media_pts: int | None = None
    frame_id: int | None = None
    queue_age_ns: int | None = None
    service_ns: int | None = None
    uncertainty_ns: int | None = None

    # Pose / character provenance
    character_revision: str | None = None
    basis_revision: str | None = None

    # Interruption, binding, exposure, and delivered-history fields
    clause_id: str | None = None
    binding_id: str | None = None
    presented_sample: int | None = None
    sent_sample: int | None = None
    prepared_sample: int | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        return {k: v for k, v in raw.items() if v is not None}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TraceEvent:
        allowed = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(data.keys()) - allowed)
        if unknown:
            raise ValueError(f"Unknown TraceEvent fields: {unknown}")
        return cls(**dict(data))


@dataclass(frozen=True)
class ValidationIssue:
    """Single schema or stream invariant violation."""

    code: str
    message: str
    line_number: int | None = None
    field: str | None = None
    fatal: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ValidationResult:
    """Complete validation outcome for a trace."""

    ok: bool
    event_count: int
    issues: tuple[ValidationIssue, ...]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "event_count": self.event_count,
            "issues": [issue.to_dict() for issue in self.issues],
            "summary": self.summary,
        }


def _check_nested_finite(obj: Any, path: str, line_number: int | None, issues: list[ValidationIssue]) -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        issues.append(
            ValidationIssue(
                code="non_finite_float",
                message=f"Non-finite float in {path}",
                line_number=line_number,
                field=path,
            )
        )
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_nested_finite(v, f"{path}.{k}", line_number, issues)
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _check_nested_finite(item, f"{path}[{idx}]", line_number, issues)


def validate_event_dict(
    raw: Any,
    *,
    line_number: int | None = None,
    expected_character_revision: str | None = None,
    expected_basis_revision: str | None = None,
) -> list[ValidationIssue]:
    """Validate a single event dictionary against the V3 event schema."""
    issues: list[ValidationIssue] = []
    if not isinstance(raw, Mapping):
        return [
            ValidationIssue(
                code="not_an_object",
                message="Event must be a JSON object",
                line_number=line_number,
            )
        ]

    allowed_fields = set(TraceEvent.__dataclass_fields__.keys())
    unknown = sorted(set(raw.keys()) - allowed_fields)
    if unknown:
        issues.append(
            ValidationIssue(
                code="unknown_fields",
                message=f"Unknown event fields: {unknown}",
                line_number=line_number,
            )
        )

    if not _is_exact_int(raw.get("schema_version")) or raw["schema_version"] != EVENT_SCHEMA_VERSION:
        issues.append(
            ValidationIssue(
                code="invalid_schema_version",
                message=f"schema_version must be integer {EVENT_SCHEMA_VERSION}",
                line_number=line_number,
                field="schema_version",
            )
        )

    for str_field in ("run", "session", "turn", "event", "clock_id", "trace_kind", "outcome"):
        if not _is_nonempty_str(raw.get(str_field)):
            issues.append(
                ValidationIssue(
                    code="missing_or_invalid_string",
                    message=f"Required field {str_field!r} must be a non-empty string",
                    line_number=line_number,
                    field=str_field,
                )
            )

    trace_kind = raw.get("trace_kind")
    if isinstance(trace_kind, str) and trace_kind not in TRACE_KINDS:
        issues.append(
            ValidationIssue(
                code="invalid_trace_kind",
                message=f"trace_kind must be one of {sorted(TRACE_KINDS)}, got {trace_kind!r}",
                line_number=line_number,
                field="trace_kind",
            )
        )

    outcome = raw.get("outcome")
    if isinstance(outcome, str) and outcome not in VALID_OUTCOMES:
        issues.append(
            ValidationIssue(
                code="invalid_outcome",
                message=f"outcome must be one of {sorted(VALID_OUTCOMES)}, got {outcome!r}",
                line_number=line_number,
                field="outcome",
            )
        )

    for int_field in ("epoch", "sequence", "monotonic_ns"):
        val = raw.get(int_field)
        if not _is_exact_int(val) or val < 0:
            issues.append(
                ValidationIssue(
                    code="invalid_nonneg_int",
                    message=f"Required field {int_field!r} must be a non-negative integer",
                    line_number=line_number,
                    field=int_field,
                )
            )

    optional_nonneg_ints = (
        "capture_sample",
        "media_pts",
        "frame_id",
        "queue_age_ns",
        "service_ns",
        "uncertainty_ns",
        "presented_sample",
        "sent_sample",
        "prepared_sample",
    )
    for opt_int in optional_nonneg_ints:
        if opt_int in raw and raw[opt_int] is not None:
            val = raw[opt_int]
            if not _is_exact_int(val) or val < 0:
                issues.append(
                    ValidationIssue(
                        code="invalid_optional_int",
                        message=f"Optional field {opt_int!r} must be a non-negative integer",
                        line_number=line_number,
                        field=opt_int,
                    )
                )

    event_name = raw.get("event") if isinstance(raw.get("event"), str) else ""
    has_any_media = any(raw.get(f) is not None for f in MEDIA_FIELD_NAMES)
    requires_media = has_any_media or event_name.startswith(MEDIA_EVENT_PREFIXES)
    if requires_media:
        missing_media = [f for f in MEDIA_FIELD_NAMES if raw.get(f) is None]
        if missing_media:
            issues.append(
                ValidationIssue(
                    code="incomplete_media_fields",
                    message=f"Media event requires all fields {MEDIA_FIELD_NAMES}; missing {missing_media}",
                    line_number=line_number,
                )
            )
        else:
            first_s = raw["first_sample"]
            end_s = raw["end_sample"]
            rate = raw["sample_rate"]
            valid_s = raw["valid_samples"]
            kind = raw["kind"]

            if not _is_exact_int(first_s) or first_s < 0:
                issues.append(
                    ValidationIssue(
                        code="invalid_first_sample",
                        message="first_sample must be a non-negative integer",
                        line_number=line_number,
                        field="first_sample",
                    )
                )
            if not _is_exact_int(end_s) or end_s < 0:
                issues.append(
                    ValidationIssue(
                        code="invalid_end_sample",
                        message="end_sample must be a non-negative integer",
                        line_number=line_number,
                        field="end_sample",
                    )
                )
            if not _is_exact_int(rate) or rate <= 0:
                issues.append(
                    ValidationIssue(
                        code="invalid_sample_rate",
                        message="sample_rate must be a positive integer (Hz)",
                        line_number=line_number,
                        field="sample_rate",
                    )
                )
            if not _is_exact_int(valid_s) or valid_s < 0:
                issues.append(
                    ValidationIssue(
                        code="invalid_valid_samples",
                        message="valid_samples must be a non-negative integer",
                        line_number=line_number,
                        field="valid_samples",
                    )
                )
            if not isinstance(kind, str) or kind not in MEDIA_KINDS:
                issues.append(
                    ValidationIssue(
                        code="invalid_media_kind",
                        message=f"kind must be one of {sorted(MEDIA_KINDS)}, got {kind!r}",
                        line_number=line_number,
                        field="kind",
                    )
                )
            if _is_exact_int(first_s) and _is_exact_int(end_s):
                if end_s < first_s:
                    issues.append(
                        ValidationIssue(
                            code="invalid_half_open_interval",
                            message=f"Half-open interval requires end_sample >= first_sample; got [{first_s}, {end_s})",
                            line_number=line_number,
                            field="end_sample",
                        )
                    )
                elif _is_exact_int(valid_s):
                    span = end_s - first_s
                    if valid_s > span:
                        issues.append(
                            ValidationIssue(
                                code="valid_samples_exceeds_interval",
                                message=f"valid_samples ({valid_s}) exceeds interval length ({span})",
                                line_number=line_number,
                                field="valid_samples",
                            )
                        )
                    if kind == "padding" and valid_s != 0:
                        issues.append(
                            ValidationIssue(
                                code="padding_has_valid_samples",
                                message="Padding media events must have valid_samples == 0",
                                line_number=line_number,
                                field="valid_samples",
                            )
                        )
                    if kind == "eof" and valid_s != 0 and end_s == first_s:
                        issues.append(
                            ValidationIssue(
                                code="eof_invalid_samples",
                                message="Zero-length EOF event must have valid_samples == 0",
                                line_number=line_number,
                                field="valid_samples",
                            )
                        )

    has_any_source = any(raw.get(f) is not None for f in SOURCE_MAPPING_FIELD_NAMES)
    if has_any_source:
        missing_src = [f for f in SOURCE_MAPPING_FIELD_NAMES if raw.get(f) is None]
        if missing_src:
            issues.append(
                ValidationIssue(
                    code="incomplete_source_mapping",
                    message=f"Source mapping requires {SOURCE_MAPPING_FIELD_NAMES}; missing {missing_src}",
                    line_number=line_number,
                )
            )
        else:
            s0 = raw["source_sample_start"]
            s1 = raw["source_sample_end"]
            sr = raw["source_rate_hz"]
            if not _is_exact_int(s0) or s0 < 0:
                issues.append(
                    ValidationIssue(
                        code="invalid_source_sample_start",
                        message="source_sample_start must be a non-negative integer",
                        line_number=line_number,
                        field="source_sample_start",
                    )
                )
            if not _is_exact_int(s1) or s1 < 0:
                issues.append(
                    ValidationIssue(
                        code="invalid_source_sample_end",
                        message="source_sample_end must be a non-negative integer",
                        line_number=line_number,
                        field="source_sample_end",
                    )
                )
            if not _is_exact_int(sr) or sr <= 0:
                issues.append(
                    ValidationIssue(
                        code="invalid_source_rate_hz",
                        message="source_rate_hz must be a positive integer (Hz)",
                        line_number=line_number,
                        field="source_rate_hz",
                    )
                )
            if _is_exact_int(s0) and _is_exact_int(s1) and s1 < s0:
                issues.append(
                    ValidationIssue(
                        code="invalid_source_interval",
                        message=f"source_sample_end ({s1}) < source_sample_start ({s0})",
                        line_number=line_number,
                        field="source_sample_end",
                    )
                )

    is_pose_event = event_name.startswith(POSE_EVENT_PREFIXES) or raw.get("kind") == "pose"
    if is_pose_event:
        char_rev = raw.get("character_revision")
        basis_rev = raw.get("basis_revision")
        if not _is_nonempty_str(char_rev):
            issues.append(
                ValidationIssue(
                    code="missing_character_revision",
                    message="Pose events must declare character_revision",
                    line_number=line_number,
                    field="character_revision",
                )
            )
        if not _is_nonempty_str(basis_rev):
            issues.append(
                ValidationIssue(
                    code="missing_basis_revision",
                    message="Pose events must declare basis_revision",
                    line_number=line_number,
                    field="basis_revision",
                )
            )
        if outcome == "ok":
            if expected_character_revision is not None and char_rev != expected_character_revision:
                issues.append(
                    ValidationIssue(
                        code="fatal_character_revision_mismatch",
                        message=(
                            f"Fatal character_revision mismatch: expected {expected_character_revision!r}, "
                            f"got {char_rev!r}"
                        ),
                        line_number=line_number,
                        field="character_revision",
                    )
                )
            if expected_basis_revision is not None and basis_rev != expected_basis_revision:
                issues.append(
                    ValidationIssue(
                        code="fatal_basis_revision_mismatch",
                        message=(
                            f"Fatal basis_revision mismatch: expected {expected_basis_revision!r}, "
                            f"got {basis_rev!r}"
                        ),
                        line_number=line_number,
                        field="basis_revision",
                    )
                )

    if "metadata" in raw and raw["metadata"] is not None:
        if not isinstance(raw["metadata"], Mapping):
            issues.append(
                ValidationIssue(
                    code="invalid_metadata",
                    message="metadata must be a JSON object when present",
                    line_number=line_number,
                    field="metadata",
                )
            )
        else:
            _check_nested_finite(raw["metadata"], "metadata", line_number, issues)

    return issues


def validate_trace_events(
    events: Sequence[Mapping[str, Any] | TraceEvent],
    *,
    expected_character_revision: str | None = None,
    expected_basis_revision: str | None = None,
    clock_mappings: Sequence[ClockMapping] = (),
    allow_mixed_trace_kind: bool = False,
    check_presentation_cadence: bool = True,
    audio_cadence_samples: int = 480,
    video_cadence_samples: int = 1600,
    presentation_sample_rate_hz: int = 48000,
) -> ValidationResult:
    """Validate individual events and cross-event timeline/epoch/cadence invariants."""
    issues: list[ValidationIssue] = []

    for mapping in clock_mappings:
        for err in mapping.validate():
            issues.append(ValidationIssue(code="invalid_clock_mapping", message=err))

    last_monotonic_by_clock: dict[tuple[str, str], int] = {}
    last_seq_by_session: dict[str, int] = {}
    trace_kind_by_session: dict[str, str] = {}
    committed_epoch_by_session: dict[str, int] = {}
    retired_bindings_by_session: dict[str, set[str]] = {}
    last_audio_end_by_session: dict[str, int] = {}
    last_video_end_by_session: dict[str, int] = {}
    last_frame_id_by_session: dict[str, int] = {}
    discontinuity_pending_audio: dict[str, bool] = {}
    discontinuity_pending_video: dict[str, bool] = {}

    sessions: set[str] = set()
    clocks: set[str] = set()
    trace_kinds: set[str] = set()
    outcomes_count: dict[str, int] = {}

    for idx, item in enumerate(events, start=1):
        raw = item.to_dict() if isinstance(item, TraceEvent) else item
        ev_issues = validate_event_dict(
            raw,
            line_number=idx,
            expected_character_revision=expected_character_revision,
            expected_basis_revision=expected_basis_revision,
        )
        issues.extend(ev_issues)
        if not isinstance(raw, Mapping):
            continue

        session = raw.get("session")
        clock_id = raw.get("clock_id")
        mono_ns = raw.get("monotonic_ns")
        seq = raw.get("sequence")
        epoch = raw.get("epoch")
        event_name = raw.get("event")
        outcome = raw.get("outcome")
        trace_kind = raw.get("trace_kind")

        if isinstance(session, str):
            sessions.add(session)
        if isinstance(clock_id, str):
            clocks.add(clock_id)
        if isinstance(trace_kind, str):
            trace_kinds.add(trace_kind)
        if isinstance(outcome, str):
            outcomes_count[outcome] = outcomes_count.get(outcome, 0) + 1

        # Monotonicity per (session, clock_id)
        if isinstance(session, str) and isinstance(clock_id, str) and _is_exact_int(mono_ns):
            key = (session, clock_id)
            prev_mono = last_monotonic_by_clock.get(key)
            if prev_mono is not None and mono_ns < prev_mono:
                issues.append(
                    ValidationIssue(
                        code="non_monotonic_clock",
                        message=(
                            f"monotonic_ns decreased on ({session!r}, {clock_id!r}): "
                            f"{mono_ns} < {prev_mono}"
                        ),
                        line_number=idx,
                        field="monotonic_ns",
                    )
                )
            last_monotonic_by_clock[key] = mono_ns

        # Strictly increasing sequence per session
        if isinstance(session, str) and _is_exact_int(seq):
            prev_seq = last_seq_by_session.get(session)
            if prev_seq is not None and seq <= prev_seq:
                issues.append(
                    ValidationIssue(
                        code="non_increasing_sequence",
                        message=f"sequence must strictly increase per session: {seq} <= {prev_seq}",
                        line_number=idx,
                        field="sequence",
                    )
                )
            last_seq_by_session[session] = seq

        # Synthetic vs measured isolation per session
        if isinstance(session, str) and isinstance(trace_kind, str) and not allow_mixed_trace_kind:
            prev_kind = trace_kind_by_session.get(session)
            if prev_kind is not None and trace_kind != prev_kind:
                issues.append(
                    ValidationIssue(
                        code="mixed_trace_kind",
                        message=(
                            f"Session {session!r} mixed trace_kind {prev_kind!r} and {trace_kind!r}"
                        ),
                        line_number=idx,
                        field="trace_kind",
                    )
                )
            trace_kind_by_session[session] = trace_kind

        if not (isinstance(session, str) and _is_exact_int(epoch) and isinstance(event_name, str)):
            continue

        # Track binding retirements & prevent reopening retired bindings
        retired = retired_bindings_by_session.setdefault(session, set())
        binding_id = raw.get("binding_id")
        if event_name == "track.retire" and isinstance(binding_id, str):
            retired.add(binding_id)
        elif (
            outcome == "ok"
            and isinstance(binding_id, str)
            and binding_id in retired
            and event_name in {"track.bind", "audio.emit", "video.frame", "resume.ready"}
        ):
            issues.append(
                ValidationIssue(
                    code="retired_binding_reused",
                    message=f"Retired binding {binding_id!r} accepted on {event_name!r}",
                    line_number=idx,
                    field="binding_id",
                )
            )

        # Track epoch fencing
        committed_epoch = committed_epoch_by_session.get(session, 0)
        if event_name in {"cancel.commit", "epoch.advance", "turn.start", "track.bind"} and outcome in {"ok", "cancelled"}:
            if epoch > committed_epoch:
                committed_epoch_by_session[session] = epoch
                committed_epoch = epoch
        elif outcome == "ok" and epoch < committed_epoch:
            if event_name.startswith(("audio.", "tts.", "video.", "pose.", "media.", "resume.")):
                issues.append(
                    ValidationIssue(
                        code="stale_epoch_accepted",
                        message=(
                            f"Accepted stale epoch {epoch} (< committed {committed_epoch}) "
                            f"on event {event_name!r}"
                        ),
                        line_number=idx,
                        field="epoch",
                    )
                )

        # Explicit discontinuity marker relaxes single step continuity check
        if event_name == "discontinuity" or raw.get("kind") == "discontinuity":
            discontinuity_pending_audio[session] = True
            discontinuity_pending_video[session] = True

        # Presentation cadence checks for emitted 48 kHz audio/video ticks
        if check_presentation_cadence and outcome == "ok":
            first_s = raw.get("first_sample")
            end_s = raw.get("end_sample")
            rate = raw.get("sample_rate")
            if event_name == "audio.emit" and _is_exact_int(first_s) and _is_exact_int(end_s):
                if rate != presentation_sample_rate_hz:
                    issues.append(
                        ValidationIssue(
                            code="audio_emit_wrong_rate",
                            message=f"audio.emit must use {presentation_sample_rate_hz} Hz, got {rate}",
                            line_number=idx,
                            field="sample_rate",
                        )
                    )
                if end_s - first_s != audio_cadence_samples:
                    issues.append(
                        ValidationIssue(
                            code="audio_emit_wrong_cadence",
                            message=(
                                f"audio.emit interval must be {audio_cadence_samples} samples, "
                                f"got {end_s - first_s}"
                            ),
                            line_number=idx,
                            field="end_sample",
                        )
                    )
                prev_end = last_audio_end_by_session.get(session)
                if prev_end is not None:
                    if discontinuity_pending_audio.get(session):
                        if first_s < prev_end:
                            issues.append(
                                ValidationIssue(
                                    code="audio_emit_reversed_after_discontinuity",
                                    message=f"audio.emit moved backwards after discontinuity: {first_s} < {prev_end}",
                                    line_number=idx,
                                    field="first_sample",
                                )
                            )
                        discontinuity_pending_audio[session] = False
                    elif first_s != prev_end:
                        issues.append(
                            ValidationIssue(
                                code="audio_emit_gap_or_overlap",
                                message=(
                                    f"audio.emit expected first_sample={prev_end}, got {first_s} "
                                    f"without explicit discontinuity"
                                ),
                                line_number=idx,
                                field="first_sample",
                            )
                        )
                last_audio_end_by_session[session] = end_s

            if event_name == "video.frame" and _is_exact_int(first_s) and _is_exact_int(end_s):
                if rate != presentation_sample_rate_hz:
                    issues.append(
                        ValidationIssue(
                            code="video_frame_wrong_rate",
                            message=f"video.frame must use {presentation_sample_rate_hz} Hz, got {rate}",
                            line_number=idx,
                            field="sample_rate",
                        )
                    )
                if end_s - first_s != video_cadence_samples:
                    issues.append(
                        ValidationIssue(
                            code="video_frame_wrong_cadence",
                            message=(
                                f"video.frame interval must be {video_cadence_samples} samples, "
                                f"got {end_s - first_s}"
                            ),
                            line_number=idx,
                            field="end_sample",
                        )
                    )
                prev_v_end = last_video_end_by_session.get(session)
                if prev_v_end is not None:
                    if discontinuity_pending_video.get(session):
                        if first_s < prev_v_end:
                            issues.append(
                                ValidationIssue(
                                    code="video_frame_reversed_after_discontinuity",
                                    message=f"video.frame moved backwards after discontinuity: {first_s} < {prev_v_end}",
                                    line_number=idx,
                                    field="first_sample",
                                )
                            )
                        discontinuity_pending_video[session] = False
                    elif first_s != prev_v_end:
                        issues.append(
                            ValidationIssue(
                                code="video_frame_gap_or_overlap",
                                message=(
                                    f"video.frame expected first_sample={prev_v_end}, got {first_s} "
                                    f"without explicit discontinuity"
                                ),
                                line_number=idx,
                                field="first_sample",
                            )
                        )
                last_video_end_by_session[session] = end_s

                frame_id = raw.get("frame_id")
                if _is_exact_int(frame_id):
                    prev_fid = last_frame_id_by_session.get(session)
                    if prev_fid is not None and frame_id <= prev_fid:
                        issues.append(
                            ValidationIssue(
                                code="video_frame_id_not_increasing",
                                message=f"frame_id must increase: {frame_id} <= {prev_fid}",
                                line_number=idx,
                                field="frame_id",
                            )
                        )
                    last_frame_id_by_session[session] = frame_id

    return ValidationResult(
        ok=len(issues) == 0,
        event_count=len(events),
        issues=tuple(issues),
        summary={
            "sessions": sorted(sessions),
            "clocks": sorted(clocks),
            "trace_kinds": sorted(trace_kinds),
            "outcomes": outcomes_count,
            "committed_epochs": committed_epoch_by_session,
        },
    )


def write_jsonl(events: Sequence[TraceEvent | Mapping[str, Any]], path: Path) -> None:
    """Write canonical JSONL events (one JSON object per line, sorted keys)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for ev in events:
            payload = ev.to_dict() if isinstance(ev, TraceEvent) else dict(ev)
            fp.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL trace strictly rejecting NaN/Infinity and malformed JSON."""
    if not path.exists():
        raise FileNotFoundError(f"Trace JSONL not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line_no, line in enumerate(fp, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped, parse_constant=_reject_nonfinite)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no} of {path} must be a JSON object")
            records.append(obj)
    return records
