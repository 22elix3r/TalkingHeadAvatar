"""V3 R0 evaluation profile, event schema, run manifest, and deterministic replay package."""

from __future__ import annotations

from typing import Any

from v3.eval.manifest import build_run_manifest, collect_git_provenance, validate_run_manifest, write_manifest
from v3.eval.profile import (
    AssetRecord,
    DEFAULT_CHARACTER_MANIFEST_PATH,
    DEFAULT_HELD_OUT_PATH,
    DEFAULT_PROFILE_PATH,
    DEFAULT_SCENES_PATH,
    EvalProfile,
    HeldOutCatalog,
    ScenesCatalog,
    compute_file_sha256,
    inspect_assets,
    inspect_character_manifest,
    load_held_out_lines,
    load_profile,
    load_scenes,
    missing_required_assets,
)
from v3.eval.schema import (
    ClockMapping,
    EVENT_SCHEMA_VERSION,
    MEDIA_KINDS,
    TRACE_KINDS,
    TraceEvent,
    VALID_OUTCOMES,
    ValidationIssue,
    ValidationResult,
    elapsed_mapped_ns,
    read_jsonl,
    validate_event_dict,
    validate_trace_events,
    write_jsonl,
)

_REPLAY_EXPORTS = frozenset(
    {
        "AUDIO_CADENCE_SAMPLES",
        "PRESENTATION_RATE_HZ",
        "VIDEO_CADENCE_SAMPLES",
        "ReplayConfig",
        "ReplaySummary",
        "SampleClockReplayEngine",
        "SourceRateMapper",
        "replay_trace_file",
    }
)


def __getattr__(name: str) -> Any:
    # Lazily expose replay symbols so `python -m v3.eval.replay` emits no runpy RuntimeWarning.
    if name in _REPLAY_EXPORTS:
        from v3.eval import replay

        return getattr(replay, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AUDIO_CADENCE_SAMPLES",
    "AssetRecord",
    "ClockMapping",
    "DEFAULT_CHARACTER_MANIFEST_PATH",
    "DEFAULT_HELD_OUT_PATH",
    "DEFAULT_PROFILE_PATH",
    "DEFAULT_SCENES_PATH",
    "EVENT_SCHEMA_VERSION",
    "EvalProfile",
    "HeldOutCatalog",
    "MEDIA_KINDS",
    "PRESENTATION_RATE_HZ",
    "ReplayConfig",
    "ReplaySummary",
    "SampleClockReplayEngine",
    "ScenesCatalog",
    "SourceRateMapper",
    "TRACE_KINDS",
    "TraceEvent",
    "VALID_OUTCOMES",
    "VIDEO_CADENCE_SAMPLES",
    "ValidationIssue",
    "ValidationResult",
    "build_run_manifest",
    "collect_git_provenance",
    "compute_file_sha256",
    "elapsed_mapped_ns",
    "inspect_assets",
    "inspect_character_manifest",
    "load_held_out_lines",
    "load_profile",
    "load_scenes",
    "missing_required_assets",
    "read_jsonl",
    "replay_trace_file",
    "validate_event_dict",
    "validate_run_manifest",
    "validate_trace_events",
    "write_jsonl",
    "write_manifest",
]
