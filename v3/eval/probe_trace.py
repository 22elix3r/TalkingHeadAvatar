"""Convert native R1/R2 diagnostics to R0 events without inventing playout."""

from __future__ import annotations

import argparse
from pathlib import Path

from .schema import TraceEvent, read_jsonl, validate_trace_events, write_jsonl


def _portrait(row: dict, cadence: int) -> dict:
    event = row["event"]
    data = {
        "trace_kind": row["synthetic_or_measured"],
        "character_revision": row["character_revision"],
        "basis_revision": row["basis_revision"],
        "metadata": {
            "evidence_class": row["evidence_class"],
            "details": row["details"],
        },
    }
    if event == "interruption_cancel":
        return dict(data, event="cancel.commit", outcome="cancelled")
    if event != "frame_composed":
        raise ValueError(f"Unknown portrait event {event!r}")
    first, end = row["source_sample_start"], row["source_sample_end"]
    if first != row["media_pts"] or first != row["frame_id"] * cadence:
        raise ValueError("Composed frame PTS does not match the 48 kHz frame index")
    return dict(
        data,
        event="video.frame",
        outcome=row["outcome"],
        frame_id=row["frame_id"],
        first_sample=first,
        end_sample=end,
        sample_rate=row["rate_hz"],
        valid_samples=end - first,
        kind="video_frame",
        media_pts=first,
    )


def _speech(row: dict, header: dict) -> dict:
    if row["run"] != header["run_id"] or row["trace_kind"] != header["trace_kind"]:
        raise ValueError("Speech run or evidence type changed within trace")
    event = row["event"]
    meta = {"detail": row["detail"], "native_kind": row["kind"], "native_event": event}
    if row["seq"] == 0:
        meta["run_header"] = header
    data = {
        "trace_kind": {"synthetic_fixture": "synthetic", "measured_model": "measured"}[
            row["trace_kind"]
        ],
        "event": {
            "utterance_start": "turn.start",
            "audio_span": "tts.chunk",
            "cancelled": "cancel.commit",
            "eof": "tts.eof",
        }.get(event, event),
        "outcome": {"completed": "ok", "rejected_stale": "rejected_stale_epoch"}.get(
            row["outcome"], row["outcome"]
        ),
        "metadata": meta,
    }
    if event == "cancelled":
        meta["cancelled_epoch"] = row["epoch"]
        data["epoch"] = row["detail"]["new_active_epoch"]
        if data["epoch"] <= row["epoch"]:
            raise ValueError("Cancellation did not advance the active epoch")
    if row["kind"] is not None:
        data.update(
            first_sample=row["first_sample"],
            end_sample=row["end_sample"],
            sample_rate=row["target_rate_hz"],
            valid_samples=row["valid_samples"],
            media_pts=row["media_pts"],
            kind={
                "tail": "speech",
                "initial_silence": "real_silence",
                "cancelled": "cancellation",
            }.get(row["kind"], row["kind"]),
        )
    if row["source_sample_start"] is not None or row["source_sample_end"] is not None:
        data.update(
            source_sample_start=row["source_sample_start"],
            source_sample_end=row["source_sample_end"],
            source_rate_hz=row["rate_hz"],
        )
    return data


def export_events(trace: Path, *, video_fps: int = 30) -> Path:
    """Keep raw diagnostics intact. Validate before publishing the sibling file."""
    if type(video_fps) is not int or video_fps not in (25, 30):
        raise ValueError("Use the native 25 or 30 Hz video cadence")
    cadence = 48000 // video_fps
    rows = read_jsonl(trace)
    header = (
        rows.pop(0) if rows and rows[0].get("record_type") == "run_header" else None
    )
    if not rows:
        raise ValueError("No probe events")
    events = []
    for row in rows:
        fields = _speech(row, header) if header else _portrait(row, cadence)
        fields.setdefault("epoch", row["epoch"])
        events.append(
            TraceEvent(
                run=row["run"],
                session=row["session"],
                turn=str(row["turn"]),
                sequence=row["seq"],
                monotonic_ns=row["monotonic_ns"],
                clock_id=row["clock_id"],
                service_ns=row["service_ns"],
                **fields,
            )
        )
    result = validate_trace_events(events, video_cadence_samples=cadence)
    if not result.ok:
        raise ValueError(f"Invalid probe trace: {result.issues[:3]}")
    output = trace.with_name("events.jsonl")
    if output.resolve() == trace.resolve():
        raise ValueError("Cannot overwrite input trace")
    write_jsonl(events, output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--video-fps", type=int, choices=[25, 30], default=30)
    args = parser.parse_args()
    print(export_events(args.trace, video_fps=args.video_fps))
