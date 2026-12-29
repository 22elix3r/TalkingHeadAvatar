"""CLI entry point for CPU ocular track extraction and binocular dynamics export.

Examples:
  # Extract and correct tracks from an existing FlashHead Pro take (CPU Face Landmarker):
  python3 -m v3.ocular.cli \\
    --take-dir v3/artifacts/flashhead/b_77_512 \\
    --out-dir v3/artifacts/ocular/b_77_512

  # Run on a pre-recorded / synthetic observation JSONL (no video or Face Landmarker needed):
  python3 -m v3.ocular.cli \\
    --from-observations path/to/observations.jsonl \\
    --directives path/to/directives.json \\
    --trace-kind synthetic \\
    --out-dir /tmp/ocular-out
"""

from __future__ import annotations

from dataclasses import replace
import argparse
import json
from pathlib import Path
from typing import Sequence

from .contracts import (
    ControllerConfig,
    DEFAULT_CHARACTER_REVISION,
    DEFAULT_LANDMARKER_PATH,
    DEFAULT_PRO_GROUP_FRAMES,
    LANDMARKER_EXPECTED_SHA256,
    NATIVE_FPS_25,
    ObserverConfig,
    OcularContractError,
    read_observations_jsonl,
)
from .export import (
    export_ocular_bundle,
    export_pro_take,
    load_directives_json,
    load_pro_take_metadata,
)
from .observer import PinnedFaceLandmarker


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m v3.ocular.cli",
        description=(
            "Extract raw eye observations on CPU via the pinned MediaPipe Face Landmarker "
            "and export corrected binocular eye-dynamics tracks at 25 Hz and 30 Hz on the "
            "integer 48 kHz presentation timeline."
        ),
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--take-dir",
        type=Path,
        help="Existing FlashHead Pro take directory containing take.mp4 (and optional run.json / events.jsonl).",
    )
    src.add_argument(
        "--video",
        type=Path,
        help="Direct path to an input video clip (default 25 Hz).",
    )
    src.add_argument(
        "--from-observations",
        type=Path,
        help="Pre-extracted or synthetic OcularObservation JSONL (skips video decode and Face Landmarker).",
    )

    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for ocular_25hz.jsonl, ocular_30hz.jsonl, events_25hz.jsonl, events_30hz.jsonl, and summary.json.",
    )
    p.add_argument(
        "--run-json",
        type=Path,
        default=None,
        help="Optional FlashHead run.json path when using --video.",
    )
    p.add_argument(
        "--events-jsonl",
        type=Path,
        default=None,
        help="Optional R0 events.jsonl path when using --video.",
    )
    p.add_argument(
        "--directives",
        type=Path,
        default=None,
        help="Optional JSON file containing explicit OcularDirective entries and/or speech cancellations.",
    )
    p.add_argument(
        "--landmarker",
        type=Path,
        default=DEFAULT_LANDMARKER_PATH,
        help="Path to pinned local MediaPipe face_landmarker.task.",
    )
    p.add_argument(
        "--landmarker-sha256",
        type=str,
        default=LANDMARKER_EXPECTED_SHA256,
        help="Expected SHA-256 digest of face_landmarker.task (verified before running).",
    )
    p.add_argument(
        "--fps",
        type=int,
        default=NATIVE_FPS_25,
        help="Input native video frame rate dividing 48,000 evenly (default: 25).",
    )
    p.add_argument(
        "--group-frames",
        type=int,
        default=DEFAULT_PRO_GROUP_FRAMES,
        help="Fallback group size in frames when run.json chunks are absent (default: 28).",
    )
    p.add_argument(
        "--character-revision",
        type=str,
        default=None,
        help=f"Override character_revision (default: from take metadata or {DEFAULT_CHARACTER_REVISION}).",
    )
    p.add_argument(
        "--source-basis-revision",
        type=str,
        default=None,
        help="Override source_basis_revision metadata string.",
    )
    p.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Override run identifier.",
    )
    p.add_argument(
        "--session",
        type=str,
        default=None,
        help="Override session identifier.",
    )
    p.add_argument(
        "--trace-kind",
        type=str,
        choices=("measured", "synthetic"),
        default=None,
        help="Trace provenance kind (default: 'measured' for video, 'synthetic' for --from-observations).",
    )
    p.add_argument(
        "--max-spontaneous-closed-dwell-ms",
        type=float,
        default=160.0,
        help="Spontaneous non-expressive near-closure cap before smooth stall recovery reopening (ms, default: 160).",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    directives = []
    cancellations = []
    if args.directives is not None:
        directives, cancellations = load_directives_json(args.directives)

    ctrl_cfg = ControllerConfig(
        max_spontaneous_closed_dwell_ms=float(args.max_spontaneous_closed_dwell_ms),
    )

    if args.from_observations is not None:
        observations = read_observations_jsonl(args.from_observations)
        trace_kind = args.trace_kind or "synthetic"
        summary = export_ocular_bundle(
            observations,
            args.out_dir,
            run=args.run_id or f"ocular-{args.from_observations.stem}",
            session=args.session or "ocular-observations",
            character_revision=args.character_revision or DEFAULT_CHARACTER_REVISION,
            source_basis_revision=args.source_basis_revision or "observations-jsonl",
            trace_kind=trace_kind,
            controller_config=ctrl_cfg,
            directives=directives,
            cancellations=cancellations,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    meta = load_pro_take_metadata(
        take_dir=args.take_dir,
        video_path=args.video,
        run_json_path=args.run_json,
        events_jsonl_path=args.events_jsonl,
        default_fps=args.fps,
        default_group_frames=args.group_frames,
    )
    if args.character_revision is not None:
        meta = replace(meta, character_revision=args.character_revision)
    if args.source_basis_revision is not None:
        meta = replace(meta, source_basis_revision=args.source_basis_revision)
    if args.run_id is not None:
        meta = replace(meta, run=args.run_id)
    if args.session is not None:
        meta = replace(meta, session=args.session)

    if not meta.video_path.is_file():
        raise OcularContractError(f"Video file not found: {meta.video_path}")

    trace_kind = args.trace_kind or "measured"
    with PinnedFaceLandmarker(
        args.landmarker,
        expected_sha256=args.landmarker_sha256,
    ) as detector:
        summary = export_pro_take(
            meta,
            detector,
            args.out_dir,
            observer_config=ObserverConfig(),
            controller_config=ctrl_cfg,
            directives=directives,
            cancellations=cancellations,
            trace_kind=trace_kind,
            landmarker_path=str(args.landmarker),
        )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
