"""Standalone fail-closed CLI bridging v3.ocular 25 Hz JSONL to v3.eye_surface --mode external.

Examples:
  # Convert a validated 25 Hz ocular track to a v3.eye_surface external gaze track:
  python3 -m v3.eye_bridge \\
    --input path/to/ocular_25hz.jsonl \\
    --output path/to/gaze_track.jsonl \\
    --report path/to/bridge_report.json

  # Cross-check frame count and 48 kHz end padding against FlashHead run.json:
  python3 -m v3.eye_bridge \\
    --input path/to/ocular_25hz.jsonl \\
    --run-json path/to/run.json \\
    --output path/to/gaze_track.jsonl

  # Dry-run gate check without writing a gaze track:
  python3 -m v3.eye_bridge \\
    --input v3/artifacts/ocular/b_77_512/ocular_25hz.jsonl \\
    --check-only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .contracts import (
    DEFAULT_HOLD_DECAY_RATE_S,
    DEFAULT_MAX_ABS_PITCH_DEG,
    DEFAULT_MAX_ABS_YAW_DEG,
    DEFAULT_MAX_HOLD_MS,
    DEFAULT_MIN_ACCEPTED_GAZE_FRACTION,
    DEFAULT_MIN_ACCEPTED_GAZE_FRAMES,
    DEFAULT_MIN_FRAME_CONFIDENCE,
    BridgeConfig,
    EyeBridgeError,
    OcclusionPolicy,
)
from .converter import convert_file


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m v3.eye_bridge",
        description=(
            "Strictly validate and convert a native 25 Hz v3.ocular JSONL track into a "
            "v3.eye_surface --mode external GazeControlFrame JSONL track (contract e755b40). "
            "Fails closed on all-rejected, ungrounded, resampled, or misaligned tracks."
        ),
    )
    p.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to native 25 Hz v3.ocular ocular_25hz.jsonl.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for v3.eye_surface external GazeControlFrame JSONL (required unless --check-only).",
    )
    p.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON report path (written on success and on fail-closed rejection).",
    )
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Validate and gate the input track without writing an output gaze JSONL.",
    )
    p.add_argument(
        "--run-json",
        type=Path,
        default=None,
        help="Optional FlashHead run.json to enforce exact 25 Hz frame count and 48 kHz end padding.",
    )
    p.add_argument(
        "--expected-frames",
        type=int,
        default=None,
        help="Optional expected 25 Hz frame count (overrides run.json frames if both given).",
    )
    p.add_argument(
        "--expected-character-revision",
        type=str,
        default=None,
        help="Optional required character_revision (e.g. banana01-gemini-v1).",
    )
    p.add_argument(
        "--min-accepted-gaze-frames",
        type=int,
        default=DEFAULT_MIN_ACCEPTED_GAZE_FRAMES,
        help=f"Minimum grounded gaze anchor frames required to accept track (default: {DEFAULT_MIN_ACCEPTED_GAZE_FRAMES}).",
    )
    p.add_argument(
        "--min-accepted-gaze-fraction",
        type=float,
        default=DEFAULT_MIN_ACCEPTED_GAZE_FRACTION,
        help=(
            "Minimum fraction of ok frames with grounded gaze anchors required to accept track "
            f"(default: {DEFAULT_MIN_ACCEPTED_GAZE_FRACTION})."
        ),
    )
    p.add_argument(
        "--min-frame-confidence",
        type=float,
        default=DEFAULT_MIN_FRAME_CONFIDENCE,
        help=(
            "Minimum effective per-frame gaze confidence required to enable external correction; "
            f"lower frames emit fail-closed passthrough (default: {DEFAULT_MIN_FRAME_CONFIDENCE})."
        ),
    )
    p.add_argument(
        "--max-hold-ms",
        type=float,
        default=DEFAULT_MAX_HOLD_MS,
        help=(
            "Maximum duration (ms) to carry a grounded fixation across occluded/smeared hold "
            f"frames before failing closed to passthrough (default: {DEFAULT_MAX_HOLD_MS})."
        ),
    )
    p.add_argument(
        "--hold-decay-rate-s",
        type=float,
        default=DEFAULT_HOLD_DECAY_RATE_S,
        help=(
            "Exponential confidence decay rate (1/s) during grounded occlusion/smear hold "
            f"(without v3.ocular's 0.30 floor; default: {DEFAULT_HOLD_DECAY_RATE_S})."
        ),
    )
    p.add_argument(
        "--max-abs-yaw-deg",
        type=float,
        default=DEFAULT_MAX_ABS_YAW_DEG,
        help=f"Fail-closed sanity bound on |yaw_deg| (default: {DEFAULT_MAX_ABS_YAW_DEG}).",
    )
    p.add_argument(
        "--max-abs-pitch-deg",
        type=float,
        default=DEFAULT_MAX_ABS_PITCH_DEG,
        help=f"Fail-closed sanity bound on |pitch_deg| (default: {DEFAULT_MAX_ABS_PITCH_DEG}).",
    )
    p.add_argument(
        "--occlusion-policy",
        type=str,
        choices=(OcclusionPolicy.PUPIL_OCCLUDED.value, OcclusionPolicy.LOST_ONLY.value),
        default=OcclusionPolicy.PUPIL_OCCLUDED.value,
        help=(
            "Per-eye occlusion mapping: 'pupil_occluded' (default, fail-closed: maps anatomical "
            "right/left iris_occluded or lost landmarks to image_left/right_occluded=True) or "
            "'lost_only' (only lost landmarks set True; defer lid narrowing to v3.eye_surface)."
        ),
    )
    p.add_argument(
        "--require-observed-gaze",
        action="store_true",
        help="Reject directive-only tracks that have zero accepted open-iris observations.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.check_only and args.output is None:
        parser.error("--output is required unless --check-only is set")
    if args.check_only and args.output is not None:
        parser.error("--output cannot be combined with --check-only")

    try:
        cfg = BridgeConfig(
            min_accepted_gaze_frames=args.min_accepted_gaze_frames,
            min_accepted_gaze_fraction=args.min_accepted_gaze_fraction,
            min_frame_confidence=args.min_frame_confidence,
            max_hold_ms=args.max_hold_ms,
            hold_decay_rate_s=args.hold_decay_rate_s,
            max_abs_yaw_deg=args.max_abs_yaw_deg,
            max_abs_pitch_deg=args.max_abs_pitch_deg,
            occlusion_policy=OcclusionPolicy(args.occlusion_policy),
            allow_directive_only=not bool(args.require_observed_gaze),
            expected_frames=args.expected_frames,
            expected_character_revision=args.expected_character_revision,
        )

        report = convert_file(
            args.input,
            args.output,
            report_path=args.report,
            config=cfg,
            run_json_path=args.run_json,
            check_only=bool(args.check_only),
        )
    except EyeBridgeError as exc:
        err_payload = {
            "status": "rejected",
            "error_code": exc.error_code,
            "error": str(exc),
            "input": str(args.input),
            "report": None if args.report is None else str(args.report),
        }
        print(json.dumps(err_payload, indent=2, sort_keys=True), file=sys.stderr)
        return 2

    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
