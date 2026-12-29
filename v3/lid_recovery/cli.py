"""Offline experimental CLI for same-take donor eyelid recovery on native 25 Hz ocular traces."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Sequence

from .contracts import DEFAULT_LANDMARKER_PATH, RecoveryConfig
from .pipeline import inspect_run, run_lid_recovery


def _parse_dump_spec(raw: str | None) -> tuple[list[int], bool]:
    """Parse --dump-frames spec ('auto' or comma-separated indices/ranges like '58-78,252-266')."""
    if not raw:
        return [], False
    auto = False
    indices: list[int] = []
    for token in raw.split(","):
        tok = token.strip().lower()
        if not tok:
            continue
        if tok == "auto":
            auto = True
        elif "-" in tok:
            a_s, b_s = tok.split("-", 1)
            a, b = int(a_s), int(b_s)
            if b < a or a < 0:
                raise ValueError(f"Invalid frame range {tok!r}")
            indices.extend(range(a, b + 1))
        else:
            v = int(tok)
            if v < 0:
                raise ValueError(f"Negative frame index {v}")
            indices.append(v)
    return sorted(set(indices)), auto


def _add_shared_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", type=Path, required=True, help="Original source MP4 (e.g. take.mp4).")
    parser.add_argument(
        "--ocular-trace",
        type=Path,
        required=True,
        help="Native 25 Hz ocular_25hz.jsonl produced by v3.ocular.",
    )
    parser.add_argument(
        "--run-json",
        type=Path,
        default=None,
        help="Optional FlashHead Pro run.json for strict run/frame/fps/padding cross-validation.",
    )
    parser.add_argument(
        "--landmarker",
        type=Path,
        default=DEFAULT_LANDMARKER_PATH,
        help="Pinned local CPU MediaPipe face_landmarker.task path.",
    )
    parser.add_argument(
        "--skip-hash-check",
        action="store_true",
        help="Disable pinned SHA-256 verification for custom/synthetic landmarker testing.",
    )
    parser.add_argument(
        "--baseline-v1",
        action="store_true",
        help=(
            "Reproduce the 8034053 v1 baseline configuration (coarse-only donor selection, "
            "0 retries, legacy 1-2 frame reopening settle, whole-span gain smoothing, "
            "gaze/lighting-only exit continuity). Individual flags override this preset."
        ),
    )
    parser.add_argument(
        "--no-post-stall-settle",
        action="store_true",
        help="Disable post-stall reopening tail settle (strictly stall_corrected frames only).",
    )
    parser.add_argument(
        "--legacy-post-stall-settle",
        action="store_true",
        help="Use legacy fixed reopening settle instead of adaptive settling to first stable reopened frame.",
    )
    parser.add_argument(
        "--max-post-stall-settle-frames",
        type=int,
        default=None,
        help="Bounded cap on adaptive post-stall reopening settle frames (default: 5; baseline-v1: 2).",
    )
    parser.add_argument(
        "--no-seam-aware-selection",
        action="store_true",
        help="Disable per-eye harmonized seam MAE/p95 scoring inside donor selection (baseline ablation).",
    )
    parser.add_argument(
        "--seam-eval-max-per-frame",
        type=int,
        default=None,
        help="Maximum eligible donors per target frame evaluated for harmonized per-eye seam metrics (default: 256).",
    )
    parser.add_argument(
        "--max-trajectory-retries",
        type=int,
        default=None,
        help="Maximum bounded alternate coherent donor trajectory retries on compositor rejection (default: 5; 0 disables).",
    )
    parser.add_argument(
        "--no-per-segment-gain-smooth",
        action="store_true",
        help="Smooth photometric gains across the whole span rather than per contiguous donor segment.",
    )
    parser.add_argument(
        "--max-seam-ring-mae",
        type=float,
        default=None,
        help="Strict harmonized periocular skin-ring MAE limit in uint8 (default: 14.5; diagnostic override).",
    )
    parser.add_argument(
        "--max-seam-ring-p95",
        type=float,
        default=None,
        help="Strict harmonized periocular skin-ring p95 limit in uint8 (default: 32.0; diagnostic override).",
    )
    parser.add_argument(
        "--expressive-protect-threshold",
        type=float,
        default=0.50,
        help="Protect any frame with raw expressive_closure_score >= threshold (default: 0.50).",
    )
    parser.add_argument(
        "--min-frame-confidence",
        type=float,
        default=0.42,
        help="Minimum per-frame donor match confidence before fail-closed span refusal (default: 0.42).",
    )
    parser.add_argument(
        "--min-span-confidence",
        type=float,
        default=0.52,
        help="Minimum mean span donor match confidence before fail-closed span refusal (default: 0.52).",
    )
    parser.add_argument(
        "--max-pose-error-deg",
        type=float,
        default=8.0,
        help="Maximum weighted head pose mismatch in degrees (default: 8.0).",
    )
    parser.add_argument(
        "--max-gaze-error-deg",
        type=float,
        default=6.5,
        help="Maximum open-eye gaze mismatch in degrees (default: 6.5).",
    )
    parser.add_argument(
        "--max-trajectory-jumps",
        type=int,
        default=1,
        help="Maximum allowed non-contiguous donor jumps within one stall span (default: 1).",
    )


def _config_from_args(args: argparse.Namespace) -> RecoveryConfig:
    base = RecoveryConfig.baseline_v1() if bool(args.baseline_v1) else RecoveryConfig()
    updates: dict[str, object] = {
        "settle_post_stall_reopening": not bool(args.no_post_stall_settle),
        "expressive_protect_threshold": float(args.expressive_protect_threshold),
        "min_frame_confidence": float(args.min_frame_confidence),
        "min_span_confidence": float(args.min_span_confidence),
        "max_pose_weighted_deg": float(args.max_pose_error_deg),
        "max_open_gaze_diff_deg": float(args.max_gaze_error_deg),
        "max_trajectory_jumps": int(args.max_trajectory_jumps),
        "verify_asset_hashes": not bool(args.skip_hash_check),
    }
    if bool(args.legacy_post_stall_settle):
        updates["adaptive_post_stall_settle"] = False
        updates["weight_exit_closure"] = 0.0
        updates["weight_exit_aperture"] = 0.0
        updates["weight_exit_velocity"] = 0.0
    if args.max_post_stall_settle_frames is not None:
        updates["max_post_stall_settle_frames"] = int(args.max_post_stall_settle_frames)
    if bool(args.no_seam_aware_selection):
        updates["seam_aware_donor_selection"] = False
    if args.seam_eval_max_per_frame is not None:
        updates["seam_eval_max_per_frame"] = int(args.seam_eval_max_per_frame)
    if args.max_trajectory_retries is not None:
        updates["max_trajectory_retries"] = int(args.max_trajectory_retries)
    if bool(args.no_per_segment_gain_smooth):
        updates["smooth_gain_per_segment"] = False
    if args.max_seam_ring_mae is not None:
        updates["max_seam_ring_mae_u8"] = float(args.max_seam_ring_mae)
    if args.max_seam_ring_p95 is not None:
        updates["max_seam_ring_p95_u8"] = float(args.max_seam_ring_p95)
    return replace(base, **updates)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m v3.lid_recovery",
        description=(
            "Experimental offline same-take binocular donor eyelid recovery driven directly "
            "by native 25 Hz v3.ocular traces."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # recover subcommand
    p_rec = sub.add_parser(
        "recover",
        help="Render stall-corrected blink timing into an output MP4 with lossless audio copy and diagnostics.",
    )
    _add_shared_config_args(p_rec)
    p_rec.add_argument("--output", type=Path, required=True, help="Output corrected MP4 path.")
    p_rec.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for diagnostics.json, donor_plan.json, frames.jsonl, and inspection dumps.",
    )
    p_rec.add_argument("--crf", type=int, default=14, help="libx264 CRF quality (default: 14).")
    p_rec.add_argument(
        "--dump-frames",
        type=str,
        default=None,
        help="Frame indices/ranges to dump inspection strips (e.g. '58-78,252-266' or 'auto').",
    )
    p_rec.add_argument(
        "--no-contact-sheets",
        action="store_true",
        help="Skip writing per-stall temporal contact sheets when --dump-frames is active.",
    )

    # plan subcommand
    p_plan = sub.add_parser(
        "plan",
        help="Dry-run alignment validation, tracking, and smooth donor trajectory planning without encoding.",
    )
    _add_shared_config_args(p_plan)
    p_plan.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory for donor_plan.json and diagnostics.json.",
    )

    # inspect subcommand
    p_ins = sub.add_parser(
        "inspect",
        help="Print concise quantitative summary of a lid_recovery run directory or diagnostics.json.",
    )
    p_ins.add_argument(
        "path",
        type=Path,
        help="Path to diagnostics.json or the run output directory.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "recover":
        cfg = _config_from_args(args)
        dump_list, auto_dump = _parse_dump_spec(args.dump_frames)
        summary = run_lid_recovery(
            args.input,
            args.ocular_trace,
            output_video=args.output,
            output_dir=args.out_dir,
            run_json_path=args.run_json,
            landmarker_path=args.landmarker,
            config=cfg,
            dump_frames=dump_list,
            auto_dump_stalls=auto_dump,
            dump_contact_sheets=not bool(args.no_contact_sheets),
            crf=int(args.crf),
            plan_only=False,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "plan":
        cfg = _config_from_args(args)
        summary = run_lid_recovery(
            args.input,
            args.ocular_trace,
            output_video=None,
            output_dir=args.out_dir,
            run_json_path=args.run_json,
            landmarker_path=args.landmarker,
            config=cfg,
            plan_only=True,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "inspect":
        report = inspect_run(args.path)
        print(json.dumps(report, indent=2))
        return 0

    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
