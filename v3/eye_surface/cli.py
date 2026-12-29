"""Offline CLI for calibrated 3D binocular eye surface correction and diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .calibration import (
    calibrate_binocular_model,
    verify_and_load_neutral_portrait,
)
from .contracts import (
    DEFAULT_LANDMARKER_PATH,
    DEFAULT_NEUTRAL_PORTRAIT_PATH,
    EXPECTED_LANDMARKER_SHA256,
    CameraIntrinsics,
    CorrectionConfig,
)
from .pipeline import (
    inspect_diagnostics,
    iter_decoded_rgb_frames,
    probe_video_metadata,
    process_video_clip,
)
from .tracking import MediaPipeFaceTracker, observe_frame


def _parse_frame_list(raw: str | None) -> list[int]:
    if not raw:
        return []
    out: list[int] = []
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            a, b = int(a_s), int(b_s)
            if b < a:
                raise ValueError(f"Invalid frame range {tok!r}")
            out.extend(range(a, b + 1))
        else:
            out.append(int(tok))
    return sorted(set(out))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m v3.eye_surface",
        description="Experimental 3D binocular eye appearance correction for V3 FlashHead Pro clips.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # calibrate subcommand
    p_cal = sub.add_parser(
        "calibrate",
        help="Calibrate 3D binocular geometry, polar albedo, and lighting from neutral portrait (+ optional clip).",
    )
    p_cal.add_argument(
        "--portrait",
        type=Path,
        default=DEFAULT_NEUTRAL_PORTRAIT_PATH,
        help="Path to neutral approved portrait PNG (default: v3/.local/r1/banana01/master-720.png).",
    )
    p_cal.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Optional 512x512 clip for multi-frame high-confidence open-eye joint calibration.",
    )
    p_cal.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output stem/path for calibration (.json + .npz).",
    )
    p_cal.add_argument(
        "--landmarker",
        type=Path,
        default=DEFAULT_LANDMARKER_PATH,
        help="Pinned local MediaPipe face_landmarker.task path.",
    )
    p_cal.add_argument("--focal-factor", type=float, default=1.6)
    p_cal.add_argument(
        "--skip-hash-check",
        action="store_true",
        help="Disable pinned SHA-256 verification (for synthetic/custom test assets only).",
    )

    # correct subcommand
    p_cor = sub.add_parser(
        "correct",
        help="Run offline 3D binocular appearance correction (or passive baseline) on a video clip.",
    )
    p_cor.add_argument("--input", type=Path, required=True, help="Source MP4 clip.")
    p_cor.add_argument("--output", type=Path, required=True, help="Corrected output MP4 path.")
    p_cor.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for diagnostics.json, frames.jsonl, calibration, and optional frame strips.",
    )
    p_cor.add_argument(
        "--mode",
        choices=("analytic", "selective", "external", "passive"),
        default="analytic",
        help="Driving mode: analytic (default), selective (defect-only narrow residual), external (--gaze-track), or passive baseline.",
    )
    p_cor.add_argument(
        "--portrait",
        type=Path,
        default=DEFAULT_NEUTRAL_PORTRAIT_PATH,
        help="Approved neutral portrait PNG (used unless --calibration is provided).",
    )
    p_cor.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="Precomputed calibration .json path (paired with its .npz).",
    )
    p_cor.add_argument(
        "--gaze-track",
        type=Path,
        default=None,
        help="Optional explicit per-frame gaze & confidence JSON/JSONL file for --mode external.",
    )
    p_cor.add_argument(
        "--external-fallback",
        choices=("analytic_blend", "passthrough_below_threshold"),
        default="analytic_blend",
    )
    p_cor.add_argument(
        "--landmarker",
        type=Path,
        default=DEFAULT_LANDMARKER_PATH,
        help="Pinned local MediaPipe face_landmarker.task path.",
    )
    p_cor.add_argument("--focal-factor", type=float, default=1.6)
    p_cor.add_argument("--supersample", type=int, choices=(1, 2, 3, 4), default=2)
    p_cor.add_argument("--causal", action="store_true", help="Use strictly causal gaze stabilization.")
    p_cor.add_argument("--no-catchlights", action="store_true")
    p_cor.add_argument("--no-occlusion-protection", action="store_true")
    p_cor.add_argument(
        "--selective-onset",
        type=float,
        default=0.46,
        help="Selective mode hysteresis onset threshold in (0, 1] (default: 0.46).",
    )
    p_cor.add_argument(
        "--selective-exit",
        type=float,
        default=0.24,
        help="Selective mode hysteresis exit threshold in (0, onset] (default: 0.24).",
    )
    p_cor.add_argument(
        "--selective-max-blend",
        type=float,
        default=0.84,
        help="Selective mode maximum narrow residual blend weight in (0, 1] (default: 0.84).",
    )
    p_cor.add_argument("--crf", type=int, default=14)
    p_cor.add_argument(
        "--dump-frames",
        type=str,
        default=None,
        help="Comma-separated frame indices or ranges to dump inspection PNG strips (e.g. '59-75,250-255').",
    )
    p_cor.add_argument(
        "--skip-hash-check",
        action="store_true",
        help="Disable pinned SHA-256 verification (for synthetic/custom test assets only).",
    )

    # inspect subcommand
    p_ins = sub.add_parser(
        "inspect",
        help="Print concise quantitative summary of a run's diagnostics.json and frames.jsonl.",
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

    if args.command == "calibrate":
        cfg = CorrectionConfig(
            focal_length_factor=float(args.focal_factor),
            verify_asset_hashes=not bool(args.skip_hash_check),
        )
        neutral_rgb, neutral_sha = verify_and_load_neutral_portrait(
            args.portrait, verify_hash=cfg.verify_asset_hashes
        )
        with MediaPipeFaceTracker(
            args.landmarker,
            expected_sha256=EXPECTED_LANDMARKER_SHA256,
            verify_hash=cfg.verify_asset_hashes,
        ) as tracker:
            open_candidates = []
            all_clip_obs = []
            clip_intr = None
            if args.video is not None:
                prelim = calibrate_binocular_model(
                    neutral_rgb,
                    tracker,
                    config=cfg,
                    neutral_portrait_path=str(args.portrait),
                    neutral_portrait_sha256=neutral_sha,
                )
                meta = probe_video_metadata(args.video)
                clip_intr = CameraIntrinsics.from_image_size(
                    meta.width, meta.height, focal_length_factor=cfg.focal_length_factor
                )
                prev_pose = None
                for idx, rgb in iter_decoded_rgb_frames(args.video, meta):
                    obs = observe_frame(
                        idx,
                        rgb,
                        tracker,
                        clip_intr,
                        rigid_template_3d=prelim.rigid_template_3d,
                        prev_pose=prev_pose,
                        config=cfg,
                    )
                    prev_pose = obs.head_pose if obs.geometry_trusted else None
                    all_clip_obs.append(obs)
                    if obs.geometry_trusted:
                        el, er = obs.eyes["image_left"], obs.eyes["image_right"]
                        if (
                            min(el.aperture_norm, er.aperture_norm)
                            >= cfg.min_calibration_aperture_norm
                            and min(el.open_iris_confidence, er.open_iris_confidence)
                            >= cfg.min_calibration_iris_confidence
                        ):
                            open_candidates.append((idx, rgb, obs))
                            if len(open_candidates) > max(48, cfg.max_calibration_frames * 3):
                                open_candidates = open_candidates[::2]

            calib = calibrate_binocular_model(
                neutral_rgb,
                tracker,
                config=cfg,
                open_clip_candidates=open_candidates or None,
                all_clip_observations=all_clip_obs or None,
                clip_intrinsics=clip_intr,
                neutral_portrait_path=str(args.portrait),
                neutral_portrait_sha256=neutral_sha,
            )
            jpath, npath = calib.save(args.out)
            print(
                json.dumps(
                    {
                        "calibration_json": str(jpath),
                        "calibration_npz": str(npath),
                        "metrics": calib.calibration_metrics,
                    },
                    indent=2,
                )
            )
        return 0

    if args.command == "correct":
        cfg = CorrectionConfig(
            mode=args.mode,
            focal_length_factor=float(args.focal_factor),
            verify_asset_hashes=not bool(args.skip_hash_check),
            supersample=int(args.supersample),
            causal=bool(args.causal),
            external_fallback_policy=args.external_fallback,
            enable_catchlights=not bool(args.no_catchlights),
            enable_occlusion_protection=not bool(args.no_occlusion_protection),
            selective_onset_threshold=float(args.selective_onset),
            selective_exit_threshold=float(args.selective_exit),
            selective_residual_max_blend=float(args.selective_max_blend),
        )
        summary = process_video_clip(
            args.input,
            args.output,
            output_dir=args.out_dir,
            neutral_portrait_path=args.portrait,
            calibration_path=args.calibration,
            gaze_track_path=args.gaze_track,
            landmarker_path=args.landmarker,
            config=cfg,
            dump_frames=_parse_frame_list(args.dump_frames),
            crf=int(args.crf),
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "inspect":
        report = inspect_diagnostics(args.path)
        print(json.dumps(report, indent=2))
        return 0

    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
