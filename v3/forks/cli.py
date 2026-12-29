"""Executable CLI for offline FlashHead Pro counterfactual fork and shifted-boundary trials.

Strictly uses the verified B master audio and approved fictional adult portrait only,
reusing v3.flashhead verified asset checks, pinned pipeline loader, audio embedding,
and 25 Hz encoder settings without modifying v3/flashhead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import torch

from v3.motion.acoustic import load_wav_48k_mono

from .constants import (
    BUDGET,
    CACHE,
    DEFAULT_ALT_NOISE_OFFSET,
    DEFAULT_BRANCH_GROUP,
    DEFAULT_CUTOFF_OFFSET_FRAMES,
    DEFAULT_DONOR_START_FRAME,
    DEFAULT_MAX_COUNTERFACTUAL_CHUNKS,
    DEFAULT_MAX_SHIFTED_CHUNKS,
    DEFAULT_OUT_ROOT,
    DEFAULT_POST_GROUPS,
    DEFAULT_SEED,
    DEFAULT_SHIFTED_END_FRAME,
    DEFAULT_SHIFTED_FOCUS_RANGE,
    DEFAULT_SHIFTED_OFFSETS,
    DEFAULT_SIZE,
    DEFAULT_SPLICE_FADE_SAMPLES_48K,
    DEFAULT_STOP_FADE_SAMPLES_48K,
    TICK,
    assert_safe_output_dir,
    check_models,
    pipeline_class,
    used_mib,
    verify_b_and_portrait_assets,
)
from .runner import (
    plan_counterfactual_trial,
    plan_shifted_boundary_trial,
    run_counterfactual_trial,
    run_shifted_boundary_trial,
)


def _resolve_cutoff_offsets(args: argparse.Namespace) -> list[int]:
    if args.cutoff_offset_samples is not None:
        return [int(x) for x in args.cutoff_offset_samples]
    subframe = int(args.cutoff_subframe_samples)
    if subframe < 0:
        raise ValueError(f"--cutoff-subframe-samples must be >= 0, got {subframe}")
    return [int(f) * TICK + subframe for f in args.cutoff_offset_frames]


def _resolve_donor_start(args: argparse.Namespace) -> int:
    if args.donor_start_sample is not None:
        return int(args.donor_start_sample)
    return int(args.donor_start_frame) * TICK


def _load_real_pipeline() -> object:
    """Verify pinned FlashHead Pro assets, enforce single-process GPU headroom, and load pipeline."""
    check_models()
    pipeline_cls = pipeline_class()
    if torch.distributed.is_initialized():
        raise RuntimeError("Run FlashHead Pro forks in a single process")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for real FlashHead Pro execution")
    total = torch.cuda.get_device_properties(0).total_memory
    available = (BUDGET - used_mib() - 512) * 2**20
    if available <= 0:
        raise RuntimeError(
            f"Insufficient GPU headroom within {BUDGET} MiB desktop budget "
            f"(currently used: {used_mib()} MiB)"
        )
    torch.cuda.set_per_process_memory_fraction(min(1.0, available / total))
    return pipeline_cls(str(CACHE / "pro"), "pro", str(CACHE / "wav"), device="cuda")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m v3.forks.cli",
        description=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. Counterfactual fork trial subcommand
    cf = sub.add_parser(
        "counterfactual",
        help="Run bounded offline FlashHead Pro counterfactual fork trial on B master + approved portrait.",
    )
    cf.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_ROOT / "counterfactual_b_probe",
        help="Ignored local output directory (default: v3/artifacts/forks/counterfactual_b_probe).",
    )
    cf.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[DEFAULT_SEED],
        help=f"Base seeds for prefix/matched-noise trajectories (default: [{DEFAULT_SEED}]).",
    )
    cf.add_argument(
        "--alt-noise-seed-offset",
        type=int,
        default=DEFAULT_ALT_NOISE_OFFSET,
        help=f"Offset added to each base seed when --alt-noise-seeds is omitted (default: {DEFAULT_ALT_NOISE_OFFSET}).",
    )
    cf.add_argument(
        "--alt-noise-seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit alternate noise seeds (1:1 with --seeds).",
    )
    cf.add_argument(
        "--branch-group",
        type=int,
        default=DEFAULT_BRANCH_GROUP,
        help=f"28-frame group index where the reproducible branch point is saved (default: {DEFAULT_BRANCH_GROUP}, frame 56).",
    )
    cf.add_argument(
        "--post-groups",
        type=int,
        default=DEFAULT_POST_GROUPS,
        help=f"Number of 28-frame groups generated after the branch point per arm (default: {DEFAULT_POST_GROUPS}).",
    )
    cutoff_grp = cf.add_mutually_exclusive_group()
    cutoff_grp.add_argument(
        "--cutoff-offset-frames",
        type=int,
        nargs="+",
        default=[DEFAULT_CUTOFF_OFFSET_FRAMES],
        help=(
            f"Inside-group cutoff offset(s) in 25 Hz frames past branch_frame "
            f"(default: [{DEFAULT_CUTOFF_OFFSET_FRAMES}], frame 66)."
        ),
    )
    cutoff_grp.add_argument(
        "--cutoff-offset-samples",
        type=int,
        nargs="+",
        default=None,
        help="Exact 48 kHz integer sample offset(s) past branch_sample_48k.",
    )
    cf.add_argument(
        "--cutoff-subframe-samples",
        type=int,
        default=0,
        help="Optional sub-frame 48 kHz sample offset added to --cutoff-offset-frames * 1920 (default: 0).",
    )
    donor_grp = cf.add_mutually_exclusive_group()
    donor_grp.add_argument(
        "--donor-start-frame",
        type=int,
        default=DEFAULT_DONOR_START_FRAME,
        help=f"Donor start frame inside B master for different_suffix (default: {DEFAULT_DONOR_START_FRAME}, 7.64 s).",
    )
    donor_grp.add_argument(
        "--donor-start-sample",
        type=int,
        default=None,
        help="Exact 48 kHz donor start sample inside B master for different_suffix.",
    )
    cf.add_argument(
        "--stop-fade-samples",
        type=int,
        default=DEFAULT_STOP_FADE_SAMPLES_48K,
        help=f"Strictly post-cutoff raised-cosine fade length in 48 kHz samples for controlled_stop (default: {DEFAULT_STOP_FADE_SAMPLES_48K}; 0 = hard zero).",
    )
    cf.add_argument(
        "--splice-fade-samples",
        type=int,
        default=DEFAULT_SPLICE_FADE_SAMPLES_48K,
        help=f"Strictly post-cutoff raised-cosine crossfade length in 48 kHz samples for different_suffix (default: {DEFAULT_SPLICE_FADE_SAMPLES_48K}; 0 = hard splice).",
    )
    cf.add_argument(
        "--no-alt-speech-cross",
        action="store_true",
        help="Skip controlled_stop__alt_noise and different_suffix__alt_noise (5 arms instead of full 7-arm crossed matrix).",
    )
    cf.add_argument("--size", type=int, choices=(512, 640, 720), default=DEFAULT_SIZE)
    cf.add_argument(
        "--max-total-chunks",
        type=int,
        default=DEFAULT_MAX_COUNTERFACTUAL_CHUNKS,
        help=f"Hard safety cap on total GPU chunks (default: {DEFAULT_MAX_COUNTERFACTUAL_CHUNKS}).",
    )
    cf.add_argument(
        "--plan-only",
        action="store_true",
        help="CPU-only dry run: verify B master + portrait hashes and print exact JSON plan without touching GPU or models.",
    )

    # 2. Separate shifted-boundary test subcommand
    sh = sub.add_parser(
        "shifted",
        help="Run separate shifted-boundary test with leading silence offsets + exact trim/reindex around B seed 77 frames 252-253.",
    )
    sh.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_ROOT / "shifted_b_77_252_probe",
        help="Ignored local output directory (default: v3/artifacts/forks/shifted_b_77_252_probe).",
    )
    sh.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[DEFAULT_SEED],
        help=f"Seed(s) to evaluate (default: [{DEFAULT_SEED}]).",
    )
    sh.add_argument(
        "--offsets",
        type=int,
        nargs="+",
        default=list(DEFAULT_SHIFTED_OFFSETS),
        help=f"Leading silence padding offsets in 25 Hz frames (default: {list(DEFAULT_SHIFTED_OFFSETS)}).",
    )
    sh.add_argument(
        "--end-frame",
        type=int,
        default=DEFAULT_SHIFTED_END_FRAME,
        help=f"Aligned original B frame count to export after trim/reindex (default: {DEFAULT_SHIFTED_END_FRAME}).",
    )
    sh.add_argument(
        "--focus-start",
        type=int,
        default=DEFAULT_SHIFTED_FOCUS_RANGE[0],
        help=f"Focus window start frame (inclusive, default: {DEFAULT_SHIFTED_FOCUS_RANGE[0]}).",
    )
    sh.add_argument(
        "--focus-end",
        type=int,
        default=DEFAULT_SHIFTED_FOCUS_RANGE[1],
        help=f"Focus window end frame (exclusive, default: {DEFAULT_SHIFTED_FOCUS_RANGE[1]}).",
    )
    sh.add_argument("--size", type=int, choices=(512, 640, 720), default=DEFAULT_SIZE)
    sh.add_argument(
        "--max-total-chunks",
        type=int,
        default=DEFAULT_MAX_SHIFTED_CHUNKS,
        help=f"Hard safety cap on total GPU chunks (default: {DEFAULT_MAX_SHIFTED_CHUNKS}).",
    )
    sh.add_argument(
        "--plan-only",
        action="store_true",
        help="CPU-only dry run: verify B master + portrait hashes and print exact JSON plan without touching GPU or models.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out_dir = assert_safe_output_dir(args.out_dir)

    verified = verify_b_and_portrait_assets()
    b_pcm_48k, _ = load_wav_48k_mono(verified.b_master_path)

    if args.command == "counterfactual":
        cutoff_offsets = _resolve_cutoff_offsets(args)
        donor_start = _resolve_donor_start(args)
        plan = plan_counterfactual_trial(
            b_pcm_48k,
            seeds=args.seeds,
            alt_noise_seeds=args.alt_noise_seeds,
            alt_noise_seed_offset=args.alt_noise_seed_offset,
            branch_group=args.branch_group,
            post_groups=args.post_groups,
            cutoff_offset_samples=cutoff_offsets,
            donor_start_48k=donor_start,
            stop_fade_samples_48k=args.stop_fade_samples,
            splice_fade_samples_48k=args.splice_fade_samples,
            include_alt_speech_cross=not args.no_alt_speech_cross,
            size=args.size,
            max_total_chunks=args.max_total_chunks,
        )
        if args.plan_only:
            print(
                json.dumps(
                    {
                        "verified_inputs": {
                            "portrait_path": str(verified.portrait_path),
                            "portrait_sha256": verified.portrait_sha256,
                            "b_master_path": str(verified.b_master_path),
                            "b_master_sha256": verified.b_master_sha256,
                        },
                        "out_dir": str(out_dir),
                        "plan": plan,
                    },
                    indent=2,
                    allow_nan=False,
                )
            )
            return 0

        pipe = _load_real_pipeline()
        result = run_counterfactual_trial(
            pipe,
            b_pcm_48k,
            portrait_path=verified.portrait_path,
            portrait_sha256=verified.portrait_sha256,
            b_master_path=verified.b_master_path,
            b_master_sha256=verified.b_master_sha256,
            out_dir=out_dir,
            seeds=args.seeds,
            alt_noise_seeds=args.alt_noise_seeds,
            alt_noise_seed_offset=args.alt_noise_seed_offset,
            branch_group=args.branch_group,
            post_groups=args.post_groups,
            cutoff_offset_samples=cutoff_offsets,
            donor_start_48k=donor_start,
            stop_fade_samples_48k=args.stop_fade_samples,
            splice_fade_samples_48k=args.splice_fade_samples,
            include_alt_speech_cross=not args.no_alt_speech_cross,
            size=args.size,
            max_total_chunks=args.max_total_chunks,
            evidence_mode="measured",
        )
        print(
            json.dumps(
                {
                    "run": result["run"],
                    "experiment_json": str(out_dir / "experiment.json"),
                    "measured_summary": result["measured_summary"],
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    if args.command == "shifted":
        focus_range = (int(args.focus_start), int(args.focus_end))
        plan = plan_shifted_boundary_trial(
            b_pcm_48k,
            seeds=args.seeds,
            offsets=args.offsets,
            end_frame=args.end_frame,
            focus_range=focus_range,
            size=args.size,
            max_total_chunks=args.max_total_chunks,
        )
        if args.plan_only:
            print(
                json.dumps(
                    {
                        "verified_inputs": {
                            "portrait_path": str(verified.portrait_path),
                            "portrait_sha256": verified.portrait_sha256,
                            "b_master_path": str(verified.b_master_path),
                            "b_master_sha256": verified.b_master_sha256,
                        },
                        "out_dir": str(out_dir),
                        "plan": plan,
                    },
                    indent=2,
                    allow_nan=False,
                )
            )
            return 0

        pipe = _load_real_pipeline()
        result = run_shifted_boundary_trial(
            pipe,
            b_pcm_48k,
            portrait_path=verified.portrait_path,
            portrait_sha256=verified.portrait_sha256,
            b_master_path=verified.b_master_path,
            b_master_sha256=verified.b_master_sha256,
            out_dir=out_dir,
            seeds=args.seeds,
            offsets=args.offsets,
            end_frame=args.end_frame,
            focus_range=focus_range,
            size=args.size,
            max_total_chunks=args.max_total_chunks,
            evidence_mode="measured",
        )
        print(
            json.dumps(
                {
                    "run": result["run"],
                    "shifted_summary_json": str(out_dir / "shifted_summary.json"),
                    "measured_summary": result["measured_summary"],
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    raise ValueError(f"Unknown command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
