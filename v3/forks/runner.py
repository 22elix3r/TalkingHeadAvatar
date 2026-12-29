"""Offline FlashHead Pro counterfactual fork and shifted-boundary runners."""

from __future__ import annotations

import json
import math
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
import torch

from v3.eval.probe_trace import export_events
from v3.eval.schema import read_jsonl, validate_trace_events
from v3.motion.acoustic import write_wav_48k_mono

from .audio import (
    BranchAudioSpec,
    PreparedBranchAudio,
    ShiftedAudioPlan,
    SpeechCondition,
    build_branch_audio,
    build_group_window_16k,
    build_shifted_audio,
    classify_frame_causality,
    extract_branch_history_16k,
    pad_audio_16k_for_windows,
    resample_48k_to_16k,
    validate_pcm_48k,
)
from .constants import (
    B_MASTER_SHA256,
    B_VOICE_NAME,
    BASIS_REVISION,
    BUDGET,
    CHARACTER_REVISION,
    DEFAULT_ALT_NOISE_OFFSET,
    DEFAULT_BRANCH_GROUP,
    DEFAULT_CUTOFF_OFFSET_FRAMES,
    DEFAULT_DONOR_START_FRAME,
    DEFAULT_MAX_COUNTERFACTUAL_CHUNKS,
    DEFAULT_MAX_SHIFTED_CHUNKS,
    DEFAULT_POST_GROUPS,
    DEFAULT_SEED,
    DEFAULT_SHIFTED_END_FRAME,
    DEFAULT_SHIFTED_FOCUS_RANGE,
    DEFAULT_SHIFTED_OFFSETS,
    DEFAULT_SIZE,
    DEFAULT_SPLICE_FADE_SAMPLES_48K,
    DEFAULT_STOP_FADE_SAMPLES_48K,
    FPS,
    FRESH,
    OVERLAP,
    PINS,
    PORTRAIT_SHA256,
    SAMPLE_RATE_48K,
    TICK,
    WINDOW,
    assert_safe_output_dir,
    embed,
    encoder_args,
    git_head_sha,
    sha256_array,
    sha256_file,
    used_mib,
)
from .snapshot import (
    BranchSnapshot,
    capture_branch_snapshot,
    check_pipeline_eval_and_caches,
    inspect_post_run_state,
    restore_branch_snapshot,
)

NoiseCondition = Literal["matched", "alt_noise"]
EvidenceMode = Literal["measured", "synthetic"]

ESTIMATED_SECONDS_PER_512_CHUNK = 5.7


@dataclass(frozen=True)
class BranchSpec:
    """One arm of the crossed (speech x noise) counterfactual matrix."""

    branch_id: str
    speech_condition: SpeechCondition
    noise_condition: NoiseCondition
    is_identical_replay: bool
    effective_noise_seed: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_branch_matrix(
    *,
    base_seed: int,
    alt_noise_seed: int,
    include_alt_speech_cross: bool = True,
) -> tuple[BranchSpec, ...]:
    """Construct the ordered counterfactual branch matrix.

    Places `continue__matched_replay` LAST so a single repeat check verifies both
    numerical repeatability AND zero leaked state from intervening speech/noise branches.
    """
    if int(alt_noise_seed) == int(base_seed):
        raise ValueError(
            f"alt_noise_seed ({alt_noise_seed}) must differ from base_seed ({base_seed})"
        )
    arms: list[BranchSpec] = [
        BranchSpec(
            branch_id="continue__matched",
            speech_condition="continue",
            noise_condition="matched",
            is_identical_replay=False,
            effective_noise_seed=None,
        ),
        BranchSpec(
            branch_id="controlled_stop__matched",
            speech_condition="controlled_stop",
            noise_condition="matched",
            is_identical_replay=False,
            effective_noise_seed=None,
        ),
        BranchSpec(
            branch_id="different_suffix__matched",
            speech_condition="different_suffix",
            noise_condition="matched",
            is_identical_replay=False,
            effective_noise_seed=None,
        ),
        BranchSpec(
            branch_id="continue__alt_noise",
            speech_condition="continue",
            noise_condition="alt_noise",
            is_identical_replay=False,
            effective_noise_seed=int(alt_noise_seed),
        ),
    ]
    if include_alt_speech_cross:
        arms.extend(
            [
                BranchSpec(
                    branch_id="controlled_stop__alt_noise",
                    speech_condition="controlled_stop",
                    noise_condition="alt_noise",
                    is_identical_replay=False,
                    effective_noise_seed=int(alt_noise_seed),
                ),
                BranchSpec(
                    branch_id="different_suffix__alt_noise",
                    speech_condition="different_suffix",
                    noise_condition="alt_noise",
                    is_identical_replay=False,
                    effective_noise_seed=int(alt_noise_seed),
                ),
            ]
        )
    arms.append(
        BranchSpec(
            branch_id="continue__matched_replay",
            speech_condition="continue",
            noise_condition="matched",
            is_identical_replay=True,
            effective_noise_seed=None,
        )
    )
    return tuple(arms)


def _is_cuda_pipe(pipe: Any) -> bool:
    return torch.device(getattr(pipe, "device", "cpu")).type == "cuda"


def _sync_device(pipe: Any) -> None:
    if _is_cuda_pipe(pipe):
        torch.cuda.synchronize()


def _sample_used_mib(pipe: Any, mem_fn: Callable[[], int] | None = None) -> int | None:
    if mem_fn is not None:
        return int(mem_fn())
    if _is_cuda_pipe(pipe):
        return int(used_mib())
    return None


def _reset_peak_mem(pipe: Any) -> None:
    if _is_cuda_pipe(pipe):
        torch.cuda.reset_peak_memory_stats()


def _peak_mem_mib(pipe: Any) -> tuple[float | None, float | None, str | None]:
    if not _is_cuda_pipe(pipe):
        return None, None, None
    return (
        torch.cuda.max_memory_allocated() / 2**20,
        torch.cuda.max_memory_reserved() / 2**20,
        torch.cuda.get_device_name(),
    )


def decode_output_frames(output: torch.Tensor, *, n: int, size: int) -> np.ndarray:
    """Convert pipeline output (3, WINDOW, size, size) in [-1, 1] to uint8 RGB (n, size, size, 3)."""
    if output.shape != (3, WINDOW, size, size) or not torch.isfinite(output).all():
        raise ValueError(
            f"Unexpected Pro output shape/finiteness: shape={tuple(output.shape)}, "
            f"expected=(3, {WINDOW}, {size}, {size})"
        )
    if not (1 <= n <= FRESH):
        raise ValueError(f"Expected 1 <= n <= {FRESH}, got {n}")
    return (
        ((output[:, OVERLAP : OVERLAP + n].permute(1, 2, 3, 0) + 1.0) * 127.5)
        .clamp(0, 255)
        .round()
        .byte()
        .contiguous()
        .cpu()
        .numpy()
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def default_clip_encoder(
    mp4_path: Path,
    audio_wav_path: Path,
    frames_rgb: np.ndarray,
    mux_pcm_48k: np.ndarray,
    size: int,
) -> dict[str, Any]:
    """Write exact 48 kHz WAV and encode native 25 Hz MP4 via v3.flashhead.probe.encoder_args."""
    if frames_rgb.ndim != 4 or frames_rgb.shape[1:] != (size, size, 3) or frames_rgb.dtype != np.uint8:
        raise ValueError(f"Unexpected RGB frames tensor: {frames_rgb.shape} {frames_rgb.dtype}")
    count = int(frames_rgb.shape[0])
    wav_meta = write_wav_48k_mono(audio_wav_path, mux_pcm_48k, sample_rate_hz=SAMPLE_RATE_48K)
    cmd = encoder_args(mp4_path, audio_wav_path, count, size)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        assert writer.stdin is not None
        writer.stdin.write(np.ascontiguousarray(frames_rgb).tobytes())
        writer.stdin.close()
        rc = writer.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg encoder failed with exit code {rc} for {mp4_path}")
    mp4_digest, mp4_size = sha256_file(mp4_path)
    return {
        "mp4_path": str(mp4_path),
        "mp4_sha256": mp4_digest,
        "mp4_size_bytes": mp4_size,
        "audio_wav_path": str(audio_wav_path),
        "audio_wav_sha256": wav_meta.sha256,
        "audio_wav_samples_48k": wav_meta.num_samples,
        "frame_count": count,
        "fps": FPS,
        "raster_size": size,
        "encoder_command": cmd,
    }


def _write_and_validate_trace(
    trace_path: Path,
    rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Write native trace.jsonl, export canonical events.jsonl at 25 Hz, and verify strict validation."""
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, allow_nan=False) + "\n")
    events_path = export_events(trace_path, video_fps=FPS)
    parsed = read_jsonl(events_path)
    check = validate_trace_events(parsed, video_cadence_samples=TICK)
    if not check.ok:
        raise RuntimeError(f"Validated events.jsonl failed re-check: {check.issues[:3]}")
    trace_sha, _ = sha256_file(trace_path)
    events_sha, _ = sha256_file(events_path)
    return {
        "trace_jsonl_path": str(trace_path),
        "trace_jsonl_sha256": trace_sha,
        "events_jsonl_path": str(events_path),
        "events_jsonl_sha256": events_sha,
        "events_validated": True,
        "event_count": check.event_count,
        "video_fps": FPS,
        "cadence_samples_48k": TICK,
    }


def compute_frame_rgb_diffs(
    frames_a: np.ndarray,
    frames_b: np.ndarray,
    *,
    start_frame: int,
    branch_frame: int | None = None,
    cutoff_sample_48k: int | None = None,
) -> dict[str, Any]:
    """Measure raw uint8 RGB differences frame-by-frame and aggregated by causality zone."""
    if frames_a.shape != frames_b.shape:
        raise ValueError(f"Frame shape mismatch: {frames_a.shape} vs {frames_b.shape}")
    if frames_a.ndim != 4 or frames_a.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (T, H, W, 3), got {frames_a.shape} {frames_a.dtype}")

    diff = np.abs(frames_a.astype(np.int16) - frames_b.astype(np.int16))
    t_count = int(frames_a.shape[0])
    per_frame: list[dict[str, Any]] = []
    zone_buckets: dict[str, list[dict[str, Any]]] = {}

    for i in range(t_count):
        f_idx = start_frame + i
        d_i = diff[i]
        mean_abs = float(np.mean(d_i, dtype=np.float64))
        rmse = float(math.sqrt(float(np.mean(d_i.astype(np.float64) ** 2))))
        max_abs = int(np.max(d_i))
        entry: dict[str, Any] = {
            "frame_id": f_idx,
            "sample_start_48k": f_idx * TICK,
            "sample_end_48k": (f_idx + 1) * TICK,
            "mean_abs_rgb": mean_abs,
            "rmse_rgb": rmse,
            "max_abs_rgb": max_abs,
            "exact_match": max_abs == 0,
        }
        if branch_frame is not None and cutoff_sample_48k is not None:
            zone = classify_frame_causality(
                f_idx, branch_frame=branch_frame, cutoff_sample_48k=cutoff_sample_48k
            )
            entry["causality_zone"] = zone
            zone_buckets.setdefault(zone, []).append(entry)
        per_frame.append(entry)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {
                "frame_count": 0,
                "mean_of_mean_abs_rgb": None,
                "max_of_mean_abs_rgb": None,
                "mean_of_rmse_rgb": None,
                "max_abs_rgb": None,
                "exact_match_frames": 0,
            }
        return {
            "frame_count": len(items),
            "mean_of_mean_abs_rgb": float(
                np.mean([x["mean_abs_rgb"] for x in items], dtype=np.float64)
            ),
            "max_of_mean_abs_rgb": float(max(x["mean_abs_rgb"] for x in items)),
            "mean_of_rmse_rgb": float(
                np.mean([x["rmse_rgb"] for x in items], dtype=np.float64)
            ),
            "max_abs_rgb": int(max(x["max_abs_rgb"] for x in items)),
            "exact_match_frames": sum(1 for x in items if x["exact_match"]),
        }

    by_zone = {zone: _agg(items) for zone, items in zone_buckets.items()}
    return {
        "evidence_status": "measured",
        "start_frame": start_frame,
        "end_frame": start_frame + t_count,
        "overall": _agg(per_frame),
        "by_causality_zone": by_zone,
        "per_frame": per_frame,
    }


def _build_provenance(
    *,
    portrait_path: Path,
    portrait_sha256: str,
    b_master_path: Path,
    b_master_sha256: str,
    evidence_mode: EvidenceMode,
    evidence_class: str,
    size: int,
    pipe: Any | None,
) -> dict[str, Any]:
    gpu_name = None
    if pipe is not None and _is_cuda_pipe(pipe):
        gpu_name = torch.cuda.get_device_name()
    return {
        "model": "SoulX-FlashHead Pro",
        "upstream_repo": PINS["repo"],
        "upstream_revision": PINS["revision"],
        "pro_model_repo": PINS["models"]["pro"]["repo"],
        "pro_model_revision": PINS["models"]["pro"]["revision"],
        "wav2vec_repo": PINS["models"]["wav"]["repo"],
        "wav2vec_revision": PINS["models"]["wav"]["revision"],
        "git_head": git_head_sha(),
        "torch": str(torch.__version__),
        "device": str(getattr(pipe, "device", "none")) if pipe is not None else "plan_only",
        "gpu": gpu_name,
        "voice": B_VOICE_NAME,
        "b_master_path": str(b_master_path),
        "b_master_sha256": b_master_sha256,
        "portrait_path": str(portrait_path),
        "portrait_sha256": portrait_sha256,
        "character_revision": CHARACTER_REVISION,
        "basis_revision": BASIS_REVISION,
        "fps": FPS,
        "cadence_samples_48k": TICK,
        "raster_size": size,
        "synthetic_or_measured": evidence_mode,
        "evidence_class": evidence_class,
        "serialization": "in_memory_snapshot_only_no_pickle",
    }


def plan_counterfactual_trial(
    b_pcm_48k: np.ndarray,
    *,
    seeds: Sequence[int] = (DEFAULT_SEED,),
    alt_noise_seeds: Sequence[int] | None = None,
    alt_noise_seed_offset: int = DEFAULT_ALT_NOISE_OFFSET,
    branch_group: int = DEFAULT_BRANCH_GROUP,
    post_groups: int = DEFAULT_POST_GROUPS,
    cutoff_offset_samples: Sequence[int] = (DEFAULT_CUTOFF_OFFSET_FRAMES * TICK,),
    donor_start_48k: int = DEFAULT_DONOR_START_FRAME * TICK,
    stop_fade_samples_48k: int = DEFAULT_STOP_FADE_SAMPLES_48K,
    splice_fade_samples_48k: int = DEFAULT_SPLICE_FADE_SAMPLES_48K,
    include_alt_speech_cross: bool = True,
    size: int = DEFAULT_SIZE,
    max_total_chunks: int = DEFAULT_MAX_COUNTERFACTUAL_CHUNKS,
) -> dict[str, Any]:
    """Validate parameters and build a CPU-only counterfactual execution plan with exact bounds."""
    base_48k = validate_pcm_48k(b_pcm_48k)
    if not seeds:
        raise ValueError("Provide at least one base seed")
    if not cutoff_offset_samples:
        raise ValueError("Provide at least one cutoff offset")
    if branch_group < 0 or post_groups <= 0:
        raise ValueError("Require branch_group >= 0 and post_groups >= 1")
    if size not in (512, 640, 720):
        raise ValueError(f"Unsupported raster size {size}; choose 512, 640, or 720")

    seed_list = [int(s) for s in seeds]
    if alt_noise_seeds is None:
        alt_list = [s + int(alt_noise_seed_offset) for s in seed_list]
    else:
        alt_list = [int(s) for s in alt_noise_seeds]
        if len(alt_list) != len(seed_list):
            raise ValueError("alt_noise_seeds length must match seeds length")

    total_b_frames = math.ceil(len(base_48k) / TICK)
    branch_sample_48k = branch_group * FRESH * TICK
    end_frame = min((branch_group + post_groups) * FRESH, total_b_frames)
    end_sample_48k = end_frame * TICK
    base_16k = resample_48k_to_16k(base_48k)
    padded_16k = pad_audio_16k_for_windows(base_16k)
    snap_prefix_16k, snap_history_16k = extract_branch_history_16k(
        base_16k, padded_16k, branch_group
    )

    cutoff_plans: list[dict[str, Any]] = []
    for offset_s48 in cutoff_offset_samples:
        cutoff_s48 = branch_sample_48k + int(offset_s48)
        per_speech: dict[str, Any] = {}
        for cond in ("continue", "controlled_stop", "different_suffix"):
            spec = BranchAudioSpec(
                speech_condition=cond,  # type: ignore[arg-type]
                branch_group=branch_group,
                post_groups=post_groups,
                cutoff_sample_48k=cutoff_s48,
                donor_start_48k=donor_start_48k if cond == "different_suffix" else None,
                stop_fade_samples_48k=stop_fade_samples_48k,
                splice_fade_samples_48k=splice_fade_samples_48k,
            )
            prepared = build_branch_audio(
                base_48k,
                baseline_audio_16k=base_16k,
                snapshot_prefix_audio_16k=snap_prefix_16k,
                snapshot_audio_history_16k=snap_history_16k,
                spec=spec,
            )
            per_speech[cond] = {
                "spec": spec.to_dict(),
                "source_intervals_48k": [iv.to_dict() for iv in prepared.source_intervals_48k],
                "donor_range_48k": list(prepared.donor_range_48k)
                if prepared.donor_range_48k is not None
                else None,
                "donor_rms": prepared.donor_rms,
                "leakage": prepared.leakage.to_dict(),
            }
        cutoff_plans.append(
            {
                "cutoff_offset_samples_48k": int(offset_s48),
                "cutoff_sample_48k": cutoff_s48,
                "cutoff_frame": cutoff_s48 // TICK,
                "cutoff_subframe_samples_48k": cutoff_s48 % TICK,
                "cutoff_time_s": cutoff_s48 / float(SAMPLE_RATE_48K),
                "interventions": per_speech,
            }
        )

    sample_matrix = build_branch_matrix(
        base_seed=seed_list[0],
        alt_noise_seed=alt_list[0],
        include_alt_speech_cross=include_alt_speech_cross,
    )
    branches_per_cutoff = len(sample_matrix)
    chunks_per_seed = branch_group + len(cutoff_plans) * branches_per_cutoff * post_groups
    total_chunks = len(seed_list) * chunks_per_seed

    if total_chunks > max_total_chunks:
        raise ValueError(
            f"Planned counterfactual probe requires {total_chunks} GPU chunks, exceeding "
            f"max_total_chunks={max_total_chunks}. Reduce seeds/cutoffs/post_groups or pass "
            f"--max-total-chunks {total_chunks}."
        )

    return {
        "mode": "counterfactual",
        "voice": B_VOICE_NAME,
        "b_master_samples_48k": len(base_48k),
        "b_master_frames_25hz": math.ceil(len(base_48k) / TICK),
        "raster_size": size,
        "seeds": seed_list,
        "alt_noise_seeds": alt_list,
        "branch_group": branch_group,
        "branch_frame": branch_group * FRESH,
        "branch_sample_48k": branch_sample_48k,
        "post_groups": post_groups,
        "end_frame": end_frame,
        "end_sample_48k": end_sample_48k,
        "include_alt_speech_cross": include_alt_speech_cross,
        "branch_order": [arm.branch_id for arm in sample_matrix],
        "branches_per_cutoff": branches_per_cutoff,
        "prefix_chunks_per_seed": branch_group,
        "total_planned_chunks": total_chunks,
        "max_total_chunks": max_total_chunks,
        "estimated": {
            "evidence_status": "estimated",
            "assumed_seconds_per_chunk_512": ESTIMATED_SECONDS_PER_512_CHUNK,
            "estimated_gpu_seconds_at_512": (
                round(total_chunks * ESTIMATED_SECONDS_PER_512_CHUNK, 2) if size == 512 else None
            ),
            "memory_budget_ceiling_mib": BUDGET,
        },
        "cutoffs": cutoff_plans,
    }


@torch.no_grad()
def run_counterfactual_trial(
    pipe: Any,
    b_pcm_48k: np.ndarray,
    *,
    portrait_path: Path,
    portrait_sha256: str = PORTRAIT_SHA256,
    b_master_path: Path,
    b_master_sha256: str = B_MASTER_SHA256,
    out_dir: Path,
    seeds: Sequence[int] = (DEFAULT_SEED,),
    alt_noise_seeds: Sequence[int] | None = None,
    alt_noise_seed_offset: int = DEFAULT_ALT_NOISE_OFFSET,
    branch_group: int = DEFAULT_BRANCH_GROUP,
    post_groups: int = DEFAULT_POST_GROUPS,
    cutoff_offset_samples: Sequence[int] = (DEFAULT_CUTOFF_OFFSET_FRAMES * TICK,),
    donor_start_48k: int = DEFAULT_DONOR_START_FRAME * TICK,
    stop_fade_samples_48k: int = DEFAULT_STOP_FADE_SAMPLES_48K,
    splice_fade_samples_48k: int = DEFAULT_SPLICE_FADE_SAMPLES_48K,
    include_alt_speech_cross: bool = True,
    size: int = DEFAULT_SIZE,
    max_total_chunks: int = DEFAULT_MAX_COUNTERFACTUAL_CHUNKS,
    evidence_mode: EvidenceMode = "measured",
    encoder_fn: Callable[..., dict[str, Any]] = default_clip_encoder,
    mem_fn: Callable[[], int] | None = None,
) -> dict[str, Any]:
    """Execute the offline FlashHead Pro counterfactual fork trial and export local clips + validated traces."""
    safe_out = assert_safe_output_dir(out_dir)
    plan = plan_counterfactual_trial(
        b_pcm_48k,
        seeds=seeds,
        alt_noise_seeds=alt_noise_seeds,
        alt_noise_seed_offset=alt_noise_seed_offset,
        branch_group=branch_group,
        post_groups=post_groups,
        cutoff_offset_samples=cutoff_offset_samples,
        donor_start_48k=donor_start_48k,
        stop_fade_samples_48k=stop_fade_samples_48k,
        splice_fade_samples_48k=splice_fade_samples_48k,
        include_alt_speech_cross=include_alt_speech_cross,
        size=size,
        max_total_chunks=max_total_chunks,
    )
    safe_out.mkdir(parents=True, exist_ok=True)

    evidence_class = (
        "offline_25hz_counterfactual_fork"
        if evidence_mode == "measured"
        else "synthetic_25hz_counterfactual_fork_fixture"
    )
    provenance = _build_provenance(
        portrait_path=portrait_path,
        portrait_sha256=portrait_sha256,
        b_master_path=b_master_path,
        b_master_sha256=b_master_sha256,
        evidence_mode=evidence_mode,
        evidence_class=evidence_class,
        size=size,
        pipe=pipe,
    )

    base_48k = validate_pcm_48k(b_pcm_48k)
    total_b_frames = math.ceil(len(base_48k) / TICK)
    base_16k = resample_48k_to_16k(base_48k)
    padded_base_16k = pad_audio_16k_for_windows(base_16k)
    prefix_16k, history_16k = extract_branch_history_16k(base_16k, padded_base_16k, branch_group)
    branch_frame = branch_group * FRESH
    end_frame = min((branch_group + post_groups) * FRESH, total_b_frames)
    branch_sample_48k = branch_frame * TICK
    experiment_run_id = f"fork-cf-{time.time_ns()}"
    trial_t0 = time.monotonic_ns()

    seed_results: list[dict[str, Any]] = []
    for base_seed, alt_seed in zip(plan["seeds"], plan["alt_noise_seeds"], strict=True):
        _reset_peak_mem(pipe)
        prep_t0 = time.monotonic_ns()
        pipe.prepare_params(
            str(portrait_path),
            (size, size),
            WINDOW,
            OVERLAP,
            4,
            seed=base_seed,
            shift=5,
            color_correction_strength=1.0,
            use_face_crop=False,
        )
        _sync_device(pipe)
        prep_t1 = time.monotonic_ns()
        eval_modes, vae_clean, _ = check_pipeline_eval_and_caches(pipe, clear_vae_cache=True)

        # Render prefix groups 0 .. branch_group - 1 ONCE per base_seed.
        prefix_chunks: list[dict[str, Any]] = []
        prefix_frame_blocks: list[np.ndarray] = []
        for g in range(branch_group):
            win = build_group_window_16k(padded_base_16k, g)
            t0 = time.monotonic_ns()
            output = pipe.generate(embed(pipe, win))
            frames = decode_output_frames(output, n=FRESH, size=size)
            _sync_device(pipe)
            t1 = time.monotonic_ns()
            del output
            cur_mib = _sample_used_mib(pipe, mem_fn)
            if cur_mib is not None and cur_mib > BUDGET:
                raise RuntimeError(
                    f"Exceeded total GPU memory budget during prefix: {cur_mib} > {BUDGET} MiB"
                )
            prefix_frame_blocks.append(frames)
            prefix_chunks.append(
                {
                    "group_index": g,
                    "first": g * FRESH,
                    "frames": FRESH,
                    "service_ns": t1 - t0,
                    "service_ms": (t1 - t0) / 1e6,
                    "completed_monotonic_ns": t1,
                    "used_mib": cur_mib,
                    "window_sha256": sha256_array(win),
                }
            )

        if prefix_frame_blocks:
            prefix_frames_rgb = np.concatenate(prefix_frame_blocks, axis=0)
        else:
            prefix_frames_rgb = np.zeros((0, size, size, 3), dtype=np.uint8)

        snapshot: BranchSnapshot = capture_branch_snapshot(
            pipe,
            base_seed=base_seed,
            branch_group=branch_group,
            prefix_pcm_48k=base_48k[:branch_sample_48k],
            prefix_audio_16k=prefix_16k,
            audio_history_16k=history_16k,
            prefix_frames_rgb=prefix_frames_rgb,
            prefix_chunk_records=tuple(prefix_chunks),
        )

        seed_dir = safe_out / f"seed_{base_seed}_bg{branch_group}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        _write_json(
            seed_dir / "snapshot_provenance.json",
            {
                "run": experiment_run_id,
                "base_seed": base_seed,
                "alt_noise_seed": alt_seed,
                "branch_group": branch_group,
                "branch_frame": branch_frame,
                "branch_sample_48k": branch_sample_48k,
                "branch_sample_16k": snapshot.branch_sample_16k,
                "prepare_ms": (prep_t1 - prep_t0) / 1e6,
                "eval_modes": eval_modes,
                "vae_cache_clean": vae_clean,
                "hashes": snapshot.hashes.to_dict(),
                "capture_checks": snapshot.capture_checks,
                "prefix_chunks": prefix_chunks,
            },
        )

        matrix = build_branch_matrix(
            base_seed=base_seed,
            alt_noise_seed=alt_seed,
            include_alt_speech_cross=include_alt_speech_cross,
        )

        cutoff_reports: list[dict[str, Any]] = []
        for offset_s48 in cutoff_offset_samples:
            cutoff_s48 = branch_sample_48k + int(offset_s48)
            cutoff_dir = seed_dir / f"cutoff_s{cutoff_s48}_f{cutoff_s48 // TICK}"
            cutoff_dir.mkdir(parents=True, exist_ok=True)

            prepared_by_speech: dict[SpeechCondition, PreparedBranchAudio] = {}
            for cond in ("continue", "controlled_stop", "different_suffix"):
                audio_spec = BranchAudioSpec(
                    speech_condition=cond,  # type: ignore[arg-type]
                    branch_group=branch_group,
                    post_groups=post_groups,
                    cutoff_sample_48k=cutoff_s48,
                    donor_start_48k=donor_start_48k if cond == "different_suffix" else None,
                    stop_fade_samples_48k=stop_fade_samples_48k,
                    splice_fade_samples_48k=splice_fade_samples_48k,
                )
                prepared_by_speech[cond] = build_branch_audio(  # type: ignore[index]
                    base_48k,
                    baseline_audio_16k=base_16k,
                    snapshot_prefix_audio_16k=snapshot.prefix_audio_16k,
                    snapshot_audio_history_16k=snapshot.audio_history_16k,
                    spec=audio_spec,
                )

            branch_frames_post: dict[str, np.ndarray] = {}
            branch_reports: dict[str, dict[str, Any]] = {}

            for branch_idx, arm in enumerate(matrix):
                branch_dir = cutoff_dir / arm.branch_id
                branch_dir.mkdir(parents=True, exist_ok=True)
                prepared = prepared_by_speech[arm.speech_condition]

                restore_report = restore_branch_snapshot(
                    pipe,
                    snapshot,
                    noise_seed=arm.effective_noise_seed,
                )

                _reset_peak_mem(pipe)
                branch_t0 = time.monotonic_ns()
                post_blocks: list[np.ndarray] = []
                post_chunks: list[dict[str, Any]] = []

                for offset_g in range(post_groups):
                    g = branch_group + offset_g
                    first_f = g * FRESH
                    n_frames = min(FRESH, end_frame - first_f)
                    if n_frames <= 0:
                        break
                    win = build_group_window_16k(prepared.padded_audio_16k, g)
                    t0 = time.monotonic_ns()
                    output = pipe.generate(embed(pipe, win))
                    frames = decode_output_frames(output, n=n_frames, size=size)
                    _sync_device(pipe)
                    t1 = time.monotonic_ns()
                    del output
                    cur_mib = _sample_used_mib(pipe, mem_fn)
                    if cur_mib is not None and cur_mib > BUDGET:
                        raise RuntimeError(
                            f"Exceeded total GPU memory budget in branch {arm.branch_id}: "
                            f"{cur_mib} > {BUDGET} MiB"
                        )
                    post_blocks.append(frames)
                    post_chunks.append(
                        {
                            "group_index": g,
                            "first": first_f,
                            "frames": n_frames,
                            "service_ns": t1 - t0,
                            "service_ms": (t1 - t0) / 1e6,
                            "completed_monotonic_ns": t1,
                            "used_mib": cur_mib,
                            "window_sha256": sha256_array(win),
                        }
                    )

                post_run_state = inspect_post_run_state(pipe, snapshot)
                post_rgb = np.concatenate(post_blocks, axis=0)
                if prefix_frames_rgb.shape[0] > 0:
                    full_rgb = np.concatenate([snapshot.prefix_frames_rgb, post_rgb], axis=0)
                else:
                    full_rgb = post_rgb

                # Verify shared prefix pixels were never modified.
                if branch_frame > 0 and not np.array_equal(
                    full_rgb[:branch_frame], snapshot.prefix_frames_rgb
                ):
                    raise RuntimeError("Shared prefix frames mutated unexpectedly")

                clip_meta = encoder_fn(
                    branch_dir / "take.mp4",
                    branch_dir / "audio.wav",
                    full_rgb,
                    prepared.mux_pcm_48k,
                    size,
                )
                branch_t1 = time.monotonic_ns()
                peak_alloc, peak_res, gpu_name = _peak_mem_mib(pipe)

                # Build canonical 25 Hz portrait trace for [0, end_frame), distinguishing
                # prefix_shared frames from branch_generated frames without double-counting latency.
                branch_run_id = f"{experiment_run_id}-s{base_seed}-c{cutoff_s48}-{arm.branch_id}"
                session_id = f"flashhead-fork-{arm.branch_id}"
                trace_rows: list[dict[str, Any]] = []
                seq = 0

                for p_chunk in snapshot.prefix_chunk_records:
                    first_f = int(p_chunk["first"])
                    n_f = int(p_chunk["frames"])
                    done_ns = int(p_chunk["completed_monotonic_ns"])
                    for f_id in range(first_f, first_f + n_f):
                        trace_rows.append(
                            {
                                "run": branch_run_id,
                                "session": session_id,
                                "turn": 0,
                                "epoch": 0,
                                "seq": seq,
                                "event": "frame_composed",
                                "clock_id": "host_monotonic",
                                "monotonic_ns": done_ns,
                                "frame_id": f_id,
                                "source_sample_start": f_id * TICK,
                                "source_sample_end": (f_id + 1) * TICK,
                                "media_pts": f_id * TICK,
                                "rate_hz": SAMPLE_RATE_48K,
                                "service_ns": None,
                                "outcome": "ok",
                                "synthetic_or_measured": evidence_mode,
                                "evidence_class": evidence_class,
                                "character_revision": CHARACTER_REVISION,
                                "basis_revision": BASIS_REVISION,
                                "details": {
                                    "offline": True,
                                    "phase": "prefix_shared",
                                    "reused_from_prefix": True,
                                    "branch_id": arm.branch_id,
                                    "speech_condition": arm.speech_condition,
                                    "noise_condition": arm.noise_condition,
                                    "is_identical_replay": arm.is_identical_replay,
                                    "base_seed": base_seed,
                                    "effective_noise_seed": arm.effective_noise_seed,
                                    "branch_frame": branch_frame,
                                    "cutoff_sample_48k": cutoff_s48,
                                    "causality_zone": "pre_branch",
                                    "chunk_first": first_f,
                                    "chunk_frames": n_f,
                                    "voice": B_VOICE_NAME,
                                },
                            }
                        )
                        seq += 1

                for c_chunk in post_chunks:
                    first_f = int(c_chunk["first"])
                    n_f = int(c_chunk["frames"])
                    done_ns = int(c_chunk["completed_monotonic_ns"])
                    svc_ns = int(c_chunk["service_ns"])
                    for f_id in range(first_f, first_f + n_f):
                        trace_rows.append(
                            {
                                "run": branch_run_id,
                                "session": session_id,
                                "turn": 0,
                                "epoch": 0,
                                "seq": seq,
                                "event": "frame_composed",
                                "clock_id": "host_monotonic",
                                "monotonic_ns": done_ns,
                                "frame_id": f_id,
                                "source_sample_start": f_id * TICK,
                                "source_sample_end": (f_id + 1) * TICK,
                                "media_pts": f_id * TICK,
                                "rate_hz": SAMPLE_RATE_48K,
                                "service_ns": svc_ns if f_id == first_f else None,
                                "outcome": "ok",
                                "synthetic_or_measured": evidence_mode,
                                "evidence_class": evidence_class,
                                "character_revision": CHARACTER_REVISION,
                                "basis_revision": BASIS_REVISION,
                                "details": {
                                    "offline": True,
                                    "phase": "branch_generated",
                                    "reused_from_prefix": False,
                                    "branch_id": arm.branch_id,
                                    "execution_order_index": branch_idx,
                                    "speech_condition": arm.speech_condition,
                                    "noise_condition": arm.noise_condition,
                                    "is_identical_replay": arm.is_identical_replay,
                                    "base_seed": base_seed,
                                    "effective_noise_seed": arm.effective_noise_seed,
                                    "branch_frame": branch_frame,
                                    "cutoff_sample_48k": cutoff_s48,
                                    "causality_zone": classify_frame_causality(
                                        f_id,
                                        branch_frame=branch_frame,
                                        cutoff_sample_48k=cutoff_s48,
                                    ),
                                    "chunk_first": first_f,
                                    "chunk_frames": n_f,
                                    "voice": B_VOICE_NAME,
                                },
                            }
                        )
                        seq += 1

                validation_meta = _write_and_validate_trace(
                    branch_dir / "trace.jsonl", trace_rows
                )

                branch_report = {
                    "run": branch_run_id,
                    "experiment_run": experiment_run_id,
                    "provenance": provenance,
                    "execution_order_index": branch_idx,
                    "branch": arm.to_dict(),
                    "branch_point": {
                        "base_seed": base_seed,
                        "branch_group": branch_group,
                        "branch_frame": branch_frame,
                        "branch_sample_48k": branch_sample_48k,
                        "branch_sample_16k": snapshot.branch_sample_16k,
                        "post_branch_frame_range": [branch_frame, end_frame],
                        "snapshot_hashes": snapshot.hashes.to_dict(),
                        "restore_checks": restore_report.to_dict(),
                        "post_run_state": post_run_state,
                    },
                    "audio_intervention": {
                        "spec": prepared.spec.to_dict(),
                        "pcm_48k_sha256": prepared.pcm_48k_sha256,
                        "mux_pcm_48k_sha256": prepared.mux_pcm_48k_sha256,
                        "effective_audio_16k_sha256": prepared.effective_audio_16k_sha256,
                        "padded_mux_samples_48k": prepared.padded_mux_samples_48k,
                        "donor_range_48k": list(prepared.donor_range_48k)
                        if prepared.donor_range_48k is not None
                        else None,
                        "donor_rms": prepared.donor_rms,
                        "source_intervals_48k": [
                            iv.to_dict() for iv in prepared.source_intervals_48k
                        ],
                        "post_group_windows": list(prepared.post_group_windows),
                    },
                    "resampling_leakage": prepared.leakage.to_dict(),
                    "output_hashes": {
                        "post_branch_rgb_sha256": sha256_array(post_rgb),
                        "full_clip_rgb_sha256": sha256_array(full_rgb),
                    },
                    "clip": clip_meta,
                    "validation": validation_meta,
                    "timing_and_memory": {
                        "estimated": {
                            "evidence_status": "estimated",
                            "memory_budget_ceiling_mib": BUDGET,
                        },
                        "measured": {
                            "evidence_status": evidence_mode,
                            "chunk_boundary": "audio features through CPU RGB, excluding encode",
                            "gpu": gpu_name,
                            "peak_allocated_mib": peak_alloc,
                            "peak_reserved_mib": peak_res,
                            "branch_render_and_mux_s": (branch_t1 - branch_t0) / 1e9,
                            "post_chunks": post_chunks,
                        },
                    },
                    "limitations": [
                        "Offline 25 Hz FlashHead Pro teacher probe; not a live 30 Hz or browser playback test.",
                        "Prefix frames [0, branch_frame) are shared unchanged causal history before the fork; branch compute covers [branch_frame, end_frame).",
                        "Per-group service time excludes H.264/AAC encode and concurrent TTS load.",
                        "Small probe cohort; visual and landmark evaluation belong to parent review.",
                    ],
                }
                _write_json(branch_dir / "run.json", branch_report)
                branch_frames_post[arm.branch_id] = post_rgb
                branch_reports[arm.branch_id] = branch_report

            # Numerical replay control & crossed speech-vs-noise divergence comparisons.
            cont_m = branch_frames_post["continue__matched"]
            replay_m = branch_frames_post["continue__matched_replay"]
            replay_rgb_diff = compute_frame_rgb_diffs(
                cont_m,
                replay_m,
                start_frame=branch_frame,
                branch_frame=branch_frame,
                cutoff_sample_48k=cutoff_s48,
            )
            cont_post = branch_reports["continue__matched"]["branch_point"]["post_run_state"]
            replay_post = branch_reports["continue__matched_replay"]["branch_point"][
                "post_run_state"
            ]
            identical_replay_check = {
                "evidence_status": evidence_mode,
                "reference_branch": "continue__matched",
                "replay_branch": "continue__matched_replay",
                "intervening_branches_executed": len(matrix) - 2,
                "rgb_bit_exact": replay_rgb_diff["overall"]["max_abs_rgb"] == 0,
                "max_abs_rgb_diff": replay_rgb_diff["overall"]["max_abs_rgb"],
                "mean_of_mean_abs_rgb_diff": replay_rgb_diff["overall"]["mean_of_mean_abs_rgb"],
                "final_latent_motion_frames_hash_equal": (
                    cont_post["final_latent_motion_frames_sha256"]
                    == replay_post["final_latent_motion_frames_sha256"]
                ),
                "final_generator_state_hash_equal": (
                    cont_post["final_generator_state_sha256"]
                    == replay_post["final_generator_state_sha256"]
                ),
                "rgb_diff": replay_rgb_diff,
            }

            pairwise_specs = [
                ("speech_stop_under_matched_noise", "continue__matched", "controlled_stop__matched"),
                (
                    "speech_different_suffix_under_matched_noise",
                    "continue__matched",
                    "different_suffix__matched",
                ),
                ("pure_noise_under_continue", "continue__matched", "continue__alt_noise"),
            ]
            if include_alt_speech_cross:
                pairwise_specs.extend(
                    [
                        (
                            "speech_stop_under_alt_noise",
                            "continue__alt_noise",
                            "controlled_stop__alt_noise",
                        ),
                        (
                            "speech_different_suffix_under_alt_noise",
                            "continue__alt_noise",
                            "different_suffix__alt_noise",
                        ),
                        (
                            "pure_noise_under_stop",
                            "controlled_stop__matched",
                            "controlled_stop__alt_noise",
                        ),
                        (
                            "pure_noise_under_different_suffix",
                            "different_suffix__matched",
                            "different_suffix__alt_noise",
                        ),
                    ]
                )

            pairwise_diffs = {
                name: compute_frame_rgb_diffs(
                    branch_frames_post[a_id],
                    branch_frames_post[b_id],
                    start_frame=branch_frame,
                    branch_frame=branch_frame,
                    cutoff_sample_48k=cutoff_s48,
                )
                for name, a_id, b_id in pairwise_specs
            }

            cutoff_summary = {
                "cutoff_offset_samples_48k": int(offset_s48),
                "cutoff_sample_48k": cutoff_s48,
                "cutoff_frame": cutoff_s48 // TICK,
                "cutoff_subframe_samples_48k": cutoff_s48 % TICK,
                "cutoff_time_s": cutoff_s48 / float(SAMPLE_RATE_48K),
                "identical_replay_check": identical_replay_check,
                "pairwise_post_branch_rgb_diffs": pairwise_diffs,
                "branches": {
                    arm.branch_id: {
                        "run_json": str(cutoff_dir / arm.branch_id / "run.json"),
                        "take_mp4": branch_reports[arm.branch_id]["clip"]["mp4_path"],
                        "events_jsonl": branch_reports[arm.branch_id]["validation"][
                            "events_jsonl_path"
                        ],
                        "post_branch_rgb_sha256": branch_reports[arm.branch_id]["output_hashes"][
                            "post_branch_rgb_sha256"
                        ],
                    }
                    for arm in matrix
                },
            }
            _write_json(cutoff_dir / "cutoff_summary.json", cutoff_summary)
            cutoff_reports.append(cutoff_summary)

        seed_results.append(
            {
                "base_seed": base_seed,
                "alt_noise_seed": alt_seed,
                "snapshot_provenance": str(seed_dir / "snapshot_provenance.json"),
                "cutoffs": cutoff_reports,
            }
        )

    trial_t1 = time.monotonic_ns()
    experiment = {
        "run": experiment_run_id,
        "mode": "counterfactual",
        "provenance": provenance,
        "plan": plan,
        "measured_summary": {
            "evidence_status": evidence_mode,
            "total_wall_s": (trial_t1 - trial_t0) / 1e9,
            "total_seeds": len(seed_results),
            "total_cutoffs_per_seed": len(cutoff_offset_samples),
        },
        "seeds": seed_results,
        "limitations": [
            "Raw RGB diffs are an offline pixel-space engineering cue, not pose-normalized facial landmark weights.",
            "Teacher runs full 33-frame groups with 8-second normalized wav2vec2 windows; pre-80ms divergence reflects offline teacher future leakage.",
            "Bounded small probe by default; widen seeds/cutoffs/post_groups explicitly before making distributional claims.",
            "Uses B master and approved fictional adult portrait only; private files and generated media stay under ignored local paths.",
        ],
    }
    _write_json(safe_out / "experiment.json", experiment)
    return experiment


def plan_shifted_boundary_trial(
    b_pcm_48k: np.ndarray,
    *,
    seeds: Sequence[int] = (DEFAULT_SEED,),
    offsets: Sequence[int] = DEFAULT_SHIFTED_OFFSETS,
    end_frame: int = DEFAULT_SHIFTED_END_FRAME,
    focus_range: tuple[int, int] = DEFAULT_SHIFTED_FOCUS_RANGE,
    size: int = DEFAULT_SIZE,
    max_total_chunks: int = DEFAULT_MAX_SHIFTED_CHUNKS,
) -> dict[str, Any]:
    """Validate parameters and build a CPU-only shifted-boundary plan honoring accumulated history."""
    base_48k = validate_pcm_48k(b_pcm_48k)
    if not seeds:
        raise ValueError("Provide at least one seed")
    if not offsets:
        raise ValueError("Provide at least one leading padding offset")
    if size not in (512, 640, 720):
        raise ValueError(f"Unsupported raster size {size}; choose 512, 640, or 720")

    seed_list = [int(s) for s in seeds]
    offset_list = [int(o) for o in offsets]
    if len(set(offset_list)) != len(offset_list):
        raise ValueError(f"Duplicate leading padding offsets are not allowed: {offset_list}")

    offset_plans = []
    chunks_per_seed = 0
    for pad in offset_list:
        p = build_shifted_audio(
            base_48k,
            lead_pad_frames=pad,
            end_frame=end_frame,
            focus_range=focus_range,
        )
        chunks_per_seed += p.num_groups
        offset_plans.append(
            {
                "lead_pad_frames": p.lead_pad_frames,
                "lead_pad_samples_48k": p.lead_pad_samples_48k,
                "lead_pad_samples_16k": p.lead_pad_samples_16k,
                "end_frame": p.end_frame,
                "shifted_target_end_frame": p.shifted_target_end_frame,
                "num_groups": p.num_groups,
                "generated_shifted_frames": p.generated_shifted_frames,
                "trimmed_leading_frames": p.trimmed_leading_frames,
                "trimmed_trailing_frames": p.trimmed_trailing_frames,
                "padded_mux_samples_48k": p.padded_mux_samples_48k,
                "shift_invariance": p.shift_invariance,
                "boundary_map": p.boundary_map,
            }
        )

    total_chunks = len(seed_list) * chunks_per_seed
    if total_chunks > max_total_chunks:
        raise ValueError(
            f"Planned shifted-boundary probe requires {total_chunks} GPU chunks, exceeding "
            f"max_total_chunks={max_total_chunks}. Reduce seeds/offsets/end_frame or pass "
            f"--max-total-chunks {total_chunks}."
        )

    return {
        "mode": "shifted_boundary",
        "voice": B_VOICE_NAME,
        "b_master_samples_48k": len(base_48k),
        "b_master_frames_25hz": math.ceil(len(base_48k) / TICK),
        "raster_size": size,
        "seeds": seed_list,
        "offsets": offset_list,
        "end_frame": end_frame,
        "focus_range": [focus_range[0], focus_range[1]],
        "honors_accumulated_history_from_frame_0": True,
        "total_planned_chunks": total_chunks,
        "max_total_chunks": max_total_chunks,
        "estimated": {
            "evidence_status": "estimated",
            "assumed_seconds_per_chunk_512": ESTIMATED_SECONDS_PER_512_CHUNK,
            "estimated_gpu_seconds_at_512": (
                round(total_chunks * ESTIMATED_SECONDS_PER_512_CHUNK, 2) if size == 512 else None
            ),
            "memory_budget_ceiling_mib": BUDGET,
        },
        "offset_plans": offset_plans,
    }


def analyze_shifted_temporal_steps(
    frames_rgb: np.ndarray,
    *,
    lead_pad_frames: int,
    focus_range: tuple[int, int],
) -> dict[str, Any]:
    """Measure raw RGB frame-to-frame step deltas at seams vs interior frames and around focus_range."""
    t_count = int(frames_rgb.shape[0])
    if t_count < 2:
        raise ValueError("Need at least 2 aligned frames to measure temporal steps")
    diffs = np.abs(frames_rgb[1:].astype(np.int16) - frames_rgb[:-1].astype(np.int16))
    step_mean = np.mean(diffs, axis=(1, 2, 3), dtype=np.float64)
    step_max = np.max(diffs, axis=(1, 2, 3))

    seam_steps: list[float] = []
    interior_steps: list[float] = []
    for orig_f in range(1, t_count):
        sf = orig_f + lead_pad_frames
        val = float(step_mean[orig_f - 1])
        if sf % FRESH == 0:
            seam_steps.append(val)
        else:
            interior_steps.append(val)

    f0, f1 = focus_range
    margin_start = max(1, f0 - 4)
    margin_end = min(t_count, f1 + 4)
    focus_transitions = []
    for orig_f in range(margin_start, margin_end):
        sf = orig_f + lead_pad_frames
        focus_transitions.append(
            {
                "transition": f"{orig_f - 1}->{orig_f}",
                "orig_frame": orig_f,
                "shifted_frame": sf,
                "in_group_index": sf % FRESH,
                "is_group_boundary": (sf % FRESH) == 0,
                "mean_abs_rgb_step": float(step_mean[orig_f - 1]),
                "max_abs_rgb_step": int(step_max[orig_f - 1]),
            }
        )

    # Also report transitions at the shifted seams nearest to focus_start.
    shifted_seam_transitions = []
    for orig_f in range(1, t_count):
        sf = orig_f + lead_pad_frames
        if sf % FRESH == 0:
            shifted_seam_transitions.append(
                {
                    "transition": f"{orig_f - 1}->{orig_f}",
                    "orig_frame": orig_f,
                    "shifted_frame": sf,
                    "shifted_group_index": sf // FRESH,
                    "mean_abs_rgb_step": float(step_mean[orig_f - 1]),
                    "max_abs_rgb_step": int(step_max[orig_f - 1]),
                }
            )

    mean_seam = float(np.mean(seam_steps, dtype=np.float64)) if seam_steps else None
    mean_interior = float(np.mean(interior_steps, dtype=np.float64)) if interior_steps else None
    ratio = (
        float(mean_seam / mean_interior)
        if (mean_seam is not None and mean_interior is not None and mean_interior > 0.0)
        else None
    )
    return {
        "evidence_status": "measured",
        "lead_pad_frames": lead_pad_frames,
        "seam_transition_count": len(seam_steps),
        "interior_transition_count": len(interior_steps),
        "mean_seam_step_rgb": mean_seam,
        "mean_interior_step_rgb": mean_interior,
        "seam_to_interior_step_ratio": ratio,
        "focus_margin_transitions": focus_transitions,
        "all_seam_transitions": shifted_seam_transitions,
    }


@torch.no_grad()
def run_shifted_boundary_trial(
    pipe: Any,
    b_pcm_48k: np.ndarray,
    *,
    portrait_path: Path,
    portrait_sha256: str = PORTRAIT_SHA256,
    b_master_path: Path,
    b_master_sha256: str = B_MASTER_SHA256,
    out_dir: Path,
    seeds: Sequence[int] = (DEFAULT_SEED,),
    offsets: Sequence[int] = DEFAULT_SHIFTED_OFFSETS,
    end_frame: int = DEFAULT_SHIFTED_END_FRAME,
    focus_range: tuple[int, int] = DEFAULT_SHIFTED_FOCUS_RANGE,
    size: int = DEFAULT_SIZE,
    max_total_chunks: int = DEFAULT_MAX_SHIFTED_CHUNKS,
    evidence_mode: EvidenceMode = "measured",
    encoder_fn: Callable[..., dict[str, Any]] = default_clip_encoder,
    mem_fn: Callable[[], int] | None = None,
) -> dict[str, Any]:
    """Run deterministic leading-padding shifted-boundary renders honoring full accumulated history."""
    safe_out = assert_safe_output_dir(out_dir)
    plan = plan_shifted_boundary_trial(
        b_pcm_48k,
        seeds=seeds,
        offsets=offsets,
        end_frame=end_frame,
        focus_range=focus_range,
        size=size,
        max_total_chunks=max_total_chunks,
    )
    safe_out.mkdir(parents=True, exist_ok=True)

    evidence_class = (
        "offline_25hz_shifted_boundary"
        if evidence_mode == "measured"
        else "synthetic_25hz_shifted_boundary_fixture"
    )
    provenance = _build_provenance(
        portrait_path=portrait_path,
        portrait_sha256=portrait_sha256,
        b_master_path=b_master_path,
        b_master_sha256=b_master_sha256,
        evidence_mode=evidence_mode,
        evidence_class=evidence_class,
        size=size,
        pipe=pipe,
    )

    base_48k = validate_pcm_48k(b_pcm_48k)
    summary_run_id = f"fork-shift-{time.time_ns()}"
    trial_t0 = time.monotonic_ns()
    seed_reports: list[dict[str, Any]] = []

    for seed in plan["seeds"]:
        aligned_by_offset: dict[int, np.ndarray] = {}
        offset_reports: dict[int, dict[str, Any]] = {}

        for pad in plan["offsets"]:
            shift_plan: ShiftedAudioPlan = build_shifted_audio(
                base_48k,
                lead_pad_frames=pad,
                end_frame=end_frame,
                focus_range=focus_range,
            )
            run_dir = safe_out / f"seed_{seed}_pad_{pad:02d}"
            run_dir.mkdir(parents=True, exist_ok=True)

            _reset_peak_mem(pipe)
            run_t0 = time.monotonic_ns()
            pipe.prepare_params(
                str(portrait_path),
                (size, size),
                WINDOW,
                OVERLAP,
                4,
                seed=seed,
                shift=5,
                color_correction_strength=1.0,
                use_face_crop=False,
            )
            _sync_device(pipe)
            prep_t1 = time.monotonic_ns()
            eval_modes, vae_clean, vae_details = check_pipeline_eval_and_caches(
                pipe, clear_vae_cache=True
            )

            # Sequentially execute ALL groups from shifted frame 0 to honor accumulated history.
            kept_blocks: list[np.ndarray] = []
            shifted_chunks: list[dict[str, Any]] = []
            trace_rows: list[dict[str, Any]] = []
            run_id = f"{summary_run_id}-s{seed}-p{pad}"
            session_id = f"flashhead-shifted-p{pad}"
            seq = 0

            for g in range(shift_plan.num_groups):
                win = build_group_window_16k(shift_plan.padded_audio_16k, g)
                t0 = time.monotonic_ns()
                output = pipe.generate(embed(pipe, win))
                raw_frames = decode_output_frames(output, n=FRESH, size=size)
                _sync_device(pipe)
                t1 = time.monotonic_ns()
                del output
                cur_mib = _sample_used_mib(pipe, mem_fn)
                if cur_mib is not None and cur_mib > BUDGET:
                    raise RuntimeError(
                        f"Exceeded total GPU memory budget in shifted pad={pad}: "
                        f"{cur_mib} > {BUDGET} MiB"
                    )

                shifted_first = g * FRESH
                shifted_end = shifted_first + FRESH
                # Exact intersection with kept shifted range [pad, pad + end_frame).
                keep_start = max(shifted_first, pad)
                keep_end = min(shifted_end, pad + end_frame)
                if keep_start < keep_end:
                    local_s = keep_start - shifted_first
                    local_e = keep_end - shifted_first
                    kept_slice = np.ascontiguousarray(raw_frames[local_s:local_e])
                    kept_blocks.append(kept_slice)
                    kept_orig_first: int | None = keep_start - pad
                    kept_orig_count = keep_end - keep_start
                else:
                    kept_orig_first = None
                    kept_orig_count = 0

                shifted_chunks.append(
                    {
                        "shifted_group_index": g,
                        "shifted_first": shifted_first,
                        "shifted_frames": FRESH,
                        "kept_orig_first": kept_orig_first,
                        "kept_orig_count": kept_orig_count,
                        "service_ns": t1 - t0,
                        "service_ms": (t1 - t0) / 1e6,
                        "completed_monotonic_ns": t1,
                        "used_mib": cur_mib,
                        "window_sha256": sha256_array(win),
                    }
                )

                if kept_orig_first is not None:
                    for local_offset in range(kept_orig_count):
                        sf = keep_start + local_offset
                        orig_f = sf - pad
                        trace_rows.append(
                            {
                                "run": run_id,
                                "session": session_id,
                                "turn": 0,
                                "epoch": 0,
                                "seq": seq,
                                "event": "frame_composed",
                                "clock_id": "host_monotonic",
                                "monotonic_ns": t1,
                                "frame_id": orig_f,
                                "source_sample_start": orig_f * TICK,
                                "source_sample_end": (orig_f + 1) * TICK,
                                "media_pts": orig_f * TICK,
                                "rate_hz": SAMPLE_RATE_48K,
                                "service_ns": (t1 - t0) if local_offset == 0 else None,
                                "outcome": "ok",
                                "synthetic_or_measured": evidence_mode,
                                "evidence_class": evidence_class,
                                "character_revision": CHARACTER_REVISION,
                                "basis_revision": BASIS_REVISION,
                                "details": {
                                    "offline": True,
                                    "lead_pad_frames": pad,
                                    "lead_pad_samples_48k": shift_plan.lead_pad_samples_48k,
                                    "shifted_frame_id": sf,
                                    "shifted_group_index": sf // FRESH,
                                    "in_group_index": sf % FRESH,
                                    "is_group_boundary": (sf % FRESH) == 0,
                                    "chunk_service_ns_attribution": "first_kept_frame_of_group",
                                    "trimmed_leading_frames": shift_plan.trimmed_leading_frames,
                                    "trimmed_trailing_frames": shift_plan.trimmed_trailing_frames,
                                    "focus_range": [focus_range[0], focus_range[1]],
                                    "voice": B_VOICE_NAME,
                                    "seed": seed,
                                },
                            }
                        )
                        seq += 1

            aligned_rgb = np.concatenate(kept_blocks, axis=0)
            if aligned_rgb.shape != (end_frame, size, size, 3):
                raise RuntimeError(
                    f"Trim/reindex produced shape {aligned_rgb.shape}, expected "
                    f"({end_frame}, {size}, {size}, 3)"
                )

            clip_meta = encoder_fn(
                run_dir / "take.mp4",
                run_dir / "audio.wav",
                aligned_rgb,
                shift_plan.mux_pcm_48k,
                size,
            )
            run_t1 = time.monotonic_ns()
            peak_alloc, peak_res, gpu_name = _peak_mem_mib(pipe)
            validation_meta = _write_and_validate_trace(run_dir / "trace.jsonl", trace_rows)
            temporal_steps = analyze_shifted_temporal_steps(
                aligned_rgb, lead_pad_frames=pad, focus_range=focus_range
            )

            report = {
                "run": run_id,
                "summary_run": summary_run_id,
                "provenance": provenance,
                "seed": seed,
                "shifted_schedule": {
                    "lead_pad_frames": shift_plan.lead_pad_frames,
                    "lead_pad_samples_48k": shift_plan.lead_pad_samples_48k,
                    "lead_pad_samples_16k": shift_plan.lead_pad_samples_16k,
                    "end_frame": shift_plan.end_frame,
                    "shifted_target_end_frame": shift_plan.shifted_target_end_frame,
                    "num_groups": shift_plan.num_groups,
                    "generated_shifted_frames": shift_plan.generated_shifted_frames,
                    "trimmed_leading_frames": shift_plan.trimmed_leading_frames,
                    "trimmed_trailing_frames": shift_plan.trimmed_trailing_frames,
                    "honored_accumulated_history_from_frame_0": True,
                    "padded_mux_samples_48k": shift_plan.padded_mux_samples_48k,
                    "shifted_pcm_48k_sha256": shift_plan.shifted_pcm_48k_sha256,
                    "mux_pcm_48k_sha256": shift_plan.mux_pcm_48k_sha256,
                    "shifted_audio_16k_sha256": shift_plan.shifted_audio_16k_sha256,
                    "shift_invariance": shift_plan.shift_invariance,
                    "boundary_map": shift_plan.boundary_map,
                },
                "state_checks": {
                    "eval_modes_verified": eval_modes,
                    "vae_cache_clean_before_run": vae_clean,
                    "vae_cache_details": vae_details,
                },
                "output_hashes": {
                    "aligned_rgb_sha256": sha256_array(aligned_rgb),
                    "focus_rgb_sha256": sha256_array(
                        aligned_rgb[focus_range[0] : focus_range[1]]
                    ),
                },
                "temporal_step_diagnostics": temporal_steps,
                "clip": clip_meta,
                "validation": validation_meta,
                "timing_and_memory": {
                    "estimated": {
                        "evidence_status": "estimated",
                        "memory_budget_ceiling_mib": BUDGET,
                    },
                    "measured": {
                        "evidence_status": evidence_mode,
                        "chunk_boundary": "audio features through CPU RGB, excluding encode",
                        "gpu": gpu_name,
                        "prepare_ms": (prep_t1 - run_t0) / 1e6,
                        "peak_allocated_mib": peak_alloc,
                        "peak_reserved_mib": peak_res,
                        "render_and_mux_s": (run_t1 - run_t0) / 1e9,
                        "shifted_chunks": shifted_chunks,
                    },
                },
                "limitations": [
                    "Prepending leading silence shifts group boundaries and shifts which audio falls in each sequential RNG draw from the same initial seed.",
                    "Raw RGB step deltas cannot separate iris smear from genuine lid closure; run head-local eye analysis and visual review on the aligned 25 Hz clips.",
                ],
            }
            _write_json(run_dir / "run.json", report)
            aligned_by_offset[pad] = aligned_rgb
            offset_reports[pad] = report

        comparisons: dict[str, Any] = {}
        ref_pad = 0 if 0 in aligned_by_offset else plan["offsets"][0]
        ref_frames = aligned_by_offset[ref_pad]
        f0, f1 = focus_range
        m0, m1 = max(0, f0 - 4), min(end_frame, f1 + 4)

        for pad in plan["offsets"]:
            if pad == ref_pad:
                continue
            cur = aligned_by_offset[pad]
            comparisons[f"pad_{pad:02d}_vs_pad_{ref_pad:02d}"] = {
                "overall": compute_frame_rgb_diffs(ref_frames, cur, start_frame=0)["overall"],
                "focus_window": compute_frame_rgb_diffs(
                    ref_frames[f0:f1], cur[f0:f1], start_frame=f0
                ),
                "focus_margin": compute_frame_rgb_diffs(
                    ref_frames[m0:m1], cur[m0:m1], start_frame=m0
                ),
            }

        seed_reports.append(
            {
                "seed": seed,
                "reference_offset": ref_pad,
                "offsets": {
                    str(pad): {
                        "run_json": str(safe_out / f"seed_{seed}_pad_{pad:02d}" / "run.json"),
                        "take_mp4": offset_reports[pad]["clip"]["mp4_path"],
                        "events_jsonl": offset_reports[pad]["validation"]["events_jsonl_path"],
                        "mux_audio_wav_sha256": offset_reports[pad]["clip"]["audio_wav_sha256"],
                        "aligned_rgb_sha256": offset_reports[pad]["output_hashes"][
                            "aligned_rgb_sha256"
                        ],
                        "temporal_step_diagnostics": offset_reports[pad][
                            "temporal_step_diagnostics"
                        ],
                    }
                    for pad in plan["offsets"]
                },
                "aligned_comparisons_vs_reference": comparisons,
            }
        )

    trial_t1 = time.monotonic_ns()
    summary = {
        "run": summary_run_id,
        "mode": "shifted_boundary",
        "provenance": provenance,
        "plan": plan,
        "measured_summary": {
            "evidence_status": evidence_mode,
            "total_wall_s": (trial_t1 - trial_t0) / 1e9,
        },
        "seeds": seed_reports,
        "limitations": [
            "Aligned 25 Hz clips share exact original B master audio and frame indexing [0, end_frame).",
            "Distinguishing chunk-seam iris smear from genuine blinks around B seed 77 frames 252-253 requires head-local eye metrics and visual review by parent.",
        ],
    }
    _write_json(safe_out / "shifted_summary.json", summary)
    return summary
