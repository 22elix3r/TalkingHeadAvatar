"""Controlled local 16 GB GPU co-load benchmark: LivePortrait + WholeShotCompositor (720p30) + dots STTS.

Compares:
  1. ``isolated_video`` — verified LivePortrait + WholeShotCompositor + FFmpeg H.264 encode (720p30)
  2. ``isolated_tts``   — pinned dots native incremental TTS (paired synthetic technical prompt)
  3. ``coload``         — both active simultaneously with verified overlapping workloads

Run real GPU measurement serialized under ``flock v3/.gpu.lock`` from the repository root::

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 flock v3/.gpu.lock \\
      v3/.local/r2/.venv/bin/python -m v3.bench.coload \\
      --out-dir v3/artifacts/coload/run_01

Run offline CPU fixture verification (labeled synthetic, zero GPU / downloads)::

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.bench.coload \\
      --fixture --frames 24 --repeats 1 --out-dir v3/artifacts/coload/fixture_smoke
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

from v3 import REPO_ROOT
from v3.bench.ceiling import build_45s_performance_timeline
from v3.bench.coload_encoder import StreamingH264Encoder
from v3.bench.coload_metrics import (
    ResourceSampler,
    compare_isolated_vs_coload,
    compute_workload_overlap,
    simulate_audio_playout_continuity,
    summarize_tts_utterances,
    summarize_video_frames,
    write_json_strict,
)
from v3.eval.probe_trace import export_events
from v3.eval.schema import read_jsonl, validate_trace_events
from v3.portrait.contracts import (
    CalibrationPack,
    ControlState,
    EVIDENCE_FIXTURE_ANALYTIC,
    MOVING_REGION_SIZE,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    SAMPLE_RATE_HZ,
    TraceEvent as PortraitTraceEvent,
    VIDEO_FPS,
    frame_sample_interval,
    kinematic_limits_from_manifest,
    load_manifest,
    pose_bounds_from_manifest,
    run_preflight,
    sha256_file,
)
from v3.speech.contracts import JsonlTraceWriter, PRESENTATION_SAMPLE_RATE, TimelineClock
from v3.speech.dots import (
    DOTS_DEFAULT_LOCAL_MODEL,
    DOTS_DEFAULT_LOCAL_SOURCE,
    DOTS_LICENSE,
    DotsBackendProtocol,
    DotsFixtureBackend,
    DotsIncrementalUtterance,
    DotsNativeBackend,
    verify_dots_artifact_dir,
    verify_runtime_source,
)
from v3.speech.probe import (
    ARTICULATION_TEXT,
    COLD_WARM_TEXT,
    DELAYED_TEXT_DELTAS,
    WITHHOLD_PROBE_TEXT,
)

DEFAULT_MANIFEST_PATH = Path("v3/character/manifest.json")
DEFAULT_PROMPT_AUDIO_PATH = Path("v3/.local/r2/probe_ref/dots_uncond_synthetic_ref.wav")
DEFAULT_PROMPT_TEXT = COLD_WARM_TEXT
DEFAULT_PROMPT_PROVENANCE = "synthetic_technical_probe_not_approved_character_voice"


@dataclass(frozen=True)
class TtsTurnSpec:
    turn_id: str
    text: str
    feed_mode: str  # "complete_tokens" | "paced_utf8"
    description: str
    deltas: tuple[tuple[str, float], ...] = ()


DEFAULT_TTS_SCRIPT: tuple[TtsTurnSpec, ...] = (
    TtsTurnSpec(
        turn_id="turn_01_warm_ref_complete",
        text=COLD_WARM_TEXT,
        feed_mode="complete_tokens",
        description="Complete-token incremental feed matching R2 review_pair warm baseline",
    ),
    TtsTurnSpec(
        turn_id="turn_02_stargazing_long_complete",
        text=WITHHOLD_PROBE_TEXT,
        feed_mode="complete_tokens",
        description="Longer complete-token incremental feed for sustained GPU co-load overlap",
    ),
    TtsTurnSpec(
        turn_id="turn_03_delayed_utf8_numbers",
        text="".join(d for d, _ in DELAYED_TEXT_DELTAS),
        feed_mode="paced_utf8",
        description="Paced incremental UTF-8 text deltas with prices, times, and abbreviations",
        deltas=DELAYED_TEXT_DELTAS,
    ),
    TtsTurnSpec(
        turn_id="turn_04_articulation_s14_complete",
        text=ARTICULATION_TEXT,
        feed_mode="complete_tokens",
        description="Articulation showcase complete-token incremental feed (S14)",
    ),
)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    write_json_strict(path, payload)


def _wait_for_json_file(
    path: Path,
    *,
    timeout_s: float,
    watch_procs: Sequence[tuple[str, subprocess.Popen[Any]]] = (),
    poll_s: float = 0.02,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        for name, proc in watch_procs:
            rc = proc.poll()
            if rc is not None:
                raise RuntimeError(f"Worker {name!r} exited unexpectedly with code {rc} before {path.name}")
        time.sleep(poll_s)
    raise TimeoutError(f"Timed out after {timeout_s:.1f}s waiting for {path}")


def _collect_environment_metadata(repo_root: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "git_head": None,
        "ffmpeg_version": None,
        "gpu_name": None,
        "gpu_driver": None,
        "gpu_total_mib": None,
        "torch_version": None,
        "torch_cuda_version": None,
    }
    try:
        meta["git_head"] = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            timeout=3.0,
        ).strip()
    except Exception:
        pass
    try:
        ff_out = subprocess.check_output(["ffmpeg", "-hide_banner", "-version"], text=True, timeout=3.0)
        meta["ffmpeg_version"] = ff_out.splitlines()[0].strip() if ff_out else None
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3.0,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 3:
                meta["gpu_name"] = parts[0]
                meta["gpu_driver"] = parts[1]
                meta["gpu_total_mib"] = float(parts[2])
    except Exception:
        pass
    try:
        import torch

        meta["torch_version"] = str(torch.__version__)
        meta["torch_cuda_version"] = str(torch.version.cuda)
    except Exception:
        pass
    return meta


def _extract_tts_trace_details(
    trace_path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], list[tuple[int, int]]]:
    """Read raw R2 trace.jsonl to extract per-turn chunk arrivals and active compute spans."""
    rows = read_jsonl(trace_path)
    arrivals_by_turn: dict[str, list[dict[str, Any]]] = {}
    compute_spans: list[tuple[int, int]] = []
    finish_start_by_turn: dict[str, int] = {}

    for row in rows:
        if row.get("record_type") != "event":
            continue
        ev = row.get("event")
        turn = str(row.get("turn") or "")
        mono = int(row["monotonic_ns"])
        svc = row.get("service_ns")
        detail = row.get("detail") or {}

        if ev == "utterance_start" and svc is not None and int(svc) > 0:
            compute_spans.append((max(0, mono - int(svc)), mono))
        elif ev == "push_text_token" and detail.get("expects_decode") and svc is not None and int(svc) > 0:
            compute_spans.append((max(0, mono - int(svc)), mono))
        elif ev == "finish_text_start":
            finish_start_by_turn[turn] = mono
        elif ev == "eof":
            f0 = finish_start_by_turn.get(turn)
            if f0 is not None and mono > f0:
                compute_spans.append((f0, mono))
            elif svc is not None and int(svc) > 0:
                compute_spans.append((max(0, mono - int(svc)), mono))
        elif ev == "audio_span":
            arrivals_by_turn.setdefault(turn, []).append(
                {
                    "monotonic_ns": mono,
                    "first_sample": int(row["first_sample"]),
                    "end_sample": int(row["end_sample"]),
                    "valid_samples": int(row["valid_samples"]),
                    "kind": row.get("kind"),
                    "cumulative_valid_samples": int(detail.get("cumulative_valid_samples", 0)),
                    "cumulative_useful_samples": int(detail.get("cumulative_useful_samples", 0)),
                }
            )
    return arrivals_by_turn, compute_spans


# ---------------------------------------------------------------------------
# Worker 0: Calibration-only subprocess (keeps coordinator strictly CUDA-free)
# ---------------------------------------------------------------------------


def _run_calibrate_worker(args: argparse.Namespace) -> int:
    import torch
    from v3.portrait.calibrate import (
        AnalyticFixtureObserver,
        DenseFlowRegionObserver,
        calibrate_portrait,
    )
    from v3.portrait.liveportrait_model import load_liveportrait_human_bundle
    from v3.portrait.render import (
        AnalyticFixtureRenderer,
        LivePortraitRenderer,
        build_synthetic_fixture_pack,
        load_vetted_character_pack,
    )

    repo_root = Path(args.repo_root).resolve()
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = repo_root / manifest_path
    manifest = load_manifest(manifest_path)
    pose_bounds = pose_bounds_from_manifest(manifest)

    t0 = time.perf_counter()
    if args.fixture:
        src_pack = build_synthetic_fixture_pack(evidence_class=EVIDENCE_FIXTURE_ANALYTIC)
        renderer: LivePortraitRenderer | AnalyticFixtureRenderer = AnalyticFixtureRenderer(pose_bounds=pose_bounds)
        observer: Any = AnalyticFixtureObserver(renderer)
        max_norm = 1.5
        directed_basis = None
    else:
        pf = run_preflight(manifest, repo_root, verify_weight_hashes=True)
        if not pf.ok_for_qualifying_run:
            print(pf.format_failure(), file=sys.stderr)
            return 2
        use_dev = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
        if use_dev.startswith("cuda"):
            os.environ.setdefault(
                "TORCHINDUCTOR_CACHE_DIR",
                str((repo_root / "v3/.local/r1/inductor_cache").resolve()),
            )
        src_pack = load_vetted_character_pack(manifest, repo_root)
        bundle = load_liveportrait_human_bundle(manifest, repo_root, device=use_dev)
        renderer = LivePortraitRenderer(
            bundle,
            pose_bounds=pose_bounds,
            use_fp16=use_dev.startswith("cuda"),
            compile_models=False,  # Calibration runs 130+ probes; eager matches calibrate.py
            evidence_class=src_pack.evidence_class,
        )
        observer = DenseFlowRegionObserver(src_pack.roi_anchors)
        max_norm = 0.085
        directed_basis = manifest.get("directed_basis")

    renderer.prepare_source(src_pack.source_crop_512, src_pack.character_revision)
    cal = calibrate_portrait(
        renderer,
        src_pack,
        observer=observer,
        pose_bounds=pose_bounds,
        probe_eps=0.025,
        lambda_leak=8.0,
        lambda_reg=1e-2,
        max_latent_norm=max_norm,
        directed_basis=directed_basis,
    )
    out_path = Path(args.calibration)
    cal.save(out_path)
    elapsed_s = round(time.perf_counter() - t0, 3)
    print(
        json.dumps(
            {
                "calibration_path": str(out_path),
                "character_revision": cal.character_revision,
                "basis_revision": cal.basis_revision,
                "evidence_class": cal.evidence_class,
                "elapsed_s": elapsed_s,
            }
        )
    )
    return 0


# ---------------------------------------------------------------------------
# Worker 1: Portrait + WholeShotCompositor + StreamingH264Encoder
# ---------------------------------------------------------------------------


def _run_portrait_worker(args: argparse.Namespace) -> int:
    import torch
    from v3.portrait.compose import WholeShotCompositor
    from v3.portrait.liveportrait_model import load_liveportrait_human_bundle
    from v3.portrait.render import (
        AnalyticFixtureRenderer,
        LivePortraitRenderer,
        build_synthetic_fixture_pack,
        load_vetted_character_pack,
    )

    repo_root = Path(args.repo_root).resolve()
    cond_dir = Path(args.cond_dir).resolve()
    ipc_dir = cond_dir / "ipc"
    ipc_dir.mkdir(parents=True, exist_ok=True)
    video_dir = cond_dir / "video"
    video_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = repo_root / manifest_path
    manifest = load_manifest(manifest_path)
    pose_bounds = pose_bounds_from_manifest(manifest)
    kin_limits = kinematic_limits_from_manifest(manifest)

    t_load0 = time.perf_counter()
    if args.fixture:
        use_dev = "cpu"
        src_pack = build_synthetic_fixture_pack(evidence_class=EVIDENCE_FIXTURE_ANALYTIC)
        renderer: LivePortraitRenderer | AnalyticFixtureRenderer = AnalyticFixtureRenderer(pose_bounds=pose_bounds)
        use_real_weights = False
    else:
        pf = run_preflight(manifest, repo_root, verify_weight_hashes=True)
        if not pf.ok_for_qualifying_run:
            print(pf.format_failure(), file=sys.stderr)
            return 2
        use_dev = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
        if use_dev.startswith("cuda"):
            os.environ.setdefault(
                "TORCHINDUCTOR_CACHE_DIR",
                str((repo_root / "v3/.local/r1/inductor_cache").resolve()),
            )
            torch.cuda.reset_peak_memory_stats()
        src_pack = load_vetted_character_pack(manifest, repo_root)
        bundle = load_liveportrait_human_bundle(manifest, repo_root, device=use_dev)
        renderer = LivePortraitRenderer(
            bundle,
            pose_bounds=pose_bounds,
            use_fp16=use_dev.startswith("cuda"),
            compile_models=(not args.no_portrait_compile and use_dev.startswith("cuda")),
            evidence_class=src_pack.evidence_class,
        )
        use_real_weights = True

    cache = renderer.prepare_source(src_pack.source_crop_512, src_pack.character_revision)
    cal = CalibrationPack.load(Path(args.calibration))
    cal.verify_revision(expected_character_revision=src_pack.character_revision)

    disclosure_label = str(manifest["disclosure"]["label"])
    comp_device = use_dev if use_real_weights else "cpu"
    compositor = WholeShotCompositor(
        src_pack,
        fps=VIDEO_FPS,
        oral_atlas=None,
        enable_oral_interior=False,
        disclosure_label=disclosure_label,
        device=comp_device,
    )
    load_elapsed_ms = (time.perf_counter() - t_load0) * 1000.0

    # Build the verified 45 s directed timeline once; sample active speaking/turning segment.
    base_timeline = build_45s_performance_timeline(
        character_revision=cal.character_revision,
        basis_revision=cal.basis_revision,
        pose_bounds=pose_bounds,
        kinematic_limits=kin_limits,
        control_bounds=cal.bounds_map(),
    )
    start_idx = max(0, int(args.start_frame)) % len(base_timeline)
    # Use continuous active segment [start_idx .. 900) if possible before wrapping smoothly.
    seg_end = min(len(base_timeline), max(start_idx + 1, 900))
    active_segment = base_timeline[start_idx:seg_end]
    if not active_segment:
        active_segment = base_timeline

    encoder_warmup_frames = max(0, int(args.encoder_warmup_frames))
    encoder = StreamingH264Encoder(
        width=OUTPUT_WIDTH,
        height=OUTPUT_HEIGHT,
        fps=VIDEO_FPS,
        prefer_nvenc=(not args.no_nvenc and use_real_weights),
        warmup_frames=encoder_warmup_frames,
    )
    encoder.start()

    # Warmup GPU renderer, compositor, and FFmpeg/NVENC BEFORE signaling READY.
    t_warm0 = time.perf_counter()
    compositor.reset_dynamics()
    warm_state = active_segment[0]
    for w_idx in range(max(5, encoder_warmup_frames)):
        reg_w = renderer.render_state(
            warm_state,
            cal,
            use_stitching=True,
            return_cpu_rgb=not compositor.use_cuda,
        )
        frame_w, _ = compositor.compose(
            reg_w.rgb_512,
            warm_state,
            stamp_disclosure=True,
            evidence_class=renderer.evidence_class,
            face_gpu_512=reg_w.rgb_512_gpu,
        )
        if w_idx < encoder_warmup_frames:
            encoder.enqueue_frame(frame_w.tobytes(), frame_id=w_idx - encoder_warmup_frames)
    if encoder_warmup_frames >= 3:
        # Confirm at least 1 encoded warmup frame has exited stdout so NVENC init is complete.
        encoder.wait_for_completed(1, timeout_s=15.0)
    if use_real_weights and use_dev.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    warmup_elapsed_ms = (time.perf_counter() - t_warm0) * 1000.0

    # Signal READY with PIDs so coordinator tracks both portrait worker and FFmpeg in NVML/RSS.
    ready_payload = {
        "worker": "portrait",
        "pid": os.getpid(),
        "ffmpeg_pid": encoder.pid,
        "encoder_name": encoder.encoder_name,
        "encoder_args": encoder.encoder_args,
        "device": use_dev,
        "compiled_active": bool(getattr(renderer, "compiled_active", False)),
        "compositor_cuda": bool(compositor.use_cuda),
        "evidence_class": renderer.evidence_class,
        "character_revision": cal.character_revision,
        "basis_revision": cal.basis_revision,
        "extract_feature_calls": cache.extract_feature_calls,
        "load_elapsed_ms": round(load_elapsed_ms, 3),
        "warmup_elapsed_ms": round(warmup_elapsed_ms, 3),
        "ready_monotonic_ns": time.monotonic_ns(),
    }
    _atomic_write_json(ipc_dir / "ready_portrait.json", ready_payload)

    go_msg = _wait_for_json_file(ipc_dir / "go.json", timeout_s=float(args.worker_timeout_s))
    t_go_ns = int(go_msg["t_go_ns"])
    stop_flag = ipc_dir / "stop_video.flag"
    wait_for_stop_flag = bool(args.wait_for_stop_flag)
    min_frames = max(1, int(args.min_frames))
    max_frames = max(min_frames, int(args.max_frames))
    pacing = str(args.pacing)

    # Sleep until shared t_go_ns start boundary
    now_ns = time.monotonic_ns()
    if t_go_ns > now_ns:
        time.sleep((t_go_ns - now_ns) / 1e9)

    compositor.reset_dynamics()
    stream_origin_ns = time.monotonic_ns()
    period_num_ns = 1_000_000_000
    raw_frames: list[dict[str, Any]] = []
    pose_violations = 0

    frame_id = 0
    while frame_id < max_frames:
        if frame_id >= min_frames and (not wait_for_stop_flag or stop_flag.is_file()):
            break

        src_st = active_segment[frame_id % len(active_segment)]
        st = ControlState(
            yaw_deg=src_st.yaw_deg,
            pitch_deg=src_st.pitch_deg,
            roll_deg=src_st.roll_deg,
            controls=src_st.controls,
            breath_phase_rad=src_st.breath_phase_rad,
            breath_amplitude=src_st.breath_amplitude,
            character_revision=cal.character_revision,
            basis_revision=cal.basis_revision,
            epoch=1,
            turn=1,
            frame_id=frame_id,
            label=src_st.label,
        )
        if not pose_bounds.contains(st.yaw_deg, st.pitch_deg, st.roll_deg):
            pose_violations += 1

        scheduled_release_ns = stream_origin_ns + (frame_id * period_num_ns) // VIDEO_FPS
        if pacing == "paced":
            now_ns = time.monotonic_ns()
            wait_ns = scheduled_release_ns - now_ns
            if wait_ns > 500_000:
                time.sleep((wait_ns - 200_000) / 1e9)
            while True:
                now_ns = time.monotonic_ns()
                if now_ns >= scheduled_release_ns:
                    break
                if scheduled_release_ns - now_ns > 150_000:
                    time.sleep(0.0001)

        frame_start_ns = time.monotonic_ns()
        start_lag_ns = max(0, frame_start_ns - scheduled_release_ns)

        reg = renderer.render_state(
            st,
            cal,
            use_stitching=True,
            return_cpu_rgb=not compositor.use_cuda,
        )
        frame_720p, diag = compositor.compose(
            reg.rgb_512,
            st,
            stamp_disclosure=True,
            evidence_class=renderer.evidence_class,
            face_gpu_512=reg.rgb_512_gpu,
        )
        pipe_rec = encoder.enqueue_frame(frame_720p.tobytes(), frame_id=frame_id)

        raw_frames.append(
            {
                "frame_id": frame_id,
                "label": st.label,
                "scheduled_release_ns": scheduled_release_ns,
                "frame_start_ns": frame_start_ns,
                "start_lag_ns": start_lag_ns,
                "render_ns": int(reg.render_ns),
                "compose_ns": int(diag.compose_ns),
                "pipe_write_start_ns": int(pipe_rec.pipe_write_start_ns),
                "pipe_enqueued_ns": int(pipe_rec.pipe_enqueued_ns),
                "pipe_write_ns": int(pipe_rec.pipe_write_ns),
                "service_to_pipe_ns": int(pipe_rec.pipe_enqueued_ns - frame_start_ns),
                "schedule_to_pipe_ns": int(pipe_rec.pipe_enqueued_ns - scheduled_release_ns),
                "in_flight_at_enqueue": int(pipe_rec.in_flight_at_enqueue),
                "surface_idx": int(reg.surface_idx),
                "yaw_deg": round(st.yaw_deg, 3),
                "pitch_deg": round(st.pitch_deg, 3),
                "roll_deg": round(st.roll_deg, 3),
                "seam_l1_linear": round(diag.boundary_seam_l1_linear, 5),
                "bg_restore_l1_u8": round(diag.background_restoration_l1_u8, 5),
                "encode_done_ns": None,
                "encode_tail_after_pipe_ns": None,
                "end_to_end_to_encode_ns": None,
                "schedule_to_encode_ns": None,
                "encoded_bytes": None,
                "is_idr": None,
                "pts_ms": None,
            }
        )
        frame_id += 1

    # Close stdin pipe and drain all remaining completed H.264 frames from FFmpeg stdout.
    receipts = encoder.finish(timeout_s=60.0)
    receipt_by_id = {r.frame_id: r for r in receipts}

    for rec in raw_frames:
        r = receipt_by_id.get(int(rec["frame_id"]))
        if r is not None:
            rec["encode_done_ns"] = int(r.encode_done_ns)
            rec["encode_tail_after_pipe_ns"] = int(r.encode_done_ns - int(rec["pipe_enqueued_ns"]))
            rec["end_to_end_to_encode_ns"] = int(r.encode_done_ns - int(rec["frame_start_ns"]))
            rec["schedule_to_encode_ns"] = int(r.encode_done_ns - int(rec["scheduled_release_ns"]))
            rec["encoded_bytes"] = int(r.encoded_bytes)
            rec["is_idr"] = bool(r.is_idr)
            rec["pts_ms"] = int(r.pts_ms)

    # Preserve raw per-frame timing JSONL (pipe enqueue AND completed encoder output separately).
    frames_jsonl = cond_dir / "video_frames.jsonl"
    with frames_jsonl.open("w", encoding="utf-8") as fp:
        for rec in raw_frames:
            fp.write(json.dumps(rec, sort_keys=True) + "\n")

    # Emit canonical R1 portrait trace.jsonl and export validated R0 events.jsonl.
    trace_path = video_dir / "trace.jsonl"
    run_id = str(args.run_id)
    session_id = f"{run_id}-video"
    prev_mono = 0
    with trace_path.open("w", encoding="utf-8") as tf:
        for seq, rec in enumerate(raw_frames):
            fid = int(rec["frame_id"])
            s0, s1 = frame_sample_interval(fid)
            raw_mono = int(rec["encode_done_ns"] if rec["encode_done_ns"] is not None else rec["pipe_enqueued_ns"])
            mono = max(prev_mono, raw_mono)
            prev_mono = mono
            svc_ns = int(
                rec["end_to_end_to_encode_ns"]
                if rec["end_to_end_to_encode_ns"] is not None
                else rec["service_to_pipe_ns"]
            )
            ev = PortraitTraceEvent(
                run=run_id,
                session=session_id,
                turn=1,
                epoch=1,
                seq=seq,
                event="frame_composed",
                clock_id="host-monotonic",
                monotonic_ns=mono,
                capture_sample=s0,
                source_sample_start=s0,
                source_sample_end=s1,
                rate_hz=SAMPLE_RATE_HZ,
                media_pts=s0,
                frame_id=fid,
                queue_age_ns=int(rec["start_lag_ns"]),
                service_ns=max(0, svc_ns),
                uncertainty_ns=0,
                outcome="ok",
                synthetic_or_measured="measured" if use_real_weights else "synthetic",
                evidence_class=renderer.evidence_class,
                character_revision=cal.character_revision,
                basis_revision=cal.basis_revision,
                details={
                    "label": rec["label"],
                    "render_ns": rec["render_ns"],
                    "compose_ns": rec["compose_ns"],
                    "pipe_write_ns": rec["pipe_write_ns"],
                    "service_to_pipe_ns": rec["service_to_pipe_ns"],
                    "encode_tail_after_pipe_ns": rec["encode_tail_after_pipe_ns"],
                    "end_to_end_to_encode_ns": rec["end_to_end_to_encode_ns"],
                    "schedule_to_encode_ns": rec["schedule_to_encode_ns"],
                    "in_flight_at_enqueue": rec["in_flight_at_enqueue"],
                    "encoded_bytes": rec["encoded_bytes"],
                    "is_idr": rec["is_idr"],
                    "surface_idx": rec["surface_idx"],
                    "yaw_deg": rec["yaw_deg"],
                    "pitch_deg": rec["pitch_deg"],
                    "roll_deg": rec["roll_deg"],
                    "seam_l1_linear": rec["seam_l1_linear"],
                },
            )
            tf.write(ev.to_json_line() + "\n")

    events_path = export_events(trace_path)
    summary = summarize_video_frames(raw_frames, fps=VIDEO_FPS, stream_start_ns=stream_origin_ns)
    result_payload = {
        "worker": "portrait",
        "pid": os.getpid(),
        "ffmpeg_pid": encoder.pid,
        "encoder_name": encoder.encoder_name,
        "encoder_args": encoder.encoder_args,
        "encoder_sequence_headers": encoder.sequence_header_count,
        "encoder_warmup_frames": encoder_warmup_frames,
        "pacing": pacing,
        "device": use_dev,
        "compiled_active": bool(getattr(renderer, "compiled_active", False)),
        "compositor_cuda": bool(compositor.use_cuda),
        "evidence_class": renderer.evidence_class,
        "character_revision": cal.character_revision,
        "basis_revision": cal.basis_revision,
        "extract_feature_calls": cache.extract_feature_calls,
        "pose_bound_violations": pose_violations,
        "load_elapsed_ms": round(load_elapsed_ms, 3),
        "warmup_elapsed_ms": round(warmup_elapsed_ms, 3),
        "stream_origin_ns": stream_origin_ns,
        "stream_end_ns": int(raw_frames[-1]["encode_done_ns"] or raw_frames[-1]["pipe_enqueued_ns"]) if raw_frames else stream_origin_ns,
        "torch_cuda_memory_mib": renderer.memory_stats_mib(),
        "video_frames_jsonl": str(frames_jsonl),
        "trace_jsonl": str(trace_path),
        "events_jsonl": str(events_path),
        "summary": summary,
    }
    _atomic_write_json(cond_dir / "video_result.json", result_payload)
    return 0


# ---------------------------------------------------------------------------
# Worker 2: dots native incremental TTS (or offline fixture)
# ---------------------------------------------------------------------------


def _run_tts_worker(args: argparse.Namespace) -> int:
    cond_dir = Path(args.cond_dir).resolve()
    ipc_dir = cond_dir / "ipc"
    ipc_dir.mkdir(parents=True, exist_ok=True)
    tts_dir = cond_dir / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)

    prompt_audio_path: str | None = None
    prompt_text: str | None = None
    prompt_audio_sha256: str | None = None

    t_load0 = time.perf_counter()
    if args.fixture:
        backend: DotsBackendProtocol = DotsFixtureBackend(
            sample_rate=PRESENTATION_SAMPLE_RATE,
            step_sleep_s=float(args.fixture_tts_step_sleep_s),
        )
        prompt_provenance = "synthetic_fixture_no_prompt"
    else:
        p_audio = Path(args.prompt_audio)
        if not p_audio.is_absolute():
            p_audio = Path(args.repo_root).resolve() / p_audio
        if not p_audio.is_file():
            print(f"Missing paired synthetic voice prompt audio: {p_audio}", file=sys.stderr)
            return 2
        if not str(args.prompt_text or "").strip():
            print("Missing exact transcript (--prompt-text) for paired synthetic prompt.", file=sys.stderr)
            return 2
        prompt_audio_path = str(p_audio.resolve())
        prompt_text = str(args.prompt_text)
        prompt_audio_sha256 = sha256_file(p_audio)
        prompt_provenance = str(args.prompt_provenance)

        model_dir = Path(args.dots_model_dir)
        if not model_dir.is_absolute():
            model_dir = Path(args.repo_root).resolve() / model_dir
        src_dir = Path(args.dots_src_dir)
        if not src_dir.is_absolute():
            src_dir = Path(args.repo_root).resolve() / src_dir

        backend = DotsNativeBackend(
            model_dir,
            dots_src_dir=src_dir,
            precision=str(args.tts_precision),
            optimize=bool(args.tts_optimize),
            seed=int(args.seed),
        )
    load_elapsed_ms = (time.perf_counter() - t_load0) * 1000.0

    # Run 1 cold warmup utterance BEFORE signaling READY so measured trials reflect warm steady-state.
    t_warm0 = time.perf_counter()
    warm_clock = TimelineClock(clock_id="host-monotonic", sample_rate=PRESENTATION_SAMPLE_RATE)
    warm_tokens = [int(t) for t in backend.tokenizer.encode(COLD_WARM_TEXT, add_special_tokens=False)]
    utt_warm = DotsIncrementalUtterance(
        backend,
        warm_clock,
        run_id=f"{args.run_id}-warmup",
        session_id=f"{args.run_id}-tts-warmup",
        turn_id="warmup_cold",
        cold_or_warm="cold",
        prompt_audio_path=prompt_audio_path,
        prompt_text=prompt_text,
    )
    for tid in warm_tokens:
        utt_warm.push_text_token(tid)
    utt_warm.finish_text()
    warmup_summary = utt_warm.summary().to_dict()
    warmup_elapsed_ms = (time.perf_counter() - t_warm0) * 1000.0

    ready_payload = {
        "worker": "tts",
        "pid": os.getpid(),
        "backend_name": backend.backend_name,
        "trace_kind": backend.trace_kind,
        "model_repo": backend.model_repo,
        "model_revision": backend.model_revision,
        "code_revision": backend.code_revision,
        "prompt_audio_sha256": prompt_audio_sha256,
        "prompt_provenance": prompt_provenance,
        "load_elapsed_ms": round(load_elapsed_ms, 3),
        "warmup_elapsed_ms": round(warmup_elapsed_ms, 3),
        "ready_monotonic_ns": time.monotonic_ns(),
    }
    _atomic_write_json(ipc_dir / "ready_tts.json", ready_payload)

    go_msg = _wait_for_json_file(ipc_dir / "go.json", timeout_s=float(args.worker_timeout_s))
    t_go_ns = int(go_msg["t_go_ns"])
    start_delay_ns = int(round(float(args.tts_start_delay_ms) * 1e6))
    target_start_ns = t_go_ns + start_delay_ns
    now_ns = time.monotonic_ns()
    if target_start_ns > now_ns:
        time.sleep((target_start_ns - now_ns) / 1e9)

    run_id = str(args.run_id)
    session_id = f"{run_id}-tts"
    clock = TimelineClock(clock_id="host-monotonic", sample_rate=PRESENTATION_SAMPLE_RATE)
    trace_path = tts_dir / "trace.jsonl"
    conditioning_mode = (
        "tts_interleave_pair"
        if (prompt_audio_path and prompt_text)
        else ("ref_audio_only" if prompt_audio_path else "unconditional_no_prompt")
    )
    header_metadata = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "trace_kind": backend.trace_kind,
        "backend_name": backend.backend_name,
        "model_repo": backend.model_repo,
        "model_revision": backend.model_revision,
        "code_revision": backend.code_revision,
        "license": DOTS_LICENSE,
        "source_sample_rate_hz": backend.sample_rate,
        "target_sample_rate_hz": clock.sample_rate,
        "conditioning_mode": conditioning_mode,
        "prompt_provenance": prompt_provenance,
        "prompt_audio_sha256": prompt_audio_sha256,
        "has_prompt_audio": prompt_audio_path is not None,
        "has_prompt_text": bool(prompt_text),
        "seed": int(args.seed),
        "units": {
            "time": "ms (summary) / ns (trace)",
            "audio_timeline": "48000 Hz integer half-open samples [first_sample, end_sample)",
            "memory": "MiB",
        },
    }

    script_count = max(1, min(len(DEFAULT_TTS_SCRIPT), int(args.tts_utterances)))
    script = DEFAULT_TTS_SCRIPT[:script_count]
    delayed_scale = float(args.delayed_scale)
    inter_turn_pause_s = max(0.0, float(args.inter_turn_pause_ms) / 1000.0)

    utterance_records: list[dict[str, Any]] = []
    stream_start_ns = time.monotonic_ns()
    with JsonlTraceWriter(trace_path, metadata=header_metadata) as trace:
        for idx, spec in enumerate(script):
            if idx > 0:
                clock.advance_silence(4800, session=session_id, turn=f"gap_{idx}")
                if inter_turn_pause_s > 0:
                    time.sleep(inter_turn_pause_s)

            u_start_ns = time.monotonic_ns()
            utt = DotsIncrementalUtterance(
                backend,
                clock,
                run_id=run_id,
                session_id=session_id,
                turn_id=spec.turn_id,
                cold_or_warm="warm",
                prompt_audio_path=prompt_audio_path,
                prompt_text=prompt_text,
                trace_writer=trace,
            )
            if spec.feed_mode == "paced_utf8" and spec.deltas:
                for delta, sleep_s in spec.deltas:
                    if sleep_s > 0 and delayed_scale > 0:
                        time.sleep(sleep_s * delayed_scale)
                    utt.push_text_delta(delta)
            else:
                toks = [int(t) for t in backend.tokenizer.encode(spec.text, add_special_tokens=False)]
                for tid in toks:
                    utt.push_text_token(tid)
            utt.finish_text()
            u_end_ns = time.monotonic_ns()

            u_sum = utt.summary().to_dict()
            u_sum["start_monotonic_ns"] = u_start_ns
            u_sum["end_monotonic_ns"] = u_end_ns
            u_sum["feed_mode"] = spec.feed_mode
            u_sum["description"] = spec.description
            u_sum["text_char_len"] = len(spec.text)
            utterance_records.append(u_sum)
    stream_end_ns = time.monotonic_ns()

    events_path = export_events(trace_path)
    arrivals_by_turn, compute_spans = _extract_tts_trace_details(trace_path)

    for u_rec in utterance_records:
        arrivals = arrivals_by_turn.get(str(u_rec["turn"]), [])
        u_rec["chunk_arrival_count"] = len(arrivals)
        u_rec["playout_continuity"] = {
            "80ms": simulate_audio_playout_continuity(arrivals, startup_lead_ms=80.0),
            "160ms": simulate_audio_playout_continuity(arrivals, startup_lead_ms=160.0),
            "320ms": simulate_audio_playout_continuity(arrivals, startup_lead_ms=320.0),
        }

    # Compute peak torch CUDA allocator numbers across all measured utterances
    torch_max_alloc = max(
        (
            float(u["resources_peak"]["gpu_torch_max_allocated_mib"])
            for u in utterance_records
            if u.get("resources_peak", {}).get("gpu_torch_max_allocated_mib") is not None
        ),
        default=None,
    )
    torch_max_res = max(
        (
            float(u["resources_peak"]["gpu_torch_max_reserved_mib"])
            for u in utterance_records
            if u.get("resources_peak", {}).get("gpu_torch_max_reserved_mib") is not None
        ),
        default=None,
    )
    nvml_proc_max = max(
        (
            float(u["resources_peak"]["gpu_nvml_process_mib"])
            for u in utterance_records
            if u.get("resources_peak", {}).get("gpu_nvml_process_mib") is not None
        ),
        default=None,
    )

    utterances_path = cond_dir / "tts_utterances.json"
    _atomic_write_json(
        utterances_path,
        {
            "run_id": run_id,
            "utterances": utterance_records,
            "compute_spans_ns": [[a, b] for a, b in compute_spans],
        },
    )

    summary = summarize_tts_utterances(utterance_records)
    result_payload = {
        "worker": "tts",
        "pid": os.getpid(),
        "backend_name": backend.backend_name,
        "trace_kind": backend.trace_kind,
        "model_repo": backend.model_repo,
        "model_revision": backend.model_revision,
        "code_revision": backend.code_revision,
        "conditioning_mode": conditioning_mode,
        "prompt_provenance": prompt_provenance,
        "prompt_audio_sha256": prompt_audio_sha256,
        "precision": str(args.tts_precision),
        "optimize": bool(args.tts_optimize),
        "load_elapsed_ms": round(load_elapsed_ms, 3),
        "warmup_elapsed_ms": round(warmup_elapsed_ms, 3),
        "warmup_cold_summary": {
            "session_start_ms": warmup_summary["session_start_ms"],
            "first_pcm_ms": warmup_summary["horizons_ms"]["first_pcm_ms"],
            "first_useful_speech_ms": warmup_summary["horizons_ms"]["first_useful_speech_ms"],
            "useful_160ms_ms": warmup_summary["horizons_ms"]["useful_pcm_160ms_arrival_ms"],
            "elapsed_ms": warmup_summary["elapsed_ms"],
        },
        "stream_start_ns": stream_start_ns,
        "stream_end_ns": stream_end_ns,
        "torch_cuda_memory_mib": {
            "max_allocated_mib": torch_max_alloc,
            "max_reserved_mib": torch_max_res,
            "nvml_process_peak_mib": nvml_proc_max,
        },
        "final_resources": backend.sample_resources(),
        "tts_utterances_json": str(utterances_path),
        "trace_jsonl": str(trace_path),
        "events_jsonl": str(events_path),
        "summary": summary,
    }
    _atomic_write_json(cond_dir / "tts_result.json", result_payload)
    return 0


# ---------------------------------------------------------------------------
# Coordinator: runs alternating isolated & co-load conditions cleanly
# ---------------------------------------------------------------------------


def _terminate_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=3.0)
        except Exception:
            pass


def _validate_exported_events(
    events_path: Path,
    *,
    expected_character_revision: str | None = None,
    expected_basis_revision: str | None = None,
) -> dict[str, Any]:
    rows = read_jsonl(events_path)
    res = validate_trace_events(
        rows,
        expected_character_revision=expected_character_revision,
        expected_basis_revision=expected_basis_revision,
    )
    return {
        "path": str(events_path),
        "ok": res.ok,
        "event_count": res.event_count,
        "issue_count": len(res.issues),
        "first_issues": [i.to_dict() for i in res.issues[:3]],
    }


def _run_condition(
    *,
    condition_name: str,
    pass_idx: int,
    order_idx: int,
    cond_dir: Path,
    calibration_path: Path,
    args: argparse.Namespace,
    repo_root: Path,
) -> dict[str, Any]:
    cond_dir.mkdir(parents=True, exist_ok=True)
    ipc_dir = cond_dir / "ipc"
    ipc_dir.mkdir(parents=True, exist_ok=True)

    run_video = condition_name in ("isolated_video", "coload")
    run_tts = condition_name in ("isolated_tts", "coload")
    cond_run_id = f"{args.run_id}-p{pass_idx}-{condition_name}"

    sampler = ResourceSampler(
        output_jsonl=cond_dir / "device_trace.jsonl",
        interval_ms=int(args.sample_interval_ms),
        cpu_only=bool(args.fixture),
    )
    sampler.start()

    portrait_proc: subprocess.Popen[str] | None = None
    tts_proc: subprocess.Popen[str] | None = None
    portrait_log_path = cond_dir / "portrait_worker.log"
    tts_log_path = cond_dir / "tts_worker.log"
    portrait_log_fp = None
    tts_log_fp = None

    try:
        base_cmd = [sys.executable, "-m", "v3.bench.coload"]
        if run_video:
            portrait_log_fp = portrait_log_path.open("w", encoding="utf-8")
            p_cmd = [
                *base_cmd,
                "--worker",
                "portrait",
                "--repo-root",
                str(repo_root),
                "--manifest",
                str(args.manifest),
                "--calibration",
                str(calibration_path),
                "--cond-dir",
                str(cond_dir),
                "--run-id",
                cond_run_id,
                "--device",
                str(args.device),
                "--min-frames",
                str(args.frames),
                "--max-frames",
                str(max(int(args.frames), int(args.coload_max_frames)) if condition_name == "coload" else int(args.frames)),
                "--start-frame",
                str(args.start_frame),
                "--pacing",
                str(args.pacing),
                "--encoder-warmup-frames",
                str(args.encoder_warmup_frames),
                "--worker-timeout-s",
                str(args.worker_timeout_s),
            ]
            if args.fixture:
                p_cmd.append("--fixture")
            if args.no_nvenc:
                p_cmd.append("--no-nvenc")
            if args.no_portrait_compile:
                p_cmd.append("--no-portrait-compile")
            if condition_name == "coload":
                p_cmd.append("--wait-for-stop-flag")
            portrait_proc = subprocess.Popen(
                p_cmd,
                cwd=str(repo_root),
                stdout=portrait_log_fp,
                stderr=subprocess.STDOUT,
                text=True,
            )
            sampler.track_pid("portrait_worker", portrait_proc.pid)

        if run_tts:
            tts_log_fp = tts_log_path.open("w", encoding="utf-8")
            t_cmd = [
                *base_cmd,
                "--worker",
                "tts",
                "--repo-root",
                str(repo_root),
                "--cond-dir",
                str(cond_dir),
                "--run-id",
                cond_run_id,
                "--dots-model-dir",
                str(args.dots_model_dir),
                "--dots-src-dir",
                str(args.dots_src_dir),
                "--prompt-audio",
                str(args.prompt_audio),
                "--prompt-text",
                str(args.prompt_text),
                "--prompt-provenance",
                str(args.prompt_provenance),
                "--tts-precision",
                str(args.tts_precision),
                "--tts-utterances",
                str(args.tts_utterances),
                "--delayed-scale",
                str(args.delayed_scale),
                "--inter-turn-pause-ms",
                str(args.inter_turn_pause_ms),
                "--tts-start-delay-ms",
                str(args.coload_tts_delay_ms if condition_name == "coload" else 0.0),
                "--seed",
                str(args.seed),
                "--fixture-tts-step-sleep-s",
                str(args.fixture_tts_step_sleep_s),
                "--worker-timeout-s",
                str(args.worker_timeout_s),
            ]
            if args.fixture:
                t_cmd.append("--fixture")
            if args.tts_optimize:
                t_cmd.append("--tts-optimize")
            tts_proc = subprocess.Popen(
                t_cmd,
                cwd=str(repo_root),
                stdout=tts_log_fp,
                stderr=subprocess.STDOUT,
                text=True,
            )
            sampler.track_pid("tts_worker", tts_proc.pid)

        watch: list[tuple[str, subprocess.Popen[Any]]] = []
        if portrait_proc is not None:
            watch.append(("portrait", portrait_proc))
        if tts_proc is not None:
            watch.append(("tts", tts_proc))

        # Wait for all participating workers to finish model load + warmup BEFORE starting measurement.
        ready_info: dict[str, Any] = {}
        if run_video:
            rp = _wait_for_json_file(
                ipc_dir / "ready_portrait.json",
                timeout_s=float(args.worker_timeout_s),
                watch_procs=watch,
            )
            ready_info["portrait"] = rp
            sampler.track_pid("ffmpeg_encoder", rp.get("ffmpeg_pid"))
        if run_tts:
            rt = _wait_for_json_file(
                ipc_dir / "ready_tts.json",
                timeout_s=float(args.worker_timeout_s),
                watch_procs=watch,
            )
            ready_info["tts"] = rt

        # Coordinated simultaneous start on host CLOCK_MONOTONIC.
        t_go_ns = time.monotonic_ns() + 100_000_000
        _atomic_write_json(ipc_dir / "go.json", {"t_go_ns": t_go_ns, "condition": condition_name})

        # Wait for completion; in coload, signal portrait stop flag once TTS finishes so every TTS
        # utterance is 100% covered by active video and portrait still hits >= min_frames.
        if condition_name == "coload":
            assert tts_proc is not None and portrait_proc is not None
            rc_tts = tts_proc.wait(timeout=float(args.worker_timeout_s))
            if rc_tts != 0:
                raise RuntimeError(
                    f"TTS worker failed in {condition_name} (rc={rc_tts}); see {tts_log_path}"
                )
            # Small post-TTS tail (150 ms) so final overlapping frame cleanly completes before stop flag.
            time.sleep(0.15 if not args.fixture else 0.02)
            _atomic_write_json(ipc_dir / "stop_video.flag", {"stop_monotonic_ns": time.monotonic_ns()})
            rc_p = portrait_proc.wait(timeout=float(args.worker_timeout_s))
            if rc_p != 0:
                raise RuntimeError(
                    f"Portrait worker failed in {condition_name} (rc={rc_p}); see {portrait_log_path}"
                )
        else:
            if portrait_proc is not None:
                rc_p = portrait_proc.wait(timeout=float(args.worker_timeout_s))
                if rc_p != 0:
                    raise RuntimeError(
                        f"Portrait worker failed in {condition_name} (rc={rc_p}); see {portrait_log_path}"
                    )
            if tts_proc is not None:
                rc_t = tts_proc.wait(timeout=float(args.worker_timeout_s))
                if rc_t != 0:
                    raise RuntimeError(
                        f"TTS worker failed in {condition_name} (rc={rc_t}); see {tts_log_path}"
                    )
    except BaseException:
        _terminate_proc(portrait_proc)
        _terminate_proc(tts_proc)
        sampler.stop_and_summarize()
        raise
    finally:
        if portrait_log_fp is not None:
            portrait_log_fp.close()
        if tts_log_fp is not None:
            tts_log_fp.close()

    video_result = json.loads((cond_dir / "video_result.json").read_text(encoding="utf-8")) if run_video else None
    tts_result = json.loads((cond_dir / "tts_result.json").read_text(encoding="utf-8")) if run_tts else None

    # Determine active window bounds on host CLOCK_MONOTONIC for resource window stats.
    win_starts: list[int] = []
    win_ends: list[int] = []
    if video_result is not None:
        win_starts.append(int(video_result["stream_origin_ns"]))
        win_ends.append(int(video_result["stream_end_ns"]))
    if tts_result is not None:
        win_starts.append(int(tts_result["stream_start_ns"]))
        win_ends.append(int(tts_result["stream_end_ns"]))
    active_window = (min(win_starts), max(win_ends)) if (win_starts and win_ends) else None
    resource_summary = sampler.stop_and_summarize(active_window_ns=active_window)

    # Validate exported canonical R0 events.jsonl files.
    validations: dict[str, Any] = {}
    if video_result is not None:
        validations["video_events"] = _validate_exported_events(
            Path(video_result["events_jsonl"]),
            expected_character_revision=video_result["character_revision"],
            expected_basis_revision=video_result["basis_revision"],
        )
    if tts_result is not None:
        validations["tts_events"] = _validate_exported_events(Path(tts_result["events_jsonl"]))

    overlap_report: dict[str, Any] | None = None
    if condition_name == "coload":
        assert video_result is not None and tts_result is not None
        v_frames = read_jsonl(Path(video_result["video_frames_jsonl"]))
        t_data = json.loads(Path(tts_result["tts_utterances_json"]).read_text(encoding="utf-8"))
        t_utts = t_data["utterances"]
        t_spans = [(int(a), int(b)) for a, b in t_data.get("compute_spans_ns", [])]
        overlap_report = compute_workload_overlap(
            video_frames=v_frames,
            tts_utterances=t_utts,
            tts_compute_spans=t_spans,
            fps=VIDEO_FPS,
        )

    cond_report = {
        "condition": condition_name,
        "pass_index": pass_idx,
        "order_index": order_idx,
        "run_id": cond_run_id,
        "dir": str(cond_dir),
        "device_trace_jsonl": str(cond_dir / "device_trace.jsonl"),
        "resources": resource_summary,
        "video": video_result,
        "tts": tts_result,
        "overlap": overlap_report,
        "event_validations": validations,
    }
    _atomic_write_json(cond_dir / "condition_summary.json", cond_report)
    return cond_report


def run_coload_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Orchestrate alternating isolated_video, isolated_tts, and coload conditions."""
    repo_root = Path(args.repo_root).resolve()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = repo_root / manifest_path
    manifest = load_manifest(manifest_path)

    # Upfront fail-closed verification BEFORE spending GPU time.
    prompt_audio_sha256: str | None = None
    if not args.fixture:
        pf = run_preflight(manifest, repo_root, verify_weight_hashes=True)
        if not pf.ok_for_qualifying_run:
            raise RuntimeError(pf.format_failure())
        p_audio = Path(args.prompt_audio)
        if not p_audio.is_absolute():
            p_audio = repo_root / p_audio
        if not p_audio.is_file():
            raise RuntimeError(f"Missing paired synthetic voice prompt WAV: {p_audio}")
        if not str(args.prompt_text or "").strip():
            raise RuntimeError("Missing exact transcript (--prompt-text) for paired synthetic prompt.")
        prompt_audio_sha256 = sha256_file(p_audio)

        m_dir = Path(args.dots_model_dir)
        if not m_dir.is_absolute():
            m_dir = repo_root / m_dir
        s_dir = Path(args.dots_src_dir)
        if not s_dir.is_absolute():
            s_dir = repo_root / s_dir
        v_rep = verify_dots_artifact_dir(m_dir, verify_hashes=True, validate_tensors_with_torch=False)
        if not v_rep.ok:
            raise RuntimeError(f"Dots artifact verification failed: {json.dumps(v_rep.to_dict(), sort_keys=True)}")
        verify_runtime_source(s_dir)

    # Prepare or verify calibration pack ONCE via isolated subprocess so coordinator stays CUDA-free.
    if args.calibration:
        cal_path = Path(args.calibration)
        if not cal_path.is_absolute():
            cal_path = repo_root / cal_path
        cal = CalibrationPack.load(cal_path)
        expected_char_rev = "synthetic-fixture-r1-v1" if args.fixture else str(manifest["character_revision"])
        cal.verify_revision(expected_character_revision=expected_char_rev)
        cal_meta = {
            "source": "supplied_verified",
            "path": str(cal_path.resolve()),
            "character_revision": cal.character_revision,
            "basis_revision": cal.basis_revision,
            "evidence_class": cal.evidence_class,
        }
    else:
        cal_path = out_dir / "calibration.json"
        cal_cmd = [
            sys.executable,
            "-m",
            "v3.bench.coload",
            "--worker",
            "calibrate",
            "--repo-root",
            str(repo_root),
            "--manifest",
            str(manifest_path),
            "--calibration",
            str(cal_path),
            "--device",
            str(args.device),
        ]
        if args.fixture:
            cal_cmd.append("--fixture")
        cal_proc = subprocess.run(cal_cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
        if cal_proc.returncode != 0:
            raise RuntimeError(
                f"Calibration worker failed (rc={cal_proc.returncode}): {cal_proc.stderr or cal_proc.stdout}"
            )
        cal_info = json.loads(cal_proc.stdout.strip().splitlines()[-1])
        cal_meta = {"source": "generated_for_run", **cal_info}

    # Build alternating trial schedule per docs/v3/TRIALS.md §7 ("alternating test order between repetitions").
    repeats = max(1, int(args.repeats))
    schedule: list[tuple[int, str]] = []
    for p in range(1, repeats + 1):
        order = (
            ("isolated_video", "isolated_tts", "coload")
            if (p % 2 == 1)
            else ("coload", "isolated_tts", "isolated_video")
        )
        for cond in order:
            schedule.append((p, cond))

    conditions_ran: list[dict[str, Any]] = []
    by_pass: dict[int, dict[str, dict[str, Any]]] = {}
    cooldown_s = max(0.0, float(args.cooldown_s))

    for order_idx, (pass_idx, cond_name) in enumerate(schedule):
        if order_idx > 0 and cooldown_s > 0:
            time.sleep(cooldown_s)
        cond_dir = out_dir / f"pass{pass_idx}_{order_idx:02d}_{cond_name}"
        cond_rep = _run_condition(
            condition_name=cond_name,
            pass_idx=pass_idx,
            order_idx=order_idx,
            cond_dir=cond_dir,
            calibration_path=cal_path,
            args=args,
            repo_root=repo_root,
        )
        conditions_ran.append(cond_rep)
        by_pass.setdefault(pass_idx, {})[cond_name] = cond_rep

    # Per-pass comparisons
    per_pass_comparisons: dict[str, Any] = {}
    for pass_idx, cmap in sorted(by_pass.items()):
        if {"isolated_video", "isolated_tts", "coload"}.issubset(cmap.keys()):
            iv = cmap["isolated_video"]
            it = cmap["isolated_tts"]
            co = cmap["coload"]
            per_pass_comparisons[f"pass_{pass_idx}"] = compare_isolated_vs_coload(
                isolated_video=iv["video"]["summary"],
                isolated_tts=it["tts"]["summary"],
                coload_video_all=co["video"]["summary"],
                coload_video_overlapping=co["overlap"]["video_summary_tts_overlapping_frames"],
                coload_tts=co["tts"]["summary"],
                isolated_video_mem=iv["resources"],
                isolated_tts_mem=it["resources"],
                coload_mem=co["resources"],
            )

    # Pooled comparison across all passes (re-index frames cleanly per pass so gap calc stays intra-pass!)
    pooled_iso_video_frames: list[dict[str, Any]] = []
    pooled_co_video_all_frames: list[dict[str, Any]] = []
    pooled_co_video_ov_frames: list[dict[str, Any]] = []
    pooled_iso_tts_utts: list[dict[str, Any]] = []
    pooled_co_tts_utts: list[dict[str, Any]] = []
    iso_v_peaks: list[float] = []
    iso_t_peaks: list[float] = []
    co_peaks: list[float] = []
    co_swap_max: list[float] = []

    for c in conditions_ran:
        cname = c["condition"]
        p_idx = int(c["pass_index"])
        if cname == "isolated_video" and c["video"] is not None:
            for row in read_jsonl(Path(c["video"]["video_frames_jsonl"])):
                pooled_iso_video_frames.append({**row, "frame_id": p_idx * 100_000 + int(row["frame_id"])})
            if c["resources"].get("vram_peak_mib") is not None:
                iso_v_peaks.append(float(c["resources"]["vram_peak_mib"]))
        elif cname == "isolated_tts" and c["tts"] is not None:
            utts = json.loads(Path(c["tts"]["tts_utterances_json"]).read_text(encoding="utf-8"))["utterances"]
            pooled_iso_tts_utts.extend(utts)
            if c["resources"].get("vram_peak_mib") is not None:
                iso_t_peaks.append(float(c["resources"]["vram_peak_mib"]))
        elif cname == "coload" and c["video"] is not None and c["tts"] is not None:
            v_rows = read_jsonl(Path(c["video"]["video_frames_jsonl"]))
            t_data = json.loads(Path(c["tts"]["tts_utterances_json"]).read_text(encoding="utf-8"))
            t_utts = t_data["utterances"]
            utt_spans = [
                (int(u["start_monotonic_ns"]), int(u["end_monotonic_ns"]))
                for u in t_utts
                if u.get("start_monotonic_ns") is not None and u.get("end_monotonic_ns") is not None
            ]
            from v3.bench.coload_metrics import interval_overlaps_any, merge_intervals

            merged_utts = merge_intervals(utt_spans)
            for row in v_rows:
                r2 = {**row, "frame_id": p_idx * 100_000 + int(row["frame_id"])}
                pooled_co_video_all_frames.append(r2)
                if row.get("encode_done_ns") is not None and interval_overlaps_any(
                    (int(row["frame_start_ns"]), int(row["encode_done_ns"])), merged_utts
                ):
                    pooled_co_video_ov_frames.append(r2)
            pooled_co_tts_utts.extend(t_utts)
            if c["resources"].get("vram_peak_mib") is not None:
                co_peaks.append(float(c["resources"]["vram_peak_mib"]))
            if c["resources"].get("swap_used_max_mib") is not None:
                co_swap_max.append(float(c["resources"]["swap_used_max_mib"]))

    # Note: because each pass shifts frame_id by pass_idx * 100_000, summarize_video_frames
    # already computes inter-frame gaps strictly across contiguous intra-pass frame_id pairs!
    def _pooled_video_summary(rows: Sequence[Mapping[str, Any]], cond_key: str) -> dict[str, Any]:
        base = summarize_video_frames(rows, fps=VIDEO_FPS)
        if cond_key in ("isolated_video", "coload") and rows:
            # Also compute intra-pass output_cadence_drift cleanly so pass offset doesn't skew drift!
            from v3.bench.coload_metrics import distribution_stats

            period_ns = 1_000_000_000.0 / float(VIDEO_FPS)
            drifts: list[int] = []
            by_p: dict[int, list[Mapping[str, Any]]] = {}
            for r in rows:
                if r.get("encode_done_ns") is not None:
                    by_p.setdefault(int(r["frame_id"]) // 100_000, []).append(r)
            for p_rows in by_p.values():
                p_ord = sorted(p_rows, key=lambda x: int(x["frame_id"]))
                f0 = int(p_ord[0]["frame_id"])
                t0 = int(p_ord[0]["encode_done_ns"])
                for r in p_ord:
                    drifts.append(int(r["encode_done_ns"]) - (t0 + int(round((int(r["frame_id"]) - f0) * period_ns))))
            base["timing_ms"]["output_cadence_drift"] = distribution_stats(drifts, scale=1e-6)
        return base

    pooled_iso_video_sum = _pooled_video_summary(pooled_iso_video_frames, "isolated_video")
    pooled_co_video_all_sum = _pooled_video_summary(pooled_co_video_all_frames, "coload")
    pooled_co_video_ov_sum = _pooled_video_summary(pooled_co_video_ov_frames, "coload")
    pooled_iso_tts_sum = summarize_tts_utterances(pooled_iso_tts_utts)
    pooled_co_tts_sum = summarize_tts_utterances(pooled_co_tts_utts)
    pooled_comparison = compare_isolated_vs_coload(
        isolated_video=pooled_iso_video_sum,
        isolated_tts=pooled_iso_tts_sum,
        coload_video_all=pooled_co_video_all_sum,
        coload_video_overlapping=pooled_co_video_ov_sum,
        coload_tts=pooled_co_tts_sum,
        isolated_video_mem={"vram_peak_mib": max(iso_v_peaks) if iso_v_peaks else None},
        isolated_tts_mem={"vram_peak_mib": max(iso_t_peaks) if iso_t_peaks else None},
        coload_mem={
            "vram_peak_mib": max(co_peaks) if co_peaks else None,
            "swap_used_max_mib": max(co_swap_max) if co_swap_max else None,
        },
    )

    all_events_valid = all(
        v.get("ok") is True
        for c in conditions_ran
        for v in c.get("event_validations", {}).values()
    )
    all_coload_overlapped = all(
        bool(c.get("overlap", {}).get("has_actual_overlap"))
        for c in conditions_ran
        if c["condition"] == "coload"
    )

    missing_evidence: list[str] = [
        "human_review_of_r1_rotation_motion_clip_still_pending",
        "approved_fictional_character_voice_prompt_and_transcript_missing_synthetic_technical_prompt_used",
        "no_live_audio_to_face_motion_driver_r3_portrait_driven_by_scripted_r1_timeline",
        "no_shared_av_session_clock_or_presentation_sync_measurement",
        "no_cpu_llm_streaming_asr_or_endpointing_contention_in_this_two_workload_benchmark",
        "no_livekit_sfu_opus_transport_or_chromium_browser_playback_or_physical_camera_mic_skew",
        "two_separate_python_gpu_processes_rather_than_future_r4_unified_single_gpu_owner",
        "small_turn_cohort_cannot_certify_1000_turn_p95_or_10000_turn_p99_acceptance_cards",
    ]
    if args.fixture:
        missing_evidence.insert(0, "synthetic_cpu_fixture_run_no_real_gpu_liveportrait_nvenc_or_dots_measured")

    open_gates: list[str] = [
        "r1_human_motion_ceiling_review",
        "r2_human_voice_audition_and_challenger_comparison",
        "r3_live_pcm_to_mouth_closure_f1",
        "r4_unified_gpu_owner_livekit_browser_30min_loopback_and_hard_interrupt",
        "r5_duplex_conversation_and_overlap_ablation",
        "r6_ten_minute_show_calls_and_eight_hour_stability",
    ]

    top_summary: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": "v3_gpu_coload_initial",
        "run_id": str(args.run_id),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "trace_kind": "synthetic" if args.fixture else "measured",
        "evidence_class": EVIDENCE_FIXTURE_ANALYTIC if args.fixture else "measured_gpu_coload_two_process",
        "qualifying_coload_pass": False,  # Partial 2-workload GPU test; never certifies full R4/R6 call gate!
        "environment": _collect_environment_metadata(repo_root),
        "configuration": {
            "execution_architecture": "separate_python_worker_processes_plus_ffmpeg_subprocess",
            "fixture_mode": bool(args.fixture),
            "manifest": str(manifest_path),
            "calibration": cal_meta,
            "shot": {
                "output_resolution": [OUTPUT_WIDTH, OUTPUT_HEIGHT],
                "moving_region_resolution": [MOVING_REGION_SIZE, MOVING_REGION_SIZE],
                "fps": VIDEO_FPS,
                "pacing": str(args.pacing),
                "min_frames": int(args.frames),
                "coload_max_frames": int(args.coload_max_frames),
                "start_frame": int(args.start_frame),
                "encoder_warmup_frames": int(args.encoder_warmup_frames),
                "portrait_compile": not bool(args.no_portrait_compile),
            },
            "tts": {
                "model_dir": str(args.dots_model_dir),
                "source_dir": str(args.dots_src_dir),
                "precision": str(args.tts_precision),
                "optimize": bool(args.tts_optimize),
                "prompt_audio": None if args.fixture else str(args.prompt_audio),
                "prompt_audio_sha256": prompt_audio_sha256,
                "prompt_provenance": "synthetic_fixture_no_prompt" if args.fixture else str(args.prompt_provenance),
                "utterance_count": int(args.tts_utterances),
                "utterance_specs": [asdict(s) for s in DEFAULT_TTS_SCRIPT[: int(args.tts_utterances)]],
                "delayed_scale": float(args.delayed_scale),
                "inter_turn_pause_ms": float(args.inter_turn_pause_ms),
                "coload_tts_delay_ms": float(args.coload_tts_delay_ms),
                "seed": int(args.seed),
            },
            "repeats": repeats,
            "schedule": [{"pass": p, "condition": c} for p, c in schedule],
            "sample_interval_ms": int(args.sample_interval_ms),
        },
        "checks": {
            "all_canonical_events_validated": all_events_valid,
            "all_coload_passes_had_actual_overlap": all_coload_overlapped,
            "all_video_frames_completed_at_encoder": all(
                c["video"]["summary"]["dropped_or_missing_frames"] == 0
                for c in conditions_ran
                if c["video"] is not None
            ),
            "all_tts_timelines_contiguous": all(
                c["tts"]["summary"]["all_timelines_contiguous"]
                for c in conditions_ran
                if c["tts"] is not None
            ),
        },
        "pooled": {
            "isolated_video": pooled_iso_video_sum,
            "isolated_tts": pooled_iso_tts_sum,
            "coload_video_all_frames": pooled_co_video_all_sum,
            "coload_video_tts_overlapping_frames": pooled_co_video_ov_sum,
            "coload_tts": pooled_co_tts_sum,
            "comparison": pooled_comparison,
        },
        "per_pass_comparisons": per_pass_comparisons,
        "conditions": conditions_ran,
        "missing_evidence": missing_evidence,
        "open_gates": open_gates,
    }

    summary_path = out_dir / "summary.json"
    _atomic_write_json(summary_path, top_summary)
    return top_summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Controlled local 16 GB GPU co-load benchmark (LivePortrait + WholeShotCompositor 720p30 + dots STTS)."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--calibration", type=Path, default=None, help="Optional verified calibration.json to reuse.")
    parser.add_argument("--out-dir", type=Path, default=Path("v3/artifacts/coload/latest"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fixture", action="store_true", help="Offline CPU synthetic fixture run (NOT measured GPU evidence).")
    parser.add_argument("--frames", type=int, default=450, help="Target video frames per video condition (450 = 15s at 30fps).")
    parser.add_argument("--coload-max-frames", type=int, default=1200, help="Safety frame cap during coload while TTS runs.")
    parser.add_argument("--start-frame", type=int, default=360, help="Start frame inside directed 45s timeline (360 = t=12s speech onset).")
    parser.add_argument("--pacing", choices=("paced", "unpaced"), default="paced")
    parser.add_argument("--encoder-warmup-frames", type=int, default=5)
    parser.add_argument("--no-nvenc", action="store_true")
    parser.add_argument("--no-portrait-compile", action="store_true")
    parser.add_argument("--dots-model-dir", type=Path, default=DOTS_DEFAULT_LOCAL_MODEL)
    parser.add_argument("--dots-src-dir", type=Path, default=DOTS_DEFAULT_LOCAL_SOURCE)
    parser.add_argument("--prompt-audio", type=Path, default=DEFAULT_PROMPT_AUDIO_PATH)
    parser.add_argument("--prompt-text", default=DEFAULT_PROMPT_TEXT)
    parser.add_argument("--prompt-provenance", default=DEFAULT_PROMPT_PROVENANCE)
    parser.add_argument("--tts-precision", default="bfloat16")
    parser.add_argument("--tts-optimize", action="store_true")
    parser.add_argument("--tts-utterances", type=int, default=4)
    parser.add_argument("--delayed-scale", type=float, default=1.0)
    parser.add_argument("--inter-turn-pause-ms", type=float, default=120.0)
    parser.add_argument("--coload-tts-delay-ms", type=float, default=500.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=2, help="Number of alternating isolated/coload passes.")
    parser.add_argument("--cooldown-s", type=float, default=1.5)
    parser.add_argument("--sample-interval-ms", type=int, default=50)
    parser.add_argument("--worker-timeout-s", type=float, default=240.0)
    parser.add_argument("--fixture-tts-step-sleep-s", type=float, default=0.008)

    # Internal worker dispatch flags (used by coordinator subprocesses)
    parser.add_argument("--worker", choices=("calibrate", "portrait", "tts"), default=None)
    parser.add_argument("--cond-dir", type=Path, default=None)
    parser.add_argument("--min-frames", type=int, default=450)
    parser.add_argument("--max-frames", type=int, default=1200)
    parser.add_argument("--wait-for-stop-flag", action="store_true")
    parser.add_argument("--tts-start-delay-ms", type=float, default=0.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.run_id is None:
        args.run_id = datetime.now(timezone.utc).strftime("coload-%Y%m%dT%H%M%SZ")

    if args.worker == "calibrate":
        return _run_calibrate_worker(args)
    if args.worker == "portrait":
        return _run_portrait_worker(args)
    if args.worker == "tts":
        return _run_tts_worker(args)

    try:
        summary = run_coload_benchmark(args)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    comp = summary["pooled"]["comparison"]
    print(
        json.dumps(
            {
                "run_id": summary["run_id"],
                "trace_kind": summary["trace_kind"],
                "out_dir": str(args.out_dir),
                "summary_json": str(Path(args.out_dir) / "summary.json"),
                "checks": summary["checks"],
                "video_deltas_tts_overlapping_vs_isolated": comp["video_deltas_tts_overlapping_vs_isolated"],
                "tts_deltas_complete_feed_vs_isolated": comp["tts_deltas_complete_feed_vs_isolated"],
                "memory_comparison": comp["memory_comparison"],
                "engineering_targets": comp["engineering_targets"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
