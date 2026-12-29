"""Offline video recovery pipeline with alignment checks, audio copy, invariants, and dumps."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import subprocess
from typing import Any, Iterator, Sequence

import cv2
import numpy as np

from .compositor import (
    RenderedStallFrame,
    StallCompositeResult,
    plan_and_composite_stall,
)
from .contracts import (
    DEFAULT_LANDMARKER_PATH,
    EXPECTED_LANDMARKER_SHA256,
    LidRecoveryError,
    PACKAGE_REVISION,
    PRESENTATION_RATE_HZ,
    RecoveryConfig,
    SCHEMA_VERSION,
    STATUS_PROTECTED_DIRECTED,
    STATUS_PROTECTED_EXPRESSIVE,
    STATUS_RECONSTRUCTED_CORE,
    STATUS_RECONSTRUCTED_SETTLE,
    STATUS_REFUSED_STALL,
    STATUS_RETAINED_UNAFFECTED,
    STATUS_RETAINED_UNFLAGGED_BLINK,
    sha256_file,
    to_jsonable,
    write_json,
)
from .geometry import (
    FrameGeometry,
    RgbPatch,
    extract_frame_geometry,
    extract_periocular_patch,
)
from .planner import StallPlan, build_donor_pool
from .trace import (
    detect_stall_spans,
    load_ocular_trace,
    longest_near_closed_run_ms,
    validate_video_trace_alignment,
)
from .tracking import FaceTracker, MediaPipeFaceTracker

PIPELINE_LIMITATIONS: tuple[str, ...] = (
    "Offline experimental post-process operating on a completed take and its native 25 Hz ocular_25hz.jsonl; "
    "does not perform live streaming synthesis or prove real-time GPU latency.",
    "Reconstructs visibility strictly from same-take matched binocular donor sequences; if a take lacks "
    "pose-, expression-, lighting-, gaze-, and blink-phase-compatible donors, the affected stall span "
    "is refused fail-closed as unmodified passthrough.",
    "Per-frame periocular alignment relies on 2D rigid upper-face skull and canthus anchors outside moving lids; "
    "large out-of-plane yaw/pitch turns (>6.5 deg) or foreign occluders over the orbital ring are rejected rather than extrapolated.",
    "Pre-encode pixel invariants prove exact untouched pixels prior to H.264 encoding; lossy H.264 compression "
    "introduces codec quantization across the output stream unless reviewed pre-encode or at low CRF.",
    "Synthetic CPU tests validate alignment, geometry, refusal, and invariance mechanics only; "
    "visual realism on real takes requires human inspection of rendered MP4s and dumped strips.",
)


@dataclass(frozen=True)
class VideoMetadata:
    """Probed source/output video container, rational frame rate, timescale, and audio metadata."""

    path: Path
    width: int
    height: int
    r_frame_rate: str
    fps_num: int
    fps_den: int
    fps_float: float
    video_time_base: str
    video_track_timescale: int
    nb_frames_reported: int | None
    has_audio: bool
    audio_codec: str | None
    audio_sample_rate: int | None
    color_space: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "width": self.width,
            "height": self.height,
            "r_frame_rate": self.r_frame_rate,
            "fps_num": self.fps_num,
            "fps_den": self.fps_den,
            "fps_float": self.fps_float,
            "video_time_base": self.video_time_base,
            "video_track_timescale": self.video_track_timescale,
            "nb_frames_reported": self.nb_frames_reported,
            "has_audio": self.has_audio,
            "audio_codec": self.audio_codec,
            "audio_sample_rate": self.audio_sample_rate,
            "color_space": self.color_space,
        }


def _parse_rational(rate_str: str) -> tuple[int, int]:
    frac = Fraction(rate_str)
    return int(frac.numerator), int(frac.denominator)


def probe_video_metadata(video_path: Path) -> VideoMetadata:
    """Probe exact raster size, rational frame rate, timebase, and audio stream via ffprobe."""
    p = Path(video_path)
    if not p.is_file():
        raise LidRecoveryError(f"Input video not found: {p}")
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(p),
        ],
        text=True,
    )
    info = json.loads(raw)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise LidRecoveryError(f"No video stream found in {p}")
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    rate_str = str(v_stream.get("r_frame_rate") or v_stream.get("avg_frame_rate") or "25/1")
    fps_num, fps_den = _parse_rational(rate_str)
    tb_str = str(v_stream.get("time_base") or f"1/{fps_num}")
    tb_num, tb_den = _parse_rational(tb_str)
    timescale = tb_den if tb_num == 1 and tb_den > 0 else max(fps_num, PRESENTATION_RATE_HZ)

    nb_raw = v_stream.get("nb_frames")
    nb_frames = int(nb_raw) if nb_raw is not None and str(nb_raw).isdigit() else None

    return VideoMetadata(
        path=p,
        width=int(v_stream["width"]),
        height=int(v_stream["height"]),
        r_frame_rate=f"{fps_num}/{fps_den}",
        fps_num=fps_num,
        fps_den=fps_den,
        fps_float=float(fps_num) / float(fps_den),
        video_time_base=tb_str,
        video_track_timescale=int(timescale),
        nb_frames_reported=nb_frames,
        has_audio=a_stream is not None,
        audio_codec=None if a_stream is None else str(a_stream.get("codec_name")),
        audio_sample_rate=(
            None
            if a_stream is None or a_stream.get("sample_rate") is None
            else int(a_stream["sample_rate"])
        ),
        color_space=(
            None if v_stream.get("color_space") is None else str(v_stream["color_space"])
        ),
    )


def hash_audio_stream_packets(video_path: Path) -> str | None:
    """Compute lossless SHA-256 over raw copied audio stream packets via ffmpeg -f hash."""
    out = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-map",
            "0:a:0",
            "-c",
            "copy",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ],
        text=True,
    ).strip()
    if out.startswith("SHA256="):
        return out.split("=", 1)[1].strip().lower()
    return out.lower() if out else None


def iter_decoded_rgb_frames(
    video_path: Path,
    meta: VideoMetadata,
) -> Iterator[tuple[int, np.ndarray]]:
    """Sequentially decode exact RGB24 frames via ffmpeg."""
    frame_bytes = meta.width * meta.height * 3
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    assert proc.stderr is not None
    idx = 0
    completed = False
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf:
                completed = True
                break
            if len(buf) != frame_bytes:
                raise LidRecoveryError(
                    f"Truncated frame {idx} from {video_path}: expected {frame_bytes} bytes, got {len(buf)}"
                )
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((meta.height, meta.width, 3))
            yield idx, frame.copy()
            idx += 1
    finally:
        proc.stdout.close()
        if not completed:
            proc.terminate()
            proc.stderr.close()
            proc.wait()
        else:
            err_txt = proc.stderr.read().decode("utf-8", errors="replace").strip()
            proc.stderr.close()
            rc = proc.wait()
            if rc != 0:
                raise LidRecoveryError(
                    f"ffmpeg decode failed with exit code {rc} for {video_path}: {err_txt}"
                )


def _encoder_cmd(
    output_path: Path,
    source_video: Path,
    meta: VideoMetadata,
    *,
    crf: int = 14,
) -> list[str]:
    color_bt709 = meta.color_space in (None, "bt709", "unknown")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{meta.width}x{meta.height}",
        "-r",
        meta.r_frame_rate,
        "-i",
        "-",
        "-i",
        str(source_video),
        "-map",
        "0:v:0",
    ]
    if meta.has_audio:
        cmd.extend(["-map", "1:a:0", "-c:a", "copy"])
    if color_bt709:
        cmd.extend(["-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709"])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
            "-r",
            meta.r_frame_rate,
            "-video_track_timescale",
            str(meta.video_track_timescale),
            "-movie_timescale",
            str(meta.audio_sample_rate or PRESENTATION_RATE_HZ),
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return cmd


def _crop_periocular_box(geom: FrameGeometry, h: int, w: int) -> tuple[int, int, int, int]:
    if geom.trusted and geom.eyes is not None:
        pts = np.vstack(
            [
                geom.eyes["image_left"].brow_upper_xy,
                geom.eyes["image_right"].brow_upper_xy,
                geom.eyes["image_left"].cheek_anchor_xy[None, :],
                geom.eyes["image_right"].cheek_anchor_xy[None, :],
            ]
        )
        pad = max(14, int(round(0.18 * geom.outer_canthus_span_px)))
        x0 = max(0, int(np.floor(np.min(pts[:, 0]))) - pad)
        y0 = max(0, int(np.floor(np.min(pts[:, 1]))) - pad)
        x1 = min(w, int(np.ceil(np.max(pts[:, 0]))) + pad)
        y1 = min(h, int(np.ceil(np.max(pts[:, 1]))) + pad)
        if x1 > x0 + 8 and y1 > y0 + 8:
            return x0, y0, x1, y1
    return w // 5, h // 4, (4 * w) // 5, (3 * h) // 5


def _render_mask_overlay(
    rgb_u8: np.ndarray,
    geom: FrameGeometry,
    rendered: RenderedStallFrame | None,
) -> np.ndarray:
    vis = rgb_u8.copy()
    if rendered is not None:
        # Green tint: allowed periocular mask; Blue: protected brow zone; Red: protected cheek zone
        ov = vis.astype(np.float32)
        ov[rendered.allowed_mask] = 0.65 * ov[rendered.allowed_mask] + 0.35 * np.array(
            [40.0, 230.0, 80.0], dtype=np.float32
        )
        ov[rendered.brow_mask] = 0.72 * ov[rendered.brow_mask] + 0.28 * np.array(
            [60.0, 140.0, 255.0], dtype=np.float32
        )
        ov[rendered.cheek_mask] = 0.72 * ov[rendered.cheek_mask] + 0.28 * np.array(
            [255.0, 80.0, 80.0], dtype=np.float32
        )
        vis = np.clip(ov, 0, 255).astype(np.uint8)
    if geom.trusted and geom.rigid_anchors_xy is not None and geom.rigid_anchor_valid is not None:
        for pt, ok in zip(geom.rigid_anchors_xy, geom.rigid_anchor_valid, strict=True):
            if ok:
                cv2.circle(
                    vis,
                    (int(round(pt[0])), int(round(pt[1]))),
                    2,
                    (255, 230, 0),
                    thickness=-1,
                )
    return vis


def _save_frame_inspection_strip(
    dump_dir: Path,
    frame_index: int,
    status: str,
    header_text: str,
    src_rgb: np.ndarray,
    out_rgb: np.ndarray,
    geom: FrameGeometry,
    rendered: RenderedStallFrame | None,
) -> Path:
    """Save full-frame + zoomed periocular inspection PNG strip (source, donor, out, 8x diff, masks)."""
    dump_dir.mkdir(parents=True, exist_ok=True)
    h, w = src_rgb.shape[:2]
    diff_vis = np.clip(
        np.abs(out_rgb.astype(np.int16) - src_rgb.astype(np.int16)) * 8, 0, 255
    ).astype(np.uint8)
    donor_rgb = src_rgb if rendered is None else rendered.aligned_donor_rgb_u8
    overlay_rgb = _render_mask_overlay(out_rgb, geom, rendered)

    top_row = np.concatenate([src_rgb, out_rgb, diff_vis], axis=1)
    total_w = top_row.shape[1]

    x0, y0, x1, y1 = _crop_periocular_box(geom, h, w)
    crop_panels = [
        src_rgb[y0:y1, x0:x1],
        donor_rgb[y0:y1, x0:x1],
        out_rgb[y0:y1, x0:x1],
        diff_vis[y0:y1, x0:x1],
        overlay_rgb[y0:y1, x0:x1],
    ]
    panel_w = total_w // len(crop_panels)
    crop_h = max(96, min(h // 2, int(round(panel_w * (y1 - y0) / max(1, x1 - x0)))))
    resized = [
        cv2.resize(p, (panel_w, crop_h), interpolation=cv2.INTER_NEAREST)
        for p in crop_panels
    ]
    bot_row = np.concatenate(resized, axis=1)
    if bot_row.shape[1] < total_w:
        pad = np.zeros((crop_h, total_w - bot_row.shape[1], 3), dtype=np.uint8)
        bot_row = np.concatenate([bot_row, pad], axis=1)

    banner = np.full((30, total_w, 3), 24, dtype=np.uint8)
    cv2.putText(
        banner,
        header_text[:155],
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    canvas = np.concatenate([banner, top_row, bot_row], axis=0)
    out_path = dump_dir / f"frame_{frame_index:04d}_{status}.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    return out_path


def _save_stall_contact_sheet(
    dump_dir: Path,
    stall_id: int,
    entries: Sequence[tuple[int, str, np.ndarray, np.ndarray, FrameGeometry]],
) -> Path | None:
    """Write a temporal filmstrip contact sheet (source / reconstructed / 8x diff crops) for a stall."""
    if not entries:
        return None
    dump_dir.mkdir(parents=True, exist_ok=True)
    # Use shared periocular box across the stall for stable visual alignment in the contact sheet
    h, w = entries[0][2].shape[:2]
    boxes = [_crop_periocular_box(g, h, w) for _, _, _, _, g in entries]
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)

    tile_w = 160
    tile_h = max(64, int(round(tile_w * (y1 - y0) / max(1, x1 - x0))))
    cols_top: list[np.ndarray] = []
    cols_mid: list[np.ndarray] = []
    cols_bot: list[np.ndarray] = []
    for fi, label, src_rgb, out_rgb, _ in entries:
        diff_vis = np.clip(
            np.abs(out_rgb.astype(np.int16) - src_rgb.astype(np.int16)) * 8, 0, 255
        ).astype(np.uint8)
        c_src = cv2.resize(src_rgb[y0:y1, x0:x1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        c_out = cv2.resize(out_rgb[y0:y1, x0:x1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        c_dif = cv2.resize(diff_vis[y0:y1, x0:x1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        hdr = np.full((20, tile_w, 3), 24, dtype=np.uint8)
        cv2.putText(
            hdr,
            f"f{fi} {label}"[:22],
            (4, 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        cols_top.append(np.concatenate([hdr, c_src], axis=0))
        cols_mid.append(c_out)
        cols_bot.append(c_dif)

    sheet = np.concatenate(
        [
            np.concatenate(cols_top, axis=1),
            np.concatenate(cols_mid, axis=1),
            np.concatenate(cols_bot, axis=1),
        ],
        axis=0,
    )
    out_path = dump_dir / f"stall_{stall_id:02d}_contact_sheet.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    return out_path


def _resolve_dump_frames(
    dump_frames: Sequence[int] | None,
    auto_dump: bool,
    stall_plans: Sequence[StallPlan],
    frame_count: int,
) -> set[int]:
    out: set[int] = set()
    if dump_frames:
        for i in dump_frames:
            if 0 <= int(i) < frame_count:
                out.add(int(i))
    if auto_dump:
        for p in stall_plans:
            lo = max(0, p.spec.effective_start - 2)
            hi = min(frame_count - 1, p.spec.effective_end + 2)
            out.update(range(lo, hi + 1))
    return out


def run_lid_recovery(
    input_video: Path,
    ocular_trace_path: Path,
    *,
    output_video: Path | None = None,
    output_dir: Path | None = None,
    run_json_path: Path | None = None,
    landmarker_path: Path = DEFAULT_LANDMARKER_PATH,
    config: RecoveryConfig | None = None,
    dump_frames: Sequence[int] | None = None,
    auto_dump_stalls: bool = False,
    dump_contact_sheets: bool = True,
    crf: int = 14,
    plan_only: bool = False,
    tracker: FaceTracker | None = None,
) -> dict[str, Any]:
    """Run full offline donor-based eyelid recovery (or dry-run planning when ``plan_only=True``)."""
    cfg = config or RecoveryConfig()
    in_path = Path(input_video)
    trace_path = Path(ocular_trace_path)
    if not plan_only and output_video is None:
        raise LidRecoveryError("output_video is required unless plan_only=True")
    out_path = None if output_video is None else Path(output_video)
    diag_dir = (
        Path(output_dir)
        if output_dir is not None
        else (out_path.parent if out_path is not None else trace_path.parent / "lid_recovery")
    )
    diag_dir.mkdir(parents=True, exist_ok=True)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load & validate native 25 Hz ocular trace + video metadata
    trace = load_ocular_trace(trace_path)
    in_meta = probe_video_metadata(in_path)
    if in_meta.nb_frames_reported is not None and in_meta.nb_frames_reported != trace.frame_count:
        validate_video_trace_alignment(
            trace,
            video_frame_count=in_meta.nb_frames_reported,
            fps_num=in_meta.fps_num,
            fps_den=in_meta.fps_den,
            video_width=in_meta.width,
            video_height=in_meta.height,
            run_json_path=run_json_path,
        )

    stall_specs, non_stall_status = detect_stall_spans(trace.ok_records, cfg)
    stall_target_indices: set[int] = {
        tf.frame_index for sp in stall_specs for tf in sp.frames
    }

    def _execute(active_tracker: FaceTracker) -> dict[str, Any]:
        # Pass 1: Track every frame, build descriptors, cache stall target RGB & lightweight periocular patches
        geometries: list[FrameGeometry] = []
        stall_target_rgb: dict[int, np.ndarray] = {}
        periocular_patches: dict[int, RgbPatch] = {}
        need_patches = len(stall_specs) > 0
        decoded_count = 0

        for idx, rgb in iter_decoded_rgb_frames(in_path, in_meta):
            decoded_count += 1
            if idx >= trace.frame_count:
                continue
            det = active_tracker.detect(rgb)
            geom = extract_frame_geometry(idx, rgb, det, trace.ok_records[idx], cfg)
            geometries.append(geom)
            if idx in stall_target_indices:
                stall_target_rgb[idx] = rgb
            if need_patches and geom.trusted:
                patch = extract_periocular_patch(rgb, geom)
                if patch is not None:
                    periocular_patches[idx] = patch

        alignment = validate_video_trace_alignment(
            trace,
            video_frame_count=decoded_count,
            fps_num=in_meta.fps_num,
            fps_den=in_meta.fps_den,
            video_width=in_meta.width,
            video_height=in_meta.height,
            run_json_path=run_json_path,
        )

        # Build binocular donor pool once, then run seam-aware planning + bounded alternate retries
        donor_pool, pool_stats = build_donor_pool(
            trace.ok_records, geometries, stall_specs, cfg
        )

        stall_plans: list[StallPlan] = []
        composite_by_stall: dict[int, StallCompositeResult] = {}
        rendered_by_frame: dict[int, RenderedStallFrame] = {}
        final_stall_reports: list[dict[str, Any]] = []
        frame_plan_lookup: dict[int, tuple[StallPlan, int]] = {}

        for sp in stall_specs:
            exec_res = plan_and_composite_stall(
                sp,
                trace.ok_records,
                geometries,
                donor_pool,
                stall_target_rgb,
                periocular_patches,
                cfg,
                verify_only=plan_only,
            )
            plan = exec_res.plan
            comp = exec_res.composite
            stall_plans.append(plan)
            composite_by_stall[sp.stall_id] = comp

            p_dict = plan.to_dict()
            p_dict["max_seam_ring_mae_u8"] = round(float(comp.max_seam_ring_mae_u8), 3)
            p_dict["max_seam_ring_p95_u8"] = round(float(comp.max_seam_ring_p95_u8), 3)
            p_dict["worst_seam_mae"] = (
                None if comp.worst_seam_mae is None else comp.worst_seam_mae.to_dict()
            )
            p_dict["worst_seam_p95"] = (
                None if comp.worst_seam_p95 is None else comp.worst_seam_p95.to_dict()
            )
            p_dict["failing_seam_frames"] = [f.to_dict() for f in comp.failing_frames]
            p_dict["trajectory_attempts_count"] = len(exec_res.attempts)
            p_dict["trajectory_attempts"] = [a.to_dict() for a in exec_res.attempts]

            if comp.accepted:
                if not plan_only:
                    rendered_by_frame.update(comp.frames)
                    p_dict["status"] = "reconstructed"
                    for pf in plan.frames:
                        fi = pf.target_spec.frame_index
                        rf = comp.frames[fi]
                        for entry in p_dict["per_frame"]:
                            if entry["frame_index"] == fi:
                                entry["compositing"] = {
                                    side: rf.eyes[side].to_dict() for side in rf.eyes
                                }
                else:
                    p_dict["status"] = "accepted"
                p_dict["refusal_reasons"] = []
            else:
                p_dict["status"] = "refused"
                p_dict["refusal_reasons"] = list(
                    dict.fromkeys(list(plan.refusal_reasons) + list(comp.refusal_reasons))
                )
            final_stall_reports.append(p_dict)

            for k_idx, pf in enumerate(plan.frames):
                frame_plan_lookup[pf.target_spec.frame_index] = (plan, k_idx)

        write_json(
            diag_dir / "donor_plan.json",
            {
                "schema_version": SCHEMA_VERSION,
                "package_revision": PACKAGE_REVISION,
                "config": cfg.to_dict(),
                "alignment": alignment,
                "donor_pool_stats": pool_stats,
                "eligible_donor_count": len(donor_pool),
                "stalls": final_stall_reports,
            },
        )

        # Compute raw, controller-target, and realized reconstructed blink durations
        # (both overall and separated into spontaneous/stall vs protected directed/expressive runs)
        raw_closures = [r.raw_mean_closure for r in trace.ok_records]
        cor_closures = [r.cor_mean_closure for r in trace.ok_records]
        realized_closures: list[float | None] = []
        raw_spont_closures: list[float | None] = []
        cor_spont_closures: list[float | None] = []
        realized_spont_closures: list[float | None] = []
        protected_closures: list[float | None] = []

        for rec in trace.ok_records:
            fi = rec.frame_index
            is_prot = non_stall_status.get(fi) in (
                STATUS_PROTECTED_DIRECTED,
                STATUS_PROTECTED_EXPRESSIVE,
            )
            if fi in rendered_by_frame:
                plan_ref, k_idx = frame_plan_lookup[fi]
                realized_cl: float | None = plan_ref.frames[k_idx].donor.raw_closure
            elif (
                plan_only
                and fi in frame_plan_lookup
                and composite_by_stall[frame_plan_lookup[fi][0].spec.stall_id].accepted
            ):
                plan_ref, k_idx = frame_plan_lookup[fi]
                realized_cl = plan_ref.frames[k_idx].donor.raw_closure
            else:
                realized_cl = rec.raw_mean_closure

            realized_closures.append(realized_cl)
            raw_spont_closures.append(None if is_prot else rec.raw_mean_closure)
            cor_spont_closures.append(None if is_prot else rec.cor_mean_closure)
            realized_spont_closures.append(None if is_prot else realized_cl)
            protected_closures.append(rec.raw_mean_closure if is_prot else None)

        blink_summary = {
            "near_closed_threshold": cfg.near_closed_closure_threshold,
            "raw_longest_near_closed_run_ms": longest_near_closed_run_ms(
                raw_closures, threshold=cfg.near_closed_closure_threshold
            ),
            "raw_longest_spontaneous_near_closed_run_ms": longest_near_closed_run_ms(
                raw_spont_closures, threshold=cfg.near_closed_closure_threshold
            ),
            "controller_target_longest_near_closed_run_ms": longest_near_closed_run_ms(
                cor_closures, threshold=cfg.near_closed_closure_threshold
            ),
            "controller_target_longest_spontaneous_near_closed_run_ms": longest_near_closed_run_ms(
                cor_spont_closures, threshold=cfg.near_closed_closure_threshold
            ),
            "reconstructed_longest_near_closed_run_ms": longest_near_closed_run_ms(
                realized_closures, threshold=cfg.near_closed_closure_threshold
            ),
            "reconstructed_longest_spontaneous_near_closed_run_ms": longest_near_closed_run_ms(
                realized_spont_closures, threshold=cfg.near_closed_closure_threshold
            ),
            "protected_longest_expressive_or_directed_run_ms": longest_near_closed_run_ms(
                protected_closures, threshold=cfg.near_closed_closure_threshold
            ),
            "stalls_detected": len(stall_plans),
            "stalls_reconstructed": sum(
                1 for r in final_stall_reports if r["status"] in ("reconstructed", "accepted")
            ),
            "stalls_refused": sum(1 for r in final_stall_reports if r["status"] == "refused"),
        }

        if plan_only:
            summary = {
                "schema_version": SCHEMA_VERSION,
                "package_revision": PACKAGE_REVISION,
                "mode": "plan_only",
                "config": cfg.to_dict(),
                "alignment": alignment,
                "input_video": in_meta.to_dict(),
                "ocular_trace_path": str(trace_path),
                "ocular_trace_sha256": sha256_file(trace_path),
                "landmarker_sha256": active_tracker.landmarker_sha256,
                "donor_pool_stats": pool_stats,
                "blink_timing_summary": blink_summary,
                "stalls": final_stall_reports,
                "donor_plan_json": str(diag_dir / "donor_plan.json"),
                "limitations": list(PIPELINE_LIMITATIONS),
            }
            write_json(diag_dir / "diagnostics.json", summary)
            return summary

        # Pass 2: Stream decode -> apply verified stall frames -> encode MP4 with lossless audio copy
        assert out_path is not None
        dump_set = _resolve_dump_frames(dump_frames, auto_dump_stalls, stall_plans, trace.frame_count)
        dump_dir = diag_dir / "inspection"
        dumped_paths: list[str] = []
        contact_buffers: dict[int, list[tuple[int, str, np.ndarray, np.ndarray, FrameGeometry]]] = {
            p.spec.stall_id: [] for p in stall_plans
        }
        contact_ranges: dict[int, set[int]] = {
            p.spec.stall_id: set(
                range(
                    max(0, p.spec.effective_start - 2),
                    min(trace.frame_count, p.spec.effective_end + 3),
                )
            )
            for p in stall_plans
        }

        frames_jsonl_path = diag_dir / "frames.jsonl"
        status_counts: dict[str, int] = {}
        outside_changed_total = 0
        outside_max_diff = 0
        brow_changed_total = 0
        cheek_changed_total = 0
        unaffected_changed_total = 0
        protected_changed_total = 0
        refused_changed_total = 0
        reconstructed_core_count = 0
        reconstructed_settle_count = 0
        refused_frame_count = 0

        enc_cmd = _encoder_cmd(out_path, in_path, in_meta, crf=crf)
        with (
            subprocess.Popen(enc_cmd, stdin=subprocess.PIPE) as writer,
            frames_jsonl_path.open("w", encoding="utf-8") as trace_fp,
        ):
            assert writer.stdin is not None
            for fi, src_rgb in iter_decoded_rgb_frames(in_path, in_meta):
                rec = trace.ok_records[fi]
                geom = geometries[fi]
                rf = rendered_by_frame.get(fi)

                if rf is not None:
                    out_rgb = rf.rgb_u8
                    status = (
                        STATUS_RECONSTRUCTED_CORE
                        if rf.target_role == "stall_core"
                        else STATUS_RECONSTRUCTED_SETTLE
                    )
                    if status == STATUS_RECONSTRUCTED_CORE:
                        reconstructed_core_count += 1
                    else:
                        reconstructed_settle_count += 1
                    plan_ref, k_idx = frame_plan_lookup[fi]
                    pf = plan_ref.frames[k_idx]
                    donor_id: int | None = pf.donor.frame_index
                    donor_role: str | None = pf.donor.role
                    donor_cl: float | None = pf.donor.raw_closure
                    conf_val: float | None = pf.match.confidence
                    reason_codes: list[str] = []
                    exact_pass = False
                    outside_ch = rf.outside_mask_changed_pixels
                    outside_md = rf.outside_mask_max_abs_diff
                    brow_ch = rf.brow_zone_changed_pixels
                    cheek_ch = rf.cheek_zone_changed_pixels
                    inside_ch = rf.inside_mask_changed_pixels
                    inside_mean = rf.inside_mask_mean_abs_diff
                else:
                    out_rgb = src_rgb
                    exact_pass = True
                    donor_id = None
                    donor_role = None
                    donor_cl = None
                    conf_val = None
                    outside_ch = 0
                    outside_md = 0
                    brow_ch = 0
                    cheek_ch = 0
                    inside_ch = 0
                    inside_mean = 0.0
                    if fi in stall_target_indices:
                        status = STATUS_REFUSED_STALL
                        refused_frame_count += 1
                        stall_match = next(
                            p
                            for p in stall_plans
                            if p.spec.effective_start <= fi <= p.spec.effective_end
                        )
                        comp = composite_by_stall[stall_match.spec.stall_id]
                        reason_codes = list(
                            dict.fromkeys(
                                list(stall_match.refusal_reasons) + list(comp.refusal_reasons)
                            )
                        )
                    else:
                        status = non_stall_status.get(fi, STATUS_RETAINED_UNAFFECTED)
                        reason_codes = []

                # Hard pre-encode verification on every frame
                if exact_pass:
                    diff_pass = int(np.count_nonzero(out_rgb != src_rgb))
                    if diff_pass != 0:
                        raise LidRecoveryError(
                            f"Exact passthrough invariant violated at frame {fi}: {diff_pass} bytes changed"
                        )
                    if status == STATUS_REFUSED_STALL:
                        refused_changed_total += diff_pass
                    elif status in (
                        STATUS_PROTECTED_DIRECTED,
                        STATUS_PROTECTED_EXPRESSIVE,
                        STATUS_RETAINED_UNFLAGGED_BLINK,
                    ):
                        protected_changed_total += diff_pass
                    else:
                        unaffected_changed_total += diff_pass
                else:
                    outside_changed_total += outside_ch
                    outside_max_diff = max(outside_max_diff, outside_md)
                    brow_changed_total += brow_ch
                    cheek_changed_total += cheek_ch

                writer.stdin.write(np.ascontiguousarray(out_rgb).tobytes())
                status_counts[status] = status_counts.get(status, 0) + 1

                if fi in dump_set:
                    hdr = (
                        f"f={fi:04d} {status} donor={donor_id} "
                        f"raw={rec.raw_mean_closure if rec.raw_mean_closure is not None else -1:.2f} "
                        f"tgt={rec.cor_mean_closure:.2f} "
                        f"d_cl={donor_cl if donor_cl is not None else -1:.2f} "
                        f"conf={conf_val if conf_val is not None else -1:.2f}"
                    )
                    dumped_paths.append(
                        str(
                            _save_frame_inspection_strip(
                                dump_dir, fi, status, hdr, src_rgb, out_rgb, geom, rf
                            )
                        )
                    )

                if dump_contact_sheets and (dump_set or auto_dump_stalls):
                    for sid, rng in contact_ranges.items():
                        if fi in rng:
                            tag = f"d={donor_id}" if donor_id is not None else status[:8]
                            contact_buffers[sid].append(
                                (fi, tag, src_rgb.copy(), out_rgb.copy(), geom)
                            )

                frame_rec = {
                    "frame_index": fi,
                    "first_sample_48k": rec.first_sample_48k,
                    "end_sample_48k": rec.end_sample_48k,
                    "valid_samples_48k": rec.valid_samples_48k,
                    "status": status,
                    "reason_codes": reason_codes,
                    "donor_frame": donor_id,
                    "donor_role": donor_role,
                    "confidence": None if conf_val is None else round(float(conf_val), 4),
                    "raw_closure": rec.raw_mean_closure,
                    "controller_target_closure": rec.cor_mean_closure,
                    "donor_raw_closure": donor_cl,
                    "directed_sustained_closure": rec.directed_sustained_closure,
                    "expressive_closure_score": rec.raw_expressive_closure_score,
                    "exact_passthrough_pre_encode": exact_pass,
                    "outside_mask_changed_pixels": outside_ch,
                    "brow_zone_changed_pixels": brow_ch,
                    "cheek_zone_changed_pixels": cheek_ch,
                    "inside_mask_changed_pixels": inside_ch,
                    "inside_mask_mean_abs_diff_u8": round(float(inside_mean), 3),
                }
                trace_fp.write(json.dumps(to_jsonable(frame_rec), allow_nan=False) + "\n")

            writer.stdin.close()
            rc = writer.wait()
            if rc != 0:
                raise LidRecoveryError(f"ffmpeg encode failed with exit code {rc}")

        contact_paths: list[str] = []
        if dump_contact_sheets and (dump_set or auto_dump_stalls):
            for sid, entries in contact_buffers.items():
                cp = _save_stall_contact_sheet(dump_dir, sid, entries)
                if cp is not None:
                    contact_paths.append(str(cp))

        out_meta = probe_video_metadata(out_path)
        src_audio_sha = hash_audio_stream_packets(in_path) if in_meta.has_audio else None
        out_audio_sha = hash_audio_stream_packets(out_path) if out_meta.has_audio else None
        audio_hash_ok = (
            (not in_meta.has_audio and not out_meta.has_audio)
            or (
                in_meta.has_audio
                and out_meta.has_audio
                and src_audio_sha is not None
                and src_audio_sha == out_audio_sha
            )
        )

        all_invariants_ok = (
            outside_changed_total == 0
            and brow_changed_total == 0
            and cheek_changed_total == 0
            and unaffected_changed_total == 0
            and protected_changed_total == 0
            and refused_changed_total == 0
        )
        timebase_ok = (
            out_meta.r_frame_rate == in_meta.r_frame_rate
            and out_meta.video_track_timescale == in_meta.video_track_timescale
            and out_meta.width == in_meta.width
            and out_meta.height == in_meta.height
            and out_meta.has_audio == in_meta.has_audio
            and (
                out_meta.nb_frames_reported is None
                or out_meta.nb_frames_reported == trace.frame_count
            )
        )

        blink_summary.update(
            {
                "frames_reconstructed_core": reconstructed_core_count,
                "frames_reconstructed_settle": reconstructed_settle_count,
                "frames_reconstructed_total": reconstructed_core_count + reconstructed_settle_count,
                "frames_refused": refused_frame_count,
                "frames_protected_directed": status_counts.get(STATUS_PROTECTED_DIRECTED, 0),
                "frames_protected_expressive": status_counts.get(STATUS_PROTECTED_EXPRESSIVE, 0),
                "frames_retained_unflagged_blink": status_counts.get(
                    STATUS_RETAINED_UNFLAGGED_BLINK, 0
                ),
                "frames_retained_unaffected": status_counts.get(STATUS_RETAINED_UNAFFECTED, 0),
            }
        )

        summary = {
            "schema_version": SCHEMA_VERSION,
            "package_revision": PACKAGE_REVISION,
            "mode": "recover",
            "config": cfg.to_dict(),
            "alignment": alignment,
            "input_video": in_meta.to_dict(),
            "input_video_sha256": sha256_file(in_path),
            "output_video": out_meta.to_dict(),
            "output_video_sha256": sha256_file(out_path),
            "ocular_trace_path": str(trace_path),
            "ocular_trace_sha256": sha256_file(trace_path),
            "landmarker_sha256": active_tracker.landmarker_sha256,
            "audio_preservation": {
                "source_has_audio": in_meta.has_audio,
                "output_has_audio": out_meta.has_audio,
                "audio_codec_matched": in_meta.audio_codec == out_meta.audio_codec,
                "audio_sample_rate_matched": in_meta.audio_sample_rate
                == out_meta.audio_sample_rate,
                "source_audio_stream_sha256": src_audio_sha,
                "output_audio_stream_sha256": out_audio_sha,
                "audio_stream_hash_matched": audio_hash_ok,
            },
            "timebase_preserved_ok": timebase_ok,
            "pre_encode_invariants": {
                "outside_periocular_mask_changed_pixels_total": outside_changed_total,
                "outside_periocular_mask_max_abs_diff": outside_max_diff,
                "brow_zone_changed_pixels_total": brow_changed_total,
                "cheek_zone_changed_pixels_total": cheek_changed_total,
                "unaffected_frames_changed_pixels_total": unaffected_changed_total,
                "protected_frames_changed_pixels_total": protected_changed_total,
                "refused_frames_changed_pixels_total": refused_changed_total,
                "all_invariants_ok": all_invariants_ok,
            },
            "status_counts": status_counts,
            "donor_pool_stats": pool_stats,
            "blink_timing_summary": blink_summary,
            "stalls": final_stall_reports,
            "frames_trace_jsonl": str(frames_jsonl_path),
            "donor_plan_json": str(diag_dir / "donor_plan.json"),
            "dumped_inspection_frames": dumped_paths,
            "dumped_contact_sheets": contact_paths,
            "limitations": list(PIPELINE_LIMITATIONS),
        }
        write_json(diag_dir / "diagnostics.json", summary)
        return summary

    if tracker is not None:
        return _execute(tracker)

    with MediaPipeFaceTracker(
        landmarker_path,
        expected_sha256=EXPECTED_LANDMARKER_SHA256,
        verify_hash=cfg.verify_asset_hashes,
    ) as mp_tracker:
        return _execute(mp_tracker)


def inspect_run(diagnostics_path: Path) -> dict[str, Any]:
    """Return concise quantitative summary of a lid_recovery run directory or diagnostics.json."""
    p = Path(diagnostics_path)
    if p.is_dir():
        p = p / "diagnostics.json"
    if not p.is_file():
        raise LidRecoveryError(f"diagnostics.json not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    stalls_brief = [
        {
            "stall_id": s["stall_id"],
            "core_span": s["core_span"],
            "effective_span": s["effective_span"],
            "status": s["status"],
            "refusal_reasons": s["refusal_reasons"],
            "donor_ids": s["donor_ids"],
            "donor_segments": s["donor_segments"],
            "num_jumps": s["num_jumps"],
            "min_confidence": s["min_confidence"],
            "mean_confidence": s["mean_confidence"],
            "max_pose_error_deg": s["max_pose_error_deg"],
            "max_gaze_error_deg": s["max_gaze_error_deg"],
            "max_closure_error": s["max_closure_error"],
            "max_seam_ring_mae_u8": s.get("max_seam_ring_mae_u8"),
            "max_seam_ring_p95_u8": s.get("max_seam_ring_p95_u8"),
            "worst_seam_mae": s.get("worst_seam_mae"),
            "worst_seam_p95": s.get("worst_seam_p95"),
            "trajectory_attempts_count": s.get("trajectory_attempts_count"),
            "exit_return_frame": s.get("exit_return_frame"),
            "exit_closure_delta": s.get("exit_closure_delta"),
            "exit_aperture_delta_norm": s.get("exit_aperture_delta_norm"),
            "exit_velocity_mismatch": s.get("exit_velocity_mismatch"),
        }
        for s in data.get("stalls", [])
    ]
    return {
        "mode": data.get("mode"),
        "alignment": data.get("alignment"),
        "audio_preservation": data.get("audio_preservation"),
        "timebase_preserved_ok": data.get("timebase_preserved_ok"),
        "pre_encode_invariants": data.get("pre_encode_invariants"),
        "blink_timing_summary": data.get("blink_timing_summary"),
        "status_counts": data.get("status_counts"),
        "stalls": stalls_brief,
        "dumped_inspection_frames_count": len(data.get("dumped_inspection_frames", [])),
        "dumped_contact_sheets": data.get("dumped_contact_sheets", []),
    }
