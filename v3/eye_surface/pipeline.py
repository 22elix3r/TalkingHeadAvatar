"""Offline video pipeline preserving source timebase and audio, with pre-encode invariance diagnostics."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import cv2
import numpy as np

from .calibration import (
    calibrate_binocular_model,
    verify_and_load_neutral_portrait,
)
from .contracts import (
    DEFAULT_LANDMARKER_PATH,
    DEFAULT_NEUTRAL_PORTRAIT_PATH,
    EXPECTED_LANDMARKER_SHA256,
    EYE_SIDES,
    REASON_PASSTHROUGH_NARROWING_LID,
    REASON_RETAINED_CLEAN,
    SAMPLE_RATE_HZ,
    SCHEMA_VERSION,
    STATUS_REPAIRED_SELECTIVE,
    STATUS_REPAIRED_SELECTIVE_TRANSITION,
    BinocularCalibration,
    CameraIntrinsics,
    CorrectionConfig,
    EyeSurfaceError,
    FrameObservation,
    GazeControlFrame,
    GazeState,
    frame_sample_interval_for_fps,
    sha256_file,
    to_jsonable,
    write_json,
)
from .gaze import (
    BinocularGazeFit,
    fit_joint_binocular_gaze,
    load_gaze_track,
    resolve_frame_gaze,
    stabilize_gaze_sequence,
)
from .renderer import (
    FrameRenderResult,
    PhotometricAdaptationState,
    render_frame_eye_correction,
)
from .selective import (
    ClipDefectBaseline,
    EyeRoiPatch,
    FrameRepairPlan,
    assess_sequence_defects,
    extract_frame_eye_patches,
    schedule_selective_repair,
)
from .tracking import FaceTracker, MediaPipeFaceTracker, observe_frame


@dataclass(frozen=True)
class VideoMetadata:
    """Probed source container/stream timing, raster, color, and audio metadata."""

    path: Path
    width: int
    height: int
    r_frame_rate: str  # rational string e.g. "25/1"
    fps_num: int
    fps_den: int
    fps_float: float
    video_time_base: str  # e.g. "1/12800" or "1/48000"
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
    """Inspect exact raster size, rational frame rate, timebase, and audio via ffprobe."""
    path = Path(video_path)
    if not path.is_file():
        raise EyeSurfaceError(f"Input video not found: {path}")
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        text=True,
    )
    info = json.loads(raw)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise EyeSurfaceError(f"No video stream found in {path}")
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    rate_str = str(v_stream.get("r_frame_rate") or v_stream.get("avg_frame_rate") or "25/1")
    fps_num, fps_den = _parse_rational(rate_str)
    tb_str = str(v_stream.get("time_base") or f"1/{fps_num}")
    tb_num, tb_den = _parse_rational(tb_str)
    timescale = tb_den if tb_num == 1 and tb_den > 0 else max(fps_num, 48_000)

    nb_frames_raw = v_stream.get("nb_frames")
    nb_frames = (
        int(nb_frames_raw)
        if nb_frames_raw is not None and str(nb_frames_raw).isdigit()
        else None
    )

    return VideoMetadata(
        path=path,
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
            None
            if v_stream.get("color_space") is None
            else str(v_stream["color_space"])
        ),
    )


def iter_decoded_rgb_frames(
    video_path: Path,
    meta: VideoMetadata,
) -> Iterator[tuple[int, np.ndarray]]:
    """Stream exact decoded RGB24 frames sequentially using ffmpeg."""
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
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None
    idx = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf:
                break
            if len(buf) != frame_bytes:
                raise EyeSurfaceError(
                    f"Truncated frame {idx} from {video_path}: expected {frame_bytes} bytes, got {len(buf)}"
                )
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(
                (meta.height, meta.width, 3)
            )
            yield idx, frame.copy()
            idx += 1
    finally:
        proc.stdout.close()
        rc = proc.wait()
        if rc != 0:
            raise EyeSurfaceError(f"ffmpeg decode failed with exit code {rc} for {video_path}")


def _encoder_cmd(
    output_path: Path,
    source_video: Path,
    meta: VideoMetadata,
    *,
    crf: int = 14,
) -> list[str]:
    """Build ffmpeg command preserving exact source frame rate, video timescale, and audio stream."""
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
        cmd.extend(
            [
                "-vf",
                "scale=out_color_matrix=bt709",
                "-colorspace",
                "bt709",
            ]
        )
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
            str(meta.audio_sample_rate or SAMPLE_RATE_HZ),
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return cmd


def _save_diagnostic_strip(
    dump_dir: Path,
    frame_index: int,
    src_rgb: np.ndarray,
    out_rgb: np.ndarray,
    result: FrameRenderResult,
    obs: FrameObservation,
) -> Path:
    """Write a side-by-side full frame + zoomed eye + 8x amplified difference inspection PNG."""
    dump_dir.mkdir(parents=True, exist_ok=True)
    h, w = src_rgb.shape[:2]
    diff_vis = np.clip(
        np.abs(out_rgb.astype(np.int16) - src_rgb.astype(np.int16)) * 8, 0, 255
    ).astype(np.uint8)

    # Full-frame triptych: source | corrected | 8x diff
    top_row = np.concatenate([src_rgb, out_rgb, diff_vis], axis=1)

    # Add a zoomed eye crop row below when eyes are observed
    if obs.eyes:
        pts = np.concatenate(
            [
                obs.eyes["image_left"].upper_lid_xy,
                obs.eyes["image_left"].lower_lid_xy,
                obs.eyes["image_right"].upper_lid_xy,
                obs.eyes["image_right"].lower_lid_xy,
            ],
            axis=0,
        )
        cx0 = max(0, int(np.floor(np.min(pts[:, 0]))) - 18)
        cy0 = max(0, int(np.floor(np.min(pts[:, 1]))) - 18)
        cx1 = min(w, int(np.ceil(np.max(pts[:, 0]))) + 18)
        cy1 = min(h, int(np.ceil(np.max(pts[:, 1]))) + 18)
        if cx1 > cx0 + 4 and cy1 > cy0 + 4:
            crop_h = max(96, int(round(w * (cy1 - cy0) / max(1, cx1 - cx0))))
            crop_h = min(crop_h, h // 2)
            c_src = cv2.resize(
                src_rgb[cy0:cy1, cx0:cx1], (w, crop_h), interpolation=cv2.INTER_NEAREST
            )
            c_out = cv2.resize(
                out_rgb[cy0:cy1, cx0:cx1], (w, crop_h), interpolation=cv2.INTER_NEAREST
            )
            c_dif = cv2.resize(
                diff_vis[cy0:cy1, cx0:cx1], (w, crop_h), interpolation=cv2.INTER_NEAREST
            )
            bot_row = np.concatenate([c_src, c_out, c_dif], axis=1)
            canvas = np.concatenate([top_row, bot_row], axis=0)
        else:
            canvas = top_row
    else:
        canvas = top_row

    out_path = dump_dir / f"frame_{frame_index:04d}_{result.status}.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    return out_path


def _contiguous_spans(indices: Sequence[int]) -> list[list[int]]:
    if not indices:
        return []
    ordered = sorted(set(int(i) for i in indices))
    spans: list[list[int]] = [[ordered[0], ordered[0]]]
    for idx in ordered[1:]:
        if idx == spans[-1][1] + 1:
            spans[-1][1] = idx
        else:
            spans.append([idx, idx])
    return spans


def _frame_record_dict(
    frame_index: int,
    meta: VideoMetadata,
    obs: FrameObservation,
    raw_fit: BinocularGazeFit,
    analytic_gaze: GazeState,
    applied_gaze: GazeState,
    result: FrameRenderResult,
) -> dict[str, Any]:
    s0, s1 = frame_sample_interval_for_fps(
        frame_index, meta.fps_num, meta.fps_den, SAMPLE_RATE_HZ
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "frame_index": int(frame_index),
        "first_sample_48k": s0,
        "end_sample_48k": s1,
        "time_s": float(frame_index) / meta.fps_float,
        "face_detected": obs.face_detected,
        "geometry_trusted": obs.geometry_trusted,
        "trust_failure_reasons": list(obs.trust_failure_reasons),
        "outer_canthus_span_px": float(obs.outer_canthus_span_px),
        "head_pose": None if obs.head_pose is None else obs.head_pose.to_summary_dict(),
        "raw_gaze_fit": {
            "valid": raw_fit.valid,
            "yaw_deg": float(raw_fit.yaw_deg),
            "pitch_deg": float(raw_fit.pitch_deg),
            "vergence_deg": float(raw_fit.vergence_deg),
            "confidence": float(raw_fit.confidence),
            "disparity_deg": float(raw_fit.disparity_deg),
            "reproj_error_px": float(raw_fit.reproj_error_px),
        },
        "analytic_gaze": analytic_gaze.to_dict(),
        "applied_gaze": applied_gaze.to_dict(),
        "render_applied": result.applied,
        "render_status": result.status,
        "exact_passthrough_pre_encode": bool(result.exact_passthrough_pre_encode),
        "reason_codes": list(result.reason_codes),
        "frame_defect_score": float(result.frame_defect_score),
        "temporal_repair_weight": float(result.temporal_repair_weight),
        "outside_eye_changed_pixels": result.outside_eye_changed_pixels,
        "outside_eye_max_abs_diff": result.outside_eye_max_abs_diff,
        "inside_eye_changed_pixels": result.inside_eye_changed_pixels,
        "inside_eye_mean_abs_diff": float(result.inside_eye_mean_abs_diff),
        "inside_eye_max_abs_diff": int(result.inside_eye_max_abs_diff),
        "eyes": {side: result.eyes[side].to_dict() for side in EYE_SIDES},
    }


class EyeSurfaceCorrector:
    """High-level Python API for calibrated 3D binocular appearance correction."""

    def __init__(
        self,
        calibration: BinocularCalibration,
        config: CorrectionConfig | None = None,
    ) -> None:
        self.calibration = calibration
        self.config = config or CorrectionConfig()
        self.config.validate()
        self.last_defect_baseline: ClipDefectBaseline | None = None
        self.last_repair_plans: list[FrameRepairPlan] | None = None

    def process_frame_sequence(
        self,
        frames_rgb: Sequence[np.ndarray],
        tracker: FaceTracker,
        *,
        external_controls: Mapping[int, GazeControlFrame] | None = None,
        fps_num: int = 25,
        fps_den: int = 1,
    ) -> tuple[list[np.ndarray], list[FrameRenderResult], list[FrameObservation], list[GazeState]]:
        """Run tracking, joint binocular gaze stabilization, and 3D rendering on an in-memory sequence."""
        if not frames_rgb:
            return [], [], [], []
        h, w = frames_rgb[0].shape[:2]
        intrinsics = CameraIntrinsics.from_image_size(
            w, h, focal_length_factor=self.calibration.focal_length_factor
        )
        observations: list[FrameObservation] = []
        raw_fits: list[BinocularGazeFit] = []
        prev_pose = None

        for idx, rgb in enumerate(frames_rgb):
            obs = observe_frame(
                idx,
                rgb,
                tracker,
                intrinsics,
                rigid_template_3d=self.calibration.rigid_template_3d,
                prev_pose=prev_pose,
                config=self.config,
            )
            prev_pose = obs.head_pose if obs.geometry_trusted else None
            observations.append(obs)
            raw_fits.append(
                fit_joint_binocular_gaze(obs, self.calibration, intrinsics, self.config)
            )

        analytic_gazes = stabilize_gaze_sequence(
            raw_fits, observations, self.calibration, self.config
        )
        resolved_gazes: list[GazeState] = []
        enabled_flags: list[bool] = []
        for idx, (obs, a_gaze) in enumerate(
            zip(observations, analytic_gazes, strict=True)
        ):
            ext = None if external_controls is None else external_controls.get(idx)
            g_use, enabled = resolve_frame_gaze(
                obs, a_gaze, ext, self.calibration, self.config
            )
            resolved_gazes.append(g_use)
            enabled_flags.append(enabled)

        repair_plans: list[FrameRepairPlan] | None = None
        self.last_defect_baseline = None
        self.last_repair_plans = None
        if self.config.mode == "selective":
            patches_by_frame = [
                extract_frame_eye_patches(rgb, obs)
                for rgb, obs in zip(frames_rgb, observations, strict=True)
            ]
            measurements, baseline = assess_sequence_defects(
                patches_by_frame,
                observations,
                raw_fits,
                resolved_gazes,
                enabled_flags,
                self.calibration,
                intrinsics,
                self.config,
                external_controls=external_controls,
            )
            repair_plans = schedule_selective_repair(
                measurements, observations, self.calibration, self.config
            )
            self.last_defect_baseline = baseline
            self.last_repair_plans = repair_plans

        out_frames: list[np.ndarray] = []
        results: list[FrameRenderResult] = []
        p_state = PhotometricAdaptationState()

        for idx, (rgb, obs, g_use, enabled) in enumerate(
            zip(frames_rgb, observations, resolved_gazes, enabled_flags, strict=True)
        ):
            ext = None if external_controls is None else external_controls.get(idx)
            plan = None if repair_plans is None else repair_plans[idx]
            res = render_frame_eye_correction(
                rgb,
                obs,
                g_use,
                self.calibration,
                intrinsics,
                config=self.config,
                external_control=ext,
                correction_enabled=enabled,
                photometric_state=p_state,
                repair_plan=plan,
                raw_fit=raw_fits[idx],
            )
            if res.outside_eye_changed_pixels != 0:
                raise EyeSurfaceError(
                    f"Pre-encode outside-eye invariance violated at frame {idx}: "
                    f"{res.outside_eye_changed_pixels} changed pixels"
                )
            out_frames.append(res.rgb_u8)
            results.append(res)

        return out_frames, results, observations, resolved_gazes


def process_video_clip(
    input_video: Path,
    output_video: Path,
    *,
    output_dir: Path | None = None,
    neutral_portrait_path: Path = DEFAULT_NEUTRAL_PORTRAIT_PATH,
    calibration_path: Path | None = None,
    save_calibration_path: Path | None = None,
    gaze_track_path: Path | None = None,
    external_controls: Mapping[int, GazeControlFrame] | None = None,
    landmarker_path: Path = DEFAULT_LANDMARKER_PATH,
    tracker: FaceTracker | None = None,
    config: CorrectionConfig | None = None,
    dump_frames: Sequence[int] = (),
    crf: int = 14,
) -> dict[str, Any]:
    """Offline two-pass video correction preserving source timebase, audio, and diagnostics.

    Pass 1 tracks every frame with the pinned local MediaPipe Face Landmarker (or injected
    test tracker) and retains a bounded set of top open-eye candidate frames for joint
    calibration alongside neutral ``master-720.png`` (unless ``calibration_path`` is supplied).
    Pass 2 renders 3D binocular appearance corrections strictly inside visible lid apertures,
    verifies zero outside-eye pixel changes before encoding, and writes the output MP4 with
    exact source frame rate, video track timescale, and bit-for-bit copied audio.
    """
    cfg = config or CorrectionConfig()
    cfg.validate()
    in_path = Path(input_video)
    out_path = Path(output_video)
    diag_dir = Path(output_dir) if output_dir is not None else out_path.parent
    diag_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = probe_video_metadata(in_path)
    intrinsics = CameraIntrinsics.from_image_size(
        meta.width, meta.height, focal_length_factor=cfg.focal_length_factor
    )
    ext_map: dict[int, GazeControlFrame] = {}
    if gaze_track_path is not None:
        ext_map.update(load_gaze_track(Path(gaze_track_path)))
    if external_controls is not None:
        ext_map.update(external_controls)

    def _run_with_tracker(active_tracker: FaceTracker) -> dict[str, Any]:
        # Load pre-saved calibration OR build from neutral portrait + clip open frames
        loaded_calib: BinocularCalibration | None = None
        if calibration_path is not None:
            loaded_calib = BinocularCalibration.load(Path(calibration_path))
            intr_eff = CameraIntrinsics.from_image_size(
                meta.width,
                meta.height,
                focal_length_factor=loaded_calib.focal_length_factor,
            )
            template_p1 = loaded_calib.rigid_template_3d
        else:
            intr_eff = intrinsics
            neutral_rgb, neutral_sha = verify_and_load_neutral_portrait(
                neutral_portrait_path,
                verify_hash=cfg.verify_asset_hashes,
            )
            # Preliminary neutral-only skull template so Pass 1 tracks on the exact character rig
            prelim_calib = calibrate_binocular_model(
                neutral_rgb,
                active_tracker,
                config=cfg,
                neutral_portrait_path=str(neutral_portrait_path),
                neutral_portrait_sha256=neutral_sha,
            )
            template_p1 = prelim_calib.rigid_template_3d

        # Pass 1: Track every frame sequentially and retain bounded high-confidence open candidates
        observations: list[FrameObservation] = []
        open_candidates: list[tuple[int, np.ndarray, FrameObservation]] = []
        patches_by_frame: list[dict[str, EyeRoiPatch]] = []
        max_pool = max(48, cfg.max_calibration_frames * 3)
        prev_pose = None

        for frame_idx, rgb in iter_decoded_rgb_frames(in_path, meta):
            obs = observe_frame(
                frame_idx,
                rgb,
                active_tracker,
                intr_eff,
                rigid_template_3d=template_p1,
                prev_pose=prev_pose,
                config=cfg,
            )
            prev_pose = obs.head_pose if obs.geometry_trusted else None
            observations.append(obs)
            if cfg.mode == "selective":
                patches_by_frame.append(extract_frame_eye_patches(rgb, obs))

            if loaded_calib is None and obs.geometry_trusted:
                el = obs.eyes["image_left"]
                er = obs.eyes["image_right"]
                if (
                    min(el.aperture_norm, er.aperture_norm)
                    >= cfg.min_calibration_aperture_norm
                    and min(el.open_iris_confidence, er.open_iris_confidence)
                    >= cfg.min_calibration_iris_confidence
                ):
                    open_candidates.append((frame_idx, rgb, obs))
                    if len(open_candidates) > max_pool:
                        # Thin deterministically while keeping wide temporal coverage
                        open_candidates = open_candidates[::2]

        if not observations:
            raise EyeSurfaceError(f"Decoded zero frames from {in_path}")

        if loaded_calib is not None:
            calibration = loaded_calib
        else:
            calibration = calibrate_binocular_model(
                neutral_rgb,
                active_tracker,
                config=cfg,
                open_clip_candidates=open_candidates,
                all_clip_observations=observations,
                clip_intrinsics=intr_eff,
                neutral_portrait_path=str(neutral_portrait_path),
                neutral_portrait_sha256=neutral_sha,
            )
            if save_calibration_path is not None:
                calibration.save(Path(save_calibration_path))
            else:
                calibration.save(diag_dir / "calibration")

        # Joint binocular gaze fit & stabilization across all frames
        raw_fits = [
            fit_joint_binocular_gaze(obs, calibration, intr_eff, cfg)
            for obs in observations
        ]
        analytic_gazes = stabilize_gaze_sequence(raw_fits, observations, calibration, cfg)
        resolved_gazes: list[GazeState] = []
        enabled_flags: list[bool] = []
        for frame_idx, (obs, a_gaze) in enumerate(
            zip(observations, analytic_gazes, strict=True)
        ):
            ext = ext_map.get(frame_idx)
            g_use, enabled = resolve_frame_gaze(obs, a_gaze, ext, calibration, cfg)
            resolved_gazes.append(g_use)
            enabled_flags.append(enabled)

        repair_plans: list[FrameRepairPlan] | None = None
        defect_baseline: ClipDefectBaseline | None = None
        if cfg.mode == "selective":
            measurements, defect_baseline = assess_sequence_defects(
                patches_by_frame,
                observations,
                raw_fits,
                resolved_gazes,
                enabled_flags,
                calibration,
                intr_eff,
                cfg,
                external_controls=ext_map or None,
            )
            repair_plans = schedule_selective_repair(
                measurements, observations, calibration, cfg
            )

        # Pass 2: Render strictly inside visible apertures, verify invariance, encode output MP4
        dump_set = {int(i) for i in dump_frames}
        dump_dir = diag_dir / "frames"
        dumped_paths: list[str] = []
        frames_jsonl_path = diag_dir / "frames.jsonl"
        p_state = PhotometricAdaptationState()

        status_counts: dict[str, int] = {}
        reason_code_counts: dict[str, int] = {}
        trust_fail_frames: list[int] = []
        low_iris_conf_frames: list[int] = []
        repaired_frame_indices: list[int] = []
        outside_changed_total = 0
        outside_max_diff = 0
        inside_diffs: list[float] = []
        residual_area_fracs: list[float] = []
        canthus_errs: list[float] = []
        gaze_reproj_errs: list[float] = []
        applied_count = 0
        exact_passthrough_count = 0
        retained_clean_count = 0
        repaired_selective_count = 0
        max_glint_boost_repaired = 0
        max_glint_boost_narrowing = 0

        enc_cmd = _encoder_cmd(out_path, in_path, meta, crf=crf)
        with (
            subprocess.Popen(enc_cmd, stdin=subprocess.PIPE) as writer,
            frames_jsonl_path.open("w", encoding="utf-8") as trace_fp,
        ):
            assert writer.stdin is not None
            for frame_idx, src_rgb in iter_decoded_rgb_frames(in_path, meta):
                if frame_idx >= len(observations):
                    raise EyeSurfaceError(
                        f"Pass 2 frame count exceeded Pass 1 ({len(observations)})"
                    )
                obs = observations[frame_idx]
                raw_fit = raw_fits[frame_idx]
                a_gaze = analytic_gazes[frame_idx]
                applied_gaze = resolved_gazes[frame_idx]
                enabled = enabled_flags[frame_idx]
                ext = ext_map.get(frame_idx)
                plan = None if repair_plans is None else repair_plans[frame_idx]
                res = render_frame_eye_correction(
                    src_rgb,
                    obs,
                    applied_gaze,
                    calibration,
                    intr_eff,
                    config=cfg,
                    external_control=ext,
                    correction_enabled=enabled,
                    photometric_state=p_state,
                    repair_plan=plan,
                    raw_fit=raw_fit,
                )
                if res.outside_eye_changed_pixels != 0:
                    raise EyeSurfaceError(
                        f"Pre-encode outside-eye invariance failed at frame {frame_idx}: "
                        f"{res.outside_eye_changed_pixels} changed pixels"
                    )

                writer.stdin.write(np.ascontiguousarray(res.rgb_u8).tobytes())

                if frame_idx in dump_set:
                    dumped_paths.append(
                        str(
                            _save_diagnostic_strip(
                                dump_dir, frame_idx, src_rgb, res.rgb_u8, res, obs
                            )
                        )
                    )

                rec = _frame_record_dict(
                    frame_idx, meta, obs, raw_fit, a_gaze, applied_gaze, res
                )
                trace_fp.write(json.dumps(to_jsonable(rec)) + "\n")

                status_counts[res.status] = status_counts.get(res.status, 0) + 1
                for rc in res.reason_codes:
                    reason_code_counts[rc] = reason_code_counts.get(rc, 0) + 1
                if res.exact_passthrough_pre_encode:
                    exact_passthrough_count += 1
                if res.status == REASON_RETAINED_CLEAN:
                    retained_clean_count += 1
                if res.status in (
                    STATUS_REPAIRED_SELECTIVE,
                    STATUS_REPAIRED_SELECTIVE_TRANSITION,
                ):
                    repaired_selective_count += 1
                if res.applied:
                    applied_count += 1
                    repaired_frame_indices.append(frame_idx)
                    inside_diffs.append(res.inside_eye_mean_abs_diff)
                    eye_fracs = [
                        res.eyes[s].residual_area_fraction
                        for s in EYE_SIDES
                        if res.eyes[s].applied
                    ]
                    if eye_fracs:
                        residual_area_fracs.append(float(np.mean(eye_fracs)))
                    max_glint_boost_repaired = max(
                        max_glint_boost_repaired,
                        max(res.eyes[s].glint_max_boost_u8 for s in EYE_SIDES),
                    )
                for s in EYE_SIDES:
                    ed = res.eyes[s]
                    if (
                        ed.status == REASON_PASSTHROUGH_NARROWING_LID
                        or (
                            obs.eyes
                            and s in obs.eyes
                            and obs.eyes[s].aperture_norm < cfg.selective_min_aperture_norm
                        )
                    ):
                        max_glint_boost_narrowing = max(
                            max_glint_boost_narrowing, ed.glint_max_boost_u8
                        )
                if not obs.geometry_trusted:
                    trust_fail_frames.append(frame_idx)
                if obs.eyes and min(
                    obs.eyes["image_left"].open_iris_confidence,
                    obs.eyes["image_right"].open_iris_confidence,
                ) < cfg.min_gaze_trust_confidence:
                    low_iris_conf_frames.append(frame_idx)
                if obs.head_pose is not None and obs.geometry_trusted:
                    canthus_errs.append(obs.head_pose.canthus_reproj_error_px)
                if raw_fit.valid:
                    gaze_reproj_errs.append(raw_fit.reproj_error_px)
                outside_changed_total += res.outside_eye_changed_pixels
                outside_max_diff = max(outside_max_diff, res.outside_eye_max_abs_diff)

            writer.stdin.close()
            rc = writer.wait()
            if rc != 0:
                raise EyeSurfaceError(f"ffmpeg encode failed with exit code {rc}")

        out_meta = probe_video_metadata(out_path)
        n_proc = len(observations)
        summary: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "mode": cfg.mode,
            "input_video": meta.to_dict(),
            "input_video_sha256": sha256_file(in_path),
            "output_video": out_meta.to_dict(),
            "output_video_sha256": sha256_file(out_path),
            "frames_processed": n_proc,
            "frames_applied": applied_count,
            "frames_retained_exact_pre_encode": exact_passthrough_count,
            "frames_retained_clean": retained_clean_count,
            "frames_repaired_selective": repaired_selective_count,
            "selective_fraction_repaired": float(applied_count) / max(1, n_proc),
            "repaired_frame_indices": repaired_frame_indices,
            "repaired_spans": _contiguous_spans(repaired_frame_indices),
            "frames_untrusted_geometry": len(trust_fail_frames),
            "untrusted_frame_indices": trust_fail_frames,
            "low_iris_confidence_frame_indices": low_iris_conf_frames,
            "status_counts": status_counts,
            "reason_code_counts": reason_code_counts,
            "pre_encode_outside_eye_changed_pixels_total": outside_changed_total,
            "pre_encode_outside_eye_max_abs_diff": outside_max_diff,
            "pre_encode_outside_eye_invariant_ok": outside_changed_total == 0,
            "timebase_preserved_ok": (
                out_meta.r_frame_rate == meta.r_frame_rate
                and out_meta.video_track_timescale == meta.video_track_timescale
                and out_meta.width == meta.width
                and out_meta.height == meta.height
                and out_meta.has_audio == meta.has_audio
            ),
            "mean_canthus_reproj_error_px": (
                float(np.mean(canthus_errs)) if canthus_errs else None
            ),
            "p95_canthus_reproj_error_px": (
                float(np.percentile(canthus_errs, 95)) if canthus_errs else None
            ),
            "mean_gaze_reproj_error_px": (
                float(np.mean(gaze_reproj_errs)) if gaze_reproj_errs else None
            ),
            "mean_inside_eye_abs_diff_u8": (
                float(np.mean(inside_diffs)) if inside_diffs else 0.0
            ),
            "mean_residual_area_fraction": (
                float(np.mean(residual_area_fracs)) if residual_area_fracs else 0.0
            ),
            "max_glint_boost_u8_repaired": int(max_glint_boost_repaired),
            "max_glint_boost_u8_narrowing": int(max_glint_boost_narrowing),
            "defect_baseline": (
                None if defect_baseline is None else defect_baseline.to_dict()
            ),
            "calibration": {
                "character_id": calibration.character_id,
                "character_revision": calibration.character_revision,
                "neutral_portrait_path": calibration.neutral_portrait_path,
                "neutral_portrait_sha256": calibration.neutral_portrait_sha256,
                "landmarker_sha256": calibration.landmarker_sha256,
                "metrics": calibration.calibration_metrics,
            },
            "frames_trace_jsonl": str(frames_jsonl_path),
            "dumped_inspection_frames": dumped_paths,
        }
        write_json(diag_dir / "diagnostics.json", summary)
        return summary

    if tracker is not None:
        return _run_with_tracker(tracker)

    with MediaPipeFaceTracker(
        landmarker_path,
        expected_sha256=EXPECTED_LANDMARKER_SHA256,
        verify_hash=cfg.verify_asset_hashes,
    ) as mp_tracker:
        return _run_with_tracker(mp_tracker)


def inspect_diagnostics(diagnostics_path: Path) -> dict[str, Any]:
    """Summarize a generated ``diagnostics.json`` and its paired ``frames.jsonl``."""
    diag_path = Path(diagnostics_path)
    if diag_path.is_dir():
        diag_path = diag_path / "diagnostics.json"
    summary = json.loads(diag_path.read_text(encoding="utf-8"))
    trace_path = Path(summary.get("frames_trace_jsonl", diag_path.parent / "frames.jsonl"))
    worst_inside: list[tuple[float, int, str]] = []
    smear_candidates: list[int] = []
    if trace_path.is_file():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            f_idx = int(rec["frame_index"])
            worst_inside.append(
                (
                    float(rec["inside_eye_mean_abs_diff"]),
                    f_idx,
                    str(rec["render_status"]),
                )
            )
            if (
                rec["render_applied"]
                and rec["analytic_gaze"]["source"] == "analytic_bridged"
            ):
                smear_candidates.append(f_idx)
    worst_inside.sort(reverse=True)
    return {
        "mode": summary["mode"],
        "frames_processed": summary["frames_processed"],
        "frames_applied": summary["frames_applied"],
        "frames_retained_exact_pre_encode": summary.get(
            "frames_retained_exact_pre_encode",
            summary["frames_processed"] - summary["frames_applied"],
        ),
        "frames_retained_clean": summary.get("frames_retained_clean", 0),
        "repaired_frame_indices": summary.get("repaired_frame_indices", []),
        "repaired_spans": summary.get("repaired_spans", []),
        "frames_untrusted_geometry": summary["frames_untrusted_geometry"],
        "status_counts": summary["status_counts"],
        "reason_code_counts": summary.get("reason_code_counts", {}),
        "pre_encode_outside_eye_invariant_ok": summary[
            "pre_encode_outside_eye_invariant_ok"
        ],
        "timebase_preserved_ok": summary["timebase_preserved_ok"],
        "mean_canthus_reproj_error_px": summary["mean_canthus_reproj_error_px"],
        "mean_residual_area_fraction": summary.get("mean_residual_area_fraction", 0.0),
        "max_glint_boost_u8_repaired": summary.get("max_glint_boost_u8_repaired", 0),
        "max_glint_boost_u8_narrowing": summary.get("max_glint_boost_u8_narrowing", 0),
        "bridged_while_visible_frames": smear_candidates,
        "top_changed_frames": [
            {"frame_index": idx, "mean_abs_diff_u8": diff, "status": st}
            for diff, idx, st in worst_inside[:10]
        ],
    }
