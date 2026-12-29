"""FLEX-1 Phase A preflight, bundled check, fitting comparison, and 25-cell grid runner.

Run from the repository root with the isolated overlay venv and GPU lock:
    flock v3/.gpu.lock v3/.local/flex1/.venv/bin/python -m v3.flex1.experiment --mode full

Preflight only (CPU, offline):
    python3 -m v3.flex1.experiment --preflight-only
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

from v3 import REPO_ROOT

from .contracts import (
    DEFAULT_CHARACTER_MANIFEST_PATH,
    DEFAULT_FLEX1_CHECKPOINT_PATH,
    DEFAULT_FLEX1_DINOV2_DIR,
    DEFAULT_FLEX1_REPO_DIR,
    DEFAULT_OUTPUT_DIR,
    DINOV2_LICENSE,
    DINOV2_REPO_ID,
    DINOV2_REVISION,
    FLEX1_BACKEND_NAME,
    FLEX1_CHECKPOINT_SHA256,
    FLEX1_CHECKPOINT_URL,
    FLEX1_MODEL_LABEL,
    FLEX1_REPO_COMMIT,
    FLEX1_REPO_LICENSE,
    FLEX1_REPO_URL,
    Flex1ContractError,
    run_flex1_preflight,
    safe_load_flex1_state_dict,
)
from .controls import (
    FLEX1_CONTROL_DIM,
    GRID_EXPRESSIONS,
    GRID_YAWS_DEG,
    IDENTITY_ROT_6D,
    STRESS_YAWS_DEG,
    Flex1Camera,
    Flex1ControlVector,
    PoseApplicationMode,
    build_calibrated_orbit_camera,
    euler_xyz_to_matrix_np,
    grid_cell_relpath,
    matrix_to_rotation_6d_np,
    verify_global_pose_applied_once,
)
from .fitting import Flex1FittingConfig, compute_image_metrics, fit_avatar_code
from .model import Dinov2RegFeatureExtractor, Flex1Model, prepare_camera_tensors
from .renderer import GsplatRenderer, RenderFrameResult, summarize_rgba_integrity
from .tracking import (
    Flex1PortraitInput,
    MediaPipeLandmarkObserver,
    align_approved_character_to_flex1,
    load_bundled_itw_sample,
    load_bundled_nersemble_sequence,
    measure_facial_metrics_from_landmarks,
)


def _save_rgba_png(path: Path, rgba_u8: np.ndarray) -> None:
    """Write 512x512 sRGB straight-alpha RGBA PNG (OpenCV expects BGRA)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if rgba_u8.ndim != 3 or rgba_u8.shape[2] != 4 or rgba_u8.dtype != np.uint8:
        raise Flex1ContractError(f"Expected uint8 (H, W, 4) RGBA, got {rgba_u8.shape} {rgba_u8.dtype}")
    bgra = cv2.cvtColor(rgba_u8, cv2.COLOR_RGBA2BGRA)
    if not cv2.imwrite(str(path), bgra):
        raise Flex1ContractError(f"Failed to write RGBA PNG: {path}")


def _save_rgb_png(path: Path, rgb_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), bgr):
        raise Flex1ContractError(f"Failed to write RGB PNG: {path}")


def _composite_rgba_on_checkerboard(rgba_u8: np.ndarray, tile: int = 16) -> np.ndarray:
    h, w = rgba_u8.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    checker = (((yy // tile) + (xx // tile)) % 2 == 0).astype(np.float32)
    bg = (210.0 + 35.0 * checker)[:, :, None]
    rgb = rgba_u8[:, :, :3].astype(np.float32)
    a = rgba_u8[:, :, 3:4].astype(np.float32) / 255.0
    out = rgb * a + bg * (1.0 - a)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _label_tile(rgb_u8: np.ndarray, text: str) -> np.ndarray:
    out = rgb_u8.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (20, 20, 20), -1)
    cv2.putText(
        out,
        text,
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return out


def _encode_mp4_h264(
    frames_rgb_u8: Sequence[np.ndarray],
    out_path: Path,
    fps: int = 30,
    audio_wav_path: Path | None = None,
) -> dict[str, Any]:
    """Encode RGB8 frames into a browser-compatible H.264 MP4 (optionally muxing unchanged WAV)."""
    if not frames_rgb_u8:
        raise Flex1ContractError("Cannot encode empty frame sequence")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb_u8[0].shape[:2]
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
    ]
    if audio_wav_path is not None and audio_wav_path.is_file():
        cmd.extend(["-i", str(audio_wav_path), "-c:a", "aac", "-b:a", "192k", "-shortest"])
    else:
        cmd.append("-an")
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
    )
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames_rgb_u8:
            proc.stdin.write(np.ascontiguousarray(fr).tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait(timeout=90)
    except Exception:
        proc.kill()
        raise
    if rc != 0:
        raise Flex1ContractError(f"ffmpeg failed (rc={rc}): {stderr[-500:]}")
    return {
        "path": str(out_path),
        "width": int(w),
        "height": int(h),
        "fps": int(fps),
        "frame_count": len(frames_rgb_u8),
        "audio_muxed": bool(audio_wav_path is not None and audio_wav_path.is_file()),
        "audio_source": str(audio_wav_path) if (audio_wav_path and audio_wav_path.is_file()) else None,
        "size_bytes": int(out_path.stat().st_size),
    }


def blend_semantic_to_flex1_control(
    controls: dict[str, float],
    selected_controls: dict[str, Flex1ControlVector],
) -> Flex1ControlVector:
    """Map V3 semantic control weights into a canonical-pose 135-D FLEX-1 control vector.

    Respects V3 acting priorities:
      - Lip seal suppresses jaw opening and smile/cheek offset.
      - Blink attenuates horizontal gaze.
      - Global pose (`R`, `t`, `neck`) stays canonical identity so camera owns head pose once.
    """
    n_arr = selected_controls["neutral"].to_array()
    out = n_arr.copy()

    seal_w = float(np.clip(controls.get("seal", 0.0) / 0.32, 0.0, 1.0))
    jaw_w = float(np.clip(controls.get("jaw", 0.0) * 1.35, 0.0, 1.0)) * (1.0 - 0.85 * seal_w)
    round_w = float(np.clip(controls.get("round", 0.0) * 1.6, 0.0, 1.0)) * (1.0 - 0.7 * seal_w)
    smile_w = float(
        np.clip(
            max(controls.get("spread", 0.0) * 1.1, controls.get("cheek", 0.0) * 1.1), 0.0, 1.0
        )
    ) * (1.0 - 0.8 * seal_w)
    blink_w = float(
        np.clip(0.5 * (controls.get("blink_l", 0.0) + controls.get("blink_r", 0.0)), 0.0, 1.0)
    )
    gaze_x = float(np.clip(controls.get("gaze_x", 0.0), -1.0, 1.0)) * (1.0 - blink_w)

    # Combine deltas linearly in 135-D control space around neutral
    out = out + seal_w * (selected_controls["seal"].to_array() - n_arr)
    out = out + jaw_w * (selected_controls["open"].to_array() - n_arr)
    out = out + round_w * (selected_controls["round"].to_array() - n_arr)
    out = out + smile_w * (selected_controls["smile"].to_array() - n_arr)
    out = out + blink_w * (selected_controls["blink"].to_array() - n_arr)
    if gaze_x > 0.0 and "gaze_right" in selected_controls:
        out = out + gaze_x * (selected_controls["gaze_right"].to_array() - n_arr)
    elif gaze_x < 0.0 and "gaze_left" in selected_controls:
        out = out + (-gaze_x) * (selected_controls["gaze_left"].to_array() - n_arr)

    return Flex1ControlVector.from_array(out).with_canonical_global_pose()


def _select_expression_controls(
    *,
    model: Flex1Model,
    renderer: GsplatRenderer,
    avatar_code: torch.Tensor,
    base_camera: Flex1Camera,
    repo_dir: Path,
    device: torch.device,
    observer: MediaPipeLandmarkObserver,
) -> tuple[dict[str, Flex1ControlVector], dict[str, Any]]:
    """Calibrate & verify 135-D FLEX-1 controls for neutral, blink, seal, open, round, smile, gaze.

    All selected controls have canonical global pose (`R=I, t=0, neck=I`) so global head
    rotation is applied exclusively once by the calibrated orbit camera.
    Candidates combine parametric single-axis 135-D sweeps and real Pixel3DMM-tracked
    NeRSemble expressions (stripped of global pose), scored objectively by MediaPipe
    landmarks on actual rendered outputs of this identity.
    """
    neutral = Flex1ControlVector.canonical_neutral()

    def _eval_ctrl(ctrl: Flex1ControlVector) -> tuple[dict[str, float] | None, RenderFrameResult]:
        c = ctrl.with_canonical_global_pose()
        with torch.no_grad():
            cloud = model.decode_gaussians_from_code(avatar_code, c.to_tensor(device=device))
            fr = renderer.render_frame(cloud, base_camera)
        lms, mat = observer.detect(fr.rgb_white_bg_u8)
        metrics = measure_facial_metrics_from_landmarks(lms, mat) if lms is not None else None
        return metrics, fr

    neutral_m, _ = _eval_ctrl(neutral)
    if neutral_m is None:
        raise Flex1ContractError("MediaPipe failed to detect face on neutral FLEX-1 render.")

    # 1. One-axis parametric sweeps to inspect exact FLEX-1 135-D sensitivity
    eyelid_sweep: list[dict[str, Any]] = []
    blink_best_ctrl = neutral
    blink_best_score = float("inf")
    for val in (-0.1, 0.0, 0.25, 0.50, 0.75, 1.00, 1.25):
        cand = Flex1ControlVector(
            exp=neutral.exp,
            left_eye_6d=neutral.left_eye_6d,
            right_eye_6d=neutral.right_eye_6d,
            eyelids=np.array([val, val], dtype=np.float32),
            neck_6d=IDENTITY_ROT_6D,
            jaw_6d=IDENTITY_ROT_6D,
            head_rot_6d=IDENTITY_ROT_6D,
            head_trans=np.zeros(3, dtype=np.float32),
        )
        m, _ = _eval_ctrl(cand)
        if m is not None:
            eyelid_sweep.append({"eyelid_val": val, **m})
            score = m["eye_aperture_norm"] + 0.5 * abs(m["lip_gap_norm"] - neutral_m["lip_gap_norm"])
            if val > 0.0 and score < blink_best_score:
                blink_best_score = score
                blink_best_ctrl = cand

    jaw_sweep: list[dict[str, Any]] = []
    open_best_ctrl = neutral
    open_best_err = float("inf")
    # Target natural conversational open vowel /a/ (~21% of outer eye span, not a 42% yawn)
    target_open_gap_norm = 0.215
    for jaw_deg in (0.0, 6.0, 10.0, 13.0, 16.0, 20.0, 24.0):
        jaw_mat = euler_xyz_to_matrix_np(math.radians(jaw_deg), 0.0, 0.0)
        cand = Flex1ControlVector(
            exp=neutral.exp,
            left_eye_6d=neutral.left_eye_6d,
            right_eye_6d=neutral.right_eye_6d,
            eyelids=neutral.eyelids,
            neck_6d=IDENTITY_ROT_6D,
            jaw_6d=matrix_to_rotation_6d_np(jaw_mat),
            head_rot_6d=IDENTITY_ROT_6D,
            head_trans=np.zeros(3, dtype=np.float32),
        )
        m, _ = _eval_ctrl(cand)
        if m is not None:
            jaw_sweep.append({"jaw_deg": jaw_deg, **m})
            eye_pen = max(0.0, neutral_m["eye_aperture_norm"] * 0.8 - m["eye_aperture_norm"]) * 2.0
            err = abs(m["lip_gap_norm"] - target_open_gap_norm) + eye_pen
            if jaw_deg > 0.0 and err < open_best_err:
                open_best_err = err
                open_best_ctrl = cand

    gaze_sweep: list[dict[str, Any]] = []
    gaze_cam_left_ctrl = neutral
    gaze_cam_left_val = neutral_m["pupil_dx_norm"]
    gaze_cam_right_ctrl = neutral
    gaze_cam_right_val = neutral_m["pupil_dx_norm"]
    for gaze_deg in (-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0):
        eye_mat = euler_xyz_to_matrix_np(0.0, math.radians(gaze_deg), 0.0)
        eye_6d = matrix_to_rotation_6d_np(eye_mat)
        cand = Flex1ControlVector(
            exp=neutral.exp,
            left_eye_6d=eye_6d,
            right_eye_6d=eye_6d,
            eyelids=neutral.eyelids,
            neck_6d=IDENTITY_ROT_6D,
            jaw_6d=IDENTITY_ROT_6D,
            head_rot_6d=IDENTITY_ROT_6D,
            head_trans=np.zeros(3, dtype=np.float32),
        )
        m, _ = _eval_ctrl(cand)
        if m is not None:
            gaze_sweep.append({"gaze_yaw_deg": gaze_deg, **m})
            if m["pupil_dx_norm"] < gaze_cam_left_val:
                gaze_cam_left_val = m["pupil_dx_norm"]
                gaze_cam_left_ctrl = cand
            if m["pupil_dx_norm"] > gaze_cam_right_val:
                gaze_cam_right_val = m["pupil_dx_norm"]
                gaze_cam_right_ctrl = cand

    # Asymmetric squint diagnostic (one eye narrowed via eyelid channel)
    asym_squint_ctrl = Flex1ControlVector(
        exp=neutral.exp,
        left_eye_6d=neutral.left_eye_6d,
        right_eye_6d=neutral.right_eye_6d,
        eyelids=np.array([0.65, 0.15], dtype=np.float32),
        neck_6d=IDENTITY_ROT_6D,
        jaw_6d=IDENTITY_ROT_6D,
        head_rot_6d=IDENTITY_ROT_6D,
        head_trans=np.zeros(3, dtype=np.float32),
    )

    # 2. Sample real Pixel3DMM-tracked NeRSemble expressions (global pose stripped!)
    # and clean eye/eyelid decoupling for oral grid targets.
    seal_best_ctrl = neutral
    seal_best_score = float("inf")
    round_best_ctrl = neutral
    round_best_score = -float("inf")
    smile_best_ctrl = neutral
    smile_best_score = -float("inf")
    candidate_sources: dict[str, str] = {
        "neutral": "canonical_neutral",
        "blink": "parametric_eyelid_sweep",
        "seal": "canonical_neutral_fallback",
        "open": "parametric_jaw_sweep",
        "round": "canonical_neutral_fallback",
        "smile": "canonical_neutral_fallback",
        "asym_squint": "parametric_eyelids_0.65_0.15",
        "gaze_left": "parametric_eye_6d_min_pupil_dx",
        "gaze_right": "parametric_eye_6d_max_pupil_dx",
    }

    def _with_neutral_eyes(c: Flex1ControlVector) -> Flex1ControlVector:
        return Flex1ControlVector(
            exp=c.exp,
            left_eye_6d=IDENTITY_ROT_6D,
            right_eye_6d=IDENTITY_ROT_6D,
            eyelids=neutral.eyelids,
            neck_6d=IDENTITY_ROT_6D,
            jaw_6d=c.jaw_6d,
            head_rot_6d=IDENTITY_ROT_6D,
            head_trans=np.zeros(3, dtype=np.float32),
        )

    def _scan_seq(
        seq_name: str, stride: int = 8, *, keep_neutral_eyes: bool = False
    ) -> list[tuple[int, Flex1ControlVector, dict[str, float]]]:
        try:
            seq = load_bundled_nersemble_sequence(seq_name, repo_dir=repo_dir)
        except Exception:
            return []
        hits: list[tuple[int, Flex1ControlVector, dict[str, float]]] = []
        for idx in range(0, len(seq), stride):
            c = seq[idx].with_canonical_global_pose()
            if keep_neutral_eyes:
                c = _with_neutral_eyes(c)
            m, _ = _eval_ctrl(c)
            if m is not None:
                hits.append((idx, c, m))
        return hits

    # Blink & gaze refinement from EXP-2-eyes (preserve neutral jaw/closed mouth)
    for idx, c, m in _scan_seq("EXP-2-eyes", stride=4, keep_neutral_eyes=False):
        if m["lip_gap_norm"] <= neutral_m["lip_gap_norm"] + 0.025:
            score = m["eye_aperture_norm"] + 0.5 * abs(m["lip_gap_norm"] - neutral_m["lip_gap_norm"])
            if score < blink_best_score:
                blink_best_score = score
                blink_best_ctrl = c
                candidate_sources["blink"] = f"nersemble_240:EXP-2-eyes:frame_{idx:05d}"
            # Also check clean eyes-only gaze transfer from EXP-2-eyes (canonical neutral mouth!)
            if m["eye_aperture_norm"] >= neutral_m["eye_aperture_norm"] * 0.78:
                eyes_only = Flex1ControlVector(
                    exp=neutral.exp,
                    left_eye_6d=c.left_eye_6d,
                    right_eye_6d=c.right_eye_6d,
                    eyelids=neutral.eyelids,
                    neck_6d=IDENTITY_ROT_6D,
                    jaw_6d=IDENTITY_ROT_6D,
                    head_rot_6d=IDENTITY_ROT_6D,
                    head_trans=np.zeros(3, dtype=np.float32),
                )
                me, _ = _eval_ctrl(eyes_only)
                if me is not None and me["eye_aperture_norm"] >= neutral_m["eye_aperture_norm"] * 0.8:
                    if me["pupil_dx_norm"] < gaze_cam_left_val:
                        gaze_cam_left_val = me["pupil_dx_norm"]
                        gaze_cam_left_ctrl = eyes_only
                        candidate_sources["gaze_left"] = f"nersemble_240:EXP-2-eyes:frame_{idx:05d}:eyes_only"
                    if me["pupil_dx_norm"] > gaze_cam_right_val:
                        gaze_cam_right_val = me["pupil_dx_norm"]
                        gaze_cam_right_ctrl = eyes_only
                        candidate_sources["gaze_right"] = f"nersemble_240:EXP-2-eyes:frame_{idx:05d}:eyes_only"

    # Seal (/m/) and Round (/u/) from EXP-4-lips & EXP-5-mouth with neutral open eyes
    for seq_name in ("EXP-4-lips", "EXP-5-mouth"):
        for idx, c, m in _scan_seq(seq_name, stride=6, keep_neutral_eyes=True):
            eye_ok = m["eye_aperture_norm"] >= neutral_m["eye_aperture_norm"] * 0.72
            if not eye_ok:
                continue
            seal_score = m["lip_gap_norm"] + 0.15 * max(
                0.0, m["mouth_width_norm"] - neutral_m["mouth_width_norm"]
            )
            if seal_score < seal_best_score:
                seal_best_score = seal_score
                seal_best_ctrl = c
                candidate_sources["seal"] = f"nersemble_240:{seq_name}:frame_{idx:05d}:neutral_eyes"

            width_narrowing = neutral_m["mouth_width_norm"] - m["mouth_width_norm"]
            if width_narrowing > 0.03 and 0.03 <= m["lip_gap_norm"] <= 0.18:
                round_score = width_narrowing + 0.6 * m["mouth_aspect_ratio"]
                if round_score > round_best_score:
                    round_best_score = round_score
                    round_best_ctrl = c
                    candidate_sources["round"] = f"nersemble_240:{seq_name}:frame_{idx:05d}:neutral_eyes"

    # Open vowel (/a/) from EXP-8-jaw-1 & EXP-5-mouth matching conversational target ~21.5%
    for seq_name in ("EXP-8-jaw-1", "EXP-5-mouth"):
        for idx, c, m in _scan_seq(seq_name, stride=8, keep_neutral_eyes=True):
            eye_ok = m["eye_aperture_norm"] >= neutral_m["eye_aperture_norm"] * 0.78
            if not eye_ok:
                continue
            if 0.16 <= m["lip_gap_norm"] <= 0.27:
                err = abs(m["lip_gap_norm"] - target_open_gap_norm)
                if err < open_best_err:
                    open_best_err = err
                    open_best_ctrl = c
                    candidate_sources["open"] = f"nersemble_240:{seq_name}:frame_{idx:05d}:neutral_eyes"

    # Broad smile with visible teeth from EMO-4-disgust+happy & EMO-1-shout+laugh
    for seq_name in ("EMO-4-disgust+happy", "EMO-1-shout+laugh"):
        for idx, c, m in _scan_seq(seq_name, stride=8, keep_neutral_eyes=False):
            width_gain = m["mouth_width_norm"] - neutral_m["mouth_width_norm"]
            if width_gain > 0.05 and 0.04 <= m["lip_gap_norm"] <= 0.22:
                score = width_gain + 0.4 * m["lip_gap_norm"]
                if score > smile_best_score:
                    smile_best_score = score
                    smile_best_ctrl = c
                    candidate_sources["smile"] = f"nersemble_240:{seq_name}:frame_{idx:05d}"

    selected = {
        "neutral": neutral.with_canonical_global_pose(),
        "blink": blink_best_ctrl.with_canonical_global_pose(),
        "seal": seal_best_ctrl.with_canonical_global_pose(),
        "open": open_best_ctrl.with_canonical_global_pose(),
        "round": round_best_ctrl.with_canonical_global_pose(),
        "smile": smile_best_ctrl.with_canonical_global_pose(),
        "asym_squint": asym_squint_ctrl.with_canonical_global_pose(),
        "gaze_left": gaze_cam_left_ctrl.with_canonical_global_pose(),
        "gaze_right": gaze_cam_right_ctrl.with_canonical_global_pose(),
    }

    realized: dict[str, Any] = {}
    for k, c in selected.items():
        m, _ = _eval_ctrl(c)
        realized[k] = {
            "source": candidate_sources[k],
            "jaw_angle_deg": round(c.jaw_angle_deg(), 3),
            "eyelids": [round(float(x), 4) for x in c.eyelids.tolist()],
            "exp_l2_norm": round(float(np.linalg.norm(c.exp)), 4),
            "head_rot_deg": round(c.head_pose_angle_deg(), 4),
            "neck_rot_deg": round(c.neck_angle_deg(), 4),
            "mediapipe_metrics": m,
        }

    return selected, {
        "eyelid_axis_sweep": eyelid_sweep,
        "jaw_axis_sweep": jaw_sweep,
        "gaze_axis_sweep": gaze_sweep,
        "selected_expressions": realized,
    }


def _verify_yaw_convention_and_code_pose(
    *,
    model: Flex1Model,
    renderer: GsplatRenderer,
    avatar_code: torch.Tensor,
    base_camera: Flex1Camera,
    device: torch.device,
    observer: MediaPipeLandmarkObserver,
) -> dict[str, Any]:
    """Empirically verify positive yaw = subject left toward camera right and code-pose effect."""
    neutral = Flex1ControlVector.canonical_neutral()
    cam_sweep: list[dict[str, Any]] = []
    for yaw in (-12, -6, 0, 6, 12):
        cam = build_calibrated_orbit_camera(yaw_deg=float(yaw), base_camera=base_camera)
        pose_check = verify_global_pose_applied_once(
            requested_yaw_deg=float(yaw),
            requested_pitch_deg=0.0,
            requested_roll_deg=0.0,
            camera=cam,
            base_camera=base_camera,
            control=neutral,
            mode=PoseApplicationMode.CAMERA_ORBIT_CANONICAL_CODE,
        )
        with torch.no_grad():
            cloud = model.decode_gaussians_from_code(avatar_code, neutral.to_tensor(device=device))
            fr = renderer.render_frame(cloud, cam)
        lms, mat = observer.detect(fr.rgb_white_bg_u8)
        m = measure_facial_metrics_from_landmarks(lms, mat) if lms is not None else None
        cam_sweep.append(
            {
                "yaw_deg": yaw,
                "pose_check": pose_check,
                "mediapipe": m,
                "alpha_mean": fr.alpha_stats["alpha_mean"],
            }
        )

    # Also test what varying expression_codes[126:132] (head_rot_6d) alone does with fixed camera
    code_pose_sweep: list[dict[str, Any]] = []
    for yaw in (-12, 0, 12):
        r_head = euler_xyz_to_matrix_np(0.0, math.radians(float(yaw)), 0.0)
        ctrl = Flex1ControlVector(
            exp=neutral.exp,
            left_eye_6d=neutral.left_eye_6d,
            right_eye_6d=neutral.right_eye_6d,
            eyelids=neutral.eyelids,
            neck_6d=IDENTITY_ROT_6D,
            jaw_6d=IDENTITY_ROT_6D,
            head_rot_6d=matrix_to_rotation_6d_np(r_head),
            head_trans=np.zeros(3, dtype=np.float32),
        )
        verify_global_pose_applied_once(
            requested_yaw_deg=float(yaw),
            requested_pitch_deg=0.0,
            requested_roll_deg=0.0,
            camera=base_camera,
            base_camera=base_camera,
            control=ctrl,
            mode=PoseApplicationMode.CODE_POSE_FIXED_CAMERA,
        )
        with torch.no_grad():
            cloud = model.decode_gaussians_from_code(avatar_code, ctrl.to_tensor(device=device))
            fr = renderer.render_frame(cloud, base_camera)
        lms, mat = observer.detect(fr.rgb_white_bg_u8)
        m = measure_facial_metrics_from_landmarks(lms, mat) if lms is not None else None
        code_pose_sweep.append({"code_head_yaw_deg": yaw, "mediapipe": m})

    m_neg = cam_sweep[0]["mediapipe"]
    m_pos = cam_sweep[-1]["mediapipe"]
    sign_ok = bool(
        m_neg is not None
        and m_pos is not None
        and m_pos["nose_dx_px"] > m_neg["nose_dx_px"] + 5.0
    )
    return {
        "camera_orbit_yaw_sweep": cam_sweep,
        "code_head_pose_only_sweep": code_pose_sweep,
        "positive_yaw_subject_left_camera_right_verified": sign_ok,
    }


def _build_turn_video_frames(
    *,
    model: Flex1Model,
    renderer: GsplatRenderer,
    avatar_code: torch.Tensor,
    base_camera: Flex1Camera,
    selected_controls: dict[str, Flex1ControlVector],
    device: torch.device,
    observer: MediaPipeLandmarkObserver,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Render a smooth 30 fps turn & expression motion sequence (fixed-expr yaw + expressions)."""
    frames: list[np.ndarray] = []
    telemetry: list[dict[str, Any]] = []
    neutral_arr = selected_controls["neutral"].to_array()

    def _lerp_ctrl(name_a: str, name_b: str, t: float) -> Flex1ControlVector:
        u = 0.5 - 0.5 * math.cos(math.pi * float(np.clip(t, 0.0, 1.0)))
        arr = (1.0 - u) * selected_controls[name_a].to_array() + u * selected_controls[name_b].to_array()
        return Flex1ControlVector.from_array(arr).with_canonical_global_pose()

    schedule: list[tuple[str, float, Flex1ControlVector]] = []
    for i in range(90):
        yaw = 12.0 * math.sin(2.0 * math.pi * i / 90.0)
        schedule.append(("fixed_neutral_yaw_12", yaw, selected_controls["neutral"]))
    for i in range(60):
        yaw = 20.0 * math.sin(2.0 * math.pi * i / 60.0)
        schedule.append(("stress_neutral_yaw_20", yaw, selected_controls["neutral"]))

    expr_beats = [
        ("blink", 20),
        ("gaze_right", 20),
        ("gaze_left", 20),
        ("open", 24),
        ("round", 24),
        ("seal", 20),
        ("smile", 32),
    ]
    for expr_name, n_f in expr_beats:
        for i in range(n_f):
            u = i / max(1, n_f - 1)
            weight = math.sin(math.pi * u)
            ctrl = _lerp_ctrl("neutral", expr_name, weight)
            yaw = 4.0 * math.sin(math.pi * u) if expr_name == "smile" else 0.0
            schedule.append((f"expr_{expr_name}", yaw, ctrl))

    for frame_idx, (seg, yaw_deg, ctrl) in enumerate(schedule):
        cam = build_calibrated_orbit_camera(yaw_deg=yaw_deg, base_camera=base_camera)
        verify_global_pose_applied_once(
            requested_yaw_deg=yaw_deg,
            requested_pitch_deg=0.0,
            requested_roll_deg=0.0,
            camera=cam,
            base_camera=base_camera,
            control=ctrl,
            mode=PoseApplicationMode.CAMERA_ORBIT_CANONICAL_CODE,
        )
        t0 = time.perf_counter()
        with torch.no_grad():
            cloud = model.decode_gaussians_from_code(avatar_code, ctrl.to_tensor(device=device))
            fr = renderer.render_frame(cloud, cam)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        frames.append(fr.rgb_white_bg_u8)

        row: dict[str, Any] = {
            "frame_idx": frame_idx,
            "segment": seg,
            "yaw_deg": round(yaw_deg, 3),
            "decode_render_ms": round(dt_ms, 3),
            "alpha_mean": round(fr.alpha_stats["alpha_mean"], 4),
            "ctrl_l2_from_neutral": round(float(np.linalg.norm(ctrl.to_array() - neutral_arr)), 4),
        }
        if frame_idx % 5 == 0:
            lms, mat = observer.detect(fr.rgb_white_bg_u8)
            if lms is not None:
                row["mediapipe"] = measure_facial_metrics_from_landmarks(lms, mat)
        telemetry.append(row)

    return frames, telemetry


def run_flex1_experiment(
    *,
    mode: str = "full",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    repo_dir: Path = DEFAULT_FLEX1_REPO_DIR,
    checkpoint_path: Path = DEFAULT_FLEX1_CHECKPOINT_PATH,
    dinov2_dir: Path = DEFAULT_FLEX1_DINOV2_DIR,
    manifest_path: Path = DEFAULT_CHARACTER_MANIFEST_PATH,
    bundled_person: str = "marble_sculpture",
    fit_steps_short: int = 50,
    fit_steps_long: int = 200,
    lambda_dino: float = 0.5,
    render_video: bool = True,
) -> dict[str, Any]:
    """Execute bounded FLEX-1 Phase A experiment and emit shared artifacts + run.json."""
    pf = run_flex1_preflight(
        repo_dir=repo_dir,
        checkpoint_path=checkpoint_path,
        dinov2_dir=dinov2_dir,
        manifest_path=manifest_path,
        expected_checkpoint_sha256=FLEX1_CHECKPOINT_SHA256,
    )
    if not pf.ok_for_inference:
        raise Flex1ContractError(f"FLEX-1 preflight failed: {pf.issues}")
    if mode in ("character", "full") and not pf.ok_for_character_trial:
        raise Flex1ContractError(f"Character preflight failed: {pf.issues}")
    if not torch.cuda.is_available():
        raise Flex1ContractError("CUDA GPU required for gsplat FLEX-1 trial.")

    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    template_obj = repo_dir / "assets/gghead_template.obj"

    # 1. Safe tensor-only checkpoint load + strict state_dict validation
    t_load0 = time.perf_counter()
    state_dict, ckpt_audit = safe_load_flex1_state_dict(
        checkpoint_path, expected_sha256=FLEX1_CHECKPOINT_SHA256
    )
    model = Flex1Model(template_obj_path=template_obj, use_bfloat16=False)
    model.load_verified_state_dict(state_dict)
    del state_dict
    model.eval().to(device)
    load_model_s = time.perf_counter() - t_load0

    dino = Dinov2RegFeatureExtractor(dinov2_dir, verify=True).eval().to(device)
    renderer = GsplatRenderer()

    torch.cuda.synchronize(device)
    vram_loaded_mib = float(torch.cuda.memory_allocated(device)) / (1024.0 * 1024.0)

    def _encode_portrait(portrait: Flex1PortraitInput) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_t = (
            torch.from_numpy(portrait.rgb_masked_white_512)
            .to(device=device, dtype=torch.float32)
            .permute(2, 0, 1)
            .unsqueeze(0)
            / 255.0
        )  # [1, 3, 512, 512]
        with torch.no_grad():
            feat = dino.extract_patch_grid(img_t, resolution=224, enable_grad=False).unsqueeze(1)
            c2w, k_norm = prepare_camera_tensors(portrait.input_camera, device)
            code = model.encode_identity(img_t.unsqueeze(1), feat, c2w, k_norm)
        return code, img_t, feat

    # 2. Bundled ITW sanity test (marble_sculpture)
    bundled_report: dict[str, Any] | None = None
    if mode in ("bundled", "full"):
        bundled = load_bundled_itw_sample(bundled_person, repo_dir=repo_dir)
        code_b, img_b, _ = _encode_portrait(bundled)
        with torch.no_grad():
            cloud_b = model.decode_gaussians_from_code(
                code_b, bundled.input_control.to_tensor(device=device)
            )
            fr_b = renderer.render_frame(cloud_b, bundled.input_camera)
            pred_b = (
                torch.from_numpy(fr_b.rgb_white_bg_u8)
                .to(device=device, dtype=torch.float32)
                .permute(2, 0, 1)
                .unsqueeze(0)
                / 255.0
            )
            b_metrics = compute_image_metrics(pred_b, img_b)

        bundled_dir = output_dir / "bundled_sanity"
        _save_rgb_png(bundled_dir / f"{bundled_person}_input.png", bundled.rgb_masked_white_512)
        _save_rgba_png(bundled_dir / f"{bundled_person}_stock_rgba.png", fr_b.rgba_straight_u8)
        _save_rgb_png(bundled_dir / f"{bundled_person}_stock_white.png", fr_b.rgb_white_bg_u8)

        # Also test +/-12 deg yaw on bundled person
        b_yaw_tiles = [_label_tile(bundled.rgb_masked_white_512, f"input:{bundled_person}")]
        for y in (-12, 0, 12):
            cam_y = build_calibrated_orbit_camera(yaw_deg=float(y), base_camera=bundled.input_camera)
            with torch.no_grad():
                cloud_y = model.decode_gaussians_from_code(
                    code_b, Flex1ControlVector.canonical_neutral().to_tensor(device=device)
                )
                fr_y = renderer.render_frame(cloud_y, cam_y)
            b_yaw_tiles.append(_label_tile(fr_y.rgb_white_bg_u8, f"stock yaw {y:+03d}"))
        _save_rgb_png(bundled_dir / f"{bundled_person}_compare.png", np.concatenate(b_yaw_tiles, axis=1))

        bundled_report = {
            "person": bundled_person,
            "tracking_method": bundled.tracking_method,
            "stock_frontal_metrics": b_metrics,
            "alpha_stats": fr_b.alpha_stats,
            "true_alpha_available": fr_b.true_alpha_available,
            "artifacts": {
                "input": str(bundled_dir / f"{bundled_person}_input.png"),
                "stock_rgba": str(bundled_dir / f"{bundled_person}_stock_rgba.png"),
                "compare": str(bundled_dir / f"{bundled_person}_compare.png"),
            },
        }
        del code_b, img_b, cloud_b

    # 3. Approved fictional adult character trial
    char_report: dict[str, Any] = {}
    if mode in ("character", "full"):
        with MediaPipeLandmarkObserver() as observer:
            # First pass with manifest anchors to obtain 512 crop, then refine with MediaPipe 14-pt PnP!
            prelim = align_approved_character_to_flex1(manifest_path=manifest_path, repo_root=REPO_ROOT)
            mp_lms, _ = observer.detect(prelim.rgb_masked_white_512)
            portrait = align_approved_character_to_flex1(
                manifest_path=manifest_path,
                repo_root=REPO_ROOT,
                mediapipe_landmarks_512=mp_lms,
            )
            _save_rgb_png(output_dir / "source_aligned_512_white.png", portrait.rgb_masked_white_512)

            # Stock feed-forward encode + decode (WITH encoder loaded)
            t_enc0 = time.perf_counter()
            stock_code, target_bchw, dino_feat = _encode_portrait(portrait)
            torch.cuda.synchronize(device)
            encode_ms = (time.perf_counter() - t_enc0) * 1000.0

            neutral_ctrl = Flex1ControlVector.canonical_neutral()
            c2w_t, k_norm_t = prepare_camera_tensors(portrait.input_camera, device)
            with torch.no_grad():
                cloud_stock_ff, code_check = model.forward_stock(
                    target_bchw.unsqueeze(1),
                    dino_feat,
                    c2w_t,
                    k_norm_t,
                    neutral_ctrl.to_tensor(device=device),
                )
                fr_stock_ff = renderer.render_frame(cloud_stock_ff, portrait.input_camera)

            # 4. Bounded latent fitting (0 -> 50 -> 200 steps, model weights frozen, optimize_expression_code=False)
            fit_cfg = Flex1FittingConfig(
                steps=fit_steps_long,
                lambda_dino=lambda_dino,
                lambda_sam=0.0,
                optimize_expression_code=False,
            )
            fit_res, fit_snaps = fit_avatar_code(
                model=model,
                renderer=renderer,
                initial_avatar_code=stock_code,
                target_rgb_white_bchw=target_bchw,
                input_camera=portrait.input_camera,
                input_control=neutral_ctrl,
                config=fit_cfg,
                dino_extractor=dino,
                checkpoint_steps=(fit_steps_short, fit_steps_long),
            )
            code_fit_short = fit_snaps[fit_steps_short]
            code_fit_long = fit_snaps[fit_steps_long]

            # Save fitted avatar codes locally under ignored v3/.local/flex1/avatar_codes/
            codes_dir = REPO_ROOT / "v3/.local/flex1/avatar_codes"
            codes_dir.mkdir(parents=True, exist_ok=True)
            np.save(codes_dir / f"{portrait.name}_stock.npy", stock_code.detach().cpu().numpy())
            np.save(codes_dir / f"{portrait.name}_fit{fit_steps_short}.npy", code_fit_short.detach().cpu().numpy())
            np.save(codes_dir / f"{portrait.name}_fit{fit_steps_long}.npy", code_fit_long.detach().cpu().numpy())

            # 5. Unload image encoder & DINOv2 completely, then verify exact numerical parity!
            removed_encoder_params = model.unload_encoder()
            del dino, dino_feat
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            vram_cached_only_mib = float(torch.cuda.memory_allocated(device)) / (1024.0 * 1024.0)

            with torch.no_grad():
                cloud_cached_ff = model.decode_gaussians_from_code(
                    stock_code, neutral_ctrl.to_tensor(device=device)
                )
                fr_cached_ff = renderer.render_frame(cloud_cached_ff, portrait.input_camera)

            parity = {
                "encoder_loaded_after_unload": bool(model.encoder_loaded),
                "removed_encoder_params": int(removed_encoder_params),
                "avatar_code_max_abs_diff": float((stock_code - code_check).abs().max().item()),
                "gaussian_means_max_abs_diff": float(
                    (cloud_stock_ff.means - cloud_cached_ff.means).abs().max().item()
                ),
                "gaussian_scales_max_abs_diff": float(
                    (cloud_stock_ff.scales - cloud_cached_ff.scales).abs().max().item()
                ),
                "gaussian_shs_max_abs_diff": float(
                    (cloud_stock_ff.shs - cloud_cached_ff.shs).abs().max().item()
                ),
                "gaussian_opacities_max_abs_diff": float(
                    (cloud_stock_ff.opacities - cloud_cached_ff.opacities).abs().max().item()
                ),
                "rgba_u8_max_abs_diff": int(
                    np.max(
                        np.abs(
                            fr_stock_ff.rgba_straight_u8.astype(np.int16)
                            - fr_cached_ff.rgba_straight_u8.astype(np.int16)
                        )
                    )
                ),
                "alpha_f32_max_abs_diff": float(
                    np.max(np.abs(fr_stock_ff.alpha_f32 - fr_cached_ff.alpha_f32))
                ),
                "vram_encoder_loaded_mib": round(vram_loaded_mib, 2),
                "vram_encoder_unloaded_mib": round(vram_cached_only_mib, 2),
            }

            # Evaluate 50-step vs 200-step frontal metrics and pick best code for grid
            def _eval_code_metrics(code_t: torch.Tensor) -> tuple[dict[str, float], RenderFrameResult]:
                with torch.no_grad():
                    cl = model.decode_gaussians_from_code(code_t, neutral_ctrl.to_tensor(device=device))
                    fr = renderer.render_frame(cl, portrait.input_camera)
                    pr = (
                        torch.from_numpy(fr.rgb_white_bg_u8)
                        .to(device=device, dtype=torch.float32)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        / 255.0
                    )
                return compute_image_metrics(pr, target_bchw), fr

            metrics_stock, _ = _eval_code_metrics(stock_code)
            metrics_fit50, _ = _eval_code_metrics(code_fit_short)
            metrics_fit200, _ = _eval_code_metrics(code_fit_long)

            # Save fitting comparison sheet (frontal + -12 + +12)
            fit_rows: list[np.ndarray] = []
            for yaw in (0, -12, 12):
                cam_y = build_calibrated_orbit_camera(yaw_deg=float(yaw), base_camera=portrait.input_camera)
                tiles = [
                    _label_tile(
                        portrait.rgb_masked_white_512 if yaw == 0 else np.full((512, 512, 3), 240, np.uint8),
                        f"target yaw {yaw:+03d}" if yaw == 0 else f"novel yaw {yaw:+03d}",
                    )
                ]
                for lbl, cd in (
                    ("stock_ff", stock_code),
                    (f"fit_{fit_steps_short}", code_fit_short),
                    (f"fit_{fit_steps_long}", code_fit_long),
                ):
                    with torch.no_grad():
                        cl = model.decode_gaussians_from_code(cd, neutral_ctrl.to_tensor(device=device))
                        fr = renderer.render_frame(cl, cam_y)
                    tiles.append(_label_tile(fr.rgb_white_bg_u8, f"{lbl} yaw {yaw:+03d}"))
                fit_rows.append(np.concatenate(tiles, axis=1))
            _save_rgb_png(output_dir / "compare_stock_vs_fitted.png", np.concatenate(fit_rows, axis=0))

            # Select fitted-200 code (or fitted-50 if higher SSIM) for grid & stress sweep
            selected_code_label = f"fitted_{fit_steps_long}"
            active_code = code_fit_long
            if metrics_fit50["ssim"] > metrics_fit200["ssim"] + 0.005:
                selected_code_label = f"fitted_{fit_steps_short}"
                active_code = code_fit_short

            # 6. Verify yaw sign convention & global pose applied once
            yaw_verification = _verify_yaw_convention_and_code_pose(
                model=model,
                renderer=renderer,
                avatar_code=active_code,
                base_camera=portrait.input_camera,
                device=device,
                observer=observer,
            )

            # 7. Calibrate & verify 135-D expression controls (neutral, blink, seal, open, round, smile, gaze)
            selected_controls, expr_calibration = _select_expression_controls(
                model=model,
                renderer=renderer,
                avatar_code=active_code,
                base_camera=portrait.input_camera,
                repo_dir=repo_dir,
                device=device,
                observer=observer,
            )

            # 8. Render the exact 25-cell shared artifact grid (512x512 straight-alpha RGBA)
            with torch.no_grad():
                for _ in range(3):
                    _cl = model.decode_gaussians_from_code(
                        active_code, neutral_ctrl.to_tensor(device=device)
                    )
                    renderer.render_frame(_cl, portrait.input_camera)
                torch.cuda.synchronize(device)

            grid_entries: list[dict[str, Any]] = []
            grid_times_ms: list[float] = []
            sheet_rows_white: list[np.ndarray] = []
            sheet_rows_checker: list[np.ndarray] = []

            for expr_name in GRID_EXPRESSIONS:
                ctrl = selected_controls[expr_name]
                row_white: list[np.ndarray] = []
                row_checker: list[np.ndarray] = []
                for yaw in GRID_YAWS_DEG:
                    cam = build_calibrated_orbit_camera(
                        yaw_deg=float(yaw), base_camera=portrait.input_camera
                    )
                    verify_global_pose_applied_once(
                        requested_yaw_deg=float(yaw),
                        requested_pitch_deg=0.0,
                        requested_roll_deg=0.0,
                        camera=cam,
                        base_camera=portrait.input_camera,
                        control=ctrl,
                        mode=PoseApplicationMode.CAMERA_ORBIT_CANONICAL_CODE,
                    )
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        cl = model.decode_gaussians_from_code(active_code, ctrl.to_tensor(device=device))
                        fr = renderer.render_frame(cl, cam)
                    torch.cuda.synchronize(device)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    grid_times_ms.append(dt_ms)

                    rel = grid_cell_relpath(expr_name, yaw)
                    out_png = output_dir / rel
                    _save_rgba_png(out_png, fr.rgba_straight_u8)

                    lms, mat = observer.detect(fr.rgb_white_bg_u8)
                    mp_m = measure_facial_metrics_from_landmarks(lms, mat) if lms is not None else None
                    grid_entries.append(
                        {
                            "expression": expr_name,
                            "yaw_deg": yaw,
                            "path": rel,
                            "decode_render_ms": round(dt_ms, 3),
                            "rgba_integrity": summarize_rgba_integrity(fr.rgba_straight_u8),
                            "alpha_stats": fr.alpha_stats,
                            "mediapipe": mp_m,
                        }
                    )
                    row_white.append(_label_tile(fr.rgb_white_bg_u8, f"{expr_name} {yaw:+03d}"))
                    row_checker.append(
                        _label_tile(
                            _composite_rgba_on_checkerboard(fr.rgba_straight_u8),
                            f"{expr_name} {yaw:+03d} (alpha)",
                        )
                    )
                sheet_rows_white.append(np.concatenate(row_white, axis=1))
                sheet_rows_checker.append(np.concatenate(row_checker, axis=1))

            _save_rgb_png(output_dir / "grid_contact_sheet_white.png", np.concatenate(sheet_rows_white, axis=0))
            _save_rgb_png(
                output_dir / "grid_contact_sheet_alpha.png", np.concatenate(sheet_rows_checker, axis=0)
            )

            # 9. Stress yaw sweep (-20..+20 deg) + eyes/smile/teeth diagnostic strip
            stress_tiles: list[np.ndarray] = []
            stress_entries: list[dict[str, Any]] = []
            for yaw in STRESS_YAWS_DEG:
                cam = build_calibrated_orbit_camera(yaw_deg=float(yaw), base_camera=portrait.input_camera)
                with torch.no_grad():
                    cl = model.decode_gaussians_from_code(active_code, neutral_ctrl.to_tensor(device=device))
                    fr = renderer.render_frame(cl, cam)
                out_s = output_dir / "stress_yaw" / f"yaw_{yaw:+03d}.png"
                _save_rgba_png(out_s, fr.rgba_straight_u8)
                lms, mat = observer.detect(fr.rgb_white_bg_u8)
                stress_entries.append(
                    {
                        "yaw_deg": yaw,
                        "path": f"stress_yaw/yaw_{yaw:+03d}.png",
                        "alpha_mean": round(fr.alpha_stats["alpha_mean"], 4),
                        "mediapipe": measure_facial_metrics_from_landmarks(lms, mat)
                        if lms is not None
                        else None,
                    }
                )
                stress_tiles.append(_label_tile(fr.rgb_white_bg_u8, f"stress {yaw:+03d}"))
            _save_rgb_png(output_dir / "stress_yaw_strip.png", np.concatenate(stress_tiles, axis=1))

            diag_tiles: list[np.ndarray] = []
            for dname in ("neutral", "gaze_left", "gaze_right", "asym_squint", "blink", "open", "smile"):
                with torch.no_grad():
                    cl_d = model.decode_gaussians_from_code(
                        active_code, selected_controls[dname].to_tensor(device=device)
                    )
                    fr_d = renderer.render_frame(cl_d, portrait.input_camera)
                diag_tiles.append(_label_tile(fr_d.rgb_white_bg_u8, dname))
                if dname == "smile":
                    _save_rgba_png(output_dir / "diagnostic_smile_yaw_+00.png", fr_d.rgba_straight_u8)
            _save_rgb_png(output_dir / "diagnostic_eyes_teeth_strip.png", np.concatenate(diag_tiles, axis=1))

            # 10. Optional BF16 autocast timing vs FP32 parity check (30 warm cached frames)
            model.use_bfloat16 = True
            bf16_times_ms: list[float] = []
            with torch.no_grad():
                for _ in range(3):
                    _cl_b = model.decode_gaussians_from_code(active_code, neutral_ctrl.to_tensor(device=device))
                    renderer.render_frame(_cl_b, portrait.input_camera)
                torch.cuda.synchronize(device)
                for _ in range(30):
                    t0 = time.perf_counter()
                    cl_b = model.decode_gaussians_from_code(active_code, neutral_ctrl.to_tensor(device=device))
                    fr_b = renderer.render_frame(cl_b, portrait.input_camera)
                    torch.cuda.synchronize(device)
                    bf16_times_ms.append((time.perf_counter() - t0) * 1000.0)
            model.use_bfloat16 = False
            with torch.no_grad():
                cl_f32 = model.decode_gaussians_from_code(active_code, neutral_ctrl.to_tensor(device=device))
                fr_f32 = renderer.render_frame(cl_f32, portrait.input_camera)
            bf16_rgb_mae = float(
                np.mean(
                    np.abs(
                        fr_b.rgb_white_bg_u8.astype(np.float32) - fr_f32.rgb_white_bg_u8.astype(np.float32)
                    )
                )
            )

            # 11. Optional turn.mp4 motion showcase + Voice B take.mp4 (if master.wav present)
            video_info: dict[str, Any] | None = None
            turn_telemetry_summary: dict[str, Any] | None = None
            take_video_info: dict[str, Any] | None = None
            take_telemetry_summary: dict[str, Any] | None = None
            if render_video:
                turn_frames, turn_tel = _build_turn_video_frames(
                    model=model,
                    renderer=renderer,
                    avatar_code=active_code,
                    base_camera=portrait.input_camera,
                    selected_controls=selected_controls,
                    device=device,
                    observer=observer,
                )
                video_info = _encode_mp4_h264(turn_frames, output_dir / "turn.mp4", fps=30)
                turn_ms = [r["decode_render_ms"] for r in turn_tel]
                neutral_lip_gaps = [
                    r["mediapipe"]["lip_gap_norm"]
                    for r in turn_tel
                    if r["segment"] == "fixed_neutral_yaw_12" and "mediapipe" in r
                ]
                turn_telemetry_summary = {
                    "frame_count": len(turn_tel),
                    "decode_render_ms_p50": round(float(np.percentile(turn_ms, 50)), 3),
                    "decode_render_ms_p95": round(float(np.percentile(turn_ms, 95)), 3),
                    "decode_render_ms_max": round(float(np.max(turn_ms)), 3),
                    "fixed_neutral_yaw12_lip_gap_norm_min": round(float(min(neutral_lip_gaps)), 4)
                    if neutral_lip_gaps
                    else None,
                    "fixed_neutral_yaw12_lip_gap_norm_max": round(float(max(neutral_lip_gaps)), 4)
                    if neutral_lip_gaps
                    else None,
                }

                voice_b_wav = REPO_ROOT / "v3/artifacts/expressive_b/master.wav"
                if voice_b_wav.is_file():
                    from v3.motion.directed import build_take as build_voice_b_take

                    b_states = build_voice_b_take(expressive=True)
                    take_frames: list[np.ndarray] = []
                    take_ms: list[float] = []
                    take_gaps: list[float] = []
                    for idx_b, st in enumerate(b_states):
                        cam_b = build_calibrated_orbit_camera(
                            yaw_deg=float(st.yaw_deg),
                            pitch_deg=float(st.pitch_deg),
                            roll_deg=float(st.roll_deg),
                            base_camera=portrait.input_camera,
                        )
                        ctrl_b = blend_semantic_to_flex1_control(st.controls, selected_controls)
                        verify_global_pose_applied_once(
                            requested_yaw_deg=float(st.yaw_deg),
                            requested_pitch_deg=float(st.pitch_deg),
                            requested_roll_deg=float(st.roll_deg),
                            camera=cam_b,
                            base_camera=portrait.input_camera,
                            control=ctrl_b,
                            mode=PoseApplicationMode.CAMERA_ORBIT_CANONICAL_CODE,
                        )
                        t0 = time.perf_counter()
                        with torch.no_grad():
                            cl_b = model.decode_gaussians_from_code(
                                active_code, ctrl_b.to_tensor(device=device)
                            )
                            fr_b = renderer.render_frame(cl_b, cam_b)
                        torch.cuda.synchronize(device)
                        take_ms.append((time.perf_counter() - t0) * 1000.0)
                        take_frames.append(fr_b.rgb_white_bg_u8)
                        if idx_b % 4 == 0:
                            lms_b, mat_b = observer.detect(fr_b.rgb_white_bg_u8)
                            if lms_b is not None:
                                take_gaps.append(
                                    measure_facial_metrics_from_landmarks(lms_b, mat_b)["lip_gap_norm"]
                                )
                    take_video_info = _encode_mp4_h264(
                        take_frames, output_dir / "take.mp4", fps=30, audio_wav_path=voice_b_wav
                    )
                    take_telemetry_summary = {
                        "frame_count": len(take_frames),
                        "decode_render_ms_p50": round(float(np.percentile(take_ms, 50)), 3),
                        "decode_render_ms_p95": round(float(np.percentile(take_ms, 95)), 3),
                        "lip_gap_norm_p05": round(float(np.percentile(take_gaps, 5)), 4)
                        if take_gaps
                        else None,
                        "lip_gap_norm_p95": round(float(np.percentile(take_gaps, 95)), 4)
                        if take_gaps
                        else None,
                        "lip_gap_norm_max": round(float(np.max(take_gaps)), 4)
                        if take_gaps
                        else None,
                    }

            peak_cached_alloc_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            peak_cached_res_mib = float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0)

            char_report = {
                "character_id": portrait.metadata["character_id"],
                "character_revision": portrait.metadata["character_revision"],
                "source_portrait_sha256": portrait.metadata["source_portrait_sha256"],
                "subject_matte_sha256": portrait.metadata["subject_matte_sha256"],
                "tracking_method": portrait.tracking_method,
                "alignment_metadata": portrait.metadata,
                "reprojection_error_px": portrait.reprojection_error_px,
                "selected_identity_code": selected_code_label,
                "stock_vs_cached_parity": parity,
                "fitting": {
                    "loss_variant_label": fit_res.loss_variant_label,
                    "optimize_expression_code": fit_cfg.optimize_expression_code,
                    "steps_short": fit_steps_short,
                    "steps_long": fit_steps_long,
                    "wall_time_200_s": round(fit_res.wall_time_s, 3),
                    "peak_cuda_allocated_mib": round(fit_res.peak_cuda_allocated_mib or 0.0, 2),
                    "peak_cuda_reserved_mib": round(fit_res.peak_cuda_reserved_mib or 0.0, 2),
                    "stock_frontal_metrics": metrics_stock,
                    "fitted_short_frontal_metrics": metrics_fit50,
                    "fitted_long_frontal_metrics": metrics_fit200,
                    "history": fit_res.history,
                },
                "yaw_and_pose_verification": yaw_verification,
                "expression_calibration": expr_calibration,
                "grid_cells": grid_entries,
                "stress_yaw": stress_entries,
                "turn_video": video_info,
                "turn_telemetry": turn_telemetry_summary,
                "voice_b_take_video": take_video_info,
                "voice_b_take_telemetry": take_telemetry_summary,
                "timing_boundaries": {
                    "scope": "isolated_gpu_cached_decode_plus_gsplat_rasterize_512x512_excluding_720p_compose_nvenc_and_tts_coload",
                    "model_load_s": round(load_model_s, 3),
                    "single_view_encode_ms": round(encode_ms, 3),
                    "cached_fp32_decode_render_ms_p50": round(float(np.percentile(grid_times_ms, 50)), 3),
                    "cached_fp32_decode_render_ms_p95": round(float(np.percentile(grid_times_ms, 95)), 3),
                    "cached_fp32_decode_render_ms_max": round(float(np.max(grid_times_ms)), 3),
                    "cached_bf16_decode_render_ms_p50": round(float(np.percentile(bf16_times_ms, 50)), 3),
                    "cached_bf16_decode_render_ms_p95": round(float(np.percentile(bf16_times_ms, 95)), 3),
                    "cached_bf16_vs_fp32_rgb_mae_u8": round(bf16_rgb_mae, 4),
                    "peak_cached_cuda_allocated_mib": round(peak_cached_alloc_mib, 2),
                    "peak_cached_cuda_reserved_mib": round(peak_cached_res_mib, 2),
                },
            }

    run_json: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "backend": FLEX1_BACKEND_NAME,
        "model_label": FLEX1_MODEL_LABEL,
        "revision": {
            "flexavatar_repo": FLEX1_REPO_URL,
            "flexavatar_commit": FLEX1_REPO_COMMIT,
            "flexavatar_license": FLEX1_REPO_LICENSE,
            "checkpoint_url": FLEX1_CHECKPOINT_URL,
            "checkpoint_sha256": ckpt_audit["sha256"],
            "checkpoint_size_bytes": ckpt_audit["size_bytes"],
            "checkpoint_pickle_globals": ckpt_audit["unique_globals"],
            "dinov2_repo": DINOV2_REPO_ID,
            "dinov2_revision": DINOV2_REVISION,
            "dinov2_license": DINOV2_LICENSE,
        },
        "character_revision": char_report.get("character_revision"),
        "dimensions": {
            "width": 512,
            "height": 512,
            "channels": 4,
            "format": "sRGB_uint8_straight_alpha_RGBA",
            "gaussian_count": int(model._gaussian_decoder.num_gaussians),
            "control_dim": FLEX1_CONTROL_DIM,
        },
        "pose_convention": {
            "frame": "right_handed_head_centric_flame_world_opencv_camera",
            "yaw_positive": "subject_left_camera_right",
            "pitch_positive": "chin_down",
            "roll_positive": "clockwise_in_image",
            "global_pose_applied_once": True,
            "pose_owner": PoseApplicationMode.CAMERA_ORBIT_CANONICAL_CODE.value,
            "grid_filename_pattern": "grid/{expr}/yaw_{yaw:+03d}.png",
            "grid_expressions": list(GRID_EXPRESSIONS),
            "grid_yaws_deg": list(GRID_YAWS_DEG),
        },
        "frame_count": {
            "grid_cells": len(char_report.get("grid_cells", [])),
            "stress_yaw_cells": len(char_report.get("stress_yaw", [])),
            "turn_video_frames": (char_report.get("turn_video") or {}).get("frame_count", 0),
            "voice_b_take_frames": (char_report.get("voice_b_take_video") or {}).get("frame_count", 0),
        },
        "evidence_class": "measured_model_bounded_trial_human_review_open",
        "trace_kind": "measured",
        "runtime_provenance": {
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device),
            "gpu_total_mib": round(
                float(torch.cuda.get_device_properties(device).total_memory) / (1024.0 * 1024.0), 1
            ),
            "offline_env": {
                "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
                "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
            },
        },
        "true_alpha_available": True,
        "bundled_sanity": bundled_report,
        "character_trial": char_report,
        "limitations": [
            "Kirschstein et al. FLEX-1 (CC BY-NC 4.0) is evaluated here; no Peng et al. FlexAvatar++ inference checkpoint was verified.",
            "Full Pixel3DMM tracking on custom portraits requires MPI FLAME registration (FLAME2020/FLAME2023) plus pytorch3d/nvdiffrast; approved character alignment used the labeled FLAME-free template_pnp_gghead_fallback against pinned assets/gghead_template.obj.",
            "Latent fitting omitted SAMLoss (no separate SAM checkpoint provisioned) and ran the labeled reduced_loss_l1_ssim_dino_no_sam variant with optimize_expression_code=False.",
            "Timings cover isolated 512x512 GPU decode + gsplat rasterization only; 720p whole-shot composition, NVENC, TTS co-load, and live browser playback remain unmeasured open gates.",
            "No human visual gate is closed by this run; inspect rendered grids and turn.mp4 directly.",
        ],
        "timing_boundaries": char_report.get("timing_boundaries", {}),
    }

    (output_dir / "run.json").write_text(json.dumps(run_json, indent=2) + "\n", encoding="utf-8")
    return run_json


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V3 Kirschstein FLEX-1 Phase A bounded trial runner")
    p.add_argument("--preflight-only", action="store_true", help="Run offline preflight checks only")
    p.add_argument(
        "--mode",
        choices=("bundled", "character", "full"),
        default="full",
        help="Which trial stages to execute",
    )
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--repo-dir", type=Path, default=DEFAULT_FLEX1_REPO_DIR)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_FLEX1_CHECKPOINT_PATH)
    p.add_argument("--dinov2-dir", type=Path, default=DEFAULT_FLEX1_DINOV2_DIR)
    p.add_argument("--manifest", type=Path, default=DEFAULT_CHARACTER_MANIFEST_PATH)
    p.add_argument("--bundled-person", type=str, default="marble_sculpture")
    p.add_argument("--fit-steps-short", type=int, default=50)
    p.add_argument("--fit-steps-long", type=int, default=200)
    p.add_argument("--lambda-dino", type=float, default=0.5)
    p.add_argument("--no-video", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.preflight_only:
        rep = run_flex1_preflight(
            repo_dir=args.repo_dir,
            checkpoint_path=args.checkpoint,
            dinov2_dir=args.dinov2_dir,
            manifest_path=args.manifest,
        )
        print(json.dumps(rep.to_dict(), indent=2))
        return 0 if rep.ok_for_character_trial else 2

    res = run_flex1_experiment(
        mode=args.mode,
        output_dir=args.out_dir,
        repo_dir=args.repo_dir,
        checkpoint_path=args.checkpoint,
        dinov2_dir=args.dinov2_dir,
        manifest_path=args.manifest,
        bundled_person=args.bundled_person,
        fit_steps_short=args.fit_steps_short,
        fit_steps_long=args.fit_steps_long,
        lambda_dino=args.lambda_dino,
        render_video=not args.no_video,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "output_dir": str(args.out_dir),
                "run_json": str(args.out_dir / "run.json"),
                "checkpoint_sha256": res["revision"]["checkpoint_sha256"],
                "grid_cells": res["frame_count"]["grid_cells"],
                "timing_boundaries": res["timing_boundaries"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
