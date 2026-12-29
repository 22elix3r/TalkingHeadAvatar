"""CLI preflight and full GPU experiment runner for V3 UIKA stock vs cached evaluation.

Usage:
  # Offline preflight check (CPU, no GPU required):
  python3 -m v3.uika.experiment --preflight-only

  # Full GPU experiment (serialized under v3/.gpu.lock):
  flock v3/.gpu.lock v3/.local/uika/.venv/bin/python -m v3.uika.experiment --run
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file as safetensors_load_file

from . import (
    FLAME_W_MOUTH_OBJ_SHA256,
    GRID_EXPRESSIONS,
    GRID_YAWS_DEG,
    STRESS_YAWS_DEG,
    UIKA_CHECKPOINT_SHA256,
    UIKA_CHECKPOINT_SIZE_BYTES,
    UIKA_CODE_COMMIT,
    UIKA_DEFAULT_EXPR_DIM,
    UIKA_DEFAULT_SHAPE_DIM,
    UIKA_DEFAULT_UV_MAP_SIZE,
    UIKA_HF_REVISION,
)
from .character import PreparedCharacterInput, load_approved_character_for_uika
from .expressions import (
    CHIN_INDEX,
    FlameExpressionPreset,
    NOSE_TIP_INDEX,
    build_grid_expression_presets,
)
from .geometry import (
    CanonicalGaussians,
    FlameSkinningEngine,
    PoseMode,
    check_alpha_compositing_consistency,
    make_frontal_camera,
    premultiplied_to_straight_rgba,
    project_points_pinhole,
    yaw_pitch_roll_deg_to_axis_angle,
)
from .model_runtime import (
    CachedHeadMetadata,
    CachedUIKARenderer,
    GaussianRasterizer3DGS,
    SafeUIKAReconstructionModel,
    compute_parity_metrics,
    load_canonical_gaussian_cache,
    load_verified_flame_engine_from_checkpoint,
    make_runtime_provenance_record,
    save_canonical_gaussian_cache,
    unload_cuda_module,
)
from .safety import (
    UIKASafetyError,
    load_obj_faces,
    validate_flame_basis_tensors,
    verify_file_sha256,
    verify_uika_checkpoint,
)


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = DEFAULT_REPO_ROOT / "v3" / "character" / "manifest.json"
DEFAULT_LOCAL_ROOT = DEFAULT_REPO_ROOT / "v3" / ".local" / "uika"
DEFAULT_OUT_DIR = DEFAULT_REPO_ROOT / "v3" / "artifacts" / "gaussian" / "uika"
DEFAULT_MP_TASK = (
    DEFAULT_REPO_ROOT / "v3" / ".local" / "r1" / "portrait-tools" / "face_landmarker.task"
)


def _git_head(repo_dir: Path) -> str | None:
    if not (repo_dir / ".git").exists():
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out
    except Exception:
        return None


def _check_rasterizer_available() -> tuple[bool, str]:
    try:
        import diff_gaussian_rasterization  # type: ignore[import-not-found]

        return True, str(getattr(diff_gaussian_rasterization, "__file__", "installed"))
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _disk_free_gib(path: Path) -> float:
    usage = shutil.disk_usage(path if path.exists() else path.parent)
    return float(usage.free / (1024**3))


def run_preflight(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    manifest_path: Path = DEFAULT_MANIFEST,
    local_root: Path = DEFAULT_LOCAL_ROOT,
    verify_full_checkpoint_hash: bool = True,
) -> dict[str, Any]:
    """Run non-destructive preflight checks across code, weights, FLAME basis, character, and stack."""
    uika_src = local_root / "src" / "UIKA"
    diff_gs_src = local_root / "src" / "diff-gaussian-rasterization"
    ckpt_path = local_root / "model_zoo" / "uika" / "uika.safetensors"
    flame_obj = local_root / "model_zoo" / "human_parametric_models" / "flame_w_mouth.obj"

    checks: dict[str, Any] = {
        "disk_free_gib": round(_disk_free_gib(local_root), 3),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
    }
    blockers: list[str] = []

    # 1. Pinned upstream UIKA source
    uika_head = _git_head(uika_src)
    checks["uika_source"] = {
        "path": str(uika_src),
        "present": uika_src.is_dir(),
        "head": uika_head,
        "expected_commit": UIKA_CODE_COMMIT,
        "commit_matches": uika_head == UIKA_CODE_COMMIT,
    }
    if uika_head != UIKA_CODE_COMMIT:
        blockers.append(
            f"ant-research/UIKA commit mismatch or missing: got {uika_head!r}, "
            f"expected {UIKA_CODE_COMMIT}"
        )

    # 2. Optional diff-gaussian-rasterization source & import
    diff_gs_head = _git_head(diff_gs_src)
    rast_ok, rast_detail = _check_rasterizer_available()
    checks["diff_gaussian_rasterization"] = {
        "src_path": str(diff_gs_src),
        "src_head": diff_gs_head,
        "importable": rast_ok,
        "detail": rast_detail,
    }
    if not rast_ok:
        blockers.append(f"diff_gaussian_rasterization not importable: {rast_detail}")

    # 3. Template OBJ mesh (plain-text, zero pickle)
    if flame_obj.is_file():
        try:
            obj_info = verify_file_sha256(
                flame_obj, FLAME_W_MOUTH_OBJ_SHA256, label="flame_w_mouth.obj"
            )
            faces, n_v, n_vt = load_obj_faces(flame_obj)
            checks["flame_template_obj"] = {
                **obj_info,
                "num_verts": n_v,
                "num_uvs": n_vt,
                "num_faces": int(faces.shape[0]),
            }
        except Exception as exc:
            checks["flame_template_obj"] = {"ok": False, "error": str(exc)}
            blockers.append(f"flame_w_mouth.obj validation failed: {exc}")
    else:
        checks["flame_template_obj"] = {"ok": False, "path": str(flame_obj)}
        blockers.append(f"Missing flame_w_mouth.obj at {flame_obj}")

    # 4. Pinned uika.safetensors checkpoint + embedded FLAME 2023 basis
    if ckpt_path.is_file():
        try:
            if verify_full_checkpoint_hash:
                ckpt_info = verify_uika_checkpoint(
                    ckpt_path,
                    expected_sha256=UIKA_CHECKPOINT_SHA256,
                    expected_size_bytes=UIKA_CHECKPOINT_SIZE_BYTES,
                )
            else:
                from .safety import read_safetensors_header, validate_uika_safetensors_header

                header = read_safetensors_header(ckpt_path)
                ckpt_info = {
                    "path": str(ckpt_path),
                    "size_bytes": ckpt_path.stat().st_size,
                    "hash_verified": False,
                    **validate_uika_safetensors_header(header),
                }
            _, basis_audit, _ = load_verified_flame_engine_from_checkpoint(
                ckpt_path,
                flame_obj_path=flame_obj if flame_obj.is_file() else None,
                verify_hash=False,
            )
            checks["checkpoint"] = ckpt_info
            checks["flame_basis_audit"] = {
                "num_verts": basis_audit.num_verts,
                "shape_dim": basis_audit.shape_dim,
                "expr_dim": basis_audit.expr_dim,
                "num_joints": basis_audit.num_joints,
                "uv_resolution": basis_audit.uv_resolution,
                "valid_gaussians": basis_audit.valid_gaussians,
                "parents": basis_audit.parents,
                "jaw_weight_verts": basis_audit.jaw_weight_verts,
                "jaw_weight_max": round(basis_audit.jaw_weight_max, 5),
                "lbs_row_sum_max_err": basis_audit.lbs_row_sum_max_err,
                "bary_row_sum_max_err": basis_audit.bary_row_sum_max_err,
                "basis_sha256": basis_audit.basis_sha256,
                "pickle_executed": False,
            }
        except Exception as exc:
            checks["checkpoint"] = {"ok": False, "path": str(ckpt_path), "error": str(exc)}
            blockers.append(f"uika.safetensors validation failed: {exc}")
    else:
        part_path = ckpt_path.with_suffix(".safetensors.part")
        part_bytes = part_path.stat().st_size if part_path.is_file() else 0
        checks["checkpoint"] = {
            "ok": False,
            "path": str(ckpt_path),
            "partial_bytes": part_bytes,
            "expected_bytes": UIKA_CHECKPOINT_SIZE_BYTES,
        }
        blockers.append(f"Missing verified uika.safetensors at {ckpt_path}")

    # 5. Approved V3 fictional character pack (crop + matte, no VGGHead/StyleMatte required)
    try:
        char_inp = load_approved_character_for_uika(manifest_path, repo_root=repo_root)
        checks["character"] = {
            "ok": True,
            "character_id": char_inp.character_id,
            "character_revision": char_inp.character_revision,
            "source_image_sha256": char_inp.source_image_sha256,
            "source_matte_sha256": char_inp.source_matte_sha256,
            "crop_bbox_xyxy": list(char_inp.crop_bbox_xyxy),
            "fg_fraction": round(float((char_inp.mask_tensor > 0.5).float().mean().item()), 4),
            "uses_external_detector_or_matte": False,
        }
    except Exception as exc:
        checks["character"] = {"ok": False, "error": str(exc)}
        blockers.append(f"Approved character pack check failed: {exc}")

    checks["ready_for_gpu_run"] = len(blockers) == 0
    checks["blockers"] = blockers
    return checks


def _build_flame_batch(
    *,
    preset: FlameExpressionPreset,
    yaws_deg: Sequence[float],
    pitches_deg: Sequence[float] | None = None,
    rolls_deg: Sequence[float] | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    n = len(yaws_deg)
    pitches = list(pitches_deg) if pitches_deg is not None else [0.0] * n
    rolls = list(rolls_deg) if rolls_deg is not None else [0.0] * n
    rotations = torch.stack(
        [
            yaw_pitch_roll_deg_to_axis_angle(y, p, r)
            for y, p, r in zip(yaws_deg, pitches, rolls)
        ],
        dim=0,
    ).to(device=device, dtype=torch.float32)

    p_tensors = preset.to_tensors(device=device)
    return {
        "betas": torch.zeros((1, UIKA_DEFAULT_SHAPE_DIM), dtype=torch.float32, device=device),
        "expr": p_tensors["expr"].unsqueeze(0).repeat(n, 1),
        "rotation": rotations,
        "neck_pose": p_tensors["neck_pose"].unsqueeze(0).repeat(n, 1),
        "jaw_pose": p_tensors["jaw_pose"].unsqueeze(0).repeat(n, 1),
        "eyes_pose": p_tensors["eyes_pose"].unsqueeze(0).repeat(n, 1),
        "translation": torch.zeros((n, 3), dtype=torch.float32, device=device),
    }


def _save_rgba_png(path: Path, rgba_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba_u8).save(path, format="PNG")


def _save_rgb_png(path: Path, rgb_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_u8).save(path, format="PNG")


def _composite_rgba_over_gray(rgba_u8: np.ndarray, bg_level: int = 224) -> np.ndarray:
    rgb = rgba_u8[:, :, :3].astype(np.float32)
    alpha = rgba_u8[:, :, 3:4].astype(np.float32) / 255.0
    comp = rgb * alpha + float(bg_level) * (1.0 - alpha)
    return np.clip(np.rint(comp), 0, 255).astype(np.uint8)


def _compute_roi_diff_stats(
    rgb_a: np.ndarray,
    mask_a: np.ndarray,
    rgb_b: np.ndarray,
    mask_b: np.ndarray,
    roi_mask: np.ndarray | None = None,
) -> dict[str, float]:
    diff_rgb = np.abs(rgb_a.astype(np.float32) - rgb_b.astype(np.float32))
    diff_msk = np.abs(mask_a.astype(np.float32) - mask_b.astype(np.float32))
    if roi_mask is not None and np.any(roi_mask):
        sel_rgb = diff_rgb[roi_mask]
        sel_msk = diff_msk[roi_mask]
    else:
        sel_rgb = diff_rgb.reshape(-1, 3)
        sel_msk = diff_msk.reshape(-1)
    mse = float(np.mean(sel_rgb**2))
    psnr = float("inf") if mse == 0.0 else float(10.0 * math.log10(1.0 / mse))
    return {
        "rgb_mae": float(np.mean(sel_rgb)),
        "rgb_p95": float(np.percentile(sel_rgb, 95)),
        "rgb_max": float(np.max(sel_rgb)),
        "rgb_psnr_db": psnr,
        "alpha_mae": float(np.mean(sel_msk)),
        "alpha_max": float(np.max(sel_msk)),
    }


def _make_box_mask(h: int, w: int, pts_xy: np.ndarray, pad: int = 24) -> np.ndarray:
    mask = np.zeros((h, w), dtype=bool)
    x0 = max(0, int(np.floor(pts_xy[:, 0].min())) - pad)
    x1 = min(w, int(np.ceil(pts_xy[:, 0].max())) + pad)
    y0 = max(0, int(np.floor(pts_xy[:, 1].min())) - pad)
    y1 = min(h, int(np.ceil(pts_xy[:, 1].max())) + pad)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = True
    return mask


def _measure_mediapipe_landmarks(
    rgb_u8: np.ndarray,
    *,
    landmarker: Any | None,
) -> dict[str, Any] | None:
    if landmarker is None:
        return None
    import mediapipe as mp

    h, w = rgb_u8.shape[:2]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_u8))
    res = landmarker.detect(mp_img)
    if not res.face_landmarks:
        return None
    lms = res.face_landmarks[0]

    def _pt(idx: int) -> np.ndarray:
        return np.array([lms[idx].x * w, lms[idx].y * h], dtype=np.float64)

    p33, p263 = _pt(33), _pt(263)
    eye_span = float(np.linalg.norm(p263 - p33))
    eye_mid = 0.5 * (p33 + p263)
    nose = _pt(1)
    chin = _pt(152)
    lip_top, lip_bot = _pt(13), _pt(14)
    corner_l, corner_r = _pt(61), _pt(291)

    # MediaPipe eye lids: right eye (viewer-left) 159/145, left eye (viewer-right) 386/374
    eye_gap_l = float(np.linalg.norm(_pt(159) - _pt(145)))
    eye_gap_r = float(np.linalg.norm(_pt(386) - _pt(374)))
    lip_gap = float(np.linalg.norm(lip_bot - lip_top))
    mouth_width = float(np.linalg.norm(corner_r - corner_l))

    return {
        "eye_span_px": round(eye_span, 3),
        "eye_mid_xy": [round(float(eye_mid[0]), 2), round(float(eye_mid[1]), 2)],
        "nose_xy": [round(float(nose[0]), 2), round(float(nose[1]), 2)],
        "chin_xy": [round(float(chin[0]), 2), round(float(chin[1]), 2)],
        "mouth_corners_xy": [
            [round(float(corner_l[0]), 2), round(float(corner_l[1]), 2)],
            [round(float(corner_r[0]), 2), round(float(corner_r[1]), 2)],
        ],
        "lip_gap_px": round(lip_gap, 3),
        "lip_gap_pct_eye_span": round(100.0 * lip_gap / max(eye_span, 1e-6), 3),
        "mouth_width_px": round(mouth_width, 3),
        "mouth_width_pct_eye_span": round(100.0 * mouth_width / max(eye_span, 1e-6), 3),
        "eye_aperture_mean_px": round(0.5 * (eye_gap_l + eye_gap_r), 3),
        "eye_aperture_pct_eye_span": round(
            100.0 * 0.5 * (eye_gap_l + eye_gap_r) / max(eye_span, 1e-6), 3
        ),
    }


def _init_mediapipe_landmarker(task_path: Path) -> Any | None:
    if not task_path.is_file():
        return None
    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        return mp_vision.FaceLandmarker.create_from_options(opts)
    except Exception:
        return None


def compute_fixed_expression_yaw_drift(
    per_yaw_rows: Sequence[dict[str, Any]],
    *,
    mediapipe_key: str = "mediapipe_cov_corrected",
) -> dict[str, Any]:
    """Compare observed 2D landmark motion across yaw against 3D FLAME projected rigid motion.

    Subtracts the yaw=0 anatomical offset between MediaPipe and FLAME definitions so
    perspective foreshortening is NOT penalized as drift.
    """
    by_yaw = {int(r["yaw_deg"]): r for r in per_yaw_rows if r.get(mediapipe_key) is not None}
    if 0 not in by_yaw or len(by_yaw) < 2:
        return {"available": False, "reason": "insufficient_mediapipe_detections"}

    def _rel_vectors(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mp = row[mediapipe_key]
        obs_nose = np.asarray(mp["nose_xy"], dtype=np.float64)
        obs_chin = np.asarray(mp["chin_xy"], dtype=np.float64)
        obs_c0 = np.asarray(mp["mouth_corners_xy"][0], dtype=np.float64)
        obs_c1 = np.asarray(mp["mouth_corners_xy"][1], dtype=np.float64)
        obs_mouth_mid = 0.5 * (obs_c0 + obs_c1)

        proj_nose = np.asarray(row["projected_nose_xy"], dtype=np.float64)
        proj_chin = np.asarray(row["projected_chin_xy"], dtype=np.float64)
        proj_c0 = np.asarray(row["projected_mouth_corners_xy"][0], dtype=np.float64)
        proj_c1 = np.asarray(row["projected_mouth_corners_xy"][1], dtype=np.float64)
        proj_mouth_mid = 0.5 * (proj_c0 + proj_c1)

        return (
            obs_mouth_mid - obs_nose,
            proj_mouth_mid - proj_nose,
            obs_chin - obs_nose,
            proj_chin - proj_nose,
        )

    obs_m0, proj_m0, obs_c0, proj_c0 = _rel_vectors(by_yaw[0])
    lip_gaps_pct: list[float] = []
    mouth_res_px: list[float] = []
    chin_res_px: list[float] = []
    per_yaw_out: dict[str, dict[str, float]] = {}

    for yaw in sorted(by_yaw.keys()):
        if abs(yaw) > 12:
            continue
        row = by_yaw[yaw]
        obs_m, proj_m, obs_c, proj_c = _rel_vectors(row)
        # Residual between observed motion delta and 3D FLAME rigid projection delta
        dm = float(np.linalg.norm((obs_m - obs_m0) - (proj_m - proj_m0)))
        dc = float(np.linalg.norm((obs_c - obs_c0) - (proj_c - proj_c0)))
        gap_pct = float(row[mediapipe_key]["lip_gap_pct_eye_span"])
        lip_gaps_pct.append(gap_pct)
        if yaw != 0:
            mouth_res_px.append(dm)
            chin_res_px.append(dc)
        per_yaw_out[f"{yaw:+03d}"] = {
            "mouth_mid_vs_flame_residual_px": round(dm, 3),
            "chin_vs_flame_residual_px": round(dc, 3),
            "lip_gap_pct_eye_span": round(gap_pct, 3),
        }

    return {
        "available": True,
        "yaws_measured_deg": sorted(y for y in by_yaw if abs(y) <= 12),
        "mouth_mid_residual_mean_px": round(float(np.mean(mouth_res_px)), 3) if mouth_res_px else 0.0,
        "mouth_mid_residual_max_px": round(float(np.max(mouth_res_px)), 3) if mouth_res_px else 0.0,
        "chin_residual_mean_px": round(float(np.mean(chin_res_px)), 3) if chin_res_px else 0.0,
        "chin_residual_max_px": round(float(np.max(chin_res_px)), 3) if chin_res_px else 0.0,
        "lip_gap_pct_range_across_yaw": round(float(max(lip_gaps_pct) - min(lip_gaps_pct)), 3)
        if lip_gaps_pct
        else 0.0,
        "per_yaw": per_yaw_out,
    }


def _encode_mp4_ffmpeg(frames_rgb_u8: Sequence[np.ndarray], out_mp4: Path, *, fps: int = 30) -> None:
    if not frames_rgb_u8:
        raise ValueError("Cannot encode empty frame sequence")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb_u8[0].shape[:2]
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames_rgb_u8:
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ret} encoding {out_mp4}")


def _add_label_bar(img_rgb: np.ndarray, text: str) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    bar_h = 28
    canvas = np.full((h + bar_h, w, 3), 24, dtype=np.uint8)
    canvas[bar_h:, :, :] = img_rgb
    cv2.putText(
        canvas,
        text,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def run_gpu_experiment(
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    manifest_path: Path = DEFAULT_MANIFEST,
    local_root: Path = DEFAULT_LOCAL_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    render_size: int = 512,
    crop_scale: float = 1.12,
    camera_distance: float = 0.80,
    camera_focal_px: float = 1295.0,
    camera_look_at_y: float = -0.006,
    grid_pose_mode: PoseMode = "covariance_corrected_pose",
    extra_ref_images: Sequence[tuple[Path, Path]] = (),
    render_turn_mp4: bool = True,
) -> dict[str, Any]:
    """Execute the full verified UIKA stock vs cached and pose-diagnosis GPU experiment."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for --run (use --preflight-only on CPU).")
    device = torch.device("cuda:0")

    preflight = run_preflight(
        repo_root=repo_root,
        manifest_path=manifest_path,
        local_root=local_root,
        verify_full_checkpoint_hash=True,
    )
    if not preflight["ready_for_gpu_run"]:
        raise UIKASafetyError(f"Preflight failed: {preflight['blockers']}")

    uika_src = local_root / "src" / "UIKA"
    diff_gs_src = local_root / "src" / "diff-gaussian-rasterization"
    ckpt_path = local_root / "model_zoo" / "uika" / "uika.safetensors"
    flame_obj = local_root / "model_zoo" / "human_parametric_models" / "flame_w_mouth.obj"
    cache_path = local_root / "cache" / f"{preflight['character']['character_revision']}_canonical_gs.safetensors"
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    # 1. Prepare verified approved character input (and optional extra views if explicitly supplied)
    char_inp: PreparedCharacterInput = load_approved_character_for_uika(
        manifest_path,
        repo_root=repo_root,
        crop_scale=crop_scale,
        source_size=512,
        patch_size=16,
        mask_threshold=0.7,
        background_color=1.0,
    )
    _save_rgb_png(diag_dir / "character_input_preview.png", char_inp.preview_rgb_u8)

    ref_images_list = [char_inp.image_tensor]
    ref_masks_list = [char_inp.mask_tensor]
    input_view_records = [
        {
            "role": "approved_frontal_source",
            "image_path": char_inp.source_image_path,
            "image_sha256": char_inp.source_image_sha256,
            "matte_path": char_inp.source_matte_path,
            "matte_sha256": char_inp.source_matte_sha256,
            "crop_bbox_xyxy": list(char_inp.crop_bbox_xyxy),
        }
    ]
    if extra_ref_images:
        from .character import preprocess_crop_and_matte_for_uika
        from .safety import sha256_file

        for img_p, msk_p in extra_ref_images:
            rgb_u8 = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
            msk_raw = cv2.imread(str(msk_p), cv2.IMREAD_UNCHANGED)
            if msk_raw is None:
                raise UIKASafetyError(f"Failed to read extra matte: {msk_p}")
            if msk_raw.ndim == 3:
                msk_raw = msk_raw[:, :, 0]
            msk_f32 = msk_raw.astype(np.float32) / (65535.0 if msk_raw.dtype == np.uint16 else 255.0)
            img_t, msk_t, _, _ = preprocess_crop_and_matte_for_uika(
                rgb_u8.astype(np.float32) / 255.0,
                msk_f32,
                source_size=512,
                patch_size=16,
                mask_threshold=0.7,
                background_color=1.0,
            )
            ref_images_list.append(img_t)
            ref_masks_list.append(msk_t)
            input_view_records.append(
                {
                    "role": "auxiliary_generated_view",
                    "image_path": str(img_p),
                    "image_sha256": sha256_file(img_p),
                    "matte_path": str(msk_p),
                    "matte_sha256": sha256_file(msk_p),
                }
            )

    ref_images = torch.cat(ref_images_list, dim=1)  # [1, V, 3, 512, 512]
    ref_masks = torch.cat(ref_masks_list, dim=1)    # [1, V, 1, 512, 512]

    # 2. Load full verified UIKA checkpoint onto GPU for offline reconstruction + stock parity
    faces, _, _ = load_obj_faces(flame_obj)
    full_state = safetensors_load_file(str(ckpt_path), device="cpu")
    flame_buffers = {k: v for k, v in full_state.items() if k.startswith("renderer.flame_model.")}
    basis_audit = validate_flame_basis_tensors(flame_buffers, faces=faces)

    torch.cuda.init()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t_load0 = time.perf_counter()
    recon_model = SafeUIKAReconstructionModel(
        uika_repo_root=uika_src,
        flame_buffers=flame_buffers,
        faces=faces,
    )
    load_counts = recon_model.load_verified_safetensors(full_state)
    del full_state
    recon_model = recon_model.to(device).eval()
    torch.cuda.synchronize(device)
    model_load_s = time.perf_counter() - t_load0

    # Fit FLAME 2023 landmark-grounded expression presets directly from verified FLAME basis
    presets = build_grid_expression_presets(recon_model.flame_engine)

    # Consistent frontal camera matching UIKA's motion convention
    c2w_front, intr_front = make_frontal_camera(
        render_size=render_size,
        distance=camera_distance,
        focal_px=camera_focal_px,
        look_at=(0.0, camera_look_at_y, 0.0),
    )

    # 3. Offline reconstruction (timed & peak VRAM measured!)
    ref_images_gpu = ref_images.to(device=device, dtype=torch.float32)
    ref_masks_gpu = ref_masks.to(device=device, dtype=torch.float32)

    torch.cuda.synchronize(device)
    t_recon0 = time.perf_counter()
    cano_gs_gpu: CanonicalGaussians = recon_model.reconstruct_canonical_head(
        ref_images_gpu, ref_masks_gpu
    )
    torch.cuda.synchronize(device)
    offline_recon_ms = (time.perf_counter() - t_recon0) * 1000.0
    offline_peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024**2))
    offline_peak_reserved_mib = float(torch.cuda.max_memory_reserved(device) / (1024**2))

    # Persist canonical head cache as pure safetensors
    cache_meta = CachedHeadMetadata(
        backend="uika_canonical_3dgs",
        uika_code_commit=UIKA_CODE_COMMIT,
        uika_hf_revision=UIKA_HF_REVISION,
        checkpoint_sha256=UIKA_CHECKPOINT_SHA256,
        basis_sha256=basis_audit.basis_sha256,
        character_id=char_inp.character_id,
        character_revision=char_inp.character_revision,
        source_image_sha256=char_inp.source_image_sha256,
        source_matte_sha256=char_inp.source_matte_sha256,
        num_gaussians=int(cano_gs_gpu.xyz.shape[0]),
        uv_attr_map_size=UIKA_DEFAULT_UV_MAP_SIZE,
        shape_param_dim=UIKA_DEFAULT_SHAPE_DIM,
        expr_param_dim=UIKA_DEFAULT_EXPR_DIM,
    )
    save_canonical_gaussian_cache(cache_path, cano_gs_gpu, cache_meta)

    # 4. Stock UIKA pass on 3 diagnostic frames (neutral yaw 0, neutral yaw +12, open yaw -12).
    # Measure BOTH:
    #   (a) in-memory stock render using the exact canonical Gaussians saved to cache
    #       (isolates cache serialization + reconstruction-unload parity), and
    #   (b) a fresh full stock reconstruction pass (like ModelUIKA.forward() per chunk,
    #       capturing CUDA index_add_ scatter nondeterminism + stock compute cost).
    rasterizer = GaussianRasterizer3DGS()
    parity_specs = [
        ("neutral_yaw+00", presets["neutral"], 0.0),
        ("neutral_yaw+12", presets["neutral"], 12.0),
        ("open_yaw-12", presets["open"], -12.0),
    ]
    parity_yaws = [s[2] for s in parity_specs]
    parity_flame = {
        "betas": torch.zeros((1, UIKA_DEFAULT_SHAPE_DIM), dtype=torch.float32, device=device),
        "expr": torch.stack([s[1].to_tensors(device)["expr"] for s in parity_specs], dim=0),
        "rotation": torch.stack(
            [yaw_pitch_roll_deg_to_axis_angle(y) for y in parity_yaws], dim=0
        ).to(device),
        "neck_pose": torch.zeros((len(parity_specs), 3), dtype=torch.float32, device=device),
        "jaw_pose": torch.stack([s[1].to_tensors(device)["jaw_pose"] for s in parity_specs], dim=0),
        "eyes_pose": torch.zeros((len(parity_specs), 6), dtype=torch.float32, device=device),
        "translation": torch.zeros((len(parity_specs), 3), dtype=torch.float32, device=device),
    }
    parity_c2ws = c2w_front.unsqueeze(0).repeat(len(parity_specs), 1, 1).to(device)
    parity_intrs = intr_front.unsqueeze(0).repeat(len(parity_specs), 1, 1).to(device)

    in_mem_renderer = CachedUIKARenderer(
        flame_engine=recon_model.flame_engine,
        cano_gs=cano_gs_gpu,
        rasterizer=rasterizer,
        device=device,
    )
    in_mem_white = in_mem_renderer.render_sequence(
        flame_data=parity_flame,
        c2ws=parity_c2ws,
        intrinsics=parity_intrs,
        height=render_size,
        width=render_size,
        background_color=(1.0, 1.0, 1.0),
        pose_mode="original_pose",
    )
    in_mem_black = in_mem_renderer.render_sequence(
        flame_data=parity_flame,
        c2ws=parity_c2ws,
        intrinsics=parity_intrs,
        height=render_size,
        width=render_size,
        background_color=(0.0, 0.0, 0.0),
        pose_mode="original_pose",
    )

    torch.cuda.synchronize(device)
    t_stock0 = time.perf_counter()
    stock_gs = recon_model.reconstruct_canonical_head(ref_images_gpu, ref_masks_gpu)
    stock_renderer = CachedUIKARenderer(
        flame_engine=recon_model.flame_engine,
        cano_gs=stock_gs,
        rasterizer=rasterizer,
        device=device,
    )
    stock_white = stock_renderer.render_sequence(
        flame_data=parity_flame,
        c2ws=parity_c2ws,
        intrinsics=parity_intrs,
        height=render_size,
        width=render_size,
        background_color=(1.0, 1.0, 1.0),
        pose_mode="original_pose",
    )
    stock_black = stock_renderer.render_sequence(
        flame_data=parity_flame,
        c2ws=parity_c2ws,
        intrinsics=parity_intrs,
        height=render_size,
        width=render_size,
        background_color=(0.0, 0.0, 0.0),
        pose_mode="original_pose",
    )
    torch.cuda.synchronize(device)
    stock_3frame_ms = (time.perf_counter() - t_stock0) * 1000.0
    stock_peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024**2))

    # 5. UNLOAD reconstruction completely & reload ONLY FLAME skinning + cached canonical Gaussians!
    del stock_gs, stock_renderer, in_mem_renderer, cano_gs_gpu, ref_images_gpu, ref_masks_gpu
    unload_cuda_module(recon_model)

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    live_flame_engine = FlameSkinningEngine(
        flame_buffers,
        faces=faces,
        n_shape_params=UIKA_DEFAULT_SHAPE_DIM,
        n_expr_params=UIKA_DEFAULT_EXPR_DIM,
    )
    loaded_cano_gs, loaded_meta = load_canonical_gaussian_cache(
        cache_path,
        expected_character_revision=char_inp.character_revision,
        expected_basis_sha256=basis_audit.basis_sha256,
        expected_checkpoint_sha256=UIKA_CHECKPOINT_SHA256,
    )
    live_renderer = CachedUIKARenderer(
        flame_engine=live_flame_engine,
        cano_gs=loaded_cano_gs,
        rasterizer=rasterizer,
        device=device,
    )

    # Stock vs Cached parity check (exact same inputs!)
    cached_white = live_renderer.render_sequence(
        flame_data=parity_flame,
        c2ws=parity_c2ws,
        intrinsics=parity_intrs,
        height=render_size,
        width=render_size,
        background_color=(1.0, 1.0, 1.0),
        pose_mode="original_pose",
    )
    cached_black = live_renderer.render_sequence(
        flame_data=parity_flame,
        c2ws=parity_c2ws,
        intrinsics=parity_intrs,
        height=render_size,
        width=render_size,
        background_color=(0.0, 0.0, 0.0),
        pose_mode="original_pose",
    )
    parity_roundtrip_white = compute_parity_metrics(
        in_mem_white["comp_rgb"], in_mem_white["comp_mask"],
        cached_white["comp_rgb"], cached_white["comp_mask"],
    )
    parity_roundtrip_black = compute_parity_metrics(
        in_mem_black["comp_rgb"], in_mem_black["comp_mask"],
        cached_black["comp_rgb"], cached_black["comp_mask"],
    )
    parity_white = compute_parity_metrics(
        stock_white["comp_rgb"], stock_white["comp_mask"],
        cached_white["comp_rgb"], cached_white["comp_mask"],
    )
    parity_black = compute_parity_metrics(
        stock_black["comp_rgb"], stock_black["comp_mask"],
        cached_black["comp_rgb"], cached_black["comp_mask"],
    )
    alpha_consistency = check_alpha_compositing_consistency(
        cached_black["comp_rgb"][0].permute(1, 2, 0).numpy(),
        cached_white["comp_rgb"][0].permute(1, 2, 0).numpy(),
        cached_black["comp_mask"][0, 0].numpy(),
    )

    # Save parity diagnostic strip
    sw0 = (stock_white["comp_rgb"][1].permute(1, 2, 0).numpy().clip(0, 1) * 255).round().astype(np.uint8)
    cw0 = (cached_white["comp_rgb"][1].permute(1, 2, 0).numpy().clip(0, 1) * 255).round().astype(np.uint8)
    diff_amp = np.clip(np.abs(sw0.astype(np.int16) - cw0.astype(np.int16)) * 20, 0, 255).astype(np.uint8)
    parity_panel = np.concatenate(
        [
            _add_label_bar(sw0, "Stock UIKA (yaw +12)"),
            _add_label_bar(cw0, "Cached UIKA (yaw +12)"),
            _add_label_bar(diff_amp, "20x |Stock - Cached|"),
        ],
        axis=1,
    )
    _save_rgb_png(diag_dir / "stock_vs_cached_parity.png", parity_panel)

    # 6. Fixed-expression yaw vs inverse-camera diagnosis across STRESS_YAWS_DEG (-20..+20)
    mp_landmarker = _init_mediapipe_landmarker(DEFAULT_MP_TASK)
    diag_yaws = list(STRESS_YAWS_DEG)
    diag_c2ws = c2w_front.unsqueeze(0).repeat(len(diag_yaws), 1, 1)
    diag_intrs = intr_front.unsqueeze(0).repeat(len(diag_yaws), 1, 1)

    yaw_diagnosis: dict[str, Any] = {}
    diag_panels: list[np.ndarray] = []

    for expr_name in ("neutral", "open"):
        expr_preset = presets[expr_name]
        flame_seq = _build_flame_batch(preset=expr_preset, yaws_deg=diag_yaws, device=device)

        renders_by_mode: dict[str, dict[str, Any]] = {}
        for mode in ("original_pose", "covariance_corrected_pose", "covariance_corrected_lbs", "inverse_camera"):
            renders_by_mode[mode] = live_renderer.render_sequence(
                flame_data=flame_seq,
                c2ws=diag_c2ws,
                intrinsics=diag_intrs,
                height=render_size,
                width=render_size,
                background_color=(0.0, 0.0, 0.0),
                pose_mode=mode,  # type: ignore[arg-type]
            )

        # Project 3D FLAME landmarks for ROI boxes and rigid-anchor drift checks
        lmk_res = live_flame_engine.compute_mesh_and_landmarks(
            shape=flame_seq["betas"],
            expr=flame_seq["expr"],
            rotation=flame_seq["rotation"],
            neck=flame_seq["neck_pose"],
            jaw=flame_seq["jaw_pose"],
            eyes=flame_seq["eyes_pose"],
            translation=flame_seq["translation"],
        )["landmarks"].detach().cpu()

        per_yaw_rows: list[dict[str, Any]] = []
        for idx, yaw in enumerate(diag_yaws):
            proj_xy, _ = project_points_pinhole(lmk_res[idx], c2w_front, intr_front)
            proj_np = proj_xy.numpy()
            mouth_roi = _make_box_mask(render_size, render_size, proj_np[48:68], pad=18)
            eye_roi = _make_box_mask(render_size, render_size, proj_np[36:48], pad=16)

            inv_rgb = renders_by_mode["inverse_camera"]["comp_rgb"][idx].permute(1, 2, 0).numpy()
            inv_msk = renders_by_mode["inverse_camera"]["comp_mask"][idx, 0].numpy()
            fg_roi = inv_msk > 0.05

            row: dict[str, Any] = {
                "yaw_deg": int(yaw),
                "projected_nose_xy": [round(float(proj_np[NOSE_TIP_INDEX, 0]), 2), round(float(proj_np[NOSE_TIP_INDEX, 1]), 2)],
                "projected_chin_xy": [round(float(proj_np[CHIN_INDEX, 0]), 2), round(float(proj_np[CHIN_INDEX, 1]), 2)],
                "projected_mouth_corners_xy": [
                    [round(float(proj_np[48, 0]), 2), round(float(proj_np[48, 1]), 2)],
                    [round(float(proj_np[54, 0]), 2), round(float(proj_np[54, 1]), 2)],
                ],
                "vs_inverse_camera": {},
            }

            for mode in ("original_pose", "covariance_corrected_pose", "covariance_corrected_lbs"):
                m_rgb = renders_by_mode[mode]["comp_rgb"][idx].permute(1, 2, 0).numpy()
                m_msk = renders_by_mode[mode]["comp_mask"][idx, 0].numpy()
                row["vs_inverse_camera"][mode] = {
                    "full_image": _compute_roi_diff_stats(m_rgb, m_msk, inv_rgb, inv_msk),
                    "foreground": _compute_roi_diff_stats(m_rgb, m_msk, inv_rgb, inv_msk, fg_roi),
                    "mouth_roi": _compute_roi_diff_stats(m_rgb, m_msk, inv_rgb, inv_msk, mouth_roi),
                    "eye_roi": _compute_roi_diff_stats(m_rgb, m_msk, inv_rgb, inv_msk, eye_roi),
                }

            # MediaPipe landmark check on straight-alpha composited over neutral light gray
            if expr_name == "neutral" or yaw in (-12, 0, 12):
                cov_rgba = premultiplied_to_straight_rgba(
                    renders_by_mode["covariance_corrected_pose"]["comp_rgb"][idx].permute(1, 2, 0).numpy(),
                    renders_by_mode["covariance_corrected_pose"]["comp_mask"][idx, 0].numpy(),
                )
                orig_rgba = premultiplied_to_straight_rgba(
                    renders_by_mode["original_pose"]["comp_rgb"][idx].permute(1, 2, 0).numpy(),
                    renders_by_mode["original_pose"]["comp_mask"][idx, 0].numpy(),
                )
                row["mediapipe_cov_corrected"] = _measure_mediapipe_landmarks(
                    _composite_rgba_over_gray(cov_rgba, 224), landmarker=mp_landmarker
                )
                row["mediapipe_original_pose"] = _measure_mediapipe_landmarks(
                    _composite_rgba_over_gray(orig_rgba, 224), landmarker=mp_landmarker
                )

            per_yaw_rows.append(row)

            # Build visual diagnosis strip for neutral at yaw +12 and +20
            if expr_name == "neutral" and yaw in (12, 20):
                orig_rgba = premultiplied_to_straight_rgba(
                    renders_by_mode["original_pose"]["comp_rgb"][idx].permute(1, 2, 0).numpy(),
                    renders_by_mode["original_pose"]["comp_mask"][idx, 0].numpy(),
                )
                cov_rgba = premultiplied_to_straight_rgba(
                    renders_by_mode["covariance_corrected_pose"]["comp_rgb"][idx].permute(1, 2, 0).numpy(),
                    renders_by_mode["covariance_corrected_pose"]["comp_mask"][idx, 0].numpy(),
                )
                inv_rgba = premultiplied_to_straight_rgba(inv_rgb, inv_msk)
                o_vis = _composite_rgba_over_gray(orig_rgba, 224)
                c_vis = _composite_rgba_over_gray(cov_rgba, 224)
                i_vis = _composite_rgba_over_gray(inv_rgba, 224)
                d_orig = np.clip(np.abs(o_vis.astype(np.int16) - i_vis.astype(np.int16)) * 10, 0, 255).astype(np.uint8)
                d_cov = np.clip(np.abs(c_vis.astype(np.int16) - i_vis.astype(np.int16)) * 10, 0, 255).astype(np.uint8)
                strip = np.concatenate(
                    [
                        _add_label_bar(o_vis, f"Original pose (yaw {yaw:+d})"),
                        _add_label_bar(c_vis, f"Cov-corrected (yaw {yaw:+d})"),
                        _add_label_bar(i_vis, f"Inverse camera (yaw {yaw:+d})"),
                        _add_label_bar(d_orig, "10x |Orig - InvCam|"),
                        _add_label_bar(d_cov, "10x |CovCorr - InvCam|"),
                    ],
                    axis=1,
                )
                diag_panels.append(strip)

        yaw_diagnosis[expr_name] = per_yaw_rows

    if diag_panels:
        _save_rgb_png(diag_dir / "yaw_pose_diagnosis.png", np.concatenate(diag_panels, axis=0))

    # Verify yaw sign convention empirically from projected nose tip & MediaPipe nose X at -12 vs +12
    neutral_rows = {r["yaw_deg"]: r for r in yaw_diagnosis["neutral"]}
    proj_nose_neg12 = neutral_rows[-12]["projected_nose_xy"][0]
    proj_nose_pos12 = neutral_rows[12]["projected_nose_xy"][0]
    yaw_sign_check = {
        "projected_nose_x_yaw_neg12": proj_nose_neg12,
        "projected_nose_x_yaw_pos12": proj_nose_pos12,
        "projected_positive_yaw_moves_camera_right": bool(proj_nose_pos12 > proj_nose_neg12),
    }
    mp_neg12 = neutral_rows[-12].get("mediapipe_cov_corrected")
    mp_pos12 = neutral_rows[12].get("mediapipe_cov_corrected")
    if mp_neg12 and mp_pos12:
        yaw_sign_check["mediapipe_nose_x_yaw_neg12"] = mp_neg12["nose_xy"][0]
        yaw_sign_check["mediapipe_nose_x_yaw_pos12"] = mp_pos12["nose_xy"][0]
        yaw_sign_check["mediapipe_positive_yaw_moves_camera_right"] = bool(
            mp_pos12["nose_xy"][0] > mp_neg12["nose_xy"][0]
        )

    # 7. Render the shared 5x5 RGBA grid: grid/{neutral,blink,seal,open,round}/yaw_{-12,-06,+00,+06,+12}.png
    grid_dir = out_dir / "grid"
    grid_paths: dict[str, dict[str, str]] = {}
    grid_mediapipe: dict[str, dict[str, Any]] = {}
    contact_rows: list[np.ndarray] = []

    grid_c2ws = c2w_front.unsqueeze(0).repeat(len(GRID_YAWS_DEG), 1, 1)
    grid_intrs = intr_front.unsqueeze(0).repeat(len(GRID_YAWS_DEG), 1, 1)

    for expr_name in GRID_EXPRESSIONS:
        preset = presets[expr_name]
        flame_seq = _build_flame_batch(preset=preset, yaws_deg=GRID_YAWS_DEG, device=device)
        out_seq = live_renderer.render_sequence(
            flame_data=flame_seq,
            c2ws=grid_c2ws,
            intrinsics=grid_intrs,
            height=render_size,
            width=render_size,
            background_color=(0.0, 0.0, 0.0),
            pose_mode=grid_pose_mode,
        )
        grid_paths[expr_name] = {}
        grid_mediapipe[expr_name] = {}
        row_tiles: list[np.ndarray] = []

        for idx, yaw in enumerate(GRID_YAWS_DEG):
            fname = f"yaw_{yaw:+03d}.png"
            out_path = grid_dir / expr_name / fname
            rgba_u8 = premultiplied_to_straight_rgba(
                out_seq["comp_rgb"][idx].permute(1, 2, 0).numpy(),
                out_seq["comp_mask"][idx, 0].numpy(),
            )
            _save_rgba_png(out_path, rgba_u8)
            grid_paths[expr_name][f"{yaw:+03d}"] = str(out_path.relative_to(repo_root))

            vis_tile = _composite_rgba_over_gray(rgba_u8, 224)
            row_tiles.append(_add_label_bar(vis_tile, f"{expr_name} yaw {yaw:+03d}"))

            if yaw in (-12, 0, 12):
                grid_mediapipe[expr_name][f"{yaw:+03d}"] = _measure_mediapipe_landmarks(
                    vis_tile, landmarker=mp_landmarker
                )

        contact_rows.append(np.concatenate(row_tiles, axis=1))

    _save_rgb_png(diag_dir / "grid_contact_sheet.png", np.concatenate(contact_rows, axis=0))

    # Also render a ±20° stress sheet for neutral & open
    stress_tiles: list[np.ndarray] = []
    for expr_name in ("neutral", "open"):
        flame_stress = _build_flame_batch(preset=presets[expr_name], yaws_deg=(-20, 0, 20), device=device)
        out_stress = live_renderer.render_sequence(
            flame_data=flame_stress,
            c2ws=c2w_front.unsqueeze(0).repeat(3, 1, 1),
            intrinsics=intr_front.unsqueeze(0).repeat(3, 1, 1),
            height=render_size,
            width=render_size,
            background_color=(0.0, 0.0, 0.0),
            pose_mode=grid_pose_mode,
        )
        row_s = []
        for i, y in enumerate((-20, 0, 20)):
            rgba = premultiplied_to_straight_rgba(
                out_stress["comp_rgb"][i].permute(1, 2, 0).numpy(),
                out_stress["comp_mask"][i, 0].numpy(),
            )
            row_s.append(_add_label_bar(_composite_rgba_over_gray(rgba, 224), f"{expr_name} yaw {y:+03d} (stress)"))
        stress_tiles.append(np.concatenate(row_s, axis=1))
    _save_rgb_png(diag_dir / "stress_yaw_20deg.png", np.concatenate(stress_tiles, axis=0))

    # 8. Warm isolated timing benchmark of live cached renderer (skinning + rasterizer, 90 frames)
    bench_n = 90
    bench_yaws = [12.0 * math.sin(2.0 * math.pi * i / bench_n) for i in range(bench_n)]
    bench_flame = _build_flame_batch(preset=presets["neutral"], yaws_deg=bench_yaws, device=device)
    bench_c2ws = c2w_front.unsqueeze(0).repeat(bench_n, 1, 1).to(device)
    bench_intrs = intr_front.unsqueeze(0).repeat(bench_n, 1, 1).to(device)
    bg_zero = torch.zeros(3, dtype=torch.float32, device=device)

    # Warmup 10 frames
    for i in range(10):
        f1 = {k: (v if k == "betas" else v[i : i + 1]) for k, v in bench_flame.items()}
        posed, eff_c, _ = live_flame_engine.prepare_posed_gaussians_and_cameras(
            cano_gs=live_renderer.cano_gs,
            flame_data=f1,
            c2ws=bench_c2ws[i : i + 1],
            pose_mode=grid_pose_mode,
        )
        _ = rasterizer.render_view(
            gs=posed[0],
            c2w=eff_c[0],
            intrinsic=bench_intrs[i],
            height=render_size,
            width=render_size,
            background_color=bg_zero,
        )
    torch.cuda.synchronize(device)

    # Measure full per-frame live cached step (skinning + covariance rotation + rasterization, GPU-only)
    per_frame_gpu_ms: list[float] = []
    per_frame_with_cpu_ms: list[float] = []
    for i in range(bench_n):
        f1 = {k: (v if k == "betas" else v[i : i + 1]) for k, v in bench_flame.items()}
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        posed, eff_c, _ = live_flame_engine.prepare_posed_gaussians_and_cameras(
            cano_gs=live_renderer.cano_gs,
            flame_data=f1,
            c2ws=bench_c2ws[i : i + 1],
            pose_mode=grid_pose_mode,
        )
        out_f = rasterizer.render_view(
            gs=posed[0],
            c2w=eff_c[0],
            intrinsic=bench_intrs[i],
            height=render_size,
            width=render_size,
            background_color=bg_zero,
        )
        torch.cuda.synchronize(device)
        t_gpu = time.perf_counter()
        _ = out_f["comp_rgb"].detach().cpu(), out_f["comp_mask"].detach().cpu()
        t_cpu = time.perf_counter()
        per_frame_gpu_ms.append((t_gpu - t0) * 1000.0)
        per_frame_with_cpu_ms.append((t_cpu - t0) * 1000.0)

    live_peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024**2))
    live_peak_reserved_mib = float(torch.cuda.max_memory_reserved(device) / (1024**2))

    # 9. Render real motion clip turn.mp4 (30 fps, 180 frames = 6.0 s):
    #    0..60: smooth fixed-expression neutral yaw sweep (0 -> +12 -> -12 -> 0)
    #    60..90: blink at yaw 0
    #    90..120: seal -> open -> round at yaw +6
    #    120..180: open-mouth yaw sweep (+6 -> -12 -> +12 -> 0) settling back to neutral
    turn_mp4_path = out_dir / "turn.mp4"
    turn_frame_count = 0
    if render_turn_mp4:
        turn_frames_rgb: list[np.ndarray] = []
        n_turn = 180
        expr_vecs = []
        jaw_vecs = []
        yaw_vals = []
        p_neu = np.array(presets["neutral"].expr, dtype=np.float32)
        p_blk = np.array(presets["blink"].expr, dtype=np.float32)
        p_sel = np.array(presets["seal"].expr, dtype=np.float32)
        p_opn = np.array(presets["open"].expr, dtype=np.float32)
        p_rnd = np.array(presets["round"].expr, dtype=np.float32)
        j_neu = np.array(presets["neutral"].jaw_pose, dtype=np.float32)
        j_opn = np.array(presets["open"].jaw_pose, dtype=np.float32)
        j_rnd = np.array(presets["round"].jaw_pose, dtype=np.float32)

        def _smoothstep(u: float) -> float:
            u = max(0.0, min(1.0, u))
            return u * u * (3.0 - 2.0 * u)

        for f in range(n_turn):
            if f < 60:
                # Pure fixed-expression yaw sweep: 0 -> +12 -> -12 -> 0
                yaw = 12.0 * math.sin(2.0 * math.pi * f / 60.0)
                e = p_neu
                j = j_neu
            elif f < 90:
                # Blink pulse centered at f=75 at yaw=0
                yaw = 0.0
                w_blk = math.exp(-0.5 * ((f - 75.0) / 3.0) ** 2)
                e = (1.0 - w_blk) * p_neu + w_blk * p_blk
                j = j_neu
            elif f < 120:
                # Seal -> Open -> Round at yaw=+6
                u = (f - 90) / 30.0
                yaw = 6.0 * _smoothstep(min(1.0, u * 3.0))
                if u < 0.33:
                    t = _smoothstep(u / 0.33)
                    e = (1.0 - t) * p_neu + t * p_sel
                    j = j_neu
                elif u < 0.66:
                    t = _smoothstep((u - 0.33) / 0.33)
                    e = (1.0 - t) * p_sel + t * p_opn
                    j = (1.0 - t) * j_neu + t * j_opn
                else:
                    t = _smoothstep((u - 0.66) / 0.34)
                    e = (1.0 - t) * p_opn + t * p_rnd
                    j = (1.0 - t) * j_opn + t * j_rnd
            else:
                # Open/round transition through yaw sweep back to neutral
                u = (f - 120) / 60.0
                yaw = 6.0 * (1.0 - u) + 12.0 * math.sin(2.0 * math.pi * u) * (1.0 - 0.5 * u)
                if u < 0.5:
                    t = _smoothstep(u / 0.5)
                    e = (1.0 - t) * p_rnd + t * p_opn
                    j = (1.0 - t) * j_rnd + t * j_opn
                else:
                    t = _smoothstep((u - 0.5) / 0.5)
                    e = (1.0 - t) * p_opn + t * p_neu
                    j = (1.0 - t) * j_opn + t * j_neu
            expr_vecs.append(e)
            jaw_vecs.append(j)
            yaw_vals.append(yaw)

        turn_flame = {
            "betas": torch.zeros((1, UIKA_DEFAULT_SHAPE_DIM), dtype=torch.float32, device=device),
            "expr": torch.from_numpy(np.stack(expr_vecs, axis=0)).to(device),
            "rotation": torch.stack(
                [yaw_pitch_roll_deg_to_axis_angle(y) for y in yaw_vals], dim=0
            ).to(device),
            "neck_pose": torch.zeros((n_turn, 3), dtype=torch.float32, device=device),
            "jaw_pose": torch.from_numpy(np.stack(jaw_vecs, axis=0)).to(device),
            "eyes_pose": torch.zeros((n_turn, 6), dtype=torch.float32, device=device),
            "translation": torch.zeros((n_turn, 3), dtype=torch.float32, device=device),
        }
        turn_out = live_renderer.render_sequence(
            flame_data=turn_flame,
            c2ws=c2w_front.unsqueeze(0).repeat(n_turn, 1, 1),
            intrinsics=intr_front.unsqueeze(0).repeat(n_turn, 1, 1),
            height=render_size,
            width=render_size,
            background_color=(0.0, 0.0, 0.0),
            pose_mode=grid_pose_mode,
        )
        for i in range(n_turn):
            rgba = premultiplied_to_straight_rgba(
                turn_out["comp_rgb"][i].permute(1, 2, 0).numpy(),
                turn_out["comp_mask"][i, 0].numpy(),
            )
            turn_frames_rgb.append(_composite_rgba_over_gray(rgba, 224))
        _encode_mp4_ffmpeg(turn_frames_rgb, turn_mp4_path, fps=30)
        turn_frame_count = n_turn

    if mp_landmarker is not None:
        mp_landmarker.close()

    def _stats_ms(samples: Sequence[float]) -> dict[str, float]:
        arr = np.asarray(samples, dtype=np.float64)
        mean_ms = float(arr.mean())
        return {
            "samples": int(arr.size),
            "mean_ms": round(mean_ms, 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "max_ms": round(float(arr.max()), 3),
            "implied_fps_from_mean": round(1000.0 / max(mean_ms, 1e-6), 2),
        }

    run_metadata: dict[str, Any] = {
        "schema_version": 1,
        "backend": "uika_cached_3dgs",
        "experiment_label": (
            "UIKA single-view cached canonical 3DGS head"
            if len(input_view_records) == 1
            else f"UIKA {len(input_view_records)}-view cached canonical 3DGS head (1 approved + {len(input_view_records) - 1} auxiliary)"
        ),
        "revision": make_runtime_provenance_record(
            checkpoint_sha256=UIKA_CHECKPOINT_SHA256,
            basis_audit=basis_audit,
            diff_gs_commit=_git_head(diff_gs_src),
        ),
        "character_id": char_inp.character_id,
        "character_revision": char_inp.character_revision,
        "input_view_count": len(input_view_records),
        "input_views": input_view_records,
        "dimensions": {
            "width": int(render_size),
            "height": int(render_size),
            "channels": 4,
            "dtype": "uint8",
            "color_space": "sRGB_straight_alpha_RGBA",
            "background_extraction": "3dgs_black_bg_premultiplied_divided_by_transmittance_alpha",
        },
        "pose_convention": {
            "frame": "right_handed_flame_world_to_opencv_camera",
            "yaw_positive": "subject_left_camera_right",
            "pitch_positive": "chin_down",
            "roll_positive": "clockwise_in_image",
            "rotation_applied_once": True,
            "grid_pose_mode": grid_pose_mode,
            "camera_distance_m": float(camera_distance),
            "camera_focal_px": float(camera_focal_px),
            "camera_look_at": [0.0, float(camera_look_at_y), 0.0],
            "yaw_sign_empirical_check": yaw_sign_check,
        },
        "frame_count": {
            "grid_rgba_frames": len(GRID_EXPRESSIONS) * len(GRID_YAWS_DEG),
            "turn_mp4_frames": turn_frame_count,
            "turn_mp4_fps": 30 if turn_frame_count > 0 else 0,
            "yaw_diagnosis_frames_per_mode": len(diag_yaws) * 2,
        },
        "checkpoint_load_counts": load_counts,
        "canonical_cache": {
            "path": str(cache_path.relative_to(repo_root)),
            "num_gaussians": loaded_meta.num_gaussians,
            "file_size_mib": round(cache_path.stat().st_size / (1024**2), 3),
        },
        "memory_mib": {
            "device_name": torch.cuda.get_device_name(device),
            "offline_reconstruction_peak_allocated_mib": round(offline_peak_vram_mib, 2),
            "offline_reconstruction_peak_reserved_mib": round(offline_peak_reserved_mib, 2),
            "stock_inference_peak_allocated_mib": round(stock_peak_vram_mib, 2),
            "live_cached_peak_allocated_mib": round(live_peak_vram_mib, 2),
            "live_cached_peak_reserved_mib": round(live_peak_reserved_mib, 2),
        },
        "timing_boundaries": {
            "model_load_to_gpu_s": round(model_load_s, 3),
            "offline_reconstruction_once_ms": round(offline_recon_ms, 2),
            "stock_uika_3frame_chunk_ms": round(stock_3frame_ms, 2),
            "live_cached_skinning_plus_raster_gpu_only": _stats_ms(per_frame_gpu_ms),
            "live_cached_skinning_plus_raster_plus_cpu_readback": _stats_ms(per_frame_with_cpu_ms),
            "boundary_note": (
                "Live cached timings measure warm FLAME LBS skinning, covariance rotation, "
                "and 512x512 3DGS rasterization on an isolated RTX 4070 Ti SUPER. They exclude "
                "720p30 torso/background composition, H.264/NVENC encoding, LiveKit transport, "
                "browser playback, and concurrent TTS co-load."
            ),
        },
        "stock_vs_cached_parity": {
            "cache_roundtrip_same_reconstruction_white_bg": parity_roundtrip_white,
            "cache_roundtrip_same_reconstruction_black_bg": parity_roundtrip_black,
            "fresh_stock_reconstruct_vs_cached_white_bg": parity_white,
            "fresh_stock_reconstruct_vs_cached_black_bg": parity_black,
            "alpha_compositing_consistency": alpha_consistency,
            "note": (
                "Same-reconstruction roundtrip isolates safetensors cache persistence and "
                "reconstruction-module unload; fresh stock reconstruction additionally "
                "reflects CUDA atomic index_add_ scatter ordering in uv_reproject."
            ),
        },
        "expression_presets_3d_diagnostics": {
            name: preset.diagnostics for name, preset in presets.items()
        },
        "yaw_vs_inverse_camera_diagnosis": yaw_diagnosis,
        "fixed_expression_yaw_drift": {
            expr_name: {
                "covariance_corrected_pose": compute_fixed_expression_yaw_drift(
                    yaw_diagnosis[expr_name], mediapipe_key="mediapipe_cov_corrected"
                ),
                "original_pose": compute_fixed_expression_yaw_drift(
                    yaw_diagnosis[expr_name], mediapipe_key="mediapipe_original_pose"
                ),
            }
            for expr_name in ("neutral", "open")
        },
        "grid_mediapipe_measurements": grid_mediapipe,
        "artifacts": {
            "grid": grid_paths,
            "turn_mp4": str(turn_mp4_path.relative_to(repo_root)) if turn_frame_count > 0 else None,
            "diagnostics": {
                "character_input_preview": str((diag_dir / "character_input_preview.png").relative_to(repo_root)),
                "stock_vs_cached_parity": str((diag_dir / "stock_vs_cached_parity.png").relative_to(repo_root)),
                "yaw_pose_diagnosis": str((diag_dir / "yaw_pose_diagnosis.png").relative_to(repo_root)),
                "grid_contact_sheet": str((diag_dir / "grid_contact_sheet.png").relative_to(repo_root)),
                "stress_yaw_20deg": str((diag_dir / "stress_yaw_20deg.png").relative_to(repo_root)),
            },
        },
        "limitations": [
            "Single approved frontal still leaves side profile, ear depth, hair back, and mouth interior underconstrained by UIKA's feed-forward prior.",
            "UIKA default checkpoint (uika_base.yaml) sets add_teeth=false, teeth_bs_flag=false, oral_mesh_flag=false; any visible teeth come only from learned canonical RGB splats.",
            "Cached canonical Gaussians hold static RGB/opacity/scale per texel across expressions (no expression-dependent shading or wrinkle updates).",
            "uika.safetensors embeds 18 persistent renderer.flame_model.* FLAME 2023 buffers; Max Planck FLAME 2023 research terms apply separately from UIKA MIT code/weights.",
            "Timings are isolated 512x512 head renders only; 720p30 background/torso composition, NVENC, co-loaded TTS, and human visual review remain open.",
        ],
    }

    run_json_path = out_dir / "run.json"
    run_json_path.parent.mkdir(parents=True, exist_ok=True)
    run_json_path.write_text(json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8")
    return run_metadata


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="V3 UIKA preflight, stock vs cached parity, yaw diagnosis, and 5x5 grid runner."
    )
    parser.add_argument("--preflight-only", action="store_true", help="Run offline preflight checks only.")
    parser.add_argument("--skip-hash-check", action="store_true", help="Skip 4.86 GB SHA-256 read during fast preflight.")
    parser.add_argument("--run", action="store_true", help="Run full GPU UIKA experiment.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--local-root", type=Path, default=DEFAULT_LOCAL_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--crop-scale", type=float, default=1.12)
    parser.add_argument("--camera-distance", type=float, default=0.80)
    parser.add_argument("--camera-focal-px", type=float, default=1295.0)
    parser.add_argument("--camera-look-at-y", type=float, default=-0.006)
    parser.add_argument(
        "--grid-pose-mode",
        choices=("original_pose", "covariance_corrected_pose", "covariance_corrected_lbs", "inverse_camera"),
        default="covariance_corrected_pose",
    )
    parser.add_argument("--no-turn-mp4", action="store_true")
    parser.add_argument(
        "--extra-ref",
        action="append",
        default=[],
        metavar="IMAGE_PATH:MATTE_PATH",
        help="Optional auxiliary reference view pair for multi-view ablation (labeled separately).",
    )
    return parser.parse_args(argv)


def _parse_extra_refs(specs: Sequence[str]) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for spec in specs:
        if ":" not in spec:
            raise ValueError(f"--extra-ref must be IMAGE_PATH:MATTE_PATH, got {spec!r}")
        img_s, msk_s = spec.split(":", 1)
        pairs.append((Path(img_s), Path(msk_s)))
    return pairs


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.preflight_only or not args.run:
        report = run_preflight(
            repo_root=DEFAULT_REPO_ROOT,
            manifest_path=args.manifest,
            local_root=args.local_root,
            verify_full_checkpoint_hash=not args.skip_hash_check,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["ready_for_gpu_run"] else 2

    extra_refs = _parse_extra_refs(args.extra_ref)
    report = run_gpu_experiment(
        repo_root=DEFAULT_REPO_ROOT,
        manifest_path=args.manifest,
        local_root=args.local_root,
        out_dir=args.out_dir,
        crop_scale=args.crop_scale,
        camera_distance=args.camera_distance,
        camera_focal_px=args.camera_focal_px,
        camera_look_at_y=args.camera_look_at_y,
        grid_pose_mode=args.grid_pose_mode,
        extra_ref_images=extra_refs,
        render_turn_mp4=not args.no_turn_mp4,
    )
    print(json.dumps({
        "out_dir": str(args.out_dir),
        "run_json": str(args.out_dir / "run.json"),
        "memory_mib": report["memory_mib"],
        "stock_vs_cached_parity": report["stock_vs_cached_parity"],
        "yaw_sign_check": report["pose_convention"]["yaw_sign_empirical_check"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
