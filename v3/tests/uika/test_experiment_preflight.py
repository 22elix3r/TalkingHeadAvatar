"""Offline CPU tests for UIKA preflight reporting, CLI flags, and provenance records."""

from __future__ import annotations

import json
from pathlib import Path

from v3.uika import UIKA_CODE_COMMIT
from v3.uika.experiment import compute_fixed_expression_yaw_drift, parse_args, run_preflight
from v3.uika.model_runtime import make_runtime_provenance_record
from v3.uika.safety import FlameBasisAuditReport


def test_preflight_reports_missing_assets_cleanly(tmp_path: Path) -> None:
    fake_manifest = tmp_path / "manifest.json"
    fake_manifest.write_text(
        json.dumps({"vetted_by_human": False, "character_id": "test", "character_revision": "rev0"}),
        encoding="utf-8",
    )
    report = run_preflight(
        repo_root=tmp_path,
        manifest_path=fake_manifest,
        local_root=tmp_path / "local_uika",
        verify_full_checkpoint_hash=False,
    )
    assert report["ready_for_gpu_run"] is False
    assert len(report["blockers"]) >= 3
    assert report["uika_source"]["commit_matches"] is False
    assert report["character"]["ok"] is False


def test_cli_parse_args_defaults_and_overrides() -> None:
    args = parse_args(["--preflight-only", "--skip-hash-check"])
    assert args.preflight_only is True
    assert args.skip_hash_check is True
    assert args.run is False
    assert args.grid_pose_mode == "covariance_corrected_pose"

    args2 = parse_args(["--run", "--grid-pose-mode", "inverse_camera", "--no-turn-mp4"])
    assert args2.run is True
    assert args2.grid_pose_mode == "inverse_camera"
    assert args2.no_turn_mp4 is True


def test_runtime_provenance_record_tracks_flame_license_note() -> None:
    audit = FlameBasisAuditReport(
        num_verts=5023,
        shape_dim=300,
        expr_dim=100,
        num_joints=5,
        uv_resolution=384,
        valid_gaussians=133541,
        num_landmarks=70,
        parents=[-1, 0, 1, 1, 1],
        jaw_weight_verts=420,
        jaw_weight_max=0.99,
        lbs_row_sum_max_err=1e-6,
        bary_row_sum_max_err=1e-6,
        basis_sha256="e" * 64,
    )
    rec = make_runtime_provenance_record(
        checkpoint_sha256="a" * 64,
        basis_audit=audit,
        diff_gs_commit="8829d14f814fccdaf840b7b0f3021a616583c0a1",
    )
    assert rec["uika_code_commit"] == UIKA_CODE_COMMIT
    assert rec["flame_basis_source"] == "embedded_in_uika_safetensors_no_pickle_executed"
    assert "FLAME 2023" in rec["flame_license_note"]


def test_fixed_expression_yaw_drift_ignores_constant_offset_and_catches_drift() -> None:
    # Zero drift case: MediaPipe landmarks follow 3D FLAME projection + constant offset (2, -3)
    rows_clean = []
    for yaw, dx in ((-12, -20.0), (0, 0.0), (12, 20.0)):
        proj_nose = [256.0 + dx, 270.0]
        proj_chin = [256.0 + 0.7 * dx, 390.0]
        proj_c0 = [220.0 + 0.85 * dx, 330.0]
        proj_c1 = [292.0 + 0.85 * dx, 330.0]
        rows_clean.append(
            {
                "yaw_deg": yaw,
                "projected_nose_xy": proj_nose,
                "projected_chin_xy": proj_chin,
                "projected_mouth_corners_xy": [proj_c0, proj_c1],
                "mediapipe_cov_corrected": {
                    "nose_xy": [proj_nose[0] + 2.0, proj_nose[1] - 3.0],
                    "chin_xy": [proj_chin[0] + 2.0, proj_chin[1] - 1.0],
                    "mouth_corners_xy": [
                        [proj_c0[0] + 1.0, proj_c0[1] - 2.0],
                        [proj_c1[0] + 3.0, proj_c1[1] - 2.0],
                    ],
                    "lip_gap_pct_eye_span": 1.2,
                },
            }
        )
    res_clean = compute_fixed_expression_yaw_drift(rows_clean)
    assert res_clean["available"] is True
    assert res_clean["mouth_mid_residual_max_px"] < 1e-6
    assert res_clean["chin_residual_max_px"] < 1e-6
    assert res_clean["lip_gap_pct_range_across_yaw"] == 0.0

    # Drift case: mouth shifts 5 px extra at yaw=+12
    rows_drift = [dict(r) for r in rows_clean]
    rows_drift[2] = {
        **rows_clean[2],
        "mediapipe_cov_corrected": {
            **rows_clean[2]["mediapipe_cov_corrected"],
            "mouth_corners_xy": [
                [rows_clean[2]["mediapipe_cov_corrected"]["mouth_corners_xy"][0][0] + 5.0,
                 rows_clean[2]["mediapipe_cov_corrected"]["mouth_corners_xy"][0][1]],
                [rows_clean[2]["mediapipe_cov_corrected"]["mouth_corners_xy"][1][0] + 5.0,
                 rows_clean[2]["mediapipe_cov_corrected"]["mouth_corners_xy"][1][1]],
            ],
        },
    }
    res_drift = compute_fixed_expression_yaw_drift(rows_drift)
    assert abs(res_drift["mouth_mid_residual_max_px"] - 5.0) < 1e-3
