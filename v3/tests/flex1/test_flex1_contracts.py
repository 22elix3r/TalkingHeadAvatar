"""Offline CPU tests for FLEX-1 provenance, safe checkpoint/frame audits, and preflight."""

from __future__ import annotations

import json
import os
import pickle
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from v3.flex1.contracts import (
    FLEX1_EXPECTED_MODEL_CONFIG,
    Flex1ContractError,
    Flex1UnsafeAssetError,
    audit_checkpoint_zip_pickle,
    audit_pickle_stream,
    inspect_safetensors_header,
    probe_pixel3dmm_and_flame_access,
    run_flex1_preflight,
    safe_load_flex1_state_dict,
    safe_load_pixel3dmm_frame,
    validate_flex1_model_config,
)
from v3.flex1.controls import GRID_EXPRESSIONS, GRID_YAWS_DEG, grid_cell_relpath


class _EvilPayload:
    def __reduce__(self):
        return (os.system, ("echo must_never_execute",))


def test_checkpoint_pickle_audit_blocks_raw_and_malicious_payloads(tmp_path: Path) -> None:
    raw_pkl = tmp_path / "raw_evil.pt"
    raw_pkl.write_bytes(pickle.dumps({"w": _EvilPayload()}, protocol=4))
    with pytest.raises(Flex1UnsafeAssetError, match="not a PyTorch zip archive"):
        audit_checkpoint_zip_pickle(raw_pkl)

    zip_evil = tmp_path / "zip_evil.pt"
    with zipfile.ZipFile(zip_evil, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"w": _EvilPayload()}, protocol=4))
    with pytest.raises(Flex1UnsafeAssetError, match="Disallowed pickle"):
        safe_load_flex1_state_dict(zip_evil, expected_sha256=None, expected_size_bytes=None)

    with pytest.raises(Flex1UnsafeAssetError, match="Disallowed pickle"):
        audit_pickle_stream(
            pickle.dumps(_EvilPayload(), protocol=0),
            allowed_globals=frozenset(),
            source_name="proto0",
        )


def test_safe_checkpoint_loader_accepts_clean_tensors_and_checks_digest(tmp_path: Path) -> None:
    ckpt = tmp_path / "clean.pt"
    sd_orig = {"layer.weight": torch.randn(4, 3), "layer.bias": torch.zeros(4)}
    torch.save(sd_orig, ckpt)

    audit = audit_checkpoint_zip_pickle(ckpt)
    assert audit["size_bytes"] == ckpt.stat().st_size
    assert len(audit["sha256"]) == 64

    loaded, audit2 = safe_load_flex1_state_dict(
        ckpt, expected_sha256=audit["sha256"], expected_size_bytes=audit["size_bytes"]
    )
    assert audit2["sha256"] == audit["sha256"]
    assert torch.equal(loaded["layer.weight"], sd_orig["layer.weight"])

    with pytest.raises(Flex1UnsafeAssetError, match="SHA-256 mismatch"):
        safe_load_flex1_state_dict(ckpt, expected_sha256="0" * 64, expected_size_bytes=None)

    with pytest.raises(Flex1UnsafeAssetError, match="Size mismatch"):
        safe_load_flex1_state_dict(ckpt, expected_sha256=None, expected_size_bytes=123)


def test_pixel3dmm_frame_restricted_unpickler_accepts_numpy_and_blocks_code(tmp_path: Path) -> None:
    good_frame = tmp_path / "00000.frame"
    payload = {
        "flame": {"exp": np.zeros((1, 100), dtype=np.float32)},
        "camera": {"fl": np.array([[3.9]], dtype=np.float32)},
        "frame_id": 0,
    }
    with zipfile.ZipFile(good_frame, "w") as zf:
        zf.writestr("00000/data.pkl", pickle.dumps(payload, protocol=4))

    loaded = safe_load_pixel3dmm_frame(good_frame)
    assert loaded["frame_id"] == 0
    assert loaded["flame"]["exp"].shape == (1, 100)

    evil_frame = tmp_path / "evil.frame"
    with zipfile.ZipFile(evil_frame, "w") as zf:
        zf.writestr("00000/data.pkl", pickle.dumps({"bad": _EvilPayload()}, protocol=4))
    with pytest.raises(Flex1UnsafeAssetError, match="Disallowed pickle"):
        safe_load_pixel3dmm_frame(evil_frame)


def test_safetensors_header_inspection(tmp_path: Path) -> None:
    st_path = tmp_path / "tiny.safetensors"
    header = {
        "w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
    }
    h_bytes = json.dumps(header).encode("utf-8")
    st_path.write_bytes(struct.pack("<Q", len(h_bytes)) + h_bytes + b"\x00" * 16)

    info = inspect_safetensors_header(st_path)
    assert info["tensor_count"] == 1
    assert info["dtypes"] == ["F32"]

    # Truncate payload -> must reject
    trunc = tmp_path / "trunc.safetensors"
    trunc.write_bytes(struct.pack("<Q", len(h_bytes)) + h_bytes + b"\x00" * 8)
    with pytest.raises(Flex1UnsafeAssetError, match="Truncated safetensors"):
        inspect_safetensors_header(trunc)


def test_model_config_validation_and_offline_preflight(tmp_path: Path) -> None:
    cfg_path = tmp_path / "model_config.json"
    cfg_path.write_text(json.dumps(FLEX1_EXPECTED_MODEL_CONFIG), encoding="utf-8")
    _, issues = validate_flex1_model_config(cfg_path)
    assert issues == []

    bad = json.loads(json.dumps(FLEX1_EXPECTED_MODEL_CONFIG))
    bad["head_transformer"]["d_expression_codes"] = 12
    cfg_path.write_text(json.dumps(bad), encoding="utf-8")
    _, bad_issues = validate_flex1_model_config(cfg_path)
    assert any("d_expression_codes" in m for m in bad_issues)

    # Empty tmp_path preflight fails cleanly and never opens legacy FLAME pickles
    pf = run_flex1_preflight(
        repo_dir=tmp_path / "missing_repo",
        checkpoint_path=tmp_path / "missing.pt",
        dinov2_dir=tmp_path / "missing_dino",
        manifest_path=tmp_path / "missing_manifest.json",
        repo_root=tmp_path,
    )
    assert not pf.ok_for_inference
    assert not pf.ok_for_character_trial
    assert pf.dependencies["legacy_flame_pickles_used"] is False
    assert len(pf.issues) >= 3

    dep_probe = probe_pixel3dmm_and_flame_access()
    assert dep_probe["flame_registration_required_for_pixel3dmm"] is True
    assert dep_probe["legacy_flame_pickles_used"] is False


def test_shared_grid_naming_convention() -> None:
    paths = [grid_cell_relpath(e, y) for e in GRID_EXPRESSIONS for y in GRID_YAWS_DEG]
    assert len(paths) == 25
    assert paths[0] == "grid/neutral/yaw_-12.png"
    assert "grid/neutral/yaw_+00.png" in paths
    assert "grid/round/yaw_+12.png" in paths
    assert "grid/blink/yaw_-06.png" in paths
    assert "grid/seal/yaw_+06.png" in paths

    with pytest.raises(Flex1ContractError):
        grid_cell_relpath("unknown_expr", 0)
    with pytest.raises(Flex1ContractError):
        grid_cell_relpath("neutral", 0.0)  # type: ignore[arg-type]
