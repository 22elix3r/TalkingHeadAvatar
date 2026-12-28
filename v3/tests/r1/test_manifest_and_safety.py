"""Offline tests for character manifest preflight, safe checkpoint loading, and revision enforcement."""

from __future__ import annotations

import copy
import os
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from v3.portrait.contracts import (
    ControlState,
    EVIDENCE_FIXTURE_ANALYTIC,
    RevisionMismatchError,
    UnsafeCheckpointError,
    load_manifest,
    run_preflight,
)
from v3.portrait.liveportrait_model import (
    StitchingRetargetingNetwork,
    audit_pickle_stream,
    audit_torch_checkpoint_archive,
    load_verified_module_state,
    safe_load_state_dict,
)
from v3.portrait.render import AnalyticFixtureRenderer, build_synthetic_fixture_pack
from v3.portrait.calibrate import calibrate_portrait


REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = REPO_ROOT / "v3/character/manifest.json"


def test_manifest_schema_and_preflight_blocks_unvetted_portrait(tmp_path: Path) -> None:
    manifest = load_manifest(MANIFEST_PATH)
    assert manifest["schema_version"] == 1
    manifest["vetted_by_human"] = False
    assert manifest["shot_contract"]["output_width"] == 1280
    assert manifest["shot_contract"]["output_height"] == 720
    assert manifest["shot_contract"]["moving_region_width"] == 512
    assert manifest["shot_contract"]["master_audio_sample_rate_hz"] == 48000
    assert manifest["shot_contract"]["samples_per_video_frame"] == 1600
    assert manifest["shot_contract"]["pose_bounds_deg"]["yaw"] == [-12.0, 12.0]
    assert manifest["shot_contract"]["pose_bounds_deg"]["pitch"] == [-7.0, 7.0]
    assert manifest["shot_contract"]["pose_bounds_deg"]["roll"] == [-5.0, 5.0]
    assert "InsightFace" in manifest["portrait_model"]["code_reference"]["notes"]

    # Point local_root to empty tmp_path so test is strictly offline & independent of local cache.
    m_offline = copy.deepcopy(manifest)
    m_offline["portrait_model"]["weights_source"]["local_root"] = str(tmp_path / "missing_weights")
    m_offline["character_pack"]["local_root"] = str(tmp_path / "missing_pack")
    pf = run_preflight(m_offline, tmp_path)
    assert not pf.ok_for_qualifying_run
    assert not pf.weights_verified
    assert not pf.portrait_vetted
    assert pf.evidence_class_if_run == EVIDENCE_FIXTURE_ANALYTIC
    assert len(pf.weight_issues) == 5
    assert len(pf.portrait_issues) >= 3
    msg = pf.format_failure()
    assert "Actionable remediation" in msg
    assert "--allow-synthetic-fixture" in msg


def test_pickle_audit_rejects_malicious_payloads_before_torch_load(tmp_path: Path) -> None:
    # 1. Raw non-zip pickle file is rejected outright.
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo should_never_run",))

    raw_pkl = tmp_path / "legacy_evil.pth"
    raw_pkl.write_bytes(pickle.dumps({"x": Evil()}, protocol=4))
    with pytest.raises(UnsafeCheckpointError, match="not a PyTorch zip tensor archive"):
        audit_torch_checkpoint_archive(raw_pkl)

    # 2. Zip archive containing malicious pickle payload is rejected by static opcode audit.
    zip_evil = tmp_path / "zip_evil.pth"
    with zipfile.ZipFile(zip_evil, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"x": Evil()}, protocol=4))
    with pytest.raises(UnsafeCheckpointError, match="Disallowed pickle"):
        safe_load_state_dict(zip_evil)

    # 3. Direct pickle stream with protocol-0 GLOBAL posix/os is rejected.
    with pytest.raises(UnsafeCheckpointError, match="Disallowed pickle"):
        audit_pickle_stream(pickle.dumps(Evil(), protocol=0), "proto0")


def test_safe_loader_accepts_clean_tensors_and_rejects_shape_mismatch(tmp_path: Path) -> None:
    mod = StitchingRetargetingNetwork(input_size=8, hidden_sizes=[12], output_size=4)
    ckpt = tmp_path / "clean.pth"
    torch.save(mod.state_dict(), ckpt)

    audit = audit_torch_checkpoint_archive(ckpt)
    assert audit["size_bytes"] > 0
    assert len(audit["sha256"]) == 64

    sd = safe_load_state_dict(ckpt, expected_sha256=audit["sha256"], expected_size_bytes=audit["size_bytes"])
    mod2 = StitchingRetargetingNetwork(input_size=8, hidden_sizes=[12], output_size=4)
    load_verified_module_state(mod2, sd, module_name="clean_mlp")

    # Wrong SHA-256 rejected
    with pytest.raises(UnsafeCheckpointError, match="SHA-256 mismatch"):
        safe_load_state_dict(ckpt, expected_sha256="0" * 64)

    # Shape mismatch rejected (zero silent padding/truncation)
    wrong_mod = StitchingRetargetingNetwork(input_size=10, hidden_sizes=[12], output_size=4)
    with pytest.raises(UnsafeCheckpointError, match="Tensor shape mismatch"):
        load_verified_module_state(wrong_mod, sd, module_name="wrong_shape")

    # Non-finite weight rejected
    bad_sd = {k: v.clone() for k, v in sd.items()}
    first_k = next(iter(bad_sd))
    bad_sd[first_k].fill_(float("nan"))
    with pytest.raises(UnsafeCheckpointError, match="Non-finite weights"):
        load_verified_module_state(mod2, bad_sd, module_name="nan_mlp")


def test_revision_mismatch_and_wrong_latent_shape_are_fatal() -> None:
    pack = build_synthetic_fixture_pack()
    renderer = AnalyticFixtureRenderer()
    cal = calibrate_portrait(renderer, pack, probe_indices=list(range(16)))

    bad_char = ControlState(
        yaw_deg=0.0,
        character_revision="wrong-char-rev",
        basis_revision=cal.basis_revision,
    )
    with pytest.raises(RevisionMismatchError, match="character_revision"):
        renderer.render_state(bad_char, cal)

    bad_basis = ControlState(
        yaw_deg=0.0,
        character_revision=cal.character_revision,
        basis_revision="basis-deadbeef00000000",
    )
    with pytest.raises(RevisionMismatchError, match="basis_revision"):
        renderer.render_state(bad_basis, cal)

    with pytest.raises(RevisionMismatchError, match="delta_exp shape"):
        renderer.render_delta_exp(np.zeros((20, 3), dtype=np.float32))


def test_portrait_loader_requires_source_specific_geometry(tmp_path: Path) -> None:
    from dataclasses import asdict
    import cv2
    from v3.portrait.contracts import ROIAnchors, sha256_file
    from v3.portrait.render import load_vetted_character_pack

    manifest = load_manifest(MANIFEST_PATH)
    manifest.update(vetted_by_human=True, character_revision="test-only", character_status="test")
    manifest["character_pack"]["local_root"] = str(tmp_path)
    assets = manifest["character_pack"]["assets"]
    for name in ("source_portrait", "clean_backdrop", "subject_matte"):
        path = tmp_path / f"{name}.png"
        assert cv2.imwrite(str(path), np.zeros((720, 1280), dtype=np.uint8))
        assets[name].update(path=path.name, sha256=sha256_file(path),
                            provenance="unit test", license_or_rights="fixture")
    assets["roi_anchors_512"] = None
    assert not run_preflight(manifest, tmp_path).portrait_vetted
    assets["face_crop_transform"]["face_height_px"] = 348
    assets["roi_anchors_512"] = {k: list(v) for k, v in asdict(ROIAnchors()).items()}
    assets["roi_anchors_512"]["mouth_center"] = [248, 326]
    pack = load_vetted_character_pack(manifest, tmp_path)
    assert pack.roi_anchors.mouth_center == (248, 326)
    assert pack.face_height_px == 348
    assets["face_crop_transform"]["rotation_deg"] = 5
    assert not run_preflight(manifest, tmp_path).portrait_vetted
    assets["face_crop_transform"]["rotation_deg"] = 0
    manifest["vetted_by_human"] = "false"
    assert not run_preflight(manifest, tmp_path).portrait_vetted


def test_candidate_preview_preserves_human_gate_and_requires_hashes(tmp_path: Path) -> None:
    import cv2
    from dataclasses import asdict
    from v3.portrait.contracts import EVIDENCE_CANDIDATE, PreflightError, ROIAnchors, sha256_file
    from v3.portrait.render import load_character_pack, load_vetted_character_pack

    manifest = load_manifest(MANIFEST_PATH)
    manifest.update(character_status="fictional_candidate", character_revision="test-01", vetted_by_human=False)
    manifest["character_pack"]["local_root"] = str(tmp_path)
    assets = manifest["character_pack"]["assets"]
    assets["face_crop_transform"]["face_height_px"] = 380
    assets["roi_anchors_512"] = {k: list(v) for k, v in asdict(ROIAnchors()).items()}
    path = tmp_path / "test.png"
    assert cv2.imwrite(str(path), np.zeros((720, 1280), dtype=np.uint8))
    for name in ("source_portrait", "clean_backdrop", "subject_matte"):
        assets[name].update(path=path.name, sha256=sha256_file(path),
                            provenance="unit test", license_or_rights="fixture")
    weights = manifest["portrait_model"]["weights_source"]
    weights["local_root"] = str(tmp_path)
    for spec in weights["files"].values():
        spec.update(relative_path=path.name, size_bytes=path.stat().st_size, sha256=sha256_file(path))
    result = run_preflight(manifest, tmp_path)
    assert result.candidate_ready and not result.portrait_vetted and not result.ok_for_qualifying_run
    with pytest.raises(PreflightError):
        load_vetted_character_pack(manifest, tmp_path)
    assert load_character_pack(manifest, tmp_path, preview=True).evidence_class == EVIDENCE_CANDIDATE
    assets["subject_matte"]["sha256"] = "0" * 64
    with pytest.raises(PreflightError):
        load_character_pack(manifest, tmp_path, preview=True)
