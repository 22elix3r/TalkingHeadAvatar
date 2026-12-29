"""Pure-CPU tests for LivePortrait asset/calibration preflight and configuration errors."""

from __future__ import annotations

import copy
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from v3 import REPO_ROOT
from v3.live_render import (
    ALL_CONTROL_NAMES,
    AssetValidationError,
    ENV_CALIBRATION,
    ENV_COMPILE,
    ENV_DEVICE,
    ENV_FP16,
    ENV_JPEG_QUALITY,
    ENV_MANIFEST,
    ENV_STAMP_DISCLOSURE,
    ENV_WARMUP_FRAMES,
    LivePortraitBackend,
    LivePortraitConfig,
    LiveRevisionMismatchError,
    Renderer,
    resolve_calibration_path,
    validate_liveportrait_assets,
)
from v3.portrait.contracts import (
    CalibrationPack,
    EVIDENCE_FIXTURE_ANALYTIC,
    EVIDENCE_VETTED_REAL,
    OBSERVATION_CHANNELS,
    ROIAnchors,
    RevisionMismatchError,
    compute_basis_revision,
    load_manifest,
    sha256_file,
)

REPO_MANIFEST_PATH = REPO_ROOT / "v3/character/manifest.json"


def _make_valid_calibration(
    *,
    character_id: str,
    character_revision: str,
    evidence_class: str = EVIDENCE_VETTED_REAL,
    pose_bounds_deg: dict[str, list[float]] | None = None,
) -> CalibrationPack:
    control_names = list(ALL_CONTROL_NAMES)
    control_basis = [[0.0] * 63 for _ in control_names]
    for i in range(len(control_names)):
        control_basis[i][i] = 0.01
    control_bounds = {k: [-1.0, 1.0] for k in control_names}
    pb = pose_bounds_deg or {"yaw": [-12.0, 12.0], "pitch": [-7.0, 7.0], "roll": [-5.0, 5.0]}
    basis_rev = compute_basis_revision(
        character_revision=character_revision,
        control_names=control_names,
        control_basis=control_basis,
        control_bounds=control_bounds,
        pose_bounds_deg=pb,
    )
    return CalibrationPack(
        schema_version=1,
        character_id=character_id,
        character_revision=character_revision,
        basis_revision=basis_rev,
        evidence_class=evidence_class,
        observer_kind="dense_optical_flow_roi",
        control_names=control_names,
        observation_names=list(OBSERVATION_CHANNELS),
        latent_dim=63,
        probe_eps=0.025,
        lambda_leak=8.0,
        lambda_reg=0.01,
        jacobian=[[0.0] * 63 for _ in OBSERVATION_CHANNELS],
        control_basis=control_basis,
        control_response=[[0.0] * len(control_names) for _ in OBSERVATION_CHANNELS],
        control_bounds=control_bounds,
        pose_bounds_deg=pb,
        leakage_summary={k: 0.0 for k in control_names},
        phoneme_pose_checks={"all_yaws_distinct": True},
    )


def _create_isolated_asset_tree(
    tmp_path: Path,
    *,
    write_manifest_calibration: bool = True,
    write_rotation_final_calibration: bool = False,
) -> tuple[Path, Path, dict]:
    """Create an offline temp repo tree with SHA-256 verified manifest, files, and calibration."""
    manifest = copy.deepcopy(load_manifest(REPO_MANIFEST_PATH))
    manifest["vetted_by_human"] = True
    manifest["character_status"] = "fictional_appearance_approved"
    manifest["character_revision"] = "banana01-unit-v1"

    weights_dir = tmp_path / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    manifest["portrait_model"]["weights_source"]["local_root"] = str(weights_dir)
    for key, spec in manifest["portrait_model"]["weights_source"]["files"].items():
        wfile = weights_dir / f"{key}.pth"
        wfile.write_bytes(f"dummy-verified-weight-{key}".encode("utf-8"))
        spec["relative_path"] = wfile.name
        spec["size_bytes"] = wfile.stat().st_size
        spec["sha256"] = sha256_file(wfile)

    pack_dir = tmp_path / "banana01"
    pack_dir.mkdir(parents=True, exist_ok=True)
    manifest["character_pack"]["local_root"] = str(pack_dir)
    assets = manifest["character_pack"]["assets"]
    assets["face_crop_transform"].update(
        center_xy_px=[640, 293],
        crop_size_px=512.0,
        face_height_px=379,
        rotation_deg=0.0,
    )
    assets["roi_anchors_512"] = {k: list(v) for k, v in asdict(ROIAnchors()).items()}
    for key in ("source_portrait", "clean_backdrop", "subject_matte"):
        pfile = pack_dir / f"{key}.png"
        pfile.write_bytes(f"dummy-verified-image-{key}".encode("utf-8"))
        assets[key]["path"] = pfile.name
        assets[key]["sha256"] = sha256_file(pfile)
        assets[key]["provenance"] = "unit test fictional asset"
        assets[key]["license_or_rights"] = "unit test"

    cal_rel = "banana01/calibration.json"
    assets["calibration_pack"]["path"] = cal_rel
    assets["calibration_pack"]["basis_revision"] = None

    cal_pack = _make_valid_calibration(
        character_id=manifest["character_id"],
        character_revision=manifest["character_revision"],
    )
    cal_path = tmp_path / cal_rel
    if write_manifest_calibration:
        cal_pack.save(cal_path)
    if write_rotation_final_calibration:
        rot_cal = tmp_path / "v3/artifacts/r1/rotation_final/calibration.json"
        cal_pack.save(rot_cal)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path, cal_path, manifest


def test_default_renderer_uses_real_liveportrait_backend_without_touching_gpu() -> None:
    renderer = Renderer()
    assert isinstance(renderer._backend, LivePortraitBackend)
    assert renderer.is_started is False
    assert renderer.stats()["state"] == "created"
    assert renderer.stats()["transport"]["codec"] == "jpeg"
    assert renderer.stats()["transport"]["nvenc_qualified"] is False


def test_cpu_preflight_succeeds_on_verified_assets_and_rotation_final_fallback(tmp_path: Path) -> None:
    # 1. Manifest calibration path exists
    manifest_path, cal_path, _ = _create_isolated_asset_tree(
        tmp_path,
        write_manifest_calibration=True,
        write_rotation_final_calibration=False,
    )
    cfg = LivePortraitConfig(repo_root=tmp_path, manifest_path=manifest_path)
    validated = validate_liveportrait_assets(cfg)
    assert validated.calibration_path == cal_path
    assert validated.calibration.character_revision == "banana01-unit-v1"
    assert validated.preflight.ok_for_qualifying_run is True

    # 2. Manifest calibration absent, verified rotation_final calibration exists
    tmp2 = tmp_path / "fallback_case"
    manifest_path2, _, _ = _create_isolated_asset_tree(
        tmp2,
        write_manifest_calibration=False,
        write_rotation_final_calibration=True,
    )
    cfg2 = LivePortraitConfig(repo_root=tmp2, manifest_path=manifest_path2)
    validated2 = validate_liveportrait_assets(cfg2)
    assert validated2.calibration_path == tmp2 / "v3/artifacts/r1/rotation_final/calibration.json"


def test_missing_assets_or_missing_calibration_fail_explicitly_without_offline_prepass(tmp_path: Path) -> None:
    # Missing manifest
    with pytest.raises(AssetValidationError, match="Failed to load character manifest"):
        validate_liveportrait_assets(
            LivePortraitConfig(repo_root=tmp_path, manifest_path=tmp_path / "does_not_exist.json")
        )

    # Missing calibration (neither manifest path nor rotation_final exists) -> explicit error, no prepass
    manifest_path, _, _ = _create_isolated_asset_tree(
        tmp_path,
        write_manifest_calibration=False,
        write_rotation_final_calibration=False,
    )
    with pytest.raises(AssetValidationError, match="does not run an offline calibration prepass"):
        validate_liveportrait_assets(LivePortraitConfig(repo_root=tmp_path, manifest_path=manifest_path))

    # Explicit calibration path missing -> NEVER falls back to rotation_final even if present
    tmp2 = tmp_path / "explicit_missing"
    manifest_path2, _, manifest2 = _create_isolated_asset_tree(
        tmp2,
        write_manifest_calibration=False,
        write_rotation_final_calibration=True,
    )
    with pytest.raises(AssetValidationError, match="explicit path"):
        resolve_calibration_path(
            manifest=manifest2,
            repo_root=tmp2,
            explicit_path=tmp2 / "missing_explicit_cal.json",
        )

    # Renderer.start() fails explicitly on pure CPU before importing torch when assets are missing
    renderer = Renderer(manifest_path=manifest_path, calibration_path=tmp_path / "missing_cal.json")
    with pytest.raises(AssetValidationError):
        renderer.start()


def test_unvetted_corrupt_weights_or_bad_shot_contract_fail_explicitly(tmp_path: Path) -> None:
    manifest_path, _, manifest = _create_isolated_asset_tree(tmp_path)

    # 1. Unvetted character rejected
    unvetted = copy.deepcopy(manifest)
    unvetted["vetted_by_human"] = False
    p_unvet = tmp_path / "unvetted.json"
    p_unvet.write_text(json.dumps(unvetted), encoding="utf-8")
    with pytest.raises(AssetValidationError, match="preflight failed"):
        validate_liveportrait_assets(LivePortraitConfig(repo_root=tmp_path, manifest_path=p_unvet))

    # 2. Bad shot contract resolution rejected
    bad_shot = copy.deepcopy(manifest)
    bad_shot["shot_contract"]["output_width"] = 640
    p_shot = tmp_path / "bad_shot.json"
    p_shot.write_text(json.dumps(bad_shot), encoding="utf-8")
    with pytest.raises(AssetValidationError, match="shot_contract.output_width"):
        validate_liveportrait_assets(LivePortraitConfig(repo_root=tmp_path, manifest_path=p_shot))

    # 3. Corrupted weight file SHA-256 rejected
    weight_file = tmp_path / "weights/warping_module.pth"
    orig_bytes = weight_file.read_bytes()
    weight_file.write_bytes(b"X" * len(orig_bytes))
    try:
        with pytest.raises(AssetValidationError, match="SHA-256 mismatch"):
            validate_liveportrait_assets(LivePortraitConfig(repo_root=tmp_path, manifest_path=manifest_path))
    finally:
        weight_file.write_bytes(orig_bytes)

    # 4. Corrupted portrait file SHA-256 rejected
    portrait_file = tmp_path / "banana01/source_portrait.png"
    orig_img = portrait_file.read_bytes()
    portrait_file.write_bytes(b"corrupted-portrait")
    try:
        with pytest.raises(AssetValidationError, match="SHA-256 mismatch"):
            validate_liveportrait_assets(LivePortraitConfig(repo_root=tmp_path, manifest_path=manifest_path))
    finally:
        portrait_file.write_bytes(orig_img)


def test_tampered_wrong_revision_or_synthetic_calibration_fail_explicitly(tmp_path: Path) -> None:
    manifest_path, cal_path, manifest = _create_isolated_asset_tree(
        tmp_path,
        write_manifest_calibration=True,
        write_rotation_final_calibration=True,
    )
    orig_cal_text = cal_path.read_text(encoding="utf-8")

    # 1. Tampered basis weight (fails basis_revision digest check, and MUST NOT fall back to rotation_final!)
    tampered = json.loads(orig_cal_text)
    tampered["control_basis"][0][0] = 0.0999
    cal_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(LiveRevisionMismatchError) as exc_info:
        validate_liveportrait_assets(LivePortraitConfig(repo_root=tmp_path, manifest_path=manifest_path))
    assert isinstance(exc_info.value, RevisionMismatchError)

    # 2. Wrong character_revision in calibration
    wrong_char = _make_valid_calibration(
        character_id=manifest["character_id"],
        character_revision="some-other-character-v9",
    )
    wrong_char.save(cal_path)
    with pytest.raises(LiveRevisionMismatchError, match="character_revision"):
        validate_liveportrait_assets(LivePortraitConfig(repo_root=tmp_path, manifest_path=manifest_path))

    # 3. Analytic/synthetic calibration rejected for real live rendering
    synth_cal = _make_valid_calibration(
        character_id=manifest["character_id"],
        character_revision=manifest["character_revision"],
        evidence_class=EVIDENCE_FIXTURE_ANALYTIC,
    )
    synth_cal.save(cal_path)
    with pytest.raises(AssetValidationError, match="evidence_class"):
        validate_liveportrait_assets(LivePortraitConfig(repo_root=tmp_path, manifest_path=manifest_path))

    # 4. Pose bounds mismatch vs manifest rejected
    bad_pb = _make_valid_calibration(
        character_id=manifest["character_id"],
        character_revision=manifest["character_revision"],
        pose_bounds_deg={"yaw": [-20.0, 20.0], "pitch": [-7.0, 7.0], "roll": [-5.0, 5.0]},
    )
    bad_pb.save(cal_path)
    with pytest.raises(LiveRevisionMismatchError, match="pose_bounds.yaw"):
        validate_liveportrait_assets(LivePortraitConfig(repo_root=tmp_path, manifest_path=manifest_path))

    # 5. Malformed JSON rejected
    cal_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(AssetValidationError, match="Failed to load calibration pack"):
        validate_liveportrait_assets(LivePortraitConfig(repo_root=tmp_path, manifest_path=manifest_path))


def test_env_configuration_and_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(ENV_MANIFEST, str(tmp_path / "m.json"))
    monkeypatch.setenv(ENV_CALIBRATION, str(tmp_path / "c.json"))
    monkeypatch.setenv(ENV_DEVICE, "cuda:0")
    monkeypatch.setenv(ENV_COMPILE, "0")
    monkeypatch.setenv(ENV_FP16, "false")
    monkeypatch.setenv(ENV_STAMP_DISCLOSURE, "no")
    monkeypatch.setenv(ENV_WARMUP_FRAMES, "2")
    monkeypatch.setenv(ENV_JPEG_QUALITY, "92")

    cfg = LivePortraitConfig.from_env()
    assert cfg.manifest_path == tmp_path / "m.json"
    assert cfg.calibration_path == tmp_path / "c.json"
    assert cfg.device == "cuda:0"
    assert cfg.compile_models is False
    assert cfg.use_fp16 is False
    assert cfg.stamp_disclosure is False
    assert cfg.warmup_frames == 2

    renderer = Renderer()
    assert renderer._encoder.quality == 92

    # Invalid env values fail explicitly
    monkeypatch.setenv(ENV_COMPILE, "maybe")
    with pytest.raises(ValueError, match=ENV_COMPILE):
        LivePortraitConfig.from_env()
    monkeypatch.setenv(ENV_COMPILE, "1")

    monkeypatch.setenv(ENV_DEVICE, "cuda:abc")
    with pytest.raises(ValueError, match="Unsupported device"):
        LivePortraitConfig.from_env()
    monkeypatch.setenv(ENV_DEVICE, "cuda")

    monkeypatch.setenv(ENV_JPEG_QUALITY, "not_an_int")
    with pytest.raises(ValueError, match=ENV_JPEG_QUALITY):
        Renderer()


def test_repo_banana01_assets_cpu_preflight_when_local_pack_present() -> None:
    """When local ignored banana01 pack + weights + calibration exist, CPU preflight passes cleanly."""
    manifest = load_manifest(REPO_MANIFEST_PATH)
    w_root = REPO_ROOT / manifest["portrait_model"]["weights_source"]["local_root"]
    c_root = REPO_ROOT / manifest["character_pack"]["local_root"]
    if not (w_root.is_dir() and c_root.is_dir()):
        pytest.skip("Local ignored R1 weights/banana01 assets not provisioned in this checkout.")

    validated = validate_liveportrait_assets(LivePortraitConfig())
    assert validated.calibration.character_revision == "banana01-gemini-v1"
    assert validated.calibration.evidence_class == EVIDENCE_VETTED_REAL
    assert validated.preflight.ok_for_qualifying_run is True
