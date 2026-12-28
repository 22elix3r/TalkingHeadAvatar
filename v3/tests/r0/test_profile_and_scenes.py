"""Tests for eval/profile.toml, read-only docs/v3/scenes.json, held-out lines, and asset inspection."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from v3 import REPO_ROOT
from v3.eval.profile import (
    DEFAULT_HELD_OUT_PATH,
    DEFAULT_PROFILE_PATH,
    DEFAULT_SCENES_PATH,
    compute_file_sha256,
    inspect_assets,
    inspect_character_manifest,
    load_held_out_lines,
    load_profile,
    load_scenes,
    missing_required_assets,
)


def test_load_default_profile_invariants() -> None:
    profile = load_profile(DEFAULT_PROFILE_PATH)
    assert profile.schema_version == 1
    assert profile.profile_id == "v3-one-avatar-local-rtx4070tis"
    assert profile.status == "proposed_profile_unmeasured"
    assert len(profile.sha256) == 64

    assert profile.presentation_sample_rate_hz == 48_000
    assert profile.audio_cadence_samples == 480
    assert profile.video_cadence_samples == 1_600
    assert profile.video_fps == 30
    assert profile.startup_pcm_lead_samples == 7_680
    assert profile.irreversible_sender_cap_samples == 1_920
    assert profile.prepared_cap_samples == 30_720
    assert profile.motion_max_future_samples == 3_840
    assert profile.vram_operating_ceiling_mib == 14_080
    assert profile.vram_reserve_mib == 2_296
    assert 44_100 in profile.supported_source_rates_hz
    assert profile.raw["targets"]["measurement_status"] == "target_unmeasured"


def test_load_profile_rejects_invalid_cadence_and_budget(tmp_path: Path) -> None:
    valid_text = DEFAULT_PROFILE_PATH.read_text(encoding="utf-8")

    bad_cadence = tmp_path / "bad_cadence.toml"
    bad_cadence.write_text(valid_text.replace("audio_cadence_samples = 480", "audio_cadence_samples = 512"), encoding="utf-8")
    with pytest.raises(ValueError, match="audio_cadence_samples"):
        load_profile(bad_cadence)

    bad_budget = tmp_path / "bad_budget.toml"
    bad_budget.write_text(valid_text.replace("vram_reserve_mib = 2296", "vram_reserve_mib = 1000"), encoding="utf-8")
    with pytest.raises(ValueError, match="gpu_vram_observed_mib"):
        load_profile(bad_budget)

    with pytest.raises(FileNotFoundError):
        load_profile(tmp_path / "missing.toml")


def test_load_scenes_read_only_and_unchanged() -> None:
    before_sha = compute_file_sha256(DEFAULT_SCENES_PATH)
    catalog = load_scenes(DEFAULT_SCENES_PATH)
    after_sha = compute_file_sha256(DEFAULT_SCENES_PATH)

    assert before_sha == after_sha == catalog.sha256
    assert catalog.schema_version == 1
    assert len(catalog.scenes) == 22
    assert catalog.by_id("S09")["group"] == "redirect"
    assert catalog.by_id("S05")["pair"] == "right"
    assert catalog.by_id("S06")["pair"] == "right"
    assert len(catalog.by_group("redirect")) == 2

    with pytest.raises(KeyError):
        catalog.by_id("S99")


def test_load_held_out_lines() -> None:
    held_out = load_held_out_lines(DEFAULT_HELD_OUT_PATH)
    assert held_out.schema_version == 1
    assert held_out.split == "held_out"
    assert len(held_out.lines) >= 10
    assert any("Bob packed my blue mug" in row["text"] for row in held_out.lines)
    assert any("$12.50" in row["text"] for row in held_out.lines)


def test_character_manifest_absent_allowed_by_default_and_flagged_when_required(tmp_path: Path) -> None:
    profile = load_profile(DEFAULT_PROFILE_PATH)
    absent_char = tmp_path / "character" / "manifest.json"

    # Absent R1 manifest is allowed by default in R0
    records = inspect_assets(profile, repo_root=REPO_ROOT, character_manifest_path=absent_char)
    char_rec = next(r for r in records if r.name == "character_manifest")
    assert char_rec.owner == "r1"
    assert char_rec.status == "absent"
    assert char_rec.required is False
    assert char_rec.sha256 is None
    assert missing_required_assets(records) == []

    # When explicitly required, absent manifest is reported as missing
    records_req = inspect_assets(
        profile,
        repo_root=REPO_ROOT,
        character_manifest_path=absent_char,
        require_character_manifest=True,
    )
    missing = missing_required_assets(records_req)
    assert len(missing) == 1
    assert missing[0].name == "character_manifest"
    assert missing[0].status == "missing"


def test_character_manifest_present_valid_and_invalid(tmp_path: Path) -> None:
    valid_path = tmp_path / "manifest.json"
    valid_path.write_text(
        json.dumps({"character_revision": "char-r1-001", "basis_revision": "lp-basis-001"}),
        encoding="utf-8",
    )
    rec = inspect_character_manifest(valid_path, repo_root=tmp_path)
    assert rec.status == "present"
    assert rec.sha256 == compute_file_sha256(valid_path)
    assert rec.revisions == {"character_revision": "char-r1-001", "basis_revision": "lp-basis-001"}

    invalid_path = tmp_path / "bad_manifest.json"
    invalid_path.write_text("{not valid json", encoding="utf-8")
    bad_rec = inspect_character_manifest(invalid_path, repo_root=tmp_path, required=True)
    assert bad_rec.status == "invalid"
    assert bad_rec.sha256 is None

    nested_path = tmp_path / "nested_manifest.json"
    nested_path.write_text(
        json.dumps(
            {
                "character_revision": "char-r1-nested",
                "character_status": "calibrated",
                "character_pack": {"assets": {"calibration_pack": {"basis_revision": "lp-basis-nested"}}},
            }
        ),
        encoding="utf-8",
    )
    nested_rec = inspect_character_manifest(nested_path, repo_root=tmp_path)
    assert nested_rec.status == "present"
    assert nested_rec.revisions == {
        "character_revision": "char-r1-nested",
        "basis_revision": "lp-basis-nested",
        "character_status": "calibrated",
    }


def test_inspect_assets_reports_missing_scenes_and_extra_assets(tmp_path: Path) -> None:
    profile = load_profile(DEFAULT_PROFILE_PATH)
    records = inspect_assets(
        profile,
        repo_root=REPO_ROOT,
        scenes_path=tmp_path / "missing_scenes.json",
        character_manifest_path=tmp_path / "absent_char.json",
        extra_required_assets=[tmp_path / "missing_voice_prompt.wav"],
    )
    missing = missing_required_assets(records)
    names = {m.name for m in missing}
    assert "scenes_catalog" in names
    assert "extra_asset_0" in names
    assert "character_manifest" not in names
