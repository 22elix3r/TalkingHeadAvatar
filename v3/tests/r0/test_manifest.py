"""Tests for V3 run manifest provenance, hashes, missing assets, and honest gate claims."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

from v3.eval.manifest import (
    build_run_manifest,
    collect_git_provenance,
    validate_run_manifest,
    write_manifest,
)
from v3.eval.schema import ClockMapping


def test_build_and_validate_manifest_with_absent_character_manifest(tmp_path: Path) -> None:
    absent_char = tmp_path / "absent_character_manifest.json"
    manifest = build_run_manifest(
        run_id="r0-test-manifest",
        trace_kind="synthetic",
        cold_or_warm="synthetic_fixture",
        seed=42,
        character_manifest_path=absent_char,
        cpu_only=True,
        clock_mappings=[
            ClockMapping(
                source_clock_id="caller-capture-16k",
                target_clock_id="presentation-48k",
                offset_ns=0,
                drift_ppm=0.0,
                uncertainty_ns=1_000_000,
            )
        ],
        created_utc="2026-12-28T00:00:00Z",
    )
    issues = validate_run_manifest(manifest)
    assert issues == []
    assert manifest["revisions"]["character_manifest_status"] == "absent"
    assert manifest["revisions"]["character_revision"] is None
    assert manifest["gate_claims"]["acceptance_gate_passed"] is False
    assert manifest["device"]["gpu_probe_mode"] == "cpu-only"
    assert any(a["name"] == "character_manifest" and a["status"] == "absent" for a in manifest["assets"])
    assert any(a["name"] == "scenes_catalog" and a["status"] == "present" for a in manifest["assets"])

    out = tmp_path / "manifest.json"
    write_manifest(manifest, out)
    reloaded = json.loads(out.read_text(encoding="utf-8"))
    assert validate_run_manifest(reloaded) == []


def test_build_manifest_with_present_character_manifest(tmp_path: Path) -> None:
    char_file = tmp_path / "manifest.json"
    char_file.write_text(
        json.dumps({"character_revision": "char-adult-v1", "basis_revision": "lp-2026-v1"}),
        encoding="utf-8",
    )
    manifest = build_run_manifest(
        run_id="r0-with-char",
        character_manifest_path=char_file,
        cpu_only=True,
    )
    assert validate_run_manifest(manifest) == []
    assert manifest["revisions"]["character_manifest_status"] == "present"
    assert manifest["revisions"]["character_revision"] == "char-adult-v1"
    assert manifest["revisions"]["basis_revision"] == "lp-2026-v1"


def test_validate_manifest_rejects_fabricated_claims_and_hashes(tmp_path: Path) -> None:
    base = build_run_manifest(
        run_id="r0-neg",
        character_manifest_path=tmp_path / "absent.json",
        cpu_only=True,
    )

    # Synthetic trace cannot claim acceptance_gate_passed == True
    bad_claim = copy.deepcopy(base)
    bad_claim["gate_claims"]["acceptance_gate_passed"] = True
    assert any(i.code == "synthetic_cannot_pass_acceptance_gate" for i in validate_run_manifest(bad_claim))

    # Absent asset must NOT carry a fabricated hash
    bad_absent = copy.deepcopy(base)
    for asset in bad_absent["assets"]:
        if asset["name"] == "character_manifest":
            asset["sha256"] = "0" * 64
    assert any(i.code == "absent_asset_has_hash" for i in validate_run_manifest(bad_absent))

    # Present asset missing SHA-256
    bad_present = copy.deepcopy(base)
    bad_present["assets"][0]["sha256"] = "not-a-sha256"
    assert any(i.code == "present_asset_missing_sha256" for i in validate_run_manifest(bad_present))

    # Invalid profile hash
    bad_prof = copy.deepcopy(base)
    bad_prof["profile"]["sha256"] = "short"
    assert any(i.code == "invalid_profile_hash" for i in validate_run_manifest(bad_prof))


def test_git_provenance_degrades_cleanly_outside_git_repo(tmp_path: Path) -> None:
    info = collect_git_provenance(repo_root=tmp_path)
    assert info["git_available"] is False
    assert info["head_sha"] is None

    # Exercise both branches even when this suite comes from a source archive.
    git = ["git", "-C", str(tmp_path)]
    subprocess.run([*git, "init", "-q", "--object-format=sha1"], check=True)
    subprocess.run([
        *git, "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid",
        "-c", "core.hooksPath=/dev/null", "commit", "--no-gpg-sign", "--allow-empty",
        "-qm", "Fixture for provenance checks",
    ], check=True)
    repo_info = collect_git_provenance(repo_root=tmp_path)
    assert repo_info["git_available"] is True
    assert isinstance(repo_info["head_sha"], str) and len(repo_info["head_sha"]) == 40
    assert isinstance(repo_info["tracked_diff_sha256"], str) and len(repo_info["tracked_diff_sha256"]) == 64
