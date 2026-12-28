"""Run manifest builder and validator with git/asset/device provenance for V3 R0."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping, Sequence

from v3 import REPO_ROOT, __version__
from v3.bench.device import DeviceSnapshot, collect_device_snapshot
from v3.eval.profile import (
    AssetRecord,
    EvalProfile,
    compute_file_sha256,
    inspect_assets,
    load_profile,
)
from v3.eval.schema import ClockMapping, TRACE_KINDS, ValidationIssue

MANIFEST_SCHEMA_VERSION = 1
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COLD_OR_WARM_VALUES = frozenset({"synthetic_fixture", "cold", "warm", "unmeasured"})


def collect_git_provenance(repo_root: Path = REPO_ROOT, timeout_s: float = 3.0) -> dict[str, Any]:
    """Read-only git HEAD, branch, dirty flag, and working-tree diff digest."""
    def _git(*args: str) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                ["git", "-C", str(repo_root), *args],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return None

    head_proc = _git("rev-parse", "HEAD")
    if head_proc is None or head_proc.returncode != 0:
        return {
            "git_available": False,
            "head_sha": None,
            "branch": None,
            "dirty": None,
            "tracked_diff_sha256": None,
            "status_digest_sha256": None,
        }

    head_sha = head_proc.stdout.strip()
    branch_proc = _git("rev-parse", "--abbrev-ref", "HEAD")
    branch = branch_proc.stdout.strip() if branch_proc and branch_proc.returncode == 0 else None

    status_proc = _git("status", "--porcelain")
    status_text = status_proc.stdout if status_proc and status_proc.returncode == 0 else ""
    dirty = bool(status_text.strip())
    status_digest = hashlib.sha256(status_text.encode("utf-8")).hexdigest()

    diff_proc = _git("diff", "HEAD")
    diff_text = diff_proc.stdout if diff_proc and diff_proc.returncode == 0 else ""
    tracked_diff_sha256 = hashlib.sha256(diff_text.encode("utf-8")).hexdigest()

    return {
        "git_available": True,
        "head_sha": head_sha,
        "branch": branch,
        "dirty": dirty,
        "tracked_diff_sha256": tracked_diff_sha256,
        "status_digest_sha256": status_digest,
    }


def build_run_manifest(
    *,
    run_id: str,
    trace_kind: str = "synthetic",
    cold_or_warm: str = "synthetic_fixture",
    seed: int | None = 0,
    fixture_or_mode: str = "r0_replay",
    profile: EvalProfile | None = None,
    profile_path: Path | None = None,
    scenes_path: Path | None = None,
    held_out_path: Path | None = None,
    character_manifest_path: Path | None = None,
    require_character_manifest: bool = False,
    extra_required_assets: Sequence[Path] = (),
    asset_records: Sequence[AssetRecord] | None = None,
    clock_mappings: Sequence[ClockMapping] = (),
    device_snapshot: DeviceSnapshot | Mapping[str, Any] | None = None,
    cpu_only: bool = False,
    trace_path: Path | None = None,
    trace_event_count: int | None = None,
    trace_schema_valid: bool | None = None,
    repo_root: Path = REPO_ROOT,
    created_utc: str | None = None,
    git_provenance: Mapping[str, Any] | None = None,
    extra_notes: Sequence[str] = (),
) -> dict[str, Any]:
    """Assemble a complete V3 run manifest with provenance, hashes, and device telemetry."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    if trace_kind not in TRACE_KINDS:
        raise ValueError(f"trace_kind must be one of {sorted(TRACE_KINDS)}, got {trace_kind!r}")
    if cold_or_warm not in COLD_OR_WARM_VALUES:
        raise ValueError(
            f"cold_or_warm must be one of {sorted(COLD_OR_WARM_VALUES)}, got {cold_or_warm!r}"
        )

    eff_profile = profile or (load_profile(profile_path) if profile_path else load_profile())
    records = list(
        asset_records
        if asset_records is not None
        else inspect_assets(
            eff_profile,
            repo_root=repo_root,
            scenes_path=scenes_path,
            held_out_path=held_out_path,
            character_manifest_path=character_manifest_path,
            require_character_manifest=require_character_manifest,
            extra_required_assets=extra_required_assets,
        )
    )

    if device_snapshot is None:
        device_dict = collect_device_snapshot(
            cpu_only=cpu_only,
            profile_path=eff_profile.path,
            disk_probe_path=repo_root,
            trace_kind="measured",
        ).to_dict()
    elif isinstance(device_snapshot, DeviceSnapshot):
        device_dict = device_snapshot.to_dict()
    else:
        device_dict = dict(device_snapshot)

    git_info = dict(git_provenance) if git_provenance is not None else collect_git_provenance(repo_root)

    char_record = next((r for r in records if r.name == "character_manifest"), None)
    char_rev = char_record.revisions.get("character_revision") if char_record else None
    basis_rev = char_record.revisions.get("basis_revision") if char_record else None

    absent_or_missing = [
        {"name": r.name, "path": r.path, "owner": r.owner, "required": r.required, "status": r.status}
        for r in records
        if r.status in {"absent", "missing", "invalid"}
    ]

    trace_output: dict[str, Any] | None = None
    if trace_path is not None:
        if trace_path.exists():
            trace_sha = compute_file_sha256(trace_path)
            try:
                rel_trace = trace_path.resolve().relative_to(repo_root.resolve()).as_posix()
            except ValueError:
                rel_trace = trace_path.name
            trace_output = {
                "path": rel_trace,
                "sha256": trace_sha,
                "event_count": trace_event_count,
                "schema_valid": trace_schema_valid,
            }
        else:
            trace_output = {
                "path": trace_path.name,
                "sha256": None,
                "event_count": trace_event_count,
                "schema_valid": False,
                "status": "missing",
            }

    utc = (
        datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        if created_utc is None
        else created_utc
    )

    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "v3_package_version": __version__,
        "run_id": run_id,
        "created_utc": utc,
        "trace_kind": trace_kind,
        "cold_or_warm": cold_or_warm,
        "seed": seed,
        "fixture_or_mode": fixture_or_mode,
        "profile": {
            "profile_id": eff_profile.profile_id,
            "status": eff_profile.status,
            "sha256": eff_profile.sha256,
        },
        "code_provenance": git_info,
        "revisions": {
            "character_revision": char_rev,
            "basis_revision": basis_rev,
            "character_manifest_status": char_record.status if char_record else "absent",
            "voice_direction_status": eff_profile.raw.get("assets", {}).get(
                "voice_direction_status", "pending_r2"
            ),
        },
        "clocks": {
            "presentation_sample_rate_hz": eff_profile.presentation_sample_rate_hz,
            "audio_cadence_samples": eff_profile.audio_cadence_samples,
            "video_cadence_samples": eff_profile.video_cadence_samples,
            "video_fps": eff_profile.video_fps,
            "capture_sample_rate_hz": eff_profile.capture_sample_rate_hz,
            "clock_mappings": [cm.to_dict() for cm in clock_mappings],
        },
        "assets": [r.to_dict() for r in records],
        "missing_or_absent_assets": absent_or_missing,
        "device": device_dict,
        "trace_output": trace_output,
        "gate_claims": {
            "acceptance_gate_passed": False,
            "visual_quality_measured": False,
            "speech_quality_measured": False,
            "coload_hardware_measured": False,
            "note": (
                "R0 harness, schema, replay, and device telemetry only; visual, voice, "
                "conversational, and end-to-end acceptance gates remain open until measured."
            ),
        },
        "notes": list(extra_notes),
    }


def validate_run_manifest(manifest: Mapping[str, Any]) -> list[ValidationIssue]:
    """Validate structural integrity, hashes, and claim honesty of a run manifest."""
    issues: list[ValidationIssue] = []
    if not isinstance(manifest, Mapping):
        return [ValidationIssue(code="manifest_not_object", message="Manifest must be a JSON object")]

    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        issues.append(
            ValidationIssue(
                code="invalid_manifest_schema_version",
                message=f"schema_version must be {MANIFEST_SCHEMA_VERSION}",
                field="schema_version",
            )
        )

    for req_str in ("run_id", "created_utc", "trace_kind", "cold_or_warm", "fixture_or_mode"):
        val = manifest.get(req_str)
        if not isinstance(val, str) or not val.strip():
            issues.append(
                ValidationIssue(
                    code="missing_manifest_field",
                    message=f"Required manifest field {req_str!r} must be a non-empty string",
                    field=req_str,
                )
            )

    tk = manifest.get("trace_kind")
    if isinstance(tk, str) and tk not in TRACE_KINDS:
        issues.append(
            ValidationIssue(
                code="invalid_manifest_trace_kind",
                message=f"trace_kind must be in {sorted(TRACE_KINDS)}",
                field="trace_kind",
            )
        )

    cow = manifest.get("cold_or_warm")
    if isinstance(cow, str) and cow not in COLD_OR_WARM_VALUES:
        issues.append(
            ValidationIssue(
                code="invalid_cold_or_warm",
                message=f"cold_or_warm must be in {sorted(COLD_OR_WARM_VALUES)}",
                field="cold_or_warm",
            )
        )

    profile = manifest.get("profile")
    if not isinstance(profile, Mapping) or not SHA256_RE.match(str(profile.get("sha256", ""))):
        issues.append(
            ValidationIssue(
                code="invalid_profile_hash",
                message="profile.sha256 must be a valid 64-character hex SHA-256",
                field="profile.sha256",
            )
        )

    assets = manifest.get("assets")
    if not isinstance(assets, list) or not assets:
        issues.append(
            ValidationIssue(
                code="missing_assets_list",
                message="assets must be a non-empty list",
                field="assets",
            )
        )
    else:
        for idx, asset in enumerate(assets):
            if not isinstance(asset, Mapping):
                issues.append(
                    ValidationIssue(
                        code="invalid_asset_entry",
                        message=f"assets[{idx}] must be an object",
                        field=f"assets[{idx}]",
                    )
                )
                continue
            status = asset.get("status")
            sha = asset.get("sha256")
            if status == "present":
                if not isinstance(sha, str) or not SHA256_RE.match(sha):
                    issues.append(
                        ValidationIssue(
                            code="present_asset_missing_sha256",
                            message=f"Present asset {asset.get('name')!r} must have valid sha256",
                            field=f"assets[{idx}].sha256",
                        )
                    )
            elif status in {"absent", "missing"}:
                if sha is not None:
                    issues.append(
                        ValidationIssue(
                            code="absent_asset_has_hash",
                            message=f"Absent/missing asset {asset.get('name')!r} must not carry a hash",
                            field=f"assets[{idx}].sha256",
                        )
                    )

    device = manifest.get("device")
    if not isinstance(device, Mapping) or "monotonic_ns" not in device or "cpu_memory" not in device:
        issues.append(
            ValidationIssue(
                code="invalid_device_provenance",
                message="device section must contain a valid DeviceSnapshot payload",
                field="device",
            )
        )

    gate_claims = manifest.get("gate_claims")
    if isinstance(gate_claims, Mapping):
        if tk == "synthetic" and gate_claims.get("acceptance_gate_passed") is True:
            issues.append(
                ValidationIssue(
                    code="synthetic_cannot_pass_acceptance_gate",
                    message="Synthetic fixture traces must never claim acceptance_gate_passed=True",
                    field="gate_claims.acceptance_gate_passed",
                )
            )
    else:
        issues.append(
            ValidationIssue(
                code="missing_gate_claims",
                message="gate_claims section is required",
                field="gate_claims",
            )
        )

    return issues


def write_manifest(manifest: Mapping[str, Any], path: Path) -> None:
    """Write formatted JSON manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
