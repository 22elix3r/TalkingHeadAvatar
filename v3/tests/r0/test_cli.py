"""End-to-end CPU-only CLI tests for v3.eval.replay and v3.bench.device."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from v3 import REPO_ROOT


def _run_module(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_replay_cli_fixtures_list_and_run_all(tmp_path: Path) -> None:
    proc_list = _run_module("v3.eval.replay", "fixtures", "list")
    assert proc_list.returncode == 0
    assert "RuntimeWarning" not in proc_list.stderr
    listing = json.loads(proc_list.stdout)
    names = {f["name"] for f in listing["fixtures"]}
    assert "worked_interruption_yield" in names
    assert "worked_interruption_keep_control" in names
    assert "cadence_480_1600" in names

    out_dir = tmp_path / "r0_out"
    proc_run = _run_module(
        "v3.eval.replay",
        "fixtures",
        "run",
        "--all",
        "--cpu-only",
        "--seed",
        "42",
        "--character-manifest",
        str(tmp_path / "absent_char_manifest.json"),
        "--output-dir",
        str(out_dir),
    )
    assert proc_run.returncode == 0, proc_run.stderr
    report = json.loads(proc_run.stdout)
    assert report["all_passed"] is True
    assert report["matched_pair_check"]["matched_pair_passed"] is True
    assert (out_dir / "worked_interruption_yield.jsonl").exists()
    assert (out_dir / "worked_interruption_yield.manifest.json").exists()

    # Validate emitted trace via CLI
    proc_val = _run_module(
        "v3.eval.replay",
        "validate",
        str(out_dir / "worked_interruption_yield.jsonl"),
        "--expected-character-revision",
        "char-fixture-v1",
        "--expected-basis-revision",
        "basis-fixture-v1",
    )
    assert proc_val.returncode == 0, proc_val.stderr
    val_out = json.loads(proc_val.stdout)
    assert val_out["ok"] is True


def test_replay_cli_failure_cases_and_missing_assets(tmp_path: Path) -> None:
    # Missing required extra asset returns exit code 2
    proc_missing_asset = _run_module(
        "v3.eval.replay",
        "fixtures",
        "run",
        "cadence_480_1600",
        "--cpu-only",
        "--require-asset",
        str(tmp_path / "missing_weights.safetensors"),
        "--output-dir",
        str(tmp_path / "out_missing"),
    )
    assert proc_missing_asset.returncode == 2
    rep = json.loads(proc_missing_asset.stdout)
    assert rep["all_passed"] is False
    assert len(rep["missing_required_assets"]) == 1

    # Missing required character manifest returns exit code 2
    proc_missing_char = _run_module(
        "v3.eval.replay",
        "manifest",
        "--cpu-only",
        "--character-manifest",
        str(tmp_path / "absent_character.json"),
        "--require-character-manifest",
    )
    assert proc_missing_char.returncode == 2
    assert "missing required assets" in proc_missing_char.stderr

    # Invalid JSONL fails validate with exit code 1
    bad_trace = tmp_path / "bad.jsonl"
    bad_trace.write_text('{"schema_version": 99, "event": "audio.emit"}\n', encoding="utf-8")
    proc_bad = _run_module("v3.eval.replay", "validate", str(bad_trace))
    assert proc_bad.returncode == 1
    val_payload = json.loads(proc_bad.stdout)
    assert val_payload["ok"] is False

    # Unknown fixture name returns exit code 2
    proc_unknown = _run_module("v3.eval.replay", "fixtures", "run", "no_such_fixture")
    assert proc_unknown.returncode == 2


def test_replay_cli_scenes_and_manifest(tmp_path: Path) -> None:
    proc_scenes = _run_module("v3.eval.replay", "scenes", "--group", "redirect")
    assert proc_scenes.returncode == 0
    payload = json.loads(proc_scenes.stdout)
    assert payload["total_scenes"] == 22
    assert payload["matched_scenes"] == 2
    assert [s["id"] for s in payload["scenes"]] == ["S09", "S10"]

    man_file = tmp_path / "manifest.json"
    proc_man = _run_module(
        "v3.eval.replay",
        "manifest",
        "--cpu-only",
        "--character-manifest",
        str(tmp_path / "absent_r1_manifest.json"),
        "--output",
        str(man_file),
    )
    assert proc_man.returncode == 0, proc_man.stderr
    assert man_file.exists()
    man = json.loads(man_file.read_text(encoding="utf-8"))
    assert man["revisions"]["character_manifest_status"] == "absent"
    assert man["gate_claims"]["acceptance_gate_passed"] is False


def test_device_cli_cpu_only_and_error_handling(tmp_path: Path) -> None:
    snap_path = tmp_path / "snap.json"
    proc_snap = _run_module("v3.bench.device", "snapshot", "--cpu-only", "--output", str(snap_path))
    assert proc_snap.returncode == 0, proc_snap.stderr
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    assert snap["gpu_probe_mode"] == "cpu-only"
    assert snap["cpu_memory"]["logical_cores"] >= 1

    trace_path = tmp_path / "tel.jsonl"
    sum_path = tmp_path / "sum.json"
    proc_sample = _run_module(
        "v3.bench.device",
        "sample",
        "--duration-s",
        "0.05",
        "--interval-ms",
        "25",
        "--cpu-only",
        "--output",
        str(trace_path),
        "--summary-output",
        str(sum_path),
    )
    assert proc_sample.returncode == 0, proc_sample.stderr
    assert trace_path.exists()
    assert sum_path.exists()

    proc_sum = _run_module("v3.bench.device", "summarize", str(trace_path))
    assert proc_sum.returncode == 0, proc_sum.stderr
    summary = json.loads(proc_sum.stdout)
    assert summary["sample_count"] >= 1

    proc_missing = _run_module("v3.bench.device", "summarize", str(tmp_path / "nope.jsonl"))
    assert proc_missing.returncode == 1
