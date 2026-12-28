"""Tests for v3/bench/device.py (offline mocked telemetry, sanitization, GPU lock, and live host probe)."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from typing import Sequence
import pytest

from v3.bench.device import (
    collect_device_snapshot,
    gpu_lock,
    parse_nvidia_smi_compute_apps_csv,
    parse_nvidia_smi_gpu_csv,
    sample_device_telemetry,
    sanitize_process_name,
    summarize_telemetry_jsonl,
)


FAKE_GPU_CSV = (
    "0, NVIDIA GeForce RTX 4070 Ti SUPER, 580.178.04, 16376, 1544, 14398, 35, 28, 39, 21.73, 285.00, 315, 405, P8\n"
)

FAKE_APPS_CSV = (
    "9391, /usr/bin/swaync, 15\n"
    "53926, /tmp/.mount_T3-CodPdakCB/t3code --type=gpu-process --user-data-dir=/home/privateuser/.config/app, 144\n"
    "151161, /home/privateuser/.local/zed.app/libexec/zed-editor, 105\n"
)


def _make_fake_runner(gpu_out: str = FAKE_GPU_CSV, apps_out: str = FAKE_APPS_CSV):
    def _runner(cmd: Sequence[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        joined = " ".join(cmd)
        if "--query-gpu=" in joined:
            return subprocess.CompletedProcess(list(cmd), 0, stdout=gpu_out, stderr="")
        if "--query-compute-apps=" in joined:
            return subprocess.CompletedProcess(list(cmd), 0, stdout=apps_out, stderr="")
        return subprocess.CompletedProcess(list(cmd), 1, stdout="", stderr="unexpected command")

    return _runner


def test_sanitize_process_name_strips_paths_and_flags() -> None:
    assert (
        sanitize_process_name(
            "/tmp/.mount_T3/t3code --type=gpu-process --user-data-dir=/home/alice/.config/foo"
        )
        == "t3code"
    )
    assert sanitize_process_name("/home/alice/.local/zed.app/libexec/zed-editor") == "zed-editor"
    assert sanitize_process_name("") == "unknown"


def test_parse_nvidia_smi_outputs_and_attribution() -> None:
    rows = parse_nvidia_smi_gpu_csv(FAKE_GPU_CSV)
    assert len(rows) == 1
    assert rows[0]["name"] == "NVIDIA GeForce RTX 4070 Ti SUPER"
    assert rows[0]["memory_total_mib"] == 16376
    assert rows[0]["memory_used_mib"] == 1544
    assert rows[0]["memory_free_mib"] == 14398
    assert rows[0]["memory_reserved_or_unaccounted_mib"] == 16376 - 1544 - 14398

    apps = parse_nvidia_smi_compute_apps_csv(FAKE_APPS_CSV)
    assert [(a.pid, a.process_name, a.used_vram_mib) for a in apps] == [
        (9391, "swaync", 15),
        (53926, "t3code", 144),
        (151161, "zed-editor", 105),
    ]
    # Ensure private username/path never survives sanitization
    assert all("privateuser" not in a.process_name and "/" not in a.process_name for a in apps)


def test_collect_snapshot_with_mocked_gpu_and_budget() -> None:
    snap = collect_device_snapshot(runner=_make_fake_runner())
    assert snap.gpu_available is True
    assert snap.gpu_probe_mode == "nvidia-smi"
    assert snap.gpu_query_error is None
    assert len(snap.gpus) == 1
    g0 = snap.gpus[0]
    assert g0.compute_apps_attributed_mib == 15 + 144 + 105
    assert g0.unattributed_vram_mib == 1544 - (15 + 144 + 105)
    assert snap.budget_check is not None
    assert snap.budget_check["vram_operating_ceiling_mib"] == 14_080
    assert snap.budget_check["within_vram_ceiling"] is True
    assert snap.budget_check["headroom_to_ceiling_mib"] == 14_080 - 1544


def test_collect_snapshot_cpu_only_and_failure_modes() -> None:
    called = False

    def _should_not_run(cmd: Sequence[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        nonlocal called
        called = True
        raise AssertionError("GPU runner must not execute in cpu_only mode")

    snap_cpu = collect_device_snapshot(cpu_only=True, runner=_should_not_run)
    assert called is False
    assert snap_cpu.gpu_probe_mode == "cpu-only"
    assert snap_cpu.gpu_available is False
    assert snap_cpu.gpus == []

    # Missing nvidia-smi binary
    def _missing_bin(cmd: Sequence[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("nvidia-smi")

    snap_missing = collect_device_snapshot(runner=_missing_bin)
    assert snap_missing.gpu_available is False
    assert snap_missing.gpu_probe_mode == "unavailable"
    assert snap_missing.gpu_query_error is not None and "not found" in snap_missing.gpu_query_error

    # Timeout
    def _timeout(cmd: Sequence[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(list(cmd), timeout_s)

    snap_to = collect_device_snapshot(runner=_timeout)
    assert snap_to.gpu_available is False
    assert "timed out" in (snap_to.gpu_query_error or "")

    # Malformed CSV
    snap_bad = collect_device_snapshot(runner=_make_fake_runner(gpu_out="bad,row\n"))
    assert snap_bad.gpu_available is False
    assert "parse" in (snap_bad.gpu_query_error or "")


def test_sample_and_summarize_telemetry_offline(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "telemetry.jsonl"
    sum_path = tmp_path / "summary.json"
    records, summary = sample_device_telemetry(
        duration_s=0.05,
        interval_ms=20,
        output_jsonl=jsonl_path,
        summary_output=sum_path,
        runner=_make_fake_runner(),
    )
    assert len(records) >= 1
    assert jsonl_path.exists()
    assert sum_path.exists()
    assert summary["sample_count"] == len(records)
    assert summary["monotonic_timestamps_ok"] is True
    assert summary["vram_used_mib"]["max"] == 1544
    assert summary["exceeded_operating_ceiling"] is False

    re_summary = summarize_telemetry_jsonl(jsonl_path)
    assert re_summary["sample_count"] == len(records)
    assert re_summary["vram_used_mib"]["max"] == 1544

    # Corrupt JSONL raises cleanly
    bad_path = tmp_path / "corrupt.jsonl"
    bad_path.write_text("{broken\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        summarize_telemetry_jsonl(bad_path)

    with pytest.raises(FileNotFoundError):
        summarize_telemetry_jsonl(tmp_path / "does_not_exist.jsonl")


def test_gpu_lock_mutual_exclusion(tmp_path: Path) -> None:
    lock_file = tmp_path / ".test.gpu.lock"
    with gpu_lock(lock_file, blocking=False):
        with pytest.raises(BlockingIOError):
            with gpu_lock(lock_file, blocking=False):
                pass
        with pytest.raises(TimeoutError):
            with gpu_lock(lock_file, blocking=True, timeout_s=0.05, poll_interval_s=0.01):
                pass
    # Released cleanly after context exits
    with gpu_lock(lock_file, blocking=False):
        assert lock_file.exists()


def test_live_device_telemetry_when_nvidia_smi_available() -> None:
    """Exercise real device telemetry on this host when nvidia-smi is installed."""
    snap = collect_device_snapshot(cpu_only=False)
    assert snap.cpu_memory.logical_cores >= 1
    assert snap.disk.free_mib > 0
    if shutil.which("nvidia-smi") is not None:
        assert snap.gpu_available is True
        assert len(snap.gpus) >= 1
        g0 = snap.gpus[0]
        assert g0.memory_total_mib is not None and g0.memory_total_mib > 0
        for app in g0.compute_apps:
            assert "/" not in app.process_name
            assert " --" not in app.process_name
