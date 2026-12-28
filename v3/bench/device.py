"""Device telemetry, resource budgets, and GPU lock utilities for V3 benchmarks.

Pure Python standard-library implementation so CPU-only environments, offline
tests, and isolated experiment venvs can collect consistent host and GPU
telemetry without installing third-party dependencies.

Telemetry reads (`nvidia-smi`, `/proc`, `statvfs`) are passive and never take
`v3/.gpu.lock`. Active GPU experiments should serialize via `gpu_lock()` or
`flock v3/.gpu.lock <command>`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import time
import tomllib
from typing import Any, Callable, Iterator, Sequence

from v3 import REPO_ROOT, V3_ROOT

DEVICE_SCHEMA_VERSION = 1
DEFAULT_GPU_LOCK_PATH = V3_ROOT / ".gpu.lock"
DEFAULT_PROFILE_PATH = V3_ROOT / "eval" / "profile.toml"

GPU_QUERY_FIELDS = (
    "index",
    "name",
    "driver_version",
    "memory.total",
    "memory.used",
    "memory.free",
    "utilization.gpu",
    "utilization.memory",
    "temperature.gpu",
    "power.draw",
    "power.limit",
    "clocks.current.sm",
    "clocks.current.memory",
    "pstate",
)

COMPUTE_APPS_QUERY_FIELDS = (
    "pid",
    "process_name",
    "used_gpu_memory",
)

SAMPLING_CAVEAT_SNAPSHOT = (
    "Point-in-time snapshot only; transient peaks and unattributed driver/compositor "
    "allocations are not bounded by a single sample."
)
SAMPLING_CAVEAT_SERIES = (
    "Sampled maxima are lower bounds on true instantaneous device peaks; sub-interval "
    "allocations and non-compute driver memory may exceed observed samples."
)

CommandRunner = Callable[[Sequence[str], float], subprocess.CompletedProcess[str]]


@dataclass(frozen=True)
class GpuProcessUsage:
    """Sanitized per-process compute VRAM entry from nvidia-smi."""

    pid: int
    process_name: str
    used_vram_mib: int | None


@dataclass(frozen=True)
class GpuSnapshot:
    """Single GPU telemetry observation in explicit units (MiB, %, C, W, MHz)."""

    index: int
    name: str
    driver_version: str
    memory_total_mib: int | None
    memory_used_mib: int | None
    memory_free_mib: int | None
    memory_reserved_or_unaccounted_mib: int | None
    utilization_gpu_pct: int | None
    utilization_memory_pct: int | None
    temperature_c: int | None
    power_draw_w: float | None
    power_limit_w: float | None
    clock_sm_mhz: int | None
    clock_memory_mhz: int | None
    pstate: str | None
    compute_apps: list[GpuProcessUsage] = field(default_factory=list)
    compute_apps_attributed_mib: int = 0
    unattributed_vram_mib: int | None = None


@dataclass(frozen=True)
class CpuMemorySnapshot:
    """Host CPU, RAM, swap, and current process RSS snapshot."""

    cpu_model: str | None
    logical_cores: int
    physical_cores: int | None
    load_avg_1m: float | None
    load_avg_5m: float | None
    load_avg_15m: float | None
    ram_total_mib: int | None
    ram_available_mib: int | None
    ram_used_mib: int | None
    swap_total_mib: int | None
    swap_used_mib: int | None
    process_rss_mib: float | None
    process_peak_rss_mib: float | None


@dataclass(frozen=True)
class DiskSnapshot:
    """Filesystem capacity snapshot for the repository volume."""

    probe_label: str
    total_mib: int
    used_mib: int
    free_mib: int
    free_gib: float


@dataclass(frozen=True)
class DeviceSnapshot:
    """Structured single-sample device telemetry record."""

    schema_version: int
    trace_kind: str
    clock_id: str
    monotonic_ns: int
    captured_utc: str
    platform: dict[str, str]
    cpu_memory: CpuMemorySnapshot
    disk: DiskSnapshot
    gpu_probe_mode: str
    gpu_available: bool
    gpu_query_error: str | None
    gpus: list[GpuSnapshot]
    budget_check: dict[str, Any] | None
    sampling_caveat: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _default_runner(cmd: Sequence[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def sanitize_process_name(raw_name: str) -> str:
    """Strip CLI flags and directory paths so telemetry never leaks private paths."""
    text = raw_name.strip()
    if not text:
        return "unknown"
    # Strip CLI flags like " --type=gpu-process ..." before taking basename.
    head = text.split(" --", 1)[0].strip()
    if not head:
        head = text
    # If the executable path itself has arguments separated by spaces, take token 0
    # unless the full head exists as a path with spaces (not probed on disk to stay pure).
    token = head.split()[0]
    basename = os.path.basename(token.replace("\\", "/"))
    return basename or "unknown"


def _parse_optional_int(raw: str) -> int | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.startswith("[") or cleaned.lower() in {"n/a", "none", "null"}:
        return None
    try:
        return int(round(float(cleaned)))
    except ValueError:
        return None


def _parse_optional_float(raw: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.startswith("[") or cleaned.lower() in {"n/a", "none", "null"}:
        return None
    try:
        val = float(cleaned)
        if not math.isfinite(val):
            return None
        return round(val, 3)
    except ValueError:
        return None


def _parse_optional_str(raw: str) -> str | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.startswith("[") or cleaned.lower() in {"n/a", "none", "null"}:
        return None
    return cleaned


def parse_nvidia_smi_gpu_csv(stdout: str) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output."""
    rows: list[dict[str, Any]] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < len(GPU_QUERY_FIELDS):
            raise ValueError(
                f"Malformed nvidia-smi GPU row: expected {len(GPU_QUERY_FIELDS)} fields, got {len(parts)}"
            )
        idx = _parse_optional_int(parts[0])
        if idx is None:
            raise ValueError(f"Malformed GPU index in nvidia-smi row: {parts[0]!r}")
        mem_total = _parse_optional_int(parts[3])
        mem_used = _parse_optional_int(parts[4])
        mem_free = _parse_optional_int(parts[5])
        reserved: int | None = None
        if mem_total is not None and mem_used is not None and mem_free is not None:
            reserved = max(0, mem_total - mem_used - mem_free)
        rows.append(
            {
                "index": idx,
                "name": parts[1] or "unknown",
                "driver_version": parts[2] or "unknown",
                "memory_total_mib": mem_total,
                "memory_used_mib": mem_used,
                "memory_free_mib": mem_free,
                "memory_reserved_or_unaccounted_mib": reserved,
                "utilization_gpu_pct": _parse_optional_int(parts[6]),
                "utilization_memory_pct": _parse_optional_int(parts[7]),
                "temperature_c": _parse_optional_int(parts[8]),
                "power_draw_w": _parse_optional_float(parts[9]),
                "power_limit_w": _parse_optional_float(parts[10]),
                "clock_sm_mhz": _parse_optional_int(parts[11]),
                "clock_memory_mhz": _parse_optional_int(parts[12]),
                "pstate": _parse_optional_str(parts[13]),
            }
        )
    return rows


def parse_nvidia_smi_compute_apps_csv(stdout: str) -> list[GpuProcessUsage]:
    """Parse `nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory` output."""
    apps: list[GpuProcessUsage] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.lower().startswith("no running"):
            continue
        # Split leftmost comma for pid and rightmost comma for used_gpu_memory so
        # commas inside command-line arguments do not break parsing.
        first_comma = line.find(",")
        last_comma = line.rfind(",")
        if first_comma == -1 or last_comma == first_comma:
            continue
        pid_raw = line[:first_comma].strip()
        proc_raw = line[first_comma + 1 : last_comma].strip()
        mem_raw = line[last_comma + 1 :].strip()
        pid = _parse_optional_int(pid_raw)
        if pid is None:
            continue
        apps.append(
            GpuProcessUsage(
                pid=pid,
                process_name=sanitize_process_name(proc_raw),
                used_vram_mib=_parse_optional_int(mem_raw),
            )
        )
    return apps


def _read_cpuinfo(cpuinfo_text: str | None = None) -> tuple[str | None, int | None]:
    text = cpuinfo_text
    if text is None:
        proc_cpuinfo = Path("/proc/cpuinfo")
        if not proc_cpuinfo.exists():
            return None, None
        try:
            text = proc_cpuinfo.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None, None

    model: str | None = None
    physical_pairs: set[tuple[str, str]] = set()
    cur_phys_id: str | None = None
    cur_core_id: str | None = None
    cpu_cores_fallback: int | None = None

    for line in text.splitlines():
        if not line.strip():
            if cur_phys_id is not None and cur_core_id is not None:
                physical_pairs.add((cur_phys_id, cur_core_id))
            cur_phys_id = None
            cur_core_id = None
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if key == "model name" and model is None:
            model = value
        elif key == "physical id":
            cur_phys_id = value
        elif key == "core id":
            cur_core_id = value
        elif key == "cpu cores" and cpu_cores_fallback is None:
            cpu_cores_fallback = _parse_optional_int(value)

    if cur_phys_id is not None and cur_core_id is not None:
        physical_pairs.add((cur_phys_id, cur_core_id))

    physical_cores = len(physical_pairs) if physical_pairs else cpu_cores_fallback
    return model, physical_cores


def _read_meminfo(meminfo_text: str | None = None) -> dict[str, int | None]:
    text = meminfo_text
    if text is None:
        proc_meminfo = Path("/proc/meminfo")
        if not proc_meminfo.exists():
            return {
                "ram_total_mib": None,
                "ram_available_mib": None,
                "ram_used_mib": None,
                "swap_total_mib": None,
                "swap_used_mib": None,
            }
        try:
            text = proc_meminfo.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return {
                "ram_total_mib": None,
                "ram_available_mib": None,
                "ram_used_mib": None,
                "swap_total_mib": None,
                "swap_used_mib": None,
            }

    values_kib: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        tokens = rest.strip().split()
        if not tokens:
            continue
        try:
            values_kib[key.strip()] = int(tokens[0])
        except ValueError:
            continue

    mem_total = values_kib.get("MemTotal")
    mem_avail = values_kib.get("MemAvailable")
    swap_total = values_kib.get("SwapTotal")
    swap_free = values_kib.get("SwapFree")

    ram_total_mib = mem_total // 1024 if mem_total is not None else None
    ram_avail_mib = mem_avail // 1024 if mem_avail is not None else None
    ram_used_mib = (
        max(0, (mem_total - mem_avail) // 1024)
        if mem_total is not None and mem_avail is not None
        else None
    )
    swap_total_mib = swap_total // 1024 if swap_total is not None else None
    swap_used_mib = (
        max(0, (swap_total - swap_free) // 1024)
        if swap_total is not None and swap_free is not None
        else None
    )
    return {
        "ram_total_mib": ram_total_mib,
        "ram_available_mib": ram_avail_mib,
        "ram_used_mib": ram_used_mib,
        "swap_total_mib": swap_total_mib,
        "swap_used_mib": swap_used_mib,
    }


def _read_process_rss_mib() -> tuple[float | None, float | None]:
    rss_mib: float | None = None
    peak_mib: float | None = None
    proc_status = Path("/proc/self/status")
    if proc_status.exists():
        try:
            for line in proc_status.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("VmRSS:"):
                    val = _parse_optional_int(line.split(":", 1)[1].strip().split()[0])
                    if val is not None:
                        rss_mib = round(val / 1024.0, 2)
                elif line.startswith("VmHWM:"):
                    val = _parse_optional_int(line.split(":", 1)[1].strip().split()[0])
                    if val is not None:
                        peak_mib = round(val / 1024.0, 2)
        except OSError:
            pass
    if peak_mib is None:
        try:
            ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # Linux reports ru_maxrss in KiB.
            peak_mib = round(ru_maxrss / 1024.0, 2)
        except OSError:
            pass
    return rss_mib, peak_mib


def collect_cpu_memory_snapshot(
    cpuinfo_text: str | None = None,
    meminfo_text: str | None = None,
) -> CpuMemorySnapshot:
    cpu_model, physical_cores = _read_cpuinfo(cpuinfo_text)
    mem = _read_meminfo(meminfo_text)
    rss_mib, peak_rss_mib = _read_process_rss_mib()
    try:
        la1, la5, la15 = os.getloadavg()
        load_1m, load_5m, load_15m = round(la1, 3), round(la5, 3), round(la15, 3)
    except OSError:
        load_1m = load_5m = load_15m = None

    return CpuMemorySnapshot(
        cpu_model=cpu_model,
        logical_cores=os.cpu_count() or 1,
        physical_cores=physical_cores,
        load_avg_1m=load_1m,
        load_avg_5m=load_5m,
        load_avg_15m=load_15m,
        ram_total_mib=mem["ram_total_mib"],
        ram_available_mib=mem["ram_available_mib"],
        ram_used_mib=mem["ram_used_mib"],
        swap_total_mib=mem["swap_total_mib"],
        swap_used_mib=mem["swap_used_mib"],
        process_rss_mib=rss_mib,
        process_peak_rss_mib=peak_rss_mib,
    )


def collect_disk_snapshot(path: Path = REPO_ROOT, probe_label: str = "repo_volume") -> DiskSnapshot:
    usage = shutil.disk_usage(path)
    total_mib = usage.total // (1024 * 1024)
    used_mib = usage.used // (1024 * 1024)
    free_mib = usage.free // (1024 * 1024)
    return DiskSnapshot(
        probe_label=probe_label,
        total_mib=total_mib,
        used_mib=used_mib,
        free_mib=free_mib,
        free_gib=round(usage.free / (1024 ** 3), 2),
    )


def query_nvidia_gpus(
    timeout_s: float = 3.0,
    runner: CommandRunner | None = None,
) -> tuple[list[GpuSnapshot], str | None]:
    """Query local NVIDIA GPUs via nvidia-smi without taking `.gpu.lock`."""
    run_cmd = runner or _default_runner
    gpu_cmd = [
        "nvidia-smi",
        f"--query-gpu={','.join(GPU_QUERY_FIELDS)}",
        "--format=csv,noheader,nounits",
    ]
    try:
        gpu_proc = run_cmd(gpu_cmd, timeout_s)
    except FileNotFoundError:
        return [], "nvidia-smi not found on PATH"
    except subprocess.TimeoutExpired:
        return [], f"nvidia-smi timed out after {timeout_s}s"
    except OSError as exc:
        return [], f"nvidia-smi execution failed: {exc}"

    if gpu_proc.returncode != 0:
        stderr = (gpu_proc.stderr or gpu_proc.stdout or "").strip()
        return [], f"nvidia-smi exited with code {gpu_proc.returncode}: {stderr or 'unknown error'}"

    try:
        gpu_rows = parse_nvidia_smi_gpu_csv(gpu_proc.stdout)
    except ValueError as exc:
        return [], f"failed to parse nvidia-smi output: {exc}"

    if not gpu_rows:
        return [], "nvidia-smi returned no GPU rows"

    # Best-effort per-process compute VRAM query; failure here does not invalidate GPU metrics.
    apps: list[GpuProcessUsage] = []
    apps_cmd = [
        "nvidia-smi",
        f"--query-compute-apps={','.join(COMPUTE_APPS_QUERY_FIELDS)}",
        "--format=csv,noheader,nounits",
    ]
    try:
        apps_proc = run_cmd(apps_cmd, timeout_s)
        if apps_proc.returncode == 0:
            apps = parse_nvidia_smi_compute_apps_csv(apps_proc.stdout)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        apps = []

    attributed_total = sum(app.used_vram_mib or 0 for app in apps)
    single_gpu = len(gpu_rows) == 1

    snapshots: list[GpuSnapshot] = []
    for row in gpu_rows:
        gpu_apps = apps if single_gpu else []
        gpu_attributed = attributed_total if single_gpu else 0
        mem_used = row["memory_used_mib"]
        unattributed = (
            max(0, mem_used - gpu_attributed)
            if (single_gpu and mem_used is not None)
            else None
        )
        snapshots.append(
            GpuSnapshot(
                index=row["index"],
                name=row["name"],
                driver_version=row["driver_version"],
                memory_total_mib=row["memory_total_mib"],
                memory_used_mib=mem_used,
                memory_free_mib=row["memory_free_mib"],
                memory_reserved_or_unaccounted_mib=row["memory_reserved_or_unaccounted_mib"],
                utilization_gpu_pct=row["utilization_gpu_pct"],
                utilization_memory_pct=row["utilization_memory_pct"],
                temperature_c=row["temperature_c"],
                power_draw_w=row["power_draw_w"],
                power_limit_w=row["power_limit_w"],
                clock_sm_mhz=row["clock_sm_mhz"],
                clock_memory_mhz=row["clock_memory_mhz"],
                pstate=row["pstate"],
                compute_apps=gpu_apps,
                compute_apps_attributed_mib=gpu_attributed,
                unattributed_vram_mib=unattributed,
            )
        )
    return snapshots, None


def load_hardware_budget(profile_path: Path | None = None) -> dict[str, Any] | None:
    """Read hardware budget fields from eval/profile.toml if present."""
    path = profile_path or DEFAULT_PROFILE_PATH
    if not path.exists():
        return None
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    hw = data.get("hardware")
    if not isinstance(hw, dict):
        return None
    return {
        "profile_id": data.get("profile_id"),
        "vram_operating_ceiling_mib": hw.get("vram_operating_ceiling_mib"),
        "vram_reserve_mib": hw.get("vram_reserve_mib"),
        "gpu_vram_observed_mib": hw.get("gpu_vram_observed_mib"),
        "swap_allowed_on_critical_path": hw.get("swap_allowed_on_critical_path", False),
    }


def evaluate_budget(
    gpus: Sequence[GpuSnapshot],
    cpu_mem: CpuMemorySnapshot,
    budget: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Compare observed snapshot telemetry against declared profile ceilings."""
    if not budget:
        return None
    ceiling = budget.get("vram_operating_ceiling_mib")
    swap_allowed = budget.get("swap_allowed_on_critical_path", False)
    primary_used = gpus[0].memory_used_mib if gpus else None
    within_vram: bool | None = None
    headroom_to_ceiling_mib: int | None = None
    if ceiling is not None and primary_used is not None:
        headroom_to_ceiling_mib = int(ceiling) - int(primary_used)
        within_vram = primary_used <= ceiling

    swap_clean: bool | None = None
    if cpu_mem.swap_used_mib is not None:
        swap_clean = True if swap_allowed else (cpu_mem.swap_used_mib == 0)

    return {
        "profile_id": budget.get("profile_id"),
        "vram_operating_ceiling_mib": ceiling,
        "observed_primary_gpu_used_mib": primary_used,
        "headroom_to_ceiling_mib": headroom_to_ceiling_mib,
        "within_vram_ceiling": within_vram,
        "swap_used_mib": cpu_mem.swap_used_mib,
        "swap_clean": swap_clean,
        "caveat": "point_in_time_snapshot_not_true_peak",
    }


def collect_device_snapshot(
    *,
    cpu_only: bool = False,
    profile_path: Path | None = None,
    disk_probe_path: Path = REPO_ROOT,
    timeout_s: float = 3.0,
    runner: CommandRunner | None = None,
    trace_kind: str = "measured",
    monotonic_ns: int | None = None,
    captured_utc: str | None = None,
) -> DeviceSnapshot:
    """Collect a single structured device telemetry snapshot."""
    if trace_kind not in {"measured", "synthetic"}:
        raise ValueError(f"Invalid trace_kind: {trace_kind!r}")
    mono = time.monotonic_ns() if monotonic_ns is None else monotonic_ns
    utc = (
        datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        if captured_utc is None
        else captured_utc
    )
    cpu_mem = collect_cpu_memory_snapshot()
    disk = collect_disk_snapshot(disk_probe_path)

    if cpu_only:
        gpus: list[GpuSnapshot] = []
        gpu_error: str | None = None
        gpu_available = False
        probe_mode = "cpu-only"
    else:
        gpus, gpu_error = query_nvidia_gpus(timeout_s=timeout_s, runner=runner)
        gpu_available = bool(gpus)
        probe_mode = "nvidia-smi" if gpu_available else "unavailable"

    budget = load_hardware_budget(profile_path)
    budget_check = evaluate_budget(gpus, cpu_mem, budget)

    return DeviceSnapshot(
        schema_version=DEVICE_SCHEMA_VERSION,
        trace_kind=trace_kind,
        clock_id="host-monotonic",
        monotonic_ns=mono,
        captured_utc=utc,
        platform={
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
        },
        cpu_memory=cpu_mem,
        disk=disk,
        gpu_probe_mode=probe_mode,
        gpu_available=gpu_available,
        gpu_query_error=gpu_error,
        gpus=gpus,
        budget_check=budget_check,
        sampling_caveat=SAMPLING_CAVEAT_SNAPSHOT,
    )


def _nearest_rank_percentile(values: Sequence[float | int], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil((pct / 100.0) * len(ordered)))
    return float(ordered[min(rank - 1, len(ordered) - 1)])


def summarize_snapshots(
    snapshots: Sequence[dict[str, Any]],
    *,
    profile_path: Path | None = None,
    interval_target_ms: int | None = None,
) -> dict[str, Any]:
    """Compute bounded summary stats over a series of DeviceSnapshot dicts."""
    if not snapshots:
        raise ValueError("Cannot summarize an empty telemetry series")

    budget = load_hardware_budget(profile_path)
    ceiling = budget.get("vram_operating_ceiling_mib") if budget else None

    mono_values = [int(s["monotonic_ns"]) for s in snapshots]
    duration_ns = max(0, mono_values[-1] - mono_values[0])
    monotonic_ok = all(b >= a for a, b in zip(mono_values, mono_values[1:]))

    vram_used: list[int] = []
    vram_free: list[int] = []
    vram_unattributed: list[int] = []
    gpu_util: list[int] = []
    gpu_temp: list[int] = []
    ram_used: list[int] = []
    swap_used: list[int] = []
    gpu_query_failures = 0
    trace_kinds: set[str] = set()

    for snap in snapshots:
        tk = snap.get("trace_kind")
        if isinstance(tk, str):
            trace_kinds.add(tk)
        cpu_mem = snap.get("cpu_memory") or {}
        if cpu_mem.get("ram_used_mib") is not None:
            ram_used.append(int(cpu_mem["ram_used_mib"]))
        if cpu_mem.get("swap_used_mib") is not None:
            swap_used.append(int(cpu_mem["swap_used_mib"]))

        if snap.get("gpu_probe_mode") == "unavailable" or snap.get("gpu_query_error"):
            gpu_query_failures += 1
        gpus = snap.get("gpus") or []
        if gpus:
            g0 = gpus[0]
            if g0.get("memory_used_mib") is not None:
                vram_used.append(int(g0["memory_used_mib"]))
            if g0.get("memory_free_mib") is not None:
                vram_free.append(int(g0["memory_free_mib"]))
            if g0.get("unattributed_vram_mib") is not None:
                vram_unattributed.append(int(g0["unattributed_vram_mib"]))
            if g0.get("utilization_gpu_pct") is not None:
                gpu_util.append(int(g0["utilization_gpu_pct"]))
            if g0.get("temperature_c") is not None:
                gpu_temp.append(int(g0["temperature_c"]))

    max_vram = max(vram_used) if vram_used else None
    exceeded_ceiling: bool | None = None
    if ceiling is not None and max_vram is not None:
        exceeded_ceiling = max_vram > ceiling

    return {
        "schema_version": DEVICE_SCHEMA_VERSION,
        "trace_kinds": sorted(trace_kinds),
        "sample_count": len(snapshots),
        "duration_ms": round(duration_ns / 1_000_000.0, 3),
        "interval_target_ms": interval_target_ms,
        "monotonic_timestamps_ok": monotonic_ok,
        "gpu_samples_collected": len(vram_used),
        "gpu_query_failures": gpu_query_failures,
        "vram_used_mib": {
            "min": min(vram_used) if vram_used else None,
            "p50": _nearest_rank_percentile(vram_used, 50),
            "p95": _nearest_rank_percentile(vram_used, 95),
            "max": max_vram,
        },
        "vram_free_min_mib": min(vram_free) if vram_free else None,
        "vram_unattributed_max_mib": max(vram_unattributed) if vram_unattributed else None,
        "gpu_util_max_pct": max(gpu_util) if gpu_util else None,
        "gpu_temp_max_c": max(gpu_temp) if gpu_temp else None,
        "ram_used_max_mib": max(ram_used) if ram_used else None,
        "swap_used_max_mib": max(swap_used) if swap_used else None,
        "budget_ceiling_mib": ceiling,
        "exceeded_operating_ceiling": exceeded_ceiling,
        "sampling_caveat": SAMPLING_CAVEAT_SERIES,
    }


def sample_device_telemetry(
    *,
    duration_s: float,
    interval_ms: int = 250,
    cpu_only: bool = False,
    profile_path: Path | None = None,
    output_jsonl: Path | None = None,
    summary_output: Path | None = None,
    runner: CommandRunner | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample device telemetry at a fixed interval and optionally persist JSONL + summary."""
    if duration_s < 0:
        raise ValueError("duration_s must be non-negative")
    if interval_ms <= 0:
        raise ValueError("interval_ms must be positive")

    start_ns = time.monotonic_ns()
    deadline_ns = start_ns + int(duration_s * 1_000_000_000)
    interval_ns = interval_ms * 1_000_000

    records: list[dict[str, Any]] = []
    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_fp = output_jsonl.open("w", encoding="utf-8")
    else:
        out_fp = None

    try:
        idx = 0
        while True:
            snap = collect_device_snapshot(
                cpu_only=cpu_only,
                profile_path=profile_path,
                runner=runner,
            ).to_dict()
            records.append(snap)
            if out_fp is not None:
                out_fp.write(json.dumps(snap, sort_keys=True) + "\n")
                out_fp.flush()

            idx += 1
            next_tick_ns = start_ns + idx * interval_ns
            now_ns = time.monotonic_ns()
            if now_ns >= deadline_ns or next_tick_ns > deadline_ns:
                break
            sleep_s = (next_tick_ns - now_ns) / 1_000_000_000.0
            if sleep_s > 0:
                sleep_fn(sleep_s)
    finally:
        if out_fp is not None:
            out_fp.close()

    summary = summarize_snapshots(
        records,
        profile_path=profile_path,
        interval_target_ms=interval_ms,
    )
    if summary_output is not None:
        summary_output.parent.mkdir(parents=True, exist_ok=True)
        summary_output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return records, summary


def summarize_telemetry_jsonl(
    path: Path,
    *,
    profile_path: Path | None = None,
) -> dict[str, Any]:
    """Load and summarize a previously captured telemetry JSONL trace."""
    if not path.exists():
        raise FileNotFoundError(f"Telemetry JSONL not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line_no, raw_line in enumerate(fp, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not isinstance(obj, dict) or "monotonic_ns" not in obj:
                raise ValueError(f"Malformed telemetry record on line {line_no} of {path}")
            records.append(obj)
    return summarize_snapshots(records, profile_path=profile_path)


@contextmanager
def gpu_lock(
    lock_path: Path = DEFAULT_GPU_LOCK_PATH,
    *,
    blocking: bool = True,
    timeout_s: float | None = None,
    poll_interval_s: float = 0.05,
) -> Iterator[Path]:
    """Acquire exclusive advisory lock on `v3/.gpu.lock` for GPU compute runs."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    acquired = False
    try:
        if blocking and timeout_s is None:
            fcntl.flock(fd, fcntl.LOCK_EX)
            acquired = True
        else:
            deadline = None if timeout_s is None else (time.monotonic() + timeout_s)
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    break
                except BlockingIOError:
                    if not blocking:
                        raise
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out waiting for GPU lock at {lock_path} after {timeout_s}s"
                        )
                    time.sleep(poll_interval_s)
        yield lock_path
    finally:
        if acquired:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m v3.bench.device",
        description="V3 device telemetry snapshot, periodic sampler, and JSONL summarizer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_snap = sub.add_parser("snapshot", help="Capture one host/GPU telemetry snapshot.")
    p_snap.add_argument("--cpu-only", action="store_true", help="Skip GPU queries explicitly.")
    p_snap.add_argument("--profile", type=Path, default=DEFAULT_PROFILE_PATH, help="Path to eval/profile.toml.")
    p_snap.add_argument("--output", type=Path, default=None, help="Optional JSON file output path.")

    p_sample = sub.add_parser("sample", help="Sample host/GPU telemetry over a duration.")
    p_sample.add_argument("--duration-s", type=float, default=1.0, help="Sampling duration in seconds.")
    p_sample.add_argument("--interval-ms", type=int, default=250, help="Target interval in milliseconds.")
    p_sample.add_argument("--cpu-only", action="store_true", help="Skip GPU queries explicitly.")
    p_sample.add_argument("--profile", type=Path, default=DEFAULT_PROFILE_PATH, help="Path to eval/profile.toml.")
    p_sample.add_argument("--output", type=Path, default=None, help="Optional JSONL output path.")
    p_sample.add_argument("--summary-output", type=Path, default=None, help="Optional summary JSON output path.")

    p_sum = sub.add_parser("summarize", help="Summarize an existing telemetry JSONL file.")
    p_sum.add_argument("jsonl_path", type=Path, help="Path to telemetry JSONL trace.")
    p_sum.add_argument("--profile", type=Path, default=DEFAULT_PROFILE_PATH, help="Path to eval/profile.toml.")
    p_sum.add_argument("--output", type=Path, default=None, help="Optional summary JSON output path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "snapshot":
            snap = collect_device_snapshot(cpu_only=args.cpu_only, profile_path=args.profile)
            payload = snap.to_dict()
            text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(text, encoding="utf-8")
            print(text, end="")
            return 0

        if args.command == "sample":
            _, summary = sample_device_telemetry(
                duration_s=args.duration_s,
                interval_ms=args.interval_ms,
                cpu_only=args.cpu_only,
                profile_path=args.profile,
                output_jsonl=args.output,
                summary_output=args.summary_output,
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0

        if args.command == "summarize":
            summary = summarize_telemetry_jsonl(args.jsonl_path, profile_path=args.profile)
            text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(text, encoding="utf-8")
            print(text, end="")
            return 0
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
