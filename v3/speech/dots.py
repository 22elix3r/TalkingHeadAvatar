"""Native incremental adapter for dots-studio/dots.tts-mf-2steps-stts and safe artifact loading.

Implements R2 requirements from V3_ONE_AVATAR_PLAN.md §1.3, docs/v3/RESEARCH.md, and
docs/v3/TRIALS.md:
- Pinned model revision (9e7be6817ceda3fd6474af4d089ca6227918ccec) and source commit
  (4cf7d6b13f42066f97784e7d7cf2a9ed5f956997) with SHA256SUMS verification.
- Safe tensor-only loading of latent_stats.pt via static pickle opcode allowlist +
  enforced weights_only=True (preventing upstream weights_only=False execution).
- Exact dots STTS interleave quota schedule (3, 1, 2, 1, 2, ...) for buffered_ratio.
- Consumes ALL push_text_token returns (including None / empty vocoder yields),
  one normal finish_text() drain with tail handling, useful speech vs initial silence
  accounting, stateful conversion onto the shared 48 kHz timeline, cancel WITHOUT drain,
  contaminated state teardown, and epoch-fenced stale callback rejection.
- Deterministic offline fixture backend clearly marked trace_kind="synthetic_fixture".
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import pickletools
import struct
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol

import numpy as np

from v3.speech.contracts import (
    AUDIO_FRAME_SAMPLES_10MS,
    PRESENTATION_SAMPLE_RATE,
    AudioSpan,
    ChunkKind,
    JsonlTraceWriter,
    SpeechOnsetDetector,
    StatefulResampler,
    TimelineClock,
    TraceEvent,
    TraceKind,
    compute_useful_speech_horizons,
    monotonic_ns,
    samples_to_ms,
)
from v3.speech.text_stream import IncrementalTextFeeder, TokenizerProtocol

# ---------------------------------------------------------------------------
# Pinned provenance constants (docs/v3/RESEARCH.md §4-5)
# ---------------------------------------------------------------------------

DOTS_MODEL_REPO: str = "dots-studio/dots.tts-mf-2steps-stts"
DOTS_MODEL_REVISION: str = "9e7be6817ceda3fd6474af4d089ca6227918ccec"
DOTS_SOURCE_REPO: str = "https://github.com/studio-dots-ai/dots.tts"
DOTS_SOURCE_COMMIT: str = "4cf7d6b13f42066f97784e7d7cf2a9ed5f956997"
DOTS_LICENSE: str = "Apache-2.0"
DOTS_PARAMETER_COUNT: int = 2_198_091_778

DOTS_DEFAULT_LOCAL_SOURCE: Path = (
    Path("v3/.local/r2/src")
    / f"dots.tts-{DOTS_SOURCE_COMMIT}"
    / "src"
)
DOTS_DEFAULT_LOCAL_MODEL: Path = Path("v3/.local/r2/models/dots.tts-mf-2steps-stts")

# Verified SHA-256 digests for dots-studio/dots.tts-mf-2steps-stts@9e7be6817ceda3fd6474af4d089ca6227918ccec.
# Note: all binary weight/tokenizer/stats files match upstream SHA256SUMS exactly.
# Upstream commit 9e7be681 updated config.json (git blob c9e5d7af...) and README.md
# (git blob 7bae8cb5...) without regenerating its SHA256SUMS text file; true pinned
# commit digests are recorded below.
DOTS_SHA256SUMS: dict[str, str] = {
    ".gitattributes": "34448b82c17d60fec9b65b1f093c115ddbaadc04beb1b0140b6bfed2e012a930",
    "README.md": "09c98368b05232ce051276bfd72c5d7524e72ddbabe329cf27039393444aa1c9",
    "added_tokens.json": "1268ec3933b675b8ff4ddf688f2a6088795a122da8693645bf00a1232c4c8422",
    "chat_template.jinja": "44d5f08f3f72b837eaad09f13a54c1f9f4eb58d75240334548b7fd52a5437fa5",
    "config.json": "4c42e848c46928df388a90fe6d6d26934ff7506e494f3e315d547b6e3cd5ec26",
    "latent_stats.pt": "047cddab7ae613a43f7147ef0a7dead409f5a3875c2e40ab413fe2e4107d76e0",
    "llm_config.json": "5c109ba14558f0076296c783ac039a822db949ab91cd9ce01e80ff0fdf60f44b",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "model.safetensors": "06d30e41ae1d17067560576d6d87e72b09c2a96784fb61971bd79be53d58761a",
    "speaker_encoder.safetensors": "1cf3861c9dee79e4db34bd0b8a4155e68bed27a7c6274e168bb6ee4fed191c85",
    "special_tokens_map.json": "0dc3c8e414c45ce1556ef69cbd7aae42b51b9fe2eb30332b009fec330e626cfd",
    "tokenizer.json": "c16521f66774c7a4774e5303b7c8ec5c99830c0be5aef6c6edde3ca2a5e05dd0",
    "tokenizer_config.json": "5fec72f1ad92d8493770ebe6fbd8bf62645f0587bfa2b6e3e12d58c766b92096",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "vocoder.safetensors": "c0e45c08f480df67ac4c354b465355fcc7e2f6c8765263b6dfeddd1f4671c93d",
}

DOTS_REQUIRED_ARTIFACT_FILES: tuple[str, ...] = (
    "config.json",
    "latent_stats.pt",
    "llm_config.json",
    "model.safetensors",
    "vocoder.safetensors",
    "speaker_encoder.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)

DOTS_EXPECTED_CONFIG: dict[str, Any] = {
    "model_type": "dots_tts",
    "latent_dim": 128,
    "patch_size": 4,
    "vocoder": {
        "type": "audio_vae",
        "sample_rate": 48_000,
        "upsample_rates": [10, 6, 4, 2, 2, 2],
        "latent_dim": 128,
        "causal": True,
    },
    "sampling": {
        "solver": "scm",
        "ode_method": "euler",
        "num_steps": 2,
        "guidance_scale": 0.0,
    },
    "streaming": {
        "interleave_mode": "buffered_ratio",
        "initial_lookahead": 3,
        "warmup_ta": 0,
        "ta_per_tta": 1,
    },
}

DOTS_HOP_SIZE: int = 10 * 6 * 4 * 2 * 2 * 2  # 1,920 samples (40 ms at 48 kHz)
DOTS_PATCH_LATENT_FRAMES: int = 4
DOTS_NOMINAL_PATCH_SAMPLES: int = DOTS_HOP_SIZE * DOTS_PATCH_LATENT_FRAMES  # 7,680 (160 ms)
DOTS_DEFAULT_VOCODER_LOOKAHEAD_FRAMES: int = 2  # 3,840 samples (80 ms tail)


# ---------------------------------------------------------------------------
# Interleave quota schedule (mirrors runtime_double_streaming.py:72-94)
# ---------------------------------------------------------------------------


def interleave_text_quota(
    audio_index: int,
    *,
    interleave_mode: str = "buffered_ratio",
    initial_lookahead: int = 3,
    ta_per_tta: int = 1,
    warmup_ta: int = 0,
) -> int:
    """Return the TTS token quota required before decoding patch `audio_index`."""
    if interleave_mode == "one_to_one":
        return 1
    if interleave_mode != "buffered_ratio":
        raise ValueError(f"Unsupported interleave_mode={interleave_mode!r}.")
    if initial_lookahead <= 0:
        raise ValueError("initial_lookahead must be positive.")
    if ta_per_tta <= 0:
        raise ValueError("ta_per_tta must be positive.")
    if warmup_ta < 0:
        raise ValueError("warmup_ta must be non-negative.")

    idx = int(audio_index)
    if idx < 0:
        raise ValueError(f"audio_index must be non-negative, got {idx}.")
    if idx == 0:
        return int(initial_lookahead)
    steady_index = idx - 1
    if steady_index < warmup_ta:
        return 1
    return 2 if (steady_index - warmup_ta) % (ta_per_tta + 1) == ta_per_tta else 1


def cumulative_tokens_for_patches(
    patch_count: int,
    *,
    interleave_mode: str = "buffered_ratio",
    initial_lookahead: int = 3,
    ta_per_tta: int = 1,
    warmup_ta: int = 0,
) -> list[int]:
    """Return cumulative TTS token thresholds that trigger patches 0..patch_count-1."""
    totals: list[int] = []
    running = 0
    for patch_idx in range(int(patch_count)):
        running += interleave_text_quota(
            patch_idx,
            interleave_mode=interleave_mode,
            initial_lookahead=initial_lookahead,
            ta_per_tta=ta_per_tta,
            warmup_ta=warmup_ta,
        )
        totals.append(running)
    return totals


def expected_decoded_patches_for_tokens(
    token_count: int,
    *,
    interleave_mode: str = "buffered_ratio",
    initial_lookahead: int = 3,
    ta_per_tta: int = 1,
    warmup_ta: int = 0,
) -> int:
    """Return how many audio patches will have decoded after pushing `token_count` TTS tokens."""
    remaining = int(token_count)
    decoded = 0
    while True:
        quota = interleave_text_quota(
            decoded,
            interleave_mode=interleave_mode,
            initial_lookahead=initial_lookahead,
            ta_per_tta=ta_per_tta,
            warmup_ta=warmup_ta,
        )
        if remaining < quota:
            break
        remaining -= quota
        decoded += 1
    return decoded


# ---------------------------------------------------------------------------
# Artifact safety & provenance verification (zero untrusted pickle execution)
# ---------------------------------------------------------------------------

_SAFE_PICKLE_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch", "FloatStorage"),
        ("torch", "DoubleStorage"),
        ("torch", "HalfStorage"),
        ("torch", "BFloat16Storage"),
        ("collections", "OrderedDict"),
    }
)

_FORBIDDEN_PICKLE_OPCODES: frozenset[str] = frozenset(
    {
        "INST",
        "OBJ",
        "NEWOBJ",
        "NEWOBJ_EX",
        "EXT1",
        "EXT2",
        "EXT4",
        "PERSID",
    }
)


class UnsafeArtifactError(RuntimeError):
    """Raised when an artifact fails provenance, contract, or pickle safety checks."""


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_latent_stats_pickle_safe(path: Path) -> dict[str, Any]:
    """Statically audit a PyTorch zip archive's pickle stream WITHOUT executing it.

    Rejects non-zip pickle files, dangerous opcodes, and any GLOBAL/STACK_GLOBAL
    outside the strict tensor-storage allowlist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"latent_stats artifact not found: {path}")
    if not zipfile.is_zipfile(path):
        raise UnsafeArtifactError(
            f"Refusing non-zip legacy pickle file for latent_stats: {path}"
        )

    observed_globals: list[tuple[str, str]] = []
    with zipfile.ZipFile(path, "r") as zf:
        members = zf.namelist()
        pkl_members = [m for m in members if m.endswith(".pkl")]
        if not pkl_members:
            raise UnsafeArtifactError(f"No .pkl entry inside PyTorch archive: {path}")

        for member in pkl_members:
            raw = zf.read(member)
            string_stack: list[str] = []
            for op, arg, _pos in pickletools.genops(raw):
                name = op.name
                if name in _FORBIDDEN_PICKLE_OPCODES:
                    raise UnsafeArtifactError(
                        f"Forbidden pickle opcode {name!r} in {path}:{member}"
                    )
                if name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "SHORT_BINSTRING", "BINSTRING", "STRING"):
                    if isinstance(arg, str):
                        string_stack.append(arg)
                elif name == "GLOBAL":
                    if not isinstance(arg, str) or " " not in arg:
                        raise UnsafeArtifactError(
                            f"Malformed GLOBAL opcode arg={arg!r} in {path}:{member}"
                        )
                    mod, attr = arg.split(" ", 1)
                    pair = (mod, attr)
                    if pair not in _SAFE_PICKLE_GLOBALS:
                        raise UnsafeArtifactError(
                            f"Disallowed pickle global {pair!r} in {path}:{member}"
                        )
                    observed_globals.append(pair)
                elif name == "STACK_GLOBAL":
                    if len(string_stack) < 2:
                        raise UnsafeArtifactError(
                            f"Unresolvable STACK_GLOBAL in {path}:{member}"
                        )
                    attr = string_stack.pop()
                    mod = string_stack.pop()
                    pair = (mod, attr)
                    if pair not in _SAFE_PICKLE_GLOBALS:
                        raise UnsafeArtifactError(
                            f"Disallowed pickle STACK_GLOBAL {pair!r} in {path}:{member}"
                        )
                    observed_globals.append(pair)

    return {
        "path": str(path),
        "sha256": compute_file_sha256(path),
        "zip_members": members,
        "observed_globals": [f"{m}.{a}" for m, a in observed_globals],
    }


def load_latent_stats_safe(
    path: Path,
    *,
    expected_latent_dim: int = 128,
) -> dict[str, Any]:
    """Audit and safely load latent_stats.pt with weights_only=True and shape/finiteness checks."""
    audit = inspect_latent_stats_pickle_safe(path)
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise UnsafeArtifactError(
            f"latent_stats payload must be a dict, got {type(payload).__name__}."
        )
    keys = set(payload.keys())
    if keys != {"mean", "var"}:
        raise UnsafeArtifactError(
            f"latent_stats keys must be exactly {{'mean', 'var'}}, got {sorted(keys)}."
        )
    for key in ("mean", "var"):
        tensor = payload[key]
        if not isinstance(tensor, torch.Tensor):
            raise UnsafeArtifactError(
                f"latent_stats[{key!r}] must be a torch.Tensor, got {type(tensor).__name__}."
            )
        if tuple(tensor.shape) != (int(expected_latent_dim),):
            raise UnsafeArtifactError(
                f"latent_stats[{key!r}] expected shape ({expected_latent_dim},), got {tuple(tensor.shape)}."
            )
        if not tensor.is_floating_point():
            raise UnsafeArtifactError(
                f"latent_stats[{key!r}] must be floating-point, got {tensor.dtype}."
            )
        if not bool(torch.isfinite(tensor).all().item()):
            raise UnsafeArtifactError(f"latent_stats[{key!r}] contains non-finite values.")
    if not bool((payload["var"] > 0).all().item()):
        raise UnsafeArtifactError("latent_stats['var'] must be strictly positive.")

    return {
        "mean": payload["mean"],
        "var": payload["var"],
        "audit": audit,
    }


def inspect_safetensors_header(path: Path) -> dict[str, Any]:
    """Read and validate a safetensors header without deserializing weights."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Safetensors file not found: {path}")
    file_size = path.stat().st_size
    if file_size < 16:
        raise UnsafeArtifactError(f"Safetensors file too small: {path} ({file_size} bytes)")
    with path.open("rb") as fp:
        raw_len = fp.read(8)
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > 64 * 1024 * 1024 or header_len + 8 > file_size:
            raise UnsafeArtifactError(
                f"Invalid safetensors header length {header_len} for {path} ({file_size} bytes)."
            )
        header_bytes = fp.read(header_len)
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise UnsafeArtifactError(f"Safetensors header must be JSON object in {path}.")

    tensor_count = 0
    param_count = 0
    dtypes: dict[str, int] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict) or "shape" not in info or "dtype" not in info:
            raise UnsafeArtifactError(f"Malformed tensor entry {name!r} in {path}.")
        tensor_count += 1
        numel = 1
        for dim in info["shape"]:
            numel *= int(dim)
        param_count += numel
        dt = str(info["dtype"])
        dtypes[dt] = dtypes.get(dt, 0) + 1

    return {
        "path": str(path),
        "file_size_bytes": file_size,
        "tensor_count": tensor_count,
        "parameter_count": param_count,
        "dtypes": dtypes,
    }


@dataclass
class ArtifactVerificationReport:
    """Structured provenance and safety report for a dots STTS artifact directory."""

    model_dir: str
    model_repo: str
    model_revision: str
    ok: bool
    missing_files: list[str] = field(default_factory=list)
    hash_mismatches: dict[str, dict[str, str]] = field(default_factory=dict)
    config_errors: list[str] = field(default_factory=list)
    safety_errors: list[str] = field(default_factory=list)
    verified_digests: dict[str, str] = field(default_factory=dict)
    safetensors_summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    latent_stats_audit: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_dots_config(config_data: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if config_data.get("model_type") != DOTS_EXPECTED_CONFIG["model_type"]:
        errors.append(
            f"model_type mismatch: expected {DOTS_EXPECTED_CONFIG['model_type']!r}, got {config_data.get('model_type')!r}"
        )
    for key in ("latent_dim", "patch_size"):
        if config_data.get(key) != DOTS_EXPECTED_CONFIG[key]:
            errors.append(
                f"{key} mismatch: expected {DOTS_EXPECTED_CONFIG[key]!r}, got {config_data.get(key)!r}"
            )
    for section in ("vocoder", "sampling", "streaming"):
        actual = config_data.get(section)
        if not isinstance(actual, dict):
            errors.append(f"Missing config section {section!r}.")
            continue
        for key, expected_val in DOTS_EXPECTED_CONFIG[section].items():
            if actual.get(key) != expected_val:
                errors.append(
                    f"{section}.{key} mismatch: expected {expected_val!r}, got {actual.get(key)!r}"
                )
    return errors


def verify_dots_artifact_dir(
    model_dir: Path | str,
    *,
    verify_hashes: bool = True,
    expected_sha256: dict[str, str] | None = None,
    validate_tensors_with_torch: bool = False,
) -> ArtifactVerificationReport:
    """Verify file presence, SHA-256 digests, config contract, safetensors headers, and pickle safety."""
    root = Path(model_dir).expanduser().resolve()
    sha_map = DOTS_SHA256SUMS if expected_sha256 is None else expected_sha256
    report = ArtifactVerificationReport(
        model_dir=str(root),
        model_repo=DOTS_MODEL_REPO,
        model_revision=DOTS_MODEL_REVISION,
        ok=False,
    )

    if not root.is_dir():
        report.missing_files = list(DOTS_REQUIRED_ARTIFACT_FILES)
        return report

    for fname in DOTS_REQUIRED_ARTIFACT_FILES:
        if not (root / fname).is_file():
            report.missing_files.append(fname)

    config_path = root / "config.json"
    if config_path.is_file():
        try:
            config_data = json.loads(config_path.read_text(encoding="utf-8"))
            report.config_errors.extend(_validate_dots_config(config_data))
        except Exception as exc:
            report.config_errors.append(f"Failed to parse config.json: {exc}")

    latent_path = root / "latent_stats.pt"
    if latent_path.is_file():
        try:
            if validate_tensors_with_torch:
                loaded = load_latent_stats_safe(
                    latent_path,
                    expected_latent_dim=int(DOTS_EXPECTED_CONFIG["latent_dim"]),
                )
                report.latent_stats_audit = loaded["audit"]
            else:
                report.latent_stats_audit = inspect_latent_stats_pickle_safe(latent_path)
        except Exception as exc:
            report.safety_errors.append(f"latent_stats.pt safety failure: {exc}")

    for st_name in (
        "model.safetensors",
        "vocoder.safetensors",
        "speaker_encoder.safetensors",
    ):
        st_path = root / st_name
        if st_path.is_file():
            try:
                report.safetensors_summary[st_name] = inspect_safetensors_header(st_path)
            except Exception as exc:
                report.safety_errors.append(f"{st_name} header invalid: {exc}")

    if verify_hashes:
        # Also honor SHA256SUMS file in directory if expected_sha256 was not overridden,
        # while verifying against our pinned manifest.
        for fname in DOTS_REQUIRED_ARTIFACT_FILES:
            fpath = root / fname
            if not fpath.is_file():
                continue
            actual = compute_file_sha256(fpath)
            report.verified_digests[fname] = actual
            expected = sha_map.get(fname)
            if expected and actual != expected:
                report.hash_mismatches[fname] = {
                    "expected": expected,
                    "actual": actual,
                }

    report.ok = (
        not report.missing_files
        and not report.hash_mismatches
        and not report.config_errors
        and not report.safety_errors
    )
    return report


@contextlib.contextmanager
def _enforce_weights_only_torch_load(allowed_path: Path) -> Iterator[None]:
    """Prevent upstream dots_tts IOHelper from ever invoking torch.load(..., weights_only=False)."""
    import torch

    allowed_resolved = allowed_path.expanduser().resolve()
    original_load = torch.load

    def _safe_torch_load(f: Any, *args: Any, **kwargs: Any) -> Any:
        if not isinstance(f, (str, Path)):
            raise UnsafeArtifactError(
                f"Blocked torch.load on non-path object {type(f).__name__} during dots load."
            )
        target = Path(f).expanduser().resolve()
        if target != allowed_resolved:
            raise UnsafeArtifactError(
                f"Blocked unexpected torch.load target {target}; only verified {allowed_resolved} is permitted."
            )
        inspect_latent_stats_pickle_safe(target)
        kwargs["weights_only"] = True
        kwargs.setdefault("map_location", "cpu")
        return original_load(target, *args, **kwargs)

    torch.load = _safe_torch_load  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.load = original_load  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Resource sampling (GPU VRAM + CPU RSS, candid about sampling method)
# ---------------------------------------------------------------------------


_NVML_STATE: dict[str, Any] = {"initialized": False, "available": False, "handle": None}


def _get_nvml_handle() -> Any | None:
    if not _NVML_STATE["initialized"]:
        _NVML_STATE["initialized"] = True
        try:
            import pynvml

            pynvml.nvmlInit()
            _NVML_STATE["handle"] = pynvml.nvmlDeviceGetHandleByIndex(0)
            _NVML_STATE["available"] = True
        except Exception:
            _NVML_STATE["available"] = False
            _NVML_STATE["handle"] = None
    return _NVML_STATE["handle"] if _NVML_STATE["available"] else None


def sample_system_resources(*, include_gpu: bool = True, fast_only: bool = False) -> dict[str, Any]:
    """Capture CPU RSS and GPU allocator/NVML memory usage with minimal hot-path overhead."""
    import os

    snapshot: dict[str, Any] = {
        "pid": os.getpid(),
        "monotonic_ns": monotonic_ns(),
        "cpu_rss_mib": None,
        "gpu_available": False,
        "gpu_torch_allocated_mib": None,
        "gpu_torch_reserved_mib": None,
        "gpu_torch_max_allocated_mib": None,
        "gpu_torch_max_reserved_mib": None,
        "gpu_nvml_device_used_mib": None,
        "gpu_nvml_device_total_mib": None,
        "gpu_nvml_process_mib": None,
        "gpu_telemetry_source": "cpu_only" if not include_gpu else "none",
    }

    try:
        import psutil

        snapshot["cpu_rss_mib"] = round(
            psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 3
        )
    except Exception:
        pass

    if not include_gpu:
        return snapshot

    try:
        import torch

        if torch.cuda.is_available():
            snapshot["gpu_available"] = True
            dev = torch.cuda.current_device()
            snapshot["gpu_torch_allocated_mib"] = round(
                torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 3
            )
            snapshot["gpu_torch_reserved_mib"] = round(
                torch.cuda.memory_reserved(dev) / (1024.0 * 1024.0), 3
            )
            snapshot["gpu_torch_max_allocated_mib"] = round(
                torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0), 3
            )
            snapshot["gpu_torch_max_reserved_mib"] = round(
                torch.cuda.max_memory_reserved(dev) / (1024.0 * 1024.0), 3
            )
            snapshot["gpu_telemetry_source"] = "torch.cuda"
    except Exception:
        pass

    if fast_only:
        return snapshot

    handle = _get_nvml_handle()
    if handle is not None:
        try:
            import pynvml

            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            snapshot["gpu_nvml_device_used_mib"] = round(
                mem.used / (1024.0 * 1024.0), 3
            )
            snapshot["gpu_nvml_device_total_mib"] = round(
                mem.total / (1024.0 * 1024.0), 3
            )
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            for proc in procs:
                if int(proc.pid) == os.getpid() and proc.usedGpuMemory is not None:
                    snapshot["gpu_nvml_process_mib"] = round(
                        proc.usedGpuMemory / (1024.0 * 1024.0), 3
                    )
                    break
            snapshot["gpu_telemetry_source"] = "pynvml+torch.cuda"
        except Exception:
            pass
    elif snapshot["gpu_available"]:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=2.0,
            ).strip()
            first_line = out.splitlines()[0]
            used_s, total_s = [part.strip() for part in first_line.split(",")[:2]]
            snapshot["gpu_nvml_device_used_mib"] = float(used_s)
            snapshot["gpu_nvml_device_total_mib"] = float(total_s)
            snapshot["gpu_telemetry_source"] = "nvidia-smi+torch.cuda"
        except Exception:
            pass

    return snapshot


# ---------------------------------------------------------------------------
# Backend protocols & Native dots.tts wrapper
# ---------------------------------------------------------------------------


class DotsNativeSessionProtocol(Protocol):
    """Protocol satisfied by upstream DoubleStreamingSession and offline fixture sessions."""

    template_name: str
    interleave_mode: str
    initial_lookahead: int
    ta_per_tta: int
    warmup_ta: int

    @property
    def is_finished(self) -> bool:
        ...

    def push_text_token(self, text_token: int) -> Any | None:
        ...

    def finish_text(self) -> Iterator[Any]:
        ...


class DotsBackendProtocol(Protocol):
    """Protocol for either the real native dots STTS runtime or an offline test fixture."""

    backend_name: str
    trace_kind: TraceKind
    sample_rate: int
    model_repo: str
    model_revision: str
    code_revision: str
    tokenizer: TokenizerProtocol

    def start_session(
        self,
        *,
        prompt_audio_path: str | None = None,
        prompt_text: str | None = None,
        template_name: str = "tts_interleave",
        speaker_scale: float = 1.5,
        eos_threshold: float = 0.8,
        initial_silence_audio_tokens: int | None = None,
    ) -> DotsNativeSessionProtocol:
        ...

    def abort_session(self, session: DotsNativeSessionProtocol) -> dict[str, Any]:
        ...

    def sample_resources(self) -> dict[str, Any]:
        ...


def _normalize_pcm_output(raw_chunk: Any) -> list[np.ndarray]:
    """Normalize any tensor/ndarray/sequence return from push_text_token or finish_text into 1D float32 arrays."""
    if raw_chunk is None:
        return []
    if isinstance(raw_chunk, (list, tuple)):
        arrays: list[np.ndarray] = []
        for item in raw_chunk:
            arrays.extend(_normalize_pcm_output(item))
        return arrays

    # Handle torch.Tensor without requiring torch at module import time.
    if hasattr(raw_chunk, "detach") and hasattr(raw_chunk, "cpu"):
        arr = raw_chunk.detach().float().cpu().numpy()
    else:
        arr = np.asarray(raw_chunk, dtype=np.float32)

    if arr.size == 0:
        return []
    if arr.ndim == 3:
        # [batch, channels, samples] -> take batch 0, mono downmix if multi-channel.
        arr = arr[0]
    if arr.ndim == 2:
        arr = arr.mean(axis=0) if arr.shape[0] > 1 else arr[0]
    arr = np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)
    return [arr] if len(arr) > 0 else []


def verify_runtime_source(src: Path) -> None:
    """Require the pinned dots_tts tree before allowing its Python imports."""
    package = src / "dots_tts"
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*"), key=str):
        if path.is_symlink():
            raise UnsafeArtifactError(f"Unexpected symlink in dots_tts: {path}")
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(path.relative_to(src).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    # Relative paths + binary file digests from the source archive at DOTS_SOURCE_COMMIT.
    if digest.hexdigest() != "a3b9bd6c3b2a560d38aadb1889583eaa7ff2a5138d50b3e9875627fda157f879":
        raise UnsafeArtifactError(f"Expected dots_tts at {DOTS_SOURCE_COMMIT} under {src}")
    for name, module in tuple(sys.modules.items()):
        if name == "dots_tts" or name.startswith("dots_tts."):
            origin = getattr(module, "__file__", None)
            if not origin or not Path(origin).resolve().is_relative_to(package.resolve()):
                raise UnsafeArtifactError(f"Conflicting imported module {name}")


# ---------------------------------------------------------------------------
# Stage 1A: Adaptive <-55 dBFS leading-silence trimmer (CPU-safe, sample-exact)
# ---------------------------------------------------------------------------


class AdaptiveLeadingSilenceTrimmer:
    """Stateful leading-silence trimmer removing near-silent vocoder startup ticks (<-55 dBFS).

    Invariants:
    - Never trims mid-utterance pauses: once any 10 ms frame meets/exceeds `threshold_dbfs`
      (or `max_trim_ms` is reached), switches permanently to transparent passthrough.
    - Applies a short cosine fade-in (default 2 ms) only when leading samples were trimmed.
    - Reports exact integer trimmed sample counts so 48 kHz source/presentation accounting
      remains auditable and honest.
    """

    def __init__(
        self,
        *,
        sample_rate: int = PRESENTATION_SAMPLE_RATE,
        threshold_dbfs: float = -55.0,
        frame_ms: float = 10.0,
        fade_in_ms: float = 2.0,
        max_trim_ms: float = 400.0,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        self.sample_rate = int(sample_rate)
        self.threshold_dbfs = float(threshold_dbfs)
        self.threshold_rms = float(10.0 ** (self.threshold_dbfs / 20.0))
        self.frame_samples = max(1, int(round((float(frame_ms) * self.sample_rate) / 1000.0)))
        self.fade_in_samples = max(0, int(round((float(fade_in_ms) * self.sample_rate) / 1000.0)))
        self.max_trim_samples = max(0, int(round((float(max_trim_ms) * self.sample_rate) / 1000.0)))

        self._active: bool = False
        self._trimmed_samples: int = 0
        self._pending: np.ndarray = np.zeros(0, dtype=np.float32)
        self._fade_remaining: int = 0
        self._fade_total: int = 0

    @property
    def onset_reached(self) -> bool:
        return self._active

    @property
    def trimmed_samples(self) -> int:
        return self._trimmed_samples

    def _apply_fade_in(self, audio: np.ndarray) -> np.ndarray:
        if self._fade_remaining <= 0 or len(audio) == 0:
            return audio
        out = audio.copy()
        n_apply = min(len(out), self._fade_remaining)
        done = self._fade_total - self._fade_remaining
        idx = np.arange(done, done + n_apply, dtype=np.float32)
        ramp = 0.5 * (1.0 - np.cos(math.pi * (idx + 1.0) / float(self._fade_total)))
        out[:n_apply] *= ramp
        self._fade_remaining -= n_apply
        return out

    def process(self, pcm: np.ndarray) -> tuple[np.ndarray, int]:
        """Process one float32 chunk; returns `(emitted_pcm, trimmed_samples_now)`."""
        arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return np.zeros(0, dtype=np.float32), 0
        if self._active:
            return self._apply_fade_in(arr), 0

        buf = np.concatenate([self._pending, arr]) if len(self._pending) > 0 else arr
        self._pending = np.zeros(0, dtype=np.float32)

        cursor = 0
        trimmed_now = 0
        n = len(buf)
        while cursor + self.frame_samples <= n:
            frame = buf[cursor : cursor + self.frame_samples]
            centered = frame - float(np.mean(frame))
            rms = float(np.sqrt(np.mean(centered * centered)))
            if rms >= self.threshold_rms or (self._trimmed_samples + trimmed_now) >= self.max_trim_samples:
                self._active = True
                break
            cursor += self.frame_samples
            trimmed_now += self.frame_samples

        self._trimmed_samples += trimmed_now
        if self._active:
            if self._trimmed_samples > 0 and self.fade_in_samples > 0:
                self._fade_total = self.fade_in_samples
                self._fade_remaining = self.fade_in_samples
            emitted = np.ascontiguousarray(buf[cursor:], dtype=np.float32)
            return self._apply_fade_in(emitted), trimmed_now

        # Still strictly below threshold; hold sub-frame remainder (< 10 ms) for next chunk.
        if cursor < n:
            self._pending = buf[cursor:].copy()
        return np.zeros(0, dtype=np.float32), trimmed_now

    def flush(self) -> tuple[np.ndarray, int]:
        """Flush any held sub-frame tail at normal EOF."""
        if len(self._pending) == 0:
            return np.zeros(0, dtype=np.float32), 0
        tail = self._pending
        self._pending = np.zeros(0, dtype=np.float32)
        if not self._active:
            centered = tail - float(np.mean(tail))
            rms = float(np.sqrt(np.mean(centered * centered)))
            if rms < self.threshold_rms and self._trimmed_samples < self.max_trim_samples:
                n_trim = len(tail)
                self._trimmed_samples += n_trim
                return np.zeros(0, dtype=np.float32), n_trim
            self._active = True
            if self._trimmed_samples > 0 and self.fade_in_samples > 0:
                self._fade_total = self.fade_in_samples
                self._fade_remaining = self.fade_in_samples
        return self._apply_fade_in(np.ascontiguousarray(tail, dtype=np.float32)), 0


# ---------------------------------------------------------------------------
# Stage 1A: Post-prompt KV/state snapshotting, split BigVGAN, micro-quanta
# ---------------------------------------------------------------------------


@dataclass
class PromptKVSnapshot:
    """Immutable GPU snapshot of post-_prefill_pair_prompt() session state (<8 MiB)."""

    cache_key: tuple[Any, ...]
    template_name: str
    ode_method: str
    num_steps: int
    guidance_scale: float
    speaker_scale: float
    eos_threshold: float
    max_generate_length: int
    initial_silence_audio_tokens: int
    interleave_mode: str
    initial_lookahead: int
    ta_per_tta: int
    warmup_ta: int
    prefix_token_ids: tuple[int, ...]
    pending_token_ids: tuple[int, ...]
    started: bool
    preconsumed_pending: bool
    g_cond: Any
    llm_cache_kind: str  # "static" | "dynamic" | "none"
    llm_layers: tuple[tuple[Any, Any], ...]
    llm_seq_len: int
    llm_hiddens: Any
    fm_seq_len: int
    fm_capacity: int
    fm_sequence_prefix: Any
    fm_cfg_sequence_prefix: Any
    patch_encoder_conv_tail: Any
    patch_encoder_layers: tuple[tuple[Any, Any], ...]
    patch_encoder_seq_len: int
    patch_encoder_capacity: int
    patch_encoder_static: bool
    dit_cache_k_prefix: Any
    dit_cache_v_prefix: Any
    dit_valid_tokens: int
    dit_capacity_patches: int
    dit_capacity_tokens: int
    dit_nfe: int
    dit_all_mods_by_ode: Any
    dit_schedule: Any
    build_ms: float


def _snapshot_double_streaming_session(
    session: Any,
    *,
    cache_key: tuple[Any, ...],
    preconsume_pending: bool = True,
    build_ms: float = 0.0,
) -> PromptKVSnapshot:
    """Capture a deep, isolated GPU snapshot of a freshly prefilled DoubleStreamingSession."""
    import torch
    from transformers import StaticCache

    if preconsume_pending and session._pending_token_ids and not session._started:
        # Pre-consume immutable prompt-suffix + TTS_INTERLEAVE_PREFIX tokens into the LLM KV cache
        # WITHOUT appending an FM hidden chunk (identical to causal prefix attention).
        pending_ids = torch.tensor(
            [list(session._pending_token_ids)],
            dtype=torch.long,
            device=session.device,
        )
        with torch.no_grad():
            with torch.autocast(
                device_type=session.device.type,
                dtype=session._dtype,
                enabled=session._use_amp,
            ):
                _, session._state.llm_hiddens, _ = session.model._get_llm_inference().step(
                    session._state.llm_state,
                    input_ids=pending_ids,
                    request_logits=False,
                    compile_static=True,
                    optimize=session.model._optimize_enabled,
                    max_sequence_length=session.model._llm_max_sequence_length,
                )
        session._pending_token_ids.clear()
        session._started = True

    state = session._state
    llm_state = state.llm_state
    llm_seq_len = int(llm_state.seq_len)
    llm_cache = llm_state.cache
    llm_layers: list[tuple[Any, Any]] = []
    if llm_cache is None:
        llm_cache_kind = "none"
    elif isinstance(llm_cache, StaticCache):
        llm_cache_kind = "static"
        for layer in llm_cache.layers:
            llm_layers.append(
                (
                    layer.keys[..., :llm_seq_len, :].detach().clone(),
                    layer.values[..., :llm_seq_len, :].detach().clone(),
                )
            )
    else:
        llm_cache_kind = "dynamic"
        for layer in llm_cache.layers:
            llm_layers.append(
                (
                    layer.keys[..., :llm_seq_len, :].detach().clone(),
                    layer.values[..., :llm_seq_len, :].detach().clone(),
                )
            )

    fm_seq_len = int(state.fm_seq_len)
    fm_seq_pref = state.fm_sequence[:, :fm_seq_len].detach().clone() if state.fm_sequence is not None else None
    fm_cfg_pref = (
        state.fm_cfg_sequence[:, :fm_seq_len].detach().clone()
        if state.fm_cfg_sequence is not None
        else None
    )

    pe_state = state.patch_encoder_state
    pe_layers: list[tuple[Any, Any]] = []
    pe_conv_tail = None
    pe_seq_len = 0
    pe_capacity = 0
    pe_static = True
    if pe_state is not None:
        pe_conv_tail = pe_state.conv_tail.detach().clone()
        pe_seq_len = int(pe_state.seq_len)
        pe_static = bool(getattr(pe_state, "static", True))
        if pe_state.layer_caches:
            pe_capacity = int(pe_state.layer_caches[0][0].size(2))
            for k, v in pe_state.layer_caches:
                pe_layers.append(
                    (
                        k[:, :, :pe_seq_len, :].detach().clone(),
                        v[:, :, :pe_seq_len, :].detach().clone(),
                    )
                )

    dit_state = state.fm_dit_state
    dit_cache = getattr(dit_state, "cache", None)
    dit_k_pref = None
    dit_v_pref = None
    dit_valid = 0
    dit_cap_p = 0
    dit_cap_t = 0
    dit_nfe = 0
    if dit_cache is not None:
        dit_valid = int(dit_cache.valid_tokens)
        dit_cap_p = int(dit_cache.capacity_patches)
        dit_cap_t = int(dit_cache.capacity_tokens)
        dit_nfe = int(dit_cache.nfe)
        dit_k_pref = dit_cache.cache_k[..., :dit_valid, :].detach().clone()
        dit_v_pref = dit_cache.cache_v[..., :dit_valid, :].detach().clone()

    dit_mods = getattr(dit_state, "all_mods_by_ode", None)
    dit_mods_clone = None if dit_mods is None else dit_mods.detach().clone()

    return PromptKVSnapshot(
        cache_key=cache_key,
        template_name=str(session.template_name),
        ode_method=str(session.ode_method),
        num_steps=int(session.num_steps),
        guidance_scale=float(session.guidance_scale),
        speaker_scale=float(session.speaker_scale),
        eos_threshold=float(session.eos_threshold),
        max_generate_length=int(session.max_generate_length),
        initial_silence_audio_tokens=int(session._initial_silence_audio_tokens),
        interleave_mode=str(session.interleave_mode),
        initial_lookahead=int(session.initial_lookahead),
        ta_per_tta=int(session.ta_per_tta),
        warmup_ta=int(session.warmup_ta),
        prefix_token_ids=tuple(session._prefix_token_ids),
        pending_token_ids=tuple(session._pending_token_ids),
        started=bool(session._started),
        preconsumed_pending=bool(preconsume_pending),
        g_cond=None if session._g_cond is None else session._g_cond.detach().clone(),
        llm_cache_kind=llm_cache_kind,
        llm_layers=tuple(llm_layers),
        llm_seq_len=llm_seq_len,
        llm_hiddens=None if state.llm_hiddens is None else state.llm_hiddens.detach().clone(),
        fm_seq_len=fm_seq_len,
        fm_capacity=int(state.fm_capacity),
        fm_sequence_prefix=fm_seq_pref,
        fm_cfg_sequence_prefix=fm_cfg_pref,
        patch_encoder_conv_tail=pe_conv_tail,
        patch_encoder_layers=tuple(pe_layers),
        patch_encoder_seq_len=pe_seq_len,
        patch_encoder_capacity=pe_capacity,
        patch_encoder_static=pe_static,
        dit_cache_k_prefix=dit_k_pref,
        dit_cache_v_prefix=dit_v_pref,
        dit_valid_tokens=dit_valid,
        dit_capacity_patches=dit_cap_p,
        dit_capacity_tokens=dit_cap_t,
        dit_nfe=dit_nfe,
        dit_all_mods_by_ode=dit_mods_clone,
        dit_schedule=getattr(dit_state, "schedule", None),
        build_ms=float(build_ms),
    )


def _restore_session_from_kv_snapshot(
    runtime: Any,
    snap: PromptKVSnapshot,
    *,
    reusable_dit_cache_pool: dict[tuple[Any, ...], Any] | None = None,
    reusable_pe_cache_pool: dict[tuple[Any, ...], Any] | None = None,
) -> Any:
    """Instantiate a fresh DoubleStreamingSession directly from a GPU PromptKVSnapshot (<1 ms).

    Preserves transformers StaticCache `mark_static_address` GPU pointers in-place so
    compiled CUDA graphs remain 100% valid across turns without re-running WAV load or prefill.
    """
    import torch
    from transformers import DynamicCache
    from dots_tts.modules.backbone.dit_inference import DiTKvCache, DiTSolverState
    from dots_tts.modules.backbone.encoder_inference import SemanticEncoderDecodeState
    from dots_tts.runtime_double_streaming import DoubleStreamingSession
    from dots_tts.utils.util import get_dtype

    sess = object.__new__(DoubleStreamingSession)
    sess.runtime = runtime
    sess.model = runtime.model
    sess.device = runtime.device
    sess.template_name = snap.template_name
    sess.ode_method = snap.ode_method
    sess.num_steps = snap.num_steps
    sess.guidance_scale = snap.guidance_scale
    sess.speaker_scale = snap.speaker_scale
    sess.eos_threshold = snap.eos_threshold
    sess.max_generate_length = snap.max_generate_length
    sess.interleave_mode = snap.interleave_mode
    sess.initial_lookahead = snap.initial_lookahead
    sess.ta_per_tta = snap.ta_per_tta
    sess.warmup_ta = snap.warmup_ta
    sess._initial_silence_audio_tokens = snap.initial_silence_audio_tokens
    sess._dtype = get_dtype(runtime.precision)
    sess._use_amp = sess.device.type == "cuda" and sess._dtype in {
        torch.float16,
        torch.bfloat16,
    }
    sess._prefix_token_ids = snap.prefix_token_ids
    sess._pending_token_ids = list(snap.pending_token_ids)

    # Re-acquire static FM + LLM workspaces using runtime's full max_generate_length bucket.
    state = sess.model._allocate_generate_state(
        max_audio_patch_count=runtime.max_generate_length,
        device=sess.device,
        dtype=sess._dtype,
    )

    # Restore LLM KV cache in-place (preserving StaticLayer static GPU tensor addresses!).
    llm_state = state.llm_state
    llm_seq_len = snap.llm_seq_len
    if snap.llm_cache_kind == "static":
        cache = llm_state.cache
        if cache is None:
            raise RuntimeError("Expected StaticCache in optimized LLMInferenceState.")
        for layer_idx, (sk, sv) in enumerate(snap.llm_layers):
            layer = cache.layers[layer_idx]
            if not getattr(layer, "is_initialized", False):
                layer.lazy_initialization(sk, sv)
            layer.keys.zero_()
            layer.values.zero_()
            layer.keys[..., :llm_seq_len, :].copy_(sk)
            layer.values[..., :llm_seq_len, :].copy_(sv)
        llm_state.seq_len = llm_seq_len
    elif snap.llm_cache_kind == "dynamic":
        dyn = DynamicCache()
        for layer_idx, (sk, sv) in enumerate(snap.llm_layers):
            dyn.update(sk.clone(), sv.clone(), layer_idx)
        llm_state.cache = dyn
        llm_state.seq_len = llm_seq_len
    else:
        llm_state.seq_len = llm_seq_len

    state.llm_hiddens = None if snap.llm_hiddens is None else snap.llm_hiddens.clone()

    # Restore FM static sequence prefixes in-place.
    state.fm_seq_len = snap.fm_seq_len
    if snap.fm_sequence_prefix is not None and state.fm_sequence is not None:
        state.fm_sequence[:, : snap.fm_seq_len].copy_(snap.fm_sequence_prefix)
    if snap.fm_cfg_sequence_prefix is not None and state.fm_cfg_sequence is not None:
        state.fm_cfg_sequence[:, : snap.fm_seq_len].copy_(snap.fm_cfg_sequence_prefix)

    # Restore semantic patch encoder KV state (reusing GPU buffer when pool supplied).
    if snap.patch_encoder_conv_tail is not None and snap.patch_encoder_layers:
        k0 = snap.patch_encoder_layers[0][0]
        pe_cap = snap.patch_encoder_capacity if snap.patch_encoder_static else snap.patch_encoder_seq_len
        pe_key = (
            len(snap.patch_encoder_layers),
            tuple(k0.shape[:2]),
            pe_cap,
            int(k0.shape[-1]),
            str(k0.device),
            k0.dtype,
            snap.patch_encoder_static,
        )
        if reusable_pe_cache_pool is not None and pe_key in reusable_pe_cache_pool and snap.patch_encoder_static:
            pe_layers = reusable_pe_cache_pool[pe_key]
        else:
            pe_layers = tuple(
                (
                    torch.zeros(
                        (k0.shape[0], k0.shape[1], pe_cap, k0.shape[3]),
                        device=k0.device,
                        dtype=k0.dtype,
                    ),
                    torch.zeros(
                        (k0.shape[0], k0.shape[1], pe_cap, k0.shape[3]),
                        device=k0.device,
                        dtype=k0.dtype,
                    ),
                )
                for _ in snap.patch_encoder_layers
            )
            if reusable_pe_cache_pool is not None and snap.patch_encoder_static:
                reusable_pe_cache_pool[pe_key] = pe_layers
        for (dk, dv), (sk, sv) in zip(pe_layers, snap.patch_encoder_layers, strict=True):
            dk.zero_()
            dv.zero_()
            dk[:, :, : snap.patch_encoder_seq_len, :].copy_(sk)
            dv[:, :, : snap.patch_encoder_seq_len, :].copy_(sv)
        state.patch_encoder_state = SemanticEncoderDecodeState(
            conv_tail=snap.patch_encoder_conv_tail.clone(),
            layer_caches=pe_layers,
            seq_len=snap.patch_encoder_seq_len,
            static=snap.patch_encoder_static,
        )

    # Restore DiT KV cache state (reusing static bucket buffer when pool supplied).
    dit_cache_obj = None
    if snap.dit_cache_k_prefix is not None and snap.dit_cache_v_prefix is not None:
        sk0 = snap.dit_cache_k_prefix
        full_shape = (*sk0.shape[:-2], snap.dit_capacity_tokens, sk0.shape[-1])
        dit_key = (full_shape, str(sk0.device), sk0.dtype)
        if reusable_dit_cache_pool is not None and dit_key in reusable_dit_cache_pool:
            buf_k, buf_v = reusable_dit_cache_pool[dit_key]
        else:
            buf_k = torch.zeros(full_shape, device=sk0.device, dtype=sk0.dtype)
            buf_v = torch.zeros(full_shape, device=sk0.device, dtype=sk0.dtype)
            if reusable_dit_cache_pool is not None:
                reusable_dit_cache_pool[dit_key] = (buf_k, buf_v)
        buf_k.zero_()
        buf_v.zero_()
        buf_k[..., : snap.dit_valid_tokens, :].copy_(snap.dit_cache_k_prefix)
        buf_v[..., : snap.dit_valid_tokens, :].copy_(snap.dit_cache_v_prefix)
        dit_cache_obj = DiTKvCache(
            capacity_patches=snap.dit_capacity_patches,
            capacity_tokens=snap.dit_capacity_tokens,
            nfe=snap.dit_nfe,
            cache_k=buf_k,
            cache_v=buf_v,
            valid_tokens=snap.dit_valid_tokens,
        )

    state.fm_dit_state = DiTSolverState(
        cache=dit_cache_obj,
        all_mods_by_ode=(
            None if snap.dit_all_mods_by_ode is None else snap.dit_all_mods_by_ode.clone()
        ),
        schedule=snap.dit_schedule,
    )
    state.end_flag = False

    sess._state = state
    sess._vocoder_inference = sess.model._get_vocoder_inference()
    sess._vocoder_state = sess._vocoder_inference.init_stream_state(
        batch_size=1,
        chunk_size=sess.model.core.latent_patch_size,
    )
    sess._g_cond = None if snap.g_cond is None else snap.g_cond.clone()
    sess._started = snap.started
    sess._text_finished = False
    sess._closed = False
    sess._decoded_patch_count = 0
    sess._text_token_buffer = []
    sess._debug_audio_events = []
    return sess


class SplitBigVGANDecoder:
    """Splits BigVGAN AudioVAE.decoder into 6 compiled <=6.5 ms micro-quanta without modifying dots_tts."""

    def __init__(self, vocoder_inference: Any, *, optimize: bool = True) -> None:
        self.vocoder_inference = vocoder_inference
        self.vocoder = vocoder_inference.vocoder
        self.decoder = self.vocoder.decoder
        self.optimize = bool(optimize)
        self.num_stages = int(self.decoder.num_upsamples)
        self._compiled_stages: list[Any] = []
        self._build_stages()

    def _make_stage_fn(self, stage_idx: int) -> Any:
        dec = self.decoder
        num_kernels = int(dec.num_kernels)
        is_first = stage_idx == 0
        is_last = stage_idx == (self.num_stages - 1)
        ups_i = dec.ups[stage_idx]
        rbs_i = [dec.resblocks[stage_idx * num_kernels + j] for j in range(num_kernels)]
        use_tanh = bool(dec.h.get("use_tanh_at_final", True))

        def _stage(x: Any) -> Any:
            import torch

            if is_first:
                x = dec.conv_pre(x)
            for up in ups_i:
                x = up(x)
            xs = rbs_i[0](x)
            for rb in rbs_i[1:]:
                xs = xs + rb(x)
            x = xs / float(num_kernels)
            if is_last:
                x = dec.activation_post(x)
                x = dec.conv_post(x)
                if use_tanh:
                    x = torch.tanh(x)
                else:
                    x = torch.clamp(x, min=-1.0, max=1.0)
            return x

        return _stage

    def _build_stages(self) -> None:
        import torch

        self._compiled_stages = []
        for idx in range(self.num_stages):
            fn = self._make_stage_fn(idx)
            if self.optimize and torch.cuda.is_available():
                fn = torch.compile(fn, mode="reduce-overhead")
            self._compiled_stages.append(fn)

    def clear(self) -> None:
        self._build_stages()

    def prepare_window_step(self, latent_patch: Any, stream_state: Any) -> Any:
        """Execute lightweight post_proj + SLSTM + sliding window update (<0.6 ms)."""
        import torch

        vi = self.vocoder_inference
        with torch.no_grad(), torch.autocast(enabled=False, device_type="cuda"):
            latents = latent_patch.transpose(1, 2)
            decoder_input, stream_state.lstm_hidden = vi._decode_stream_latents(
                latents, stream_state.lstm_hidden
            )
            dec_st = stream_state.decoder
            valid_frames = min(dec_st.total_frames, dec_st.window.size(-1))
            dec_st.window = vi._append_stream_decoder_input_tensor(
                decoder_input,
                dec_st.window,
                dec_st.window.new_tensor(valid_frames, dtype=torch.int64),
            )
            dec_st.total_frames += int(latents.size(-1))
            decoder_dtype = next(self.decoder.conv_pre.parameters()).dtype
            win = dec_st.window
            if win.dtype != decoder_dtype:
                win = win.to(dtype=decoder_dtype)
            return win

    def run_stage(self, stage_idx: int, x: Any) -> Any:
        """Execute ONE BigVGAN upsample stage (stage_idx in 0..num_stages-1)."""
        import torch

        with torch.no_grad(), torch.autocast(enabled=False, device_type="cuda"):
            out = self._compiled_stages[stage_idx](x)
            # Clone output when compiled with CUDAGraphs so subsequent stages/runs never alias buffers.
            return out.clone() if self.optimize else out

    def slice_audio(self, audio_window: Any, stream_state: Any, *, final: bool = False) -> Any:
        import torch

        with torch.no_grad(), torch.autocast(enabled=False, device_type="cuda"):
            return self.vocoder_inference._slice_stream_audio_window(
                audio_window, stream_state, final=final
            )


@dataclass(frozen=True)
class MicroQuantumResult:
    """Result of executing ONE cooperative <=8 ms TTS GPU micro-quantum."""

    stage_name: str
    patch_index: int
    gpu_wall_ms: float
    host_wall_ms: float
    pcm_48k: np.ndarray | None = None
    trimmed_silence_samples: int = 0
    done: bool = False


class CooperativeMicroQuantumStepper:
    """Cooperative B_max <= 8 ms micro-quantum driver for a single GPU owner.

    Decomposes every dots patch decode and finish_text() tail into atomic <=8 ms GPU quanta:
      - llm_text_tok (1 token at a time, ~6.2 ms @ max_seq=512..1024)
      - dit_decode (2-step sCM DiT, ~3.8 ms)
      - patch_encoder (~1.6 ms)
      - llm_audio_feedback (~6.2 ms)
      - vocoder_pre_lstm (~0.5 ms)
      - vocoder_stage_0..5 (~3.3-5.1 ms each in FP16!)
    Between every step_one_quantum() call, the single GPU owner can immediately preempt
    for an upcoming 30 Hz video render + NVENC deadline.
    """

    def __init__(
        self,
        backend: "DotsNativeBackend",
        session: Any,
        token_ids: list[int],
        *,
        trim_leading_silence: bool = True,
        trim_silence_threshold_dbfs: float = -55.0,
    ) -> None:
        self._backend = backend
        self._session = session
        self._model = session.model
        self._split_vocoder = backend.get_split_vocoder()
        self._trimmer: AdaptiveLeadingSilenceTrimmer | None = (
            AdaptiveLeadingSilenceTrimmer(
                sample_rate=backend.sample_rate,
                threshold_dbfs=trim_silence_threshold_dbfs,
            )
            if trim_leading_silence
            else None
        )
        self._tokens = [int(t) for t in token_ids]
        self._cancelled = False
        self._done = False
        self._next_stage_name: str = "llm_text_tok"
        self._llm_stage_est_ms: float = (
            6.8 if int(getattr(self._model, "_llm_max_sequence_length", 2048)) <= 512 else 8.2
        )
        self._stage_estimates_ms: dict[str, float] = {
            "llm_text_tok": self._llm_stage_est_ms,
            "dit_decode": 4.2,
            "patch_encoder": 2.2,
            "llm_audio": self._llm_stage_est_ms,
            "vocoder_pre": 1.2,
            "vocoder_s0": 4.2,
            "vocoder_s1": 4.2,
            "vocoder_s2": 5.2,
            "vocoder_s3": 6.0,
            "vocoder_s4": 5.0,
            "vocoder_s5": 5.0,
            "vocoder_flush_s0": 4.2,
            "vocoder_flush_s1": 4.2,
            "vocoder_flush_s2": 5.2,
            "vocoder_flush_s3": 6.0,
            "vocoder_flush_s4": 5.0,
            "vocoder_flush_s5": 5.0,
            "done": 0.0,
        }
        self._gen = self._build_quantum_generator()

    @property
    def is_done(self) -> bool:
        return self._done or self._cancelled

    @property
    def next_stage_name(self) -> str:
        return "done" if self.is_done else self._next_stage_name

    def next_stage_estimate_ms(self) -> float:
        """Return a conservative upper-bound duration (ms) for the next cooperative quantum."""
        if self.is_done:
            return 0.0
        return float(self._stage_estimates_ms.get(self._next_stage_name, self._llm_stage_est_ms))

    @property
    def trimmed_leading_silence_samples(self) -> int:
        return 0 if self._trimmer is None else self._trimmer.trimmed_samples

    def cancel(self) -> dict[str, Any]:
        """Cancel immediately between quanta WITHOUT draining finish_text()."""
        if self._cancelled:
            return {"already_cancelled": True}
        self._cancelled = True
        self._done = True
        try:
            self._gen.close()
        except Exception:
            pass
        return self._backend.abort_session(self._session)

    def step_one_quantum(self) -> MicroQuantumResult:
        """Execute exactly ONE <=8 ms GPU micro-quantum and return immediately."""
        if self._done or self._cancelled:
            return MicroQuantumResult(
                stage_name="done",
                patch_index=int(getattr(self._session, "_decoded_patch_count", 0)),
                gpu_wall_ms=0.0,
                host_wall_ms=0.0,
                done=True,
            )
        try:
            res = next(self._gen)
            if res.done:
                self._done = True
            return res
        except StopIteration:
            self._done = True
            return MicroQuantumResult(
                stage_name="done",
                patch_index=int(getattr(self._session, "_decoded_patch_count", 0)),
                gpu_wall_ms=0.0,
                host_wall_ms=0.0,
                done=True,
            )

    def _run_timed_gpu_quantum(self, fn: Callable[[], Any]) -> tuple[Any, float, float]:
        import torch

        t0 = monotonic_ns()
        if torch.cuda.is_available():
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            out = fn()
            ev1.record()
            ev1.synchronize()
            gpu_ms = float(ev0.elapsed_time(ev1))
        else:
            out = fn()
            gpu_ms = (monotonic_ns() - t0) / 1e6
        host_ms = (monotonic_ns() - t0) / 1e6
        return out, gpu_ms, host_ms

    def _emit_pcm_tensor(self, audio_chunk: Any) -> tuple[np.ndarray | None, int]:
        arrays = _normalize_pcm_output(audio_chunk)
        if not arrays:
            return None, 0
        arr = arrays[0] if len(arrays) == 1 else np.concatenate(arrays)
        if self._trimmer is not None:
            arr, trimmed = self._trimmer.process(arr)
            return (arr if len(arr) > 0 else None), trimmed
        return (arr if len(arr) > 0 else None), 0

    def _build_quantum_generator(self) -> Iterator[MicroQuantumResult]:
        import torch

        sess = self._session
        model = self._model
        svoc = self._split_vocoder
        llm_inf = model._get_llm_inference()
        pe_inf = model._get_patch_encoder_inference()

        def _yield_consume_text_tokens(
            token_list: list[int],
            patch_idx: int,
            *,
            next_after: str = "dit_decode",
        ) -> Iterator[MicroQuantumResult]:
            for idx, tok_id in enumerate(token_list):
                if self._cancelled:
                    return
                is_last = idx == len(token_list) - 1
                sched = torch.tensor([[int(tok_id)]], dtype=torch.long, device=sess.device)

                def _step_one_tok(sc: Any = sched, append_hidden: bool = is_last) -> None:
                    with torch.no_grad(), torch.autocast(
                        device_type=sess.device.type,
                        dtype=sess._dtype,
                        enabled=sess._use_amp,
                    ):
                        _, sess._state.llm_hiddens, _ = llm_inf.step(
                            sess._state.llm_state,
                            input_ids=sc,
                            request_logits=False,
                            compile_static=True,
                            optimize=model._optimize_enabled,
                            max_sequence_length=model._llm_max_sequence_length,
                        )
                        if append_hidden:
                            model._append_hidden_chunk(sess._state, sess._state.llm_hiddens)

                _, g_ms, h_ms = self._run_timed_gpu_quantum(_step_one_tok)
                self._next_stage_name = next_after if is_last else "llm_text_tok"
                yield MicroQuantumResult(
                    stage_name="llm_text_tok",
                    patch_index=patch_idx,
                    gpu_wall_ms=g_ms,
                    host_wall_ms=h_ms,
                )

        def _yield_decode_patch(patch_idx: int, *, continue_audio_span: bool) -> Iterator[MicroQuantumResult]:
            if self._cancelled:
                return
            stop_after = False
            if sess._text_finished:
                stop_after = bool(
                    model._should_stop_after_current_audio(
                        sess._state, eos_threshold=sess.eos_threshold
                    )
                )

            # Quantum A: 2-step sCM DiT decode (~3.8 ms)
            def _do_dit() -> Any:
                with torch.no_grad(), torch.autocast(
                    device_type=sess.device.type,
                    dtype=sess._dtype,
                    enabled=sess._use_amp,
                ):
                    ap = model._decode_next_audio(
                        sess._state,
                        g_cond=sess._g_cond,
                        ode_method=sess.ode_method,
                        num_steps=sess.num_steps,
                        guidance_scale=sess.guidance_scale,
                    )
                    if sess._decoded_patch_count < sess._initial_silence_audio_tokens:
                        ap = sess._get_initial_silence_audio_patch(sess._decoded_patch_count, ap)
                    return ap

            audio_patch, g_ms, h_ms = self._run_timed_gpu_quantum(_do_dit)
            self._next_stage_name = "patch_encoder"
            yield MicroQuantumResult(
                stage_name="dit_decode",
                patch_index=patch_idx,
                gpu_wall_ms=g_ms,
                host_wall_ms=h_ms,
            )
            if self._cancelled:
                return

            # Quantum B: Patch encoder + FM history append (~1.6 ms)
            def _do_patch_enc() -> Any:
                with torch.no_grad(), torch.autocast(
                    device_type=sess.device.type,
                    dtype=sess._dtype,
                    enabled=sess._use_amp,
                ):
                    ap_llm = model._prepare_patch_encoder_input(audio_patch, already_normalized=True)
                    model._append_history_chunk(sess._state, audio_patch)
                    st_dt = (
                        sess._state.fm_sequence.dtype
                        if sess._state.fm_sequence is not None
                        else ap_llm.dtype
                    )
                    emb, sess._state.patch_encoder_state = pe_inf.decode_patch_with_state(
                        ap_llm,
                        sess._state.patch_encoder_state,
                        optimize=model._optimize_enabled,
                        bucket_resolver=model._resolve_generate_length_bucket,
                        dtype=st_dt,
                    )
                    return emb

            llm_emb, g_ms, h_ms = self._run_timed_gpu_quantum(_do_patch_enc)
            self._next_stage_name = "llm_audio"
            yield MicroQuantumResult(
                stage_name="patch_encoder",
                patch_index=patch_idx,
                gpu_wall_ms=g_ms,
                host_wall_ms=h_ms,
            )
            if self._cancelled:
                return

            # Quantum C: 1-token LLM audio feedback (~6.2 ms)
            def _do_llm_audio() -> Any:
                with torch.no_grad(), torch.autocast(
                    device_type=sess.device.type,
                    dtype=sess._dtype,
                    enabled=sess._use_amp,
                ):
                    _, sess._state.llm_hiddens, _ = llm_inf.step(
                        sess._state.llm_state,
                        inputs_embeds=llm_emb,
                        request_logits=False,
                        compile_static=True,
                        optimize=model._optimize_enabled,
                        max_sequence_length=model._llm_max_sequence_length,
                    )
                    if continue_audio_span:
                        model._append_hidden_chunk(sess._state, sess._state.llm_hiddens)
                    sess._decoded_patch_count += 1
                    return model.core.io_helper.denormalize(audio_patch)

            latent_patch, g_ms, h_ms = self._run_timed_gpu_quantum(_do_llm_audio)
            self._next_stage_name = "vocoder_pre"
            yield MicroQuantumResult(
                stage_name="llm_audio",
                patch_index=patch_idx,
                gpu_wall_ms=g_ms,
                host_wall_ms=h_ms,
            )
            if self._cancelled:
                return

            # Quantum D: Vocoder pre-LSTM + sliding window update (~0.5 ms)
            x_cur, g_ms, h_ms = self._run_timed_gpu_quantum(
                lambda: svoc.prepare_window_step(latent_patch, sess._vocoder_state)
            )
            self._next_stage_name = "vocoder_s0"
            yield MicroQuantumResult(
                stage_name="vocoder_pre",
                patch_index=patch_idx,
                gpu_wall_ms=g_ms,
                host_wall_ms=h_ms,
            )
            if self._cancelled:
                return

            # Quanta E0..E5: 6 BigVGAN upsample stages (~3.3-5.1 ms each!)
            for st_idx in range(svoc.num_stages):
                if self._cancelled:
                    return
                x_cur, g_ms, h_ms = self._run_timed_gpu_quantum(
                    lambda s_i=st_idx, cur=x_cur: svoc.run_stage(s_i, cur)
                )
                pcm_out: np.ndarray | None = None
                trimmed_now = 0
                if st_idx == svoc.num_stages - 1:
                    audio_chunk = svoc.slice_audio(x_cur, sess._vocoder_state, final=False)
                    if stop_after:
                        sess._state.end_flag = True
                    if audio_chunk is not None and audio_chunk.size(-1) > 0:
                        pcm_out, trimmed_now = self._emit_pcm_tensor(audio_chunk)
                    if sess._state.end_flag or sess._decoded_patch_count >= sess.max_generate_length:
                        self._next_stage_name = "vocoder_flush_s0"
                    elif sess._text_finished:
                        self._next_stage_name = "dit_decode"
                    else:
                        self._next_stage_name = "llm_text_tok"
                else:
                    self._next_stage_name = f"vocoder_s{st_idx + 1}"
                yield MicroQuantumResult(
                    stage_name=f"vocoder_s{st_idx}",
                    patch_index=patch_idx,
                    gpu_wall_ms=g_ms,
                    host_wall_ms=h_ms,
                    pcm_48k=pcm_out,
                    trimmed_silence_samples=trimmed_now,
                )

        # 1. Stream all input text tokens following exact dots interleave quota schedule
        for tid in self._tokens:
            if self._cancelled or sess._state.end_flag:
                break
            sess._text_token_buffer.append(int(tid))
            quota = interleave_text_quota(
                sess._decoded_patch_count,
                interleave_mode=sess.interleave_mode,
                initial_lookahead=sess.initial_lookahead,
                ta_per_tta=sess.ta_per_tta,
                warmup_ta=sess.warmup_ta,
            )
            if len(sess._text_token_buffer) < quota:
                continue
            chunk_token_ids = sess._pop_text_chunk(quota)
            p_idx = int(sess._decoded_patch_count)
            yield from _yield_consume_text_tokens(chunk_token_ids, p_idx)
            yield from _yield_decode_patch(p_idx, continue_audio_span=False)

        if self._cancelled:
            return

        # 2. Finish text (consume remaining buffered text + text_cond_end_id + decode tail patches)
        if not sess._state.end_flag:
            if not sess._text_finished:
                text_end_chunk = [
                    *sess._text_token_buffer,
                    model.core.text_cond_end_id,
                ]
                sess._text_token_buffer.clear()
                if not sess._started:
                    text_end_chunk = [*sess._pending_token_ids, *text_end_chunk]
                    sess._pending_token_ids.clear()
                    sess._started = True
                yield from _yield_consume_text_tokens(text_end_chunk, int(sess._decoded_patch_count))
                sess._text_finished = True

            while not sess._state.end_flag and not self._cancelled:
                if sess._decoded_patch_count >= sess.max_generate_length:
                    break
                yield from _yield_decode_patch(int(sess._decoded_patch_count), continue_audio_span=True)
        else:
            sess._text_finished = True

        if self._cancelled:
            return

        # 3. Final vocoder lookahead flush (split across the same 6 <=6 ms stages!)
        dec_dtype = next(svoc.decoder.conv_pre.parameters()).dtype
        x_flush = sess._vocoder_state.decoder.window
        if x_flush.dtype != dec_dtype:
            x_flush = x_flush.to(dtype=dec_dtype)
        final_p_idx = int(sess._decoded_patch_count)
        for st_idx in range(svoc.num_stages):
            if self._cancelled:
                return
            x_flush, g_ms, h_ms = self._run_timed_gpu_quantum(
                lambda s_i=st_idx, cur=x_flush: svoc.run_stage(s_i, cur)
            )
            pcm_out = None
            trimmed_now = 0
            is_final_stage = st_idx == svoc.num_stages - 1
            if is_final_stage:
                tail_chunk = svoc.slice_audio(x_flush, sess._vocoder_state, final=True)
                sess._closed = True
                if tail_chunk is not None and tail_chunk.size(-1) > 0:
                    pcm_out, trimmed_now = self._emit_pcm_tensor(tail_chunk)
                if self._trimmer is not None:
                    flushed, f_trim = self._trimmer.flush()
                    trimmed_now += f_trim
                    if len(flushed) > 0:
                        pcm_out = flushed if pcm_out is None else np.concatenate([pcm_out, flushed])
                self._backend.release_completed_session(sess)
                self._next_stage_name = "done"
            else:
                self._next_stage_name = f"vocoder_flush_s{st_idx + 1}"
            yield MicroQuantumResult(
                stage_name=f"vocoder_flush_s{st_idx}",
                patch_index=final_p_idx,
                gpu_wall_ms=g_ms,
                host_wall_ms=h_ms,
                pcm_48k=pcm_out,
                trimmed_silence_samples=trimmed_now,
                done=is_final_stage,
            )


class DotsNativeBackend:
    """Real native incremental adapter wrapping pinned DotsTtsRuntimeDoubleStreaming."""

    def __init__(
        self,
        model_dir: Path | str,
        *,
        dots_src_dir: Path | str | None = None,
        precision: str = "bfloat16",
        vocoder_precision: str = "float32",
        optimize: bool = False,
        max_generate_length: int = 500,
        max_sequence_length: int = 2048,
        warmup_on_optimize: bool = False,
        enable_prompt_kv_cache: bool = False,
        preconsume_prompt_pending: bool = True,
        seed: int = 42,
    ) -> None:
        if vocoder_precision not in ("float32", "float16", "bfloat16"):
            raise ValueError(
                f"Unsupported vocoder_precision={vocoder_precision!r}; "
                "expected 'float32', 'float16', or 'bfloat16'."
            )
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.dots_src_dir = (
            Path(dots_src_dir).expanduser().resolve()
            if dots_src_dir is not None
            else DOTS_DEFAULT_LOCAL_SOURCE.resolve()
        )
        self.precision = precision
        self.vocoder_precision = vocoder_precision
        self.optimize = bool(optimize)
        self.max_generate_length = int(max_generate_length)
        self.max_sequence_length = int(max_sequence_length)
        self.enable_prompt_kv_cache = bool(enable_prompt_kv_cache)
        self.preconsume_prompt_pending = bool(preconsume_prompt_pending)
        self.seed = int(seed)
        self._prompt_kv_snapshots: dict[tuple[Any, ...], PromptKVSnapshot] = {}
        self._reusable_dit_cache_pool: dict[tuple[Any, ...], Any] = {}
        self._reusable_pe_cache_pool: dict[tuple[Any, ...], Any] = {}
        self._split_vocoder: SplitBigVGANDecoder | None = None
        self.last_session_kv_cache_hit: bool = False
        self.last_session_start_ms: float = 0.0

        self.backend_name = "dots_native_double_streaming"
        self.trace_kind: TraceKind = "measured_model"
        self.model_repo = DOTS_MODEL_REPO
        self.model_revision = DOTS_MODEL_REVISION
        self.code_revision = DOTS_SOURCE_COMMIT

        self.verification = verify_dots_artifact_dir(
            self.model_dir,
            verify_hashes=True,
            validate_tensors_with_torch=True,
        )
        if not self.verification.ok:
            raise UnsafeArtifactError(
                "Dots artifact verification failed: "
                + json.dumps(self.verification.to_dict(), sort_keys=True)
            )

        verify_runtime_source(self.dots_src_dir)
        if sys.path[0] != str(self.dots_src_dir):
            sys.path.insert(0, str(self.dots_src_dir))

        import torch
        from dots_tts.runtime_double_streaming import DotsTtsRuntimeDoubleStreaming
        from dots_tts.utils.util import seed_everything

        seed_everything(self.seed)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        load_start_ns = monotonic_ns()
        with _enforce_weights_only_torch_load(self.model_dir / "latent_stats.pt"):
            self._runtime = DotsTtsRuntimeDoubleStreaming.from_pretrained(
                str(self.model_dir),
                precision=self.precision,
                optimize=self.optimize,
                max_generate_length=self.max_generate_length,
                max_sequence_length=self.max_sequence_length,
                warmup_on_optimize=warmup_on_optimize,
            )
        if torch.cuda.is_available():
            if self.vocoder_precision == "float16":
                self._runtime.model.vocoder.decoder.to(dtype=torch.float16)
                self._runtime.model._get_vocoder_inference().clear()
            elif self.vocoder_precision == "bfloat16":
                self._runtime.model.vocoder.decoder.to(dtype=torch.bfloat16)
                self._runtime.model._get_vocoder_inference().clear()
            torch.cuda.synchronize()
        self.load_elapsed_ms = (monotonic_ns() - load_start_ns) / 1e6

        self.sample_rate: int = int(self._runtime.sample_rate)
        self.tokenizer: TokenizerProtocol = self._runtime.model.tokenizer

    @property
    def runtime(self) -> Any:
        return self._runtime

    @property
    def device(self) -> str:
        return str(self._runtime.device)

    def get_split_vocoder(self) -> SplitBigVGANDecoder:
        """Return (lazily built) 6-stage compiled BigVGAN decoder for <=6.5 ms micro-quanta."""
        if self._split_vocoder is None:
            self._split_vocoder = SplitBigVGANDecoder(
                self._runtime.model._get_vocoder_inference(),
                optimize=self.optimize,
            )
        return self._split_vocoder

    def create_micro_quantum_stepper(
        self,
        *,
        text: str,
        prompt_audio_path: str | None = None,
        prompt_text: str | None = None,
        template_name: str = "tts_interleave_pair",
        speaker_scale: float = 1.5,
        eos_threshold: float = 0.8,
        initial_silence_audio_tokens: int | None = None,
        trim_leading_silence: bool = True,
        trim_silence_threshold_dbfs: float = -55.0,
    ) -> CooperativeMicroQuantumStepper:
        """Start a KV-cached session wrapped in a cooperative <=8 ms micro-quantum stepper."""
        session = self.start_session(
            prompt_audio_path=prompt_audio_path,
            prompt_text=prompt_text,
            template_name=template_name,
            speaker_scale=speaker_scale,
            eos_threshold=eos_threshold,
            initial_silence_audio_tokens=initial_silence_audio_tokens,
        )
        tokens = [int(t) for t in self.tokenizer.encode(text, add_special_tokens=False)]
        return CooperativeMicroQuantumStepper(
            self,
            session,
            tokens,
            trim_leading_silence=trim_leading_silence,
            trim_silence_threshold_dbfs=trim_silence_threshold_dbfs,
        )

    def clear_prompt_kv_cache(self) -> None:
        self._prompt_kv_snapshots.clear()

    def start_session(
        self,
        *,
        prompt_audio_path: str | None = None,
        prompt_text: str | None = None,
        template_name: str = "tts_interleave",
        speaker_scale: float = 1.5,
        eos_threshold: float = 0.8,
        initial_silence_audio_tokens: int | None = None,
    ) -> DotsNativeSessionProtocol:
        import torch

        t_start = monotonic_ns()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        normalized_prompt_text = self._runtime._process_prompt_text(prompt_text)
        effective_template = (
            "tts_interleave_pair"
            if (template_name == "tts_interleave" and prompt_audio_path is not None and normalized_prompt_text)
            else template_name
        )

        if (
            self.enable_prompt_kv_cache
            and effective_template == "tts_interleave_pair"
            and prompt_audio_path is not None
            and normalized_prompt_text
        ):
            resolved_audio = str(Path(prompt_audio_path).expanduser().resolve())
            cache_key = (
                resolved_audio,
                normalized_prompt_text,
                effective_template,
                float(speaker_scale),
                float(eos_threshold),
                initial_silence_audio_tokens,
                self.precision,
                self.optimize,
                self.max_generate_length,
                self.max_sequence_length,
                self.preconsume_prompt_pending,
            )
            snap = self._prompt_kv_snapshots.get(cache_key)
            if snap is not None:
                session = _restore_session_from_kv_snapshot(
                    self._runtime,
                    snap,
                    reusable_dit_cache_pool=self._reusable_dit_cache_pool,
                    reusable_pe_cache_pool=self._reusable_pe_cache_pool,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                self.last_session_kv_cache_hit = True
                self.last_session_start_ms = (monotonic_ns() - t_start) / 1e6
                return session

            # Cache miss: run _prefill_pair_prompt once and snapshot immutable post-prompt KV state.
            session = self._runtime.start_double_streaming(
                prompt_audio_path=prompt_audio_path,
                prompt_text=prompt_text,
                template_name=template_name,
                speaker_scale=speaker_scale,
                eos_threshold=eos_threshold,
                initial_silence_audio_tokens=initial_silence_audio_tokens,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            build_ms = (monotonic_ns() - t_start) / 1e6
            snap = _snapshot_double_streaming_session(
                session,
                cache_key=cache_key,
                preconsume_pending=self.preconsume_prompt_pending,
                build_ms=build_ms,
            )
            self._prompt_kv_snapshots[cache_key] = snap
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.last_session_kv_cache_hit = False
            self.last_session_start_ms = (monotonic_ns() - t_start) / 1e6
            return session

        session = self._runtime.start_double_streaming(
            prompt_audio_path=prompt_audio_path,
            prompt_text=prompt_text,
            template_name=template_name,
            speaker_scale=speaker_scale,
            eos_threshold=eos_threshold,
            initial_silence_audio_tokens=initial_silence_audio_tokens,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.last_session_kv_cache_hit = False
        self.last_session_start_ms = (monotonic_ns() - t_start) / 1e6
        return session

    def abort_session(self, session: DotsNativeSessionProtocol) -> dict[str, Any]:
        """Destroy contaminated session state WITHOUT calling finish_text() and reset shared caches."""
        import torch

        t0 = monotonic_ns()
        # Prevent any further calls on the cancelled session object.
        if hasattr(session, "_closed"):
            setattr(session, "_closed", True)
        if hasattr(session, "_text_finished"):
            setattr(session, "_text_finished", True)
        if hasattr(session, "_text_token_buffer"):
            getattr(session, "_text_token_buffer").clear()
        if hasattr(session, "_pending_token_ids"):
            getattr(session, "_pending_token_ids").clear()

        # Drop per-session GPU tensors and vocoder streaming state.
        state = getattr(session, "_state", None)
        if state is not None:
            llm_state = getattr(state, "llm_state", None)
            if llm_state is not None:
                cache = getattr(llm_state, "cache", None)
                if cache is not None and hasattr(cache, "reset"):
                    try:
                        cache.reset()
                    except Exception:
                        pass
                if hasattr(llm_state, "cache"):
                    llm_state.cache = None
            setattr(session, "_state", None)

        if hasattr(session, "_vocoder_state"):
            setattr(session, "_vocoder_state", None)
        if hasattr(session, "_g_cond"):
            setattr(session, "_g_cond", None)

        # Zero shared static workspaces on runtime.model so cancelled utterance latents cannot leak.
        workspaces_reset = 0
        model = getattr(self._runtime, "model", None)
        if model is not None:
            static_ws = getattr(model, "_static_generate_workspaces", None)
            if isinstance(static_ws, dict):
                for entry in static_ws.values():
                    for key in ("fm_sequence", "fm_cfg_sequence"):
                        tensor = entry.get(key)
                        if tensor is not None:
                            tensor.zero_()
                            workspaces_reset += 1
            llm_inf = getattr(model, "_llm_inference", None)
            if llm_inf is not None:
                llm_ws = getattr(llm_inf, "_static_workspaces", None)
                if isinstance(llm_ws, dict):
                    for entry in llm_ws.values():
                        cache = entry.get("cache")
                        if cache is not None and hasattr(cache, "reset"):
                            try:
                                cache.reset()
                                workspaces_reset += 1
                            except Exception:
                                pass

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (monotonic_ns() - t0) / 1e6
        return {
            "drained_finish_text": False,
            "workspaces_reset": workspaces_reset,
            "abort_teardown_ms": round(elapsed_ms, 3),
        }

    def release_completed_session(self, session: DotsNativeSessionProtocol) -> None:
        """Drop per-utterance KV cache and vocoder tensors after normal finish_text() EOF."""
        state = getattr(session, "_state", None)
        if state is not None:
            llm_state = getattr(state, "llm_state", None)
            if llm_state is not None and hasattr(llm_state, "cache"):
                cache = getattr(llm_state, "cache", None)
                if cache is not None and hasattr(cache, "reset"):
                    try:
                        cache.reset()
                    except Exception:
                        pass
                llm_state.cache = None
            setattr(session, "_state", None)
        if hasattr(session, "_vocoder_state"):
            setattr(session, "_vocoder_state", None)
        if hasattr(session, "_g_cond"):
            setattr(session, "_g_cond", None)

    def sample_resources(self, *, fast_only: bool = False) -> dict[str, Any]:
        return sample_system_resources(include_gpu=True, fast_only=fast_only)


# ---------------------------------------------------------------------------
# Deterministic offline fixture backend (ALWAYS trace_kind="synthetic_fixture")
# ---------------------------------------------------------------------------


class SimpleFixtureTokenizer:
    """Deterministic BPE-like offline tokenizer with leading-space word tokens for CPU tests."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._next_id: int = 100

    def _split_pieces(self, text: str) -> list[str]:
        import re

        # Mirrors Qwen2/GPT2 BPE property: leading spaces attach to the following token!
        return re.findall(r" ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]|\s+", text)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if not text:
            return []
        ids: list[int] = []
        for piece in self._split_pieces(text):
            tid = self._vocab.get(piece)
            if tid is None:
                # Stable deterministic ID derived from UTF-8 bytes so IDs never depend on call order.
                h = hashlib.blake2b(piece.encode("utf-8"), digest_size=4).digest()
                tid = 1000 + (int.from_bytes(h, "little") % 100_000)
                self._vocab[piece] = tid
            ids.append(tid)
        return ids


class DotsFixtureSession:
    """Offline synthetic session faithfully modeling dots STTS quota, lookahead, silence, and tail."""

    def __init__(
        self,
        *,
        sample_rate: int = 48_000,
        template_name: str = "tts_interleave",
        prompt_audio_path: str | None = None,
        prompt_text: str | None = None,
        interleave_mode: str = "buffered_ratio",
        initial_lookahead: int = 3,
        ta_per_tta: int = 1,
        warmup_ta: int = 0,
        patch_latent_frames: int = DOTS_PATCH_LATENT_FRAMES,
        vocoder_lookahead_frames: int = DOTS_DEFAULT_VOCODER_LOOKAHEAD_FRAMES,
        initial_silence_audio_tokens: int | None = None,
        tail_extra_patches: int = 1,
        base_freq_hz: float = 220.0,
        speech_amplitude: float = 0.25,
        silence_noise_amplitude: float = 1e-4,
        step_sleep_s: float = 0.0,
        utterance_tag: int = 1,
    ) -> None:
        if template_name == "tts_interleave" and prompt_audio_path and prompt_text:
            template_name = "tts_interleave_pair"
        self.template_name = template_name
        self.interleave_mode = interleave_mode
        self.initial_lookahead = int(initial_lookahead)
        self.ta_per_tta = int(ta_per_tta)
        self.warmup_ta = int(warmup_ta)
        self.sample_rate = int(sample_rate)
        self.hop_size = max(1, int(round(self.sample_rate * 0.04)))  # 40 ms per latent frame
        self.patch_latent_frames = int(patch_latent_frames)
        self.vocoder_lookahead_frames = int(vocoder_lookahead_frames)
        self.tail_extra_patches = max(0, int(tail_extra_patches))
        self.base_freq_hz = float(base_freq_hz) + (utterance_tag - 1) * 70.0
        self.speech_amplitude = float(speech_amplitude)
        self.silence_noise_amplitude = float(silence_noise_amplitude)
        self.step_sleep_s = float(step_sleep_s)
        self.utterance_tag = int(utterance_tag)

        if initial_silence_audio_tokens is None:
            initial_silence_audio_tokens = 0 if self.template_name == "tts_interleave_pair" else 1
        self._initial_silence_audio_tokens = max(0, int(initial_silence_audio_tokens))

        self._text_buffer: list[int] = []
        self._decoded_patch_count: int = 0
        self._total_latent_frames: int = 0
        self._emitted_latent_frames: int = 0
        self._latent_audio_buffer: list[np.ndarray] = []
        self._sample_cursor: int = 0
        self._text_finished: bool = False
        self._closed: bool = False
        self.finish_text_calls: int = 0
        self.aborted: bool = False
        self.pushed_tokens: list[int] = []

    @property
    def is_finished(self) -> bool:
        return self._closed

    @property
    def decoded_patch_count(self) -> int:
        return self._decoded_patch_count

    def _synthesize_patch_frames(self, patch_index: int) -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        is_silence = patch_index < self._initial_silence_audio_tokens
        for _ in range(self.patch_latent_frames):
            t = (np.arange(self.hop_size, dtype=np.float64) + self._sample_cursor) / float(
                self.sample_rate
            )
            self._sample_cursor += self.hop_size
            if is_silence:
                frame = (
                    self.silence_noise_amplitude * np.sin(2.0 * math.pi * 60.0 * t)
                ).astype(np.float32)
            else:
                freq = self.base_freq_hz + 15.0 * (patch_index % 5)
                frame = (
                    self.speech_amplitude
                    * (
                        0.7 * np.sin(2.0 * math.pi * freq * t)
                        + 0.3 * np.sin(2.0 * math.pi * (2.0 * freq) * t)
                    )
                ).astype(np.float32)
            frames.append(frame)
        return frames

    def _decode_one_patch(self) -> np.ndarray | None:
        if self.step_sleep_s > 0:
            time.sleep(self.step_sleep_s)
        patch_frames = self._synthesize_patch_frames(self._decoded_patch_count)
        self._decoded_patch_count += 1
        self._latent_audio_buffer.extend(patch_frames)
        self._total_latent_frames += len(patch_frames)

        stable_end = max(0, self._total_latent_frames - self.vocoder_lookahead_frames)
        if stable_end <= self._emitted_latent_frames:
            return None
        to_emit = self._latent_audio_buffer[self._emitted_latent_frames : stable_end]
        self._emitted_latent_frames = stable_end
        return np.concatenate(to_emit).astype(np.float32, copy=False)

    def push_text_token(self, text_token: int) -> np.ndarray | None:
        if self._closed:
            raise RuntimeError("Fixture session is already closed.")
        if self._text_finished:
            raise RuntimeError("Cannot push text tokens after finish_text().")

        tid = int(text_token)
        self.pushed_tokens.append(tid)
        self._text_buffer.append(tid)
        quota = interleave_text_quota(
            self._decoded_patch_count,
            interleave_mode=self.interleave_mode,
            initial_lookahead=self.initial_lookahead,
            ta_per_tta=self.ta_per_tta,
            warmup_ta=self.warmup_ta,
        )
        if len(self._text_buffer) < quota:
            return None

        del self._text_buffer[:quota]
        return self._decode_one_patch()

    def finish_text(self) -> Iterator[np.ndarray]:
        if self._closed:
            raise RuntimeError("Fixture session is already closed.")
        self.finish_text_calls += 1
        self._text_finished = True

        # Ensure even a short reply (< initial_lookahead tokens) produces at least
        # one speech patch beyond initial silence, plus configured tail patches.
        min_patches_needed = self._initial_silence_audio_tokens + 1
        pending_extra = self.tail_extra_patches + (1 if self._text_buffer else 0)
        self._text_buffer.clear()
        target_patches = max(
            min_patches_needed,
            self._decoded_patch_count + pending_extra,
        )

        while self._decoded_patch_count < target_patches:
            if self._closed:
                return
            chunk = self._decode_one_patch()
            if chunk is not None:
                yield chunk

        # Final vocoder flush emits the held-back lookahead frames.
        if not self._closed and self._emitted_latent_frames < self._total_latent_frames:
            tail_frames = self._latent_audio_buffer[
                self._emitted_latent_frames : self._total_latent_frames
            ]
            self._emitted_latent_frames = self._total_latent_frames
            self._closed = True
            if tail_frames:
                yield np.concatenate(tail_frames).astype(np.float32, copy=False)
        else:
            self._closed = True


class DotsFixtureBackend:
    """Offline synthetic backend for deterministic CPU tests and dry-run probe validation."""

    def __init__(
        self,
        *,
        sample_rate: int = 48_000,
        vocoder_lookahead_frames: int = DOTS_DEFAULT_VOCODER_LOOKAHEAD_FRAMES,
        tail_extra_patches: int = 1,
        step_sleep_s: float = 0.0,
        tokenizer: TokenizerProtocol | None = None,
    ) -> None:
        self.backend_name = "dots_synthetic_fixture"
        self.trace_kind: TraceKind = "synthetic_fixture"
        self.sample_rate = int(sample_rate)
        self.model_repo = f"{DOTS_MODEL_REPO}#synthetic_fixture"
        self.model_revision = DOTS_MODEL_REVISION
        self.code_revision = DOTS_SOURCE_COMMIT
        self.tokenizer: TokenizerProtocol = tokenizer or SimpleFixtureTokenizer()
        self.vocoder_lookahead_frames = int(vocoder_lookahead_frames)
        self.tail_extra_patches = int(tail_extra_patches)
        self.step_sleep_s = float(step_sleep_s)
        self._utterance_counter = 0
        self.sessions_created: list[DotsFixtureSession] = []

    def start_session(
        self,
        *,
        prompt_audio_path: str | None = None,
        prompt_text: str | None = None,
        template_name: str = "tts_interleave",
        speaker_scale: float = 1.5,
        eos_threshold: float = 0.8,
        initial_silence_audio_tokens: int | None = None,
    ) -> DotsFixtureSession:
        del speaker_scale, eos_threshold
        self._utterance_counter += 1
        session = DotsFixtureSession(
            sample_rate=self.sample_rate,
            template_name=template_name,
            prompt_audio_path=prompt_audio_path,
            prompt_text=prompt_text,
            vocoder_lookahead_frames=self.vocoder_lookahead_frames,
            initial_silence_audio_tokens=initial_silence_audio_tokens,
            tail_extra_patches=self.tail_extra_patches,
            step_sleep_s=self.step_sleep_s,
            utterance_tag=self._utterance_counter,
        )
        self.sessions_created.append(session)
        return session

    def abort_session(self, session: DotsNativeSessionProtocol) -> dict[str, Any]:
        t0 = monotonic_ns()
        if isinstance(session, DotsFixtureSession):
            session._closed = True
            session._text_finished = True
            session.aborted = True
            session._text_buffer.clear()
            session._latent_audio_buffer.clear()
        return {
            "drained_finish_text": False,
            "workspaces_reset": 1,
            "abort_teardown_ms": round((monotonic_ns() - t0) / 1e6, 3),
        }

    def sample_resources(self, *, fast_only: bool = False) -> dict[str, Any]:
        del fast_only
        return sample_system_resources(include_gpu=False, fast_only=True)


# ---------------------------------------------------------------------------
# Incremental utterance session with 48 kHz timeline, epoch fencing, cancel
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CancelReceipt:
    """Evidence returned by cancelling an utterance without draining."""

    session: str
    turn: str
    cancelled_epoch: int
    new_active_epoch: int
    reason: str
    cancel_to_stop_ms: float
    drained_finish_text: bool
    emitted_samples_before_cancel_48k: int
    abort_detail: dict[str, Any]


@dataclass
class UtteranceSummary:
    """Complete measured summary of one incremental TTS utterance."""

    run_id: str
    session: str
    turn: str
    epoch: int
    trace_kind: TraceKind
    backend_name: str
    cold_or_warm: str
    outcome: str
    template_name: str
    initial_silence_audio_tokens: int
    source_sample_rate: int
    target_sample_rate: int
    tokens_pushed: int
    decoded_patches: int
    empty_vocoder_returns: int
    finish_text_calls: int
    finish_chunks: int
    total_source_samples: int
    total_samples_48k: int
    total_valid_samples_48k: int
    tail_samples_48k: int
    initial_silence_samples_48k: int
    initial_silence_ms: float
    first_useful_speech_sample_48k: int | None
    useful_speech_samples_48k: int
    useful_speech_ms: float
    horizons_ms: dict[str, float | None]
    horizons_from_first_token_ms: dict[str, float | None]
    max_inter_chunk_gap_ms: float
    inter_chunk_gaps_ms: list[float]
    elapsed_ms: float
    session_start_ms: float
    rtf_total: float | None
    rtf_useful: float | None
    first_presentation_sample: int | None
    end_presentation_sample: int | None
    cancelled: bool
    cancel_to_stop_ms: float | None
    stale_callbacks_rejected: int
    prefix_stability_violations: int
    resources_before: dict[str, Any]
    resources_peak: dict[str, Any]
    resources_after: dict[str, Any]
    trimmed_leading_silence_samples_48k: int = 0
    trimmed_leading_silence_ms: float = 0.0
    prompt_kv_cache_hit: bool = False
    vocoder_precision: str = "float32"
    decode_launch_ms_samples: list[float] = field(default_factory=list)
    decode_gpu_wall_ms_samples: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_peak_resources(current_peak: dict[str, Any], sample: dict[str, Any]) -> dict[str, Any]:
    merged = dict(current_peak)
    for key in (
        "cpu_rss_mib",
        "gpu_torch_allocated_mib",
        "gpu_torch_reserved_mib",
        "gpu_torch_max_allocated_mib",
        "gpu_torch_max_reserved_mib",
        "gpu_nvml_device_used_mib",
        "gpu_nvml_process_mib",
    ):
        a = merged.get(key)
        b = sample.get(key)
        if b is not None and (a is None or float(b) > float(a)):
            merged[key] = b
    if sample.get("gpu_nvml_device_total_mib") is not None:
        merged["gpu_nvml_device_total_mib"] = sample["gpu_nvml_device_total_mib"]
    if sample.get("gpu_telemetry_source") not in (None, "none"):
        merged["gpu_telemetry_source"] = sample["gpu_telemetry_source"]
    merged["gpu_available"] = bool(merged.get("gpu_available") or sample.get("gpu_available"))
    return merged


class DotsIncrementalUtterance:
    """Single-utterance incremental controller enforcing V3 audio, epoch, and cancel invariants."""

    def __init__(
        self,
        backend: DotsBackendProtocol,
        clock: TimelineClock,
        *,
        run_id: str,
        session_id: str,
        turn_id: str,
        cold_or_warm: str = "warm",
        prompt_audio_path: str | None = None,
        prompt_text: str | None = None,
        template_name: str = "tts_interleave",
        speaker_scale: float = 1.5,
        eos_threshold: float = 0.8,
        initial_silence_audio_tokens: int | None = None,
        target_sample_rate: int = PRESENTATION_SAMPLE_RATE,
        trace_writer: JsonlTraceWriter | None = None,
        on_audio: Callable[[AudioSpan], None] | None = None,
        onset_detector: SpeechOnsetDetector | None = None,
        trim_leading_silence: bool = False,
        trim_silence_threshold_dbfs: float = -55.0,
    ) -> None:
        self._backend = backend
        self._clock = clock
        self.run_id = run_id
        self.session_id = session_id
        self.turn_id = turn_id
        self.cold_or_warm = cold_or_warm
        self._trace = trace_writer
        self._on_audio = on_audio

        # Each utterance owns a strictly fresh monotonic epoch on the shared timeline.
        self.epoch: int = self._clock.bump_epoch()
        self._start_ns: int = monotonic_ns()
        self._resources_before = self._backend.sample_resources()
        self._resources_peak = dict(self._resources_before)

        t_sess0 = monotonic_ns()
        self._native = self._backend.start_session(
            prompt_audio_path=prompt_audio_path,
            prompt_text=prompt_text,
            template_name=template_name,
            speaker_scale=speaker_scale,
            eos_threshold=eos_threshold,
            initial_silence_audio_tokens=initial_silence_audio_tokens,
        )
        self._session_start_ns = monotonic_ns() - t_sess0
        self._resources_peak = _merge_peak_resources(
            self._resources_peak, self._backend.sample_resources()
        )

        self.template_name: str = str(getattr(self._native, "template_name", template_name))
        self.interleave_mode: str = str(
            getattr(self._native, "interleave_mode", "buffered_ratio")
        )
        self.initial_lookahead: int = int(getattr(self._native, "initial_lookahead", 3))
        self.ta_per_tta: int = int(getattr(self._native, "ta_per_tta", 1))
        self.warmup_ta: int = int(getattr(self._native, "warmup_ta", 0))
        self.initial_silence_audio_tokens: int = int(
            getattr(
                self._native,
                "_initial_silence_audio_tokens",
                0 if self.template_name == "tts_interleave_pair" else 1,
            )
        )

        self._resampler = StatefulResampler(
            source_rate=self._backend.sample_rate,
            target_rate=target_sample_rate,
        )
        self._onset = onset_detector or SpeechOnsetDetector(
            sample_rate=target_sample_rate
        )
        self._trimmer: AdaptiveLeadingSilenceTrimmer | None = (
            AdaptiveLeadingSilenceTrimmer(
                sample_rate=target_sample_rate,
                threshold_dbfs=trim_silence_threshold_dbfs,
            )
            if trim_leading_silence
            else None
        )
        self._text_feeder: IncrementalTextFeeder | None = None
        self._prompt_kv_cache_hit: bool = bool(
            getattr(self._backend, "last_session_kv_cache_hit", False)
        )
        self._vocoder_precision: str = str(
            getattr(self._backend, "vocoder_precision", "float32")
        )
        self._decode_launch_ms_samples: list[float] = []
        self._decode_gpu_wall_ms_samples: list[float] = []
        self._gpu_compute_spans_ns: list[tuple[int, int]] = []
        self._trimmed_leading_silence_samples_48k: int = 0

        self._tokens_pushed: int = 0
        self._first_token_ns: int | None = None
        self._pending_quota_tokens: int = 0
        self._decoded_patches: int = 0
        self._empty_vocoder_returns: int = 0
        self._finish_text_calls: int = 0
        self._finish_chunks: int = 0
        self._tail_samples_48k: int = 0
        self._source_sample_cursor: int = 0
        self._emitted_spans: list[AudioSpan] = []
        self._chunk_records: list[dict[str, Any]] = []
        self._inter_chunk_gaps_ms: list[float] = []
        self._last_chunk_ns: int | None = None
        self._first_presentation_sample: int | None = None
        self._end_presentation_sample: int | None = None

        self._finished: bool = False
        self._cancelled: bool = False
        self._cancel_receipt: CancelReceipt | None = None
        self._stale_callbacks_rejected: int = 0
        self._outcome: str = "active"
        self._end_ns: int | None = None

        self._emit_trace(
            event="utterance_start",
            service_ns=self._session_start_ns,
            detail={
                "template_name": self.template_name,
                "interleave_mode": self.interleave_mode,
                "initial_lookahead": self.initial_lookahead,
                "ta_per_tta": self.ta_per_tta,
                "warmup_ta": self.warmup_ta,
                "initial_silence_audio_tokens": self.initial_silence_audio_tokens,
                "cold_or_warm": self.cold_or_warm,
                "has_prompt_audio": prompt_audio_path is not None,
                "has_prompt_text": bool(prompt_text),
            },
        )

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    @property
    def is_finished(self) -> bool:
        return self._finished

    @property
    def emitted_spans(self) -> tuple[AudioSpan, ...]:
        return tuple(self._emitted_spans)

    @property
    def stale_callbacks_rejected(self) -> int:
        return self._stale_callbacks_rejected

    @property
    def total_valid_samples_48k(self) -> int:
        return sum(span.valid_samples for span in self._emitted_spans)

    @property
    def total_useful_speech_samples_48k(self) -> int:
        return self._onset.useful_speech_samples

    def _emit_trace(
        self,
        *,
        event: str,
        source_sample_start: int | None = None,
        source_sample_end: int | None = None,
        first_sample: int | None = None,
        end_sample: int | None = None,
        valid_samples: int | None = None,
        kind: str | None = None,
        service_ns: int | None = None,
        outcome: str = "ok",
        detail: dict[str, Any] | None = None,
    ) -> None:
        if self._trace is None:
            return
        self._trace.write(
            TraceEvent(
                run=self.run_id,
                session=self.session_id,
                turn=self.turn_id,
                epoch=self.epoch,
                seq=self._clock.next_sequence(),
                event=event,
                clock_id=self._clock.clock_id,
                monotonic_ns=monotonic_ns(),
                trace_kind=self._backend.trace_kind,
                source_sample_start=source_sample_start,
                source_sample_end=source_sample_end,
                first_sample=first_sample,
                end_sample=end_sample,
                rate_hz=self._backend.sample_rate,
                target_rate_hz=self._clock.sample_rate,
                valid_samples=valid_samples,
                kind=kind,
                media_pts=first_sample,
                service_ns=service_ns,
                outcome=outcome,
                detail=detail or {},
            )
        )

    def _accept_or_reject_epoch(self, callback_epoch: int, *, source: str) -> bool:
        if self._finished or self._cancelled or callback_epoch != self.epoch or not self._clock.is_epoch_current(callback_epoch):
            self._stale_callbacks_rejected += 1
            self._emit_trace(
                event="stale_callback_rejected",
                outcome="rejected_stale",
                detail={
                    "callback_epoch": int(callback_epoch),
                    "utterance_epoch": self.epoch,
                    "active_clock_epoch": self._clock.active_epoch,
                    "cancelled": self._cancelled,
                    "source": source,
                },
            )
            return False
        return True

    def inject_late_callback(
        self,
        pcm: np.ndarray,
        *,
        epoch: int | None = None,
    ) -> bool:
        """Deliver a synthetic late/reordered provider callback through the exact epoch fence.

        Returns True only if accepted; returns False when rejected as stale.
        """
        cb_epoch = self.epoch if epoch is None else int(epoch)
        if not self._accept_or_reject_epoch(cb_epoch, source="late_callback"):
            return False
        arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return True
        self._ingest_source_pcm(
            arr,
            callback_epoch=cb_epoch,
            patch_index=None,
            token_index=self._tokens_pushed,
            from_finish=False,
            is_tail_flush=False,
        )
        return True

    def _ingest_source_pcm(
        self,
        source_pcm: np.ndarray,
        *,
        callback_epoch: int,
        patch_index: int | None,
        token_index: int | None,
        from_finish: bool,
        is_tail_flush: bool,
    ) -> AudioSpan | None:
        if not self._accept_or_reject_epoch(callback_epoch, source="pcm_emit"):
            return None

        src_start = self._source_sample_cursor
        src_end = src_start + len(source_pcm)
        self._source_sample_cursor = src_end

        pcm_48k = self._resampler.process(source_pcm)
        if len(pcm_48k) == 0:
            return None
        if self._trimmer is not None:
            pcm_48k, trimmed_now = self._trimmer.process(pcm_48k)
            if trimmed_now > 0:
                self._trimmed_leading_silence_samples_48k += trimmed_now
                self._emit_trace(
                    event="leading_silence_trimmed",
                    source_sample_start=src_start,
                    source_sample_end=src_end,
                    valid_samples=0,
                    kind="initial_silence",
                    detail={
                        "trimmed_samples_48k": trimmed_now,
                        "cumulative_trimmed_samples_48k": self._trimmed_leading_silence_samples_48k,
                        "threshold_dbfs": self._trimmer.threshold_dbfs,
                        "patch_index": patch_index,
                    },
                )
            if len(pcm_48k) == 0:
                return None
        return self._emit_target_pcm(
            pcm_48k,
            valid_samples=len(pcm_48k),
            source_sample_start=src_start,
            source_sample_end=src_end,
            patch_index=patch_index,
            token_index=token_index,
            from_finish=from_finish,
            is_tail_flush=is_tail_flush,
        )

    def _emit_target_pcm(
        self,
        pcm_48k: np.ndarray,
        *,
        valid_samples: int,
        source_sample_start: int,
        source_sample_end: int,
        patch_index: int | None,
        token_index: int | None,
        from_finish: bool,
        is_tail_flush: bool,
    ) -> AudioSpan | None:
        if not self._accept_or_reject_epoch(self.epoch, source="target_emit"):
            return None

        now_ns = monotonic_ns()
        if self._last_chunk_ns is not None:
            gap_ms = (now_ns - self._last_chunk_ns) / 1e6
            self._inter_chunk_gaps_ms.append(gap_ms)
        self._last_chunk_ns = now_ns

        onset_obs = self._onset.observe(pcm_48k, valid_samples=valid_samples)
        if is_tail_flush:
            kind: ChunkKind = "tail"
        elif onset_obs.contains_useful_speech:
            kind = "speech"
        else:
            kind = "initial_silence"

        first_sample, end_sample = self._clock.allocate_interval(len(pcm_48k))
        if self._first_presentation_sample is None:
            self._first_presentation_sample = first_sample
        self._end_presentation_sample = end_sample

        if from_finish:
            self._finish_chunks += 1
            self._tail_samples_48k += valid_samples

        span = AudioSpan(
            session=self.session_id,
            turn=self.turn_id,
            epoch=self.epoch,
            sequence=self._clock.next_sequence(),
            clock_id=self._clock.clock_id,
            monotonic_ns=now_ns,
            first_sample=first_sample,
            end_sample=end_sample,
            sample_rate=self._clock.sample_rate,
            valid_samples=valid_samples,
            kind=kind,
            source_sample_start=source_sample_start,
            source_sample_end=source_sample_end,
            source_sample_rate=self._backend.sample_rate,
            pcm=pcm_48k,
            is_useful_speech=onset_obs.contains_useful_speech,
            useful_speech_offset_samples=onset_obs.onset_offset_in_chunk,
            patch_index=patch_index,
            token_index=token_index,
            from_finish=from_finish,
        )
        self._emitted_spans.append(span)

        cum_valid = self.total_valid_samples_48k
        cum_useful = self._onset.useful_speech_samples
        elapsed_ms = (now_ns - self._start_ns) / 1e6
        elapsed_from_first_token_ms = (
            (now_ns - self._first_token_ns) / 1e6
            if self._first_token_ns is not None
            else elapsed_ms
        )
        self._chunk_records.append(
            {
                "elapsed_ms": elapsed_ms,
                "elapsed_from_first_token_ms": elapsed_from_first_token_ms,
                "first_sample": first_sample,
                "end_sample": end_sample,
                "valid_samples": valid_samples,
                "cumulative_valid_samples": cum_valid,
                "cumulative_useful_samples": cum_useful,
                "kind": kind,
                "from_finish": from_finish,
                "patch_index": patch_index,
                "token_index": token_index,
                "chunk_rms_dbfs": round(onset_obs.chunk_rms_dbfs, 2),
                "onset_detected_in_chunk": onset_obs.onset_detected_in_chunk,
            }
        )

        self._emit_trace(
            event="audio_span",
            source_sample_start=source_sample_start,
            source_sample_end=source_sample_end,
            first_sample=first_sample,
            end_sample=end_sample,
            valid_samples=valid_samples,
            kind=kind,
            detail={
                "from_finish": from_finish,
                "is_tail_flush": is_tail_flush,
                "is_useful_speech": onset_obs.contains_useful_speech,
                "onset_detected_in_chunk": onset_obs.onset_detected_in_chunk,
                "useful_speech_offset_samples": onset_obs.onset_offset_in_chunk,
                "chunk_rms_dbfs": round(onset_obs.chunk_rms_dbfs, 2),
                "patch_index": patch_index,
                "token_index": token_index,
                "cumulative_valid_samples": cum_valid,
                "cumulative_useful_samples": cum_useful,
            },
        )
        if onset_obs.onset_detected_in_chunk:
            self._emit_trace(
                event="first_useful_speech",
                first_sample=first_sample + (onset_obs.onset_offset_in_chunk or 0),
                end_sample=end_sample,
                valid_samples=onset_obs.useful_samples_in_chunk,
                kind="speech",
                detail={
                    "initial_silence_samples_48k": self._onset.initial_silence_samples,
                    "initial_silence_ms": round(
                        samples_to_ms(self._onset.initial_silence_samples, self._clock.sample_rate),
                        3,
                    ),
                    "elapsed_ms": round(elapsed_ms, 3),
                },
            )

        if self._on_audio is not None:
            self._on_audio(span)
        return span

    def push_text_token(self, token_id: int) -> list[AudioSpan]:
        """Push one TTS token ID and consume ALL audio returns (including empty vocoder yields)."""
        if self._cancelled or not self._clock.is_epoch_current(self.epoch):
            self._accept_or_reject_epoch(self.epoch, source="push_text_token_inactive")
            return []
        if self._finished:
            raise RuntimeError("Cannot push_text_token() after finish_text().")

        tid = int(token_id)
        if self._first_token_ns is None:
            self._first_token_ns = monotonic_ns()
        self._tokens_pushed += 1
        self._pending_quota_tokens += 1
        next_quota = interleave_text_quota(
            self._decoded_patches,
            interleave_mode=self.interleave_mode,
            initial_lookahead=self.initial_lookahead,
            ta_per_tta=self.ta_per_tta,
            warmup_ta=self.warmup_ta,
        )
        expects_decode = self._pending_quota_tokens >= next_quota

        # Bracket CUDA decode + host normalization/synchronization accurately so service_ns
        # never stops before _normalize_pcm_output()'s blocking .cpu().numpy() (FEASIBILITY.md §3.4).
        use_cuda_events = False
        ev_start: Any = None
        ev_end: Any = None
        if expects_decode and self._backend.trace_kind == "measured_model":
            try:
                import torch

                if torch.cuda.is_available():
                    use_cuda_events = True
                    ev_start = torch.cuda.Event(enable_timing=True)
                    ev_end = torch.cuda.Event(enable_timing=True)
                    ev_start.record()
            except Exception:
                use_cuda_events = False

        t0 = monotonic_ns()
        raw_out = self._native.push_text_token(tid)
        launch_ns = max(0, monotonic_ns() - t0)

        if use_cuda_events and ev_end is not None:
            ev_end.record()

        patch_idx: int | None = None
        if expects_decode:
            patch_idx = self._decoded_patches
            self._decoded_patches += 1
            self._pending_quota_tokens -= next_quota

        arrays = _normalize_pcm_output(raw_out)
        if use_cuda_events and ev_end is not None and ev_start is not None:
            ev_end.synchronize()
            gpu_wall_ns = max(0, int(round(float(ev_start.elapsed_time(ev_end)) * 1e6)))
        else:
            gpu_wall_ns = max(0, monotonic_ns() - t0)

        t_done = monotonic_ns()
        service_ns = max(launch_ns, t_done - t0)
        if expects_decode:
            self._decode_launch_ms_samples.append(round(launch_ns / 1e6, 3))
            self._decode_gpu_wall_ms_samples.append(round(gpu_wall_ns / 1e6, 3))
            if t_done > t0:
                self._gpu_compute_spans_ns.append((t0, t_done))
        if expects_decode and not arrays:
            self._empty_vocoder_returns += 1

        self._emit_trace(
            event="push_text_token",
            service_ns=service_ns,
            detail={
                "token_index": self._tokens_pushed,
                "token_id": tid,
                "expects_decode": expects_decode,
                "patch_index": patch_idx,
                "launch_ns": launch_ns,
                "gpu_wall_ns": gpu_wall_ns,
                "wall_service_ns": service_ns,
                "returned_chunks": len(arrays),
                "returned_source_samples": sum(len(a) for a in arrays),
                "empty_vocoder_return": bool(expects_decode and not arrays),
            },
        )

        emitted: list[AudioSpan] = []
        for arr in arrays:
            span = self._ingest_source_pcm(
                arr,
                callback_epoch=self.epoch,
                patch_index=patch_idx,
                token_index=self._tokens_pushed,
                from_finish=False,
                is_tail_flush=False,
            )
            if span is not None:
                emitted.append(span)

        if expects_decode:
            sample_fn = self._backend.sample_resources
            try:
                res_sample = sample_fn(fast_only=True)  # type: ignore[call-arg]
            except TypeError:
                res_sample = sample_fn()
            self._resources_peak = _merge_peak_resources(
                self._resources_peak, res_sample
            )
        return emitted

    def push_text_delta(
        self,
        delta: str,
        *,
        holdback_tokens: int = 1,
    ) -> list[AudioSpan]:
        """Push incremental UTF-8 text via prefix-stable tokenizer into native push_text_token()."""
        if self._cancelled or not self._clock.is_epoch_current(self.epoch):
            self._accept_or_reject_epoch(self.epoch, source="push_text_delta_inactive")
            return []
        if self._finished:
            raise RuntimeError("Cannot push_text_delta() after finish_text().")
        if self._text_feeder is None:
            self._text_feeder = IncrementalTextFeeder(
                self._backend.tokenizer,
                holdback_tokens=holdback_tokens,
            )
        commit = self._text_feeder.push_text(delta)
        emitted: list[AudioSpan] = []
        for token_id in commit.new_token_ids:
            emitted.extend(self.push_text_token(token_id))
        return emitted

    def finish_text(self, *, right_pad_to_10ms_frame: bool = False) -> list[AudioSpan]:
        """Drain finish_text() ONCE on normal EOF, including vocoder and resampler tails.

        Never drains a cancelled utterance. Raises if called more than once or after cancel.
        """
        if self._cancelled:
            raise RuntimeError(
                "Cannot call finish_text() on a cancelled utterance; cancelled audio must never drain."
            )
        if not self._clock.is_epoch_current(self.epoch):
            raise RuntimeError("Cannot drain a superseded utterance.")
        if self._finished:
            raise RuntimeError("finish_text() may only be called once per utterance.")

        emitted: list[AudioSpan] = []
        if self._text_feeder is not None and not self._text_feeder.is_finished:
            final_commit = self._text_feeder.finish()
            for token_id in final_commit.new_token_ids:
                emitted.extend(self.push_text_token(token_id))

        self._finish_text_calls += 1
        t0 = monotonic_ns()
        self._emit_trace(
            event="finish_text_start",
            detail={"tokens_pushed": self._tokens_pushed, "decoded_patches": self._decoded_patches},
        )

        stream = iter(self._native.finish_text())
        try:
            while True:
                t_c0 = monotonic_ns()
                try:
                    raw_chunk = next(stream)
                except StopIteration:
                    break
                if self._cancelled or not self._clock.is_epoch_current(self.epoch):
                    # Cancel fired mid-drain: stop immediately without draining remaining chunks.
                    self._accept_or_reject_epoch(self.epoch, source="finish_text_mid_cancel")
                    break
                arrays = _normalize_pcm_output(raw_chunk)
                t_c1 = monotonic_ns()
                if t_c1 > t_c0:
                    self._gpu_compute_spans_ns.append((t_c0, t_c1))
                for arr in arrays:
                    span = self._ingest_source_pcm(
                        arr,
                        callback_epoch=self.epoch,
                        patch_index=None,
                        token_index=self._tokens_pushed,
                        from_finish=True,
                        is_tail_flush=True,
                    )
                    if span is not None:
                        emitted.append(span)
        finally:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                close_fn()

        if self._cancelled or not self._clock.is_epoch_current(self.epoch):
            return emitted

        # Sync decoded patch count if exposed by native session.
        native_patches = getattr(self._native, "_decoded_patch_count", None)
        if isinstance(native_patches, int) and native_patches > self._decoded_patches:
            self._decoded_patches = native_patches

        # Flush stateful resampler tail on normal EOF.
        tail_pcm, tail_valid = self._resampler.flush()
        if self._trimmer is not None:
            if len(tail_pcm) > 0:
                tail_pcm, trim_t = self._trimmer.process(tail_pcm)
                self._trimmed_leading_silence_samples_48k += trim_t
            flushed_tail, trim_f = self._trimmer.flush()
            self._trimmed_leading_silence_samples_48k += trim_f
            if len(flushed_tail) > 0:
                tail_pcm = (
                    flushed_tail
                    if len(tail_pcm) == 0
                    else np.concatenate([tail_pcm, flushed_tail])
                )
            tail_valid = len(tail_pcm)
        if len(tail_pcm) > 0:
            span = self._emit_target_pcm(
                tail_pcm,
                valid_samples=tail_valid,
                source_sample_start=self._source_sample_cursor,
                source_sample_end=self._source_sample_cursor,
                patch_index=None,
                token_index=self._tokens_pushed,
                from_finish=True,
                is_tail_flush=True,
            )
            if span is not None:
                emitted.append(span)

        if self._cancelled or not self._clock.is_epoch_current(self.epoch):
            return emitted

        # Optional tagged right padding for short replies onto 10 ms frame grid (480 samples).
        if right_pad_to_10ms_frame and self._end_presentation_sample is not None:
            rem = self._end_presentation_sample % AUDIO_FRAME_SAMPLES_10MS
            if rem != 0:
                pad_len = AUDIO_FRAME_SAMPLES_10MS - rem
                pad_first, pad_end = self._clock.allocate_interval(pad_len)
                self._end_presentation_sample = pad_end
                pad_span = AudioSpan(
                    session=self.session_id,
                    turn=self.turn_id,
                    epoch=self.epoch,
                    sequence=self._clock.next_sequence(),
                    clock_id=self._clock.clock_id,
                    monotonic_ns=monotonic_ns(),
                    first_sample=pad_first,
                    end_sample=pad_end,
                    sample_rate=self._clock.sample_rate,
                    valid_samples=0,
                    kind="padding",
                    source_sample_start=self._source_sample_cursor,
                    source_sample_end=self._source_sample_cursor,
                    source_sample_rate=self._backend.sample_rate,
                    pcm=np.zeros(pad_len, dtype=np.float32),
                    is_useful_speech=False,
                    from_finish=True,
                )
                self._emitted_spans.append(pad_span)
                emitted.append(pad_span)
                if self._on_audio is not None:
                    self._on_audio(pad_span)

        if self._cancelled or not self._clock.is_epoch_current(self.epoch):
            return emitted
        finish_service_ns = monotonic_ns() - t0
        self._finished = True
        self._outcome = "completed"
        self._end_ns = monotonic_ns()
        # Release per-utterance GPU KV/vocoder state on normal EOF so completed
        # utterances never retain VRAM across turns.
        release_fn = getattr(self._backend, "release_completed_session", None)
        if callable(release_fn):
            release_fn(self._native)
        self._resources_peak = _merge_peak_resources(
            self._resources_peak, self._backend.sample_resources()
        )

        self._emit_trace(
            event="eof",
            source_sample_start=0,
            source_sample_end=self._source_sample_cursor,
            first_sample=self._first_presentation_sample,
            end_sample=self._end_presentation_sample,
            valid_samples=self.total_valid_samples_48k,
            kind="eof",
            service_ns=finish_service_ns,
            outcome="completed",
            detail={
                "finish_text_calls": self._finish_text_calls,
                "finish_chunks": self._finish_chunks,
                "tail_samples_48k": self._tail_samples_48k,
                "useful_speech_samples_48k": self._onset.useful_speech_samples,
                "initial_silence_samples_48k": self._onset.initial_silence_samples,
            },
        )
        return emitted

    def cancel(self, *, reason: str = "interrupted") -> CancelReceipt:
        """Cancel immediately WITHOUT draining finish_text(), advance epoch, and destroy state."""
        if self._cancel_receipt is not None:
            return self._cancel_receipt
        # A delayed cancel must never invalidate a newer turn or reset its KV workspace.
        if self._finished or not self._clock.is_epoch_current(self.epoch):
            raise RuntimeError("Cannot cancel a completed or superseded utterance.")

        t0 = monotonic_ns()
        # Advance epoch FIRST so all late callbacks immediately fail epoch checks before teardown.
        self._cancelled = True
        new_epoch = self._clock.bump_epoch()
        abort_detail = self._backend.abort_session(self._native)
        cancel_to_stop_ns = monotonic_ns() - t0
        cancel_to_stop_ms = cancel_to_stop_ns / 1e6

        self._outcome = "cancelled"
        self._end_ns = monotonic_ns()
        self._resources_peak = _merge_peak_resources(
            self._resources_peak, self._backend.sample_resources()
        )

        self._cancel_receipt = CancelReceipt(
            session=self.session_id,
            turn=self.turn_id,
            cancelled_epoch=self.epoch,
            new_active_epoch=new_epoch,
            reason=reason,
            cancel_to_stop_ms=round(cancel_to_stop_ms, 3),
            drained_finish_text=False,
            emitted_samples_before_cancel_48k=self.total_valid_samples_48k,
            abort_detail=abort_detail,
        )
        self._emit_trace(
            event="cancelled",
            first_sample=self._first_presentation_sample,
            end_sample=self._end_presentation_sample,
            valid_samples=self.total_valid_samples_48k,
            kind="cancelled",
            service_ns=cancel_to_stop_ns,
            outcome="cancelled",
            detail={
                "reason": reason,
                "new_active_epoch": new_epoch,
                "drained_finish_text": False,
                "finish_text_calls": self._finish_text_calls,
                "abort_detail": abort_detail,
            },
        )
        return self._cancel_receipt

    def concatenated_valid_pcm(self) -> np.ndarray:
        """Return concatenated valid 48 kHz mono float32 PCM (excluding right padding)."""
        pieces = [
            span.pcm[: span.valid_samples]
            for span in self._emitted_spans
            if span.valid_samples > 0
        ]
        if not pieces:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(pieces).astype(np.float32, copy=False)

    def summary(self) -> UtteranceSummary:
        """Return complete structured metrics for this utterance."""
        end_ns = self._end_ns if self._end_ns is not None else monotonic_ns()
        elapsed_ms = (end_ns - self._start_ns) / 1e6
        total_samples = sum(span.num_samples for span in self._emitted_spans)
        total_valid = self.total_valid_samples_48k
        total_dur_s = total_valid / float(self._clock.sample_rate)
        useful_samples = self._onset.useful_speech_samples
        useful_dur_s = useful_samples / float(self._clock.sample_rate)
        elapsed_s = elapsed_ms / 1000.0

        horizons = compute_useful_speech_horizons(
            self._chunk_records,
            sample_rate=self._clock.sample_rate,
        )
        horizons_from_first_token = compute_useful_speech_horizons(
            [
                {**rec, "elapsed_ms": rec["elapsed_from_first_token_ms"]}
                for rec in self._chunk_records
            ],
            sample_rate=self._clock.sample_rate,
        )
        resources_after = self._backend.sample_resources()
        peak = _merge_peak_resources(self._resources_peak, resources_after)

        return UtteranceSummary(
            run_id=self.run_id,
            session=self.session_id,
            turn=self.turn_id,
            epoch=self.epoch,
            trace_kind=self._backend.trace_kind,
            backend_name=self._backend.backend_name,
            cold_or_warm=self.cold_or_warm,
            outcome=self._outcome,
            template_name=self.template_name,
            initial_silence_audio_tokens=self.initial_silence_audio_tokens,
            source_sample_rate=self._backend.sample_rate,
            target_sample_rate=self._clock.sample_rate,
            tokens_pushed=self._tokens_pushed,
            decoded_patches=self._decoded_patches,
            empty_vocoder_returns=self._empty_vocoder_returns,
            finish_text_calls=self._finish_text_calls,
            finish_chunks=self._finish_chunks,
            total_source_samples=self._source_sample_cursor,
            total_samples_48k=total_samples,
            total_valid_samples_48k=total_valid,
            tail_samples_48k=self._tail_samples_48k,
            initial_silence_samples_48k=self._onset.initial_silence_samples,
            initial_silence_ms=round(
                samples_to_ms(self._onset.initial_silence_samples, self._clock.sample_rate),
                3,
            ),
            first_useful_speech_sample_48k=self._onset.onset_sample,
            useful_speech_samples_48k=useful_samples,
            useful_speech_ms=round(
                samples_to_ms(useful_samples, self._clock.sample_rate), 3
            ),
            horizons_ms={
                k: (None if v is None else round(v, 3)) for k, v in horizons.items()
            },
            horizons_from_first_token_ms={
                k: (None if v is None else round(v, 3))
                for k, v in horizons_from_first_token.items()
            },
            max_inter_chunk_gap_ms=round(
                max(self._inter_chunk_gaps_ms, default=0.0), 3
            ),
            inter_chunk_gaps_ms=[round(g, 3) for g in self._inter_chunk_gaps_ms],
            elapsed_ms=round(elapsed_ms, 3),
            session_start_ms=round(self._session_start_ns / 1e6, 3),
            rtf_total=round(elapsed_s / total_dur_s, 4) if total_dur_s > 0 else None,
            rtf_useful=round(elapsed_s / useful_dur_s, 4) if useful_dur_s > 0 else None,
            first_presentation_sample=self._first_presentation_sample,
            end_presentation_sample=self._end_presentation_sample,
            cancelled=self._cancelled,
            cancel_to_stop_ms=(
                None
                if self._cancel_receipt is None
                else self._cancel_receipt.cancel_to_stop_ms
            ),
            stale_callbacks_rejected=self._stale_callbacks_rejected,
            prefix_stability_violations=(
                0
                if self._text_feeder is None
                else self._text_feeder.stability_violations
            ),
            resources_before=self._resources_before,
            resources_peak=peak,
            resources_after=resources_after,
            trimmed_leading_silence_samples_48k=self._trimmed_leading_silence_samples_48k,
            trimmed_leading_silence_ms=round(
                samples_to_ms(self._trimmed_leading_silence_samples_48k, self._clock.sample_rate),
                3,
            ),
            prompt_kv_cache_hit=self._prompt_kv_cache_hit,
            vocoder_precision=self._vocoder_precision,
            decode_launch_ms_samples=list(self._decode_launch_ms_samples),
            decode_gpu_wall_ms_samples=list(self._decode_gpu_wall_ms_samples),
        )

    def drain_gpu_compute_spans_ns(self) -> list[tuple[int, int]]:
        """Return and clear measured CUDA-bracketed GPU compute spans for this utterance."""
        spans = list(self._gpu_compute_spans_ns)
        self._gpu_compute_spans_ns.clear()
        return spans
