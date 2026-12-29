"""Pinned constants, hashing, asset verification, and safe path checks for FlashHead Pro forks."""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from v3.flashhead.assets import CACHE, PINS, ROOT, check_models, pipeline_class, verify
from v3.flashhead.probe import (
    ART,
    BUDGET,
    FPS,
    FRESH,
    HISTORY,
    OVERLAP,
    PORTRAIT,
    SOURCES,
    STEP,
    TICK,
    WINDOW,
    audio_windows,
    embed,
    encoder_args,
    used_mib,
)

__all__ = [
    "ART",
    "B_MASTER_PATH",
    "B_MASTER_REL_PATH",
    "B_MASTER_SHA256",
    "B_VOICE_NAME",
    "BASIS_REVISION",
    "BUDGET",
    "CACHE",
    "CHARACTER_REVISION",
    "DECIMATION_FACTOR",
    "DEFAULT_ALT_NOISE_OFFSET",
    "DEFAULT_BRANCH_GROUP",
    "DEFAULT_CUTOFF_OFFSET_FRAMES",
    "DEFAULT_DONOR_START_FRAME",
    "DEFAULT_MAX_COUNTERFACTUAL_CHUNKS",
    "DEFAULT_MAX_SHIFTED_CHUNKS",
    "DEFAULT_OUT_ROOT",
    "DEFAULT_POST_GROUPS",
    "DEFAULT_SEED",
    "DEFAULT_SHIFTED_END_FRAME",
    "DEFAULT_SHIFTED_FOCUS_RANGE",
    "DEFAULT_SHIFTED_OFFSETS",
    "DEFAULT_SIZE",
    "DEFAULT_SPLICE_FADE_SAMPLES_48K",
    "DEFAULT_STOP_FADE_SAMPLES_48K",
    "FPS",
    "FRESH",
    "HISTORY",
    "HISTORY_PREFIX_16K",
    "OVERLAP",
    "PERMITTED_LEAD_FRAMES_25HZ",
    "PERMITTED_LEAD_MS",
    "PERMITTED_LEAD_SAMPLES_48K",
    "PINS",
    "PORTRAIT",
    "PORTRAIT_SHA256",
    "RESAMPLE_POLY_DOWN",
    "RESAMPLE_POLY_HALF_LEN_16K",
    "RESAMPLE_POLY_HALF_LEN_48K",
    "RESAMPLE_POLY_TAPS_48K",
    "RESAMPLE_POLY_UP",
    "ROOT",
    "SAMPLE_RATE_16K",
    "SAMPLE_RATE_48K",
    "SOURCES",
    "STEP",
    "TICK",
    "TICK_16K",
    "WINDOW",
    "VerifiedInputs",
    "assert_safe_output_dir",
    "audio_windows",
    "check_models",
    "embed",
    "encoder_args",
    "git_head_sha",
    "pipeline_class",
    "sha256_array",
    "sha256_bytes",
    "sha256_file",
    "sha256_tensor",
    "used_mib",
    "verify",
    "verify_b_and_portrait_assets",
]

SAMPLE_RATE_48K = 48_000
SAMPLE_RATE_16K = 16_000
DECIMATION_FACTOR = SAMPLE_RATE_48K // SAMPLE_RATE_16K  # 3
TICK_16K = SAMPLE_RATE_16K // FPS  # 640
HISTORY_PREFIX_16K = HISTORY - STEP  # 110_080 (172 frames @ 16 kHz)

# scipy.signal.resample_poly(x, up=1, down=3) default Kaiser-windowed FIR:
# max_rate = max(1, 3) = 3, half_len = 10 * max_rate = 30 taps at 48 kHz (61 total).
RESAMPLE_POLY_UP = 1
RESAMPLE_POLY_DOWN = 3
RESAMPLE_POLY_HALF_LEN_48K = 10 * max(RESAMPLE_POLY_UP, RESAMPLE_POLY_DOWN)
RESAMPLE_POLY_TAPS_48K = 2 * RESAMPLE_POLY_HALF_LEN_48K + 1
RESAMPLE_POLY_HALF_LEN_16K = RESAMPLE_POLY_HALF_LEN_48K // DECIMATION_FACTOR  # 10

# Permitted future-audio lead budget for a causal live predictor (docs/v3/BRANCHED_PERFORMANCE.md).
PERMITTED_LEAD_MS = 80.0
PERMITTED_LEAD_SAMPLES_48K = 3_840  # 0.080 s * 48,000 Hz
PERMITTED_LEAD_FRAMES_25HZ = 2  # 3,840 / 1,920

# Strictly locked to B master and approved fictional adult portrait only.
B_VOICE_NAME = "b"
B_MASTER_REL_PATH, B_MASTER_SHA256 = SOURCES[B_VOICE_NAME]
B_MASTER_PATH = ART / B_MASTER_REL_PATH
PORTRAIT_SHA256 = "f8439a5ad4d1db38f0e5a1363b2ee350152cf57dfda0202aba628ba3f8ced25c"

CHARACTER_REVISION = "banana01-gemini-v1"
BASIS_REVISION = "flashhead-pro-" + PINS["models"]["pro"]["revision"][:12]

# Ignored local output directory (covered by v3/.gitignore -> artifacts/).
DEFAULT_OUT_ROOT = ART / "forks"

# Bounded default small-probe settings (caller can widen via explicit CLI flags).
DEFAULT_SEED = 77
DEFAULT_ALT_NOISE_OFFSET = 1000
DEFAULT_SIZE = 512
DEFAULT_BRANCH_GROUP = 2  # frame 56 (2.24 s); 2 prefix groups (~11.4 s on 4070 Ti SUPER)
DEFAULT_POST_GROUPS = 1  # frames [56, 84) (1.12 s); 7 branches x 1 group = 9 chunks total
DEFAULT_CUTOFF_OFFSET_FRAMES = 10  # frame 66 (2.64 s, sample 126,720; 400 ms past branch)
DEFAULT_DONOR_START_FRAME = 191  # sample 366,720 (7.64 s in Line 2 of B master, active speech)
DEFAULT_STOP_FADE_SAMPLES_48K = 240  # 5 ms strictly post-cutoff cosine taper (0 = hard zero)
DEFAULT_SPLICE_FADE_SAMPLES_48K = 240  # 5 ms strictly post-cutoff crossfade (0 = hard splice)
DEFAULT_MAX_COUNTERFACTUAL_CHUNKS = 32

# Default small probe for shifted-boundary test around B seed 77 frames 252-253.
DEFAULT_SHIFTED_OFFSETS = (0, 14)
DEFAULT_SHIFTED_END_FRAME = 280  # covers full Groups 0-9 of B including [59,76) and [252,280)
DEFAULT_SHIFTED_FOCUS_RANGE = (252, 254)
DEFAULT_MAX_SHIFTED_CHUNKS = 40


@dataclass(frozen=True)
class VerifiedInputs:
    """Verified local B master and approved portrait provenance."""

    portrait_path: Path
    portrait_sha256: str
    portrait_size_bytes: int
    b_master_path: Path
    b_master_sha256: str
    b_master_size_bytes: int


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> tuple[str, int]:
    size = path.stat().st_size
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return digest, size


def sha256_array(arr: np.ndarray) -> str:
    """Deterministic SHA-256 over array dtype, shape, and contiguous raw bytes."""
    contig = np.ascontiguousarray(arr)
    header = f"ndarray:{contig.dtype.str}:{contig.shape}:".encode("ascii")
    hasher = hashlib.sha256()
    hasher.update(header)
    hasher.update(memoryview(contig).cast("B"))
    return hasher.hexdigest()


def sha256_tensor(tensor: torch.Tensor) -> str:
    """Deterministic SHA-256 over tensor dtype, shape, and exact raw bytes (supports bfloat16)."""
    cpu_contig = tensor.detach().contiguous().cpu()
    raw = cpu_contig.reshape(-1).view(torch.uint8).numpy().tobytes()
    header = f"tensor:{cpu_contig.dtype}:{tuple(cpu_contig.shape)}:".encode("ascii")
    hasher = hashlib.sha256()
    hasher.update(header)
    hasher.update(raw)
    return hasher.hexdigest()


def verify_b_and_portrait_assets(
    *,
    portrait_path: Path = PORTRAIT,
    b_master_path: Path = B_MASTER_PATH,
    expected_portrait_sha256: str = PORTRAIT_SHA256,
    expected_b_sha256: str = B_MASTER_SHA256,
) -> VerifiedInputs:
    """Verify approved portrait and B master audio digests before execution."""
    if not portrait_path.is_file():
        raise FileNotFoundError(f"Approved portrait not found: {portrait_path}")
    if not b_master_path.is_file():
        raise FileNotFoundError(f"B master WAV not found: {b_master_path}")

    p_digest, p_size = sha256_file(portrait_path)
    if p_digest != expected_portrait_sha256:
        raise ValueError(
            f"Unrecognized portrait digest at {portrait_path}: "
            f"expected {expected_portrait_sha256}, got {p_digest}"
        )

    b_digest, b_size = sha256_file(b_master_path)
    if b_digest != expected_b_sha256:
        raise ValueError(
            f"Wrong B master audio digest at {b_master_path}: "
            f"expected {expected_b_sha256}, got {b_digest}"
        )

    return VerifiedInputs(
        portrait_path=portrait_path,
        portrait_sha256=p_digest,
        portrait_size_bytes=p_size,
        b_master_path=b_master_path,
        b_master_sha256=b_digest,
        b_master_size_bytes=b_size,
    )


def assert_safe_output_dir(out_dir: Path) -> Path:
    """Refuse writing generated media or run traces into tracked source/test directories."""
    resolved = out_dir.resolve()
    repo_root = ROOT.parent.resolve()
    forbidden_roots = (
        (ROOT / "forks").resolve(),
        (ROOT / "tests").resolve(),
        (ROOT / "flashhead").resolve(),
        (ROOT / "eval").resolve(),
        (ROOT / "character").resolve(),
        (repo_root / "docs").resolve(),
    )
    for bad in forbidden_roots:
        if resolved == bad or bad in resolved.parents:
            raise ValueError(
                f"Refusing to write local artifacts inside tracked path {bad}: got {resolved}. "
                f"Use an ignored local directory under {DEFAULT_OUT_ROOT}."
            )
    return resolved


def git_head_sha() -> str | None:
    """Read-only git HEAD commit SHA for provenance, or None if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT.parent,
            check=True,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = proc.stdout.strip()
    return sha if sha else None
