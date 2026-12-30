"""Hard disk, split-hygiene, zero-MP4, disjoint-text, and zero-Nora safety guards."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Iterable, Sequence

MIN_FREE_DISK_GIB: float = 8.0
MAX_TOTAL_CACHE_GIB: float = 3.6
MAX_SEAMLESS_CACHE_GIB: float = 1.0
MAX_DUALTALK_CACHE_GIB: float = 1.5

_FORBIDDEN_SPLIT_TOKENS: tuple[str, ...] = (
    "test.zip",
    "ood.zip",
    "/test/",
    "/ood/",
    "/dev/",
)
_FORBIDDEN_NORA_TOKENS: tuple[str, ...] = (
    "nora",
    "dd7a3eb3b5eaa9d5",
    "performance/ref.npz",
    "performance/reference",
)


class DiskGuardError(RuntimeError):
    """Raised when disk free space drops below threshold or cache exceeds budget."""


class SplitHygieneError(ValueError):
    """Raised when a training/pilot routine attempts to touch sealed test/ood/dev splits."""


class ProvenanceGuardError(ValueError):
    """Raised on forbidden media (.mp4), Nora reuse, or held-out text contamination."""


def free_disk_gib(path: Path | str = ".") -> float:
    """Return available disk space in GiB for the filesystem containing `path`."""
    p = Path(path)
    probe = p if p.exists() else p.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return float(usage.free) / float(1024**3)


def ensure_disk_headroom(
    path: Path | str = ".",
    *,
    min_free_gib: float = MIN_FREE_DISK_GIB,
) -> float:
    """Abort immediately if available disk space is below `min_free_gib`."""
    avail = free_disk_gib(path)
    if avail < min_free_gib:
        raise DiskGuardError(
            f"Hard disk guard triggered at {path}: only {avail:.2f} GiB free "
            f"(minimum required: {min_free_gib:.2f} GiB)."
        )
    return avail


def dir_size_bytes(path: Path | str) -> int:
    """Compute exact recursive disk footprint in bytes of files under `path`."""
    root = Path(path)
    if not root.exists():
        return 0
    if root.is_file():
        return root.stat().st_size
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            fp = Path(dirpath) / name
            try:
                if not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                continue
    return total


def dir_size_gib(path: Path | str) -> float:
    """Return recursive directory size in GiB."""
    return float(dir_size_bytes(path)) / float(1024**3)


def ensure_cache_budget(
    cache_root: Path | str,
    *,
    max_gib: float = MAX_TOTAL_CACHE_GIB,
    min_free_gib: float = MIN_FREE_DISK_GIB,
) -> tuple[float, float]:
    """Enforce both free-disk headroom and maximum cache budget."""
    avail = ensure_disk_headroom(cache_root, min_free_gib=min_free_gib)
    used = dir_size_gib(cache_root)
    if used > max_gib:
        raise DiskGuardError(
            f"Cache budget exceeded at {cache_root}: {used:.3f} GiB > {max_gib:.3f} GiB cap."
        )
    return used, avail


def assert_train_only_split(identifier: str, *, split: str | None = None) -> None:
    """Reject any sealed evaluation split (`test`, `ood`, `dev`, `held_out`) in training."""
    if split is not None and split.strip().lower() != "train":
        raise SplitHygieneError(
            f"Split hygiene violation: expected split='train', got {split!r} ({identifier})."
        )
    low = identifier.strip().lower()
    for tok in _FORBIDDEN_SPLIT_TOKENS:
        if tok in low:
            raise SplitHygieneError(
                f"Split hygiene violation: forbidden sealed token {tok!r} in {identifier!r}."
            )
    if low in {"test", "ood", "dev", "val", "valid", "validation", "held_out"}:
        raise SplitHygieneError(
            f"Split hygiene violation: sealed split {identifier!r} cannot be used for training."
        )


def assert_no_mp4(key_or_url: str) -> None:
    """Enforce zero-.mp4 extraction policy."""
    low = key_or_url.strip().lower()
    if low.endswith(".mp4") or "/video/" in low:
        raise ProvenanceGuardError(
            f"Zero-.mp4 guard violation: refused video resource {key_or_url!r}."
        )


def assert_zero_nora_reuse(path_or_ref: Path | str) -> None:
    """Enforce strict zero-Nora reuse policy across all training/extraction paths."""
    low = str(path_or_ref).strip().lower().replace("\\", "/")
    for tok in _FORBIDDEN_NORA_TOKENS:
        if tok in low:
            raise ProvenanceGuardError(
                f"Zero-Nora guard violation: refused forbidden reference {path_or_ref!r}."
            )


def normalize_text_for_overlap(text: str) -> str:
    """Lowercase alphanumeric canonicalization for strict train/eval disjointness checks."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def assert_disjoint_texts(
    candidates: Sequence[str],
    forbidden: Iterable[str],
    *,
    min_ngram_words: int = 5,
) -> None:
    """Fail if any candidate sentence matches or shares a >=5-word span with forbidden lines."""
    forb_norm = [normalize_text_for_overlap(x) for x in forbidden if x and x.strip()]
    forb_ngrams: set[str] = set()
    for fn in forb_norm:
        words = fn.split()
        if len(words) < min_ngram_words:
            forb_ngrams.add(fn)
        else:
            for i in range(len(words) - min_ngram_words + 1):
                forb_ngrams.add(" ".join(words[i : i + min_ngram_words]))

    for cand in candidates:
        cn = normalize_text_for_overlap(cand)
        if not cn:
            continue
        for fn in forb_norm:
            if cn == fn or (len(cn) >= 16 and (cn in fn or fn in cn)):
                raise ProvenanceGuardError(
                    f"Disjoint-text guard violation: candidate overlaps held-out line ({cand!r})."
                )
        words = cn.split()
        if len(words) >= min_ngram_words:
            for i in range(len(words) - min_ngram_words + 1):
                ng = " ".join(words[i : i + min_ngram_words])
                if ng in forb_ngrams:
                    raise ProvenanceGuardError(
                        f"Disjoint-text guard violation: shared {min_ngram_words}-gram {ng!r} in {cand!r}."
                    )
