"""HTTP-Range streaming extractor for ZiqiaoPeng/DualTalk_Dataset (`train.zip` ONLY).

Strictly enforces:
  - Sealed split hygiene (`test.zip` and `ood.zip` are NEVER opened or read).
  - Zero full-archive download/unpack (reads Central Directory & individual members
    via `fsspec` HTTP Range + `zipfile.ZipFile` straight into memory).
  - Hard pre-flight & incremental disk guard (`>= 8.0 GiB` free, `<= 1.5 GiB` cache).
  - Compact float16 `.npz` feature caching (50 Hz causal audio + 25 Hz 56-D FLAME).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import io
import json
from pathlib import Path
from typing import Any
import zipfile

import fsspec
import numpy as np
import soundfile as sf

from v3.perf_data.audio_features import extract_causal_audio_features
from v3.perf_data.guards import (
    MAX_DUALTALK_CACHE_GIB,
    MIN_FREE_DISK_GIB,
    assert_train_only_split,
    dir_size_bytes,
    ensure_cache_budget,
    ensure_disk_headroom,
)

DUALTALK_REPO_ID: str = "ZiqiaoPeng/DualTalk_Dataset"
DUALTALK_LICENSE: str = "Apache-2.0"
DUALTALK_TRAIN_URL: str = (
    "https://huggingface.co/datasets/ZiqiaoPeng/DualTalk_Dataset/resolve/main/train.zip"
)


def list_train_stems_over_range(
    url: str = DUALTALK_TRAIN_URL,
    *,
    block_size: int = 262_144,
) -> list[str]:
    """Read ONLY the zip Central Directory via HTTP Range and return valid train stems."""
    assert_train_only_split(url, split="train")
    with fsspec.open(url, "rb", block_size=block_size) as f:
        with zipfile.ZipFile(f) as zf:
            names = set(zf.namelist())
    stems: list[str] = []
    for name in sorted(names):
        if not name.endswith(".npz"):
            continue
        stem = name[:-4]
        assert_train_only_split(stem, split="train")
        if f"{stem}.wav" in names and f"{stem}.txt" in names:
            stems.append(stem)
    return stems


def select_diverse_train_stems(
    stems: list[str],
    *,
    max_clips: int = 240,
    max_per_video: int = 2,
    seed: int = 20261230,
) -> list[str]:
    """Deterministically select speaker-diverse training stems (strictly train-only)."""
    rng = np.random.default_rng(seed)
    by_video: dict[str, list[str]] = {}
    for stem in stems:
        base = stem.split("/")[-1]
        vid = base.split("_sub_video_")[0]
        by_video.setdefault(vid, []).append(stem)
    vids = sorted(by_video.keys())
    rng.shuffle(vids)
    selected: list[str] = []
    for vid in vids:
        candidates = sorted(by_video[vid])
        rng.shuffle(candidates)
        for c in candidates[:max_per_video]:
            selected.append(c)
            if len(selected) >= max_clips:
                return selected
    return selected


def _extract_chunk_worker(
    url: str,
    stems: list[str],
    out_dir: Path,
    *,
    save_flac: bool,
    max_cache_gib: float,
    min_free_gib: float,
) -> list[dict[str, Any]]:
    assert_train_only_split(url, split="train")
    results: list[dict[str, Any]] = []
    with fsspec.open(url, "rb", block_size=262_144) as f:
        with zipfile.ZipFile(f) as zf:
            for stem in stems:
                ensure_cache_budget(
                    out_dir,
                    max_gib=max_cache_gib,
                    min_free_gib=min_free_gib,
                )
                clip_id = stem.replace("/", "__")
                npz_path = out_dir / f"{clip_id}.npz"
                flac_path = out_dir / f"{clip_id}.flac"
                if npz_path.exists():
                    with np.load(npz_path) as existing:
                        results.append(
                            {
                                "clip_id": clip_id,
                                "stem": stem,
                                "status": "cached",
                                "n_frames_25hz": int(existing["flame_exp"].shape[0]),
                                "n_frames_50hz": int(existing["audio_feat"].shape[0]),
                                "duration_s": float(existing["duration_s"]),
                                "active_ratio": float(existing["audio_vad"].mean())
                                if existing["audio_vad"].size
                                else 0.0,
                            }
                        )
                    continue

                try:
                    raw_npz = zf.read(f"{stem}.npz")
                    raw_wav = zf.read(f"{stem}.wav")
                    raw_txt = zf.read(f"{stem}.txt").decode("utf-8", errors="replace").strip()

                    with np.load(io.BytesIO(raw_npz), allow_pickle=False) as d:
                        exp = np.asarray(d["exp"], dtype=np.float32)  # (T, 50)
                        pose = np.asarray(d["pose"], dtype=np.float32)  # (T, 6): 3 neck + 3 jaw
                    wav, sr = sf.read(io.BytesIO(raw_wav), dtype="float32")
                    if wav.ndim == 2:
                        wav = wav.mean(axis=1)
                    if not (np.isfinite(exp).all() and np.isfinite(pose).all() and np.isfinite(wav).all()):
                        results.append({"clip_id": clip_id, "stem": stem, "status": "non_finite"})
                        continue
                    if exp.shape[1] != 50 or pose.shape[1] != 6 or exp.shape[0] < 50:
                        results.append({"clip_id": clip_id, "stem": stem, "status": "bad_shape"})
                        continue

                    af = extract_causal_audio_features(wav, int(sr))
                    duration_s = float(len(wav)) / float(sr)
                    # FLAME jaw pitch (pose[:, 3]) + lip-closure-relevant exp channels (56-D total)
                    flame_56 = np.concatenate([exp, pose], axis=1).astype(np.float16)

                    np.savez_compressed(
                        npz_path,
                        audio_feat=af["features"].astype(np.float16),
                        audio_vad=af["vad"].astype(np.bool_),
                        rms_db=af["rms_db"].astype(np.float16),
                        flame_exp=exp.astype(np.float16),
                        flame_pose=pose.astype(np.float16),
                        flame_56=flame_56,
                        text=np.asarray(raw_txt),
                        duration_s=np.asarray(duration_s, dtype=np.float32),
                        sr=np.asarray(int(sr), dtype=np.int32),
                        fps=np.asarray(25, dtype=np.int32),
                    )
                    if save_flac:
                        sf.write(str(flac_path), wav, int(sr), format="FLAC", subtype="PCM_16")

                    results.append(
                        {
                            "clip_id": clip_id,
                            "stem": stem,
                            "status": "ok",
                            "n_frames_25hz": int(exp.shape[0]),
                            "n_frames_50hz": int(af["features"].shape[0]),
                            "duration_s": round(duration_s, 3),
                            "active_ratio": round(float(af["vad"].mean()), 4),
                            "text_len": len(raw_txt),
                        }
                    )
                except Exception as exc:
                    results.append(
                        {
                            "clip_id": clip_id,
                            "stem": stem,
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
    return results


def stream_dualtalk_train_subset(
    out_dir: Path,
    manifest_path: Path,
    *,
    max_clips: int = 200,
    max_per_video: int = 2,
    workers: int = 4,
    save_flac: bool = True,
    max_cache_gib: float = MAX_DUALTALK_CACHE_GIB,
    min_free_gib: float = MIN_FREE_DISK_GIB,
    url: str = DUALTALK_TRAIN_URL,
) -> dict[str, Any]:
    """Stream a diverse train-only DualTalk subset over HTTP Range into float16 `.npz` caches."""
    assert_train_only_split(url, split="train")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_cache_budget(out_dir, max_gib=max_cache_gib, min_free_gib=min_free_gib)

    all_stems = list_train_stems_over_range(url)
    selected = select_diverse_train_stems(
        all_stems, max_clips=max_clips, max_per_video=max_per_video
    )

    chunks = [selected[i::workers] for i in range(workers)]
    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(
                _extract_chunk_worker,
                url,
                chunk,
                out_dir,
                save_flac=save_flac,
                max_cache_gib=max_cache_gib,
                min_free_gib=min_free_gib,
            )
            for chunk in chunks
            if chunk
        ]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    ok_rows = [r for r in all_rows if r.get("status") in {"ok", "cached"}]
    total_dur_s = sum(float(r.get("duration_s", 0.0)) for r in ok_rows)
    cache_bytes = dir_size_bytes(out_dir)
    free_gib = ensure_disk_headroom(out_dir, min_free_gib=min_free_gib)

    summary = {
        "dataset": DUALTALK_REPO_ID,
        "license": DUALTALK_LICENSE,
        "source_url": url,
        "sealed_splits_untouched": ["test.zip", "ood.zip"],
        "streamed_via_http_range_only": True,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_train_stems_available": len(all_stems),
        "requested_clips": len(selected),
        "ok_clips": len(ok_rows),
        "error_clips": len(all_rows) - len(ok_rows),
        "total_duration_min": round(total_dur_s / 60.0, 2),
        "cache_dir": str(out_dir),
        "cache_size_mib": round(cache_bytes / (1024**2), 2),
        "cache_size_gib": round(cache_bytes / (1024**3), 4),
        "free_disk_gib": round(free_gib, 2),
        "save_flac": save_flac,
        "clips": sorted(all_rows, key=lambda r: r["clip_id"]),
    }
    manifest_path.write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("v3/.local/stage1c/dualtalk_train"))
    p.add_argument(
        "--manifest",
        type=Path,
        default=Path("v3/artifacts/stage1c/dualtalk_train_manifest.json"),
    )
    p.add_argument("--max-clips", type=int, default=200)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-flac", action="store_true")
    args = p.parse_args()
    summary = stream_dualtalk_train_subset(
        args.out_dir,
        args.manifest,
        max_clips=args.max_clips,
        workers=args.workers,
        save_flac=not args.no_flac,
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "clips"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
