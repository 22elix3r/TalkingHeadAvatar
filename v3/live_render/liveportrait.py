"""Persistent real R1 LivePortrait + WholeShotCompositor backend for banana01.

Imports of PyTorch, CUDA, OpenCV, and R1 neural modules are strictly deferred until
`LivePortraitBackend.start()` AFTER pure-CPU manifest, hash, and calibration preflight
passes. No offline calibration prepass and no per-frame disk I/O occur at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np

from v3 import REPO_ROOT
from v3.portrait.contracts import (
    ALL_CONTROL_NAMES,
    CalibrationPack,
    ControlState,
    EVIDENCE_VETTED_REAL,
    MOVING_REGION_SIZE,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PoseBounds,
    PreflightError,
    PreflightResult,
    RevisionMismatchError,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
    VIDEO_FPS,
    load_manifest,
    pose_bounds_from_manifest,
    run_preflight,
)

from .contracts import (
    AssetValidationError,
    BackendFrame,
    BackendMetadata,
    LiveRevisionMismatchError,
    RendererLifecycleError,
    is_exact_int,
)

DEFAULT_MANIFEST_PATH = Path("v3/character/manifest.json")
DEFAULT_CALIBRATION_CANDIDATES: tuple[Path, ...] = (
    Path("v3/.local/r1/banana01/calibration.json"),
    Path("v3/artifacts/r1/rotation_final/calibration.json"),
)
DEFAULT_INDUCTOR_CACHE_DIR = Path("v3/.local/r1/inductor_cache")
DEFAULT_DEVICE = "cuda"
DEFAULT_WARMUP_FRAMES = 4
DEFAULT_SURFACE_RING_SIZE = 3

ENV_MANIFEST = "V3_LIVE_RENDER_MANIFEST"
ENV_CALIBRATION = "V3_LIVE_RENDER_CALIBRATION"
ENV_DEVICE = "V3_LIVE_RENDER_DEVICE"
ENV_COMPILE = "V3_LIVE_RENDER_COMPILE"
ENV_FP16 = "V3_LIVE_RENDER_FP16"
ENV_STAMP_DISCLOSURE = "V3_LIVE_RENDER_STAMP_DISCLOSURE"
ENV_WARMUP_FRAMES = "V3_LIVE_RENDER_WARMUP_FRAMES"


def _parse_env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    norm = raw.strip().lower()
    if norm in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Environment variable {name} must be a boolean (0/1/true/false), got {raw!r}")


def _parse_env_int(name: str, default: int, *, minimum: int, maximum: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc
    if val < minimum or (maximum is not None and val > maximum):
        hi = f"..{maximum}" if maximum is not None else "+"
        raise ValueError(f"Environment variable {name} out of range [{minimum}{hi}], got {val}")
    return val


def _validate_device_spec(device: str) -> str:
    if not isinstance(device, str) or not device.strip():
        raise ValueError(f"device must be 'cpu', 'cuda', or 'cuda:<index>', got {device!r}")
    dev = device.strip()
    if dev in {"cpu", "cuda"}:
        return dev
    if dev.startswith("cuda:"):
        idx_str = dev.split(":", 1)[1]
        if idx_str.isascii() and idx_str.isdigit():
            return f"cuda:{int(idx_str)}"
    raise ValueError(
        f"Unsupported device specification {device!r}; expected 'cpu', 'cuda', or 'cuda:<index>'"
    )


def resolve_torch_device(device_spec: str, torch_mod: Any) -> Any:
    """Resolve a validated device specification once at startup into a concrete `torch.device`.

    - `"cpu"` returns `torch.device("cpu")` without touching `torch.cuda`.
    - `"cuda"` resolves once from `torch.cuda.current_device()` after verifying CUDA
      availability and index bounds against `torch.cuda.device_count()`, returning an explicit
      indexed `torch.device(f"cuda:{idx}")` so `torch.cuda.set_device(...)` and per-device CUDA
      calls always receive a concrete index (required in PyTorch 2.10+).
    - `"cuda:<index>"` preserves the explicit device index after validating CUDA availability
      and bounds without querying `torch.cuda.current_device()`.
    """
    req_dev = _validate_device_spec(device_spec)
    if req_dev == "cpu":
        cpu_device = torch_mod.device("cpu")
        if getattr(cpu_device, "type", None) != "cpu":
            raise AssetValidationError(
                f"Expected CPU torch.device for {req_dev!r}, got {cpu_device!r}."
            )
        return cpu_device

    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        raise AssetValidationError(
            f"Requested device {req_dev!r}, but torch.cuda is unavailable. "
            "Verify NVIDIA driver/CUDA access or pass device='cpu' explicitly."
        )
    try:
        cuda_available = bool(cuda.is_available())
    except Exception as exc:
        raise AssetValidationError(
            f"Failed to query torch.cuda.is_available() for {req_dev!r}: {exc}"
        ) from exc
    if not cuda_available:
        raise AssetValidationError(
            f"Requested device {req_dev!r}, but torch.cuda.is_available() is False. "
            "Verify NVIDIA driver/CUDA access or pass device='cpu' explicitly."
        )

    try:
        raw_count = cuda.device_count()
    except Exception as exc:
        raise AssetValidationError(
            f"Failed to query visible CUDA device count for {req_dev!r}: {exc}"
        ) from exc
    if not is_exact_int(raw_count) or raw_count <= 0:
        raise AssetValidationError(
            f"Requested device {req_dev!r}, but torch.cuda.device_count() reported "
            f"{raw_count!r} visible CUDA device(s)."
        )
    dev_count = int(raw_count)

    if req_dev == "cuda":
        try:
            raw_idx = cuda.current_device()
        except Exception as exc:
            raise AssetValidationError(
                f"Failed to resolve current visible CUDA device for {req_dev!r}: {exc}. "
                f"Pass an explicit indexed device such as {ENV_DEVICE}=cuda:0."
            ) from exc
        if not is_exact_int(raw_idx):
            raise AssetValidationError(
                f"torch.cuda.current_device() returned non-integer device index {raw_idx!r}."
            )
        dev_idx = int(raw_idx)
        if dev_idx < 0 or dev_idx >= dev_count:
            raise AssetValidationError(
                f"Current CUDA device index {dev_idx} is out of range for {dev_count} "
                f"visible CUDA device(s) (expected 0..{dev_count - 1})."
            )
    else:
        dev_idx = int(req_dev.split(":", 1)[1])
        if dev_idx < 0 or dev_idx >= dev_count:
            raise AssetValidationError(
                f"Requested CUDA device index {dev_idx}, but only {dev_count} "
                f"visible CUDA device(s) available (valid indices: 0..{dev_count - 1})."
            )

    concrete_device = torch_mod.device(f"cuda:{dev_idx}")
    concrete_idx = getattr(concrete_device, "index", None)
    if (
        getattr(concrete_device, "type", None) != "cuda"
        or not is_exact_int(concrete_idx)
        or int(concrete_idx) != dev_idx
    ):
        raise AssetValidationError(
            f"Resolved CUDA device {concrete_device!r} did not preserve concrete index {dev_idx}."
        )
    return concrete_device


def _resolve_path(path: Path, repo_root: Path) -> Path:
    return path if path.is_absolute() else (repo_root / path)


@dataclass(frozen=True)
class LivePortraitConfig:
    """Explicit configuration for the persistent R1 LivePortrait banana01 backend."""

    repo_root: Path = REPO_ROOT
    manifest_path: Path = DEFAULT_MANIFEST_PATH
    calibration_path: Path | None = None
    device: str = DEFAULT_DEVICE
    use_fp16: bool = True
    compile_models: bool = True
    use_stitching: bool = True
    surface_ring_size: int = DEFAULT_SURFACE_RING_SIZE
    warmup_frames: int = DEFAULT_WARMUP_FRAMES
    stamp_disclosure: bool = True
    inductor_cache_dir: Path | None = DEFAULT_INDUCTOR_CACHE_DIR

    def __post_init__(self) -> None:
        object.__setattr__(self, "repo_root", Path(self.repo_root).resolve())
        object.__setattr__(self, "manifest_path", Path(self.manifest_path))
        if self.calibration_path is not None:
            object.__setattr__(self, "calibration_path", Path(self.calibration_path))
        if self.inductor_cache_dir is not None:
            object.__setattr__(self, "inductor_cache_dir", Path(self.inductor_cache_dir))
        object.__setattr__(self, "device", _validate_device_spec(self.device))
        if not is_exact_int(self.surface_ring_size) or self.surface_ring_size < 3:
            raise ValueError(
                f"surface_ring_size must be an integer >= 3 (V3 §3.1), got {self.surface_ring_size!r}"
            )
        if not is_exact_int(self.warmup_frames) or self.warmup_frames < 0:
            raise ValueError(f"warmup_frames must be a non-negative integer, got {self.warmup_frames!r}")

    @classmethod
    def from_env(
        cls,
        *,
        repo_root: Path | None = None,
        manifest_path: Path | str | None = None,
        calibration_path: Path | str | None = None,
        device: str | None = None,
        use_fp16: bool | None = None,
        compile_models: bool | None = None,
        use_stitching: bool = True,
        surface_ring_size: int = DEFAULT_SURFACE_RING_SIZE,
        warmup_frames: int | None = None,
        stamp_disclosure: bool | None = None,
        inductor_cache_dir: Path | str | None = DEFAULT_INDUCTOR_CACHE_DIR,
    ) -> LivePortraitConfig:
        """Build real defaults, applying explicit arguments over `V3_LIVE_RENDER_*` env vars."""
        env_manifest = os.environ.get(ENV_MANIFEST)
        env_cal = os.environ.get(ENV_CALIBRATION)
        env_dev = os.environ.get(ENV_DEVICE)

        resolved_manifest = (
            Path(manifest_path)
            if manifest_path is not None
            else (Path(env_manifest) if env_manifest else DEFAULT_MANIFEST_PATH)
        )
        resolved_cal: Path | None
        if calibration_path is not None:
            resolved_cal = Path(calibration_path)
        elif env_cal:
            resolved_cal = Path(env_cal)
        else:
            resolved_cal = None

        resolved_device = device if device is not None else (env_dev if env_dev else DEFAULT_DEVICE)
        resolved_fp16 = use_fp16 if use_fp16 is not None else _parse_env_bool(ENV_FP16, True)
        resolved_compile = compile_models if compile_models is not None else _parse_env_bool(ENV_COMPILE, True)
        resolved_disclosure = (
            stamp_disclosure
            if stamp_disclosure is not None
            else _parse_env_bool(ENV_STAMP_DISCLOSURE, True)
        )
        resolved_warmup = (
            warmup_frames
            if warmup_frames is not None
            else _parse_env_int(ENV_WARMUP_FRAMES, DEFAULT_WARMUP_FRAMES, minimum=0)
        )

        return cls(
            repo_root=Path(repo_root) if repo_root is not None else REPO_ROOT,
            manifest_path=resolved_manifest,
            calibration_path=resolved_cal,
            device=resolved_device,
            use_fp16=resolved_fp16,
            compile_models=resolved_compile,
            use_stitching=use_stitching,
            surface_ring_size=surface_ring_size,
            warmup_frames=resolved_warmup,
            stamp_disclosure=resolved_disclosure,
            inductor_cache_dir=Path(inductor_cache_dir) if inductor_cache_dir is not None else None,
        )


@dataclass(frozen=True)
class ValidatedLivePortraitAssets:
    """Verified manifest, preflight result, calibration pack, and resolved immutable paths."""

    manifest_path: Path
    calibration_path: Path
    manifest: dict[str, Any]
    preflight: PreflightResult
    calibration: CalibrationPack
    pose_bounds: PoseBounds
    disclosure_label: str


def resolve_calibration_path(
    *,
    manifest: Mapping[str, Any],
    repo_root: Path,
    explicit_path: Path | None = None,
) -> Path:
    """Resolve the verified calibration JSON path without ever running an offline prepass.

    When `explicit_path` is provided, only that exact file is accepted.
    Otherwise, checks the manifest's `character_pack.assets.calibration_pack.path` first
    (if declared) followed by `v3/artifacts/r1/rotation_final/calibration.json`, selecting
    the first existing file for strict revision validation.
    """
    if explicit_path is not None:
        resolved = _resolve_path(explicit_path, repo_root)
        if not resolved.is_file():
            raise AssetValidationError(
                f"Calibration file not found at explicit path {resolved}. "
                "Live rendering does not run an offline calibration prepass; generate it via "
                "`flock v3/.gpu.lock python3 -m v3.portrait.calibrate "
                "--manifest v3/character/manifest.json --out v3/.local/r1/banana01/calibration.json`."
            )
        return resolved

    candidates: list[Path] = []
    cal_entry = manifest.get("character_pack", {}).get("assets", {}).get("calibration_pack", {})
    manifest_cal_rel = cal_entry.get("path") if isinstance(cal_entry, Mapping) else None
    if isinstance(manifest_cal_rel, str) and manifest_cal_rel.strip():
        candidates.append(_resolve_path(Path(manifest_cal_rel), repo_root))
    for default_cand in DEFAULT_CALIBRATION_CANDIDATES:
        resolved = _resolve_path(default_cand, repo_root)
        if resolved not in candidates:
            candidates.append(resolved)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = ", ".join(str(p) for p in candidates)
    raise AssetValidationError(
        "No verified calibration pack found. Live rendering does not run an offline calibration "
        f"prepass. Searched: [{searched}]. Run "
        "`flock v3/.gpu.lock python3 -m v3.portrait.calibrate "
        "--manifest v3/character/manifest.json --out v3/.local/r1/banana01/calibration.json`."
    )


def _validate_shot_contract(manifest: Mapping[str, Any]) -> None:
    shot = manifest.get("shot_contract")
    if not isinstance(shot, Mapping):
        raise AssetValidationError("Manifest missing 'shot_contract' section.")
    checks = (
        ("output_width", OUTPUT_WIDTH),
        ("output_height", OUTPUT_HEIGHT),
        ("fps", VIDEO_FPS),
        ("master_audio_sample_rate_hz", SAMPLE_RATE_HZ),
        ("samples_per_video_frame", SAMPLES_PER_FRAME),
        ("moving_region_width", MOVING_REGION_SIZE),
        ("moving_region_height", MOVING_REGION_SIZE),
    )
    for key, expected in checks:
        if shot.get(key) != expected:
            raise AssetValidationError(
                f"Manifest shot_contract.{key}={shot.get(key)!r} != required {expected!r}"
            )


def _validate_calibration_pack(
    calibration: CalibrationPack,
    *,
    manifest: Mapping[str, Any],
    pose_bounds: PoseBounds,
    cal_path: Path,
) -> None:
    char_rev = str(manifest["character_revision"])
    cal_entry = manifest.get("character_pack", {}).get("assets", {}).get("calibration_pack", {})
    pinned_basis = (
        cal_entry.get("basis_revision")
        if isinstance(cal_entry, Mapping) and cal_entry.get("basis_revision")
        else None
    )
    try:
        calibration.verify_revision(
            expected_character_revision=char_rev,
            expected_basis_revision=pinned_basis,
        )
    except RevisionMismatchError as exc:
        raise LiveRevisionMismatchError(
            f"Calibration {cal_path} failed revision verification: {exc}"
        ) from exc

    if calibration.evidence_class != EVIDENCE_VETTED_REAL:
        raise AssetValidationError(
            f"Calibration {cal_path} has evidence_class={calibration.evidence_class!r}; "
            f"live rendering requires {EVIDENCE_VETTED_REAL!r} (refusing synthetic/candidate calibration)."
        )
    if calibration.latent_dim != 63:
        raise LiveRevisionMismatchError(
            f"Calibration {cal_path} latent_dim={calibration.latent_dim} != required 63"
        )
    if tuple(calibration.control_names) != ALL_CONTROL_NAMES:
        raise LiveRevisionMismatchError(
            f"Calibration {cal_path} control_names={calibration.control_names!r} != "
            f"canonical {list(ALL_CONTROL_NAMES)!r}"
        )

    try:
        basis = calibration.basis_matrix()
    except RevisionMismatchError as exc:
        raise LiveRevisionMismatchError(str(exc)) from exc
    except (TypeError, ValueError) as exc:
        raise AssetValidationError(f"Calibration {cal_path} has malformed control_basis: {exc}") from exc
    if not np.isfinite(basis).all():
        raise AssetValidationError(f"Calibration {cal_path} contains non-finite basis weights.")

    for cname in ALL_CONTROL_NAMES:
        if cname not in calibration.control_bounds:
            raise AssetValidationError(f"Calibration {cal_path} missing control_bounds for {cname!r}")
        pair = calibration.control_bounds[cname]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise AssetValidationError(
                f"Calibration {cal_path} control_bounds[{cname!r}] must be [min, max], got {pair!r}"
            )
        try:
            lo, hi = float(pair[0]), float(pair[1])
        except (TypeError, ValueError) as exc:
            raise AssetValidationError(
                f"Calibration {cal_path} non-numeric control_bounds[{cname!r}]={pair!r}"
            ) from exc
        if not (np.isfinite(lo) and np.isfinite(hi) and lo <= hi):
            raise AssetValidationError(
                f"Calibration {cal_path} invalid control_bounds[{cname!r}]={pair!r}"
            )

    try:
        cal_pb = calibration.pose_bounds()
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise AssetValidationError(f"Calibration {cal_path} has malformed pose_bounds_deg: {exc}") from exc
    for axis, got_pair, exp_pair in (
        ("yaw", (cal_pb.yaw_min, cal_pb.yaw_max), (pose_bounds.yaw_min, pose_bounds.yaw_max)),
        ("pitch", (cal_pb.pitch_min, cal_pb.pitch_max), (pose_bounds.pitch_min, pose_bounds.pitch_max)),
        ("roll", (cal_pb.roll_min, cal_pb.roll_max), (pose_bounds.roll_min, pose_bounds.roll_max)),
    ):
        if abs(got_pair[0] - exp_pair[0]) > 1e-4 or abs(got_pair[1] - exp_pair[1]) > 1e-4:
            raise LiveRevisionMismatchError(
                f"Calibration {cal_path} pose_bounds.{axis}={got_pair} disagrees with manifest {exp_pair}"
            )


def validate_liveportrait_assets(config: LivePortraitConfig) -> ValidatedLivePortraitAssets:
    """Strictly validate manifest, weight/portrait SHA-256 hashes, and calibration on pure CPU.

    Never imports PyTorch or touches the GPU.
    """
    manifest_path = _resolve_path(config.manifest_path, config.repo_root)
    try:
        manifest = load_manifest(manifest_path)
    except (PreflightError, json.JSONDecodeError, OSError) as exc:
        raise AssetValidationError(f"Failed to load character manifest {manifest_path}: {exc}") from exc

    _validate_shot_contract(manifest)

    pf = run_preflight(manifest, config.repo_root, verify_weight_hashes=True)
    if not pf.ok_for_qualifying_run:
        raise AssetValidationError(pf.format_failure())

    try:
        pose_bounds = pose_bounds_from_manifest(manifest)
    except (KeyError, TypeError, ValueError) as exc:
        raise AssetValidationError(f"Invalid shot_contract.pose_bounds_deg in {manifest_path}: {exc}") from exc

    cal_path = resolve_calibration_path(
        manifest=manifest,
        repo_root=config.repo_root,
        explicit_path=config.calibration_path,
    )
    try:
        calibration = CalibrationPack.load(cal_path)
    except (OSError, json.JSONDecodeError, TypeError, KeyError, ValueError) as exc:
        raise AssetValidationError(f"Failed to load calibration pack {cal_path}: {exc}") from exc

    _validate_calibration_pack(
        calibration,
        manifest=manifest,
        pose_bounds=pose_bounds,
        cal_path=cal_path,
    )

    disclosure = manifest.get("disclosure", {})
    disclosure_label = (
        str(disclosure.get("label"))
        if isinstance(disclosure, Mapping) and disclosure.get("label")
        else "AI Character (Local Research Demo)"
    )

    return ValidatedLivePortraitAssets(
        manifest_path=manifest_path,
        calibration_path=cal_path,
        manifest=manifest,
        preflight=pf,
        calibration=calibration,
        pose_bounds=pose_bounds,
        disclosure_label=disclosure_label,
    )


class LivePortraitBackend:
    """Persistent real R1 LivePortrait + WholeShotCompositor backend for banana01.

    Lifecycle:
      - `start()`: validates manifest/weights/portrait/calibration hashes, resolves the
        configured device once into a concrete `torch.device` (unindexed `"cuda"` resolves
        from `torch.cuda.current_device()` to `cuda:<index>`; explicit `"cuda:<index>"` and
        `"cpu"` are preserved), loads weights and static 720p character assets ONCE, caches
        canonical LivePortrait appearance features F(s) and keypoints M(s) ONCE, initializes
        WholeShotCompositor (CUDA when on CUDA) with the whole-head rotation_final blend,
        runs static-shape warmup frames, and resets compositor torso dynamics to neutral
        before returning.
      - `render_frame()`: binds the concrete startup CUDA device (when on CUDA), renders one
        512² face region on the rotating 3-surface GPU ring, composites the full 1280×720
        room/torso/breathing shot in linear light with zero per-frame disk I/O, and preserves
        continuous lagged shoulder dynamics across epoch-local `pts` resets.
      - `close()`: binds and synchronizes the concrete startup CUDA device (when active),
        releases tensors/models/caches, and calls `torch.cuda.empty_cache()` idempotently.
    """

    def __init__(self, config: LivePortraitConfig | None = None) -> None:
        self.config = config if config is not None else LivePortraitConfig.from_env()
        self._started = False
        self._closed = False
        self._torch: Any = None
        self._device: Any = None
        self._assets: ValidatedLivePortraitAssets | None = None
        self._source_pack: Any = None
        self._lp_renderer: Any = None
        self._compositor: Any = None
        self._metadata: BackendMetadata | None = None
        self._load_elapsed_ms: float = 0.0
        self._warmup_elapsed_ms: float = 0.0

    def start(self) -> BackendMetadata:
        if self._closed:
            raise RendererLifecycleError("LivePortraitBackend is closed and cannot be restarted.")
        if self._started and self._metadata is not None:
            return self._metadata

        # 1. Pure-CPU asset/hash/calibration validation BEFORE importing torch or touching GPU.
        assets = validate_liveportrait_assets(self.config)

        # 2. Lazy import of GPU/CV runtime dependencies.
        try:
            import torch
        except Exception as exc:
            raise AssetValidationError(
                "PyTorch is required for the real R1 LivePortrait backend. "
                "Run inside the R1 Python environment (e.g., system python3 with CUDA PyTorch)."
            ) from exc

        try:
            from v3.portrait.compose import WholeShotCompositor
            from v3.portrait.liveportrait_model import load_liveportrait_human_bundle
            from v3.portrait.render import LivePortraitRenderer, load_vetted_character_pack
        except Exception as exc:
            raise AssetValidationError(
                f"Failed to import R1 LivePortrait/compositor runtime dependencies: {exc}"
            ) from exc

        torch_device = resolve_torch_device(self.config.device, torch)

        if torch_device.type == "cuda":
            torch.cuda.set_device(torch_device)
            if self.config.compile_models and self.config.inductor_cache_dir is not None:
                cache_dir = _resolve_path(self.config.inductor_cache_dir, self.config.repo_root)
                os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache_dir.resolve()))
            torch.cuda.reset_peak_memory_stats(torch_device)

        t_load0 = time.perf_counter()
        src_pack: Any = None
        bundle: Any = None
        lp_renderer: Any = None
        compositor: Any = None
        cache: Any = None
        try:
            src_pack = load_vetted_character_pack(assets.manifest, self.config.repo_root)
            bundle = load_liveportrait_human_bundle(
                assets.manifest,
                self.config.repo_root,
                device=torch_device,
            )
            lp_renderer = LivePortraitRenderer(
                bundle,
                pose_bounds=assets.pose_bounds,
                use_fp16=(self.config.use_fp16 and torch_device.type == "cuda"),
                compile_models=(self.config.compile_models and torch_device.type == "cuda"),
                surface_ring_size=self.config.surface_ring_size,
                evidence_class=src_pack.evidence_class,
            )
            cache = lp_renderer.prepare_source(src_pack.source_crop_512, src_pack.character_revision)
            compositor = WholeShotCompositor(
                src_pack,
                fps=VIDEO_FPS,
                oral_atlas=None,
                enable_oral_interior=False,
                disclosure_label=assets.disclosure_label,
                device=torch_device,
            )
            load_elapsed_ms = (time.perf_counter() - t_load0) * 1000.0

            # Warm static CUDA shapes / inductor graphs once before accepting live ticks.
            t_warm0 = time.perf_counter()
            compositor.reset_dynamics()
            neutral_state = ControlState(
                character_revision=src_pack.character_revision,
                basis_revision=assets.calibration.basis_revision,
                epoch=0,
                turn=0,
                frame_id=0,
                label="warmup",
            )
            for _ in range(self.config.warmup_frames):
                reg_w = lp_renderer.render_state(
                    neutral_state,
                    assets.calibration,
                    use_stitching=self.config.use_stitching,
                    return_cpu_rgb=not compositor.use_cuda,
                )
                compositor.compose(
                    reg_w.rgb_512,
                    neutral_state,
                    stamp_disclosure=self.config.stamp_disclosure,
                    evidence_class=lp_renderer.evidence_class,
                    face_gpu_512=reg_w.rgb_512_gpu,
                )
            compositor.reset_dynamics()
            if torch_device.type == "cuda":
                torch.cuda.synchronize(torch_device)
            warmup_elapsed_ms = (time.perf_counter() - t_warm0) * 1000.0
        except Exception:
            # Release local refs first, then synchronize and empty cache on the concrete CUDA device.
            lp_renderer = None
            compositor = None
            bundle = None
            cache = None
            src_pack = None
            if torch_device.type == "cuda":
                try:
                    torch.cuda.set_device(torch_device)
                    torch.cuda.synchronize(torch_device)
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            raise

        metadata = BackendMetadata(
            backend_name="r1_liveportrait_whole_shot",
            character_id=src_pack.character_id,
            character_revision=src_pack.character_revision,
            basis_revision=assets.calibration.basis_revision,
            evidence_class=lp_renderer.evidence_class,
            synthetic_or_measured="measured",
            device=str(torch_device),
            output_width=OUTPUT_WIDTH,
            output_height=OUTPUT_HEIGHT,
            moving_region_size=MOVING_REGION_SIZE,
            supported_controls=frozenset(assets.calibration.control_names),
            compiled_active=bool(lp_renderer.compiled_active),
            compositor_cuda=bool(compositor.use_cuda),
            extract_feature_calls=int(cache.extract_feature_calls),
            manifest_path=str(assets.manifest_path),
            calibration_path=str(assets.calibration_path),
            details={
                "requested_device": self.config.device,
                "resolved_device": str(torch_device),
                "use_fp16": bool(lp_renderer.use_fp16),
                "use_stitching": bool(self.config.use_stitching),
                "surface_ring_size": int(self.config.surface_ring_size),
                "warmup_frames": int(self.config.warmup_frames),
                "stamp_disclosure": bool(self.config.stamp_disclosure),
                "load_elapsed_ms": round(load_elapsed_ms, 3),
                "warmup_elapsed_ms": round(warmup_elapsed_ms, 3),
                "extract_source_ms": round(cache.extract_ns / 1e6, 3),
            },
        )

        self._torch = torch
        self._device = torch_device
        self._assets = assets
        self._source_pack = src_pack
        self._lp_renderer = lp_renderer
        self._compositor = compositor
        self._metadata = metadata
        self._load_elapsed_ms = load_elapsed_ms
        self._warmup_elapsed_ms = warmup_elapsed_ms
        self._started = True
        return metadata

    def render_frame(self, *, state: ControlState, pts: int, epoch: int) -> BackendFrame:
        if not self._started or self._closed:
            raise RendererLifecycleError(
                "LivePortraitBackend must be started and open before render_frame()."
            )
        assert self._lp_renderer is not None
        assert self._compositor is not None
        assert self._assets is not None
        assert self._device is not None
        assert self._torch is not None

        if self._device.type == "cuda":
            self._torch.cuda.set_device(self._device)

        t_total0 = time.perf_counter_ns()
        reg = self._lp_renderer.render_state(
            state,
            self._assets.calibration,
            use_stitching=self.config.use_stitching,
            return_cpu_rgb=not self._compositor.use_cuda,
        )
        frame_rgb, diag = self._compositor.compose(
            reg.rgb_512,
            state,
            stamp_disclosure=self.config.stamp_disclosure,
            evidence_class=self._lp_renderer.evidence_class,
            face_gpu_512=reg.rgb_512_gpu,
        )
        render_total_ns = time.perf_counter_ns() - t_total0

        return BackendFrame(
            rgb_frame=frame_rgb,
            render_model_ns=int(reg.render_ns),
            compose_ns=int(diag.compose_ns),
            render_total_ns=int(render_total_ns),
            applied_pose_deg=reg.applied_pose_deg,
            surface_idx=int(reg.surface_idx),
            seam_l1_linear=float(diag.boundary_seam_l1_linear),
            background_restoration_l1_u8=float(diag.background_restoration_l1_u8),
        )

    def memory_stats_mib(self) -> dict[str, float]:
        if self._lp_renderer is not None:
            return dict(self._lp_renderer.memory_stats_mib())
        return {
            "allocated_mib": 0.0,
            "max_allocated_mib": 0.0,
            "reserved_mib": 0.0,
            "max_reserved_mib": 0.0,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._started = False
        torch_mod = self._torch
        device = self._device
        self._lp_renderer = None
        self._compositor = None
        self._source_pack = None
        self._assets = None
        self._torch = None
        self._device = None
        if torch_mod is not None and device is not None and device.type == "cuda":
            try:
                torch_mod.cuda.set_device(device)
                torch_mod.cuda.synchronize(device)
                torch_mod.cuda.empty_cache()
            except Exception:
                pass


__all__ = [
    "DEFAULT_CALIBRATION_CANDIDATES",
    "DEFAULT_DEVICE",
    "DEFAULT_INDUCTOR_CACHE_DIR",
    "DEFAULT_MANIFEST_PATH",
    "DEFAULT_SURFACE_RING_SIZE",
    "DEFAULT_WARMUP_FRAMES",
    "ENV_CALIBRATION",
    "ENV_COMPILE",
    "ENV_DEVICE",
    "ENV_FP16",
    "ENV_MANIFEST",
    "ENV_STAMP_DISCLOSURE",
    "ENV_WARMUP_FRAMES",
    "LivePortraitBackend",
    "LivePortraitConfig",
    "ValidatedLivePortraitAssets",
    "resolve_calibration_path",
    "resolve_torch_device",
    "validate_liveportrait_assets",
]
