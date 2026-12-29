"""Pinned provenance, safe asset/pickle auditing, and preflight checks for FLEX-1."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import pickle
import pickletools
import struct
import subprocess
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import torch

from v3 import REPO_ROOT

# ---------------------------------------------------------------------------
# Pinned upstream provenance (docs/v3/FLEXAVATAR.md)
# ---------------------------------------------------------------------------

FLEX1_BACKEND_NAME: str = "kirschstein_flexavatar_flex1"
FLEX1_MODEL_LABEL: str = "Kirschstein et al. FLEX-1 (CVPR 2026, separate from Peng et al. FlexAvatar++)"
FLEX1_REPO_URL: str = "https://github.com/tobias-kirschstein/flexavatar"
FLEX1_REPO_COMMIT: str = "6e009870cad61150163da30b7ee4fedca316d773"
FLEX1_REPO_LICENSE: str = "CC-BY-NC-4.0"

FLEX1_CHECKPOINT_URL: str = "https://kaldir.vc.cit.tum.de/flexavatar/models/FLEX-1/checkpoints/ckpt-900k.pt"
FLEX1_CHECKPOINT_SIZE_BYTES: int = 729_835_514
FLEX1_CHECKPOINT_SHA256: str = "71355c221a899c854bae20a1747bf11f710cd23a8e2b45371a9f5627c27772d7"

FLEX1_MODEL_CONFIG_URL: str = "https://kaldir.vc.cit.tum.de/flexavatar/models/FLEX-1/model_config.json"
FLEX1_MODEL_CONFIG_SIZE_BYTES: int = 1941

DINOV2_REPO_ID: str = "facebook/dinov2-with-registers-base"
DINOV2_REVISION: str = "a1d738ccfa7ae170945f210395d99dde8adb1805"
DINOV2_LICENSE: str = "Apache-2.0"
DINOV2_EXPECTED_FILES: dict[str, tuple[int, str]] = {
    "config.json": (
        1002,
        "6af60aa760138fc90db0ba37b7701730b140b9bf1742514412d03050e72bf7e0",
    ),
    "preprocessor_config.json": (
        436,
        "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
    ),
    "model.safetensors": (
        346_358_296,
        "7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362",
    ),
}

DEFAULT_FLEX1_LOCAL_ROOT: Path = REPO_ROOT / "v3/.local/flex1"
DEFAULT_FLEX1_REPO_DIR: Path = DEFAULT_FLEX1_LOCAL_ROOT / "src/flexavatar"
DEFAULT_FLEX1_CHECKPOINT_PATH: Path = DEFAULT_FLEX1_LOCAL_ROOT / "models/FLEX-1/checkpoints/ckpt-900k.pt"
DEFAULT_FLEX1_MODEL_CONFIG_PATH: Path = DEFAULT_FLEX1_LOCAL_ROOT / "models/FLEX-1/model_config.json"
DEFAULT_FLEX1_DINOV2_DIR: Path = DEFAULT_FLEX1_LOCAL_ROOT / "models/dinov2-with-registers-base"
DEFAULT_CHARACTER_MANIFEST_PATH: Path = REPO_ROOT / "v3/character/manifest.json"
DEFAULT_OUTPUT_DIR: Path = REPO_ROOT / "v3/artifacts/gaussian/flex1"

# Expected critical fields from pinned FLEX-1 model_config.json
FLEX1_EXPECTED_MODEL_CONFIG: dict[str, Any] = {
    "patch_size": 16,
    "in_channels": 3,
    "n_layers_encoder": 1,
    "n_input_views": 1,
    "use_feature_projection": True,
    "feature_dim": 768,
    "use_plucker": True,
    "use_gsplat": True,
    "head_transformer": {
        "res_head_tokens": 32,
        "head_transformer_type": "UV_TEXTURE",
        "cross_attention_type": "Q2K",
        "use_lam_transformer": True,
        "use_lam_point_embedder": True,
        "d_expression_codes": 135,
        "n_expression_tokens": 4,
        "use_head_tokens": True,
        "n_layers_expression_transformer": 8,
        "use_dataset_ids": True,
        "head_template": "gghead_template",
        "transformer": {
            "n_layers": 4,
            "d_hidden": 768,
            "n_heads": 4,
            "use_causal_attention": True,
        },
    },
    "gaussian_decoder": {
        "n_gaussians_per_token": 1,
        "res_head_tokens": 32,
        "d_hidden": 768,
        "upscale_uv_texture": 4,
        "head_transformer_type": "UV_TEXTURE",
        "use_stylegan_pixelshuffle_upsampler": True,
        "use_norm_before_mlp": False,
        "initialize_with_image": True,
        "n_channels_color": 3,
        "use_head_tokens": True,
        "oversampling_factor": 2,
        "use_lam_gs_decoder": True,
        "sh_degree": 0,
        "head_template": "gghead_template",
    },
}

# Strict allowlist of (module, name) globals permitted inside a PyTorch tensor checkpoint.
_ALLOWED_TORCH_PICKLE_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("collections", "OrderedDict"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch._utils", "_rebuild_parameter"),
        ("torch", "FloatStorage"),
        ("torch", "HalfStorage"),
        ("torch", "BFloat16Storage"),
        ("torch", "DoubleStorage"),
        ("torch", "LongStorage"),
        ("torch", "IntStorage"),
        ("torch", "ShortStorage"),
        ("torch", "CharStorage"),
        ("torch", "ByteStorage"),
        ("torch", "BoolStorage"),
        ("torch", "Size"),
    }
)

# Strict allowlist for bundled Pixel3DMM `.frame` zip archives (numpy arrays + primitives only).
_ALLOWED_FRAME_PICKLE_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("_codecs", "encode"),
    }
)

_FORBIDDEN_PICKLE_OPCODES: frozenset[str] = frozenset(
    {"INST", "OBJ", "EXT1", "EXT2", "EXT4", "PERSID"}
)


class Flex1Error(RuntimeError):
    """Base error for V3 FLEX-1 subsystem."""


class Flex1PreflightError(Flex1Error):
    """Raised when required pinned assets or runtime prerequisites are missing."""


class Flex1UnsafeAssetError(Flex1Error):
    """Fatal security error when a checkpoint, frame archive, or safetensors file fails audit."""


class Flex1ContractError(Flex1Error):
    """Fatal contract violation (control dimension, pose double-application, revision mismatch)."""


def sha256_file(path: Path) -> str:
    """Stream SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_pickle_stream(
    data: bytes,
    *,
    allowed_globals: frozenset[tuple[str, str]],
    source_name: str = "<bytes>",
) -> list[tuple[str, str]]:
    """Statically inspect a pickle byte stream and reject non-allowlisted globals/opcodes."""
    stack_strings: list[str | None] = []
    memo: dict[int, str | None] = {}
    seen_globals: list[tuple[str, str]] = []

    try:
        ops = list(pickletools.genops(data))
    except Exception as exc:
        raise Flex1UnsafeAssetError(f"Invalid pickle stream in {source_name}: {exc}") from exc

    for op, arg, pos in ops:
        name = op.name
        if name in _FORBIDDEN_PICKLE_OPCODES:
            raise Flex1UnsafeAssetError(
                f"Forbidden pickle opcode {name} at byte {pos} in {source_name}"
            )
        if name == "GLOBAL":
            if not isinstance(arg, str) or " " not in arg:
                raise Flex1UnsafeAssetError(
                    f"Malformed GLOBAL opcode {arg!r} at byte {pos} in {source_name}"
                )
            mod, attr = arg.split(" ", 1)
            pair = (mod, attr)
            if pair not in allowed_globals:
                raise Flex1UnsafeAssetError(
                    f"Disallowed pickle global {mod}.{attr} at byte {pos} in {source_name}"
                )
            seen_globals.append(pair)
            stack_strings.append(None)
        elif name == "STACK_GLOBAL":
            if len(stack_strings) < 2 or stack_strings[-2] is None or stack_strings[-1] is None:
                raise Flex1UnsafeAssetError(
                    f"Unresolvable STACK_GLOBAL at byte {pos} in {source_name}"
                )
            attr = stack_strings.pop()
            mod = stack_strings.pop()
            assert mod is not None and attr is not None
            pair = (mod, attr)
            if pair not in allowed_globals:
                raise Flex1UnsafeAssetError(
                    f"Disallowed pickle STACK_GLOBAL {mod}.{attr} at byte {pos} in {source_name}"
                )
            seen_globals.append(pair)
            stack_strings.append(None)
        elif name in (
            "SHORT_BINUNICODE",
            "BINUNICODE",
            "BINUNICODE8",
            "UNICODE",
            "STRING",
            "SHORT_BINSTRING",
            "BINSTRING",
        ):
            stack_strings.append(str(arg))
        elif name == "MEMOIZE":
            memo[len(memo)] = stack_strings[-1] if stack_strings else None
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            memo[int(arg)] = stack_strings[-1] if stack_strings else None
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            stack_strings.append(memo.get(int(arg), None))
        elif name in ("PROTO", "FRAME"):
            continue
        elif name in ("POP", "POP_MARK"):
            if stack_strings:
                stack_strings.pop()
        elif name == "STOP":
            break
        else:
            stack_strings.append(None)

    return seen_globals


def audit_checkpoint_zip_pickle(
    path: Path,
    *,
    expected_sha256: str | None = None,
    expected_size_bytes: int | None = None,
    allowed_globals: frozenset[tuple[str, str]] = _ALLOWED_TORCH_PICKLE_GLOBALS,
) -> dict[str, Any]:
    """Verify size, SHA-256, zip format, and pickle opcodes BEFORE deserializing."""
    if not path.is_file():
        raise Flex1UnsafeAssetError(f"Checkpoint file does not exist: {path}")

    size = path.stat().st_size
    if expected_size_bytes is not None and size != expected_size_bytes:
        raise Flex1UnsafeAssetError(
            f"Size mismatch for {path}: got {size}, expected {expected_size_bytes}"
        )

    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise Flex1UnsafeAssetError(
            f"SHA-256 mismatch for {path}: got {digest}, expected {expected_sha256}"
        )

    if not zipfile.is_zipfile(path):
        raise Flex1UnsafeAssetError(
            f"File {path} is not a PyTorch zip archive; raw legacy pickle files are rejected."
        )

    audited_globals: list[tuple[str, str]] = []
    pkl_entries: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        for entry in zf.namelist():
            if entry.endswith(".pkl"):
                pkl_entries.append(entry)
                stream = zf.read(entry)
                audited_globals.extend(
                    audit_pickle_stream(
                        stream,
                        allowed_globals=allowed_globals,
                        source_name=f"{path.name}:{entry}",
                    )
                )

    if not pkl_entries:
        raise Flex1UnsafeAssetError(f"Zip archive {path} contains no .pkl entry.")

    return {
        "path": str(path),
        "size_bytes": size,
        "sha256": digest,
        "pkl_entries": pkl_entries,
        "unique_globals": sorted({f"{m}.{a}" for m, a in audited_globals}),
    }


def safe_load_flex1_state_dict(
    path: Path,
    *,
    expected_sha256: str | None = FLEX1_CHECKPOINT_SHA256,
    expected_size_bytes: int | None = FLEX1_CHECKPOINT_SIZE_BYTES,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Statically audit a FLEX-1 checkpoint and load strictly with weights_only=True."""
    audit = audit_checkpoint_zip_pickle(
        path,
        expected_sha256=expected_sha256,
        expected_size_bytes=expected_size_bytes,
        allowed_globals=_ALLOWED_TORCH_PICKLE_GLOBALS,
    )
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise Flex1UnsafeAssetError(
            f"torch.load(weights_only=True) rejected {path}: {exc}"
        ) from exc

    if not isinstance(loaded, Mapping):
        raise Flex1UnsafeAssetError(
            f"Expected mapping state_dict in {path}, got {type(loaded).__name__}"
        )

    state_dict: dict[str, torch.Tensor] = {}
    for k, v in loaded.items():
        if not isinstance(k, str) or not isinstance(v, torch.Tensor):
            raise Flex1UnsafeAssetError(
                f"Non-tensor entry {k!r} ({type(v).__name__}) in {path}"
            )
        state_dict[k] = v

    return state_dict, audit


class _RestrictedFrameUnpickler(pickle.Unpickler):
    """Strict Unpickler allowing ONLY numpy array reconstruction for Pixel3DMM .frame archives."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _ALLOWED_FRAME_PICKLE_GLOBALS:
            raise Flex1UnsafeAssetError(
                f"Disallowed pickle class in Pixel3DMM frame: {module}.{name}"
            )
        return super().find_class(module, name)


def safe_load_pixel3dmm_frame(path: Path) -> dict[str, Any]:
    """Statically audit and safely load a Pixel3DMM `.frame` zip archive without weights_only=False."""
    audit = audit_checkpoint_zip_pickle(
        path,
        expected_sha256=None,
        expected_size_bytes=None,
        allowed_globals=_ALLOWED_FRAME_PICKLE_GLOBALS,
    )
    if len(audit["pkl_entries"]) != 1:
        raise Flex1UnsafeAssetError(
            f"Expected exactly 1 .pkl entry in {path}, found {audit['pkl_entries']}"
        )
    with zipfile.ZipFile(path, "r") as zf:
        raw = zf.read(audit["pkl_entries"][0])
    loaded = _RestrictedFrameUnpickler(io.BytesIO(raw)).load()
    if not isinstance(loaded, dict):
        raise Flex1UnsafeAssetError(
            f"Expected dict in Pixel3DMM frame {path}, got {type(loaded).__name__}"
        )
    return loaded


def inspect_safetensors_header(path: Path) -> dict[str, Any]:
    """Read and validate a safetensors header without deserializing tensor payloads."""
    if not path.is_file():
        raise Flex1UnsafeAssetError(f"Safetensors file does not exist: {path}")
    size = path.stat().st_size
    if size < 16:
        raise Flex1UnsafeAssetError(f"Safetensors file too small: {path} ({size} bytes)")
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if header_len == 0 or header_len > min(64 * 1024 * 1024, size - 8):
            raise Flex1UnsafeAssetError(
                f"Invalid safetensors header length {header_len} in {path}"
            )
        header = json.loads(f.read(header_len).decode("utf-8"))
    if not isinstance(header, dict):
        raise Flex1UnsafeAssetError(f"Malformed safetensors header in {path}")
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    data_end = 8 + header_len + max((v["data_offsets"][1] for v in tensors.values()), default=0)
    if data_end > size:
        raise Flex1UnsafeAssetError(
            f"Truncated safetensors payload in {path}: header claims {data_end} > {size}"
        )
    return {
        "path": str(path),
        "size_bytes": size,
        "header_bytes": header_len,
        "tensor_count": len(tensors),
        "dtypes": sorted({v["dtype"] for v in tensors.values()}),
    }


def _check_nested_expected(actual: Mapping[str, Any], expected: Mapping[str, Any], prefix: str = "") -> list[str]:
    issues: list[str] = []
    for k, exp_v in expected.items():
        full_k = f"{prefix}.{k}" if prefix else k
        if k not in actual:
            issues.append(f"Missing model_config field {full_k}")
            continue
        act_v = actual[k]
        if isinstance(exp_v, Mapping):
            if not isinstance(act_v, Mapping):
                issues.append(f"Field {full_k} expected object, got {type(act_v).__name__}")
            else:
                issues.extend(_check_nested_expected(act_v, exp_v, full_k))
        elif act_v != exp_v:
            issues.append(f"Field {full_k} mismatch: got {act_v!r}, expected {exp_v!r}")
    return issues


def validate_flex1_model_config(config_path: Path) -> tuple[dict[str, Any], list[str]]:
    """Load and validate FLEX-1 model_config.json against the pinned architecture contract."""
    if not config_path.is_file():
        return {}, [f"Missing model_config.json at {config_path}"]
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {}, [f"Failed to parse {config_path}: {exc}"]
    issues = _check_nested_expected(cfg, FLEX1_EXPECTED_MODEL_CONFIG)
    return cfg, issues


def verify_flexavatar_source_tree(repo_dir: Path) -> dict[str, Any]:
    """Verify pinned tobias-kirschstein/flexavatar checkout revision and required template assets."""
    issues: list[str] = []
    resolved_commit: str | None = None
    template_sha256: str | None = None
    config_sha256: str | None = None

    if not repo_dir.is_dir():
        return {
            "ok": False,
            "repo_dir": str(repo_dir),
            "expected_commit": FLEX1_REPO_COMMIT,
            "resolved_commit": None,
            "template_sha256": None,
            "config_sha256": None,
            "issues": [f"Pinned flexavatar checkout not found at {repo_dir}"],
        }

    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        resolved_commit = res.stdout.strip()
        if resolved_commit != FLEX1_REPO_COMMIT:
            issues.append(
                f"flexavatar commit mismatch: got {resolved_commit}, expected {FLEX1_REPO_COMMIT}"
            )
    except Exception as exc:
        issues.append(f"Failed to verify git commit in {repo_dir}: {exc}")

    template_path = repo_dir / "assets/gghead_template.obj"
    if not template_path.is_file():
        issues.append(f"Missing template mesh {template_path}")
    else:
        template_sha256 = sha256_file(template_path)

    cfg_path = repo_dir / "models/FLEX-1/model_config.json"
    _, cfg_issues = validate_flex1_model_config(cfg_path)
    issues.extend(cfg_issues)
    if cfg_path.is_file():
        config_sha256 = sha256_file(cfg_path)

    ds_cfg_path = repo_dir / "models/FLEX-1/dataset_config.json"
    if not ds_cfg_path.is_file():
        issues.append(f"Missing dataset_config.json at {ds_cfg_path}")
    else:
        ds_cfg = json.loads(ds_cfg_path.read_text(encoding="utf-8"))
        expr_cfg = ds_cfg.get("expression_code_config", {})
        if not all(
            expr_cfg.get(k) is True
            for k in ("use_eyes", "use_eyelids", "use_jaw", "use_neck", "use_head_pose")
        ):
            issues.append(f"Unexpected expression_code_config in {ds_cfg_path}: {expr_cfg}")
        if ds_cfg.get("dino_name") != "dinov2_vitb14_reg":
            issues.append(f"Unexpected dino_name in {ds_cfg_path}: {ds_cfg.get('dino_name')!r}")

    return {
        "ok": len(issues) == 0,
        "repo_dir": str(repo_dir),
        "expected_commit": FLEX1_REPO_COMMIT,
        "resolved_commit": resolved_commit,
        "template_sha256": template_sha256,
        "config_sha256": config_sha256,
        "issues": issues,
    }


def verify_dinov2_safetensors_dir(model_dir: Path) -> dict[str, Any]:
    """Verify pinned Hugging Face facebook/dinov2-with-registers-base safetensors directory."""
    issues: list[str] = []
    file_hashes: dict[str, str] = {}
    st_header: dict[str, Any] | None = None

    if not model_dir.is_dir():
        return {
            "ok": False,
            "model_dir": str(model_dir),
            "repo_id": DINOV2_REPO_ID,
            "revision": DINOV2_REVISION,
            "file_hashes": {},
            "safetensors_header": None,
            "issues": [f"DINOv2 safetensors directory missing: {model_dir}"],
        }

    for fname, (exp_size, exp_sha) in DINOV2_EXPECTED_FILES.items():
        p = model_dir / fname
        if not p.is_file():
            issues.append(f"Missing DINOv2 file {p}")
            continue
        size = p.stat().st_size
        digest = sha256_file(p)
        file_hashes[fname] = digest
        if size != exp_size:
            issues.append(f"DINOv2 {fname} size mismatch: {size} != {exp_size}")
        if digest != exp_sha:
            issues.append(f"DINOv2 {fname} sha256 mismatch: {digest} != {exp_sha}")

    st_path = model_dir / "model.safetensors"
    if not st_path.is_file():
        issues.append(f"Missing DINOv2 weights {st_path}")
    else:
        try:
            st_header = inspect_safetensors_header(st_path)
            file_hashes["model.safetensors"] = sha256_file(st_path)
        except Flex1UnsafeAssetError as exc:
            issues.append(str(exc))

    return {
        "ok": len(issues) == 0,
        "model_dir": str(model_dir),
        "repo_id": DINOV2_REPO_ID,
        "revision": DINOV2_REVISION,
        "file_hashes": file_hashes,
        "safetensors_header": st_header,
        "issues": issues,
    }


def verify_character_portrait_assets(
    manifest_path: Path,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Verify approved fictional adult still and matte hashes from v3/character/manifest.json."""
    issues: list[str] = []
    if not manifest_path.is_file():
        return {
            "ok": False,
            "manifest_path": str(manifest_path),
            "character_revision": None,
            "source_portrait_sha256": None,
            "subject_matte_sha256": None,
            "issues": [f"Character manifest missing: {manifest_path}"],
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    char_rev = manifest.get("character_revision")
    if manifest.get("vetted_by_human") is not True:
        issues.append("character manifest vetted_by_human is not true")

    pack = manifest.get("character_pack", {})
    local_root = Path(pack.get("local_root", ""))
    if not local_root.is_absolute():
        local_root = repo_root / local_root
    assets = pack.get("assets", {})

    verified_paths: dict[str, str] = {}
    verified_hashes: dict[str, str] = {}
    for key in ("source_portrait", "subject_matte"):
        spec = assets.get(key, {})
        rel = spec.get("path")
        exp_sha = spec.get("sha256")
        if not rel or not exp_sha:
            issues.append(f"Manifest missing path or sha256 for {key}")
            continue
        p = local_root / rel
        if not p.is_file():
            issues.append(f"Missing character asset {key}: {p}")
            continue
        got_sha = sha256_file(p)
        verified_paths[key] = str(p)
        verified_hashes[key] = got_sha
        if got_sha != exp_sha:
            issues.append(f"SHA-256 mismatch for {key} ({p}): {got_sha} != {exp_sha}")

    return {
        "ok": len(issues) == 0,
        "manifest_path": str(manifest_path),
        "character_id": manifest.get("character_id"),
        "character_revision": char_rev,
        "character_status": manifest.get("character_status"),
        "vetted_by_human": manifest.get("vetted_by_human"),
        "source_portrait_path": verified_paths.get("source_portrait"),
        "source_portrait_sha256": verified_hashes.get("source_portrait"),
        "subject_matte_path": verified_paths.get("subject_matte"),
        "subject_matte_sha256": verified_hashes.get("subject_matte"),
        "issues": issues,
    }


def probe_pixel3dmm_and_flame_access() -> dict[str, Any]:
    """Report Pixel3DMM/FLAME availability honestly without opening legacy pickles."""
    has_pixel3dmm = importlib.util.find_spec("pixel3dmm") is not None
    has_pytorch3d = importlib.util.find_spec("pytorch3d") is not None
    has_nvdiffrast = importlib.util.find_spec("nvdiffrast") is not None
    has_gsplat = importlib.util.find_spec("gsplat") is not None
    has_mediapipe = importlib.util.find_spec("mediapipe") is not None

    blockers: list[str] = []
    if not has_pixel3dmm:
        blockers.append(
            "easy-pixel3dmm is not installed; full Pixel3DMM tracking requires MPI FLAME "
            "registration (https://flame.is.tue.mpg.de/) for FLAME2020.zip and FLAME2023.zip, "
            "plus pytorch3d, nvdiffrast, facer, and MICA."
        )
    if not has_pytorch3d:
        blockers.append("pytorch3d is not installed in the active Python environment.")
    if not has_nvdiffrast:
        blockers.append("nvdiffrast is not installed in the active Python environment.")

    return {
        "pixel3dmm_installed": has_pixel3dmm,
        "pytorch3d_installed": has_pytorch3d,
        "nvdiffrast_installed": has_nvdiffrast,
        "gsplat_installed": has_gsplat,
        "mediapipe_installed": has_mediapipe,
        "flame_registration_required_for_pixel3dmm": True,
        "legacy_flame_pickles_used": False,
        "permitted_fallback_available": True,
        "fallback_description": (
            "FLAME-free template-PnP camera alignment against pinned assets/gghead_template.obj "
            "using verified character roi_anchors_512 / MediaPipe 2D landmarks and vetted alpha.png "
            "matte (labeled explicitly as template_pnp_gghead_fallback, not full Pixel3DMM tracking)."
        ),
        "pixel3dmm_blockers": blockers,
    }


@dataclass(frozen=True)
class Flex1PreflightReport:
    """Structured preflight status for the FLEX-1 bounded experiment."""

    ok_for_inference: bool
    ok_for_character_trial: bool
    source_tree: dict[str, Any]
    checkpoint: dict[str, Any]
    dinov2: dict[str, Any]
    character: dict[str, Any]
    dependencies: dict[str, Any]
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_flex1_preflight(
    *,
    repo_dir: Path = DEFAULT_FLEX1_REPO_DIR,
    checkpoint_path: Path = DEFAULT_FLEX1_CHECKPOINT_PATH,
    dinov2_dir: Path = DEFAULT_FLEX1_DINOV2_DIR,
    manifest_path: Path = DEFAULT_CHARACTER_MANIFEST_PATH,
    expected_checkpoint_sha256: str | None = FLEX1_CHECKPOINT_SHA256,
    repo_root: Path = REPO_ROOT,
) -> Flex1PreflightReport:
    """Run all offline provenance, safety, and dependency checks before GPU execution."""
    src = verify_flexavatar_source_tree(repo_dir)
    dino = verify_dinov2_safetensors_dir(dinov2_dir)
    char = verify_character_portrait_assets(manifest_path, repo_root=repo_root)
    deps = probe_pixel3dmm_and_flame_access()

    ckpt_issues: list[str] = []
    ckpt_audit: dict[str, Any] = {
        "ok": False,
        "path": str(checkpoint_path),
        "expected_size_bytes": FLEX1_CHECKPOINT_SIZE_BYTES,
        "expected_sha256": expected_checkpoint_sha256,
    }
    try:
        audit = audit_checkpoint_zip_pickle(
            checkpoint_path,
            expected_sha256=expected_checkpoint_sha256,
            expected_size_bytes=FLEX1_CHECKPOINT_SIZE_BYTES,
        )
        ckpt_audit.update(audit)
        ckpt_audit["ok"] = True
    except Flex1UnsafeAssetError as exc:
        ckpt_issues.append(str(exc))
    ckpt_audit["issues"] = ckpt_issues

    all_issues: list[str] = []
    all_issues.extend(src["issues"])
    all_issues.extend(ckpt_issues)
    all_issues.extend(dino["issues"])
    if not deps["gsplat_installed"]:
        all_issues.append("gsplat is not installed in this Python interpreter (use v3/.local/flex1/.venv).")

    ok_inf = bool(src["ok"] and ckpt_audit["ok"] and dino["ok"] and deps["gsplat_installed"])
    ok_char = bool(ok_inf and char["ok"])
    if not char["ok"]:
        all_issues.extend(char["issues"])

    return Flex1PreflightReport(
        ok_for_inference=ok_inf,
        ok_for_character_trial=ok_char,
        source_tree=src,
        checkpoint=ckpt_audit,
        dinov2=dino,
        character=char,
        dependencies=deps,
        issues=all_issues,
    )
