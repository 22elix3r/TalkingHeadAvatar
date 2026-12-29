"""Provenance, hash, safetensors schema, FLAME basis, and static pickle safety checks."""

from __future__ import annotations

import hashlib
import json
import pickletools
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from . import (
    UIKA_CHECKPOINT_SHA256,
    UIKA_CHECKPOINT_SIZE_BYTES,
    UIKA_DEFAULT_EXPR_DIM,
    UIKA_DEFAULT_SHAPE_DIM,
    UIKA_DEFAULT_UV_MAP_SIZE,
    UIKA_EXPECTED_NUM_JOINTS,
    UIKA_EXPECTED_NUM_LANDMARKS,
    UIKA_EXPECTED_NUM_VERTS,
    UIKA_EXPECTED_VALID_GAUSSIANS,
)


class UIKASafetyError(RuntimeError):
    """Raised when an asset fails hash, schema, basis, or pickle safety validation."""


# Exact embedded FLAME buffer schema expected inside Yuukki/UIKA uika.safetensors.
EXPECTED_FLAME_BUFFER_SPECS: dict[str, tuple[str, tuple[int, ...]]] = {
    "renderer.flame_model.v_template": ("F32", (UIKA_EXPECTED_NUM_VERTS, 3)),
    "renderer.flame_model.shapedirs": (
        "F32",
        (UIKA_EXPECTED_NUM_VERTS, 3, UIKA_DEFAULT_SHAPE_DIM + UIKA_DEFAULT_EXPR_DIM),
    ),
    "renderer.flame_model.posedirs": ("F32", (36, UIKA_EXPECTED_NUM_VERTS * 3)),
    "renderer.flame_model.J_regressor": (
        "F32",
        (UIKA_EXPECTED_NUM_JOINTS, UIKA_EXPECTED_NUM_VERTS),
    ),
    "renderer.flame_model.parents": ("I64", (UIKA_EXPECTED_NUM_JOINTS,)),
    "renderer.flame_model.lbs_weights": (
        "F32",
        (UIKA_EXPECTED_NUM_VERTS, UIKA_EXPECTED_NUM_JOINTS),
    ),
    "renderer.flame_model.neck_kin_chain": ("I64", (2,)),
    "renderer.flame_model.full_lmk_faces_idx": ("I64", (1, UIKA_EXPECTED_NUM_LANDMARKS)),
    "renderer.flame_model.full_lmk_bary_coords": (
        "F32",
        (1, UIKA_EXPECTED_NUM_LANDMARKS, 3),
    ),
    "renderer.flame_model.valid_mask_flatten": (
        "BOOL",
        (UIKA_DEFAULT_UV_MAP_SIZE * UIKA_DEFAULT_UV_MAP_SIZE,),
    ),
    "renderer.flame_model.pix_to_v_idx_flatten": (
        "I64",
        (UIKA_EXPECTED_VALID_GAUSSIANS, 3),
    ),
    "renderer.flame_model.pix_bary_flatten": (
        "F32",
        (UIKA_EXPECTED_VALID_GAUSSIANS, 3),
    ),
    "renderer.flame_model.uv_color_flatten": (
        "F32",
        (UIKA_EXPECTED_VALID_GAUSSIANS, 3),
    ),
    "renderer.flame_model.v_template_pix": (
        "F32",
        (UIKA_EXPECTED_VALID_GAUSSIANS, 3),
    ),
    "renderer.flame_model.lbs_weights_pix": (
        "F32",
        (UIKA_EXPECTED_VALID_GAUSSIANS, UIKA_EXPECTED_NUM_JOINTS),
    ),
    "renderer.flame_model.J_regressor_pix": (
        "F32",
        (UIKA_EXPECTED_NUM_JOINTS, UIKA_EXPECTED_VALID_GAUSSIANS),
    ),
    "renderer.flame_model.posedirs_pix": (
        "F32",
        (36, UIKA_EXPECTED_VALID_GAUSSIANS * 3),
    ),
    "renderer.flame_model.shapedirs_pix": (
        "F32",
        (
            UIKA_EXPECTED_VALID_GAUSSIANS,
            3,
            UIKA_DEFAULT_SHAPE_DIM + UIKA_DEFAULT_EXPR_DIM,
        ),
    ),
}

# Strict allowlist for passive auditing of standard NumPy/FLAME pickle streams.
DEFAULT_ALLOWED_FLAME_PICKLE_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("scipy.sparse.csc", "csc_matrix"),
        ("scipy.sparse._csc", "csc_matrix"),
        ("chumpy.ch", "Ch"),
        ("__builtin__", "set"),
        ("builtins", "set"),
    }
)

_FORBIDDEN_PICKLE_OPCODES: frozenset[str] = frozenset(
    {"INST", "OBJ", "EXT1", "EXT2", "EXT4", "PERSID"}
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file_sha256(
    path: Path,
    expected_sha256: str,
    *,
    expected_size_bytes: int | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Verify file presence, optional exact size, and SHA-256 digest."""
    name = label or str(path)
    if not path.is_file():
        raise UIKASafetyError(f"Missing required file for {name}: {path}")
    actual_size = path.stat().st_size
    if expected_size_bytes is not None and actual_size != expected_size_bytes:
        raise UIKASafetyError(
            f"Size mismatch for {name} ({path}): "
            f"actual={actual_size} != expected={expected_size_bytes}"
        )
    actual_sha = sha256_file(path)
    if actual_sha != expected_sha256:
        raise UIKASafetyError(
            f"SHA-256 mismatch for {name} ({path}): "
            f"actual={actual_sha} != expected={expected_sha256}"
        )
    return {
        "path": str(path),
        "size_bytes": actual_size,
        "sha256": actual_sha,
    }


def read_safetensors_header(path: Path, *, max_header_bytes: int = 8 * 1024 * 1024) -> dict[str, Any]:
    """Read and parse only the JSON header of a .safetensors file without mapping tensor data."""
    if not path.is_file():
        raise UIKASafetyError(f"Safetensors file not found: {path}")
    file_size = path.stat().st_size
    if file_size < 8:
        raise UIKASafetyError(f"Truncated safetensors file ({file_size} bytes): {path}")
    with path.open("rb") as handle:
        header_len = int.from_bytes(handle.read(8), "little")
        if header_len <= 0 or header_len > max_header_bytes or 8 + header_len > file_size:
            raise UIKASafetyError(
                f"Invalid safetensors header length {header_len} for {path} (file_size={file_size})"
            )
        raw = handle.read(header_len)
    try:
        header = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise UIKASafetyError(f"Corrupt safetensors JSON header in {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise UIKASafetyError(f"Safetensors header must be a JSON object in {path}")
    return header


def validate_uika_safetensors_header(header: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the tensor schema of pinned uika.safetensors without silent padding/truncation."""
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    missing: list[str] = []
    mismatched: list[str] = []

    for key, (expected_dtype, expected_shape) in EXPECTED_FLAME_BUFFER_SPECS.items():
        if key not in tensors:
            missing.append(key)
            continue
        info = tensors[key]
        actual_dtype = info.get("dtype")
        actual_shape = tuple(info.get("shape", ()))
        if actual_dtype != expected_dtype or actual_shape != expected_shape:
            mismatched.append(
                f"{key}: got ({actual_dtype}, {actual_shape}), "
                f"expected ({expected_dtype}, {expected_shape})"
            )

    required_prefixes = (
        "encoder.model.",
        "encoder.fusion_head.",
        "encoder.uv_fusion_head.",
        "uv_wrapper.model.",
        "transformer.layers.",
        "gs_decoder.dpt_decoder.",
        "gs_decoder.mlp_net.",
        "gs_decoder.gs_net.",
    )
    prefix_counts = {
        prefix: sum(1 for k in tensors if k.startswith(prefix))
        for prefix in required_prefixes
    }
    empty_prefixes = [p for p, count in prefix_counts.items() if count == 0]

    if missing or mismatched or empty_prefixes:
        parts = []
        if missing:
            parts.append(f"missing FLAME buffers ({len(missing)}): {missing[:5]}")
        if mismatched:
            parts.append(f"schema mismatches ({len(mismatched)}): {mismatched[:5]}")
        if empty_prefixes:
            parts.append(f"missing model prefixes: {empty_prefixes}")
        raise UIKASafetyError("UIKA safetensors schema check failed: " + "; ".join(parts))

    return {
        "total_tensors": len(tensors),
        "flame_buffer_count": len(EXPECTED_FLAME_BUFFER_SPECS),
        "prefix_counts": prefix_counts,
        "embeds_flame2023_buffers": True,
    }


def verify_uika_checkpoint(
    checkpoint_path: Path,
    *,
    expected_sha256: str = UIKA_CHECKPOINT_SHA256,
    expected_size_bytes: int = UIKA_CHECKPOINT_SIZE_BYTES,
) -> dict[str, Any]:
    """Verify pinned uika.safetensors size, SHA-256, and safetensors header schema."""
    file_info = verify_file_sha256(
        checkpoint_path,
        expected_sha256=expected_sha256,
        expected_size_bytes=expected_size_bytes,
        label="uika.safetensors",
    )
    header = read_safetensors_header(checkpoint_path)
    schema = validate_uika_safetensors_header(header)
    return {**file_info, **schema}


@dataclass(frozen=True)
class FlameBasisAuditReport:
    """Validated geometry and numerical properties of the loaded FLAME 2023 basis."""

    num_verts: int
    shape_dim: int
    expr_dim: int
    num_joints: int
    uv_resolution: int
    valid_gaussians: int
    num_landmarks: int
    parents: list[int]
    jaw_weight_verts: int
    jaw_weight_max: float
    lbs_row_sum_max_err: float
    bary_row_sum_max_err: float
    basis_sha256: str


def validate_flame_basis_tensors(
    flame_buffers: Mapping[str, torch.Tensor],
    *,
    faces: torch.Tensor | None = None,
) -> FlameBasisAuditReport:
    """Rigorously validate FLAME 2023 basis values, topology, and jaw-rig presence."""
    required_short_keys = {
        k.removeprefix("renderer.flame_model."): (dtype_name, shape)
        for k, (dtype_name, shape) in EXPECTED_FLAME_BUFFER_SPECS.items()
    }
    dtype_map = {
        "F32": torch.float32,
        "I64": torch.int64,
        "BOOL": torch.bool,
    }

    resolved: dict[str, torch.Tensor] = {}
    for short_key, (dtype_name, expected_shape) in required_short_keys.items():
        if short_key in flame_buffers:
            t = flame_buffers[short_key]
        elif f"renderer.flame_model.{short_key}" in flame_buffers:
            t = flame_buffers[f"renderer.flame_model.{short_key}"]
        else:
            raise UIKASafetyError(f"Missing required FLAME buffer: {short_key}")
        if tuple(t.shape) != expected_shape:
            raise UIKASafetyError(
                f"FLAME buffer {short_key} shape {tuple(t.shape)} != expected {expected_shape}"
            )
        if t.dtype != dtype_map[dtype_name]:
            raise UIKASafetyError(
                f"FLAME buffer {short_key} dtype {t.dtype} != expected {dtype_map[dtype_name]}"
            )
        if t.is_floating_point() and not torch.isfinite(t).all():
            raise UIKASafetyError(f"FLAME buffer {short_key} contains NaN/Inf")
        resolved[short_key] = t.detach().cpu()

    parents = [int(x) for x in resolved["parents"].tolist()]
    if parents != [-1, 0, 1, 1, 1]:
        raise UIKASafetyError(
            f"Unexpected FLAME kinematic tree parents {parents}; expected [-1, 0, 1, 1, 1]"
        )

    valid_mask = resolved["valid_mask_flatten"]
    valid_count = int(valid_mask.sum().item())
    if valid_count != UIKA_EXPECTED_VALID_GAUSSIANS:
        raise UIKASafetyError(
            f"valid_mask_flatten active count {valid_count} != {UIKA_EXPECTED_VALID_GAUSSIANS}"
        )

    lbs_weights = resolved["lbs_weights"]
    if float(lbs_weights.min().item()) < -1e-5:
        raise UIKASafetyError("FLAME lbs_weights contains negative weights")
    lbs_row_err = float((lbs_weights.sum(dim=-1) - 1.0).abs().max().item())
    if lbs_row_err > 1e-3:
        raise UIKASafetyError(f"FLAME lbs_weights row sums deviate from 1.0 by {lbs_row_err}")

    # Verify jaw joint (index 2) is actually rigged and has non-trivial motion basis.
    jaw_weights = lbs_weights[:, 2]
    jaw_weight_verts = int((jaw_weights > 0.1).sum().item())
    jaw_weight_max = float(jaw_weights.max().item())
    if jaw_weight_verts < 100 or jaw_weight_max < 0.5:
        raise UIKASafetyError(
            f"FLAME jaw joint (index 2) appears unrigged: verts>0.1={jaw_weight_verts}, "
            f"max={jaw_weight_max:.4f}"
        )

    pix_v_idx = resolved["pix_to_v_idx_flatten"]
    if int(pix_v_idx.min().item()) < 0 or int(pix_v_idx.max().item()) >= UIKA_EXPECTED_NUM_VERTS:
        raise UIKASafetyError("pix_to_v_idx_flatten contains out-of-range vertex indices")

    pix_bary = resolved["pix_bary_flatten"]
    if float(pix_bary.min().item()) < -1e-4 or float(pix_bary.max().item()) > 1.0 + 1e-4:
        raise UIKASafetyError("pix_bary_flatten contains out-of-range barycentric weights")
    bary_errs = (pix_bary.sum(dim=-1) - 1.0).abs()
    bary_err = float(bary_errs.max().item())
    bary_p99 = float(torch.quantile(bary_errs, 0.99).item())
    # PyTorch3D UV rasterization on a small fraction (<0.1%) of sliver seam triangles can
    # yield barycentric sums down to ~0.967; guard both p99 precision and worst-case bound.
    if bary_p99 > 1e-3 or bary_err > 0.05:
        raise UIKASafetyError(
            f"pix_bary_flatten row sums deviate from 1.0 (p99={bary_p99:.5f}, max={bary_err:.5f})"
        )

    if faces is not None:
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise UIKASafetyError(f"Invalid faces shape: {tuple(faces.shape)}")
        if int(faces.min().item()) < 0 or int(faces.max().item()) >= UIKA_EXPECTED_NUM_VERTS:
            raise UIKASafetyError("Template mesh faces contain out-of-range vertex indices")
        lmk_f_idx = resolved["full_lmk_faces_idx"]
        if int(lmk_f_idx.min().item()) < 0 or int(lmk_f_idx.max().item()) >= faces.shape[0]:
            raise UIKASafetyError("full_lmk_faces_idx exceeds template mesh face count")

    # Compute deterministic digest over core basis buffers.
    h = hashlib.sha256()
    for key in sorted(resolved.keys()):
        arr = np.ascontiguousarray(resolved[key].numpy())
        h.update(key.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())

    return FlameBasisAuditReport(
        num_verts=UIKA_EXPECTED_NUM_VERTS,
        shape_dim=UIKA_DEFAULT_SHAPE_DIM,
        expr_dim=UIKA_DEFAULT_EXPR_DIM,
        num_joints=UIKA_EXPECTED_NUM_JOINTS,
        uv_resolution=UIKA_DEFAULT_UV_MAP_SIZE,
        valid_gaussians=valid_count,
        num_landmarks=UIKA_EXPECTED_NUM_LANDMARKS,
        parents=parents,
        jaw_weight_verts=jaw_weight_verts,
        jaw_weight_max=jaw_weight_max,
        lbs_row_sum_max_err=lbs_row_err,
        bary_row_sum_max_err=bary_err,
        basis_sha256=h.hexdigest(),
    )


def audit_pickle_bytes(
    data: bytes,
    *,
    source_name: str = "<bytes>",
    allowed_globals: frozenset[tuple[str, str]] = DEFAULT_ALLOWED_FLAME_PICKLE_GLOBALS,
) -> list[tuple[str, str]]:
    """Statically audit a pickle byte stream without deserializing or executing any code."""
    stack_strings: list[str | None] = []
    memo: dict[int, str | None] = {}
    seen_globals: list[tuple[str, str]] = []

    try:
        ops = list(pickletools.genops(data))
    except Exception as exc:
        raise UIKASafetyError(f"Malformed pickle stream in {source_name}: {exc}") from exc

    for op, arg, pos in ops:
        name = op.name
        if name in _FORBIDDEN_PICKLE_OPCODES:
            raise UIKASafetyError(
                f"Forbidden pickle opcode {name} at byte {pos} in {source_name}"
            )
        if name == "GLOBAL":
            if not isinstance(arg, str) or " " not in arg:
                raise UIKASafetyError(
                    f"Malformed GLOBAL opcode {arg!r} at byte {pos} in {source_name}"
                )
            mod, attr = arg.split(" ", 1)
            pair = (mod, attr)
            if pair not in allowed_globals:
                raise UIKASafetyError(
                    f"Disallowed pickle global {mod}.{attr} at byte {pos} in {source_name}"
                )
            seen_globals.append(pair)
            stack_strings.append(None)
        elif name == "STACK_GLOBAL":
            if len(stack_strings) < 2 or stack_strings[-2] is None or stack_strings[-1] is None:
                raise UIKASafetyError(
                    f"Unresolvable STACK_GLOBAL at byte {pos} in {source_name}"
                )
            attr = stack_strings.pop()
            mod = stack_strings.pop()
            assert mod is not None and attr is not None
            pair = (mod, attr)
            if pair not in allowed_globals:
                raise UIKASafetyError(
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
        elif name in ("BINGET", "LONG_BINGET", "GET"):
            stack_strings.append(memo.get(int(arg), None))
        elif name in ("PROTO", "FRAME"):
            continue
        else:
            if name in ("POP", "POP_MARK"):
                if stack_strings:
                    stack_strings.pop()
            elif name == "STOP":
                break
            else:
                stack_strings.append(None)

    return seen_globals


def load_obj_faces(obj_path: Path) -> tuple[torch.Tensor, int, int]:
    """Parse triangle vertex face indices from a Wavefront .obj without pytorch3d."""
    if not obj_path.is_file():
        raise UIKASafetyError(f"OBJ mesh file not found: {obj_path}")
    num_verts = 0
    num_uvs = 0
    faces: list[tuple[int, int, int]] = []
    with obj_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("v "):
                num_verts += 1
            elif line.startswith("vt "):
                num_uvs += 1
            elif line.startswith("f "):
                tokens = line.split()[1:]
                if len(tokens) < 3:
                    continue
                v_indices = [int(tok.split("/")[0]) - 1 for tok in tokens]
                for i in range(1, len(v_indices) - 1):
                    faces.append((v_indices[0], v_indices[i], v_indices[i + 1]))
    if not faces or num_verts == 0:
        raise UIKASafetyError(f"OBJ mesh is empty: {obj_path}")
    faces_tensor = torch.tensor(faces, dtype=torch.int64)
    if int(faces_tensor.min().item()) < 0 or int(faces_tensor.max().item()) >= num_verts:
        raise UIKASafetyError(f"OBJ mesh has out-of-range face indices: {obj_path}")
    return faces_tensor, num_verts, num_uvs


def safe_extract_tar(archive_path: Path, destination: Path) -> list[Path]:
    """Extract only regular files from a tar archive, rejecting links and path traversal."""
    destination.mkdir(parents=True, exist_ok=True)
    dest_resolved = destination.resolve()
    extracted: list[Path] = []
    with tarfile.open(archive_path, "r:*") as tar:
        members = tar.getmembers()
        for member in members:
            if member.issym() or member.islnk():
                raise UIKASafetyError(f"Tar link rejected: {member.name}")
            if not (member.isfile() or member.isdir()):
                raise UIKASafetyError(f"Unsupported tar entry rejected: {member.name}")
            target = (destination / member.name).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError as exc:
                raise UIKASafetyError(f"Unsafe tar path traversal: {member.name}") from exc

        for member in members:
            target = (destination / member.name).resolve()
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tar.extractfile(member)
                if src is None:
                    raise UIKASafetyError(f"Failed reading tar member: {member.name}")
                with src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted.append(target)
    return extracted
