"""Offline CPU tests for UIKA provenance, safetensors schema, FLAME basis, and pickle safety."""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

from v3.uika import (
    UIKA_DEFAULT_EXPR_DIM,
    UIKA_DEFAULT_SHAPE_DIM,
    UIKA_DEFAULT_UV_MAP_SIZE,
    UIKA_EXPECTED_NUM_JOINTS,
    UIKA_EXPECTED_NUM_LANDMARKS,
    UIKA_EXPECTED_NUM_VERTS,
    UIKA_EXPECTED_VALID_GAUSSIANS,
)
from v3.uika.character import preprocess_crop_and_matte_for_uika
from v3.uika.safety import (
    EXPECTED_FLAME_BUFFER_SPECS,
    UIKASafetyError,
    audit_pickle_bytes,
    load_obj_faces,
    read_safetensors_header,
    safe_extract_tar,
    validate_flame_basis_tensors,
    validate_uika_safetensors_header,
    verify_file_sha256,
)


def _make_valid_flame_buffers() -> dict[str, torch.Tensor]:
    n_v = UIKA_EXPECTED_NUM_VERTS
    n_j = UIKA_EXPECTED_NUM_JOINTS
    n_g = UIKA_EXPECTED_VALID_GAUSSIANS
    uv_n = UIKA_DEFAULT_UV_MAP_SIZE * UIKA_DEFAULT_UV_MAP_SIZE

    valid_mask = torch.zeros(uv_n, dtype=torch.bool)
    valid_mask[:n_g] = True

    lbs = torch.zeros((n_v, n_j), dtype=torch.float32)
    lbs[:, 1] = 1.0
    lbs[:300, 1] = 0.2
    lbs[:300, 2] = 0.8  # rigged jaw joint

    lbs_pix = torch.zeros((n_g, n_j), dtype=torch.float32)
    lbs_pix[:, 1] = 1.0
    lbs_pix[:1000, 1] = 0.2
    lbs_pix[:1000, 2] = 0.8

    pix_bary = torch.full((n_g, 3), 1.0 / 3.0, dtype=torch.float32)
    lmk_bary = torch.full((1, UIKA_EXPECTED_NUM_LANDMARKS, 3), 1.0 / 3.0, dtype=torch.float32)

    return {
        "v_template": torch.zeros((n_v, 3), dtype=torch.float32),
        "shapedirs": torch.zeros((n_v, 3, UIKA_DEFAULT_SHAPE_DIM + UIKA_DEFAULT_EXPR_DIM), dtype=torch.float32),
        "posedirs": torch.zeros((36, n_v * 3), dtype=torch.float32),
        "J_regressor": torch.zeros((n_j, n_v), dtype=torch.float32),
        "parents": torch.tensor([-1, 0, 1, 1, 1], dtype=torch.int64),
        "lbs_weights": lbs,
        "neck_kin_chain": torch.tensor([1, 0], dtype=torch.int64),
        "full_lmk_faces_idx": torch.zeros((1, UIKA_EXPECTED_NUM_LANDMARKS), dtype=torch.int64),
        "full_lmk_bary_coords": lmk_bary,
        "valid_mask_flatten": valid_mask,
        "pix_to_v_idx_flatten": torch.zeros((n_g, 3), dtype=torch.int64),
        "pix_bary_flatten": pix_bary,
        "uv_color_flatten": torch.zeros((n_g, 3), dtype=torch.float32),
        "v_template_pix": torch.zeros((n_g, 3), dtype=torch.float32),
        "lbs_weights_pix": lbs_pix,
        "J_regressor_pix": torch.zeros((n_j, n_g), dtype=torch.float32),
        "posedirs_pix": torch.zeros((36, n_g * 3), dtype=torch.float32),
        "shapedirs_pix": torch.zeros(
            (n_g, 3, UIKA_DEFAULT_SHAPE_DIM + UIKA_DEFAULT_EXPR_DIM), dtype=torch.float32
        ),
    }


def test_verify_file_sha256_pass_and_fail(tmp_path: Path) -> None:
    sample = tmp_path / "weights.bin"
    payload = b"uika-verified-payload"
    sample.write_bytes(payload)
    good_sha = hashlib.sha256(payload).hexdigest()

    info = verify_file_sha256(sample, good_sha, expected_size_bytes=len(payload))
    assert info["sha256"] == good_sha
    assert info["size_bytes"] == len(payload)

    with pytest.raises(UIKASafetyError, match="Size mismatch"):
        verify_file_sha256(sample, good_sha, expected_size_bytes=len(payload) + 1)

    with pytest.raises(UIKASafetyError, match="SHA-256 mismatch"):
        verify_file_sha256(sample, "0" * 64)


def test_safetensors_header_reader_and_schema_validation(tmp_path: Path) -> None:
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    for k, (dtype, shape) in EXPECTED_FLAME_BUFFER_SPECS.items():
        header[k] = {"dtype": dtype, "shape": list(shape), "data_offsets": [0, 0]}
    for prefix in (
        "encoder.model.w",
        "encoder.fusion_head.w",
        "encoder.uv_fusion_head.w",
        "uv_wrapper.model.w",
        "transformer.layers.0.w",
        "gs_decoder.dpt_decoder.w",
        "gs_decoder.mlp_net.w",
        "gs_decoder.gs_net.w",
    ):
        header[prefix] = {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}

    raw = json.dumps(header).encode("utf-8")
    st_path = tmp_path / "mock_uika.safetensors"
    st_path.write_bytes(len(raw).to_bytes(8, "little") + raw + b"\x00\x00\x00\x00")

    parsed = read_safetensors_header(st_path)
    report = validate_uika_safetensors_header(parsed)
    assert report["embeds_flame2023_buffers"] is True
    assert report["flame_buffer_count"] == len(EXPECTED_FLAME_BUFFER_SPECS)

    # Reject wrong shape (no silent padding/truncation)
    bad_header = dict(parsed)
    bad_header["renderer.flame_model.shapedirs"] = {"dtype": "F32", "shape": [5023, 3, 350]}
    with pytest.raises(UIKASafetyError, match="schema mismatches"):
        validate_uika_safetensors_header(bad_header)


def test_flame_basis_validation_catches_unrigged_jaw_and_bad_parents() -> None:
    bufs = _make_valid_flame_buffers()
    faces = torch.tensor([[0, 1, 2], [2, 3, 4]], dtype=torch.int64)
    report = validate_flame_basis_tensors(bufs, faces=faces)
    assert report.num_verts == UIKA_EXPECTED_NUM_VERTS
    assert report.jaw_weight_verts == 300
    assert len(report.basis_sha256) == 64

    # Deterministic digest
    report2 = validate_flame_basis_tensors(bufs, faces=faces)
    assert report.basis_sha256 == report2.basis_sha256

    # Reject unrigged jaw (e.g. flame2023_no_jaw)
    no_jaw = dict(bufs)
    lbs_no_jaw = bufs["lbs_weights"].clone()
    lbs_no_jaw[:, 1] += lbs_no_jaw[:, 2]
    lbs_no_jaw[:, 2] = 0.0
    no_jaw["lbs_weights"] = lbs_no_jaw
    with pytest.raises(UIKASafetyError, match="jaw joint"):
        validate_flame_basis_tensors(no_jaw)

    # Reject tampered kinematic tree
    bad_parents = dict(bufs)
    bad_parents["parents"] = torch.tensor([-1, 0, 0, 1, 1], dtype=torch.int64)
    with pytest.raises(UIKASafetyError, match="kinematic tree parents"):
        validate_flame_basis_tensors(bad_parents)

    # Reject NaN in shapedirs
    nan_bufs = dict(bufs)
    sd = bufs["shapedirs"].clone()
    sd[0, 0, 0] = float("nan")
    nan_bufs["shapedirs"] = sd
    with pytest.raises(UIKASafetyError, match="NaN/Inf"):
        validate_flame_basis_tensors(nan_bufs)

    # Allow rare (<0.1%) sliver UV triangle barycentric sum deviation up to 0.05, reject >0.05
    sliver_bufs = dict(bufs)
    bary_ok = bufs["pix_bary_flatten"].clone()
    bary_ok[0] = torch.tensor([0.5, 0.3, 0.17], dtype=torch.float32)  # sum=0.97
    sliver_bufs["pix_bary_flatten"] = bary_ok
    sliver_rep = validate_flame_basis_tensors(sliver_bufs, faces=faces)
    assert abs(sliver_rep.bary_row_sum_max_err - 0.03) < 1e-4

    bad_bary_bufs = dict(bufs)
    bary_bad = bufs["pix_bary_flatten"].clone()
    bary_bad[0] = torch.tensor([0.5, 0.2, 0.1], dtype=torch.float32)  # sum=0.80 -> err=0.20
    bad_bary_bufs["pix_bary_flatten"] = bary_bad
    with pytest.raises(UIKASafetyError, match="pix_bary_flatten"):
        validate_flame_basis_tensors(bad_bary_bufs, faces=faces)


def test_audit_pickle_bytes_blocks_code_execution_and_allows_numpy() -> None:
    safe_blob = pickle.dumps({"arr": np.zeros((3, 3), dtype=np.float32)}, protocol=4)
    seen = audit_pickle_bytes(safe_blob, source_name="safe.pkl")
    assert any(mod.startswith("numpy") for mod, _ in seen)

    class _Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    evil_blob = pickle.dumps(_Evil(), protocol=4)
    with pytest.raises(UIKASafetyError, match="Disallowed pickle"):
        audit_pickle_bytes(evil_blob, source_name="evil.pkl")


def test_safe_extract_tar_rejects_traversal_and_symlinks(tmp_path: Path) -> None:
    good_tar = tmp_path / "good.tar"
    with tarfile.open(good_tar, "w") as tf:
        info = tarfile.TarInfo("sub/hello.txt")
        data = b"hello"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    out_good = tmp_path / "out_good"
    extracted = safe_extract_tar(good_tar, out_good)
    assert len(extracted) == 1
    assert (out_good / "sub" / "hello.txt").read_bytes() == b"hello"

    bad_tar = tmp_path / "traversal.tar"
    with tarfile.open(bad_tar, "w") as tf:
        info = tarfile.TarInfo("../escape.txt")
        data = b"nope"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(UIKASafetyError, match="path traversal"):
        safe_extract_tar(bad_tar, tmp_path / "out_bad")

    link_tar = tmp_path / "symlink.tar"
    with tarfile.open(link_tar, "w") as tf:
        info = tarfile.TarInfo("evil_link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(UIKASafetyError, match="Tar link rejected"):
        safe_extract_tar(link_tar, tmp_path / "out_link")


def test_load_obj_faces_and_character_preprocess(tmp_path: Path) -> None:
    obj = tmp_path / "quad.obj"
    obj.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
        "f 1/1 2/2 3/3 4/4\n",
        encoding="utf-8",
    )
    faces, nv, nvt = load_obj_faces(obj)
    assert nv == 4 and nvt == 4
    assert faces.shape == (2, 3)

    # Synthetic portrait crop + circular matte
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    matte = (((xx - 128) ** 2 + (yy - 128) ** 2) < 90**2).astype(np.float32)
    rgb = np.full((h, w, 3), 0.3, dtype=np.float32)
    img_t, msk_t, prev_rgb, prev_msk = preprocess_crop_and_matte_for_uika(
        rgb, matte, source_size=512, patch_size=16, background_color=1.0
    )
    assert img_t.shape == (1, 1, 3, 512, 512)
    assert msk_t.shape == (1, 1, 1, 512, 512)
    assert prev_rgb.shape == (512, 512, 3)
    assert prev_msk.shape == (512, 512)
    # Corners outside circular mask should be white (1.0)
    assert float(img_t[0, 0, :, 0, 0].mean().item()) > 0.99
