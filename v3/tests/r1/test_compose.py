"""Offline CPU tests for linear-light sRGB math, 512-in-720p compositor, oral atlas ablation & comparisons."""

from __future__ import annotations

import math

import numpy as np

from v3.portrait.compose import (
    OralInteriorAtlas,
    WholeShotCompositor,
    build_raw_vs_compressed_panel,
    compute_psnr_ssim,
    linear_to_srgb_u8,
    srgb_to_linear,
    stamp_disclosure_and_evidence,
)
from v3.portrait.contracts import (
    ControlState,
    EVIDENCE_FIXTURE_ANALYTIC,
    EVIDENCE_VETTED_REAL,
)
from v3.portrait.render import build_synthetic_fixture_pack


def test_srgb_linear_roundtrip_exact_across_all_u8_values() -> None:
    ramp = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
    rgb = np.repeat(ramp, 3, axis=2)
    lin = srgb_to_linear(rgb)
    # Linear midpoint of sRGB 128 (~0.502) must be ~0.216 (physically darker than gamma 0.5)
    assert 0.20 < float(lin[8, 0, 0]) < 0.23
    back = linear_to_srgb_u8(lin)
    assert np.array_equal(back, rgb)


def test_compositor_restores_background_lags_shoulders_and_is_temporally_stable() -> None:
    pack = build_synthetic_fixture_pack()
    comp = WholeShotCompositor(pack, enable_oral_interior=False)

    st_a = ControlState(yaw_deg=11.0, pitch_deg=3.0, roll_deg=-2.5, breath_phase_rad=math.pi)
    f1, d1 = comp.compose(pack.source_crop_512, st_a, stamp_disclosure=False)
    assert f1.shape == (720, 1280, 3)
    assert d1.output_resolution == (1280, 720)
    assert d1.moving_region_resolution == (512, 512)
    # Pure background pixels must match immutable clean backdrop cleanly
    assert d1.background_restoration_l1_u8 < 0.5
    # Breathing at phase=pi must produce measurable chest rise
    assert d1.torso_state.breath_rise_px > 2.0
    # Shoulders lag behind yaw=11 deg (smaller than full head yaw on first step)
    assert 0.0 < d1.torso_state.shoulder_yaw_deg < 2.0

    # Reset and replay identical state -> bit-identical output (temporal mask determinism)
    comp.reset_dynamics()
    f2, _ = comp.compose(pack.source_crop_512, st_a, stamp_disclosure=False)
    assert np.array_equal(f1, f2)


def test_oral_interior_atlas_ablation_and_strict_zero_alpha_at_seal() -> None:
    pack = build_synthetic_fixture_pack()
    atlas = OralInteriorAtlas.synthetic_fixture_atlas()

    # Single nearest entry selected (never crossfades two sets of teeth)
    e = atlas.select_entry(opening=0.7, roundness=0.1, yaw_deg=-9.0)
    assert e is not None and e.yaw_deg == -10.0

    comp_off = WholeShotCompositor(pack, oral_atlas=atlas, enable_oral_interior=False)
    comp_on = WholeShotCompositor(pack, oral_atlas=atlas, enable_oral_interior=True)

    # At seal (/m/): alpha MUST be strictly 0.0 and output bit-identical to disabled atlas!
    st_seal = ControlState(yaw_deg=0.0, controls={"seal": 1.0, "jaw": 0.0})
    f_off_seal, d_off_seal = comp_off.compose(pack.source_crop_512, st_seal)
    f_on_seal, d_on_seal = comp_on.compose(pack.source_crop_512, st_seal)
    assert d_off_seal.oral_interior_max_alpha == 0.0
    assert d_on_seal.oral_interior_max_alpha == 0.0
    assert np.array_equal(f_off_seal, f_on_seal)

    # At open (/a/): enabled atlas applies positive alpha strictly inside mouth aperture
    comp_off.reset_dynamics()
    comp_on.reset_dynamics()
    st_open = ControlState(yaw_deg=0.0, controls={"jaw": 0.85, "seal": 0.0})
    f_off_open, d_off_open = comp_off.compose(pack.source_crop_512, st_open)
    f_on_open, d_on_open = comp_on.compose(pack.source_crop_512, st_open)
    assert d_off_open.oral_interior_max_alpha == 0.0
    assert d_on_open.oral_interior_max_alpha > 0.5
    assert not np.array_equal(f_off_open, f_on_open)


def test_raw_vs_compressed_panel_metrics_and_fixture_banner() -> None:
    pack = build_synthetic_fixture_pack()
    raw = pack.source_portrait_720p.copy()
    degraded = np.clip(raw.astype(np.int16) + 4, 0, 255).astype(np.uint8)

    same = compute_psnr_ssim(raw, raw)
    assert same["psnr_db"] == 99.0
    assert same["ssim"] > 0.9999

    panel, metrics = build_raw_vs_compressed_panel(raw, degraded, pack.crop_transform, pack.roi_anchors)
    assert panel.shape == (44 + 360 + 320, 1600, 3)
    assert metrics["full_720p"]["psnr_db"] < 40.0
    assert set(metrics["crops"].keys()) == {"mouth", "eyes", "hairline_ear", "jaw_collar"}

    # Fixture banner visibly modifies top banner pixels vs vetted real portrait
    st_fix = stamp_disclosure_and_evidence(raw, "AI Character", EVIDENCE_FIXTURE_ANALYTIC)
    st_vet = stamp_disclosure_and_evidence(raw, "AI Character", EVIDENCE_VETTED_REAL)
    assert not np.array_equal(st_fix[:60, :, :], st_vet[:60, :, :])


def test_candidate_blend_keeps_decoder_inside_subject() -> None:
    from v3.portrait.contracts import EVIDENCE_CANDIDATE

    pack = build_synthetic_fixture_pack(evidence_class=EVIDENCE_CANDIDATE)
    x0, _ = pack.crop_transform.top_left()
    pack.subject_matte_720p[:] = 0
    pack.subject_matte_720p[:, x0 + 160:] = 1
    comp = WholeShotCompositor(pack)
    row = comp._static_face_weight[256]
    assert row[170] == 0 and 0 < row[200] < 1 and row[256] == 1
