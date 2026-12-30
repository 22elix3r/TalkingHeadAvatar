"""Stage 1A unit tests for zero-sync GPU compose, BT.709 NV12 conversion, and wrapper compute-span fix."""

from __future__ import annotations

import time
from typing import Iterator

import numpy as np
import torch

from v3.live_bench.wrappers import InstrumentedVoice
from v3.live_render.nvenc import ZeroDelayNvencEncoder
from v3.portrait.compose import (
    WholeShotCompositor,
    rgb_u8_to_nv12_bt709_gpu,
)
from v3.portrait.contracts import ControlState
from v3.portrait.render import build_synthetic_fixture_pack


def test_compose_diagnostics_off_by_default_and_explicit_flag_computes_exact_metrics() -> None:
    pack = build_synthetic_fixture_pack()
    comp_live = WholeShotCompositor(pack, enable_oral_interior=False)
    assert comp_live.compute_diagnostics is False

    st = ControlState(yaw_deg=8.0, pitch_deg=2.0, roll_deg=-1.5)
    f_live, d_live = comp_live.compose(pack.source_crop_512, st)
    assert d_live.diagnostics_computed is False
    assert d_live.boundary_seam_l1_linear == 0.0
    assert d_live.background_restoration_l1_u8 == 0.0

    comp_live.reset_dynamics()
    f_diag, d_diag = comp_live.compose(pack.source_crop_512, st, compute_diagnostics=True)
    assert d_diag.diagnostics_computed is True
    assert d_diag.background_restoration_l1_u8 < 0.5
    # Visual pixels must be bit-identical regardless of compute_diagnostics flag!
    assert np.array_equal(f_live, f_diag)


def test_rgb_u8_to_nv12_bt709_accuracy_on_cpu_tensor() -> None:
    # Verify BT.709 MPEG range on pure black, pure white, and mid gray.
    h, w = 16, 16
    black = torch.zeros((h, w, 3), dtype=torch.uint8)
    white = torch.full((h, w, 3), 255, dtype=torch.uint8)
    nv12_b = rgb_u8_to_nv12_bt709_gpu(black)
    nv12_w = rgb_u8_to_nv12_bt709_gpu(white)

    assert nv12_b.shape == (h + h // 2, w)
    assert nv12_b.dtype == torch.uint8
    assert int(nv12_b[:h].min()) == 16 and int(nv12_b[:h].max()) == 16
    assert int(nv12_b[h:].min()) == 128 and int(nv12_b[h:].max()) == 128
    assert int(nv12_w[:h].min()) == 235 and int(nv12_w[:h].max()) == 235
    assert int(nv12_w[h:].min()) == 128 and int(nv12_w[h:].max()) == 128


def test_instrumented_voice_never_conflates_iterator_waits_with_gpu_compute_spans() -> None:
    """Verify FEASIBILITY.md §3.1 fix: next(inner_iter) waits are separate from GPU compute spans."""

    class _SlowIpcVoice:
        def __init__(self) -> None:
            self._gpu_spans: list[tuple[int, int]] = []

        def start(self) -> None:
            pass

        def stream(self, *, text: str, epoch: int) -> Iterator[bytes]:
            del text, epoch
            # Simulate 20 ms IPC/queue wait with ZERO GPU compute spans reported.
            time.sleep(0.02)
            yield b"\x00\x01" * 1600
            time.sleep(0.02)
            yield b"\x00\x01" * 1600

        def cancel(self, *, epoch: int) -> None:
            del epoch

        def close(self) -> None:
            pass

    inner = _SlowIpcVoice()
    wrapped = InstrumentedVoice(inner, tracks_tts_compute=True)
    wrapped.start()
    chunks = list(wrapped.stream(text="hello world", epoch=1))
    assert len(chunks) == 2

    # Iterator waits were captured in iterator_wait_spans_ns, NOT in active_tts_compute_spans_ns!
    assert len(wrapped.iterator_wait_spans_ns()) == 2
    assert wrapped.active_tts_compute_spans_ns() == []

    # Explicitly recorded CUDA-event GPU spans ARE returned by active_tts_compute_spans_ns().
    t0 = time.monotonic_ns()
    wrapped.record_gpu_compute_span(epoch=1, start_ns=t0, end_ns=t0 + 6_500_000)
    gpu_spans = wrapped.active_tts_compute_spans_ns()
    assert gpu_spans == [(t0, t0 + 6_500_000)]

    snap = wrapped.snapshot_records()
    u = snap["utterances"][0]
    assert u["iterator_wait_span_count"] == 2
    assert u["gpu_compute_span_count"] == 1
    assert u["compute_span_attribution"] == "cuda_event_provider_spans"


def test_zero_delay_encoder_enforces_one_in_one_out_on_cpu_fallback() -> None:
    """Verify ZeroDelayNvencEncoder emits 1 immediate H.264 access unit per frame (0 buffered)."""
    enc = ZeroDelayNvencEncoder(
        width=128,
        height=96,
        fps=30,
        bitrate=500_000,
        allow_cpu_fallback=True,
        force_cpu_encoder=True,
        verify_zero_delay=True,
    )
    try:
        nv12 = np.full((96 + 48, 128), 128, dtype=np.uint8)
        for idx in range(5):
            nv12[:96, :] = 20 + idx * 30
            au = enc.encode_nv12_host(nv12, pts=idx, force_idr=(idx == 0))
            assert au.pts == idx
            assert au.in_flight_frames == 0
            assert au.encoded_bytes > 0
            if idx == 0:
                assert au.is_idr is True
    finally:
        enc.close()
