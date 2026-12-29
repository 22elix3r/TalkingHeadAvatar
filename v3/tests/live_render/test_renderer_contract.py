"""Pure-CPU contract tests for v3.live_render.Renderer using injected doubles and JPEG decode."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from v3 import REPO_ROOT
from v3.eval.schema import validate_trace_events
from v3.live_render import (
    ControlState,
    EncodeError,
    FrameTiming,
    JPEG_EOI,
    JPEG_SOI,
    LiveRenderError,
    LiveRevisionMismatchError,
    OpenCVJpegEncoder,
    PillowJpegEncoder,
    Renderer,
    RendererLifecycleError,
    SAMPLES_PER_FRAME,
    StaleEpochError,
    TimelineError,
    UnsupportedControlError,
    decode_jpeg_rgb,
)
from v3.portrait.contracts import RevisionMismatchError

from .doubles import CorruptEncoder, DelayingEncoder, StubCharacterBackend


def test_pure_contract_path_never_imports_torch_or_cuda() -> None:
    """Importing v3.live_render and running injected CPU contract + JPEG decode avoids GPU libs."""
    script = """
import sys
import v3.live_render as lr
assert "torch" not in sys.modules, "import v3.live_render must not import torch"
assert "cv2" not in sys.modules, "import v3.live_render should keep cv2 lazy"
assert "PIL" not in sys.modules, "import v3.live_render should keep PIL lazy"

from v3.tests.live_render.doubles import StubCharacterBackend

backend = StubCharacterBackend()
r = lr.Renderer(backend=backend, encoder=lr.OpenCVJpegEncoder(quality=85))
r.start()
jpg = r.render(state=lr.ControlState(yaw_deg=4.0, controls={"jaw": 0.7}), pts=0, epoch=0)
decoded = lr.decode_jpeg_rgb(jpg)
assert decoded.shape == (720, 1280, 3) and decoded.dtype.name == "uint8"
stats = r.stats()
events = r.trace_events()
assert stats["frames"]["total_frames"] == 1
assert len(events) == 1
r.close()
assert "torch" not in sys.modules, "CPU contract path must never import torch"
assert "torch.cuda" not in sys.modules
print("CPU_CONTRACT_NO_TORCH_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "CPU_CONTRACT_NO_TORCH_OK" in proc.stdout


@pytest.mark.parametrize(
    "encoder_factory",
    [
        lambda: OpenCVJpegEncoder(quality=85),
        lambda: PillowJpegEncoder(quality=85),
    ],
    ids=["opencv_jpeg", "pillow_jpeg"],
)
def test_jpeg_encode_decode_roundtrip_and_distinct_control_responses(encoder_factory) -> None:
    backend = StubCharacterBackend()
    renderer = Renderer(backend=backend, encoder=encoder_factory())
    renderer.start()
    try:
        # Listening neutral frame
        st_listen = ControlState(yaw_deg=0.0, controls={"seal": 0.4})
        jpg0 = renderer.render(state=st_listen, pts=0, epoch=0)
        assert isinstance(jpg0, bytes)
        assert jpg0.startswith(JPEG_SOI) and jpg0.endswith(JPEG_EOI)
        rgb0 = decode_jpeg_rgb(jpg0)
        assert rgb0.shape == (720, 1280, 3) and rgb0.dtype == np.uint8

        # Open vowel + yaw turn should produce visibly different decoded JPEG pixels
        st_open = ControlState(yaw_deg=8.0, controls={"jaw": 0.9, "blink_l": 0.0})
        jpg1 = renderer.render(state=st_open, pts=1600, epoch=0)
        rgb1 = decode_jpeg_rgb(jpg1)
        assert rgb1.shape == (720, 1280, 3)
        assert float(np.mean(np.abs(rgb1.astype(np.float32) - rgb0.astype(np.float32)))) > 2.0

        # Blink frame differs from open-eye frame
        st_blink = ControlState(yaw_deg=8.0, controls={"jaw": 0.9, "blink_l": 1.0, "blink_r": 1.0})
        jpg2 = renderer.render(state=st_blink, pts=3200, epoch=0)
        rgb2 = decode_jpeg_rgb(jpg2)
        assert float(np.mean(np.abs(rgb2.astype(np.float32) - rgb1.astype(np.float32)))) > 0.2

        # Repeating exact same controls at next tick is allowed; identical frame flagged when pixels match
        backend_static = StubCharacterBackend()
        with Renderer(backend=backend_static, encoder=encoder_factory()) as r_same:
            neutral = ControlState(yaw_deg=0.0)
            a = r_same.render(state=neutral, pts=0, epoch=0)
            b = r_same.render(state=neutral, pts=1600, epoch=0)
            assert a == b
            assert r_same.last_timing is not None
            assert r_same.last_timing.distinct_from_previous is False
            assert r_same.stats()["frames"]["identical_adjacent_frames"] == 1
            assert r_same.stats()["frames"]["distinct_adjacent_frames"] == 1
    finally:
        renderer.close()


def test_lifecycle_idempotency_and_keyword_only_render() -> None:
    backend = StubCharacterBackend()
    renderer = Renderer(backend=backend)

    # Render before start fails explicitly
    with pytest.raises(RendererLifecycleError, match="start\\(\\)"):
        renderer.render(state=ControlState(), pts=0, epoch=0)

    assert not renderer.is_started and not renderer.is_closed
    renderer.start()
    renderer.start()  # idempotent while running
    assert backend.start_calls == 1
    assert renderer.is_started

    # Keyword-only signature per docs/v3/LIVE_SLICE.md
    with pytest.raises(TypeError):
        renderer.render(ControlState(), 0, 0)  # type: ignore[misc]

    jpg = renderer.render(state=ControlState(), pts=0, epoch=0)
    assert jpg.startswith(JPEG_SOI)

    renderer.close()
    renderer.close()  # idempotent close
    assert backend.close_calls == 1
    assert renderer.is_closed and not renderer.is_started

    with pytest.raises(RendererLifecycleError, match="closed"):
        renderer.render(state=ControlState(), pts=1600, epoch=0)
    with pytest.raises(RendererLifecycleError, match="closed"):
        renderer.start()

    # Closing before start is also safe and idempotent
    b2 = StubCharacterBackend()
    r2 = Renderer(backend=b2)
    r2.close()
    r2.close()
    assert b2.close_calls == 1


def test_epoch_local_pts_resets_continuity_and_stale_epoch_rejection() -> None:
    backend = StubCharacterBackend()
    with Renderer(backend=backend) as renderer:
        # Epoch 0 listening: pts 0, 1600, 3200 (turn head to +10 deg so shoulders build momentum)
        for i in range(3):
            st = ControlState(yaw_deg=10.0, breath_phase_rad=0.2 * i, turn=0)
            renderer.render(state=st, pts=i * SAMPLES_PER_FRAME, epoch=0)

        shoulder_before_reset = backend.shoulder_yaw_history[-1]
        assert shoulder_before_reset > 0.5

        # Epoch 1 speaking: epoch-local pts resets to 0!
        st_speak = ControlState(yaw_deg=10.0, controls={"jaw": 0.8}, breath_phase_rad=0.6, turn=1)
        renderer.render(state=st_speak, pts=0, epoch=1)
        t_ep1_0 = renderer.last_timing
        assert t_ep1_0 is not None
        assert t_ep1_0.epoch == 1
        assert t_ep1_0.pts == 0
        assert t_ep1_0.end_sample == 1600
        assert t_ep1_0.epoch_frame_index == 0
        assert t_ep1_0.epoch_reset is True
        assert t_ep1_0.seq == 3

        # Continuous lagged shoulder dynamics kept moving smoothly instead of snapping to 0
        assert backend.shoulder_yaw_history[-1] > shoulder_before_reset
        # Static assets were never reloaded
        assert backend.start_calls == 1

        # Advance within epoch 1 (including a skipped tick gap)
        renderer.render(state=st_speak, pts=3200, epoch=1)
        t_gap = renderer.last_timing
        assert t_gap is not None
        assert t_gap.epoch_reset is False
        assert t_gap.epoch_frame_index == 1
        assert t_gap.pts_gap_samples == 1600

        # Epoch 3 interruption (skipping epoch 2): pts resets to 0 cleanly
        st_int = ControlState(yaw_deg=6.0, controls={"seal": 0.7}, breath_phase_rad=0.8, turn=2)
        renderer.render(state=st_int, pts=0, epoch=3)
        t_ep3_0 = renderer.last_timing
        assert t_ep3_0 is not None
        assert t_ep3_0.epoch == 3
        assert t_ep3_0.pts == 0
        assert t_ep3_0.epoch_reset is True

        # Stale epoch (< 3) is explicitly rejected without mutating timeline
        with pytest.raises(StaleEpochError, match="stale epoch"):
            renderer.render(state=st_speak, pts=4800, epoch=1)
        with pytest.raises(StaleEpochError):
            renderer.render(state=st_speak, pts=0, epoch=2)

        # Duplicate / backwards pts within epoch 3 is rejected
        with pytest.raises(TimelineError, match="strictly increase"):
            renderer.render(state=st_int, pts=0, epoch=3)

        # Misaligned / negative / bool pts or epoch are rejected
        for bad_pts, bad_epoch in [
            (800, 3),
            (1, 3),
            (-1600, 3),
            (True, 3),  # type: ignore[list-item]
            (1600, -1),
            (1600, True),  # type: ignore[list-item]
        ]:
            with pytest.raises(TimelineError):
                renderer.render(state=st_int, pts=bad_pts, epoch=bad_epoch)  # type: ignore[arg-type]

        # Renderer remained uncorrupted after all rejected calls; next valid tick succeeds
        renderer.render(state=st_int, pts=1600, epoch=3)
        assert renderer.last_timing is not None
        assert renderer.last_timing.epoch == 3 and renderer.last_timing.pts == 1600

        stats = renderer.stats()
        assert stats["frames"]["epoch_transitions"] == 2
        assert stats["frames"]["pts_gap_events"] == 1

        # Exported canonical V3 trace events validate cleanly under v3.eval.schema!
        events = renderer.trace_events(run="cpu-contract", session="live-render-test")
        vr = validate_trace_events(
            events,
            expected_character_revision=backend.character_revision,
            expected_basis_revision=backend.basis_revision,
        )
        assert vr.ok, f"Schema validation issues: {vr.issues}"
        assert any(ev["event"] == "epoch.advance" for ev in events)
        # No raw image bytes anywhere in JSON-serialized stats or trace events
        serialized = json.dumps({"stats": stats, "events": events})
        assert len(serialized) < 20_000


def test_independent_control_state_binding_and_explicit_unsupported_control_errors() -> None:
    backend = StubCharacterBackend()
    with Renderer(backend=backend) as renderer:
        # Unbound ControlState (empty revisions, default epoch=1) binds cleanly to loaded revisions and epoch=0
        unbound = ControlState(yaw_deg=-4.5, controls={"jaw": 0.4})
        renderer.render(state=unbound, pts=0, epoch=0)
        received = backend.received_states[-1]
        assert received.character_revision == backend.character_revision
        assert received.basis_revision == backend.basis_revision
        assert received.epoch == 0
        assert received.frame_id == 0
        assert received.controls["jaw"] == pytest.approx(0.4)
        assert received.controls["seal"] == 0.0

        # Explicit matching revisions succeed
        matching = ControlState(
            yaw_deg=1.0,
            controls={"blink_l": 0.5},
            character_revision=backend.character_revision,
            basis_revision=backend.basis_revision,
        )
        renderer.render(state=matching, pts=1600, epoch=0)

        # Mismatched non-empty character_revision or basis_revision is fatal
        with pytest.raises(LiveRevisionMismatchError) as exc_char:
            renderer.render(
                state=ControlState(character_revision="wrong-character"),
                pts=3200,
                epoch=0,
            )
        assert isinstance(exc_char.value, RevisionMismatchError)
        assert isinstance(exc_char.value, LiveRenderError)

        with pytest.raises(LiveRevisionMismatchError):
            renderer.render(
                state=ControlState(basis_revision="basis-wrong"),
                pts=3200,
                epoch=0,
            )

        # Unknown control key (even with value 0.0) raises UnsupportedControlError
        with pytest.raises(UnsupportedControlError, match="Unsupported control key"):
            renderer.render(state=ControlState(controls={"tongue_out": 0.5}), pts=3200, epoch=0)
        with pytest.raises(UnsupportedControlError, match="Unsupported control key"):
            renderer.render(state=ControlState(controls={"tongue_out": 0.0}), pts=3200, epoch=0)

        # Non-finite values, booleans, negative breath_amplitude, invalid state types
        invalid_states = [
            "not-a-control-state",
            ControlState(yaw_deg=float("nan")),
            ControlState(pitch_deg=float("inf")),
            ControlState(roll_deg=-float("inf")),
            ControlState(breath_phase_rad=float("nan")),
            ControlState(breath_amplitude=-0.1),
            ControlState(yaw_deg=True),  # type: ignore[arg-type]
            ControlState(controls={"jaw": float("nan")}),
            ControlState(controls={"jaw": True}),  # type: ignore[dict-item]
            ControlState(controls={"jaw": "0.5"}),  # type: ignore[dict-item]
            ControlState(controls=["jaw"]),  # type: ignore[arg-type]
            ControlState(turn=-1),
            ControlState(turn=True),  # type: ignore[arg-type]
        ]
        for bad_state in invalid_states:
            with pytest.raises(UnsupportedControlError):
                renderer.render(state=bad_state, pts=3200, epoch=0)  # type: ignore[arg-type]

        # Valid call still works at pts=3200 because rejected calls never mutated state
        renderer.render(state=ControlState(controls={"seal": 1.0}), pts=3200, epoch=0)
        assert renderer.last_timing is not None and renderer.last_timing.pts == 3200


def test_subset_replaceable_backend_rejects_unsupported_active_controls() -> None:
    backend = StubCharacterBackend(supported_controls=frozenset({"jaw", "blink_l", "blink_r"}))
    with Renderer(backend=backend) as renderer:
        # Default ControlState has all 13 canonical keys at 0.0 -> accepted cleanly
        renderer.render(state=ControlState(controls={"jaw": 0.5}), pts=0, epoch=0)
        assert set(backend.received_states[-1].controls.keys()) == {"jaw", "blink_l", "blink_r"}

        # Requesting a non-zero canonical control unsupported by this backend raises explicitly
        with pytest.raises(UnsupportedControlError, match="not supported by backend"):
            renderer.render(state=ControlState(controls={"round": 0.6}), pts=1600, epoch=0)


def test_separate_render_and_encode_timing_instrumentation_and_bounded_history() -> None:
    backend = StubCharacterBackend(render_sleep_s=0.012)
    encoder = DelayingEncoder(OpenCVJpegEncoder(quality=80), sleep_s=0.005)
    seen: list[FrameTiming] = []

    with Renderer(backend=backend, encoder=encoder, history_limit=3, on_frame=seen.append) as renderer:
        for i in range(5):
            renderer.render(
                state=ControlState(yaw_deg=float(i), controls={"jaw": 0.1 * i}),
                pts=i * SAMPLES_PER_FRAME,
                epoch=0,
            )

        assert len(seen) == 5
        assert len(renderer.recent_timings()) == 3  # bounded ring buffer
        for timing in seen:
            # Render time reflects backend sleep (~12ms) WITHOUT encode sleep (~5ms)
            assert timing.render_ms >= 10.0
            assert timing.encode_ms >= 4.0
            assert timing.render_ns < timing.total_ns
            assert timing.encode_ns < timing.total_ns
            assert timing.total_ns >= timing.render_ns + timing.encode_ns
            assert timing.render_start_monotonic_ns <= timing.render_done_monotonic_ns <= timing.encode_done_monotonic_ns
            assert timing.jpeg_bytes > 500

        stats = renderer.stats()
        assert stats["frames"]["total_frames"] == 5
        assert stats["frames"]["retained_history_frames"] == 3
        assert stats["transport"]["codec"] == "jpeg"
        assert stats["transport"]["nvenc_qualified"] is False
        assert stats["timing_ms"]["render_ms"]["p50"] >= 10.0
        assert stats["timing_ms"]["encode_ms"]["p50"] >= 4.0
        assert stats["timing_ms"]["total_ms"]["p50"] >= 14.0
        assert stats["jpeg_bytes"]["count"] == 3


def test_corrupt_encoder_and_bad_backend_frames_raise_explicit_errors() -> None:
    # Truncated JPEG bytes
    b1 = StubCharacterBackend()
    with Renderer(backend=b1, encoder=CorruptEncoder(b"\xff\xd8truncated")) as r1:
        with pytest.raises(EncodeError, match="Incomplete or invalid JPEG"):
            r1.render(state=ControlState(), pts=0, epoch=0)
        assert r1.stats()["frames"]["total_frames"] == 0

    # Non-bytes encoder output
    b2 = StubCharacterBackend()
    with Renderer(backend=b2, encoder=CorruptEncoder(bytearray(b"\xff\xd8\xff\xd9"))) as r2:
        with pytest.raises(EncodeError, match="must be bytes"):
            r2.render(state=ControlState(), pts=0, epoch=0)

    # Backend returns wrong shape / dtype RGB array
    b3 = StubCharacterBackend(bad_frame=np.zeros((100, 100, 3), dtype=np.uint8))
    with Renderer(backend=b3) as r3:
        with pytest.raises(EncodeError, match="height 100 != expected 720"):
            r3.render(state=ControlState(), pts=0, epoch=0)

    b4 = StubCharacterBackend(bad_frame=np.zeros((720, 1280, 3), dtype=np.float32))
    with Renderer(backend=b4) as r4:
        with pytest.raises(EncodeError, match="uint8"):
            r4.render(state=ControlState(), pts=0, epoch=0)


def test_thread_serialization_affinity_and_close_waits_for_inflight_render() -> None:
    # 1. Cross-thread sequential render is serialized safely when strict_thread_affinity=False
    backend = StubCharacterBackend(render_sleep_s=0.02)
    renderer = Renderer(backend=backend, strict_thread_affinity=False)
    renderer.start()

    results: list[bytes] = []
    errors: list[Exception] = []

    def worker() -> None:
        try:
            results.append(renderer.render(state=ControlState(yaw_deg=3.0), pts=0, epoch=0))
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=worker)
    t.start()
    time.sleep(0.005)
    # Call close() concurrently while worker's render() is in-flight -> close() must wait cleanly!
    renderer.close()
    t.join(timeout=5.0)

    assert not errors, f"Unexpected error during serialized render/close: {errors}"
    assert len(results) == 1
    assert decode_jpeg_rgb(results[0]).shape == (720, 1280, 3)
    assert renderer.is_closed
    stats = renderer.stats()
    assert stats["threading"]["cross_thread_renders"] == 1
    assert stats["threading"]["distinct_render_threads"] == 1

    # 2. strict_thread_affinity=True rejects cross-thread render explicitly
    b_strict = StubCharacterBackend()
    r_strict = Renderer(backend=b_strict, strict_thread_affinity=True)
    r_strict.start()
    strict_err: list[Exception] = []

    def bad_worker() -> None:
        try:
            r_strict.render(state=ControlState(), pts=0, epoch=0)
        except Exception as exc:
            strict_err.append(exc)

    t2 = threading.Thread(target=bad_worker)
    t2.start()
    t2.join(timeout=5.0)
    r_strict.close()
    assert len(strict_err) == 1
    assert isinstance(strict_err[0], RendererLifecycleError)
    assert "strict_thread_affinity" in str(strict_err[0])


def test_constructor_rejects_conflicting_or_invalid_arguments() -> None:
    backend = StubCharacterBackend()
    with pytest.raises(ValueError, match="either an explicit `backend`"):
        Renderer(backend=backend, device="cpu")
    with pytest.raises(ValueError, match="either an explicit `encoder`"):
        Renderer(backend=backend, encoder=OpenCVJpegEncoder(), jpeg_quality=90)
    with pytest.raises(ValueError, match="history_limit"):
        Renderer(backend=backend, history_limit=-1)
    with pytest.raises(ValueError, match="jpeg_quality"):
        Renderer(backend=backend, jpeg_quality=0)
    with pytest.raises(ValueError, match="jpeg_quality"):
        Renderer(backend=backend, jpeg_quality=101)
    with pytest.raises(ValueError, match="jpeg_quality"):
        Renderer(backend=backend, jpeg_quality=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="subsampling"):
        PillowJpegEncoder(subsampling=3)
    assert math.isclose(1000.0 / 30.0, 33.3333333, rel_tol=1e-4)
