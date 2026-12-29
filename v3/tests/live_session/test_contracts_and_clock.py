"""Unit tests for v3.live_session contracts, clock math, config validation, and lifecycle."""

from __future__ import annotations

import inspect
import math
import subprocess
import sys

import pytest

from v3.live_session import (
    BYTES_PER_TICK,
    DEFAULT_MAX_PCM_QUEUE_SAMPLES,
    DEFAULT_MAX_UNACKED_TICKS,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_TICK,
    SILENCE_TICK_PCM,
    VIDEO_FPS,
    EpochPacer,
    MotionProviderError,
    RendererProviderError,
    Session,
    SessionClosedError,
    SessionConfig,
    SessionStateError,
    VoiceProviderError,
    pts_for_tick,
    sample_offset_ns,
    tick_interval_samples,
)
from v3.live_session.clock import BoundedLatencyTracker
from v3.tests.live_session.doubles import FakeMotion, FakeRenderer, FakeVoice


def test_cpu_safe_import_has_no_heavy_or_sibling_dependencies() -> None:
    """Importing v3.live_session must stay pure stdlib (no torch/numpy/sibling imports)."""
    code = (
        "import sys; import v3.live_session; "
        "forbidden = [m for m in ('torch', 'cv2', 'scipy', 'v3.live_voice', 'v3.live_motion', 'v3.live_render', 'v3.live_browser') if m in sys.modules]; "
        "assert not forbidden, f'Unexpected imports: {forbidden}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_binding_signatures_match_live_slice_contract() -> None:
    """Verify keyword-only API signatures frozen in docs/v3/LIVE_SLICE.md."""
    init_params = inspect.signature(Session.__init__).parameters
    for name in ("voice", "motion", "renderer"):
        assert init_params[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert init_params[name].default is inspect.Parameter.empty

    speak_params = inspect.signature(Session.speak).parameters
    assert speak_params["text"].kind is inspect.Parameter.KEYWORD_ONLY

    ack_params = inspect.signature(Session.ack).parameters
    assert ack_params["epoch"].kind is inspect.Parameter.KEYWORD_ONLY
    assert ack_params["pts"].kind is inspect.Parameter.KEYWORD_ONLY

    pull_params = inspect.signature(Session.pull).parameters
    assert pull_params["timeout"].kind is inspect.Parameter.KEYWORD_ONLY

    assert SAMPLE_RATE_HZ == 48_000
    assert VIDEO_FPS == 30
    assert SAMPLES_PER_TICK == 1_600
    assert BYTES_PER_TICK == 3_200
    assert len(SILENCE_TICK_PCM) == 3_200
    assert DEFAULT_MAX_UNACKED_TICKS == 6
    assert DEFAULT_MAX_PCM_QUEUE_SAMPLES == 30_720


def test_missing_or_incomplete_providers_fail_explicitly() -> None:
    voice = FakeVoice()
    motion = FakeMotion()
    renderer = FakeRenderer()

    with pytest.raises(TypeError, match="voice"):
        Session(voice=None, motion=motion, renderer=renderer)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="motion"):
        Session(voice=voice, motion=None, renderer=renderer)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="renderer"):
        Session(voice=voice, motion=motion, renderer=None)  # type: ignore[arg-type]

    class IncompleteVoice:
        def start(self) -> None:
            pass

    with pytest.raises(TypeError, match="stream, cancel, close"):
        Session(voice=IncompleteVoice(), motion=motion, renderer=renderer)  # type: ignore[arg-type]

    class IncompleteMotion:
        def step(self, *, pts: int, pcm: bytes, listening: bool) -> object:
            return object()

    with pytest.raises(TypeError, match="interrupt, snapshot, restore"):
        Session(voice=voice, motion=IncompleteMotion(), renderer=renderer)  # type: ignore[arg-type]

    class IncompleteRenderer:
        def start(self) -> None:
            pass

    with pytest.raises(TypeError, match="render, close"):
        Session(voice=voice, motion=motion, renderer=IncompleteRenderer())  # type: ignore[arg-type]


def test_session_config_validation() -> None:
    cfg = SessionConfig()
    assert cfg.effective_output_queue_ticks == 6
    assert cfg.effective_max_motion_snapshots == 16

    cfg_large = SessionConfig(max_unacked_ticks=20)
    assert cfg_large.effective_max_motion_snapshots == 24

    with pytest.raises(ValueError):
        SessionConfig(max_unacked_ticks=0)
    with pytest.raises(ValueError):
        SessionConfig(max_unacked_ticks=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SessionConfig(max_pcm_queue_samples=800)
    with pytest.raises(ValueError):
        SessionConfig(startup_lead_samples=800)
    with pytest.raises(ValueError):
        SessionConfig(startup_lead_samples=DEFAULT_MAX_PCM_QUEUE_SAMPLES + 1)
    with pytest.raises(ValueError):
        SessionConfig(max_unacked_ticks=6, max_motion_snapshots=5)
    with pytest.raises(ValueError):
        SessionConfig(tick_period_s=-0.01)
    with pytest.raises(ValueError):
        SessionConfig(tick_period_s=math.nan)
    with pytest.raises(ValueError):
        SessionConfig(shutdown_timeout_s=0.0)
    with pytest.raises(ValueError):
        SessionConfig(trace_kind="invalid")
    with pytest.raises(ValueError):
        SessionConfig(session_id="  ")


def test_exact_rational_sample_clock_has_zero_cumulative_drift() -> None:
    assert pts_for_tick(0) == 0
    assert pts_for_tick(1) == 1_600
    assert pts_for_tick(30) == 48_000
    assert tick_interval_samples(3_200) == (3_200, 4_800)
    with pytest.raises(ValueError):
        tick_interval_samples(1_000)

    pacer = EpochPacer(tick_period_s=None, max_catchup_ticks=1)
    anchor = 10_000_000_000
    pacer.reset(anchor)

    # 3 ticks at 30 Hz == exactly 100 ms.
    assert pacer.offset_ns_for_tick(3) == 100_000_000
    # 8 hours (864,000 ticks) == exactly 28,800 seconds with zero float drift.
    eight_hours_ticks = 8 * 3600 * VIDEO_FPS
    assert pacer.offset_ns_for_tick(eight_hours_ticks) == 8 * 3600 * 1_000_000_000
    assert sample_offset_ns(eight_hours_ticks * SAMPLES_PER_TICK) == 8 * 3600 * 1_000_000_000

    # Excessive stall clamps burst debt by re-anchoring.
    deadline_10 = pacer.deadline_ns(10)
    lateness = pacer.evaluate_lateness(10, deadline_10 + 500_000_000)
    assert lateness == 500_000_000
    # Next tick (11) should now be 1 period ahead of the re-anchored time, not 467 ms in the past.
    assert pacer.deadline_ns(11) == deadline_10 + 500_000_000 + (1_000_000_000 // 30)


def test_bounded_latency_tracker_stats() -> None:
    tracker = BoundedLatencyTracker(window_size=5)
    empty = tracker.snapshot()
    assert empty.count == 0
    assert empty.p95_ns is None

    for val in (10, 20, 30, 40, 50, 100, 200):
        tracker.record(val)
    snap = tracker.snapshot()
    assert snap.count == 7
    assert snap.min_ns == 10
    assert snap.max_ns == 200
    assert snap.last_ns == 200
    # Window holds [30, 40, 50, 100, 200]
    assert snap.p50_ns == 50
    assert snap.p95_ns == 200


def test_lifecycle_guards_and_startup_rollback() -> None:
    # Unstarted session rejects control/pull/ack calls.
    s = Session(
        voice=FakeVoice(),
        motion=FakeMotion(),
        renderer=FakeRenderer(),
        config=SessionConfig(tick_period_s=0.0),
    )
    assert s.state == "created"
    with pytest.raises(SessionStateError):
        s.speak(text="hello")
    with pytest.raises(SessionStateError):
        s.interrupt()
    with pytest.raises(SessionStateError):
        s.ack(epoch=0, pts=0)
    with pytest.raises(SessionStateError):
        s.pull(timeout=0.01)

    # Closing an unstarted session is clean and prevents subsequent start.
    s.close()
    assert s.state == "closed"
    with pytest.raises(SessionClosedError):
        s.start()

    # If renderer.start() fails, already-started voice must be closed cleanly.
    v = FakeVoice()
    r = FakeRenderer(fail_on_start=RuntimeError("gpu missing"))
    s2 = Session(voice=v, motion=FakeMotion(), renderer=r)
    with pytest.raises(RendererProviderError, match="gpu missing"):
        s2.start()
    assert v.started and v.closed
    assert not r.started

    # If initial motion.snapshot() fails, both voice and renderer must be closed.
    v3 = FakeVoice()
    r3 = FakeRenderer()
    m3 = FakeMotion(fail_on_initial_snapshot=True)
    s3 = Session(voice=v3, motion=m3, renderer=r3)
    with pytest.raises(MotionProviderError, match="snapshot"):
        s3.start()
    assert v3.closed and r3.closed

    # If voice.start() fails, renderer is never started.
    v4 = FakeVoice(fail_on_start=RuntimeError("r2 unavailable"))
    r4 = FakeRenderer()
    s4 = Session(voice=v4, motion=FakeMotion(), renderer=r4)
    with pytest.raises(VoiceProviderError, match="r2 unavailable"):
        s4.start()
    assert not r4.started


def test_argument_validation_on_running_session() -> None:
    voice = FakeVoice()
    motion = FakeMotion()
    renderer = FakeRenderer()
    with Session(
        voice=voice,
        motion=motion,
        renderer=renderer,
        config=SessionConfig(tick_period_s=0.002),
    ) as session:
        session.start()
        # Idempotent second start does not double-start providers.
        session.start()
        assert voice.start_count == 1
        assert renderer.start_count == 1

        with pytest.raises(TypeError):
            session.speak(text=123)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            session.ack(epoch=-1, pts=0)
        with pytest.raises(ValueError):
            session.ack(epoch=True, pts=0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            session.ack(epoch=0, pts=100)  # unaligned
        with pytest.raises(ValueError):
            session.pull(timeout=-0.1)
        with pytest.raises(ValueError):
            session.pull(timeout=math.inf)
        with pytest.raises(ValueError):
            session.pull(timeout=False)  # type: ignore[arg-type]

    # After close, speak/interrupt raise SessionClosedError, pull returns None, ack is no-op.
    with pytest.raises(SessionClosedError):
        session.speak(text="after close")
    with pytest.raises(SessionClosedError):
        session.interrupt()
    assert session.pull(timeout=0.05) is None
    session.ack(epoch=0, pts=0)
