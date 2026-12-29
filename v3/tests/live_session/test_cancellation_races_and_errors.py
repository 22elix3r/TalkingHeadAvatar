"""Integration-style CPU tests for cancellation races, slow workers, errors, shutdown, and R0 traces."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time

import pytest

from v3.eval.schema import read_jsonl, validate_trace_events
from v3.live_session import (
    SAMPLES_PER_TICK,
    MotionProviderError,
    RendererProviderError,
    RevisionMismatchError,
    Session,
    SessionConfig,
    VoiceProviderError,
)
from v3.tests.live_session.doubles import (
    FakeMotion,
    FakeRenderer,
    FakeVoice,
    VoiceScript,
    decode_fake_jpeg,
    make_pcm_pattern,
)


def test_interrupt_does_not_block_on_slow_renderer_and_discards_stale_frame() -> None:
    """Cancelling while renderer.render() is slow must return promptly and discard the stale render."""
    entered_render = threading.Event()
    release_render = threading.Event()

    voice = FakeVoice(scripts=[VoiceScript(chunks=[make_pcm_pattern(4_800, epoch_tag=1)])])
    motion = FakeMotion()
    renderer = FakeRenderer(
        gate_on_epoch=1,
        gate_on_pts=0,
        on_gate_enter=entered_render,
        gate_release=release_render,
    )

    with Session(
        voice=voice,
        motion=motion,
        renderer=renderer,
        config=SessionConfig(tick_period_s=0.002, trace_kind="synthetic"),
    ) as session:
        session.start()
        p0 = session.pull(timeout=1.0)
        assert p0 is not None and p0["epoch"] == 0
        session.ack(epoch=0, pts=p0["pts"])

        e1 = session.speak(text="slow render")
        assert e1 == 1
        assert entered_render.wait(timeout=1.0), "Renderer did not enter gated epoch-1 render"

        # interrupt() MUST return immediately while renderer is still blocked on epoch 1.
        t0 = time.monotonic()
        e2 = session.interrupt()
        interrupt_elapsed_s = time.monotonic() - t0
        assert e2 == 2
        assert interrupt_elapsed_s < 0.1, f"interrupt() blocked on renderer ({interrupt_elapsed_s:.3f}s)"

        # Now release the slow epoch-1 render; its stale JPEG must be discarded, never delivered!
        release_render.set()

        pkt = session.pull(timeout=1.0)
        assert pkt is not None
        assert pkt["epoch"] == 2
        assert pkt["pts"] == 0
        assert pkt["listening"] is True
        assert decode_fake_jpeg(pkt["jpeg"])["epoch"] == 2

        tel = session.telemetry()
        assert tel.stale_frames_discarded >= 1
        assert not renderer.concurrency_violation
        assert not motion.concurrency_violation


def test_stale_voice_chunks_after_cancel_never_contaminate_next_epoch() -> None:
    """Late voice chunks emitted after cancel are rejected and never bleed into the new epoch."""
    entered_voice = threading.Event()
    stale_pcm = make_pcm_pattern(3_200, epoch_tag=1)
    clean_pcm = make_pcm_pattern(3_200, epoch_tag=2)

    voice = FakeVoice(
        scripts=[
            VoiceScript(
                chunks=[make_pcm_pattern(1_600, epoch_tag=1)],
                on_stream_enter=entered_voice,
                wait_for_cancel_after_chunks=True,
                emit_stale_after_cancel=[stale_pcm],
            ),
            VoiceScript(chunks=[clean_pcm]),
        ]
    )
    motion = FakeMotion()
    renderer = FakeRenderer()

    with Session(
        voice=voice,
        motion=motion,
        renderer=renderer,
        config=SessionConfig(tick_period_s=0.002, trace_kind="synthetic"),
    ) as session:
        session.start()
        p0 = session.pull(timeout=1.0)
        assert p0 is not None
        session.ack(epoch=0, pts=p0["pts"])

        e1 = session.speak(text="first")
        assert e1 == 1
        assert entered_voice.wait(timeout=1.0)
        # Wait until epoch 1 yields its first chunk so it's blocked waiting for cancel.
        time.sleep(0.015)

        e2 = session.speak(text="second")
        assert e2 == 2

        epoch2_pcm = bytearray()
        for _ in range(30):
            pkt = session.pull(timeout=1.0)
            assert pkt is not None
            assert pkt["epoch"] == 2, f"Leaked stale epoch {pkt['epoch']} after speak()->2"
            session.ack(epoch=2, pts=pkt["pts"])
            if not pkt["listening"]:
                epoch2_pcm.extend(pkt["pcm"][: pkt["valid_samples"] * 2])
            elif len(epoch2_pcm) == len(clean_pcm) and session.telemetry().eof_count >= 1:
                break

        assert bytes(epoch2_pcm) == clean_pcm
        tel = session.telemetry()
        assert tel.stale_chunks_dropped >= 1
        assert voice.max_concurrent_streams == 1
        assert not voice.concurrency_violation


def test_pre_entry_voice_cancel_race_unblocked_by_watchdog() -> None:
    """If initial voice.cancel() arrives before backend registers the stream, watchdog retry unblocks it."""
    voice = FakeVoice(
        scripts=[
            VoiceScript(
                chunks=[make_pcm_pattern(1_600, epoch_tag=1)],
                pre_register_delay_s=0.03,
                wait_for_cancel_after_chunks=True,
            ),
            VoiceScript(chunks=[make_pcm_pattern(1_600, epoch_tag=2)]),
        ]
    )
    motion = FakeMotion()
    renderer = FakeRenderer()

    with Session(
        voice=voice,
        motion=motion,
        renderer=renderer,
        config=SessionConfig(
            tick_period_s=0.005,
            cancel_retry_interval_s=0.015,
            trace_kind="synthetic",
        ),
    ) as session:
        session.start()
        p0 = session.pull(timeout=1.0)
        assert p0 is not None
        session.ack(epoch=0, pts=p0["pts"])

        e1 = session.speak(text="racy stream")
        assert e1 == 1
        # Wait just long enough for voice worker to start pre_register_delay_s, then cancel BEFORE register.
        time.sleep(0.008)
        e2 = session.speak(text="recovery stream")
        assert e2 == 2

        reconstructed = bytearray()
        for _ in range(40):
            pkt = session.pull(timeout=1.0)
            assert pkt is not None and pkt["epoch"] == 2
            session.ack(epoch=2, pts=pkt["pts"])
            if not pkt["listening"]:
                reconstructed.extend(pkt["pcm"][: pkt["valid_samples"] * 2])
            elif len(reconstructed) == 3_200 and session.telemetry().eof_count >= 1:
                break

        assert bytes(reconstructed) == make_pcm_pattern(1_600, epoch_tag=2)
        assert voice.cancelled_epochs.count(1) >= 1
        assert voice.max_concurrent_streams == 1


def test_many_rapid_concurrent_cancels_stay_monotonic_and_clean() -> None:
    """50+ rapid concurrent speak/interrupt calls must never deadlock, overlap voice, or leak stale packets."""
    final_pcm = make_pcm_pattern(2 * SAMPLES_PER_TICK + 250, epoch_tag=7)

    def make_script(text: str, epoch: int) -> VoiceScript:
        if text == "FINAL_UTTERANCE":
            return VoiceScript(chunks=[final_pcm[:2_000], final_pcm[2_000:]])
        return VoiceScript(
            chunks=[make_pcm_pattern(1_600, epoch_tag=epoch) for _ in range(5)],
            chunk_delay_s=0.005,
        )

    voice = FakeVoice(script_factory=make_script)
    motion = FakeMotion(step_delay_s=0.001)
    renderer = FakeRenderer(render_delay_s=0.001)

    with Session(
        voice=voice,
        motion=motion,
        renderer=renderer,
        config=SessionConfig(
            tick_period_s=0.002,
            cancel_retry_interval_s=0.01,
            trace_kind="synthetic",
        ),
    ) as session:
        session.start()

        stop_puller = threading.Event()
        pull_errors: list[Exception] = []
        observed_epochs: list[int] = []

        def puller() -> None:
            last_epoch = 0
            while not stop_puller.is_set():
                try:
                    pkt = session.pull(timeout=0.02)
                except Exception as exc:
                    pull_errors.append(exc)
                    return
                if pkt is not None:
                    if pkt["epoch"] < last_epoch:
                        pull_errors.append(
                            AssertionError(f"Epoch regressed: {pkt['epoch']} < {last_epoch}")
                        )
                        return
                    last_epoch = pkt["epoch"]
                    observed_epochs.append(pkt["epoch"])
                    session.ack(epoch=pkt["epoch"], pts=pkt["pts"])

        pull_thread = threading.Thread(target=puller, daemon=True)
        pull_thread.start()

        # Fire 60 rapid concurrent speak/interrupt operations from 3 caller threads.
        returned_epochs: list[int] = []
        epoch_lock = threading.Lock()

        def storm(worker_id: int) -> None:
            for i in range(20):
                if (i + worker_id) % 2 == 0:
                    ep = session.speak(text=f"burst-{worker_id}-{i}")
                else:
                    ep = session.interrupt()
                with epoch_lock:
                    returned_epochs.append(ep)
                time.sleep(0.001)

        threads = [threading.Thread(target=storm, args=(w,)) for w in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive()

        stop_puller.set()
        pull_thread.join(timeout=2.0)
        assert not pull_thread.is_alive()
        assert not pull_errors, f"Puller observed errors: {pull_errors}"

        # Every returned epoch must be strictly unique 1..60.
        assert sorted(returned_epochs) == list(range(1, 61))

        # Now speak one final clean utterance and verify zero stale packets leak past final_epoch!
        final_epoch = session.speak(text="FINAL_UTTERANCE")
        assert final_epoch == 61

        reconstructed = bytearray()
        for _ in range(40):
            pkt = session.pull(timeout=1.0)
            assert pkt is not None
            assert pkt["epoch"] == final_epoch
            session.ack(epoch=final_epoch, pts=pkt["pts"])
            if not pkt["listening"]:
                reconstructed.extend(pkt["pcm"][: pkt["valid_samples"] * 2])
            elif len(reconstructed) == len(final_pcm):
                break

        assert bytes(reconstructed) == final_pcm
        assert voice.max_concurrent_streams <= 1
        assert not voice.concurrency_violation
        assert not motion.concurrency_violation
        assert not renderer.concurrency_violation


def test_voice_errors_surface_and_allow_recovery_while_stale_voice_errors_are_ignored() -> None:
    """Active voice failures surface via pull(); stale cancelled voice errors do not break recovery."""
    entered = threading.Event()
    recovery_pcm = make_pcm_pattern(1_600, epoch_tag=3)
    voice = FakeVoice(
        scripts=[
            # Epoch 1: fails on active epoch
            VoiceScript(
                chunks=[b"ignored"],
                raise_on_chunk_index=(0, RuntimeError("tts crashed")),
            ),
            # Epoch 2: will be cancelled and raise on cancel exit -> must NOT fault epoch 3!
            VoiceScript(
                chunks=[make_pcm_pattern(1_600, epoch_tag=2)],
                on_stream_enter=entered,
                wait_for_cancel_after_chunks=True,
                raise_on_cancel_exit=RuntimeError("cancelled stream aborted"),
            ),
            # Epoch 3: clean recovery
            VoiceScript(chunks=[recovery_pcm]),
            # Epoch 4: odd trailing byte count -> protocol violation VoiceProviderError
            VoiceScript(chunks=[b"\x01\x02\x03"]),
            # Epoch 5: non-bytes chunk -> protocol violation VoiceProviderError
            VoiceScript(chunks=["not-bytes"]),
        ]
    )
    motion = FakeMotion()
    renderer = FakeRenderer()

    with Session(
        voice=voice,
        motion=motion,
        renderer=renderer,
        config=SessionConfig(tick_period_s=0.002, trace_kind="synthetic"),
    ) as session:
        session.start()
        p0 = session.pull(timeout=1.0)
        assert p0 is not None
        session.ack(epoch=0, pts=p0["pts"])

        # Epoch 1 raises VoiceProviderError on pull().
        session.speak(text="boom")
        with pytest.raises(VoiceProviderError, match="tts crashed"):
            for _ in range(10):
                pkt = session.pull(timeout=0.5)
                if pkt is not None:
                    session.ack(epoch=pkt["epoch"], pts=pkt["pts"])
        assert session.telemetry().errors_count == 1
        assert session.last_error is not None
        assert session.last_error.stage == "voice"

        # Epoch 2 starts, then gets cancelled -> its cancel-exit exception must NOT fault epoch 3.
        e2 = session.speak(text="cancel-exception")
        assert e2 == 2
        assert entered.wait(timeout=1.0)
        time.sleep(0.01)

        e3 = session.speak(text="clean-recovery")
        assert e3 == 3
        recovered = bytearray()
        for _ in range(25):
            pkt = session.pull(timeout=1.0)
            assert pkt is not None and pkt["epoch"] == 3
            session.ack(epoch=3, pts=pkt["pts"])
            if not pkt["listening"]:
                recovered.extend(pkt["pcm"][: pkt["valid_samples"] * 2])
            elif len(recovered) == len(recovery_pcm) and session.telemetry().eof_count >= 1:
                break
        assert bytes(recovered) == recovery_pcm

        # Epoch 4 ends with odd byte count -> raises VoiceProviderError.
        session.speak(text="odd bytes")
        with pytest.raises(VoiceProviderError, match="odd byte count"):
            for _ in range(15):
                pkt = session.pull(timeout=0.5)
                if pkt is not None:
                    session.ack(epoch=pkt["epoch"], pts=pkt["pts"])

        # Epoch 5 yields non-bytes -> raises VoiceProviderError.
        session.speak(text="bad type")
        with pytest.raises(VoiceProviderError, match="non-bytes"):
            for _ in range(15):
                pkt = session.pull(timeout=0.5)
                if pkt is not None:
                    session.ack(epoch=pkt["epoch"], pts=pkt["pts"])


def test_voice_cancel_and_motion_restore_errors_surface() -> None:
    # 1. voice.cancel() error surfaces directly from interrupt().
    entered = threading.Event()
    voice_bad_cancel = FakeVoice(
        scripts=[
            VoiceScript(
                chunks=[make_pcm_pattern(1_600, epoch_tag=1)],
                on_stream_enter=entered,
                wait_for_cancel_after_chunks=True,
            )
        ],
        fail_on_cancel=RuntimeError("cancel ipc broken"),
    )
    with Session(
        voice=voice_bad_cancel,
        motion=FakeMotion(),
        renderer=FakeRenderer(),
        config=SessionConfig(tick_period_s=0.002, shutdown_timeout_s=0.3, trace_kind="synthetic"),
    ) as s1:
        s1.start()
        s1.speak(text="cancel fail")
        assert entered.wait(timeout=1.0)
        with pytest.raises(VoiceProviderError, match="cancel ipc broken"):
            s1.interrupt()
        assert s1.telemetry().errors_count >= 1
        # Allow close() to complete cleanly once cancel error is cleared.
        voice_bad_cancel._fail_on_cancel = None

    # 2. motion.restore() failure during rewind faults the session cleanly.
    with Session(
        voice=FakeVoice(),
        motion=FakeMotion(fail_on_restore=True),
        renderer=FakeRenderer(),
        config=SessionConfig(tick_period_s=0.002, trace_kind="synthetic"),
    ) as s2:
        s2.start()
        p0 = s2.pull(timeout=1.0)
        assert p0 is not None
        s2.ack(epoch=0, pts=p0["pts"])
        s2.interrupt()
        with pytest.raises(MotionProviderError, match="Injected restore failure"):
            s2.pull(timeout=1.0)
        assert s2.state == "faulted"


def test_motion_renderer_and_revision_mismatch_errors_fault_session() -> None:
    # 1. Motion step exception
    with Session(
        voice=FakeVoice(),
        motion=FakeMotion(fail_on_step_count=2),
        renderer=FakeRenderer(),
        config=SessionConfig(tick_period_s=0.002, trace_kind="synthetic"),
    ) as s1:
        s1.start()
        with pytest.raises(MotionProviderError, match="Injected motion failure"):
            for _ in range(5):
                p = s1.pull(timeout=0.5)
                if p is not None:
                    s1.ack(epoch=p["epoch"], pts=p["pts"])
        assert s1.state == "faulted"

    # 2. Renderer exception
    with Session(
        voice=FakeVoice(),
        motion=FakeMotion(),
        renderer=FakeRenderer(fail_on_render_count=2),
        config=SessionConfig(tick_period_s=0.002, trace_kind="synthetic"),
    ) as s2:
        s2.start()
        with pytest.raises(RendererProviderError, match="Injected renderer failure"):
            for _ in range(5):
                p = s2.pull(timeout=0.5)
                if p is not None:
                    s2.ack(epoch=p["epoch"], pts=p["pts"])
        assert s2.state == "faulted"

    # 3. Empty JPEG returned by renderer
    with Session(
        voice=FakeVoice(),
        motion=FakeMotion(),
        renderer=FakeRenderer(return_empty_on_render_count=1),
        config=SessionConfig(tick_period_s=0.002, trace_kind="synthetic"),
    ) as s3:
        s3.start()
        with pytest.raises(RendererProviderError, match="non-empty bytes"):
            s3.pull(timeout=0.5)

    # 4. Pose revision mismatch is fatal when configured
    with Session(
        voice=FakeVoice(),
        motion=FakeMotion(character_revision="char-wrong", basis_revision="basis-ok"),
        renderer=FakeRenderer(),
        config=SessionConfig(
            tick_period_s=0.002,
            expected_character_revision="char-expected",
            expected_basis_revision="basis-ok",
            trace_kind="synthetic",
        ),
    ) as s4:
        s4.start()
        with pytest.raises(RevisionMismatchError, match="character_revision"):
            s4.pull(timeout=0.5)
        assert s4.state == "faulted"


def test_bounded_shutdown_clean_and_wedged_providers() -> None:
    # 1. Voice ignores cancel() until close() is invoked -> close() unblocks and finishes cleanly.
    entered = threading.Event()
    voice_stuck_cancel = FakeVoice(
        scripts=[
            VoiceScript(
                on_stream_enter=entered,
                ignore_cancel_until_close=True,
            )
        ]
    )
    renderer1 = FakeRenderer()
    s1 = Session(
        voice=voice_stuck_cancel,
        motion=FakeMotion(),
        renderer=renderer1,
        config=SessionConfig(tick_period_s=0.002, shutdown_timeout_s=0.4, trace_kind="synthetic"),
    )
    s1.start()
    s1.speak(text="stuck until close")
    assert entered.wait(timeout=1.0)

    t0 = time.monotonic()
    s1.close()
    elapsed = time.monotonic() - t0
    assert elapsed < 0.6
    assert voice_stuck_cancel.closed and renderer1.closed
    assert s1.telemetry().shutdown_timed_out is False
    # Second close is a fast no-op.
    s1.close()
    assert voice_stuck_cancel.close_count == 1
    assert renderer1.close_count == 1

    # 2. Permanently hung renderer -> close() returns within bounded shutdown_timeout_s!
    hang_release = threading.Event()
    renderer_hung = FakeRenderer(hang_forever_event=hang_release)
    voice2 = FakeVoice()
    s2 = Session(
        voice=voice2,
        motion=FakeMotion(),
        renderer=renderer_hung,
        config=SessionConfig(tick_period_s=0.002, shutdown_timeout_s=0.15, trace_kind="synthetic"),
    )
    s2.start()
    time.sleep(0.02)  # let scheduler enter hung renderer.render()

    t0 = time.monotonic()
    s2.close()
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5, f"Bounded shutdown exceeded budget ({elapsed:.3f}s)"
    assert s2.state == "closed"
    assert s2.telemetry().shutdown_timed_out is True
    assert voice2.closed
    # Cleanly release the hung mock thread after verifying bounded close().
    hang_release.set()

    # 3. Permanently hung voice stream (ignores both cancel and close) -> bounded close()!
    voice_hang_release = threading.Event()
    voice_entered = threading.Event()
    voice_hung = FakeVoice(
        scripts=[
            VoiceScript(
                on_stream_enter=voice_entered,
                hang_forever_event=voice_hang_release,
            )
        ]
    )
    renderer3 = FakeRenderer()
    s3 = Session(
        voice=voice_hung,
        motion=FakeMotion(),
        renderer=renderer3,
        config=SessionConfig(tick_period_s=0.002, shutdown_timeout_s=0.15, trace_kind="synthetic"),
    )
    s3.start()
    s3.speak(text="hung voice")
    assert voice_entered.wait(timeout=1.0)

    t0 = time.monotonic()
    s3.close()
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5, f"Bounded voice shutdown exceeded budget ({elapsed:.3f}s)"
    assert s3.state == "closed"
    assert s3.telemetry().shutdown_timed_out is True
    assert voice_hung.closed and renderer3.closed
    voice_hang_release.set()


def test_r0_trace_validation_and_privacy_invariants(tmp_path: Path) -> None:
    """Emitted JSONL trace passes v3.eval.schema.validate_trace_events and leaks zero raw content."""
    trace_file = tmp_path / "live_session_events.jsonl"
    secret_text = "SECRET_PRIVATE_UTTERANCE_CANARY_98765"
    gate = threading.Event()
    pcm_turn = make_pcm_pattern(2 * SAMPLES_PER_TICK + 300, epoch_tag=1)

    observed_events: list[dict] = []
    session_ref: list[Session] = []

    def observer(ev: dict) -> None:
        observed_events.append(ev)
        # Re-entrancy check: calling telemetry() inside on_event must never deadlock!
        if session_ref:
            _ = session_ref[0].telemetry()

    voice = FakeVoice(
        scripts=[
            VoiceScript(
                chunks=[pcm_turn[: 1_800 * 2], pcm_turn[1_800 * 2 :]],
                gates_before_chunk={1: gate},
            )
        ]
    )
    motion = FakeMotion(character_revision="char-test-v1", basis_revision="basis-test-v1")
    renderer = FakeRenderer()

    session = Session(
        voice=voice,
        motion=motion,
        renderer=renderer,
        config=SessionConfig(
            tick_period_s=0.003,
            trace_path=trace_file,
            trace_kind="synthetic",
            run_id="r4-cpu-test",
            session_id="sess-cpu-1",
            expected_character_revision="char-test-v1",
            expected_basis_revision="basis-test-v1",
            on_event=observer,
        ),
    )
    session_ref.append(session)

    with session:
        session.start()
        p0 = session.pull(timeout=1.0)
        assert p0 is not None
        session.ack(epoch=0, pts=p0["pts"])

        e1 = session.speak(text=secret_text)
        assert e1 == 1
        # Trigger one underrun, then release remaining speech.
        for _ in range(25):
            pkt = session.pull(timeout=1.0)
            assert pkt is not None
            session.ack(epoch=pkt["epoch"], pts=pkt["pts"])
            if not pkt["listening"] and pkt["valid_samples"] == 0:
                gate.set()
            if session.telemetry().eof_count >= 1 and pkt["listening"]:
                break

        # Interrupt & send a stale ack for epoch 1.
        e2 = session.interrupt()
        assert e2 == 2
        session.ack(epoch=1, pts=0)
        p2 = session.pull(timeout=1.0)
        assert p2 is not None and p2["epoch"] == 2
        session.ack(epoch=2, pts=p2["pts"])

    # Validate emitted JSONL trace against canonical R0 schema & timeline invariants!
    records = read_jsonl(trace_file)
    assert len(records) >= 8
    result = validate_trace_events(
        records,
        expected_character_revision="char-test-v1",
        expected_basis_revision="basis-test-v1",
        check_presentation_cadence=True,
    )
    assert result.ok, f"R0 trace validation failed: {[i.to_dict() for i in result.issues]}"
    assert len(observed_events) == len(records)

    # Privacy check: zero raw text, PCM bytes, or JPEG markers in trace or telemetry dict.
    raw_trace_text = trace_file.read_text(encoding="utf-8")
    assert secret_text not in raw_trace_text
    assert "ffd8" not in raw_trace_text.lower()
    tel_json = json.dumps(session.telemetry().to_dict(), sort_keys=True)
    assert secret_text not in tel_json
