"""Integration-style CPU tests for 6-tick backpressure, ack-based motion rewind, and multi-turn flow."""

from __future__ import annotations

import time

from v3.live_session import (
    DEFAULT_MAX_UNACKED_TICKS,
    SAMPLES_PER_TICK,
    Session,
    SessionConfig,
)
from v3.tests.live_session.doubles import (
    FakeMotion,
    FakeRenderer,
    FakeVoice,
    VoiceScript,
    decode_fake_jpeg,
    make_pcm_pattern,
)


def test_unacknowledged_lead_capped_at_six_ticks_and_advances_on_ack() -> None:
    """Scheduler must stop at 6 unacknowledged ticks and resume cleanly on single or cumulative acks."""
    voice = FakeVoice()
    motion = FakeMotion()
    renderer = FakeRenderer()

    with Session(
        voice=voice,
        motion=motion,
        renderer=renderer,
        config=SessionConfig(tick_period_s=0.0, trace_kind="synthetic"),
    ) as session:
        session.start()

        # Pull 6 ticks WITHOUT sending any ack().
        first_six = []
        for idx in range(DEFAULT_MAX_UNACKED_TICKS):
            pkt = session.pull(timeout=1.0)
            assert pkt is not None
            assert pkt["epoch"] == 0
            assert pkt["pts"] == idx * SAMPLES_PER_TICK
            first_six.append(pkt)

        # 7th tick must NOT be produced while 6 ticks remain unacknowledged!
        assert session.pull(timeout=0.06) is None
        tel = session.telemetry()
        assert tel.unacked_ticks == 6
        assert tel.max_unacked_ticks_observed == 6
        assert tel.ack_backpressure_wait_count >= 1

        # Reject future unproduced ack (tick 6 does not exist yet!) and verify still blocked.
        session.ack(epoch=0, pts=6 * SAMPLES_PER_TICK)
        session.ack(epoch=1, pts=0)  # future epoch
        assert session.pull(timeout=0.04) is None
        assert session.telemetry().stale_acks_ignored == 2

        # Ack tick 0 -> unblocks exactly 1 new tick (tick 6, pts=9600).
        session.ack(epoch=0, pts=0)
        pkt6 = session.pull(timeout=1.0)
        assert pkt6 is not None
        assert pkt6["pts"] == 6 * SAMPLES_PER_TICK
        assert session.pull(timeout=0.04) is None

        # Duplicate / regressive ack for tick 0 is ignored and does not unblock tick 7.
        session.ack(epoch=0, pts=0)
        assert session.pull(timeout=0.04) is None
        assert session.telemetry().stale_acks_ignored == 3

        # Cumulative ack for tick 4 (pts=6400) frees 4 ticks (ticks 7, 8, 9, 10).
        session.ack(epoch=0, pts=4 * SAMPLES_PER_TICK)
        next_four = [session.pull(timeout=1.0) for _ in range(4)]
        assert [p["pts"] for p in next_four if p is not None] == [
            7 * SAMPLES_PER_TICK,
            8 * SAMPLES_PER_TICK,
            9 * SAMPLES_PER_TICK,
            10 * SAMPLES_PER_TICK,
        ]
        assert session.pull(timeout=0.04) is None
        assert session.telemetry().max_unacked_ticks_observed == 6


def test_ack_based_motion_rewind_on_interrupt_and_double_cancel() -> None:
    """Cancelling rewinds motion to the exact last acked snapshot and clears phonetics while preserving inertia."""
    pcm_turn1 = make_pcm_pattern(10 * SAMPLES_PER_TICK, epoch_tag=1)
    voice = FakeVoice(scripts=[VoiceScript(chunks=[pcm_turn1])])
    # Test defensive snapshot copying too (mutate_restored_state=True).
    motion = FakeMotion(mutate_restored_state=True)
    renderer = FakeRenderer()

    with Session(
        voice=voice,
        motion=motion,
        renderer=renderer,
        config=SessionConfig(tick_period_s=0.002, trace_kind="synthetic"),
    ) as session:
        session.start()

        # Pull & ack tick (0, 0).
        p0 = session.pull(timeout=1.0)
        assert p0 is not None and p0["epoch"] == 0 and p0["pts"] == 0
        session.ack(epoch=0, pts=0)

        # Start speaking in epoch 1; pull 5 ticks, but ONLY ack up to the first speaking tick!
        e1 = session.speak(text="interrupt me mid vowel")
        assert e1 == 1

        acked_frame_meta = None
        pulled_epoch1: list[dict] = []
        # Pull until we have at least 4 unacked ticks ahead of an acked speaking tick.
        for _ in range(20):
            pkt = session.pull(timeout=1.0)
            assert pkt is not None and pkt["epoch"] == 1
            pulled_epoch1.append(pkt)
            if acked_frame_meta is None:
                session.ack(epoch=1, pts=pkt["pts"])
                if not pkt["listening"]:
                    acked_frame_meta = decode_fake_jpeg(pkt["jpeg"])
                    assert acked_frame_meta["jaw_open"] > 0.0
            else:
                # Leave subsequent ticks UNACKED to create speculative lead!
                if len(pulled_epoch1) >= 5:
                    break

        assert acked_frame_meta is not None
        last_speculative_meta = decode_fake_jpeg(pulled_epoch1[-1]["jpeg"])
        assert last_speculative_meta["step_count"] > acked_frame_meta["step_count"]

        # Interrupt! Must rewind to acked_frame_meta, NOT last_speculative_meta.
        e2 = session.interrupt()
        assert e2 == 2

        # Late stale ack for epoch 1 must be ignored.
        session.ack(epoch=1, pts=pulled_epoch1[-1]["pts"])

        p2_0 = session.pull(timeout=1.0)
        assert p2_0 is not None
        assert p2_0["epoch"] == 2
        assert p2_0["pts"] == 0
        assert p2_0["listening"] is True
        assert p2_0["valid_samples"] == 0

        resumed_meta = decode_fake_jpeg(p2_0["jpeg"])
        # Rewound exactly to acked_frame_meta, then stepped once (+1 step, +0.5 yaw, jaw cleared).
        assert resumed_meta["step_count"] == acked_frame_meta["step_count"] + 1
        assert resumed_meta["yaw_deg"] == round(acked_frame_meta["yaw_deg"] + 0.5, 4)
        assert resumed_meta["blink_phase"] == round((acked_frame_meta["blink_phase"] + 0.125) % 1.0, 4)
        assert resumed_meta["gaze_x"] == round(acked_frame_meta["gaze_x"] + 0.02, 4)
        assert resumed_meta["jaw_open"] == 0.0

        # Double-cancel BEFORE acking epoch 2: must STILL rewind back to acked_frame_meta!
        # Let scheduler step another unacked tick in epoch 2 first.
        p2_1 = session.pull(timeout=1.0)
        assert p2_1 is not None and p2_1["epoch"] == 2 and p2_1["pts"] == SAMPLES_PER_TICK
        assert decode_fake_jpeg(p2_1["jpeg"])["step_count"] == acked_frame_meta["step_count"] + 2

        e3 = session.interrupt()
        assert e3 == 3
        p3_0 = session.pull(timeout=1.0)
        assert p3_0 is not None and p3_0["epoch"] == 3 and p3_0["pts"] == 0
        resumed_after_double = decode_fake_jpeg(p3_0["jpeg"])
        assert resumed_after_double["step_count"] == acked_frame_meta["step_count"] + 1
        assert resumed_after_double["yaw_deg"] == round(acked_frame_meta["yaw_deg"] + 0.5, 4)

        tel = session.telemetry()
        assert tel.rewind_count >= 2
        assert tel.stale_acks_ignored >= 1
        assert tel.motion_snapshots_retained <= DEFAULT_MAX_UNACKED_TICKS


def test_interrupt_wakes_simultaneous_ack_and_pcm_backpressure_waiters() -> None:
    """interrupt() must immediately wake both a scheduler blocked on 6-tick ack cap and a voice blocked on PCM cap."""
    giant_pcm = make_pcm_pattern(20 * SAMPLES_PER_TICK, epoch_tag=1)
    voice = FakeVoice(scripts=[VoiceScript(chunks=[giant_pcm])])
    motion = FakeMotion()
    renderer = FakeRenderer()

    with Session(
        voice=voice,
        motion=motion,
        renderer=renderer,
        config=SessionConfig(
            max_unacked_ticks=6,
            max_pcm_queue_samples=3_200,
            tick_period_s=0.0,
            trace_kind="synthetic",
        ),
    ) as session:
        session.start()
        p0 = session.pull(timeout=1.0)
        assert p0 is not None
        session.ack(epoch=0, pts=p0["pts"])

        e1 = session.speak(text="fill both queues")
        assert e1 == 1

        # Wait until BOTH scheduler (6 unacked ticks) and voice producer (PCM cap) are blocked!
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            tel = session.telemetry()
            if tel.ack_backpressure_wait_count >= 1 and tel.pcm_backpressure_wait_count >= 1:
                break
            time.sleep(0.005)
        tel = session.telemetry()
        assert tel.unacked_ticks == 6
        assert tel.ack_backpressure_wait_count >= 1
        assert tel.pcm_backpressure_wait_count >= 1

        # Interrupt must unblock BOTH threads promptly and immediately deliver (epoch=2, pts=0).
        t0 = time.monotonic()
        e2 = session.interrupt()
        assert e2 == 2
        p2 = session.pull(timeout=1.0)
        elapsed = time.monotonic() - t0
        assert p2 is not None
        assert p2["epoch"] == 2
        assert p2["pts"] == 0
        assert p2["listening"] is True
        assert elapsed < 0.5
        assert session.telemetry().invalidated_output_packets >= 1
        assert session.telemetry().purged_speech_samples >= 1


def test_successive_turns_with_listening_between_and_mid_turn_interrupt() -> None:
    """Exercise full multi-turn lifecycle: listen -> turn1 -> listen -> turn2 -> interrupt -> turn3."""
    pcm1 = make_pcm_pattern(2 * SAMPLES_PER_TICK + 400, epoch_tag=1)
    pcm2 = make_pcm_pattern(8 * SAMPLES_PER_TICK, epoch_tag=2)
    pcm3 = make_pcm_pattern(3 * SAMPLES_PER_TICK, epoch_tag=4)

    voice = FakeVoice(
        scripts=[
            VoiceScript(chunks=[pcm1[:2_000], pcm1[2_000:]]),
            VoiceScript(chunks=[pcm2], chunk_delay_s=0.002),
            VoiceScript(chunks=[pcm3[:3_200], pcm3[3_200:6_400], pcm3[6_400:]]),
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

        # 1. Epoch 0 listening
        for i in range(3):
            p = session.pull(timeout=1.0)
            assert p is not None and p["epoch"] == 0 and p["pts"] == i * SAMPLES_PER_TICK
            assert p["listening"] is True
            session.ack(epoch=0, pts=p["pts"])

        # 2. Epoch 1: complete turn 1 + continuous listening after EOF
        e1 = session.speak(text="first turn")
        assert e1 == 1
        buf1 = bytearray()
        post1_listen = 0
        expected_pts = 0
        for _ in range(30):
            p = session.pull(timeout=1.0)
            assert p is not None and p["epoch"] == 1 and p["pts"] == expected_pts
            expected_pts += SAMPLES_PER_TICK
            session.ack(epoch=1, pts=p["pts"])
            if not p["listening"]:
                buf1.extend(p["pcm"][: p["valid_samples"] * 2])
            elif session.telemetry().eof_count >= 1:
                post1_listen += 1
                if post1_listen >= 2:
                    break
        assert bytes(buf1) == pcm1
        assert post1_listen >= 2

        # 3. Epoch 2: start turn 2, pull one speaking tick, then interrupt mid-turn -> Epoch 3
        e2 = session.speak(text="interrupted turn")
        assert e2 == 2
        saw_turn2_speech = False
        for _ in range(15):
            p = session.pull(timeout=1.0)
            assert p is not None and p["epoch"] == 2
            session.ack(epoch=2, pts=p["pts"])
            if not p["listening"]:
                saw_turn2_speech = True
                break
        assert saw_turn2_speech

        e3 = session.interrupt()
        assert e3 == 3
        p3 = session.pull(timeout=1.0)
        assert p3 is not None and p3["epoch"] == 3 and p3["pts"] == 0 and p3["listening"] is True
        session.ack(epoch=3, pts=0)

        # 4. Epoch 4: complete turn 3 cleanly to EOF
        e4 = session.speak(text="final turn")
        assert e4 == 4
        buf3 = bytearray()
        post3_listen = 0
        expected_pts = 0
        for _ in range(30):
            p = session.pull(timeout=1.0)
            assert p is not None and p["epoch"] == 4 and p["pts"] == expected_pts
            expected_pts += SAMPLES_PER_TICK
            session.ack(epoch=4, pts=p["pts"])
            if not p["listening"]:
                buf3.extend(p["pcm"][: p["valid_samples"] * 2])
            elif len(buf3) == len(pcm3) and session.telemetry().eof_count >= 2:
                post3_listen += 1
                if post3_listen >= 2:
                    break
        assert bytes(buf3) == pcm3
        assert post3_listen >= 2

        # Give voice worker a moment to confirm no overlap ever occurred.
        time.sleep(0.01)
        assert voice.max_concurrent_streams == 1
        assert not voice.concurrency_violation
        assert not motion.concurrency_violation
        assert not renderer.concurrency_violation
        tel = session.telemetry()
        assert tel.speak_count == 3
        assert tel.interrupt_count == 1
        assert tel.eof_count == 2
        assert tel.errors_count == 0
