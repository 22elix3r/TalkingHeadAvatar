"""Integration-style CPU tests for continuous listening, pacing, TTS buffering, EOF, and underruns."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from v3.live_session import (
    BYTES_PER_TICK,
    SAMPLES_PER_TICK,
    SILENCE_TICK_PCM,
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

EXPECTED_PACKET_KEYS = {"epoch", "pts", "pcm", "jpeg", "listening", "valid_samples"}


def _pull_and_ack(session: Session, *, timeout: float = 1.0) -> dict:
    pkt = session.pull(timeout=timeout)
    assert pkt is not None, "Timed out waiting for tick packet"
    assert set(pkt.keys()) == EXPECTED_PACKET_KEYS
    assert len(pkt["pcm"]) == BYTES_PER_TICK
    assert 0 <= pkt["valid_samples"] <= SAMPLES_PER_TICK
    # Any trailing bytes past valid_samples must be exact zero padding.
    pad_start = pkt["valid_samples"] * 2
    assert pkt["pcm"][pad_start:] == b"\x00" * (BYTES_PER_TICK - pad_start)
    session.ack(epoch=pkt["epoch"], pts=pkt["pts"])
    return pkt


def test_continuous_real_30hz_listening_pacing() -> None:
    """Default tick_period_s=None paces continuous epoch-0 listening at real 30 Hz."""
    voice = FakeVoice()
    motion = FakeMotion()
    renderer = FakeRenderer()
    with Session(
        voice=voice,
        motion=motion,
        renderer=renderer,
        config=SessionConfig(trace_kind="synthetic"),
    ) as session:
        session.start()
        t0 = time.monotonic()
        packets = [_pull_and_ack(session, timeout=1.0) for _ in range(6)]
        elapsed_s = time.monotonic() - t0

        assert [p["epoch"] for p in packets] == [0] * 6
        assert [p["pts"] for p in packets] == [i * SAMPLES_PER_TICK for i in range(6)]
        assert all(p["listening"] is True for p in packets)
        assert all(p["valid_samples"] == 0 for p in packets)
        assert all(p["pcm"] == SILENCE_TICK_PCM for p in packets)
        # 6 ticks span 5 full 33.33 ms intervals (~166.7 ms); allow generous CI slack.
        assert elapsed_s >= 0.13, f"Expected real 30 Hz pacing, finished too fast ({elapsed_s:.4f}s)"
        assert elapsed_s < 0.80, f"Real 30 Hz pacing stalled unexpectedly ({elapsed_s:.4f}s)"

    assert not motion.concurrency_violation
    assert not renderer.concurrency_violation


@pytest.mark.parametrize(
    ("total_samples", "chunk_sizes_bytes", "expected_valid_sequence"),
    [
        # Short utterance < 1 tick: 500 samples split across odd byte boundaries + empty chunks.
        (500, [0, 1, 333, 0, 666], [500]),
        # Exact 1 tick (1600 samples) split irregularly.
        (1_600, [111, 1_089, 2_000], [1_600]),
        # Exact 3 ticks (4800 samples) split into 480-sample (960-byte) chunks.
        (4_800, [960] * 10, [1_600, 1_600, 1_600]),
        # Non-multiple partial tail: 2 * 1600 + 337 = 3537 samples across odd byte boundaries.
        (3_537, [777, 1_999, 0, 2_501, 1_797], [1_600, 1_600, 337]),
        # Empty 0-sample utterance: immediate EOF, zero speaking ticks.
        (0, [b""], []),
    ],
)
def test_sample_exact_buffering_irregular_chunks_and_eof_tails(
    total_samples: int,
    chunk_sizes_bytes: list[Any],
    expected_valid_sequence: list[int],
) -> None:
    expected_pcm = make_pcm_pattern(total_samples, epoch_tag=1)
    chunks: list[bytes] = []
    if total_samples == 0:
        chunks = [b""]
    else:
        cursor = 0
        for sz in chunk_sizes_bytes:
            chunks.append(expected_pcm[cursor : cursor + sz])
            cursor += sz
        assert cursor == len(expected_pcm)

    voice = FakeVoice(scripts=[VoiceScript(chunks=chunks)])
    motion = FakeMotion()
    renderer = FakeRenderer()

    with Session(
        voice=voice,
        motion=motion,
        renderer=renderer,
        config=SessionConfig(tick_period_s=0.002, trace_kind="synthetic"),
    ) as session:
        session.start()
        # Verify initial listening tick.
        p0 = _pull_and_ack(session)
        assert p0["epoch"] == 0 and p0["pts"] == 0 and p0["listening"] is True

        epoch = session.speak(text="sample exact eof")
        assert epoch == 1

        speech_packets: list[dict] = []
        post_eof_listening = 0
        expected_pts = 0

        for _ in range(40):
            pkt = _pull_and_ack(session)
            assert pkt["epoch"] == 1
            assert pkt["pts"] == expected_pts
            expected_pts += SAMPLES_PER_TICK

            frame_meta = decode_fake_jpeg(pkt["jpeg"])
            assert frame_meta["epoch"] == 1
            assert frame_meta["pts"] == pkt["pts"]

            if not pkt["listening"]:
                speech_packets.append(pkt)
                post_eof_listening = 0
            elif session.telemetry().eof_count >= 1:
                post_eof_listening += 1
                if post_eof_listening >= 3:
                    break

        assert [p["valid_samples"] for p in speech_packets] == expected_valid_sequence
        reconstructed = b"".join(p["pcm"][: p["valid_samples"] * 2] for p in speech_packets)
        assert reconstructed == expected_pcm
        assert post_eof_listening >= 3

        tel = session.telemetry()
        assert tel.eof_count == 1
        assert tel.speech_samples_received == total_samples
        assert tel.speech_samples_emitted == total_samples
        expected_pad = (
            (SAMPLES_PER_TICK - (total_samples % SAMPLES_PER_TICK)) % SAMPLES_PER_TICK
            if total_samples > 0
            else 0
        )
        assert tel.padding_samples_emitted == expected_pad
        assert tel.underrun_count == 0


def test_startup_lead_gate_waits_until_threshold_or_short_eof() -> None:
    """With startup_lead_samples=4800 (3 ticks), waits for 3 ticks before speaking, or flushes early on short EOF."""
    gate_second_chunk = threading.Event()
    pcm_long = make_pcm_pattern(4_800, epoch_tag=1)
    pcm_short = make_pcm_pattern(900, epoch_tag=2)

    voice = FakeVoice(
        scripts=[
            VoiceScript(
                chunks=[pcm_long[:3_200], pcm_long[3_200:]],  # 1600 samples, then 3200 more
                gates_before_chunk={1: gate_second_chunk},
            ),
            VoiceScript(chunks=[pcm_short]),
        ]
    )
    motion = FakeMotion()
    renderer = FakeRenderer()

    with Session(
        voice=voice,
        motion=motion,
        renderer=renderer,
        config=SessionConfig(
            startup_lead_samples=4_800,
            tick_period_s=0.004,
            trace_kind="synthetic",
        ),
    ) as session:
        session.start()
        _pull_and_ack(session)

        e1 = session.speak(text="needs lead")
        assert e1 == 1
        # Wait until first 1600 samples are buffered (below 4800 startup lead).
        deadline = time.monotonic() + 1.0
        while session.telemetry().pcm_buffer_samples < 1_600 and time.monotonic() < deadline:
            time.sleep(0.002)
        assert session.telemetry().pcm_buffer_samples == 1_600

        # Ticks must remain listening while below startup lead (zero underruns!).
        for _ in range(3):
            pkt = _pull_and_ack(session)
            assert pkt["epoch"] == 1
            assert pkt["listening"] is True
            assert pkt["valid_samples"] == 0
        assert session.telemetry().underrun_count == 0

        # Release remaining 3200 samples -> reaches 4800 lead and speaks continuously.
        gate_second_chunk.set()
        spoken = bytearray()
        for _ in range(25):
            pkt = _pull_and_ack(session)
            if not pkt["listening"]:
                spoken.extend(pkt["pcm"][: pkt["valid_samples"] * 2])
            elif len(spoken) == len(pcm_long) and session.telemetry().eof_count >= 1:
                break
        assert bytes(spoken) == pcm_long
        assert session.telemetry().underrun_count == 0

        # Short utterance (900 samples < 4800 startup lead) flushes immediately on EOF!
        e2 = session.speak(text="short")
        assert e2 == 2
        short_spoken = bytearray()
        for _ in range(20):
            pkt = _pull_and_ack(session)
            if not pkt["listening"]:
                short_spoken.extend(pkt["pcm"][: pkt["valid_samples"] * 2])
            elif len(short_spoken) == len(pcm_short) and session.telemetry().eof_count >= 2:
                break
        assert bytes(short_spoken) == pcm_short


def test_mid_utterance_slow_tts_underrun_surfaces_without_speech_loss() -> None:
    """Mid-utterance starvation emits starvation silence, surfaces telemetry/events, and loses 0 samples."""
    # Tick 1 (1600 samples) + partial 500 samples arrive first; remaining 1900 samples stall behind gate.
    total_pcm = make_pcm_pattern(4_000, epoch_tag=1)
    gate_resume = threading.Event()
    events: list[dict] = []

    voice = FakeVoice(
        scripts=[
            VoiceScript(
                chunks=[
                    total_pcm[: 2_100 * 2],  # 1600 full + 500 partial
                    total_pcm[2_100 * 2 :],  # remaining 1900 samples (total 4000 = 1600+1600+800)
                ],
                gates_before_chunk={1: gate_resume},
            )
        ]
    )
    motion = FakeMotion()
    renderer = FakeRenderer()

    with Session(
        voice=voice,
        motion=motion,
        renderer=renderer,
        config=SessionConfig(
            tick_period_s=0.003,
            trace_kind="synthetic",
            on_event=events.append,
        ),
    ) as session:
        session.start()
        _pull_and_ack(session)

        e1 = session.speak(text="slow mid stream")
        assert e1 == 1

        reconstructed = bytearray()
        underrun_packets = 0
        for _ in range(30):
            pkt = _pull_and_ack(session)
            assert pkt["epoch"] == 1
            if not pkt["listening"]:
                if pkt["valid_samples"] == 0:
                    underrun_packets += 1
                    assert pkt["pcm"] == SILENCE_TICK_PCM
                    if underrun_packets == 2:
                        # Release remaining audio after observing real starvation ticks.
                        gate_resume.set()
                else:
                    reconstructed.extend(pkt["pcm"][: pkt["valid_samples"] * 2])
            elif len(reconstructed) == len(total_pcm) and session.telemetry().eof_count >= 1:
                break

        assert underrun_packets >= 2
        assert bytes(reconstructed) == total_pcm

        tel = session.telemetry()
        assert tel.underrun_count == underrun_packets
        assert tel.underrun_samples == underrun_packets * SAMPLES_PER_TICK
        assert tel.last_underrun is not None
        assert tel.last_underrun.epoch == 1
        assert tel.last_underrun.buffered_samples == 500
        assert tel.speech_samples_emitted == 4_000
        assert tel.padding_samples_emitted == 800

    starvation_events = [ev for ev in events if ev["event"] == "media.starvation"]
    assert len(starvation_events) == underrun_packets
    assert all(ev["outcome"] == "starvation" and ev["kind"] == "starvation" for ev in starvation_events)


def test_pcm_sample_queue_cap_applies_backpressure_without_dropping_speech() -> None:
    """Fast TTS dumping a giant chunk exceeding max_pcm_queue_samples blocks cleanly and loses 0 samples."""
    total_samples = 12_800  # 8 full ticks
    giant_pcm = make_pcm_pattern(total_samples, epoch_tag=1)
    cap_samples = 3_200  # 2 ticks cap

    voice = FakeVoice(scripts=[VoiceScript(chunks=[giant_pcm])])
    motion = FakeMotion()
    renderer = FakeRenderer()

    with Session(
        voice=voice,
        motion=motion,
        renderer=renderer,
        config=SessionConfig(
            max_pcm_queue_samples=cap_samples,
            tick_period_s=0.004,
            trace_kind="synthetic",
        ),
    ) as session:
        session.start()
        _pull_and_ack(session)

        e1 = session.speak(text="giant burst")
        assert e1 == 1

        spoken = bytearray()
        for _ in range(30):
            pkt = _pull_and_ack(session)
            if not pkt["listening"]:
                spoken.extend(pkt["pcm"][: pkt["valid_samples"] * 2])
            elif len(spoken) == len(giant_pcm) and session.telemetry().eof_count >= 1:
                break

        assert bytes(spoken) == giant_pcm
        tel = session.telemetry()
        assert tel.max_pcm_buffer_samples_observed <= cap_samples
        assert tel.pcm_backpressure_wait_count >= 1
        assert tel.speech_samples_emitted == total_samples
        assert tel.eof_count == 1


def test_pull_zero_timeout_nonblocking_poll() -> None:
    """pull(timeout=0.0) returns immediately with None when empty or a packet when queued."""
    gate_enter = threading.Event()
    gate_release = threading.Event()
    with Session(
        voice=FakeVoice(),
        motion=FakeMotion(),
        renderer=FakeRenderer(
            gate_on_epoch=0,
            gate_on_pts=0,
            on_gate_enter=gate_enter,
            gate_release=gate_release,
        ),
        config=SessionConfig(tick_period_s=0.0, trace_kind="synthetic"),
    ) as session:
        session.start()
        assert gate_enter.wait(timeout=1.0)
        t0 = time.monotonic()
        assert session.pull(timeout=0.0) is None
        assert (time.monotonic() - t0) < 0.05

        gate_release.set()
        deadline = time.monotonic() + 1.0
        pkt = None
        while pkt is None and time.monotonic() < deadline:
            pkt = session.pull(timeout=0.0)
            if pkt is None:
                time.sleep(0.002)
        assert pkt is not None and pkt["epoch"] == 0 and pkt["pts"] == 0
