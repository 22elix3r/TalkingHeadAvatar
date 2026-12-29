"""Loopback HTTP + binary WebSocket integration tests using injected FakeSessions (CPU-only)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import threading
import time
from typing import Any

import aiohttp
import pytest

from v3.eval.schema import read_jsonl, validate_trace_events
from v3.live_browser.protocol import SAMPLES_PER_TICK, decode_tick_frame
from v3.live_browser.server import LiveBrowserConfig, LiveBrowserServer
from v3.tests.live_browser.fakes import FakeSession


async def _recv_until(
    ws: aiohttp.ClientWebSocketResponse,
    predicate: Any,
    *,
    timeout: float = 3.0,
) -> tuple[Any, list[Any]]:
    seen: list[Any] = []
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AssertionError(f"Timed out waiting for WS message; saw {len(seen)} messages: {seen[-5:]}")
        msg = await ws.receive(timeout=remaining)
        if msg.type == aiohttp.WSMsgType.TEXT:
            item: Any = ("json", msg.json())
        elif msg.type == aiohttp.WSMsgType.BINARY:
            item = ("bin", decode_tick_frame(msg.data))
        else:
            raise AssertionError(f"Unexpected WS message type: {msg.type} ({msg.data!r})")
        seen.append(item)
        if predicate(item):
            return item, seen


def test_http_static_security_headers_and_no_mic_or_external_assets() -> None:
    async def _run() -> None:
        server = LiveBrowserServer(
            LiveBrowserConfig(host="127.0.0.1", port=0),
            session_factory=lambda: FakeSession(),
        )
        await server.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.get(f"{server.base_url}/") as resp:
                    assert resp.status == 200
                    assert resp.headers["X-Content-Type-Options"] == "nosniff"
                    csp = resp.headers["Content-Security-Policy"]
                    assert "default-src 'self'" in csp
                    assert "object-src 'none'" in csp
                    html = await resp.text()
                    assert "AI research preview" in html
                    assert "http://" not in html and "https://" not in html
                    assert "getUserMedia" not in html

                for asset in ("styles.css", "app.js", "playout_core.js", "worklet_processor.js"):
                    async with client.get(f"{server.base_url}/static/{asset}") as resp:
                        assert resp.status == 200
                        body = await resp.text()
                        assert "getUserMedia" not in body
                        assert "https://" not in body

                async with client.get(f"{server.base_url}/static/does_not_exist.js") as resp:
                    assert resp.status == 404

                async with client.get(f"{server.base_url}/health") as resp:
                    assert resp.status == 200
                    data = await resp.json()
                    assert data["ok"] is True
                    assert data["loopback_only"] is True
                    assert data["busy"] is False
        finally:
            await server.stop()

    asyncio.run(_run())


def test_origin_enforcement_and_single_client_lock() -> None:
    async def _run() -> None:
        created: list[FakeSession] = []

        def factory() -> FakeSession:
            s = FakeSession()
            created.append(s)
            return s

        server = LiveBrowserServer(LiveBrowserConfig(host="127.0.0.1", port=0), session_factory=factory)
        await server.start()
        try:
            ws_url = f"ws://127.0.0.1:{server.bound_port}/ws"
            good_origin = f"http://127.0.0.1:{server.bound_port}"

            async with aiohttp.ClientSession() as client:
                # Missing Origin -> 403
                async with client.get(ws_url) as resp:
                    assert resp.status == 403

                # Cross-origin -> 403
                async with client.get(ws_url, headers={"Origin": "http://evil.example:8765"}) as resp:
                    assert resp.status == 403

                # Wrong loopback port -> 403
                async with client.get(
                    ws_url, headers={"Origin": f"http://127.0.0.1:{server.bound_port + 1}"}
                ) as resp:
                    assert resp.status == 403

                # First valid client connects (no session created until user gesture 'start')
                async with client.ws_connect(ws_url, headers={"Origin": good_origin}) as ws1:
                    ready_item, _ = await _recv_until(
                        ws1, lambda it: it[0] == "json" and it[1].get("type") == "ready"
                    )
                    assert ready_item[1]["sample_rate"] == 48000
                    assert len(created) == 0

                    # Status shows busy
                    async with client.get(f"{server.base_url}/api/status") as resp:
                        assert (await resp.json())["busy"] is True

                    # Second valid-origin client rejected with 409 Conflict
                    async with client.get(ws_url, headers={"Origin": good_origin}) as resp:
                        assert resp.status == 409
                        assert (await resp.json())["code"] == "client_busy"

                # After disconnect, slot is freed and next client connects cleanly
                await asyncio.sleep(0.05)
                async with client.ws_connect(ws_url, headers={"Origin": good_origin}) as ws2:
                    ready_item, _ = await _recv_until(
                        ws2, lambda it: it[0] == "json" and it[1].get("type") == "ready"
                    )
                    assert ready_item[1]["type"] == "ready"
        finally:
            await server.stop()

    asyncio.run(_run())


def test_bounded_unacked_window_and_ack_resumption() -> None:
    async def _run() -> None:
        fake = FakeSession(tick_interval_s=0.001)
        server = LiveBrowserServer(
            LiveBrowserConfig(host="127.0.0.1", port=0, max_unacked_ticks=4),
            session_factory=lambda: fake,
        )
        await server.start()
        try:
            ws_url = f"ws://127.0.0.1:{server.bound_port}/ws"
            origin = f"http://127.0.0.1:{server.bound_port}"
            async with aiohttp.ClientSession() as client:
                async with client.ws_connect(ws_url, headers={"Origin": origin}) as ws:
                    await _recv_until(ws, lambda it: it[0] == "json" and it[1].get("type") == "ready")
                    await ws.send_json({"type": "start"})
                    await _recv_until(ws, lambda it: it[0] == "json" and it[1].get("type") == "started")

                    # Receive exactly 4 ticks without acking.
                    received = []
                    for _ in range(4):
                        (_, pkt), _ = await _recv_until(ws, lambda it: it[0] == "bin")
                        received.append(pkt)
                    assert [p.pts for p in received] == [0, 1600, 3200, 4800]
                    assert all(p.epoch == 0 and p.listening is True for p in received)

                    # No 5th binary tick should arrive while unacked lead == 4.
                    with pytest.raises(asyncio.TimeoutError):
                        while True:
                            msg = await ws.receive(timeout=0.15)
                            if msg.type == aiohttp.WSMsgType.BINARY:
                                raise AssertionError("Exceeded max_unacked_ticks=4 without ack!")

                    # Ack ticks up to pts=1600 -> frees 2 slots -> receives pts=6400 and 8000.
                    await ws.send_json({"type": "ack", "epoch": 0, "pts": 1600})
                    (_, p4), _ = await _recv_until(ws, lambda it: it[0] == "bin")
                    (_, p5), _ = await _recv_until(ws, lambda it: it[0] == "bin")
                    assert p4.pts == 6400
                    assert p5.pts == 8000

                    await asyncio.sleep(0.05)
                    assert (0, 1600) in fake.acks
        finally:
            await server.stop()
        assert fake.closed is True

    asyncio.run(_run())


def test_speak_interrupt_replacement_zero_stale_frames_and_trace_validation(tmp_path: Path) -> None:
    async def _run() -> None:
        trace_path = tmp_path / "e2e_trace.jsonl"
        secret_line_1 = "PRIVATE_LINE_ALPHA_42"
        secret_line_2 = "PRIVATE_LINE_BETA_99"
        fake = FakeSession(
            tick_interval_s=0.002,
            speech_ticks_per_turn=3,
            tail_valid_samples=700,
            inject_stale_tick_on_interrupt=True,
        )
        server = LiveBrowserServer(
            LiveBrowserConfig(
                host="127.0.0.1",
                port=0,
                max_unacked_ticks=6,
                trace_out=trace_path,
            ),
            session_factory=lambda: fake,
        )
        await server.start()
        try:
            ws_url = f"ws://127.0.0.1:{server.bound_port}/ws"
            origin = f"http://127.0.0.1:{server.bound_port}"
            async with aiohttp.ClientSession() as client:
                async with client.ws_connect(ws_url, headers={"Origin": origin}) as ws:
                    await _recv_until(ws, lambda it: it[0] == "json" and it[1].get("type") == "ready")
                    await ws.send_json({"type": "start"})
                    await _recv_until(ws, lambda it: it[0] == "json" and it[1].get("type") == "started")

                    # Get first listening tick in epoch 0 and ack it
                    (_, t0), _ = await _recv_until(ws, lambda it: it[0] == "bin")
                    assert t0.epoch == 0 and t0.pts == 0 and t0.listening is True
                    await ws.send_json({"type": "ack", "epoch": 0, "pts": 0})

                    # Speak turn 1 -> epoch 1
                    await ws.send_json({"type": "speak", "text": secret_line_1, "client_seq": 1})
                    (_, ep1), seen_before_ep1 = await _recv_until(
                        ws, lambda it: it[0] == "json" and it[1].get("type") == "epoch"
                    )
                    assert ep1["epoch"] == 1
                    assert ep1["reason"] == "speak"
                    assert ep1["client_seq"] == 1
                    # No epoch-1 binary tick may have arrived BEFORE JSON epoch=1
                    for kind, payload in seen_before_ep1:
                        if kind == "bin":
                            assert payload.epoch < 1

                    # Receive first speaking tick of epoch 1
                    (_, sp0), _ = await _recv_until(ws, lambda it: it[0] == "bin")
                    assert sp0.epoch == 1
                    assert sp0.pts == 0
                    assert sp0.listening is False
                    assert sp0.valid_samples == SAMPLES_PER_TICK

                    # Immediately interrupt (FakeSession injects a racing stale epoch-1 tick!)
                    await ws.send_json({"type": "interrupt", "client_seq": 2})
                    (_, ep2), _ = await _recv_until(
                        ws, lambda it: it[0] == "json" and it[1].get("type") == "epoch"
                    )
                    assert ep2["epoch"] == 2
                    assert ep2["reason"] == "interrupt"

                    # Send a stale ack from epoch 1 — must be rejected and never forwarded
                    await ws.send_json({"type": "ack", "epoch": 1, "pts": 0})

                    # Next binary ticks MUST strictly be epoch 2 starting at pts 0 (zero stale epoch 1!)
                    (_, res0), _ = await _recv_until(ws, lambda it: it[0] == "bin")
                    (_, res1), _ = await _recv_until(ws, lambda it: it[0] == "bin")
                    assert res0.epoch == 2 and res0.pts == 0 and res0.listening is True
                    assert res1.epoch == 2 and res1.pts == 1600 and res1.listening is True

                    # Immediate replacement speech -> epoch 3 (3 speech ticks ending in tail=700, then listening)
                    await ws.send_json({"type": "speak", "text": secret_line_2, "client_seq": 3})
                    (_, ep3), _ = await _recv_until(
                        ws, lambda it: it[0] == "json" and it[1].get("type") == "epoch"
                    )
                    assert ep3["epoch"] == 3

                    ep3_ticks = []
                    for _ in range(4):
                        (_, p), _ = await _recv_until(ws, lambda it: it[0] == "bin")
                        assert p.epoch == 3
                        ep3_ticks.append(p)
                    assert [p.pts for p in ep3_ticks] == [0, 1600, 3200, 4800]
                    assert [p.listening for p in ep3_ticks] == [False, False, False, True]
                    assert [p.valid_samples for p in ep3_ticks] == [1600, 1600, 700, 0]

                    await ws.send_json({"type": "ack", "epoch": 3, "pts": 3200})
                    await ws.send_json({"type": "end"})
                    await _recv_until(ws, lambda it: it[0] == "json" and it[1].get("type") == "ended")

            assert (1, 0) not in fake.acks
            assert (3, 3200) in fake.acks
            assert fake.spoken_texts == [secret_line_1, secret_line_2]
            assert fake.interrupt_count == 1
        finally:
            await server.stop()

        raw_trace = trace_path.read_text(encoding="utf-8")
        assert secret_line_1 not in raw_trace
        assert secret_line_2 not in raw_trace
        result = validate_trace_events(read_jsonl(trace_path))
        assert result.ok, f"Trace failed R0 validation: {result.issues}"

    asyncio.run(_run())


def test_non_blocking_event_loop_and_disconnect_during_start() -> None:
    async def _run() -> None:
        start_entered = threading.Event()
        unblock_start = threading.Event()
        fake = FakeSession(
            block_start_event=unblock_start,
            start_entered_event=start_entered,
        )
        server = LiveBrowserServer(
            LiveBrowserConfig(host="127.0.0.1", port=0),
            session_factory=lambda: fake,
        )
        await server.start()
        try:
            ws_url = f"ws://127.0.0.1:{server.bound_port}/ws"
            origin = f"http://127.0.0.1:{server.bound_port}"
            async with aiohttp.ClientSession() as client:
                ws = await client.ws_connect(ws_url, headers={"Origin": origin})
                await _recv_until(ws, lambda it: it[0] == "json" and it[1].get("type") == "ready")
                await ws.send_json({"type": "start"})

                # Wait until worker thread is actually blocked inside session.start()
                assert await asyncio.to_thread(start_entered.wait, 2.0)

                # Event loop MUST remain responsive to /health while session.start() blocks!
                t0 = time.monotonic()
                async with client.get(f"{server.base_url}/health") as resp:
                    assert resp.status == 200
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                assert elapsed_ms < 100.0, f"Event loop blocked for {elapsed_ms:.1f} ms"

                # Disconnect abruptly while session.start() is still blocked
                await ws.close()
                await asyncio.sleep(0.05)
                unblock_start.set()

                # Wait briefly for cleanup callback to finish closing the started session
                deadline = time.monotonic() + 2.0
                while not fake.closed and time.monotonic() < deadline:
                    await asyncio.sleep(0.02)
                assert fake.closed is True
                assert fake.close_count == 1
        finally:
            unblock_start.set()
            await server.stop()

    asyncio.run(_run())


def test_provider_errors_surface_cleanly_and_allow_recovery() -> None:
    async def _run() -> None:
        attempts = {"count": 0}

        def factory() -> FakeSession:
            attempts["count"] += 1
            if attempts["count"] == 1:
                return FakeSession(fail_on={"start": RuntimeError("weights missing")})
            return FakeSession(fail_on={"speak": RuntimeError("tts crashed")})

        server = LiveBrowserServer(LiveBrowserConfig(host="127.0.0.1", port=0), session_factory=factory)
        await server.start()
        try:
            ws_url = f"ws://127.0.0.1:{server.bound_port}/ws"
            origin = f"http://127.0.0.1:{server.bound_port}"
            async with aiohttp.ClientSession() as client:
                async with client.ws_connect(ws_url, headers={"Origin": origin}) as ws:
                    await _recv_until(ws, lambda it: it[0] == "json" and it[1].get("type") == "ready")

                    # Attempt 1: start fails cleanly with structured error
                    await ws.send_json({"type": "start"})
                    (_, err1), _ = await _recv_until(
                        ws, lambda it: it[0] == "json" and it[1].get("type") == "error"
                    )
                    assert err1["code"] == "session_start_failed"
                    assert "weights missing" in err1["message"]

                    # Attempt 2: recover on same WS, start succeeds, then speak fails cleanly
                    await ws.send_json({"type": "start"})
                    await _recv_until(ws, lambda it: it[0] == "json" and it[1].get("type") == "started")
                    await ws.send_json({"type": "speak", "text": "hello", "client_seq": 1})
                    (_, err2), _ = await _recv_until(
                        ws, lambda it: it[0] == "json" and it[1].get("type") == "error"
                    )
                    assert err2["code"] == "provider_error"
                    assert err2["stage"] == "speak"
                    assert "tts crashed" in err2["message"]
        finally:
            await server.stop()

    asyncio.run(_run())


def test_rapid_replacement_speak_fences_intermediate_epoch() -> None:
    async def _run() -> None:
        fake = FakeSession(speak_delay_s=0.04, tick_interval_s=0.002, speech_ticks_per_turn=3)
        server = LiveBrowserServer(
            LiveBrowserConfig(host="127.0.0.1", port=0, max_unacked_ticks=6),
            session_factory=lambda: fake,
        )
        await server.start()
        try:
            ws_url = f"ws://127.0.0.1:{server.bound_port}/ws"
            origin = f"http://127.0.0.1:{server.bound_port}"
            async with aiohttp.ClientSession() as client:
                async with client.ws_connect(ws_url, headers={"Origin": origin}) as ws:
                    await _recv_until(ws, lambda it: it[0] == "json" and it[1].get("type") == "ready")
                    await ws.send_json({"type": "start"})
                    await _recv_until(ws, lambda it: it[0] == "json" and it[1].get("type") == "started")
                    await _recv_until(ws, lambda it: it[0] == "bin")

                    # Send speak #1, then immediately send replacement speak #2 while #1 is in flight!
                    await ws.send_json({"type": "speak", "text": "first line", "client_seq": 1})
                    await asyncio.sleep(0.01)
                    await ws.send_json({"type": "speak", "text": "replacement line", "client_seq": 2})

                    # Collect messages until epoch 2 is confirmed and its first binary tick arrives.
                    (_, ep2), seen = await _recv_until(
                        ws, lambda it: it[0] == "json" and it[1].get("type") == "epoch" and it[1].get("epoch") == 2
                    )
                    assert ep2["client_seq"] == 2
                    # Because speak #2 prefenced before speak #1 completed, ZERO epoch-1 binary ticks leaked!
                    assert not any(k == "bin" and p.epoch == 1 for k, p in seen)

                    (_, first_ep2), _ = await _recv_until(ws, lambda it: it[0] == "bin")
                    assert first_ep2.epoch == 2
                    assert first_ep2.pts == 0
                    assert first_ep2.listening is False
        finally:
            await server.stop()

    asyncio.run(_run())


def test_malformed_tick_and_end_during_start_abort() -> None:
    async def _run() -> None:
        # Part 1: user sends 'end' while session.start() is blocked -> never emits 'started', closes cleanly
        start_entered = threading.Event()
        unblock_start = threading.Event()
        fake1 = FakeSession(block_start_event=unblock_start, start_entered_event=start_entered)
        # Part 2: malformed tick from Session.pull() surfaces error cleanly
        fake2 = FakeSession(return_malformed_tick=True, tick_interval_s=0.001)
        sessions = iter([fake1, fake2])

        server = LiveBrowserServer(
            LiveBrowserConfig(host="127.0.0.1", port=0),
            session_factory=lambda: next(sessions),
        )
        await server.start()
        try:
            ws_url = f"ws://127.0.0.1:{server.bound_port}/ws"
            origin = f"http://127.0.0.1:{server.bound_port}"
            async with aiohttp.ClientSession() as client:
                async with client.ws_connect(ws_url, headers={"Origin": origin}) as ws:
                    await _recv_until(ws, lambda it: it[0] == "json" and it[1].get("type") == "ready")
                    await ws.send_json({"type": "start"})
                    assert await asyncio.to_thread(start_entered.wait, 2.0)

                    await ws.send_json({"type": "end"})
                    unblock_start.set()
                    (_, ended), seen = await _recv_until(
                        ws, lambda it: it[0] == "json" and it[1].get("type") == "ended"
                    )
                    assert ended["type"] == "ended"
                    assert not any(k == "json" and p.get("type") == "started" for k, p in seen)
                    assert fake1.closed is True

                    # Part 2: start second session whose pull() returns malformed tick
                    await ws.send_json({"type": "start"})
                    await _recv_until(ws, lambda it: it[0] == "json" and it[1].get("type") == "started")
                    (_, err), _ = await _recv_until(
                        ws, lambda it: it[0] == "json" and it[1].get("type") == "error"
                    )
                    assert err["code"] == "provider_error"
                    assert err["stage"] == "pull"
                    assert "missing required keys" in err["message"]
        finally:
            unblock_start.set()
            await server.stop()

    asyncio.run(_run())


def test_client_playout_error_teardown_and_recovery_without_fake_acks(tmp_path: Path) -> None:
    async def _run() -> None:
        trace_path = tmp_path / "playout_error_trace.jsonl"
        sessions = [FakeSession(tick_interval_s=0.001), FakeSession(tick_interval_s=0.001)]
        idx = {"n": 0}

        def factory() -> FakeSession:
            s = sessions[idx["n"]]
            idx["n"] += 1
            return s

        server = LiveBrowserServer(
            LiveBrowserConfig(
                host="127.0.0.1",
                port=0,
                max_unacked_ticks=6,
                trace_out=trace_path,
            ),
            session_factory=factory,
        )
        await server.start()
        try:
            ws_url = f"ws://127.0.0.1:{server.bound_port}/ws"
            origin = f"http://127.0.0.1:{server.bound_port}"
            async with aiohttp.ClientSession() as client:
                async with client.ws_connect(ws_url, headers={"Origin": origin}) as ws:
                    await _recv_until(ws, lambda it: it[0] == "json" and it[1].get("type") == "ready")
                    await ws.send_json({"type": "start"})
                    await _recv_until(ws, lambda it: it[0] == "json" and it[1].get("type") == "started")

                    # Fill the full 6-tick unacked window without sending any fake presentation acks.
                    received = []
                    for _ in range(6):
                        (_, pkt), _ = await _recv_until(ws, lambda it: it[0] == "bin")
                        received.append(pkt)
                    assert len(received) == 6

                    # Client reports terminal decode failure and ends the stalled session.
                    await ws.send_json(
                        {
                            "type": "client_event",
                            "event": "playout_error",
                            "epoch": 0,
                            "pts": received[-1].pts,
                            "queued_audio_ms": 0.0,
                            "played_sample": 9600,
                        }
                    )
                    await ws.send_json({"type": "end"})
                    await _recv_until(ws, lambda it: it[0] == "json" and it[1].get("type") == "ended")

                # First session was cleanly closed with zero fake acks.
                assert sessions[0].closed is True
                assert sessions[0].acks == []

                # Reconnect (Retry) starts a fresh healthy session cleanly.
                await asyncio.sleep(0.05)
                async with client.ws_connect(ws_url, headers={"Origin": origin}) as ws2:
                    await _recv_until(ws2, lambda it: it[0] == "json" and it[1].get("type") == "ready")
                    await ws2.send_json({"type": "start"})
                    await _recv_until(ws2, lambda it: it[0] == "json" and it[1].get("type") == "started")
                    (_, pkt0), _ = await _recv_until(ws2, lambda it: it[0] == "bin")
                    assert pkt0.epoch == 0 and pkt0.pts == 0
                    await ws2.send_json({"type": "ack", "epoch": 0, "pts": 0})
                    await ws2.send_json({"type": "end"})
                    await _recv_until(ws2, lambda it: it[0] == "json" and it[1].get("type") == "ended")
        finally:
            await server.stop()

        rows = read_jsonl(trace_path)
        assert any(r.get("event") == "client.playout_error" and r.get("outcome") == "error" for r in rows)
        result = validate_trace_events(rows)
        assert result.ok, f"Trace failed R0 validation: {result.issues}"

    asyncio.run(_run())
