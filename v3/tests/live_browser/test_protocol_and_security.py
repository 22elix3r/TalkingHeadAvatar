"""Unit tests for binary wire protocol, loopback/origin security, and privacy-safe telemetry."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import pytest

from v3.eval.schema import read_jsonl, validate_trace_events
from v3.live_browser.protocol import (
    MAX_JPEG_BYTES,
    MAX_TEXT_CHARS,
    PCM_BYTES_PER_TICK,
    SAMPLES_PER_TICK,
    TICK_HEADER_LEN,
    ProtocolError,
    TickPacket,
    decode_tick_frame,
    encode_tick_frame,
    is_allowed_origin,
    validate_client_message,
    validate_loopback_host,
    validate_tick_dict,
)
from v3.live_browser.telemetry import SessionTelemetry


def test_binary_tick_roundtrip_listening_and_speech() -> None:
    pcm = struct.pack("<h", 1234) * SAMPLES_PER_TICK
    jpeg = b"\xff\xd8\xff\xe0test-jpeg\xff\xd9"

    pkt = TickPacket(
        epoch=3,
        pts=(1 << 33) + 1600,  # > uint32, still JS-safe
        pcm=pcm,
        jpeg=jpeg,
        listening=False,
        valid_samples=777,
        server_seq=42,
    )
    raw = encode_tick_frame(pkt)
    assert len(raw) == TICK_HEADER_LEN + PCM_BYTES_PER_TICK + len(jpeg)

    decoded = decode_tick_frame(raw)
    assert decoded == pkt

    listen_pkt = TickPacket(
        epoch=0,
        pts=0,
        pcm=b"\x00" * PCM_BYTES_PER_TICK,
        jpeg=b"\xff\xd8A\xff\xd9",
        listening=True,
        valid_samples=0,
        server_seq=1,
    )
    assert decode_tick_frame(encode_tick_frame(listen_pkt)) == listen_pkt


def test_decode_rejects_corrupt_or_oversized_frames() -> None:
    good = encode_tick_frame(
        TickPacket(
            epoch=1,
            pts=1600,
            pcm=b"\x00" * PCM_BYTES_PER_TICK,
            jpeg=b"\xff\xd8X\xff\xd9",
            listening=True,
            valid_samples=0,
            server_seq=9,
        )
    )

    with pytest.raises(ProtocolError, match="too short"):
        decode_tick_frame(good[:10])

    with pytest.raises(ProtocolError, match="magic"):
        decode_tick_frame(b"NOPE" + good[4:])

    # Mutate version byte
    bad_ver = bytearray(good)
    bad_ver[4] = 99
    with pytest.raises(ProtocolError, match="version"):
        decode_tick_frame(bytes(bad_ver))

    # Unknown flag bit
    bad_flag = bytearray(good)
    bad_flag[5] = 0x80
    with pytest.raises(ProtocolError, match="flags"):
        decode_tick_frame(bytes(bad_flag))

    # Non-zero reserved
    bad_res = bytearray(good)
    bad_res[6] = 1
    with pytest.raises(ProtocolError, match="reserved"):
        decode_tick_frame(bytes(bad_res))

    # valid_samples > 1600
    bad_valid = bytearray(good)
    struct.pack_into("<H", bad_valid, 12, SAMPLES_PER_TICK + 1)
    with pytest.raises(ProtocolError, match="valid_samples"):
        decode_tick_frame(bytes(bad_valid))

    # Truncated trailing payload
    with pytest.raises(ProtocolError, match="size mismatch"):
        decode_tick_frame(good[:-1])


def test_validate_tick_dict_enforces_exact_contract() -> None:
    valid_raw = {
        "epoch": 0,
        "pts": 0,
        "pcm": b"\x00" * PCM_BYTES_PER_TICK,
        "jpeg": b"\xff\xd8ok\xff\xd9",
        "listening": True,
        "valid_samples": 0,
    }
    pkt = validate_tick_dict(valid_raw)
    assert pkt.epoch == 0 and pkt.pts == 0 and pkt.listening is True

    with pytest.raises(ProtocolError, match="missing required keys"):
        validate_tick_dict({"epoch": 0})

    with pytest.raises(ProtocolError, match="epoch"):
        validate_tick_dict({**valid_raw, "epoch": True})

    with pytest.raises(ProtocolError, match="pcm"):
        validate_tick_dict({**valid_raw, "pcm": b"\x00" * 100})

    with pytest.raises(ProtocolError, match="valid_samples"):
        validate_tick_dict({**valid_raw, "valid_samples": 1601})

    with pytest.raises(ProtocolError, match="jpeg"):
        validate_tick_dict({**valid_raw, "jpeg": b""})

    with pytest.raises(ProtocolError, match="jpeg"):
        validate_tick_dict({**valid_raw, "jpeg": b"x" * (MAX_JPEG_BYTES + 1)})


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "127.0.0.2"])
def test_loopback_host_accepts_loopback(host: str) -> None:
    assert validate_loopback_host(host)


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.10", "10.0.0.1", "example.com", ""])
def test_loopback_host_rejects_non_loopback(host: str) -> None:
    with pytest.raises(ValueError):
        validate_loopback_host(host)


def test_origin_validation_rules() -> None:
    assert is_allowed_origin("http://127.0.0.1:8765", request_host="127.0.0.1:8765", bound_port=8765)
    assert is_allowed_origin("http://localhost:8765", request_host="localhost:8765", bound_port=8765)
    assert is_allowed_origin("http://[::1]:8765", request_host="[::1]:8765", bound_port=8765)

    # Reject missing, cross-origin, wrong port, wrong scheme, host mismatch, or trailing path
    assert not is_allowed_origin(None, request_host="127.0.0.1:8765", bound_port=8765)
    assert not is_allowed_origin("", request_host="127.0.0.1:8765", bound_port=8765)
    assert not is_allowed_origin("http://evil.example:8765", request_host="127.0.0.1:8765", bound_port=8765)
    assert not is_allowed_origin("http://127.0.0.1:9999", request_host="127.0.0.1:8765", bound_port=8765)
    assert not is_allowed_origin("https://127.0.0.1:8765", request_host="127.0.0.1:8765", bound_port=8765)
    assert not is_allowed_origin("http://localhost:8765", request_host="127.0.0.1:8765", bound_port=8765)
    assert not is_allowed_origin("http://127.0.0.1:8765/", request_host="127.0.0.1:8765", bound_port=8765)
    assert not is_allowed_origin("null", request_host="127.0.0.1:8765", bound_port=8765)


def test_validate_client_messages() -> None:
    assert validate_client_message({"type": "start"}) == {"type": "start"}
    assert validate_client_message({"type": "end"}) == {"type": "end"}
    assert validate_client_message({"type": "speak", "text": "  hello  ", "client_seq": 2}) == {
        "type": "speak",
        "text": "hello",
        "client_seq": 2,
    }
    assert validate_client_message({"type": "interrupt", "client_seq": 3}) == {
        "type": "interrupt",
        "client_seq": 3,
    }
    ack = validate_client_message(
        {"type": "ack", "epoch": 1, "pts": 3200, "queued_audio_samples": 1600, "av_skew_ms": 4.2}
    )
    assert ack["epoch"] == 1 and ack["pts"] == 3200 and ack["av_skew_ms"] == 4.2

    with pytest.raises(ProtocolError):
        validate_client_message({"type": "speak", "text": "   "})
    with pytest.raises(ProtocolError):
        validate_client_message({"type": "speak", "text": "a" * (MAX_TEXT_CHARS + 1)})
    with pytest.raises(ProtocolError):
        validate_client_message({"type": "ack", "epoch": True, "pts": 0})
    with pytest.raises(ProtocolError):
        validate_client_message({"type": "unknown_cmd"})


def test_telemetry_trace_is_privacy_safe_and_r0_valid(tmp_path: Path) -> None:
    trace_path = tmp_path / "live_trace.jsonl"
    secret_text = "CONFIDENTIAL_PASSPHRASE_99123"
    secret_jpeg = b"\xff\xd8SECRET_IMAGE_BYTES_777\xff\xd9"

    tel = SessionTelemetry(run_id="test-run", session_id="sess-1", trace_path=trace_path)
    tel.record_session_started()
    tel.record_tick_pulled()
    tel.record_tick_sent(
        epoch=0,
        pts=0,
        valid_samples=0,
        listening=True,
        jpeg_bytes=secret_jpeg,
        pulled_monotonic_ns=1000,
        sent_monotonic_ns=2000,
        in_flight_after=1,
    )
    tel.record_ack(epoch=0, pts=0, accepted=True, client_metrics={"av_skew_ms": 5.5, "decode_ms": 2.1})
    tel.record_epoch_transition(
        new_epoch=1,
        reason="speak",
        purged_ticks=0,
        text_chars=len(secret_text),
        service_ns=5000,
    )
    tel.record_fenced_stale_tick(tick_epoch=0, pts=1600, stage="pull_worker")
    tel.record_ack(epoch=0, pts=1600, accepted=False, reason="stale_epoch")
    tel.record_epoch_transition(new_epoch=2, reason="interrupt", purged_ticks=1, service_ns=3000)
    tel.record_client_event({"event": "local_flush", "client_seq": 2, "cutoff_ms": 3.4})
    tel.record_session_closed(reason="test_done")
    tel.close()

    raw_text = trace_path.read_text(encoding="utf-8")
    assert secret_text not in raw_text
    assert "SECRET_IMAGE_BYTES" not in raw_text
    for line in raw_text.splitlines():
        json.loads(line)

    rows = read_jsonl(trace_path)
    result = validate_trace_events(rows)
    assert result.ok, f"R0 validation failed: {result.issues}"
