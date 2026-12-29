"""Binary WebSocket framing, control message validation, and loopback/origin security for v3.live_browser."""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import struct
from typing import Any, Mapping
from urllib.parse import urlparse

SAMPLE_RATE_HZ = 48_000
VIDEO_FPS = 30
SAMPLES_PER_TICK = SAMPLE_RATE_HZ // VIDEO_FPS  # 1600 mono samples per 30 Hz tick
PCM_SAMPLE_WIDTH_BYTES = 2  # signed 16-bit little-endian mono
PCM_BYTES_PER_TICK = SAMPLES_PER_TICK * PCM_SAMPLE_WIDTH_BYTES  # 3200 bytes
MAX_UNACKED_TICKS_DEFAULT = 6
MAX_UNACKED_TICKS_LIMIT = 6
MAX_JPEG_BYTES = 4 * 1024 * 1024  # 4 MiB safety ceiling per JPEG frame
MAX_TEXT_CHARS = 2_000

TICK_MAGIC = b"V3TK"
TICK_VERSION = 1
TICK_HEADER_LEN = 40
TICK_FLAG_LISTENING = 0x01

# Little-endian 40-byte header:
#   magic(4s), version(B), flags(B), reserved(H),
#   epoch(I), valid_samples(H), header_len(H),
#   pts(Q), server_seq(Q), pcm_len(I), jpeg_len(I)
_TICK_HEADER_STRUCT = struct.Struct("<4sBBHIHHQQII")
assert _TICK_HEADER_STRUCT.size == TICK_HEADER_LEN

MAX_SAFE_JS_INT = (1 << 53) - 1
MAX_UINT32 = 0xFFFFFFFF


class ProtocolError(ValueError):
    """Raised when a wire frame, tick payload, or control message violates the protocol."""


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class TickPacket:
    """Validated single 30 Hz (1600-sample @ 48 kHz) live playback tick."""

    epoch: int
    pts: int
    pcm: bytes
    jpeg: bytes
    listening: bool
    valid_samples: int
    server_seq: int = 0


def validate_tick_dict(raw: Any) -> TickPacket:
    """Validate the dict contract returned by v3.live_session.Session.pull()."""
    if not isinstance(raw, Mapping):
        raise ProtocolError(f"Session.pull() must return a mapping or None, got {type(raw).__name__}")

    required = ("epoch", "pts", "pcm", "jpeg", "listening", "valid_samples")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ProtocolError(f"Tick dict missing required keys: {missing}")

    epoch = raw["epoch"]
    pts = raw["pts"]
    pcm = raw["pcm"]
    jpeg = raw["jpeg"]
    listening = raw["listening"]
    valid_samples = raw["valid_samples"]

    if not _is_exact_int(epoch) or not (0 <= epoch <= MAX_UINT32):
        raise ProtocolError(f"Tick epoch must be uint32 int, got {epoch!r}")
    if not _is_exact_int(pts) or not (0 <= pts <= MAX_SAFE_JS_INT):
        raise ProtocolError(f"Tick pts must be non-negative JS-safe int, got {pts!r}")
    if not isinstance(listening, bool):
        raise ProtocolError(f"Tick listening must be bool, got {type(listening).__name__}")
    if not _is_exact_int(valid_samples) or not (0 <= valid_samples <= SAMPLES_PER_TICK):
        raise ProtocolError(
            f"Tick valid_samples must be int in 0..{SAMPLES_PER_TICK}, got {valid_samples!r}"
        )

    if isinstance(pcm, (bytearray, memoryview)):
        pcm = bytes(pcm)
    if not isinstance(pcm, bytes):
        raise ProtocolError(f"Tick pcm must be bytes, got {type(pcm).__name__}")
    if len(pcm) != PCM_BYTES_PER_TICK:
        raise ProtocolError(
            f"Tick pcm must be exactly {PCM_BYTES_PER_TICK} bytes ({SAMPLES_PER_TICK} int16 samples), "
            f"got {len(pcm)}"
        )

    if isinstance(jpeg, (bytearray, memoryview)):
        jpeg = bytes(jpeg)
    if not isinstance(jpeg, bytes):
        raise ProtocolError(f"Tick jpeg must be bytes, got {type(jpeg).__name__}")
    if not (0 < len(jpeg) <= MAX_JPEG_BYTES):
        raise ProtocolError(f"Tick jpeg length must be in 1..{MAX_JPEG_BYTES}, got {len(jpeg)}")

    return TickPacket(
        epoch=epoch,
        pts=pts,
        pcm=pcm,
        jpeg=jpeg,
        listening=listening,
        valid_samples=valid_samples,
    )


def encode_tick_frame(packet: TickPacket, *, server_seq: int | None = None) -> bytes:
    """Serialize one validated TickPacket into a binary WebSocket frame."""
    seq = packet.server_seq if server_seq is None else server_seq
    if not _is_exact_int(packet.epoch) or not (0 <= packet.epoch <= MAX_UINT32):
        raise ProtocolError(f"Invalid epoch: {packet.epoch!r}")
    if not _is_exact_int(packet.pts) or not (0 <= packet.pts <= MAX_SAFE_JS_INT):
        raise ProtocolError(f"Invalid pts: {packet.pts!r}")
    if not _is_exact_int(seq) or not (0 <= seq <= MAX_SAFE_JS_INT):
        raise ProtocolError(f"Invalid server_seq: {seq!r}")
    if not _is_exact_int(packet.valid_samples) or not (0 <= packet.valid_samples <= SAMPLES_PER_TICK):
        raise ProtocolError(f"Invalid valid_samples: {packet.valid_samples!r}")
    if not isinstance(packet.listening, bool):
        raise ProtocolError("listening must be bool")
    if len(packet.pcm) != PCM_BYTES_PER_TICK:
        raise ProtocolError(f"PCM must be {PCM_BYTES_PER_TICK} bytes, got {len(packet.pcm)}")
    if not (0 < len(packet.jpeg) <= MAX_JPEG_BYTES):
        raise ProtocolError(f"JPEG length out of range: {len(packet.jpeg)}")

    flags = TICK_FLAG_LISTENING if packet.listening else 0
    header = _TICK_HEADER_STRUCT.pack(
        TICK_MAGIC,
        TICK_VERSION,
        flags,
        0,
        packet.epoch,
        packet.valid_samples,
        TICK_HEADER_LEN,
        packet.pts,
        seq,
        len(packet.pcm),
        len(packet.jpeg),
    )
    return header + packet.pcm + packet.jpeg


def decode_tick_frame(data: bytes | bytearray | memoryview) -> TickPacket:
    """Parse and strictly validate a binary WebSocket tick frame."""
    buf = bytes(data) if not isinstance(data, bytes) else data
    if len(buf) < TICK_HEADER_LEN:
        raise ProtocolError(f"Binary frame too short: {len(buf)} < {TICK_HEADER_LEN}")

    (
        magic,
        version,
        flags,
        reserved,
        epoch,
        valid_samples,
        header_len,
        pts,
        server_seq,
        pcm_len,
        jpeg_len,
    ) = _TICK_HEADER_STRUCT.unpack_from(buf, 0)

    if magic != TICK_MAGIC:
        raise ProtocolError(f"Unexpected tick magic: {magic!r}")
    if version != TICK_VERSION:
        raise ProtocolError(f"Unsupported tick version: {version}")
    if reserved != 0:
        raise ProtocolError(f"Non-zero reserved header bits: {reserved}")
    if header_len != TICK_HEADER_LEN:
        raise ProtocolError(f"Unsupported header_len: {header_len}")
    if flags & ~TICK_FLAG_LISTENING:
        raise ProtocolError(f"Unknown tick flags: {flags:#x}")
    if valid_samples > SAMPLES_PER_TICK:
        raise ProtocolError(f"valid_samples exceeds {SAMPLES_PER_TICK}: {valid_samples}")
    if pts > MAX_SAFE_JS_INT:
        raise ProtocolError(f"pts exceeds JS safe integer range: {pts}")
    if server_seq > MAX_SAFE_JS_INT:
        raise ProtocolError(f"server_seq exceeds JS safe integer range: {server_seq}")
    if pcm_len != PCM_BYTES_PER_TICK:
        raise ProtocolError(f"Unexpected pcm_len: {pcm_len} != {PCM_BYTES_PER_TICK}")
    if not (0 < jpeg_len <= MAX_JPEG_BYTES):
        raise ProtocolError(f"Invalid jpeg_len: {jpeg_len}")

    expected_total = header_len + pcm_len + jpeg_len
    if len(buf) != expected_total:
        raise ProtocolError(f"Binary frame size mismatch: {len(buf)} != {expected_total}")

    pcm_end = header_len + pcm_len
    return TickPacket(
        epoch=epoch,
        pts=pts,
        pcm=buf[header_len:pcm_end],
        jpeg=buf[pcm_end:expected_total],
        listening=bool(flags & TICK_FLAG_LISTENING),
        valid_samples=valid_samples,
        server_seq=server_seq,
    )


def validate_loopback_host(host: str) -> str:
    """Ensure the server binds strictly to a local loopback address."""
    if not isinstance(host, str) or not host.strip():
        raise ValueError("Host must be a non-empty loopback address (127.0.0.1, localhost, or ::1).")
    cleaned = host.strip()
    if cleaned.lower() == "localhost":
        return "localhost"
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Refusing non-loopback host {host!r}; only 127.0.0.1, localhost, or ::1 are permitted."
        ) from exc
    if not addr.is_loopback:
        raise ValueError(
            f"Refusing non-loopback address {host!r}; v3.live_browser is loopback-only."
        )
    return str(addr)


def _format_host_port(hostname: str, port: int) -> str:
    if ":" in hostname and not hostname.startswith("["):
        return f"[{hostname}]:{port}"
    return f"{hostname}:{port}"


def _is_loopback_hostname(hostname: str | None) -> bool:
    if not hostname:
        return False
    lower = hostname.lower()
    if lower == "localhost":
        return True
    try:
        return ipaddress.ip_address(lower).is_loopback
    except ValueError:
        return False


def is_allowed_origin(
    origin: str | None,
    *,
    request_host: str | None,
    bound_port: int,
) -> bool:
    """Check that a WebSocket Origin header strictly matches this loopback server."""
    if not origin or not isinstance(origin, str):
        return False
    if not request_host or not isinstance(request_host, str):
        return False
    if not _is_exact_int(bound_port) or not (1 <= bound_port <= 65535):
        return False

    try:
        parsed = urlparse(origin)
    except ValueError:
        return False

    if parsed.scheme != "http":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.path not in ("", "/") or parsed.params or parsed.query or parsed.fragment:
        return False
    if parsed.path == "/":
        # Standard Origin headers never contain a trailing slash.
        return False

    hostname = parsed.hostname
    if not _is_loopback_hostname(hostname):
        return False

    origin_port = parsed.port if parsed.port is not None else 80
    if origin_port != bound_port:
        return False

    # Require exact Host <-> Origin authority match (case-insensitive hostname)
    try:
        host_parsed = urlparse(f"http://{request_host}")
    except ValueError:
        return False
    if host_parsed.username is not None or host_parsed.password is not None:
        return False
    req_hostname = host_parsed.hostname
    req_port = host_parsed.port if host_parsed.port is not None else 80
    if not _is_loopback_hostname(req_hostname):
        return False
    if req_port != bound_port:
        return False
    if hostname.lower() != req_hostname.lower():
        return False

    return _format_host_port(hostname.lower(), origin_port) == _format_host_port(
        req_hostname.lower(), req_port
    )


def validate_client_message(raw: Any) -> dict[str, Any]:
    """Validate inbound JSON control messages from the browser client."""
    if not isinstance(raw, Mapping):
        raise ProtocolError("Control message must be a JSON object")

    msg_type = raw.get("type")
    if not isinstance(msg_type, str):
        raise ProtocolError("Control message requires string 'type'")

    if msg_type == "start":
        return {"type": "start"}

    if msg_type == "end":
        return {"type": "end"}

    if msg_type == "speak":
        text = raw.get("text")
        if not isinstance(text, str):
            raise ProtocolError("speak requires string 'text'")
        stripped = text.strip()
        if not stripped:
            raise ProtocolError("speak requires non-empty text")
        if len(stripped) > MAX_TEXT_CHARS:
            raise ProtocolError(f"speak text exceeds {MAX_TEXT_CHARS} characters")
        client_seq = raw.get("client_seq", 0)
        if not _is_exact_int(client_seq) or client_seq < 0:
            raise ProtocolError("speak client_seq must be a non-negative integer")
        return {"type": "speak", "text": stripped, "client_seq": client_seq}

    if msg_type == "interrupt":
        client_seq = raw.get("client_seq", 0)
        if not _is_exact_int(client_seq) or client_seq < 0:
            raise ProtocolError("interrupt client_seq must be a non-negative integer")
        return {"type": "interrupt", "client_seq": client_seq}

    if msg_type == "ack":
        epoch = raw.get("epoch")
        pts = raw.get("pts")
        if not _is_exact_int(epoch) or not (0 <= epoch <= MAX_UINT32):
            raise ProtocolError("ack epoch must be uint32 int")
        if not _is_exact_int(pts) or not (0 <= pts <= MAX_SAFE_JS_INT):
            raise ProtocolError("ack pts must be non-negative JS-safe int")
        result: dict[str, Any] = {"type": "ack", "epoch": epoch, "pts": pts}
        for key in (
            "queued_audio_samples",
            "queued_video_frames",
            "played_sample",
            "underruns",
            "av_skew_ms",
            "decode_ms",
            "clock_drift_ppm",
        ):
            val = raw.get(key)
            if val is not None:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ProtocolError(f"ack {key} must be numeric when present")
                result[key] = val
        return result

    if msg_type == "client_event":
        kind = raw.get("event")
        if kind not in ("local_flush", "first_paired_speech", "handover_resumed", "playout_error"):
            raise ProtocolError(f"Unsupported client_event: {kind!r}")
        out: dict[str, Any] = {"type": "client_event", "event": kind}
        for key in ("epoch", "pts", "client_seq"):
            val = raw.get(key)
            if val is not None:
                if not _is_exact_int(val) or val < 0:
                    raise ProtocolError(f"client_event {key} must be non-negative int")
                out[key] = val
        for key in ("latency_ms", "cutoff_ms", "handover_ms", "queued_audio_ms", "played_sample"):
            val = raw.get(key)
            if val is not None:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ProtocolError(f"client_event {key} must be numeric")
                out[key] = float(val)
        return out

    if msg_type == "ping":
        ts = raw.get("client_mono_ms", 0.0)
        if isinstance(ts, bool) or not isinstance(ts, (int, float)):
            raise ProtocolError("ping client_mono_ms must be numeric")
        return {"type": "ping", "client_mono_ms": float(ts)}

    raise ProtocolError(f"Unknown control message type: {msg_type!r}")
