"""Safe, bounded, zero-pickle binary-framed local IPC for v3.live_voice.

Wire layout (little-endian):
  Header (12 bytes): <4sBBHI
    magic:       b"V3LV"
    version:     1
    msg_type:    uint8 (CMD_* parent->worker, EVT_* worker->parent)
    reserved:    uint16 (0)
    payload_len: uint32

  JSON frames (CMD_*, EVT_READY, EVT_EOF, EVT_CANCELLED, EVT_ERROR, EVT_SHUTDOWN_ACK):
    UTF-8 encoded JSON object, max MAX_CONTROL_PAYLOAD_BYTES (64 KiB).

  EVT_PCM binary frame:
    Sub-header (32 bytes): <QQQII
      epoch:        uint64
      first_sample: uint64 (utterance-local sample index, contiguous from 0)
      end_sample:   uint64 (half-open interval [first_sample, end_sample))
      pcm_flags:    uint32 (bit 0: from_finish, bit 1: is_useful_speech)
      reserved:     uint32 (0)
    Payload:
      raw mono signed 16-bit little-endian 48000 Hz PCM bytes,
      length == (end_sample - first_sample) * 2, > 0, <= MAX_PCM_PAYLOAD_BYTES.
"""

from __future__ import annotations

from dataclasses import dataclass
import errno
import json
import os
import struct
from typing import Any

from v3.live_voice.config import PCM_SAMPLE_WIDTH_BYTES
from v3.live_voice.errors import ProtocolError

PROTOCOL_MAGIC: bytes = b"V3LV"
PROTOCOL_VERSION: int = 1

HEADER_STRUCT = struct.Struct("<4sBBHI")
HEADER_SIZE: int = HEADER_STRUCT.size  # 12 bytes

PCM_HEADER_STRUCT = struct.Struct("<QQQII")
PCM_HEADER_SIZE: int = PCM_HEADER_STRUCT.size  # 32 bytes

# Strict bounds on every IPC frame to prevent unbounded allocations.
MAX_CONTROL_PAYLOAD_BYTES: int = 64 * 1024
MAX_TEXT_UTF8_BYTES: int = 32 * 1024
MAX_PCM_PAYLOAD_BYTES: int = 256 * 1024  # 131,072 samples (~2.73 s hard ceiling)
MAX_PCM_FRAME_SAMPLES: int = MAX_PCM_PAYLOAD_BYTES // PCM_SAMPLE_WIDTH_BYTES

# Parent -> Worker commands
CMD_INIT: int = 0x01
CMD_START_UTTERANCE: int = 0x02
CMD_CREDIT: int = 0x03
CMD_CANCEL: int = 0x04
CMD_SHUTDOWN: int = 0x05

# Worker -> Parent events
EVT_READY: int = 0x81
EVT_PCM: int = 0x82
EVT_EOF: int = 0x83
EVT_CANCELLED: int = 0x84
EVT_ERROR: int = 0x85
EVT_SHUTDOWN_ACK: int = 0x86

_KNOWN_JSON_TYPES: frozenset[int] = frozenset(
    {
        CMD_INIT,
        CMD_START_UTTERANCE,
        CMD_CREDIT,
        CMD_CANCEL,
        CMD_SHUTDOWN,
        EVT_READY,
        EVT_EOF,
        EVT_CANCELLED,
        EVT_ERROR,
        EVT_SHUTDOWN_ACK,
    }
)

# EVT_PCM flags
PCM_FLAG_FROM_FINISH: int = 1 << 0
PCM_FLAG_USEFUL_SPEECH: int = 1 << 1


@dataclass(frozen=True)
class PcmChunkFrame:
    """Decoded EVT_PCM frame."""

    epoch: int
    first_sample: int
    end_sample: int
    flags: int
    pcm: bytes

    @property
    def num_samples(self) -> int:
        return self.end_sample - self.first_sample

    @property
    def from_finish(self) -> bool:
        return bool(self.flags & PCM_FLAG_FROM_FINISH)

    @property
    def is_useful_speech(self) -> bool:
        return bool(self.flags & PCM_FLAG_USEFUL_SPEECH)


def _write_all(fd: int, data: bytes | memoryview) -> None:
    view = memoryview(data)
    total = len(view)
    written = 0
    while written < total:
        try:
            n = os.write(fd, view[written:])
        except InterruptedError:
            continue
        if n <= 0:
            raise BrokenPipeError(errno.EPIPE, "Short zero write on IPC pipe")
        written += n


def _read_exact(fd: int, nbytes: int, *, allow_clean_eof: bool = False) -> bytes | None:
    if nbytes == 0:
        return b""
    buf = bytearray()
    while len(buf) < nbytes:
        try:
            chunk = os.read(fd, nbytes - len(buf))
        except InterruptedError:
            continue
        if not chunk:
            if allow_clean_eof and len(buf) == 0:
                return None
            raise ProtocolError(
                f"Truncated IPC frame: expected {nbytes} bytes, got {len(buf)} before EOF."
            )
        buf.extend(chunk)
    return bytes(buf)


def encode_json_frame(msg_type: int, payload: dict[str, Any]) -> bytes:
    """Serialize one bounded JSON control/event frame."""
    if msg_type not in _KNOWN_JSON_TYPES:
        raise ProtocolError(f"Unsupported JSON frame msg_type=0x{msg_type:02x}.")
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(body) > MAX_CONTROL_PAYLOAD_BYTES:
        raise ProtocolError(
            f"Control frame payload too large: {len(body)} > {MAX_CONTROL_PAYLOAD_BYTES} bytes."
        )
    header = HEADER_STRUCT.pack(PROTOCOL_MAGIC, PROTOCOL_VERSION, msg_type, 0, len(body))
    return header + body


def encode_pcm_frame(
    *,
    epoch: int,
    first_sample: int,
    end_sample: int,
    pcm: bytes,
    flags: int = 0,
) -> bytes:
    """Serialize one bounded binary EVT_PCM frame with half-open sample bounds."""
    if epoch < 0 or first_sample < 0 or end_sample <= first_sample:
        raise ProtocolError(
            f"Invalid PCM interval: epoch={epoch}, [{first_sample}, {end_sample})."
        )
    expected_bytes = (end_sample - first_sample) * PCM_SAMPLE_WIDTH_BYTES
    if len(pcm) != expected_bytes:
        raise ProtocolError(
            f"PCM payload length {len(pcm)} does not match interval [{first_sample}, {end_sample}) "
            f"({expected_bytes} bytes)."
        )
    if len(pcm) > MAX_PCM_PAYLOAD_BYTES:
        raise ProtocolError(
            f"PCM payload too large: {len(pcm)} > {MAX_PCM_PAYLOAD_BYTES} bytes."
        )
    sub_header = PCM_HEADER_STRUCT.pack(epoch, first_sample, end_sample, flags, 0)
    payload_len = PCM_HEADER_SIZE + len(pcm)
    header = HEADER_STRUCT.pack(PROTOCOL_MAGIC, PROTOCOL_VERSION, EVT_PCM, 0, payload_len)
    return header + sub_header + pcm


def decode_pcm_payload(payload: bytes) -> PcmChunkFrame:
    """Decode and validate an EVT_PCM payload."""
    if len(payload) <= PCM_HEADER_SIZE:
        raise ProtocolError(
            f"EVT_PCM payload too short ({len(payload)} bytes; need > {PCM_HEADER_SIZE})."
        )
    epoch, first_sample, end_sample, flags, reserved = PCM_HEADER_STRUCT.unpack_from(payload, 0)
    if reserved != 0:
        raise ProtocolError(f"Non-zero reserved field in EVT_PCM header: {reserved}.")
    if end_sample <= first_sample:
        raise ProtocolError(
            f"Invalid half-open PCM interval [{first_sample}, {end_sample}) in EVT_PCM."
        )
    pcm = payload[PCM_HEADER_SIZE:]
    if len(pcm) % PCM_SAMPLE_WIDTH_BYTES != 0:
        raise ProtocolError(f"Odd PCM byte length ({len(pcm)}) in EVT_PCM frame.")
    expected_bytes = (end_sample - first_sample) * PCM_SAMPLE_WIDTH_BYTES
    if len(pcm) != expected_bytes:
        raise ProtocolError(
            f"EVT_PCM length mismatch: got {len(pcm)} bytes, expected {expected_bytes} "
            f"for [{first_sample}, {end_sample})."
        )
    return PcmChunkFrame(
        epoch=int(epoch),
        first_sample=int(first_sample),
        end_sample=int(end_sample),
        flags=int(flags),
        pcm=pcm,
    )


def write_json_frame(fd: int, msg_type: int, payload: dict[str, Any]) -> None:
    """Write one JSON frame atomically to a pipe FD (caller owns write serialization)."""
    _write_all(fd, encode_json_frame(msg_type, payload))


def write_pcm_frame(
    fd: int,
    *,
    epoch: int,
    first_sample: int,
    end_sample: int,
    pcm: bytes,
    flags: int = 0,
) -> None:
    """Write one EVT_PCM frame atomically to a pipe FD (caller owns write serialization)."""
    _write_all(
        fd,
        encode_pcm_frame(
            epoch=epoch,
            first_sample=first_sample,
            end_sample=end_sample,
            pcm=pcm,
            flags=flags,
        ),
    )


def read_frame(fd: int) -> tuple[int, dict[str, Any] | PcmChunkFrame] | None:
    """Read and validate the next IPC frame from `fd`. Returns None on clean EOF."""
    raw_header = _read_exact(fd, HEADER_SIZE, allow_clean_eof=True)
    if raw_header is None:
        return None
    magic, version, msg_type, reserved, payload_len = HEADER_STRUCT.unpack(raw_header)
    if magic != PROTOCOL_MAGIC:
        raise ProtocolError(f"Invalid IPC magic {magic!r}; expected {PROTOCOL_MAGIC!r}.")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(
            f"Unsupported IPC protocol version {version}; expected {PROTOCOL_VERSION}."
        )
    if reserved != 0:
        raise ProtocolError(f"Unexpected non-zero header reserved field: {reserved}.")

    if msg_type == EVT_PCM:
        max_len = PCM_HEADER_SIZE + MAX_PCM_PAYLOAD_BYTES
        if payload_len > max_len:
            raise ProtocolError(
                f"Oversized EVT_PCM payload ({payload_len} > {max_len} bytes)."
            )
        payload = _read_exact(fd, payload_len, allow_clean_eof=False)
        assert payload is not None
        return msg_type, decode_pcm_payload(payload)

    if msg_type in _KNOWN_JSON_TYPES:
        if payload_len > MAX_CONTROL_PAYLOAD_BYTES:
            raise ProtocolError(
                f"Oversized control payload ({payload_len} > {MAX_CONTROL_PAYLOAD_BYTES} bytes)."
            )
        payload = _read_exact(fd, payload_len, allow_clean_eof=False)
        assert payload is not None
        try:
            decoded = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProtocolError(f"Malformed JSON IPC payload: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ProtocolError(
                f"Expected JSON object in IPC frame, got {type(decoded).__name__}."
            )
        return msg_type, decoded

    raise ProtocolError(f"Unknown IPC msg_type=0x{msg_type:02x}.")
