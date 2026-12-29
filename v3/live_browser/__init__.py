"""V3 local loopback browser server and AudioWorklet playout slice.

Imports stay strictly CPU-safe; the four real V3 live providers
(v3.live_voice.Voice, v3.live_motion.Motion, v3.live_render.Renderer,
v3.live_session.Session) are loaded lazily via create_real_session().
"""

from __future__ import annotations

from .protocol import (
    MAX_JPEG_BYTES,
    MAX_TEXT_CHARS,
    MAX_UNACKED_TICKS_DEFAULT,
    MAX_UNACKED_TICKS_LIMIT,
    PCM_BYTES_PER_TICK,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_TICK,
    TICK_HEADER_LEN,
    TICK_MAGIC,
    TICK_VERSION,
    VIDEO_FPS,
    ProtocolError,
    TickPacket,
    decode_tick_frame,
    encode_tick_frame,
    is_allowed_origin,
    validate_client_message,
    validate_loopback_host,
    validate_tick_dict,
)
from .providers import (
    ProviderCompositionError,
    SessionFactory,
    SessionProtocol,
    create_real_session,
)
from .server import LiveBrowserConfig, LiveBrowserServer, create_app
from .telemetry import SessionTelemetry

__all__ = [
    "LiveBrowserConfig",
    "LiveBrowserServer",
    "MAX_JPEG_BYTES",
    "MAX_TEXT_CHARS",
    "MAX_UNACKED_TICKS_DEFAULT",
    "MAX_UNACKED_TICKS_LIMIT",
    "PCM_BYTES_PER_TICK",
    "ProtocolError",
    "ProviderCompositionError",
    "SAMPLE_RATE_HZ",
    "SAMPLES_PER_TICK",
    "SessionFactory",
    "SessionProtocol",
    "SessionTelemetry",
    "TICK_HEADER_LEN",
    "TICK_MAGIC",
    "TICK_VERSION",
    "TickPacket",
    "VIDEO_FPS",
    "create_app",
    "create_real_session",
    "decode_tick_frame",
    "encode_tick_frame",
    "is_allowed_origin",
    "validate_client_message",
    "validate_loopback_host",
    "validate_tick_dict",
]
