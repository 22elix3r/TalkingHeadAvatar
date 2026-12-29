"""Typed exception hierarchy for v3.live_voice."""

from __future__ import annotations


class VoiceError(RuntimeError):
    """Base error for v3.live_voice failures."""


class VoiceStartupError(VoiceError):
    """Raised when the persistent R2 voice worker fails validation, launch, load, or warmup."""


class VoiceAssetPolicyError(VoiceStartupError):
    """Raised when voice prompt authorization, provenance, or artifact verification fails."""


class VoiceBusyError(VoiceError):
    """Raised when a concurrent uncancelled utterance is started while another is active."""


class VoiceClosedError(VoiceError):
    """Raised when an operation is attempted on a closed or unstarted Voice instance."""


class VoiceWorkerError(VoiceError):
    """Raised when the persistent R2 voice worker crashes or reports a synthesis error."""


class VoiceTimeoutError(VoiceError):
    """Raised when startup, cancellation teardown, or chunk delivery times out."""


class ProtocolError(VoiceError):
    """Raised on malformed, oversized, or incompatible local IPC frames."""
