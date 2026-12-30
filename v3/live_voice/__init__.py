"""V3 live voice provider hosting pinned dots streaming in the persistent separate R2 interpreter.

Imports stay CPU-safe (pure standard library in the R1 parent process).
"""

from __future__ import annotations

from v3.live_voice.client import Voice, VoiceBackendMode
from v3.live_voice.config import (
    DEFAULT_DOTS_MODEL_DIR,
    DEFAULT_DOTS_SRC_DIR,
    DEFAULT_MAX_BUFFERED_SAMPLES,
    DEFAULT_MAX_FRAME_SAMPLES,
    DEFAULT_MAX_IRREVERSIBLE_SENDER_SAMPLES,
    DEFAULT_R2_PYTHON,
    DEFAULT_UNIFIED_PREPARED_SAMPLES,
    PCM_CHANNELS,
    PCM_SAMPLE_RATE,
    PCM_SAMPLE_WIDTH_BYTES,
    PCM_TICK_SAMPLES_30HZ,
    TECHNICAL_SYNTHETIC_PROMPT_AUDIO,
    TECHNICAL_SYNTHETIC_PROMPT_PROVENANCE,
    TECHNICAL_SYNTHETIC_PROMPT_SHA256,
    TECHNICAL_SYNTHETIC_PROMPT_TEXT,
    VerifiedVoicePrompt,
    VoicePromptConfig,
    technical_synthetic_prompt_config,
    verify_voice_prompt_policy,
)
from v3.live_voice.errors import (
    ProtocolError,
    VoiceAssetPolicyError,
    VoiceBusyError,
    VoiceClosedError,
    VoiceError,
    VoiceStartupError,
    VoiceTimeoutError,
    VoiceWorkerError,
)

__all__ = [
    "DEFAULT_DOTS_MODEL_DIR",
    "DEFAULT_DOTS_SRC_DIR",
    "DEFAULT_MAX_BUFFERED_SAMPLES",
    "DEFAULT_MAX_FRAME_SAMPLES",
    "DEFAULT_MAX_IRREVERSIBLE_SENDER_SAMPLES",
    "DEFAULT_R2_PYTHON",
    "DEFAULT_UNIFIED_PREPARED_SAMPLES",
    "PCM_CHANNELS",
    "PCM_SAMPLE_RATE",
    "PCM_SAMPLE_WIDTH_BYTES",
    "PCM_TICK_SAMPLES_30HZ",
    "ProtocolError",
    "TECHNICAL_SYNTHETIC_PROMPT_AUDIO",
    "TECHNICAL_SYNTHETIC_PROMPT_PROVENANCE",
    "TECHNICAL_SYNTHETIC_PROMPT_SHA256",
    "TECHNICAL_SYNTHETIC_PROMPT_TEXT",
    "VerifiedVoicePrompt",
    "Voice",
    "VoiceAssetPolicyError",
    "VoiceBackendMode",
    "VoiceBusyError",
    "VoiceClosedError",
    "VoiceError",
    "VoicePromptConfig",
    "VoiceStartupError",
    "VoiceTimeoutError",
    "VoiceWorkerError",
    "technical_synthetic_prompt_config",
    "verify_voice_prompt_policy",
]
