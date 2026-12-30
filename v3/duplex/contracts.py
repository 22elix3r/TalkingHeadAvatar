"""Typed contracts and constants for SPIS-Duplex v2 (`v3/duplex`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

MIC_SAMPLE_RATE_HZ: int = 16_000
RAREG_FRAME_SAMPLES: int = 160  # exact 10 ms @ 16 kHz
VAP_FRAME_SAMPLES: int = 640  # exact 40 ms @ 16 kHz (25 Hz)
SMART_TURN_WINDOW_SAMPLES: int = 128_000  # exact 8.0 s @ 16 kHz

SMART_TURN_V32_REPO = "pipecat-ai/smart-turn-v3"
SMART_TURN_V32_REVISION = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
SMART_TURN_V32_SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"
DEFAULT_SMART_TURN_ONNX = Path("v3/.local/stage1b/smart-turn-v3/smart-turn-v3.2-cpu.onnx")
DEFAULT_QWEN3_4B_GGUF = Path(
    "v3/.local/stage1b/qwen3-4b-instruct-2507/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
)
QWEN3_4B_GGUF_SHA256 = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"


class FloorAction(str, Enum):
    """Canonical full-duplex floor action emitted by SPIS-Duplex v2."""

    KEEP = "KEEP"  # Avatar keeps speaking through soft backchannel / echo
    YIELD = "YIELD"  # Avatar yields / cancels immediately on takeover or answer
    HOLD = "HOLD"  # Avatar stays quiet waiting through caller pause / filler
    SHARED_AMUSEMENT = "SHARED_AMUSEMENT"  # Caller laughter: hold/keep + warm smile, no cancel
    COMMIT = "COMMIT"  # Caller turn complete: commit TRP and respond


@dataclass(frozen=True)
class RAREGOutput:
    """Output of one 10 ms (160-sample @ 16 kHz) host-side RA-REG echo gate step."""

    u_clean: np.ndarray  # shape (160,), float32
    p_echo: float
    p_dt: float
    u_rms_db: float
    u_f0_st: float
    p_laugh: float
    p_inhale: float
    est_delay_samples: int
    coherence: float
    service_ms: float


@dataclass(frozen=True)
class VAPOutput:
    """Output of one 25 Hz (40 ms) O(1) stateful VAP-GRU step."""

    p_shift_200: float
    p_shift_500: float
    p_hold: float
    p_bc_invite: float
    service_ms: float


@dataclass(frozen=True)
class SmartTurnOutput:
    """Output of pause-edge Smart Turn v3.2 INT8 ONNX evaluation."""

    p_complete: float
    mel_ms: float
    onnx_ms: float
    total_ms: float


@dataclass(frozen=True)
class ClauseMeta:
    """Active avatar dialogue-clause expectation state maintained by the Session Actor."""

    avatar_utterance: str
    pending_question: bool = False
    expected_answer_tokens: tuple[str, ...] = ()
    question_type: str = "none"  # "none" | "binary" | "choice" | "confirm" | "open"
    allow_backchannel: bool = True
    clause_complete: bool = False
    explicit_context: str = ""


@dataclass(frozen=True)
class OverlapAcousticSummary:
    """Causal acoustic & prosodic evidence summarized at an overlap or pause edge."""

    caller_text: str
    avatar_speaking: bool
    burst_duration_ms: float
    pause_after_ms: float
    rel_loudness_db: float  # dB relative to caller's calm backchannel baseline
    f0_slope_st_s: float  # semitones/sec (positive rising/urgent, ~0 flat/held, negative falling)
    p_echo: float
    p_dt: float
    p_laugh: float
    vap: VAPOutput
    smart_turn: SmartTurnOutput


@dataclass(frozen=True)
class FloorDecision:
    """Decision from the Two-Stage Context-Contrastive Floor Gate."""

    action: FloorAction
    p_yield: float
    stage_used: int  # 1 (fast path) or 2 (KV-cached LLM overlap probe)
    stage1_ms: float
    stage2_ms: float
    total_ms: float
    reason: str
    llm_logits: tuple[float, float] | None = None


@dataclass(frozen=True)
class EchoTrial:
    """Single trial in the ECHO 50-pair + 20-laughter + 20-held-pause benchmark."""

    trial_id: str
    pair_id: str | None
    category: str  # "keep_overlap" | "yield_overlap" | "laughter" | "held_pause"
    caller_text: str
    clause_meta: ClauseMeta
    expected_action: FloorAction
    avatar_speaking: bool
    burst_duration_ms: float
    pause_after_ms: float
    rel_loudness_db: float
    f0_slope_st_s: float
    prosody_ambiguous: bool = False
    extra: dict[str, Any] = field(default_factory=dict)
