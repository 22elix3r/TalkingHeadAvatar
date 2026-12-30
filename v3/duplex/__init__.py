"""SPIS-Duplex v2 full-duplex audition, echo gating, turn projection, and floor control."""

from __future__ import annotations

from .contracts import (
    ClauseMeta,
    DEFAULT_QWEN3_4B_GGUF,
    DEFAULT_SMART_TURN_ONNX,
    EchoTrial,
    FloorAction,
    FloorDecision,
    MIC_SAMPLE_RATE_HZ,
    OverlapAcousticSummary,
    RAREG_FRAME_SAMPLES,
    RAREGOutput,
    SMART_TURN_V32_SHA256,
    SMART_TURN_WINDOW_SAMPLES,
    SmartTurnOutput,
    VAP_FRAME_SAMPLES,
    VAPOutput,
)
from .floor_gate import DeterministicContextProbe, LlamaCppStage2Probe, TwoStageFloorGate
from .ra_reg import ReferenceAwareEchoGate
from .smart_turn import SmartTurnV32Runner, extract_whisper_8s_mel
from .vap_gru import CausalVAPGRU, DualChannelFeatureExtractor

__all__ = [
    "CausalVAPGRU",
    "ClauseMeta",
    "DEFAULT_QWEN3_4B_GGUF",
    "DEFAULT_SMART_TURN_ONNX",
    "DeterministicContextProbe",
    "DualChannelFeatureExtractor",
    "EchoTrial",
    "FloorAction",
    "FloorDecision",
    "LlamaCppStage2Probe",
    "MIC_SAMPLE_RATE_HZ",
    "OverlapAcousticSummary",
    "RAREGOutput",
    "RAREG_FRAME_SAMPLES",
    "ReferenceAwareEchoGate",
    "SMART_TURN_V32_SHA256",
    "SMART_TURN_WINDOW_SAMPLES",
    "SmartTurnOutput",
    "SmartTurnV32Runner",
    "TwoStageFloorGate",
    "VAPOutput",
    "VAP_FRAME_SAMPLES",
    "extract_whisper_8s_mel",
]
