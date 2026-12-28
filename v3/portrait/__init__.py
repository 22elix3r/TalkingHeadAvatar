"""V3 R1 single-character portrait calibration, LivePortrait rendering, and linear composition."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    # contracts
    "ALL_CONTROL_NAMES": ".contracts",
    "CalibrationPack": ".contracts",
    "ControlGovernor": ".contracts",
    "ControlState": ".contracts",
    "EVIDENCE_FIXTURE_ANALYTIC": ".contracts",
    "EVIDENCE_FIXTURE_REAL_WEIGHTS": ".contracts",
    "EVIDENCE_VETTED_REAL": ".contracts",
    "KinematicLimits": ".contracts",
    "MOVING_REGION_SIZE": ".contracts",
    "OBSERVATION_CHANNELS": ".contracts",
    "OUTPUT_HEIGHT": ".contracts",
    "OUTPUT_WIDTH": ".contracts",
    "PoseBounds": ".contracts",
    "PreflightError": ".contracts",
    "PreflightResult": ".contracts",
    "RevisionMismatchError": ".contracts",
    "SAMPLE_RATE_HZ": ".contracts",
    "SAMPLES_PER_FRAME": ".contracts",
    "TraceEvent": ".contracts",
    "UnsafeCheckpointError": ".contracts",
    "VIDEO_FPS": ".contracts",
    "compute_basis_revision": ".contracts",
    "enforce_control_priorities": ".contracts",
    "frame_sample_interval": ".contracts",
    "load_manifest": ".contracts",
    "run_preflight": ".contracts",
    # liveportrait_model
    "LivePortraitHumanBundle": ".liveportrait_model",
    "audit_pickle_stream": ".liveportrait_model",
    "audit_torch_checkpoint_archive": ".liveportrait_model",
    "load_liveportrait_human_bundle": ".liveportrait_model",
    "safe_load_state_dict": ".liveportrait_model",
    # render
    "AnalyticFixtureRenderer": ".render",
    "CachedSourceAppearance": ".render",
    "CharacterSourcePack": ".render",
    "FaceCropTransform": ".render",
    "LivePortraitRenderer": ".render",
    "ROIAnchors": ".render",
    "RenderedRegion": ".render",
    "build_synthetic_fixture_pack": ".render",
    "load_vetted_character_pack": ".render",
    # calibrate
    "AnalyticFixtureObserver": ".calibrate",
    "DenseFlowRegionObserver": ".calibrate",
    "calibrate_portrait": ".calibrate",
    "probe_latent_jacobian": ".calibrate",
    "solve_regularized_control_basis": ".calibrate",
    "verify_phonemes_across_yaw": ".calibrate",
    # compose
    "CompositeDiagnostics": ".compose",
    "OralAtlasEntry": ".compose",
    "OralInteriorAtlas": ".compose",
    "WholeShotCompositor": ".compose",
    "build_raw_vs_compressed_panel": ".compose",
    "compute_psnr_ssim": ".compose",
    "extract_diagnostic_crops": ".compose",
    "linear_to_srgb_u8": ".compose",
    "srgb_to_linear": ".compose",
    "stamp_disclosure_and_evidence": ".compose",
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    mod_rel = _EXPORTS.get(name)
    if mod_rel is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_rel, __name__)
    return getattr(mod, name)
