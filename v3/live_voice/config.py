"""Pinned paths, audio format constants, and voice asset policy for v3.live_voice.

Pure standard library so importing v3.live_voice stays CPU-safe in any R1 environment.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

from v3 import REPO_ROOT
from v3.live_voice.errors import VoiceAssetPolicyError

# ---------------------------------------------------------------------------
# Audio & buffering contracts (docs/v3/LIVE_SLICE.md, V3_ONE_AVATAR_PLAN.md §3.1)
# ---------------------------------------------------------------------------

PCM_SAMPLE_RATE: int = 48_000
PCM_CHANNELS: int = 1
PCM_SAMPLE_WIDTH_BYTES: int = 2  # signed 16-bit little-endian (<i2)
PCM_TICK_SAMPLES_30HZ: int = 1_600  # 33.33 ms at 48 kHz

# Stage 1A (FEASIBILITY.md §3.1/§7): collapse the legacy 2x640ms (1,280 ms) double-buffer
# into a single bounded 160-320 ms prepared queue with <=40 ms irreversible sender exposure.
# Voice IPC credit is capped to one 160 ms nominal dots patch (7,680 samples = 15,360 B)
# so Session owns the single bounded prepared queue (<=320 ms total across Voice + Session).
DEFAULT_MAX_BUFFERED_SAMPLES: int = 7_680  # 160 ms single-patch IPC handoff cap
DEFAULT_UNIFIED_PREPARED_SAMPLES: int = 15_360  # 320 ms unified prepared ceiling
DEFAULT_MAX_IRREVERSIBLE_SENDER_SAMPLES: int = 1_920  # 40 ms irreversible sender exposure cap
DEFAULT_MAX_FRAME_SAMPLES: int = 7_680  # 160 ms nominal dots patch (15,360 B)

# ---------------------------------------------------------------------------
# Pinned R2 interpreter, dots artifacts, and technical synthetic prompt
# (mirrors v3/speech/dots.py and v3/bench/coload.py)
# ---------------------------------------------------------------------------

DOTS_SOURCE_COMMIT: str = "4cf7d6b13f42066f97784e7d7cf2a9ed5f956997"
DEFAULT_R2_PYTHON: Path = Path("v3/.local/r2/.venv/bin/python")
DEFAULT_DOTS_MODEL_DIR: Path = Path("v3/.local/r2/models/dots.tts-mf-2steps-stts")
DEFAULT_DOTS_SRC_DIR: Path = (
    Path("v3/.local/r2/src") / f"dots.tts-{DOTS_SOURCE_COMMIT}" / "src"
)

# Existing paired technical synthetic prompt used in v3/bench/coload.py (NOT an approved
# character voice and NOT any user-supplied voice recording).
TECHNICAL_SYNTHETIC_PROMPT_AUDIO: Path = Path(
    "v3/.local/r2/probe_ref/dots_uncond_synthetic_ref.wav"
)
TECHNICAL_SYNTHETIC_PROMPT_TEXT: str = (
    "That sounds good. Let us keep the evening quiet and head out right after dinner."
)
TECHNICAL_SYNTHETIC_PROMPT_PROVENANCE: str = (
    "synthetic_technical_probe_not_approved_character_voice"
)
TECHNICAL_SYNTHETIC_PROMPT_SHA256: str = (
    "68d6ccc02fbeffd62b461819e1ca4a815832f84712919ffd10da40c9a1c1b8ad"
)

# Required filenames inside DEFAULT_DOTS_MODEL_DIR (checked fast before spawning worker;
# full SHA-256 + pickle opcode audit + weights_only=True runs inside DotsNativeBackend).
REQUIRED_DOTS_MODEL_FILES: tuple[str, ...] = (
    "config.json",
    "latent_stats.pt",
    "llm_config.json",
    "model.safetensors",
    "vocoder.safetensors",
    "speaker_encoder.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SUPPORTED_TEMPLATES = frozenset({"tts_interleave", "tts_interleave_pair"})


def compute_file_sha256(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of a local file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve_repo_path(path: Path | str, repo_root: Path | None = None) -> Path:
    """Resolve a path relative to the repository root without expanding external surprises."""
    root = REPO_ROOT if repo_root is None else Path(repo_root).expanduser().resolve()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    return candidate.resolve()


def resolve_interpreter_path(path: Path | str, repo_root: Path | None = None) -> Path:
    """Resolve an interpreter path relative to `repo_root` without dereferencing symlinks.

    Virtual environment entrypoints (such as `v3/.local/r2/.venv/bin/python`) are
    symlinks to the base Python binary. Preserving the symlink path via `Path.absolute()`
    keeps Python's PEP 405 `pyvenv.cfg` discovery intact instead of collapsing to the
    system interpreter.
    """
    root = REPO_ROOT if repo_root is None else Path(repo_root).expanduser().resolve()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    return candidate.absolute()


@dataclass(frozen=True)
class VoicePromptConfig:
    """Explicit voice conditioning prompt configuration with provenance and authorization policy.

    Defaults must use `technical_synthetic_prompt_config()`. Any custom voice prompt requires
    explicit `authorized=True`, non-empty exact transcript, explicit provenance, and a
    matching 64-character SHA-256 digest. Never infer consent from a file existing on disk.
    """

    audio_path: Path
    transcript: str
    provenance: str
    expected_sha256: str
    authorized: bool = False
    template_name: str = "tts_interleave_pair"

    @classmethod
    def authorized_custom(
        cls,
        *,
        audio_path: Path | str,
        transcript: str,
        provenance: str,
        expected_sha256: str,
        template_name: str = "tts_interleave_pair",
    ) -> "VoicePromptConfig":
        """Construct an explicitly authorized custom voice prompt configuration."""
        return cls(
            audio_path=Path(audio_path),
            transcript=transcript,
            provenance=provenance,
            expected_sha256=expected_sha256.lower().strip(),
            authorized=True,
            template_name=template_name,
        )


def technical_synthetic_prompt_config(
    repo_root: Path | str | None = None,
) -> VoicePromptConfig:
    """Return the pinned technical synthetic prompt matching v3/bench/coload.py.

    This is a synthetic technical probe voice, NOT an approved character voice and NOT a
    user voice recording.
    """
    return VoicePromptConfig(
        audio_path=resolve_repo_path(
            TECHNICAL_SYNTHETIC_PROMPT_AUDIO,
            None if repo_root is None else Path(repo_root),
        ),
        transcript=TECHNICAL_SYNTHETIC_PROMPT_TEXT,
        provenance=TECHNICAL_SYNTHETIC_PROMPT_PROVENANCE,
        expected_sha256=TECHNICAL_SYNTHETIC_PROMPT_SHA256,
        authorized=True,
        template_name="tts_interleave_pair",
    )


@dataclass(frozen=True)
class VerifiedVoicePrompt:
    """Validated prompt metadata safe to pass to the R2 worker."""

    audio_path: Path
    transcript: str
    provenance: str
    sha256: str
    template_name: str


def verify_voice_prompt_policy(
    prompt: VoicePromptConfig,
    *,
    repo_root: Path | None = None,
) -> VerifiedVoicePrompt:
    """Fail-closed validation of voice prompt authorization, transcript, file, and SHA-256."""
    if not isinstance(prompt, VoicePromptConfig):
        raise VoiceAssetPolicyError(
            f"voice_prompt must be a VoicePromptConfig, got {type(prompt).__name__}."
        )
    if not prompt.authorized:
        raise VoiceAssetPolicyError(
            "Refusing unauthorized voice prompt: explicit authorized=True is required "
            "(never infer consent from a local file)."
        )
    provenance = prompt.provenance.strip()
    if not provenance:
        raise VoiceAssetPolicyError("Voice prompt provenance must be a non-empty string.")
    transcript = prompt.transcript.strip()
    if not transcript:
        raise VoiceAssetPolicyError(
            "Paired voice prompt requires a non-empty exact transcript."
        )
    if prompt.template_name not in _SUPPORTED_TEMPLATES:
        raise VoiceAssetPolicyError(
            f"Unsupported prompt template_name={prompt.template_name!r}; "
            f"expected one of {sorted(_SUPPORTED_TEMPLATES)}."
        )
    expected_sha = prompt.expected_sha256.lower().strip()
    if not _SHA256_RE.match(expected_sha):
        raise VoiceAssetPolicyError(
            "Voice prompt requires an explicit 64-character lowercase SHA-256 digest."
        )

    resolved = resolve_repo_path(prompt.audio_path, repo_root=repo_root)
    if not resolved.is_file():
        raise VoiceAssetPolicyError(
            f"Voice prompt audio file not found: {resolved} (provenance={provenance!r})."
        )
    actual_sha = compute_file_sha256(resolved)
    if actual_sha != expected_sha:
        raise VoiceAssetPolicyError(
            f"Voice prompt SHA-256 mismatch for {resolved.name}: "
            f"expected {expected_sha}, got {actual_sha}."
        )

    return VerifiedVoicePrompt(
        audio_path=resolved,
        transcript=transcript,
        provenance=provenance,
        sha256=actual_sha,
        template_name=prompt.template_name,
    )
