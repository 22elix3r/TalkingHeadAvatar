"""Reproducible V3 first blind voice audition pilot for the approved banana01 still.

Implements V3_ONE_AVATAR_PLAN.md §1.3 and docs/v3/TRIALS.md §2 using locally verified
artifacts only (no human cloning, no legacy audio, no external uploads, no downloads):
1. Generates a small set of distinct, original synthetic adult female voice directions
   via pinned `dots-studio/dots.tts-mf-2steps-stts` (`instruction_tts` template, zero
   human reference audio) using a fixed ~9 s conversational English reference script.
2. Evaluates all voice directions on matched, disjoint original English evaluation lines
   covering: quiet aside, mid-sentence correction, numbers/prices/times, everyday
   extended explanation, and restart after cutoff.
3. Compares paired full-text synthesis (`template_name="tts"`) against genuinely paced
   incremental streaming (`template_name="tts_interleave_pair"` via `IncrementalTextFeeder`
   with wall-clock UTF-8 delta pacing and withheld continuations) using the exact
   paired reference WAV + exact transcript on every line.
4. Produces strictly anonymized playable 48 kHz PCM_16 WAVs, a blind listener form and
   CSV rating sheet under `<output-dir>/blind/`, and separate unblinded provenance,
   condition key, technical diagnostics (clipping, silences, tail cutoffs, pitch,
   speaker consistency, offline Whisper WER / repeated words / number readback, and
   streaming latency horizons), and validated R0 `events.jsonl` under `<output-dir>/private/`.

No voice selection or human preference winner is declared automatically.

Run offline CPU fixture pilot:
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.speech.audition \\
        --backend fixture --skip-asr --pace-scale 0 \\
        --references-dir v3/.local/voice_audition/fixture_refs \\
        --output-dir v3/artifacts/voice_audition/fixture_pilot

Run real GPU pilot (serialized with flock v3/.gpu.lock):
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 flock v3/.gpu.lock \\
        v3/.local/r2/.venv/bin/python -m v3.speech.audition \\
        --backend dots \\
        --references-dir v3/.local/voice_audition/references \\
        --output-dir v3/artifacts/voice_audition/pilot_v1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from v3.eval.probe_trace import export_events
from v3.speech.audition_diagnostics import (
    DEFAULT_LOCAL_WHISPER_CHECKPOINT,
    OfflineWhisperVerifier,
    analyze_waveform_diagnostics,
    check_critical_items,
    compute_word_error_metrics,
    detect_repeated_words,
    normalize_spoken_tokens,
    read_wav_mono_float32,
    verify_blind_pack_hygiene,
    write_clean_pcm16_wav,
)
from v3.speech.contracts import (
    PRESENTATION_SAMPLE_RATE,
    JsonlTraceWriter,
    TimelineClock,
    monotonic_ns,
    samples_to_ms,
)
from v3.speech.dots import (
    DOTS_DEFAULT_LOCAL_MODEL,
    DOTS_DEFAULT_LOCAL_SOURCE,
    DOTS_LICENSE,
    DotsBackendProtocol,
    DotsFixtureBackend,
    DotsIncrementalUtterance,
    DotsNativeBackend,
    compute_file_sha256,
)

# ---------------------------------------------------------------------------
# Approved character still anchor (read-only verification, never mutated)
# ---------------------------------------------------------------------------

APPROVED_STILL_PATH: Path = Path("v3/.local/r1/banana01/master-720.png")
APPROVED_STILL_EXPECTED_SHA256: str = (
    "f8439a5ad4d1db38f0e5a1363b2ee350152cf57dfda0202aba628ba3f8ced25c"
)

# ---------------------------------------------------------------------------
# Original synthetic reference prompt & voice directions (zero human cloning)
# ---------------------------------------------------------------------------

REFERENCE_PROMPT_TEXT: str = (
    "Honestly, I'd rather take the quieter trail by the lake than fight weekend traffic. "
    "If we leave around nine, we can grab coffee on the way and still have the whole afternoon free."
)


@dataclass(frozen=True)
class VoiceDirectionSpec:
    """One original synthetic adult female voice direction designed purely from text."""

    direction_id: str
    short_label: str
    design_seed: int
    instruction_prefix: str
    design_notes: str
    fixture_f0_hz: float


DEFAULT_VOICE_DIRECTIONS: tuple[VoiceDirectionSpec, ...] = (
    VoiceDirectionSpec(
        direction_id="warm_grounded",
        short_label="Warm grounded lower-mid adult female",
        design_seed=202,
        instruction_prefix=(
            "A clear, natural woman in her late twenties with a balanced mid-range voice, "
            "understated friendly tone, unhurried everyday conversation in a quiet room: "
        ),
        design_notes=(
            "Observed scout acoustic profile: warm grounded lower-mid female register (~177 Hz), "
            "relaxed everyday conversational cadence without announcer polish."
        ),
        fixture_f0_hz=178.0,
    ),
    VoiceDirectionSpec(
        direction_id="soft_reflective",
        short_label="Soft-spoken close-mic reflective adult female",
        design_seed=203,
        instruction_prefix=(
            "A soft-spoken, thoughtful adult woman with a gentle, close-up conversational voice, "
            "calm cadence, and subtle natural pauses in a quiet home room: "
        ),
        design_notes=(
            "Observed scout acoustic profile: gentle close-mic female register (~210 Hz), "
            "quiet natural pauses and subtle breathing."
        ),
        fixture_f0_hz=210.0,
    ),
    VoiceDirectionSpec(
        direction_id="clear_everyday",
        short_label="Clear lightly brighter everyday adult female",
        design_seed=301,
        instruction_prefix=(
            "A warm, natural adult woman in her early thirties with an understated, calm, "
            "slightly low conversational voice speaking quietly in a home room: "
        ),
        design_notes=(
            "Observed scout acoustic profile: crisp, friendly mid-bright female register (~226 Hz), "
            "even articulation and approachable everyday phrasing."
        ),
        fixture_f0_hz=226.0,
    ),
    VoiceDirectionSpec(
        direction_id="calm_british",
        short_label="Calm understated British/international adult female",
        design_seed=303,
        instruction_prefix=(
            "A gentle, grounded South Asian woman in her late twenties speaking relaxed, "
            "unhurried, clear conversational English in a quiet room: "
        ),
        design_notes=(
            "Observed scout acoustic profile: poised, calm gentle British/Commonwealth-inflected "
            "female register (~216 Hz), understated conversational rhythm. Prompt verbatim preserved "
            "for exact reproducibility."
        ),
        fixture_f0_hz=216.0,
    ),
)

# ---------------------------------------------------------------------------
# Disjoint matched original evaluation lines + realistic paced UTF-8 deltas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvaluationLineSpec:
    """One original conversational evaluation line with realistic incremental UTF-8 deltas."""

    line_id: str
    category: str
    category_label: str
    text: str
    paced_deltas: tuple[tuple[str, float], ...]
    critical_items: tuple[tuple[str, tuple[str, ...]], ...] = ()
    listening_focus: str = ""

    def __post_init__(self) -> None:
        joined = "".join(delta for delta, _ in self.paced_deltas)
        if joined != self.text:
            raise ValueError(
                f"paced_deltas concatenation does not match text for {self.line_id}: "
                f"{joined!r} != {self.text!r}"
            )


DEFAULT_EVALUATION_LINES: tuple[EvaluationLineSpec, ...] = (
    EvaluationLineSpec(
        line_id="L01_quiet_aside",
        category="quiet_aside",
        category_label="Quiet aside",
        text=(
            "Just between us, I don't think he actually read past the first page, "
            "though he kept nodding anyway."
        ),
        paced_deltas=(
            ("Just ", 0.04),
            ("between ", 0.045),
            ("us, ", 0.14),
            ("I don't ", 0.05),
            ("think he ", 0.05),
            ("actually ", 0.05),
            ("read past ", 0.055),
            ("the first ", 0.05),
            ("page, ", 0.14),
            ("though he ", 0.05),
            ("kept nod", 0.045),
            ("ding anyway.", 0.045),
        ),
        critical_items=(
            ("first page", ("first page",)),
            ("nodding anyway", ("nodding anyway",)),
        ),
        listening_focus=(
            "Lowered-key conversational intimacy, natural contraction ('don't'), no broadcast stiffness."
        ),
    ),
    EvaluationLineSpec(
        line_id="L02_correction",
        category="correction",
        category_label="Mid-sentence correction",
        text=(
            "We could meet near the north entrance—actually, no, "
            "let's do the courtyard behind the library, it's much quieter there."
        ),
        paced_deltas=(
            ("We could ", 0.04),
            ("meet near ", 0.05),
            ("the north ", 0.05),
            ("entrance", 0.06),
            ("—actually, ", 0.16),
            ("no, ", 0.12),
            ("let's do ", 0.05),
            ("the court", 0.045),
            ("yard behind ", 0.055),
            ("the library, ", 0.13),
            ("it's much ", 0.05),
            ("quieter there.", 0.05),
        ),
        critical_items=(
            ("north entrance", ("north entrance",)),
            ("courtyard", ("courtyard",)),
            ("library", ("library",)),
        ),
        listening_focus=(
            "Natural self-repair pivot across em-dash ('entrance—actually, no'), smooth recovery without pitch reset."
        ),
    ),
    EvaluationLineSpec(
        line_id="L03_numbers",
        category="numbers",
        category_label="Numbers, price, and time",
        text=(
            "The two tickets came to $18.75 total, and the doors open at 6:45 p.m. "
            "in room 204, not 240."
        ),
        paced_deltas=(
            ("The two ", 0.04),
            ("tickets ", 0.05),
            ("came to $18", 0.05),
            (".75 ", 0.06),
            ("total, ", 0.13),
            ("and the ", 0.045),
            ("doors open ", 0.05),
            ("at 6:45 ", 0.055),
            ("p.m. ", 0.12),
            ("in room 20", 0.05),
            ("4, ", 0.11),
            ("not 240.", 0.05),
        ),
        critical_items=(
            ("$18.75", ("$18.75", "18.75", "eighteen dollars and seventy five cents", "eighteen seventy five")),
            ("6:45 p.m.", ("6:45 p.m.", "6:45 pm", "6 45 pm", "six forty five p m")),
            ("204", ("204", "two oh four", "two zero four", "two hundred four", "two hundred and four")),
            ("240", ("240", "two forty", "two hundred forty", "two hundred and forty")),
        ),
        listening_focus=(
            "Accurate currency, time, and room-number readback without decimal splitting, abbreviation glitches, or clipped ending."
        ),
    ),
    EvaluationLineSpec(
        line_id="L04_extended_explanation",
        category="extended_explanation",
        category_label="Everyday extended explanation",
        text=(
            "The tricky part with making sourdough at home isn't the kneading at all, "
            "it's just waiting long enough in a cool kitchen. "
            "Most recipes say four hours, which sounds tidy on paper, except winter rooms "
            "run five or six degrees colder than a bakery. "
            "So I usually watch how the dough feels instead of the clock—once it looks "
            "lightly domed and springs back slowly when you press it, you're ready to shape it."
        ),
        paced_deltas=(
            ("The tricky ", 0.04),
            ("part with ", 0.045),
            ("making sour", 0.045),
            ("dough at home ", 0.055),
            ("isn't the ", 0.045),
            ("kneading ", 0.045),
            ("at all, ", 0.12),
            ("it's just ", 0.045),
            ("waiting long ", 0.05),
            ("enough in a ", 0.05),
            ("cool kitchen. ", 0.16),
            ("Most recipes ", 0.05),
            ("say four ", 0.045),
            ("hours, ", 0.11),
            ("which sounds ", 0.05),
            ("tidy on ", 0.045),
            ("paper, ", 0.12),
            ("except winter ", 0.05),
            ("rooms run ", 0.05),
            ("five or six ", 0.055),
            ("degrees colder ", 0.055),
            ("than a bakery. ", 0.16),
            ("So I usually ", 0.05),
            ("watch how ", 0.045),
            ("the dough ", 0.045),
            ("feels instead ", 0.05),
            ("of the clock", 0.05),
            ("—once it ", 0.12),
            ("looks lightly ", 0.05),
            ("domed and ", 0.045),
            ("springs back ", 0.05),
            ("slowly when ", 0.05),
            ("you press it, ", 0.12),
            ("you're ready ", 0.05),
            ("to shape it.", 0.05),
        ),
        critical_items=(
            ("sourdough", ("sourdough",)),
            ("four hours", ("four hours", "4 hours")),
            ("five or six degrees", ("five or six degrees", "5 or 6 degrees")),
            ("shape it", ("shape it",)),
        ),
        listening_focus=(
            "Sustained multi-sentence prosody, natural breaths between sentences, voice stability without drift or monotony."
        ),
    ),
    EvaluationLineSpec(
        line_id="L05_restart",
        category="restart",
        category_label="Restart after interruption",
        text=(
            "Got it—scratch Tuesday then. Let's keep Thursday afternoon open instead, "
            "and I'll send the shorter version in five minutes."
        ),
        paced_deltas=(
            ("Got it", 0.04),
            ("—scratch ", 0.11),
            ("Tuesday ", 0.05),
            ("then. ", 0.14),
            ("Let's keep ", 0.05),
            ("Thursday ", 0.05),
            ("afternoon ", 0.055),
            ("open instead, ", 0.12),
            ("and I'll send ", 0.05),
            ("the shorter ", 0.05),
            ("version in ", 0.05),
            ("five minutes.", 0.05),
        ),
        critical_items=(
            ("Tuesday", ("tuesday",)),
            ("Thursday afternoon", ("thursday afternoon",)),
            ("five minutes", ("five minutes", "5 minutes")),
        ),
        listening_focus=(
            "Clean responsive restart after cutoff, crisp onset, no leftover momentum or hurried tail."
        ),
    ),
)

# ---------------------------------------------------------------------------
# Excluded / unavailable resource record (candid provenance)
# ---------------------------------------------------------------------------

RESOURCE_AVAILABILITY_NOTES: list[dict[str, str]] = [
    {
        "resource": "dots-studio/dots.tts-mf-2steps-stts (pinned local v3/.local/r2)",
        "status": "used",
        "license": "Apache-2.0",
        "notes": (
            "SHA-256 verified weights and pinned source commit 4cf7d6b13f42066f97784e7d7cf2a9ed5f956997. "
            "Used for synthetic text-described voice design (instruction_tts, zero human prompt audio), "
            "paired full-text synthesis (tts), and paired genuinely paced incremental streaming (tts_interleave_pair)."
        ),
    },
    {
        "resource": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "status": "not_locally_cached",
        "license": "Apache-2.0",
        "notes": (
            "Not present in local Hugging Face cache (~3.5 GB download disallowed for this bounded local pilot). "
            "Remains an optional future voice-design comparison if provisioned explicitly."
        ),
    },
    {
        "resource": "Qwen/Qwen3-TTS-12Hz-1.7B-Base & OpenMOSS-Team/MOSS-TTS-Realtime",
        "status": "not_locally_cached",
        "license": "Apache-2.0",
        "notes": (
            "Not present in local Hugging Face cache; sequential multi-provider comparison remains an open R2 gate."
        ),
    },
    {
        "resource": "ResembleAI/chatterbox (local HF cache)",
        "status": "excluded",
        "license": "MIT",
        "notes": (
            "Explicitly excluded: ships only a single pre-baked conds.pt speaker pickle of unvetted voice provenance, "
            "lacks text-to-voice-design or incremental token streaming, and is outside the V3 shortlist."
        ),
    },
    {
        "resource": "espeak-ng / flite (system binaries)",
        "status": "excluded",
        "license": "GPL-3.0 / BSD",
        "notes": "Excluded: robotic formant/concatenative synthesis does not represent a plausible human conversational voice.",
    },
    {
        "resource": "openai-whisper base.en (/mnt/data/runtime-caches/whisper/base.en.pt)",
        "status": "diagnostic_only",
        "license": "MIT",
        "notes": "Used strictly offline for automated WER, repeated-word, trailing-truncation, and number-readback diagnostics.",
    },
]

# ---------------------------------------------------------------------------
# Helpers: hardware provenance, deterministic seeding, speaker embeddings
# ---------------------------------------------------------------------------


def _collect_provenance_metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "git_head": None,
        "gpu_name": None,
        "gpu_driver": None,
        "gpu_total_mib": None,
        "torch_version": None,
        "transformers_version": None,
    }
    try:
        meta["git_head"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, timeout=2.0
        ).strip()
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 3:
                meta["gpu_name"] = parts[0]
                meta["gpu_driver"] = parts[1]
                meta["gpu_total_mib"] = float(parts[2])
    except Exception:
        pass
    try:
        import torch

        meta["torch_version"] = str(torch.__version__)
    except Exception:
        pass
    try:
        import transformers

        meta["transformers_version"] = str(transformers.__version__)
    except Exception:
        pass
    return meta


def _seed_native_rng(seed: int) -> None:
    try:
        from dots_tts.utils.util import seed_everything

        seed_everything(int(seed))
    except Exception:
        random.seed(int(seed))
        np.random.seed(int(seed) % (2**32 - 1))


def _derive_utterance_seed(base_seed: int, direction_id: str, line_id: str) -> int:
    h = hashlib.blake2b(
        f"{base_seed}:{direction_id}:{line_id}".encode("utf-8"),
        digest_size=4,
    ).digest()
    return 1000 + (int.from_bytes(h, "little") % 100_000)


def _extract_speaker_embedding(backend: DotsBackendProtocol, wav_path: Path) -> np.ndarray | None:
    """Extract L2-normalized CAM++ 512-dim speaker embedding when using native dots backend."""
    runtime = getattr(backend, "runtime", None)
    if runtime is None:
        return None
    import torch

    prompt_audio = runtime._load_prompt_audio(str(wav_path))
    with torch.no_grad():
        pa_prep, _ = runtime.model._prepare_prompt_audio_for_conditioning(prompt_audio)
        emb = (
            runtime.model.xvector_extractor(pa_prep.to(runtime.device)[None, :])
            .detach()
            .float()
            .cpu()
            .reshape(-1)
            .numpy()
        )
    norm = float(np.linalg.norm(emb))
    return (emb / norm) if norm > 1e-12 else emb


def _cosine_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    return round(float(np.dot(a, b)), 4)


def _synthesize_fixture_waveform(
    text: str,
    *,
    f0_hz: float,
    seed: int,
    sample_rate: int = PRESENTATION_SAMPLE_RATE,
    mode_offset_hz: float = 0.0,
) -> np.ndarray:
    """Generate deterministic speech-like envelope synthetic PCM for offline CPU fixture tests."""
    words = max(1, len(normalize_spoken_tokens(text)))
    rng = np.random.default_rng(int(seed))
    lead_sil = np.zeros(int(sample_rate * 0.08), dtype=np.float32)
    trail_sil = np.zeros(int(sample_rate * 0.12), dtype=np.float32)
    segments: list[np.ndarray] = [lead_sil]
    for idx in range(words):
        dur_s = 0.22 + float(rng.uniform(0.0, 0.08))
        n = int(sample_rate * dur_s)
        t = np.arange(n, dtype=np.float64) / float(sample_rate)
        freq = f0_hz + mode_offset_hz + 12.0 * np.sin(2.0 * np.pi * 1.5 * t + idx)
        phase = 2.0 * np.pi * np.cumsum(freq) / float(sample_rate)
        env = np.sin(np.pi * np.linspace(0.0, 1.0, n)) ** 0.7
        sig = 0.22 * env * (0.65 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.10 * np.sin(3.0 * phase))
        segments.append(sig.astype(np.float32))
        gap_s = 0.06 if idx % 6 != 5 else 0.18
        segments.append(np.zeros(int(sample_rate * gap_s), dtype=np.float32))
    segments.append(trail_sil)
    return np.concatenate(segments).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Stage 1: Generate immutable synthetic adult female reference voices
# ---------------------------------------------------------------------------


def generate_synthetic_references(
    backend: DotsBackendProtocol,
    *,
    references_dir: Path,
    directions: Sequence[VoiceDirectionSpec] = DEFAULT_VOICE_DIRECTIONS,
    reference_text: str = REFERENCE_PROMPT_TEXT,
    reuse_existing: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray | None]]:
    """Generate or verify synthetic adult female reference WAVs with zero human prompt audio."""
    references_dir = Path(references_dir)
    references_dir.mkdir(parents=True, exist_ok=True)
    ref_records: dict[str, dict[str, Any]] = {}
    ref_embeddings: dict[str, np.ndarray | None] = {}
    ref_word_count = len(normalize_spoken_tokens(reference_text))

    for spec in directions:
        wav_path = references_dir / f"{spec.direction_id}.wav"
        t0 = monotonic_ns()
        if reuse_existing and wav_path.is_file():
            pcm, sr = read_wav_mono_float32(wav_path)
            gen_ms = 0.0
            wav_meta = {
                "path": str(wav_path),
                "sample_rate": sr,
                "samples": int(len(pcm)),
                "duration_ms": round(samples_to_ms(len(pcm), sr), 3),
                "sha256": compute_file_sha256(wav_path),
                "size_bytes": wav_path.stat().st_size,
            }
            generation_source = "reused_local_synthetic_reference"
        elif isinstance(backend, DotsNativeBackend):
            import torch

            _seed_native_rng(spec.design_seed)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            res = backend.runtime.generate(
                text=spec.instruction_prefix + reference_text,
                template_name="instruction_tts",
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            gen_ms = (monotonic_ns() - t0) / 1e6
            pcm = res["audio"].detach().float().cpu().squeeze().numpy().astype(np.float32)
            sr = int(res["sample_rate"])
            wav_meta = write_clean_pcm16_wav(wav_path, pcm, sample_rate=sr)
            generation_source = "dots_instruction_tts_unconditional_synthetic"
        else:
            pcm = _synthesize_fixture_waveform(
                reference_text,
                f0_hz=spec.fixture_f0_hz,
                seed=spec.design_seed,
                sample_rate=backend.sample_rate,
            )
            gen_ms = (monotonic_ns() - t0) / 1e6
            sr = int(backend.sample_rate)
            wav_meta = write_clean_pcm16_wav(wav_path, pcm, sample_rate=sr)
            generation_source = "synthetic_fixture_reference"

        acoustics = analyze_waveform_diagnostics(
            pcm,
            sample_rate=sr,
            reference_word_count=ref_word_count,
        )
        emb = _extract_speaker_embedding(backend, wav_path)
        ref_embeddings[spec.direction_id] = emb

        ref_records[spec.direction_id] = {
            "direction_id": spec.direction_id,
            "short_label": spec.short_label,
            "design_seed": spec.design_seed,
            "instruction_prefix": spec.instruction_prefix,
            "reference_text": reference_text,
            "design_notes": spec.design_notes,
            "provenance_category": "original_synthetic_female_no_human_cloning",
            "generation_source": generation_source,
            "generation_elapsed_ms": round(gen_ms, 3),
            "wav": wav_meta,
            "acoustics": acoustics.to_dict(),
        }

    # Compute pairwise CAM++ speaker distinctiveness across directions
    dir_ids = [d.direction_id for d in directions]
    pairwise_sim: dict[str, dict[str, float | None]] = {
        a: {b: _cosine_similarity(ref_embeddings[a], ref_embeddings[b]) for b in dir_ids}
        for a in dir_ids
    }
    manifest = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "trace_kind": backend.trace_kind,
        "model_repo": backend.model_repo,
        "model_revision": backend.model_revision,
        "reference_text": reference_text,
        "directions": ref_records,
        "pairwise_speaker_cosine_similarity": pairwise_sim,
    }
    (references_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return ref_records, ref_embeddings


# ---------------------------------------------------------------------------
# Stage 2: Matched synthesis (paired full-text vs genuinely paced incremental)
# ---------------------------------------------------------------------------


def _run_fulltext_paired(
    backend: DotsBackendProtocol,
    *,
    direction: VoiceDirectionSpec,
    ref_wav_path: Path,
    ref_text: str,
    line: EvaluationLineSpec,
    utterance_seed: int,
    speaker_scale: float = 1.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Synthesize one line with complete text visible before patch 0 (paired conditioning)."""
    res_before = backend.sample_resources()
    t0 = monotonic_ns()
    if isinstance(backend, DotsNativeBackend):
        import torch

        _seed_native_rng(utterance_seed)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        out = backend.runtime.generate(
            text=line.text,
            prompt_audio_path=str(ref_wav_path),
            prompt_text=ref_text,
            template_name="tts",
            speaker_scale=speaker_scale,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (monotonic_ns() - t0) / 1e6
        pcm = out["audio"].detach().float().cpu().squeeze().numpy().astype(np.float32)
        sr = int(out["sample_rate"])
        template_name = "tts"
    else:
        pcm = _synthesize_fixture_waveform(
            line.text,
            f0_hz=direction.fixture_f0_hz,
            seed=utterance_seed,
            sample_rate=backend.sample_rate,
            mode_offset_hz=0.0,
        )
        elapsed_ms = (monotonic_ns() - t0) / 1e6
        sr = int(backend.sample_rate)
        template_name = "tts_fixture"

    res_after = backend.sample_resources()
    dur_s = len(pcm) / float(sr) if sr > 0 else 0.0
    acoustics = analyze_waveform_diagnostics(
        pcm,
        sample_rate=sr,
        reference_word_count=len(normalize_spoken_tokens(line.text)),
    )
    useful_s = max(0.0, (acoustics.duration_ms - acoustics.initial_silence_ms) / 1000.0)
    timing = {
        "delivery_mode": "fulltext_paired",
        "template_name": template_name,
        "utterance_seed": utterance_seed,
        "elapsed_ms": round(elapsed_ms, 3),
        "first_pcm_ms": round(elapsed_ms, 3),
        "first_useful_speech_ms": round(elapsed_ms, 3),
        "useful_pcm_160ms_arrival_ms": round(elapsed_ms, 3),
        "audio_duration_ms": round(dur_s * 1000.0, 3),
        "rtf_total": round((elapsed_ms / 1000.0) / dur_s, 4) if dur_s > 0 else None,
        "rtf_useful": round((elapsed_ms / 1000.0) / useful_s, 4) if useful_s > 0 else None,
        "incremental_input_used": False,
        "pcm_emitted_before_last_delta_ms": 0.0,
        "useful_speech_emitted_before_last_delta_ms": 0.0,
        "prefix_stability_violations": 0,
        "resources_before": res_before,
        "resources_after": res_after,
    }
    return pcm, timing


def _run_paced_incremental_paired(
    backend: DotsBackendProtocol,
    clock: TimelineClock,
    *,
    run_id: str,
    session_id: str,
    direction: VoiceDirectionSpec,
    ref_wav_path: Path,
    ref_text: str,
    line: EvaluationLineSpec,
    utterance_seed: int,
    pace_scale: float = 1.0,
    speaker_scale: float = 1.5,
    trace_writer: JsonlTraceWriter | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Synthesize one line with genuinely paced incremental UTF-8 deltas + paired prompt."""
    turn_id = f"{direction.direction_id}__{line.line_id}__paced_inc"
    if isinstance(backend, DotsNativeBackend):
        _seed_native_rng(utterance_seed)

    utt = DotsIncrementalUtterance(
        backend,
        clock,
        run_id=run_id,
        session_id=session_id,
        turn_id=turn_id,
        cold_or_warm="warm",
        prompt_audio_path=str(ref_wav_path),
        prompt_text=ref_text,
        template_name="tts_interleave",  # automatically upgrades to tts_interleave_pair
        speaker_scale=speaker_scale,
        trace_writer=trace_writer,
    )

    deltas = list(line.paced_deltas)
    stream_t0 = monotonic_ns()
    pcm_samples_before_last_delta = 0
    useful_samples_before_last_delta = 0
    tokens_before_last_delta = 0

    for idx, (delta_text, delay_s) in enumerate(deltas):
        if delay_s > 0 and pace_scale > 0:
            time.sleep(delay_s * pace_scale)
        if idx == len(deltas) - 1:
            # Snapshot BEFORE pushing the final UTF-8 chunk of the sentence!
            pcm_samples_before_last_delta = utt.total_valid_samples_48k
            useful_samples_before_last_delta = utt.total_useful_speech_samples_48k
            tokens_before_last_delta = utt.summary().tokens_pushed
        utt.push_text_delta(delta_text)

    text_stream_duration_ms = (monotonic_ns() - stream_t0) / 1e6
    pcm_samples_before_finish = utt.total_valid_samples_48k
    useful_samples_before_finish = utt.total_useful_speech_samples_48k
    utt.finish_text()
    utt_summary = utt.summary()

    if isinstance(backend, DotsNativeBackend):
        pcm = utt.concatenated_valid_pcm()
    else:
        # Preserve fixture utterance span accounting while exporting speech-like test waveform
        pcm = _synthesize_fixture_waveform(
            line.text,
            f0_hz=direction.fixture_f0_hz,
            seed=utterance_seed + 17,
            sample_rate=clock.sample_rate,
            mode_offset_hz=2.5,
        )

    timing = {
        "delivery_mode": "paced_incremental_paired",
        "template_name": utt_summary.template_name,
        "utterance_seed": utterance_seed,
        "pace_scale": float(pace_scale),
        "delta_count": len(deltas),
        "text_stream_duration_ms": round(text_stream_duration_ms, 3),
        "session_start_ms": utt_summary.session_start_ms,
        "elapsed_ms": utt_summary.elapsed_ms,
        "first_pcm_ms": utt_summary.horizons_ms.get("first_pcm_ms"),
        "first_useful_speech_ms": utt_summary.horizons_ms.get("first_useful_speech_ms"),
        "useful_pcm_160ms_arrival_ms": utt_summary.horizons_ms.get("useful_pcm_160ms_arrival_ms"),
        "horizons_ms": utt_summary.horizons_ms,
        "horizons_from_first_token_ms": utt_summary.horizons_from_first_token_ms,
        "max_inter_chunk_gap_ms": utt_summary.max_inter_chunk_gap_ms,
        "audio_duration_ms": round(samples_to_ms(len(pcm), clock.sample_rate), 3),
        "stream_valid_samples_48k": utt_summary.total_valid_samples_48k,
        "rtf_total": utt_summary.rtf_total,
        "rtf_useful": utt_summary.rtf_useful,
        "incremental_input_used": True,
        "tokens_pushed_total": utt_summary.tokens_pushed,
        "tokens_pushed_before_last_delta": tokens_before_last_delta,
        "decoded_patches": utt_summary.decoded_patches,
        "empty_vocoder_returns": utt_summary.empty_vocoder_returns,
        "pcm_emitted_before_last_delta_samples_48k": pcm_samples_before_last_delta,
        "pcm_emitted_before_last_delta_ms": round(
            samples_to_ms(pcm_samples_before_last_delta, clock.sample_rate), 3
        ),
        "useful_speech_emitted_before_last_delta_ms": round(
            samples_to_ms(useful_samples_before_last_delta, clock.sample_rate), 3
        ),
        "pcm_emitted_before_finish_ms": round(
            samples_to_ms(pcm_samples_before_finish, clock.sample_rate), 3
        ),
        "useful_speech_emitted_before_finish_ms": round(
            samples_to_ms(useful_samples_before_finish, clock.sample_rate), 3
        ),
        "prefix_stability_violations": utt_summary.prefix_stability_violations,
        "resources_before": utt_summary.resources_before,
        "resources_peak": utt_summary.resources_peak,
        "resources_after": utt_summary.resources_after,
    }
    return pcm, timing


# ---------------------------------------------------------------------------
# Stage 3: Build strictly anonymized blind listening pack + separate private key
# ---------------------------------------------------------------------------


def _build_blind_forms(
    *,
    blind_dir: Path,
    part1_entries: list[dict[str, Any]],
    part2_pairs: list[dict[str, Any]],
    still_rel_hint: str,
) -> None:
    """Write blind README, human rating form (Markdown), and machine-readable CSV template."""
    readme_lines = [
        "# Blind Voice Audition Pack (Pilot)",
        "",
        "Listen in order using headphones or desk speakers at normal call volume.",
        "Do **not** open any files outside this `blind/` directory until all ratings are recorded.",
        "",
        "## How to run this blind session (~10–15 minutes)",
        "",
        "1. **Part 1 — Voice Candidates (sound-only first, then with the approved still):**",
        "   - Open `part1_voices/voice_a/` through `part1_voices/voice_d/`.",
        "   - First listen **sound-only** across all five lines (`01` through `05`) for each candidate.",
        f"   - Then open the approved still (`{still_rel_hint}`) at normal call size and replay 2–3 lines per candidate to judge whether the voice feels like the same person.",
        "   - Fill in Part 1 of `blind_listener_form.md` (or `blind_ratings_template.csv`).",
        "",
        "2. **Part 2 — Matched Side-by-Side Delivery Pairs:**",
        "   - Open `part2_delivery_ab/pair_01/` through `part2_delivery_ab/pair_20/`.",
        "   - Each pair has two clips (`sample_x.wav` and `sample_y.wav`) of the same line in the same voice using two different synthesis paths in randomized order.",
        "   - Record whether you prefer `X`, `Y`, or `Tie`, and note any audible defects.",
        "",
        "3. **Scoring scale (1–5):**",
        "   - `1` = obviously broken or synthetic",
        "   - `2` = distracting flaws",
        "   - `3` = plausible with noticeable artifacts",
        "   - `4` = natural, minor flaws only",
        "   - `5` = genuinely human conversational call quality",
        "",
        "No voice has been selected yet. Human review decides which direction (if any) moves forward.",
        "",
    ]
    (blind_dir / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")

    # Markdown blind listener form
    form_lines = [
        "# Blind Listener Rating Form — Character Voice Pilot",
        "",
        "- **Listener ID / initials:** `___________`",
        "- **Playback device (headphones / speakers):** `___________`",
        "- **Date:** `___________`",
        f"- **Approved still for face+voice pass:** `{still_rel_hint}`",
        "",
        "Rating rubric: `1` = obviously broken/robotic, `3` = plausible with distracting artifacts, `5` = genuinely human call quality.",
        "Record exact timestamps (`mm:ss`) wherever the illusion breaks (announcer tone, clipped consonant, odd pause, repeated word, number misread, abrupt ending).",
        "",
        "## Part 1 — Voice Direction & Face+Voice Fit",
        "",
        "Listen to each candidate sound-only first, then replay while viewing the approved still.",
        "",
    ]

    voices_seen: list[str] = []
    by_voice: dict[str, list[dict[str, Any]]] = {}
    for item in part1_entries:
        vc = item["voice_code"]
        if vc not in by_voice:
            voices_seen.append(vc)
            by_voice[vc] = []
        by_voice[vc].append(item)

    for vc in voices_seen:
        form_lines.append(f"### Candidate `{vc}`")
        form_lines.append("")
        form_lines.append("| Clip | Category | File | Target text | Naturalness (1-5) | Prosody (1-5) | Defects & timestamps |")
        form_lines.append("| --- | --- | --- | --- | :---: | :---: | --- |")
        for item in by_voice[vc]:
            form_lines.append(
                f"| `{item['blind_clip_id']}` | {item['category_label']} | `{item['wav_rel_path']}` "
                f"| {item['prompt_text']} |  |  |  |"
            )
        form_lines.extend(
            [
                "",
                f"**Overall candidate `{vc}` ratings (1–5):**",
                "- Human conversational realism (sound-only): `[ ]`",
                "- Voice warmth & absence of announcer cadence: `[ ]`",
                "- Clarity on numbers / corrections / extended speech: `[ ]`",
                "- **Face+voice fit with approved still:** `[ ]` *(Does this feel like the same individual?)*",
                "- Notes / why it worked or broke: `____________________________________________`",
                "",
            ]
        )

    form_lines.extend(
        [
            "### Part 1 Candidate Ranking (optional after rating all candidates)",
            "",
            "- Most plausible overall for this character: `___________`",
            "- Any candidate immediately rejected (and why): `___________`",
            "",
            "---",
            "",
            "## Part 2 — Matched Side-by-Side Delivery Comparison (Blind A/B)",
            "",
            "Each pair uses the same voice and same text via two synthesis paths in randomized order.",
            "Record `X`, `Y`, or `Tie`, plus any audible difference in phrasing, pauses, numbers, or endings.",
            "",
            "| Pair | Category | Sample X | Sample Y | Target text | Preference (X/Y/Tie) | Audible differences / defects |",
            "| --- | --- | --- | --- | --- | :---: | --- |",
        ]
    )
    for pair in part2_pairs:
        form_lines.append(
            f"| `{pair['pair_id']}` | {pair['category_label']} | `{pair['sample_x_rel_path']}` "
            f"| `{pair['sample_y_rel_path']}` | {pair['prompt_text']} |  |  |"
        )
    form_lines.append("")
    (blind_dir / "blind_listener_form.md").write_text("\n".join(form_lines), encoding="utf-8")

    # Machine-readable CSV template
    csv_path = blind_dir / "blind_ratings_template.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "section",
                "item_id",
                "group_code",
                "category",
                "file_primary",
                "file_secondary",
                "naturalness_1_5",
                "prosody_1_5",
                "clarity_1_5",
                "face_voice_fit_1_5",
                "ab_preference_x_y_tie",
                "defect_timestamps",
                "notes",
            ]
        )
        for item in part1_entries:
            writer.writerow(
                [
                    "part1_voice",
                    item["blind_clip_id"],
                    item["voice_code"],
                    item["category"],
                    item["wav_rel_path"],
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )
        for pair in part2_pairs:
            writer.writerow(
                [
                    "part2_ab",
                    pair["pair_id"],
                    "",
                    pair["category"],
                    pair["sample_x_rel_path"],
                    pair["sample_y_rel_path"],
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def run_voice_audition(
    backend: DotsBackendProtocol,
    *,
    output_dir: Path,
    references_dir: Path,
    run_id: str = "pilot_v1",
    directions: Sequence[VoiceDirectionSpec] = DEFAULT_VOICE_DIRECTIONS,
    lines: Sequence[EvaluationLineSpec] = DEFAULT_EVALUATION_LINES,
    reference_text: str = REFERENCE_PROMPT_TEXT,
    base_seed: int = 42,
    blind_seed: int = 20261228,
    pace_scale: float = 1.0,
    speaker_scale: float = 1.5,
    reuse_references: bool = False,
    still_path: Path = APPROVED_STILL_PATH,
    asr_checkpoint: Path | None = DEFAULT_LOCAL_WHISPER_CHECKPOINT,
    asr_device: str = "cpu",
    skip_asr: bool = False,
    release_backend_before_asr: bool = False,
) -> dict[str, Any]:
    """Execute the complete reproducible V3 blind voice audition pilot."""
    output_dir = Path(output_dir)
    blind_dir = output_dir / "blind"
    private_dir = output_dir / "private"
    raw_wav_dir = private_dir / "raw_wavs"
    blind_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    raw_wav_dir.mkdir(parents=True, exist_ok=True)

    # Read-only verification of the approved portrait still
    still_resolved = Path(still_path)
    still_sha = compute_file_sha256(still_resolved) if still_resolved.is_file() else None
    still_matches = still_sha == APPROVED_STILL_EXPECTED_SHA256 if still_sha else False

    # 1. Generate (or reuse verified) original synthetic adult female reference WAVs
    ref_records, ref_embeddings = generate_synthetic_references(
        backend,
        references_dir=references_dir,
        directions=directions,
        reference_text=reference_text,
        reuse_existing=reuse_references,
    )

    # 2. Synthesize matched grid: every direction × every evaluation line × {fulltext, paced_incremental}
    clock = TimelineClock(clock_id="presentation_48k", sample_rate=PRESENTATION_SAMPLE_RATE)
    session_id = f"v3_voice_audition_{run_id}"
    trace_path = private_dir / "trace.jsonl"
    hardware = _collect_provenance_metadata()

    header_metadata: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "trace_kind": backend.trace_kind,
        "backend_name": backend.backend_name,
        "model_repo": backend.model_repo,
        "model_revision": backend.model_revision,
        "code_revision": backend.code_revision,
        "license": DOTS_LICENSE,
        "source_sample_rate_hz": backend.sample_rate,
        "target_sample_rate_hz": clock.sample_rate,
        "base_seed": int(base_seed),
        "blind_seed": int(blind_seed),
        "pace_scale": float(pace_scale),
        "speaker_scale": float(speaker_scale),
        "approved_still_path": str(still_resolved),
        "approved_still_sha256": still_sha,
        "approved_still_matches_manifest_anchor": still_matches,
        "hardware": hardware,
    }

    clip_records: list[dict[str, Any]] = []
    clip_embeddings: dict[str, np.ndarray | None] = {}

    with JsonlTraceWriter(trace_path, metadata=header_metadata) as trace:
        for direction in directions:
            ref_wav_path = Path(ref_records[direction.direction_id]["wav"]["path"])
            ref_emb = ref_embeddings[direction.direction_id]
            for line in lines:
                utt_seed = _derive_utterance_seed(
                    base_seed, direction.direction_id, line.line_id
                )
                ref_words = len(normalize_spoken_tokens(line.text))

                # Condition A: paired full-text
                pcm_full, timing_full = _run_fulltext_paired(
                    backend,
                    direction=direction,
                    ref_wav_path=ref_wav_path,
                    ref_text=reference_text,
                    line=line,
                    utterance_seed=utt_seed,
                    speaker_scale=speaker_scale,
                )
                cid_full = f"{direction.direction_id}__{line.line_id}__fulltext_paired"
                wav_full_path = raw_wav_dir / f"{cid_full}.wav"
                wav_full_meta = write_clean_pcm16_wav(
                    wav_full_path, pcm_full, sample_rate=clock.sample_rate
                )
                acoustics_full = analyze_waveform_diagnostics(
                    pcm_full,
                    sample_rate=clock.sample_rate,
                    reference_word_count=ref_words,
                )
                emb_full = _extract_speaker_embedding(backend, wav_full_path)
                clip_embeddings[cid_full] = emb_full

                # Condition B: paired genuinely paced incremental streaming
                clock.advance_silence(2400, session=session_id, turn=f"gap_{direction.direction_id}_{line.line_id}")
                pcm_inc, timing_inc = _run_paced_incremental_paired(
                    backend,
                    clock,
                    run_id=run_id,
                    session_id=session_id,
                    direction=direction,
                    ref_wav_path=ref_wav_path,
                    ref_text=reference_text,
                    line=line,
                    utterance_seed=utt_seed,
                    pace_scale=pace_scale,
                    speaker_scale=speaker_scale,
                    trace_writer=trace,
                )
                cid_inc = f"{direction.direction_id}__{line.line_id}__paced_incremental_paired"
                wav_inc_path = raw_wav_dir / f"{cid_inc}.wav"
                wav_inc_meta = write_clean_pcm16_wav(
                    wav_inc_path, pcm_inc, sample_rate=clock.sample_rate
                )
                acoustics_inc = analyze_waveform_diagnostics(
                    pcm_inc,
                    sample_rate=clock.sample_rate,
                    reference_word_count=ref_words,
                )
                emb_inc = _extract_speaker_embedding(backend, wav_inc_path)
                clip_embeddings[cid_inc] = emb_inc

                pair_spk_sim = _cosine_similarity(emb_full, emb_inc)

                for cid, mode, wav_meta, acoustics, timing, emb in (
                    (cid_full, "fulltext_paired", wav_full_meta, acoustics_full, timing_full, emb_full),
                    (cid_inc, "paced_incremental_paired", wav_inc_meta, acoustics_inc, timing_inc, emb_inc),
                ):
                    clip_records.append(
                        {
                            "clip_key": cid,
                            "direction_id": direction.direction_id,
                            "direction_label": direction.short_label,
                            "line_id": line.line_id,
                            "category": line.category,
                            "category_label": line.category_label,
                            "prompt_text": line.text,
                            "delivery_mode": mode,
                            "reference_wav_path": str(ref_wav_path),
                            "reference_wav_sha256": ref_records[direction.direction_id]["wav"]["sha256"],
                            "reference_text": reference_text,
                            "wav": wav_meta,
                            "acoustics": acoustics.to_dict(),
                            "timing": timing,
                            "speaker_cosine_to_ref": _cosine_similarity(emb, ref_emb),
                            "speaker_cosine_matched_delivery_pair": pair_spk_sim,
                            "asr": None,
                        }
                    )

    # Export canonical R0-validated events.jsonl for all DotsIncrementalUtterance spans
    events_path = export_events(trace_path)

    # Optionally free TTS VRAM before loading local Whisper diagnostic model
    if release_backend_before_asr and isinstance(backend, DotsNativeBackend):
        try:
            import torch

            if hasattr(backend, "_runtime"):
                backend._runtime = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # 3. Optional strictly offline Whisper ASR diagnostics (references + all synthesized clips)
    asr_provenance: dict[str, Any] = {
        "available": False,
        "skipped": bool(skip_asr),
        "checkpoint_path": str(asr_checkpoint) if asr_checkpoint else None,
    }
    if not skip_asr and asr_checkpoint is not None:
        verifier = OfflineWhisperVerifier(asr_checkpoint, device=asr_device)
        asr_provenance = verifier.provenance()
        if verifier.available:
            for d_id, rec in ref_records.items():
                hyp = verifier.transcribe(Path(rec["wav"]["path"])) or ""
                rec["asr"] = {
                    "transcript": hyp,
                    "wer_metrics": compute_word_error_metrics(reference_text, hyp),
                    "repeated_words": detect_repeated_words(hyp, reference_text),
                }
            line_by_id = {ln.line_id: ln for ln in lines}
            for rec in clip_records:
                ln = line_by_id[rec["line_id"]]
                hyp = verifier.transcribe(Path(rec["wav"]["path"])) or ""
                rec["asr"] = {
                    "transcript": hyp,
                    "wer_metrics": compute_word_error_metrics(ln.text, hyp),
                    "repeated_words": detect_repeated_words(hyp, ln.text),
                    "critical_items": check_critical_items(hyp, ln.critical_items),
                }

    # 4. Assemble strictly anonymized blind listening pack + separate private condition key
    rng = random.Random(int(blind_seed))
    voice_codes = [f"voice_{chr(ord('a') + i)}" for i in range(len(directions))]
    shuffled_dirs = list(directions)
    rng.shuffle(shuffled_dirs)
    dir_to_blind_voice = {d.direction_id: vc for d, vc in zip(shuffled_dirs, voice_codes)}

    clip_by_triple = {
        (r["direction_id"], r["line_id"], r["delivery_mode"]): r for r in clip_records
    }

    # Part 1: Voice candidate audition (blind voice_a..d, each speaking all 5 matched lines
    # via the real live target path: paired paced incremental streaming)
    part1_blind_entries: list[dict[str, Any]] = []
    part1_key_entries: list[dict[str, Any]] = []

    for vc, direction in zip(voice_codes, shuffled_dirs):
        vc_dir = blind_dir / "part1_voices" / vc
        vc_dir.mkdir(parents=True, exist_ok=True)
        for line_idx, line in enumerate(lines, start=1):
            src_rec = clip_by_triple[(direction.direction_id, line.line_id, "paced_incremental_paired")]
            blind_clip_id = f"{vc}_{line_idx:02d}"
            dest_wav = vc_dir / f"{line_idx:02d}_{line.category}.wav"
            # Re-write strictly clean PCM_16 bytes with zero metadata chunks
            pcm_copy, sr_copy = read_wav_mono_float32(Path(src_rec["wav"]["path"]))
            blind_wav_meta = write_clean_pcm16_wav(dest_wav, pcm_copy, sample_rate=sr_copy)
            rel_path = dest_wav.relative_to(blind_dir).as_posix()

            part1_blind_entries.append(
                {
                    "blind_clip_id": blind_clip_id,
                    "voice_code": vc,
                    "line_number": line_idx,
                    "category": line.category,
                    "category_label": line.category_label,
                    "wav_rel_path": rel_path,
                    "duration_ms": blind_wav_meta["duration_ms"],
                    "sample_rate": blind_wav_meta["sample_rate"],
                    "sha256": blind_wav_meta["sha256"],
                    "prompt_text": line.text,
                    "listening_focus": line.listening_focus,
                }
            )
            part1_key_entries.append(
                {
                    "blind_clip_id": blind_clip_id,
                    "voice_code": vc,
                    "direction_id": direction.direction_id,
                    "direction_label": direction.short_label,
                    "design_seed": direction.design_seed,
                    "line_id": line.line_id,
                    "delivery_mode": "paced_incremental_paired",
                    "source_clip_key": src_rec["clip_key"],
                    "blind_wav_rel_path": rel_path,
                    "sha256": blind_wav_meta["sha256"],
                }
            )

    # Part 2: Matched randomized blind A/B pairs (same voice & text, full-text vs paced-incremental)
    pair_specs: list[tuple[VoiceDirectionSpec, EvaluationLineSpec]] = [
        (d, ln) for d in directions for ln in lines
    ]
    rng.shuffle(pair_specs)

    part2_blind_pairs: list[dict[str, Any]] = []
    part2_key_pairs: list[dict[str, Any]] = []

    for pair_idx, (direction, line) in enumerate(pair_specs, start=1):
        pair_id = f"pair_{pair_idx:02d}"
        pair_dir = blind_dir / "part2_delivery_ab" / pair_id
        pair_dir.mkdir(parents=True, exist_ok=True)

        rec_full = clip_by_triple[(direction.direction_id, line.line_id, "fulltext_paired")]
        rec_inc = clip_by_triple[(direction.direction_id, line.line_id, "paced_incremental_paired")]

        # Independent fair coin flip per pair
        if rng.random() < 0.5:
            rec_x, rec_y = rec_full, rec_inc
        else:
            rec_x, rec_y = rec_inc, rec_full

        pcm_x, sr_x = read_wav_mono_float32(Path(rec_x["wav"]["path"]))
        pcm_y, sr_y = read_wav_mono_float32(Path(rec_y["wav"]["path"]))
        meta_x = write_clean_pcm16_wav(pair_dir / "sample_x.wav", pcm_x, sample_rate=sr_x)
        meta_y = write_clean_pcm16_wav(pair_dir / "sample_y.wav", pcm_y, sample_rate=sr_y)

        rel_x = (pair_dir / "sample_x.wav").relative_to(blind_dir).as_posix()
        rel_y = (pair_dir / "sample_y.wav").relative_to(blind_dir).as_posix()

        part2_blind_pairs.append(
            {
                "pair_id": pair_id,
                "category": line.category,
                "category_label": line.category_label,
                "sample_x_rel_path": rel_x,
                "sample_y_rel_path": rel_y,
                "sample_x_duration_ms": meta_x["duration_ms"],
                "sample_y_duration_ms": meta_y["duration_ms"],
                "sample_x_sha256": meta_x["sha256"],
                "sample_y_sha256": meta_y["sha256"],
                "prompt_text": line.text,
                "listening_focus": line.listening_focus,
            }
        )
        part2_key_pairs.append(
            {
                "pair_id": pair_id,
                "voice_code": dir_to_blind_voice[direction.direction_id],
                "direction_id": direction.direction_id,
                "line_id": line.line_id,
                "sample_x_mode": rec_x["delivery_mode"],
                "sample_y_mode": rec_y["delivery_mode"],
                "sample_x_clip_key": rec_x["clip_key"],
                "sample_y_clip_key": rec_y["clip_key"],
                "sample_x_sha256": meta_x["sha256"],
                "sample_y_sha256": meta_y["sha256"],
            }
        )

    still_hint = str(still_resolved)
    _build_blind_forms(
        blind_dir=blind_dir,
        part1_entries=part1_blind_entries,
        part2_pairs=part2_blind_pairs,
        still_rel_hint=still_hint,
    )

    blind_manifest = {
        "schema_version": 1,
        "status": "blind_listening_open_no_winner_declared",
        "sample_rate_hz": PRESENTATION_SAMPLE_RATE,
        "approved_still_path": still_hint,
        "approved_still_sha256": still_sha,
        "part1_voice_candidates": {
            "voice_codes": voice_codes,
            "clips": part1_blind_entries,
        },
        "part2_delivery_ab_pairs": part2_blind_pairs,
        "note": (
            "All voice labels and A/B orders are randomized and anonymized. "
            "Human listening review is required before selecting any character voice."
        ),
    }
    (blind_dir / "blind_manifest.json").write_text(
        json.dumps(blind_manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    # Strictly enforce blind-pack hygiene (fails loudly on any leak!)
    hygiene = verify_blind_pack_hygiene(blind_dir)
    if not hygiene["ok"]:
        raise RuntimeError(
            "Blind pack hygiene check failed: " + json.dumps(hygiene["issues"], indent=2)
        )

    # 5. Aggregate technical diagnostics & write separate private artifacts
    def _mode_summary(mode_name: str) -> dict[str, Any]:
        subset = [r for r in clip_records if r["delivery_mode"] == mode_name]
        if not subset:
            return {}
        wers = [r["asr"]["wer_metrics"]["wer"] for r in subset if r.get("asr")]
        rep_flags = [r["asr"]["repeated_words"]["repeated_word_flag"] for r in subset if r.get("asr")]
        trunc_flags = [r["asr"]["wer_metrics"]["trailing_truncation_suspected"] for r in subset if r.get("asr")]
        crit_ok = [
            r["asr"]["critical_items"]["all_critical_matched"]
            for r in subset
            if r.get("asr") and r["asr"]["critical_items"]["total_critical_items"] > 0
        ]
        spk_sims = [r["speaker_cosine_to_ref"] for r in subset if r["speaker_cosine_to_ref"] is not None]
        first_useful = [
            r["timing"]["first_useful_speech_ms"]
            for r in subset
            if r["timing"].get("first_useful_speech_ms") is not None
        ]
        h160 = [
            r["timing"]["useful_pcm_160ms_arrival_ms"]
            for r in subset
            if r["timing"].get("useful_pcm_160ms_arrival_ms") is not None
        ]
        rtfs = [r["timing"]["rtf_total"] for r in subset if r["timing"].get("rtf_total") is not None]
        max_gaps = [
            r["timing"]["max_inter_chunk_gap_ms"]
            for r in subset
            if r["timing"].get("max_inter_chunk_gap_ms") is not None
        ]
        early_useful = [
            r["timing"]["useful_speech_emitted_before_last_delta_ms"]
            for r in subset
            if r["timing"].get("useful_speech_emitted_before_last_delta_ms") is not None
        ]
        return {
            "clip_count": len(subset),
            "clipping_flagged_count": sum(1 for r in subset if r["acoustics"]["clipping_flag"]),
            "long_silence_flagged_count": sum(1 for r in subset if r["acoustics"]["long_silence_flag"]),
            "abrupt_tail_flagged_count": sum(1 for r in subset if r["acoustics"]["abrupt_tail_flag"]),
            "max_peak_abs": round(max(r["acoustics"]["peak_abs"] for r in subset), 5),
            "initial_silence_ms_median": round(
                float(np.median([r["acoustics"]["initial_silence_ms"] for r in subset])), 2
            ),
            "max_internal_silence_ms_max": round(
                max(r["acoustics"]["max_internal_silence_ms"] for r in subset), 2
            ),
            "prefix_stability_violations_total": sum(
                int(r["timing"].get("prefix_stability_violations", 0)) for r in subset
            ),
            "first_useful_speech_ms_median": (
                round(float(np.median(first_useful)), 2) if first_useful else None
            ),
            "useful_160ms_arrival_ms_median": (
                round(float(np.median(h160)), 2) if h160 else None
            ),
            "rtf_total_median": round(float(np.median(rtfs)), 4) if rtfs else None,
            "max_inter_chunk_gap_ms_max": round(max(max_gaps), 2) if max_gaps else None,
            "clips_emitting_useful_speech_before_last_delta": sum(1 for x in early_useful if x > 0),
            "useful_speech_before_last_delta_ms_median": (
                round(float(np.median(early_useful)), 2) if early_useful else None
            ),
            "speaker_cosine_to_ref_min": round(min(spk_sims), 4) if spk_sims else None,
            "speaker_cosine_to_ref_median": (
                round(float(np.median(spk_sims)), 4) if spk_sims else None
            ),
            "asr_wer_mean": round(float(np.mean(wers)), 4) if wers else None,
            "asr_wer_max": round(max(wers), 4) if wers else None,
            "asr_repeated_word_flagged_count": sum(1 for f in rep_flags if f) if rep_flags else None,
            "asr_trailing_truncation_flagged_count": (
                sum(1 for f in trunc_flags if f) if trunc_flags else None
            ),
            "asr_critical_items_all_matched_clips": (
                f"{sum(1 for ok in crit_ok if ok)}/{len(crit_ok)}" if crit_ok else None
            ),
        }

    dir_ids = [d.direction_id for d in directions]
    pairwise_ref_sim = {
        a: {b: _cosine_similarity(ref_embeddings[a], ref_embeddings[b]) for b in dir_ids}
        for a in dir_ids
    }

    condition_key = {
        "schema_version": 1,
        "warning": "PRIVATE UNBLINDED CONDITION KEY — DO NOT OPEN BEFORE COMPLETING BLIND RATINGS.",
        "run_id": run_id,
        "trace_kind": backend.trace_kind,
        "blind_seed": int(blind_seed),
        "voice_code_map": {
            vc: {
                "direction_id": d.direction_id,
                "short_label": d.short_label,
                "design_seed": d.design_seed,
                "instruction_prefix": d.instruction_prefix,
                "design_notes": d.design_notes,
                "reference_wav": ref_records[d.direction_id]["wav"],
                "reference_text": reference_text,
            }
            for vc, d in zip(voice_codes, shuffled_dirs)
        },
        "part1_clips": part1_key_entries,
        "part2_ab_pairs": part2_key_pairs,
    }
    key_path = private_dir / "condition_key.json"
    key_path.write_text(json.dumps(condition_key, indent=2, sort_keys=True), encoding="utf-8")

    diagnostics = {
        "schema_version": 1,
        "run_id": run_id,
        "trace_kind": backend.trace_kind,
        "human_preference_status": "open_pending_blind_human_review",
        "blind_pack_hygiene": hygiene,
        "summary_by_delivery_mode": {
            "fulltext_paired": _mode_summary("fulltext_paired"),
            "paced_incremental_paired": _mode_summary("paced_incremental_paired"),
        },
        "reference_pairwise_speaker_cosine_similarity": pairwise_ref_sim,
        "references": ref_records,
        "clips": clip_records,
    }
    diag_path = private_dir / "diagnostics.json"
    diag_path.write_text(json.dumps(diagnostics, indent=2, sort_keys=True), encoding="utf-8")

    provenance = {
        "schema_version": 1,
        "run_id": run_id,
        "timestamp_utc": header_metadata["timestamp_utc"],
        "trace_kind": backend.trace_kind,
        "backend_name": backend.backend_name,
        "model_repo": backend.model_repo,
        "model_revision": backend.model_revision,
        "code_revision": backend.code_revision,
        "license": DOTS_LICENSE,
        "artifact_verification": (
            backend.verification.to_dict() if hasattr(backend, "verification") else None
        ),
        "approved_still": {
            "path": str(still_resolved),
            "expected_sha256": APPROVED_STILL_EXPECTED_SHA256,
            "observed_sha256": still_sha,
            "matches_expected": still_matches,
        },
        "reference_text": reference_text,
        "voice_directions": [asdict(d) for d in directions],
        "evaluation_lines": [asdict(ln) for ln in lines],
        "parameters": {
            "base_seed": int(base_seed),
            "blind_seed": int(blind_seed),
            "pace_scale": float(pace_scale),
            "speaker_scale": float(speaker_scale),
            "reuse_references": bool(reuse_references),
            "precision": getattr(backend, "precision", None),
            "optimize": getattr(backend, "optimize", None),
        },
        "asr_verifier": asr_provenance,
        "hardware": hardware,
        "resource_availability": RESOURCE_AVAILABILITY_NOTES,
        "paths": {
            "blind_dir": str(blind_dir),
            "blind_listener_form": str(blind_dir / "blind_listener_form.md"),
            "blind_ratings_csv": str(blind_dir / "blind_ratings_template.csv"),
            "blind_manifest": str(blind_dir / "blind_manifest.json"),
            "private_condition_key": str(key_path),
            "private_diagnostics": str(diag_path),
            "private_trace": str(trace_path),
            "private_events": str(events_path),
            "references_dir": str(references_dir),
        },
    }
    prov_path = private_dir / "run_provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "run_id": run_id,
        "trace_kind": backend.trace_kind,
        "blind_dir": str(blind_dir),
        "private_dir": str(private_dir),
        "blind_hygiene_ok": hygiene["ok"],
        "events_path": str(events_path),
        "summary_by_delivery_mode": diagnostics["summary_by_delivery_mode"],
        "provenance_path": str(prov_path),
        "condition_key_path": str(key_path),
        "diagnostics_path": str(diag_path),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the V3 first blind voice audition pilot (no human cloning, no auto-selection)."
    )
    parser.add_argument(
        "--backend",
        choices=("fixture", "dots"),
        default="fixture",
        help="Use 'fixture' for offline CPU dry runs or 'dots' for pinned local GPU inference.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DOTS_DEFAULT_LOCAL_MODEL,
        help="Verified local dots STTS model directory.",
    )
    parser.add_argument(
        "--dots-src-dir",
        type=Path,
        default=DOTS_DEFAULT_LOCAL_SOURCE,
        help="Pinned local dots.tts src directory.",
    )
    parser.add_argument(
        "--references-dir",
        type=Path,
        default=Path("v3/.local/voice_audition/references"),
        help="Ignored local directory for generated synthetic female reference WAVs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("v3/artifacts/voice_audition/pilot_v1"),
        help="Ignored output directory for blind/ and private/ audition artifacts.",
    )
    parser.add_argument("--run-id", default="pilot_v1")
    parser.add_argument("--precision", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--optimize", action="store_true")
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--blind-seed", type=int, default=20261228)
    parser.add_argument("--pace-scale", type=float, default=1.0)
    parser.add_argument("--speaker-scale", type=float, default=1.5)
    parser.add_argument("--reuse-references", action="store_true")
    parser.add_argument(
        "--asr-checkpoint",
        type=Path,
        default=DEFAULT_LOCAL_WHISPER_CHECKPOINT,
        help="Local cached Whisper .pt file for offline transcript/repeated-word diagnostics.",
    )
    parser.add_argument("--asr-device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--skip-asr", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.backend == "dots":
        backend: DotsBackendProtocol = DotsNativeBackend(
            args.model_dir,
            dots_src_dir=args.dots_src_dir,
            precision=args.precision,
            optimize=bool(args.optimize),
            seed=int(args.base_seed),
        )
        asr_dev = "cuda" if args.asr_device == "auto" else args.asr_device
        release_before_asr = True
    else:
        backend = DotsFixtureBackend()
        asr_dev = "cpu" if args.asr_device == "auto" else args.asr_device
        release_before_asr = False

    result = run_voice_audition(
        backend,
        output_dir=args.output_dir,
        references_dir=args.references_dir,
        run_id=args.run_id,
        base_seed=args.base_seed,
        blind_seed=args.blind_seed,
        pace_scale=args.pace_scale,
        speaker_scale=args.speaker_scale,
        reuse_references=bool(args.reuse_references),
        asr_checkpoint=args.asr_checkpoint,
        asr_device=asr_dev,
        skip_asr=bool(args.skip_asr),
        release_backend_before_asr=release_before_asr,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
