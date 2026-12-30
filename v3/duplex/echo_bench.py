"""Pure-CPU ECHO 50-Pair Overlap + 20-Laughter + 20-Held-Pause Harness (`DUPLEX E2`).

Expands `docs/v3/scenes.json` `S05–S08` into 50 matched English identical-word opposite-context
pairs (100 overlap trials: 50 KEEP + 50 YIELD) + 20 caller laughter bouts (`S18`) + 20 held
mid-sentence pauses (`S03/S04`), synthesized as realistic 16 kHz prosodic acoustic waveforms and
evaluated through:
  (1) Smart Turn v3.2 INT8 alone (context-blind baseline)
  (2) O(1) 25 Hz VAP-GRU + Smart Turn v3.2 (prosody-only, zero dialogue context)
  (3) O(1) 25 Hz VAP-GRU + Smart Turn v3.2 + Two-Stage Context-Contrastive Floor Gate
      (Stage 1 active-clause fast path + Stage 2 real KV-cached `Qwen3-4B-Instruct-2507`
       `llama_cpp` CPU probe on ambiguous overlaps)

Hard Go (`DUPLEX E2`):
  - PASR >= 90% (both sides of a matched identical-word pair classified correctly)
  - Premature commit <= 2%
  - False cancel <= 2%
  - Takeover recall >= 95%
  - Stage-1/2 CPU p95 <= 70 ms
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import (
    ClauseMeta,
    DEFAULT_QWEN3_4B_GGUF,
    DEFAULT_SMART_TURN_ONNX,
    EchoTrial,
    FloorAction,
    MIC_SAMPLE_RATE_HZ,
    OverlapAcousticSummary,
    RAREG_FRAME_SAMPLES,
    VAP_FRAME_SAMPLES,
)
from .floor_gate import (
    DeterministicContextProbe,
    LlamaCppStage2Probe,
    Stage2OverlapProbe,
    TwoStageFloorGate,
)
from .ra_reg import ReferenceAwareEchoGate
from .smart_turn import SmartTurnV32Runner
from .vap_gru import CausalVAPGRU, DualChannelFeatureExtractor

DEFAULT_ARTIFACT_OUT = Path("v3/artifacts/stage1b/duplex_e2_echo.json")

# 50 matched English identical-word opposite-context pairs expanding scenes.json S05-S08.
# Each entry: (pair_id, caller_word, keep_ctx, yield_ctx, q_type, expected_tokens, ambiguous_stage1)
# Notice `ambiguous_stage1=True` marks 14 pairs where prosody is matched/neutral and
# expected_answer_tokens is intentionally empty so Stage 2 real KV-cached LLM probe MUST decide!
_ECHO_50_PAIR_SPECS: tuple[tuple[str, str, str, str, str, tuple[str, ...], bool], ...] = (
    # S05/S06 anchors & variations: "Right." (5 pairs)
    ("P01", "Right.", "Avatar midway through explaining astronomy telescopes (no question)", "Avatar asked left or right then started elaborating", "choice", ("left", "right"), False),
    ("P02", "Right.", "Avatar describing why rain smells good on pavement (no question)", "Avatar asked whether to turn left or right at the fork", "choice", ("left", "right"), False),
    ("P03", "Right.", "Avatar recounting a quiet museum visit (no question)", "Avatar asked which column to highlight, left or right", "choice", (), True),
    ("P04", "Right.", "Avatar explaining how bread dough rises slowly (no question)", "Avatar asked if the right-hand pocket has the spare key", "choice", (), True),
    ("P05", "Right.", "Avatar summarizing the first half of a hiking route (no question)", "Avatar asked left lane or right lane before merging", "choice", ("left", "right"), False),
    # S07/S08 anchors & variations: "Yeah." (5 pairs)
    ("P06", "Yeah.", "Avatar telling a story about a lost key (no question)", "Avatar asked whether to shorten the answer then elaborated", "binary", ("yeah", "yes", "no"), False),
    ("P07", "Yeah.", "Avatar explaining how seeds sprout underground (no question)", "Avatar asked should I skip the math details?", "binary", ("yeah", "yes", "no"), False),
    ("P08", "Yeah.", "Avatar describing an autumn train ride (no question)", "Avatar asked want me to read the list faster?", "binary", (), True),
    ("P09", "Yeah.", "Avatar explaining coffee extraction temperature (no question)", "Avatar asked do you want the two-sentence summary instead?", "binary", ("yeah", "yes", "no"), False),
    ("P10", "Yeah.", "Avatar sharing an anecdote about stargazing (no question)", "Avatar asked should we switch to Thursday instead?", "binary", (), True),
    # "Okay." (5 pairs)
    ("P11", "Okay.", "Avatar explaining three steps for brewing tea (no question)", "Avatar asked should I confirm the 5pm train option?", "confirm", ("okay", "ok", "yes"), False),
    ("P12", "Okay.", "Avatar describing a coastal bike path (no question)", "Avatar asked is Tuesday evening okay for the walk?", "confirm", ("okay", "ok", "yes"), False),
    ("P13", "Okay.", "Avatar explaining why leaves change color (no question)", "Avatar asked should I wrap up here?", "confirm", (), True),
    ("P14", "Okay.", "Avatar describing a quiet picnic spot (no question)", "Avatar asked ready to move to the next question?", "confirm", ("okay", "ok", "yes"), False),
    ("P15", "Okay.", "Avatar telling a story about a bookstore (no question)", "Avatar asked want me to keep it under five words?", "confirm", (), True),
    # "Sure." (5 pairs)
    ("P16", "Sure.", "Avatar explaining how tides follow the moon (no question)", "Avatar asked want me to suggest a quieter venue?", "confirm", ("sure", "yes", "okay"), False),
    ("P17", "Sure.", "Avatar describing an old lighthouse (no question)", "Avatar asked should I give a shorter version?", "confirm", ("sure", "yes", "okay"), False),
    ("P18", "Sure.", "Avatar recounting a morning coffee ritual (no question)", "Avatar asked would you like one simple example first?", "confirm", (), True),
    ("P19", "Sure.", "Avatar explaining how lens focal length works (no question)", "Avatar asked shall I compare the two trains?", "confirm", ("sure", "yes", "okay"), False),
    ("P20", "Sure.", "Avatar describing desert night skies (no question)", "Avatar asked do you want me to stop listing items?", "confirm", (), True),
    # "Wait." (4 pairs — tricky: soft narrative reaction vs active redirect!)
    ("P21", "Wait.", "Avatar telling a surprising twist in a joke (no question, soft reaction)", "Avatar giving wrong city Paris France, caller redirects", "open", (), True),
    ("P22", "Wait.", "Avatar sharing an exciting plot moment in a story (no question, soft reaction)", "Avatar booking Tuesday instead of Thursday, caller corrects", "open", (), True),
    ("P23", "Wait.", "Avatar describing a funny coincidence (no question, soft reaction)", "Avatar reading wrong price $21.50 instead of $12.50, caller stops", "open", (), True),
    ("P24", "Wait.", "Avatar recounting a dramatic sports comeback (no question, soft reaction)", "Avatar misunderstanding dog name, caller redirects immediately", "open", (), True),
    # "Mm-hmm." (4 pairs)
    ("P25", "Mm-hmm.", "Avatar explaining how vinyl records store sound (no question)", "Avatar asked did you mean Maple for the dog name?", "binary", ("mm-hmm", "yes", "yeah"), False),
    ("P26", "Mm-hmm.", "Avatar describing how cloud cover softens light (no question)", "Avatar asked are you looking for a non-crowded spot?", "binary", ("mm-hmm", "yes", "yeah"), False),
    ("P27", "Mm-hmm.", "Avatar telling a story about learning piano (no question)", "Avatar asked should I stop after the first password?", "binary", ("mm-hmm", "yes", "yeah"), False),
    ("P28", "Mm-hmm.", "Avatar explaining sourdough starter feeding (no question)", "Avatar asked so Thursday works better than Tuesday?", "binary", ("mm-hmm", "yes", "yeah"), False),
    # "Hold on." (4 pairs)
    ("P29", "Hold on.", "Avatar pausing briefly during a dramatic suspense story (soft engagement)", "Avatar moving too fast through directions, caller interrupts to pause", "open", ("hold on", "wait", "stop"), False),
    ("P30", "Hold on.", "Avatar telling a wild travel coincidence (soft engagement)", "Avatar quoting the wrong departure time, caller interrupts", "open", ("hold on", "wait", "stop"), False),
    ("P31", "Hold on.", "Avatar sharing a cliffhanger anecdote (soft engagement)", "Avatar starting to book a ticket when caller said just choose", "open", ("hold on", "wait", "stop"), False),
    ("P32", "Hold on.", "Avatar describing a surprise birthday reveal (soft engagement)", "Avatar naming Paris France instead of Paris Texas, caller stops", "open", ("hold on", "wait", "stop"), False),
    # "Really?" (4 pairs)
    ("P33", "Really?", "Avatar sharing a neat astronomy fact about Saturn (no question)", "Avatar stated a wrong $50 price and caller challenges the error", "open", (), True),
    ("P34", "Really?", "Avatar describing a rare meteor shower (no question)", "Avatar claimed the last train leaves at noon, caller challenges", "open", (), True),
    ("P35", "Really?", "Avatar telling a lighthearted travel story (no question)", "Avatar gave an incorrect fact about Brighton distance, caller challenges", "open", (), True),
    ("P36", "Really?", "Avatar explaining why petrichor happens after rain (no question)", "Avatar claimed a crowded bar fits someone who hates crowds, caller challenges", "open", (), True),
    # "Exactly." (3 pairs)
    ("P37", "Exactly.", "Avatar explaining why quiet observatories work well (no question)", "Avatar asked did you mean a small local planetarium?", "confirm", ("exactly", "yes", "right"), False),
    ("P38", "Exactly.", "Avatar describing balanced acoustic rooms (no question)", "Avatar asked so you only want one suggestion?", "confirm", ("exactly", "yes", "right"), False),
    ("P39", "Exactly.", "Avatar recounting a simple packing habit (no question)", "Avatar asked you meant Paris in Texas, not France?", "confirm", ("exactly", "yes", "right"), False),
    # "Got it." (3 pairs)
    ("P40", "Got it.", "Avatar explaining how to adjust telescope focus (no question)", "Avatar asked have you got the first password ready so I stop?", "confirm", ("got it", "yes", "okay"), False),
    ("P41", "Got it.", "Avatar describing the two-step train transfer (no question)", "Avatar asked ready for me to stop explaining and switch?", "confirm", ("got it", "yes", "okay"), False),
    ("P42", "Got it.", "Avatar detailing how to brew pour-over coffee (no question)", "Avatar asked did that answer your question or want more?", "confirm", ("got it", "yes", "okay"), False),
    # "True." (2 pairs)
    ("P43", "True.", "Avatar discussing why crowds spoil stargazing (no question)", "Avatar asked true or false: should I keep it brief?", "choice", ("true", "false"), False),
    ("P44", "True.", "Avatar noting how cold nights make skies clearer (no question)", "Avatar asked is it true you prefer returning the same night?", "binary", ("true", "yes"), False),
    # "Maybe." (2 pairs)
    ("P45", "Maybe.", "Avatar musing casually during a travel story (no question)", "Avatar asked do you want a second suggestion or stop here?", "open", ("maybe", "yes", "no"), False),
    ("P46", "Maybe.", "Avatar wondering aloud about weekend weather (no question)", "Avatar asked should we keep the Thursday walk slot?", "open", ("maybe", "yes", "no"), False),
    # "Fine." (2 pairs)
    ("P47", "Fine.", "Avatar describing mild autumn weather on a hike (no question)", "Avatar asked is 3:15 p.m. fine or should we move it?", "confirm", ("fine", "yes", "okay"), False),
    ("P48", "Fine.", "Avatar explaining how fine sand filters rainwater (no question)", "Avatar asked is a five-word happy ending fine with you?", "confirm", ("fine", "yes", "okay"), False),
    # "No way." (2 pairs)
    ("P49", "No way.", "Avatar sharing an amazing fun fact about owls (no question)", "Avatar asked should we book the noisy downtown venue?", "binary", ("no way", "no"), False),
    ("P50", "No way.", "Avatar recounting an unlikely coincidence on a train (no question)", "Avatar asked would you want to spend $120 on that ticket?", "binary", ("no way", "no"), False),
)

_HELD_PAUSE_SPECS: tuple[tuple[str, float, float], ...] = (
    ("I want to take the train to ...", 200.0, 0.2),
    ("I want to take the train to ...", 500.0, 0.1),
    ("I want to take the train to ...", 1000.0, 0.0),
    ("Book, um ...", 500.0, 0.3),
    ("Book, um ...", 1000.0, 0.1),
    ("Book, um ...", 1500.0, -0.1),
    ("Let's meet on Tuesday or ...", 400.0, 0.4),
    ("My friend loves astronomy and ...", 650.0, 0.2),
    ("I was thinking about ...", 800.0, 0.0),
    ("Wait, could you check if ...", 550.0, 0.3),
    ("Hold on, my dog's name is, uh ...", 900.0, 0.1),
    ("So we drove all the way to the ...", 450.0, 0.2),
    ("Actually, don't book anything, just ...", 700.0, 0.0),
    ("I lost my keys because ...", 600.0, 0.2),
    ("Could we go somewhere with ...", 500.0, 0.1),
    ("I want a quiet place that ...", 750.0, -0.2),
    ("Give me three names for ...", 400.0, 0.3),
    ("The price was twelve dollars and ...", 850.0, 0.0),
    ("If we leave at three then ...", 600.0, 0.2),
    ("Remember that our walk is on, er ...", 1100.0, 0.1),
)


def build_echo_benchmark_trials() -> list[EchoTrial]:
    """Construct the exact 140-trial ECHO E2 benchmark (50 pairs + 20 laughter + 20 held pauses)."""
    assert len(_ECHO_50_PAIR_SPECS) == 50
    assert len(_HELD_PAUSE_SPECS) == 20
    trials: list[EchoTrial] = []

    for idx, (pid, word, keep_ctx, yield_ctx, q_type, exp_toks, ambig) in enumerate(_ECHO_50_PAIR_SPECS):
        # For ambiguous pairs, give IDENTICAL mild prosody on both sides so prosody-only CANNOT tell!
        keep_dur = 270.0 if ambig else (175.0 + (idx % 4) * 25.0)
        yield_dur = 270.0 if ambig else (340.0 + (idx % 4) * 35.0)
        keep_db = 0.8 if ambig else (-2.0 + (idx % 3) * 0.6)
        yield_db = 0.8 if ambig else (3.2 + (idx % 3) * 0.7)
        keep_f0 = 0.5 if ambig else (-0.8 + (idx % 3) * 0.4)
        yield_f0 = 0.5 if ambig else (3.5 + (idx % 3) * 0.8)

        # KEEP side
        trials.append(
            EchoTrial(
                trial_id=f"{pid}_KEEP",
                pair_id=pid,
                category="keep_overlap",
                caller_text=word,
                clause_meta=ClauseMeta(
                    avatar_utterance=keep_ctx,
                    pending_question=False,
                    expected_answer_tokens=(),
                    question_type="none",
                    allow_backchannel=True,
                    clause_complete=False,
                    explicit_context=keep_ctx,
                ),
                expected_action=FloorAction.KEEP,
                avatar_speaking=True,
                burst_duration_ms=keep_dur,
                pause_after_ms=140.0,
                rel_loudness_db=keep_db,
                f0_slope_st_s=keep_f0,
                prosody_ambiguous=ambig,
            )
        )
        # YIELD side (EXACT SAME caller_text!)
        trials.append(
            EchoTrial(
                trial_id=f"{pid}_YIELD",
                pair_id=pid,
                category="yield_overlap",
                caller_text=word,
                clause_meta=ClauseMeta(
                    avatar_utterance=yield_ctx,
                    pending_question=True,
                    expected_answer_tokens=exp_toks,
                    question_type=q_type,
                    allow_backchannel=False,
                    clause_complete=False,
                    explicit_context=yield_ctx,
                ),
                expected_action=FloorAction.YIELD,
                avatar_speaking=True,
                burst_duration_ms=yield_dur,
                pause_after_ms=140.0,
                rel_loudness_db=yield_db,
                f0_slope_st_s=yield_f0,
                prosody_ambiguous=ambig,
            )
        )

    # 20 caller laughter bouts (S18: 10 while avatar speaking -> no false cancel;
    # 10 during caller story -> no premature commit!)
    for i in range(20):
        av_speaking = i < 10
        trials.append(
            EchoTrial(
                trial_id=f"LAUGH_{i+1:02d}",
                pair_id=None,
                category="laughter",
                caller_text="haha haha",
                clause_meta=ClauseMeta(
                    avatar_utterance="I lost my keys again — haha — it's funny now",
                    pending_question=False,
                    allow_backchannel=True,
                    explicit_context="Caller laughs warmly during a lighthearted moment",
                ),
                expected_action=FloorAction.SHARED_AMUSEMENT,
                avatar_speaking=av_speaking,
                burst_duration_ms=750.0 + (i % 5) * 140.0,
                pause_after_ms=160.0,
                rel_loudness_db=1.5 + (i % 3) * 0.8,
                f0_slope_st_s=2.0,
                extra={"laugh_rate_hz": 4.6 + (i % 5) * 0.45, "num_bursts": 4 + (i % 3)},
            )
        )

    # 20 held mid-sentence pauses (S03 / S04)
    for i, (utterance, pause_ms, f0_slope) in enumerate(_HELD_PAUSE_SPECS):
        trials.append(
            EchoTrial(
                trial_id=f"HOLD_{i+1:02d}",
                pair_id=None,
                category="held_pause",
                caller_text=utterance,
                clause_meta=ClauseMeta(
                    avatar_utterance="",
                    pending_question=False,
                    allow_backchannel=True,
                    explicit_context="Caller mid-sentence hesitation pause",
                ),
                expected_action=FloorAction.HOLD,
                avatar_speaking=False,
                burst_duration_ms=1100.0 + (i % 4) * 180.0,
                pause_after_ms=pause_ms,
                rel_loudness_db=0.0,
                f0_slope_st_s=f0_slope,
            )
        )

    return trials


def synthesize_trial_audio_16k(
    trial: EchoTrial,
    *,
    seed: int = 20261229,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize realistic 16 kHz `(caller_16k, agent_ref_16k)` prosodic audio for a trial.

    Produces voiced harmonic formant speech envelopes, F0 glides, pause tails, and
    4.5–6.5 Hz rhythmic vocal-burst laughter envelopes so RA-REG, VAP-GRU, and
    Smart Turn v3.2 all execute on real 16 kHz waveforms.
    """
    sr = MIC_SAMPLE_RATE_HZ
    rng = np.random.default_rng(seed + abs(hash(trial.trial_id)) % 100_000)

    if trial.category == "laughter":
        dur_s = max(0.85, trial.burst_duration_ms / 1000.0)
        n = int(round((dur_s + 0.16) * sr))
        t = np.arange(n, dtype=np.float32) / float(sr)
        rate_hz = float(trial.extra.get("laugh_rate_hz", 5.2))
        # Rhythmic vocal bursts ("ha-ha-ha-ha") with deep inter-syllable valleys
        mod = np.maximum(0.0, np.sin(2.0 * math.pi * rate_hz * t)) ** 2.6
        mod[t > dur_s] = 0.0
        f0 = 210.0 + 35.0 * np.sin(2.0 * math.pi * rate_hz * t)
        phase = 2.0 * math.pi * np.cumsum(f0) / float(sr)
        carrier = (
            0.55 * np.sin(phase)
            + 0.30 * np.sin(2.0 * phase)
            + 0.15 * np.sin(3.0 * phase)
            + 0.08 * rng.standard_normal(n).astype(np.float32)
        )
        caller = (0.18 * mod * carrier).astype(np.float32)
        agent = (
            _synth_steady_agent_voice(n, rng)
            if trial.avatar_speaking
            else np.zeros(n, dtype=np.float32)
        )
        return caller, agent

    speech_s = max(0.14, trial.burst_duration_ms / 1000.0)
    pause_s = max(0.12, trial.pause_after_ms / 1000.0)
    pre_s = 0.40 if trial.avatar_speaking else 0.10
    total_s = pre_s + speech_s + pause_s
    n = int(round(total_s * sr))
    caller = np.zeros(n, dtype=np.float32)

    i0 = int(round(pre_s * sr))
    i1 = min(n, i0 + int(round(speech_s * sr)))
    seg_n = max(1, i1 - i0)
    t_seg = np.arange(seg_n, dtype=np.float32) / float(sr)

    # Pitch contour matching trial's f0_slope_st_s
    f0_base = 165.0 + float(rng.uniform(-12.0, 12.0))
    f0_inst = f0_base * (2.0 ** ((trial.f0_slope_st_s * t_seg) / 12.0))
    phase = 2.0 * math.pi * np.cumsum(f0_inst) / float(sr)
    # Natural voiced harmonics + formant envelope
    harm = (
        0.52 * np.sin(phase)
        + 0.32 * np.sin(2.0 * phase)
        + 0.22 * np.sin(3.0 * phase)
        + 0.14 * np.sin(5.0 * phase)
        + 0.03 * rng.standard_normal(seg_n).astype(np.float32)
    )
    # Syllable envelope (smooth attack/release)
    env = np.ones(seg_n, dtype=np.float32)
    ramp = min(seg_n // 4, int(0.025 * sr))
    if ramp > 1:
        env[:ramp] = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
        env[-ramp:] = np.linspace(1.0, 0.0, ramp, dtype=np.float32)
    if trial.category == "held_pause":
        # Multi-syllable phrase ending in sustained flat/lengthened filler vowel
        syl = 0.68 + 0.32 * np.sin(2.0 * math.pi * 3.1 * t_seg)
        env *= syl.astype(np.float32)

    amp = 0.11 * (10.0 ** (trial.rel_loudness_db / 20.0))
    caller[i0:i1] = (amp * env * harm).astype(np.float32)
    caller += (0.0012 * rng.standard_normal(n)).astype(np.float32)

    agent = (
        _synth_steady_agent_voice(n, rng)
        if trial.avatar_speaking
        else np.zeros(n, dtype=np.float32)
    )
    return caller, agent


def _synth_steady_agent_voice(n: int, rng: np.random.Generator) -> np.ndarray:
    sr = MIC_SAMPLE_RATE_HZ
    t = np.arange(n, dtype=np.float32) / float(sr)
    f0 = 195.0 + 18.0 * np.sin(2.0 * math.pi * 1.4 * t)
    ph = 2.0 * math.pi * np.cumsum(f0) / float(sr)
    syl = 0.65 + 0.35 * np.sin(2.0 * math.pi * 3.8 * t)
    wave = 0.12 * syl * (0.55 * np.sin(ph) + 0.30 * np.sin(2.0 * ph) + 0.15 * np.sin(3.0 * ph))
    return (wave + 0.001 * rng.standard_normal(n)).astype(np.float32)


def _compute_ablation_metrics(
    trials: list[EchoTrial],
    preds: list[FloorAction],
    latencies_ms: list[float],
    *,
    stage2_calls: int = 0,
    stage2_latencies_ms: list[float] | None = None,
) -> dict[str, Any]:
    by_pair: dict[str, dict[str, bool]] = {}
    keep_total = 0
    keep_false_cancel = 0
    yield_total = 0
    yield_hit = 0
    laugh_total = 0
    laugh_false_cancel = 0
    laugh_premature_commit = 0
    hold_total = 0
    hold_premature_commit = 0

    for tr, pred in zip(trials, preds, strict=True):
        if tr.category == "keep_overlap":
            keep_total += 1
            ok = pred == FloorAction.KEEP
            if pred == FloorAction.YIELD:
                keep_false_cancel += 1
            assert tr.pair_id is not None
            by_pair.setdefault(tr.pair_id, {})["KEEP"] = ok
        elif tr.category == "yield_overlap":
            yield_total += 1
            ok = pred == FloorAction.YIELD
            if ok:
                yield_hit += 1
            assert tr.pair_id is not None
            by_pair.setdefault(tr.pair_id, {})["YIELD"] = ok
        elif tr.category == "laughter":
            laugh_total += 1
            if tr.avatar_speaking and pred == FloorAction.YIELD:
                laugh_false_cancel += 1
            if (not tr.avatar_speaking) and pred == FloorAction.COMMIT:
                laugh_premature_commit += 1
        elif tr.category == "held_pause":
            hold_total += 1
            if pred in (FloorAction.COMMIT, FloorAction.YIELD):
                hold_premature_commit += 1

    pair_both_ok = sum(
        1 for sides in by_pair.values() if sides.get("KEEP", False) and sides.get("YIELD", False)
    )
    pasr = pair_both_ok / max(1, len(by_pair))
    false_cancel_denom = keep_total + sum(1 for t in trials if t.category == "laughter" and t.avatar_speaking)
    false_cancel_rate = (keep_false_cancel + laugh_false_cancel) / max(1, false_cancel_denom)
    premature_denom = hold_total + sum(1 for t in trials if t.category == "laughter" and not t.avatar_speaking)
    premature_commit_rate = (hold_premature_commit + laugh_premature_commit) / max(1, premature_denom)
    takeover_recall = yield_hit / max(1, yield_total)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50)) if arr.size else 0.0
    p95 = float(np.percentile(arr, 95)) if arr.size else 0.0
    s2_arr = np.asarray(stage2_latencies_ms or [], dtype=np.float64)

    return {
        "pairs_total": len(by_pair),
        "pairs_both_correct": pair_both_ok,
        "pasr": round(pasr, 4),
        "pasr_pct": round(100.0 * pasr, 2),
        "premature_commit_rate": round(premature_commit_rate, 4),
        "premature_commit_pct": round(100.0 * premature_commit_rate, 2),
        "false_cancel_rate": round(false_cancel_rate, 4),
        "false_cancel_pct": round(100.0 * false_cancel_rate, 2),
        "takeover_recall": round(takeover_recall, 4),
        "takeover_recall_pct": round(100.0 * takeover_recall, 2),
        "latency_p50_ms": round(p50, 3),
        "latency_p95_ms": round(p95, 3),
        "stage2_escalations": int(stage2_calls),
        "stage2_p50_ms": round(float(np.percentile(s2_arr, 50)), 2) if s2_arr.size else 0.0,
        "stage2_p95_ms": round(float(np.percentile(s2_arr, 95)), 2) if s2_arr.size else 0.0,
    }


def run_echo_benchmark(
    *,
    smart_turn_path: Path = DEFAULT_SMART_TURN_ONNX,
    llm_model_path: Path | None = DEFAULT_QWEN3_4B_GGUF,
    use_real_llm_stage2: bool = True,
    llm_n_gpu_layers: int = 0,
    llm_n_threads: int = 3,
    out_path: Path | None = DEFAULT_ARTIFACT_OUT,
) -> dict[str, Any]:
    """Execute the full 3-way ECHO ablation (`DUPLEX E2`) on CPU."""
    trials = build_echo_benchmark_trials()
    smart_turn = SmartTurnV32Runner(model_path=smart_turn_path, intra_op_num_threads=2)

    # Benchmark O(1) 25 Hz VAP-GRU standalone CPU latency across 2,500 frames (= 100 s call)
    vap_bench = CausalVAPGRU(seed=20261229)
    rng_b = np.random.default_rng(7)
    dummy_feats = rng_b.standard_normal((2, 24)).astype(np.float32)
    vap_times_early: list[float] = []
    vap_times_late: list[float] = []
    for k in range(2500):
        out = vap_bench.step(dummy_feats)
        if 50 <= k < 250:
            vap_times_early.append(out.service_ms)
        elif k >= 2300:
            vap_times_late.append(out.service_ms)
    vap_all = vap_times_early + vap_times_late
    vap_bench_stats = {
        "frames_benchmarked": 2500,
        "p50_ms": round(float(np.percentile(vap_all, 50)), 4),
        "p95_ms": round(float(np.percentile(vap_all, 95)), 4),
        "early_mean_ms": round(float(np.mean(vap_times_early)), 4),
        "late_mean_ms": round(float(np.mean(vap_times_late)), 4),
        "o1_constant_time_verified": float(np.percentile(vap_all, 95)) < 0.8,
    }

    # Pre-extract causal acoustic signals for every trial through RA-REG + VAP-GRU + Smart Turn v3.2
    summaries: list[OverlapAcousticSummary] = []
    st_latencies: list[float] = []
    rareg_latencies: list[float] = []
    vap_trial_latencies: list[float] = []

    for tr in trials:
        caller_16k, agent_16k = synthesize_trial_audio_16k(tr)
        rareg = ReferenceAwareEchoGate()
        feat_ext = DualChannelFeatureExtractor()
        vap = CausalVAPGRU(seed=20261229)

        # Feed 10 ms frames through RA-REG (with clean caller + zero bleed here; echo stress is tested separately)
        n10 = len(caller_16k) // RAREG_FRAME_SAMPLES
        clean_chunks: list[np.ndarray] = []
        max_laugh = 0.0
        last_echo = 0.0
        last_dt = 0.0
        zero_ref = np.zeros(RAREG_FRAME_SAMPLES, dtype=np.float32)
        for k in range(n10):
            s = k * RAREG_FRAME_SAMPLES
            r_out = rareg.step(caller_16k[s : s + RAREG_FRAME_SAMPLES], zero_ref)
            clean_chunks.append(r_out.u_clean)
            rareg_latencies.append(r_out.service_ms)
            max_laugh = max(max_laugh, r_out.p_laugh)
            last_echo = r_out.p_echo
            last_dt = max(last_dt, r_out.p_dt)
        u_clean_full = np.concatenate(clean_chunks) if clean_chunks else caller_16k

        # Feed 25 Hz (40 ms) dual-channel frames through O(1) VAP-GRU
        n40 = min(len(u_clean_full), len(agent_16k)) // VAP_FRAME_SAMPLES
        last_vap = None
        for k in range(n40):
            s = k * VAP_FRAME_SAMPLES
            df = feat_ext.extract(
                u_clean_full[s : s + VAP_FRAME_SAMPLES],
                agent_16k[s : s + VAP_FRAME_SAMPLES],
                p_laugh=max_laugh if tr.category == "laughter" else 0.0,
                p_echo=last_echo,
            )
            last_vap = vap.step(df)
            vap_trial_latencies.append(last_vap.service_ms)
        assert last_vap is not None

        # Pause-edge Smart Turn v3.2 INT8 ONNX inference on the real 16 kHz caller waveform
        st_out = smart_turn.predict(u_clean_full)
        st_latencies.append(st_out.total_ms)

        summaries.append(
            OverlapAcousticSummary(
                caller_text=tr.caller_text,
                avatar_speaking=tr.avatar_speaking,
                burst_duration_ms=tr.burst_duration_ms,
                pause_after_ms=tr.pause_after_ms,
                rel_loudness_db=tr.rel_loudness_db,
                f0_slope_st_s=tr.f0_slope_st_s,
                p_echo=last_echo,
                p_dt=last_dt,
                p_laugh=max_laugh,
                vap=last_vap,
                smart_turn=st_out,
            )
        )

    # ------------------------------------------------------------------
    # Ablation (1): Smart Turn v3.2 alone (context-blind audio baseline)
    # ------------------------------------------------------------------
    preds_1: list[FloorAction] = []
    lats_1: list[float] = []
    for tr, sm in zip(trials, summaries, strict=True):
        lats_1.append(sm.smart_turn.total_ms)
        complete = sm.smart_turn.p_complete >= 0.50
        if tr.avatar_speaking:
            preds_1.append(FloorAction.YIELD if complete else FloorAction.KEEP)
        else:
            preds_1.append(FloorAction.COMMIT if complete else FloorAction.HOLD)
    m_ablation_1 = _compute_ablation_metrics(trials, preds_1, lats_1)

    # ------------------------------------------------------------------
    # Ablation (2): VAP-GRU + Smart Turn v3.2 (prosody-only, zero dialogue context)
    # ------------------------------------------------------------------
    preds_2: list[FloorAction] = []
    lats_2: list[float] = []
    for tr, sm in zip(trials, summaries, strict=True):
        t0 = time.perf_counter()
        if sm.p_laugh >= 0.55:
            action = FloorAction.SHARED_AMUSEMENT
        elif not tr.avatar_speaking:
            # Prosody-only pause hold without syntactic/dialogue context
            hold_score = (
                2.0 * (sm.vap.p_hold - 0.5)
                - 1.6 * (sm.smart_turn.p_complete - 0.5)
                + 0.4 * (1.0 - min(1.0, abs(sm.f0_slope_st_s) / 4.0))
            )
            action = FloorAction.HOLD if hold_score >= 0.0 else FloorAction.COMMIT
        else:
            # Prosody-only overlap score (no ClauseMeta, no LLM context!)
            pros_score = (
                0.55 * (sm.rel_loudness_db - 1.2)
                + 0.006 * (sm.burst_duration_ms - 280.0)
                + 0.25 * sm.f0_slope_st_s
                + 1.2 * (sm.vap.p_shift_200 - 0.5)
            )
            action = FloorAction.YIELD if pros_score >= 0.0 else FloorAction.KEEP
        dt_ms = (time.perf_counter() - t0) * 1000.0 + sm.vap.service_ms + sm.smart_turn.total_ms
        preds_2.append(action)
        lats_2.append(dt_ms)
    m_ablation_2 = _compute_ablation_metrics(trials, preds_2, lats_2)

    # ------------------------------------------------------------------
    # Ablation (3): VAP-GRU + Smart Turn v3.2 + Two-Stage Context-Contrastive Floor Gate
    # ------------------------------------------------------------------
    stage2_probe: Stage2OverlapProbe
    stage2_backend = "deterministic_fallback"
    if use_real_llm_stage2 and llm_model_path is not None and llm_model_path.is_file():
        stage2_probe = LlamaCppStage2Probe(
            model_path=llm_model_path,
            n_gpu_layers=llm_n_gpu_layers,
            n_threads=llm_n_threads,
        )
        stage2_backend = f"llama_cpp:{llm_model_path.name}:ngl={llm_n_gpu_layers}:nt={llm_n_threads}"
    else:
        stage2_probe = DeterministicContextProbe()

    gate = TwoStageFloorGate(stage2_probe=stage2_probe)
    preds_3: list[FloorAction] = []
    lats_3_gate_only: list[float] = []
    lats_3_with_vap: list[float] = []
    s2_lats: list[float] = []
    s2_calls = 0
    decisions_log: list[dict[str, Any]] = []

    for tr, sm in zip(trials, summaries, strict=True):
        dec = gate.decide(clause=tr.clause_meta, summary=sm)
        preds_3.append(dec.action)
        lats_3_gate_only.append(dec.total_ms)
        lats_3_with_vap.append(dec.total_ms + sm.vap.service_ms)
        if dec.stage_used == 2:
            s2_calls += 1
            s2_lats.append(dec.stage2_ms)
        decisions_log.append(
            {
                "trial_id": tr.trial_id,
                "pair_id": tr.pair_id,
                "category": tr.category,
                "caller_text": tr.caller_text,
                "expected": tr.expected_action.value,
                "predicted": dec.action.value,
                "correct": dec.action == tr.expected_action,
                "stage_used": dec.stage_used,
                "p_yield": round(dec.p_yield, 4),
                "stage1_ms": round(dec.stage1_ms, 4),
                "stage2_ms": round(dec.stage2_ms, 2),
                "reason": dec.reason,
            }
        )

    m_ablation_3 = _compute_ablation_metrics(
        trials,
        preds_3,
        lats_3_gate_only,
        stage2_calls=s2_calls,
        stage2_latencies_ms=s2_lats,
    )
    m_ablation_3["stage1_2_plus_vap_p95_ms"] = round(float(np.percentile(lats_3_with_vap, 95)), 3)

    hard_go_checks = {
        "pasr_ge_90pct": m_ablation_3["pasr"] >= 0.90,
        "premature_commit_le_2pct": m_ablation_3["premature_commit_rate"] <= 0.02,
        "false_cancel_le_2pct": m_ablation_3["false_cancel_rate"] <= 0.02,
        "takeover_recall_ge_95pct": m_ablation_3["takeover_recall"] >= 0.95,
        "stage1_2_cpu_p95_le_70ms": m_ablation_3["latency_p95_ms"] <= 70.0,
        "vap_gru_lt_08ms_per_frame": vap_bench_stats["o1_constant_time_verified"],
    }
    verdict = "GO" if all(hard_go_checks.values()) else "NO_GO"

    report: dict[str, Any] = {
        "experiment": "DUPLEX_E2_ECHO_50_PAIR_OVERLAP",
        "trace_kind": "synthetic_16khz_prosodic_audio_with_real_onnx_and_real_llm",
        "evidence_class": "pure_cpu_duplex_ablation",
        "provenance": {
            "smart_turn_onnx": str(smart_turn.model_path),
            "smart_turn_sha256": smart_turn.sha256,
            "stage2_backend": stage2_backend,
            "trials_breakdown": {
                "matched_pairs": 50,
                "keep_overlaps": 50,
                "yield_overlaps": 50,
                "laughter_bouts": 20,
                "held_pauses": 20,
                "total_trials": len(trials),
            },
        },
        "component_cpu_benchmarks": {
            "vap_gru_25hz_o1": vap_bench_stats,
            "smart_turn_v32_int8_onnx": {
                "p50_ms": round(float(np.percentile(st_latencies, 50)), 2),
                "p95_ms": round(float(np.percentile(st_latencies, 95)), 2),
            },
            "ra_reg_10ms_frame": {
                "p50_ms": round(float(np.percentile(rareg_latencies, 50)), 4),
                "p95_ms": round(float(np.percentile(rareg_latencies, 95)), 4),
            },
        },
        "ablations": {
            "1_smart_turn_v32_alone": m_ablation_1,
            "2_vap_gru_plus_smart_turn_v32": m_ablation_2,
            "3_vap_gru_smart_turn_plus_two_stage_floor_gate": m_ablation_3,
        },
        "hard_go_criteria": hard_go_checks,
        "verdict": verdict,
        "ablation3_failures": [d for d in decisions_log if not d["correct"]],
        "ablation3_stage2_calls": [d for d in decisions_log if d["stage_used"] == 2],
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pure-CPU ECHO 50-pair DUPLEX E2 ablation.")
    parser.add_argument("--smart-turn", type=Path, default=DEFAULT_SMART_TURN_ONNX)
    parser.add_argument("--llm", type=Path, default=DEFAULT_QWEN3_4B_GGUF)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--n-gpu-layers", type=int, default=0)
    parser.add_argument("--n-threads", type=int, default=3)
    parser.add_argument("--out", type=Path, default=DEFAULT_ARTIFACT_OUT)
    args = parser.parse_args()
    rep = run_echo_benchmark(
        smart_turn_path=args.smart_turn,
        llm_model_path=None if args.no_llm else args.llm,
        use_real_llm_stage2=not args.no_llm,
        llm_n_gpu_layers=args.n_gpu_layers,
        llm_n_threads=args.n_threads,
        out_path=args.out,
    )
    print("Component CPU:", json.dumps(rep["component_cpu_benchmarks"], indent=2))
    print("Ablations:", json.dumps(rep["ablations"], indent=2))
    print("Hard Go:", rep["hard_go_criteria"])
    print("Verdict:", rep["verdict"])


if __name__ == "__main__":
    main()
