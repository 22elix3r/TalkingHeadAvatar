"""Two-Stage Context-Contrastive Floor Gate (SPIS-Duplex v2).

Combines:
  - Stage 1 (`< 1 ms` CPU): Active-clause expectation (`ClauseMeta`) + prosodic/echo/laughter
    gating (`RA-REG` + `VAP-GRU` + `Smart Turn v3.2`) + syntactic hold/redirect detection.
  - Stage 2 (KV-cached LLM overlap probe via Python `llama_cpp` on CPU or GPU): invoked ONLY
    for genuinely ambiguous overlaps (`0.22 < p_yield_s1 < 0.78`) where identical caller tokens
    require dialogue-context disambiguation (`KEEP` backchannel vs `YIELD` takeover/answer).
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Any, Protocol

from .contracts import (
    ClauseMeta,
    FloorAction,
    FloorDecision,
    OverlapAcousticSummary,
)

_TOKEN_RE = re.compile(r"[a-z0-9']+")

_HARD_YIELD_PHRASES: frozenset[str] = frozenset(
    {
        "stop",
        "stop it",
        "stop talking",
        "hold on",
        "hang on",
        "wait a second",
        "wait a minute",
        "excuse me",
        "actually",
        "never mind",
        "scratch that",
        "no wait",
        "pause",
    }
)

_SOFT_BACKCHANNEL_TOKENS: frozenset[str] = frozenset(
    {
        "right",
        "yeah",
        "yes",
        "yep",
        "okay",
        "ok",
        "sure",
        "mm",
        "hmm",
        "mm-hmm",
        "mmhmm",
        "uh-huh",
        "uhhuh",
        "mhm",
        "got it",
        "i see",
        "true",
        "totally",
        "exactly",
        "nice",
        "interesting",
        "makes sense",
        "fair enough",
        "cool",
        "wow",
        "really",
        "no way",
        "fine",
        "maybe",
    }
)

_INCOMPLETE_TRAILING_WORDS: frozenset[str] = frozenset(
    {
        "um",
        "uh",
        "er",
        "erm",
        "like",
        "to",
        "and",
        "or",
        "but",
        "if",
        "because",
        "so",
        "that",
        "which",
        "who",
        "with",
        "for",
        "from",
        "about",
        "into",
        "the",
        "a",
        "an",
        "my",
        "our",
        "his",
        "her",
        "their",
        "just",
        "then",
        "when",
        "where",
        "while",
    }
)


def _norm_text(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(x, 60.0)))
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


class Stage2OverlapProbe(Protocol):
    """Protocol for Stage-2 semantic overlap classification (`KEEP` vs `YIELD`)."""

    def classify_overlap(
        self,
        *,
        clause: ClauseMeta,
        caller_text: str,
        summary: OverlapAcousticSummary,
    ) -> tuple[float, float, tuple[float, float] | None]:
        """Return `(p_yield, latency_ms, optional_logits_keep_yield)`."""


class LlamaCppStage2Probe:
    """Real KV-cached `llama_cpp` Stage-2 overlap classifier (`KEEP` vs `YIELD`).

    Uses Python `llama_cpp` (CPU `n_gpu_layers=0, n_threads=3` or GPU `n_gpu_layers=-1`).
    Caches the system + few-shot assistant table + active avatar turn clause in KV cache
    off-critical-path while the avatar speaks, then evaluates ONLY the arriving caller
    overlap token(s) (`1–2` tokens, zero template suffix!) to read exact next-token
    `{ No (KEEP), Yes (YIELD)}` logits in `~54 ms` p95 on pure 3-core CPU (`~3–5 ms` GPU).
    """

    SYSTEM_FEWSHOT = (
        "<|im_start|>system\n"
        "In each line, predict whether the avatar should YIELD the floor right after the caller's "
        "overlap utterance: output Yes (yield: answering a pending question, redirecting, correcting, "
        "challenging, or stopping) or No (keep speaking: soft backchannel or reaction during a story "
        "or explanation with no pending question).<|im_end|>\n"
        "<|im_start|>user\nClassify each live overlap.<|im_end|>\n"
        "<|im_start|>assistant\n"
        "Avatar explaining astronomy (no question) | Right No\n"
        "Avatar asked left or right? | Right Yes\n"
        "Avatar telling a hiking story (no question) | Yeah No\n"
        "Avatar asked should I shorten the answer? | Yeah Yes\n"
        "Avatar describing a recipe (no question) | Sure No\n"
        "Avatar asked if we should switch topics? | Sure Yes\n"
        "Avatar explaining rain smell (no question) | Okay No\n"
        "Avatar asked if Tuesday works? | Okay Yes\n"
        "Avatar telling a surprising fact (no question) | Really No\n"
        "Avatar stated a wrong price, caller challenges | Really Yes\n"
        "Avatar sharing an excited story (no question) | Wait No\n"
        "Avatar giving wrong location, caller redirects | Wait Yes\n"
    )

    def __init__(
        self,
        model_path: Path,
        *,
        n_gpu_layers: int = 0,
        n_threads: int = 3,
        n_ctx: int = 1024,
        llm_instance: Any | None = None,
    ) -> None:
        import llama_cpp

        self._llama_cpp = llama_cpp
        if llm_instance is not None:
            self._llm = llm_instance
            self._owns_llm = False
        else:
            self._llm = llama_cpp.Llama(
                model_path=str(model_path),
                n_ctx=int(n_ctx),
                n_batch=512,
                n_threads=int(n_threads),
                n_threads_batch=int(n_threads),
                n_gpu_layers=int(n_gpu_layers),
                flash_attn=True,
                logits_all=False,
                verbose=False,
            )
            self._owns_llm = True

        self._tok_no = int(self._llm.tokenize(b" No", add_bos=False)[-1])
        self._tok_yes = int(self._llm.tokenize(b" Yes", add_bos=False)[-1])
        self._sys_tokens = self._llm.tokenize(self.SYSTEM_FEWSHOT.encode("utf-8"), add_bos=True)
        self._cached_turn_key: str | None = None
        self._cached_prefix_len: int = 0

        # Evaluate system + few-shot table once into KV cache
        self._llm.reset()
        self._llm.eval(self._sys_tokens)

    def prime_avatar_turn(self, clause: ClauseMeta) -> int:
        """Pre-populate the active avatar clause in KV cache (off-critical-path while speaking)."""
        if clause.explicit_context:
            turn_desc = clause.explicit_context.strip()
        elif clause.pending_question:
            turn_desc = f"Avatar asked a question ({clause.question_type}): {clause.avatar_utterance}"
        else:
            turn_desc = f"Avatar explaining (no question): {clause.avatar_utterance}"
        turn_prefix = f"{turn_desc} |"
        if turn_prefix == self._cached_turn_key:
            return self._cached_prefix_len

        sys_len = len(self._sys_tokens)
        self._llm.n_tokens = sys_len
        self._llm._ctx.kv_cache_seq_rm(0, sys_len, -1)
        turn_toks = self._llm.tokenize(turn_prefix.encode("utf-8"), add_bos=False)
        self._llm.eval(turn_toks)
        self._cached_turn_key = turn_prefix
        self._cached_prefix_len = self._llm.n_tokens
        return self._cached_prefix_len

    def classify_overlap(
        self,
        *,
        clause: ClauseMeta,
        caller_text: str,
        summary: OverlapAcousticSummary,
    ) -> tuple[float, float, tuple[float, float] | None]:
        """Run KV-cached 1-step logit probe over `{ No (KEEP), Yes (YIELD)}` on the overlap token(s)."""
        prefix_len = self.prime_avatar_turn(clause)

        # Truncate any prior overlap probe cleanly in O(1) without touching cached turn KV
        self._llm.n_tokens = prefix_len
        self._llm._ctx.kv_cache_seq_rm(0, prefix_len, -1)

        # Clean trailing punctuation so single-word overlaps map to exactly 1 BPE token (~54 ms CPU!)
        clean_word = caller_text.strip().rstrip(".!?,")
        delta_toks = self._llm.tokenize((" " + clean_word).encode("utf-8"), add_bos=False)
        if not delta_toks:
            delta_toks = self._llm.tokenize(b" Right", add_bos=False)

        t0 = time.perf_counter()
        self._llm.eval(delta_toks)
        raw_logits = self._llama_cpp.llama_get_logits_ith(self._llm._ctx.ctx, -1)
        l_keep = float(raw_logits[self._tok_no])
        l_yield = float(raw_logits[self._tok_yes])
        dt_ms = (time.perf_counter() - t0) * 1000.0

        p_yield = _sigmoid(l_yield - l_keep)
        return p_yield, dt_ms, (l_keep, l_yield)


class DeterministicContextProbe:
    """Pure-CPU zero-model fallback Stage-2 probe for unit tests when no GGUF is loaded."""

    def classify_overlap(
        self,
        *,
        clause: ClauseMeta,
        caller_text: str,
        summary: OverlapAcousticSummary,
    ) -> tuple[float, float, tuple[float, float] | None]:
        t0 = time.perf_counter()
        norm = _norm_text(caller_text)
        ctx_low = (clause.avatar_utterance + " " + clause.explicit_context).lower()
        score = 0.0
        if clause.pending_question:
            score += 2.6
        if "?" in clause.avatar_utterance:
            score += 1.2
        if any(k in ctx_low for k in ("asked", "choose", "which", "whether", "want me to", "confirm")):
            score += 1.4
        if any(k in ctx_low for k in ("story", "explaining", "midway", "anecdote", "describing")):
            score -= 1.6
        if norm in _SOFT_BACKCHANNEL_TOKENS and not clause.pending_question:
            score -= 1.4
        if norm in _HARD_YIELD_PHRASES or norm.startswith(("wait ", "stop", "hold on", "actually")):
            score += 1.6
        if summary.rel_loudness_db >= 2.5:
            score += 0.9
        elif summary.rel_loudness_db <= -0.5:
            score -= 0.7
        if summary.burst_duration_ms >= 420.0:
            score += 0.8
        p_yield = _sigmoid(score)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return p_yield, dt_ms, (-score, score)


class TwoStageFloorGate:
    """SPIS-Duplex v2 Two-Stage Context-Contrastive Floor Gate."""

    def __init__(
        self,
        *,
        stage2_probe: Stage2OverlapProbe | None = None,
        stage1_yield_threshold: float = 0.78,
        stage1_keep_threshold: float = 0.22,
        decision_threshold: float = 0.50,
    ) -> None:
        self._stage2 = stage2_probe
        self._s1_hi = float(stage1_yield_threshold)
        self._s1_lo = float(stage1_keep_threshold)
        self._thr = float(decision_threshold)

    def decide(
        self,
        *,
        clause: ClauseMeta,
        summary: OverlapAcousticSummary,
    ) -> FloorDecision:
        """Evaluate Stage 1 fast path (`< 1 ms`) and escalate ambiguous overlaps to Stage 2."""
        t0 = time.perf_counter()
        norm = _norm_text(summary.caller_text)
        words = norm.split()

        # 1. Echo guard: speakerphone bleed must NEVER cancel avatar speech
        if summary.avatar_speaking and summary.p_echo >= 0.70 and summary.p_dt < 0.45:
            s1_ms = (time.perf_counter() - t0) * 1000.0
            return FloorDecision(
                action=FloorAction.KEEP,
                p_yield=0.02,
                stage_used=1,
                stage1_ms=s1_ms,
                stage2_ms=0.0,
                total_ms=s1_ms,
                reason="ra_reg_echo_suppressed",
            )

        # 2. Caller laughter guard (S18): warm amusement hold, never false cancel or premature commit
        if summary.p_laugh >= 0.55 and not (norm == "stop" or norm.startswith("stop ")):
            s1_ms = (time.perf_counter() - t0) * 1000.0
            return FloorDecision(
                action=FloorAction.SHARED_AMUSEMENT,
                p_yield=0.05,
                stage_used=1,
                stage1_ms=s1_ms,
                stage2_ms=0.0,
                total_ms=s1_ms,
                reason="caller_laughter_shared_amusement",
            )

        # 3. Caller turn-holding vs commit when avatar is NOT speaking (S03 / S04 held pauses)
        if not summary.avatar_speaking:
            trailing_incomplete = bool(words) and (
                words[-1] in _INCOMPLETE_TRAILING_WORDS
                or summary.caller_text.rstrip().endswith("...")
            )
            # Combine syntactic incompleteness, VAP-GRU p_hold, and Smart Turn v3.2 p_complete
            hold_logit = (
                2.8 * (1.0 if trailing_incomplete else 0.0)
                + 2.2 * (summary.vap.p_hold - 0.5)
                - 2.0 * (summary.smart_turn.p_complete - 0.5)
                + 0.45 * (1.0 - min(1.0, abs(summary.f0_slope_st_s) / 4.0))
                - 0.35 * max(0.0, (summary.pause_after_ms - 1200.0) / 500.0)
            )
            p_hold_final = _sigmoid(hold_logit)
            s1_ms = (time.perf_counter() - t0) * 1000.0
            if p_hold_final >= 0.50:
                return FloorDecision(
                    action=FloorAction.HOLD,
                    p_yield=1.0 - p_hold_final,
                    stage_used=1,
                    stage1_ms=s1_ms,
                    stage2_ms=0.0,
                    total_ms=s1_ms,
                    reason="held_mid_sentence_pause",
                )
            return FloorDecision(
                action=FloorAction.COMMIT,
                p_yield=1.0 - p_hold_final,
                stage_used=1,
                stage1_ms=s1_ms,
                stage2_ms=0.0,
                total_ms=s1_ms,
                reason="turn_complete_trp",
            )

        # 4. Overlap while avatar is speaking: Stage-1 active-clause expectation + prosody
        expected_set = {_norm_text(tok) for tok in clause.expected_answer_tokens if tok}
        token_matches_expected = bool(norm) and (
            norm in expected_set or any(w in expected_set for w in words)
        )
        is_hard_redirect = (
            norm in _HARD_YIELD_PHRASES
            or any(norm.startswith(p + " ") for p in ("stop", "wait", "hold on", "actually", "no"))
            or len(words) >= 4  # multi-word substantive barge-in
        )
        is_soft_bc_token = norm in _SOFT_BACKCHANNEL_TOKENS

        # Stage-1 logit score for YIELD
        s1_logit = 0.0

        # Active-clause expectation (the context signal missing from audio-only models!)
        if clause.pending_question:
            if token_matches_expected:
                s1_logit += 3.2
            elif is_hard_redirect:
                s1_logit += 2.6
            else:
                # Pending question but caller word is NOT in expected_answer_tokens ->
                # moderate prior toward YIELD, intentionally left open for Stage 2 if ambiguous
                s1_logit += 0.9
        else:
            if is_soft_bc_token and clause.allow_backchannel and not is_hard_redirect:
                s1_logit -= 2.3
            elif is_hard_redirect and not clause.allow_backchannel:
                s1_logit += 2.4
            elif is_hard_redirect:
                # Redirect phrase during narrative (e.g. "Wait." or "Hold on."):
                # strong yield when emphatic/directive, ambiguous when very soft exclamation
                s1_logit += 0.85

        # Prosodic cues (duration, relative loudness, F0 urgency, VAP-GRU shift)
        s1_logit += 0.42 * (summary.rel_loudness_db - 1.0)
        s1_logit += 0.0045 * (summary.burst_duration_ms - 320.0)
        s1_logit += 0.16 * max(0.0, summary.f0_slope_st_s)
        s1_logit += 1.1 * (summary.vap.p_shift_200 - 0.5)
        s1_logit -= 0.7 * (summary.vap.p_bc_invite - 0.5)

        p_yield_s1 = _sigmoid(s1_logit)
        s1_ms = (time.perf_counter() - t0) * 1000.0

        # Fast-path decision when Stage 1 is high confidence
        if p_yield_s1 >= self._s1_hi:
            return FloorDecision(
                action=FloorAction.YIELD,
                p_yield=p_yield_s1,
                stage_used=1,
                stage1_ms=s1_ms,
                stage2_ms=0.0,
                total_ms=s1_ms,
                reason="stage1_high_conf_yield",
            )
        if p_yield_s1 <= self._s1_lo:
            return FloorDecision(
                action=FloorAction.KEEP,
                p_yield=p_yield_s1,
                stage_used=1,
                stage1_ms=s1_ms,
                stage2_ms=0.0,
                total_ms=s1_ms,
                reason="stage1_high_conf_keep",
            )

        # Ambiguous zone -> escalate to Stage-2 KV-cached LLM overlap probe!
        if self._stage2 is not None:
            p_yield_s2, s2_ms, logits = self._stage2.classify_overlap(
                clause=clause,
                caller_text=summary.caller_text,
                summary=summary,
            )
            # Blend Stage-2 semantic judgment (dominant 0.78 weight) with Stage-1 prosody (0.22)
            p_final = 0.78 * p_yield_s2 + 0.22 * p_yield_s1
            action = FloorAction.YIELD if p_final >= self._thr else FloorAction.KEEP
            return FloorDecision(
                action=action,
                p_yield=p_final,
                stage_used=2,
                stage1_ms=s1_ms,
                stage2_ms=s2_ms,
                total_ms=s1_ms + s2_ms,
                reason="stage2_kv_llm_disambiguated",
                llm_logits=logits,
            )

        action = FloorAction.YIELD if p_yield_s1 >= self._thr else FloorAction.KEEP
        return FloorDecision(
            action=action,
            p_yield=p_yield_s1,
            stage_used=1,
            stage1_ms=s1_ms,
            stage2_ms=0.0,
            total_ms=s1_ms,
            reason="stage1_fallback_no_stage2_probe",
        )
