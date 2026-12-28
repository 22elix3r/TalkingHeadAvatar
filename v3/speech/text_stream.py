"""Incremental UTF-8 text-to-TTS-token feeder with revisable suffix and prefix-stability checks.

Follows V3_ONE_AVATAR_PLAN.md §1.3:
- Never passes foreign LLM vocabulary IDs directly to the TTS tokenizer.
- Holds back a revisable suffix for incomplete words, numbers, prices, times, abbreviations,
  and BPE leading-space boundaries.
- Verifies token prefix stability on every commit against the target TTS tokenizer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, Sequence

_ABBREVIATIONS = frozenset(
    {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
        "sr.",
        "jr.",
        "st.",
        "vs.",
        "etc.",
        "e.g.",
        "i.e.",
        "a.m.",
        "p.m.",
        "u.s.",
        "u.k.",
        "no.",
        "fig.",
    }
)

# Characters that may still extend a token, number, currency, time, or abbreviation.
_UNSAFE_TRAILING_RE = re.compile(
    r"(?:"
    r"[\w'’$-]+$"  # incomplete word, contraction, currency, or number
    r"|(?:\d+[\.,:/-])+$"  # incomplete decimal, time, date, or hyphenated number
    r"|(?:\b[a-zA-Z]\.){1,4}$"  # incomplete dotted abbreviation like a.m. / p.m. / U.S.
    r"|[.?!…]+$"  # punctuation cluster that may become '...' or '?!'
    r"|\s+$"  # trailing whitespace kept with the upcoming word for BPE stability
    r")"
)


class TokenizerProtocol(Protocol):
    """Minimal protocol required from a TTS tokenizer."""

    def encode(self, text: str, add_special_tokens: bool = False) -> Sequence[int]:
        ...


@dataclass(frozen=True)
class TextCommitResult:
    """Result of pushing a UTF-8 delta or flushing the feeder."""

    newly_committed_text: str
    new_token_ids: tuple[int, ...]
    committed_text: str
    pending_suffix: str
    prefix_stable: bool
    retracted_count: int = 0


def _split_stable_and_suffix(buffer: str) -> tuple[str, str]:
    """Split accumulated text into a safely committable prefix and revisable suffix.

    Key rule for BPE tokenizers (including Qwen2/dots):
    Spaces attach to the *following* word (e.g. ' world' -> single token). Therefore we
    commit strictly BEFORE the last whitespace separating a completed word from a trailing
    word/suffix, keeping the leading space attached to the next chunk so token boundaries
    match whole-string tokenization.
    """
    if not buffer:
        return "", ""

    # Find the rightmost whitespace where the preceding token is clearly complete.
    # Scan all whitespace runs from right to left and pick the rightmost safe boundary.
    matches = list(re.finditer(r"\s+", buffer))
    for match in reversed(matches):
        ws_start = match.start()
        ws_end = match.end()
        if ws_start == 0:
            continue
        candidate_prefix = buffer[:ws_start]
        candidate_suffix = buffer[ws_start:]

        # Keep at least one non-whitespace char after the space so the boundary word is settled
        # (unless punctuation like comma/period already terminated the preceding token and we
        # have non-empty trailing content).
        trailing_after_ws = buffer[ws_end:]
        if not trailing_after_ws:
            continue

        # Check whether the last token of candidate_prefix is a known abbreviation or
        # incomplete number/time prefix (e.g., "3:15" followed by " p.m." or "Dr." + " Smith").
        last_word_match = re.search(r"(\S+)$", candidate_prefix)
        if last_word_match is None:
            continue
        last_word = last_word_match.group(1)
        last_word_lower = last_word.lower()

        if last_word_lower in _ABBREVIATIONS:
            # Wait until more context arrives after an abbreviation unless there are
            # already >= 2 subsequent words.
            if len(trailing_after_ws.split()) < 2 and not re.search(r"[.!?,;:]$", trailing_after_ws):
                continue

        # Hold back time expressions like "3:15" if the trailing text could be "p.m." / "a.m.".
        if re.fullmatch(r"\d{1,2}:\d{2}", last_word):
            stripped_tail = trailing_after_ws.lstrip().lower()
            if stripped_tail and ("a.m.".startswith(stripped_tail) or "p.m.".startswith(stripped_tail)):
                continue

        # Hold back currency or bare numbers if immediately followed by a separator fragment.
        if re.fullmatch(r"[$£€]?\d+", last_word) and trailing_after_ws.startswith((".", ":", ",")):
            continue

        # Hold back unfinished trailing ellipsis / abbreviation dots if suffix starts with dot.
        if candidate_prefix.endswith(".") and trailing_after_ws.startswith("."):
            continue

        return candidate_prefix, candidate_suffix

    return "", buffer


class IncrementalTextFeeder:
    """Maintains incremental UTF-8 text buffering and prefix-stable TTS tokenization.

    Guarantees:
    - Raw UTF-8 text deltas are buffered without breaking multi-byte characters or words.
    - Incomplete numbers/prices/times/abbreviations are held in `pending_suffix`.
    - Before emitting new TTS token IDs, verifies that tokenizing the full committed prefix
      preserves every previously emitted token ID (`emitted_tokens`). If a BPE merge across
      a boundary would mutate the last emitted token, holds back until stable or records
      exact stability diagnostics on flush.
    """

    def __init__(
        self,
        tokenizer: TokenizerProtocol,
        *,
        holdback_tokens: int = 1,
    ) -> None:
        if holdback_tokens < 0:
            raise ValueError(f"holdback_tokens must be >= 0, got {holdback_tokens}.")
        self._tokenizer = tokenizer
        self._holdback_tokens = int(holdback_tokens)
        self._committed_text: str = ""
        self._pending_suffix: str = ""
        self._emitted_token_ids: list[int] = []
        self._finished: bool = False
        self._stability_violations: int = 0

    @property
    def committed_text(self) -> str:
        return self._committed_text

    @property
    def pending_suffix(self) -> str:
        return self._pending_suffix

    @property
    def full_text(self) -> str:
        return self._committed_text + self._pending_suffix

    @property
    def emitted_token_ids(self) -> tuple[int, ...]:
        return tuple(self._emitted_token_ids)

    @property
    def stability_violations(self) -> int:
        return self._stability_violations

    @property
    def is_finished(self) -> bool:
        return self._finished

    def _encode(self, text: str) -> list[int]:
        if not text:
            return []
        return [int(t) for t in self._tokenizer.encode(text, add_special_tokens=False)]

    def push_text(self, delta: str) -> TextCommitResult:
        """Append a UTF-8 text delta and emit only prefix-stable newly committed TTS tokens."""
        if self._finished:
            raise RuntimeError("Cannot push_text() after finish().")
        if not isinstance(delta, str):
            raise TypeError(
                f"IncrementalTextFeeder only accepts str text deltas (never raw foreign token IDs), got {type(delta)!r}."
            )
        if not delta:
            return TextCommitResult(
                newly_committed_text="",
                new_token_ids=(),
                committed_text=self._committed_text,
                pending_suffix=self._pending_suffix,
                prefix_stable=True,
            )

        combined_pending = self._pending_suffix + delta
        stable_piece, remaining_suffix = _split_stable_and_suffix(combined_pending)
        if not stable_piece:
            self._pending_suffix = remaining_suffix
            return TextCommitResult(
                newly_committed_text="",
                new_token_ids=(),
                committed_text=self._committed_text,
                pending_suffix=self._pending_suffix,
                prefix_stable=True,
            )

        candidate_committed = self._committed_text + stable_piece
        full_tokens_committed = self._encode(candidate_committed)
        # Also verify against full text (committed + suffix) so we never emit tokens
        # that would immediately merge with the first characters of remaining_suffix.
        full_tokens_with_suffix = self._encode(candidate_committed + remaining_suffix)

        emitted_len = len(self._emitted_token_ids)
        prefix_stable = (
            full_tokens_committed[:emitted_len] == self._emitted_token_ids
            and full_tokens_with_suffix[:emitted_len] == self._emitted_token_ids
        )
        if not prefix_stable:
            # Boundary is not yet prefix-stable under this tokenizer; hold back.
            self._pending_suffix = combined_pending
            return TextCommitResult(
                newly_committed_text="",
                new_token_ids=(),
                committed_text=self._committed_text,
                pending_suffix=self._pending_suffix,
                prefix_stable=False,
            )

        # Longest common prefix between committed-only tokenization and full tokenization.
        lcp = emitted_len
        limit = min(len(full_tokens_committed), len(full_tokens_with_suffix))
        while lcp < limit and full_tokens_committed[lcp] == full_tokens_with_suffix[lcp]:
            lcp += 1

        safe_emit_end = max(emitted_len, lcp - self._holdback_tokens)
        if safe_emit_end <= emitted_len:
            # Hold back until enough lookahead confirms the boundary tokens.
            self._pending_suffix = combined_pending
            return TextCommitResult(
                newly_committed_text="",
                new_token_ids=(),
                committed_text=self._committed_text,
                pending_suffix=self._pending_suffix,
                prefix_stable=True,
            )

        new_tokens = full_tokens_committed[emitted_len:safe_emit_end]
        # Advance committed_text only if we emitted all tokens of candidate_committed;
        # otherwise keep pending_suffix intact while advancing emitted_token_ids strictly
        # within the verified common prefix.
        if safe_emit_end == len(full_tokens_committed):
            self._committed_text = candidate_committed
            self._pending_suffix = remaining_suffix
            newly_committed_text = stable_piece
        else:
            self._pending_suffix = combined_pending
            newly_committed_text = ""

        self._emitted_token_ids.extend(new_tokens)
        return TextCommitResult(
            newly_committed_text=newly_committed_text,
            new_token_ids=tuple(new_tokens),
            committed_text=self._committed_text,
            pending_suffix=self._pending_suffix,
            prefix_stable=True,
        )

    def finish(self) -> TextCommitResult:
        """Commit any remaining suffix at normal text EOF and return remaining TTS tokens."""
        if self._finished:
            raise RuntimeError("IncrementalTextFeeder.finish() already called.")
        self._finished = True
        final_suffix = self._pending_suffix
        final_text = self._committed_text + final_suffix
        full_tokens = self._encode(final_text)

        emitted_len = len(self._emitted_token_ids)
        prefix_stable = full_tokens[:emitted_len] == self._emitted_token_ids
        if prefix_stable:
            new_tokens = full_tokens[emitted_len:]
            retracted = 0
        else:
            self._stability_violations += 1
            # Compute longest common prefix and emit the remaining tail tokens only.
            lcp = 0
            limit = min(emitted_len, len(full_tokens))
            while lcp < limit and self._emitted_token_ids[lcp] == full_tokens[lcp]:
                lcp += 1
            retracted = emitted_len - lcp
            new_tokens = full_tokens[lcp:]

        self._committed_text = final_text
        self._pending_suffix = ""
        self._emitted_token_ids.extend(new_tokens)
        return TextCommitResult(
            newly_committed_text=final_suffix,
            new_token_ids=tuple(new_tokens),
            committed_text=self._committed_text,
            pending_suffix="",
            prefix_stable=prefix_stable,
            retracted_count=retracted,
        )
