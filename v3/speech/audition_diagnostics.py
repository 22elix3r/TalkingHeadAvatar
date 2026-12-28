"""Pure-CPU acoustic, timing, silence, clipping, repeated-word, and blind-hygiene diagnostics.

Designed for the V3 first blind voice audition pilot (V3_ONE_AVATAR_PLAN.md §1.3,
docs/v3/TRIALS.md §2). All core diagnostics operate purely on CPU without model
downloads or network access. Optional local offline Whisper ASR verification uses
explicit local cached weights only (never downloading over the network).

Technical diagnostics flag objective defects (clipping, abrupt tail cutoffs, long
silences, repeated words, missing critical numbers, speaker drift, prefix instability)
without claiming human listening preference or declaring a voice winner.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from v3.speech.contracts import (
    PRESENTATION_SAMPLE_RATE,
    SpeechOnsetDetector,
    ms_to_samples,
    samples_to_ms,
)

# ---------------------------------------------------------------------------
# Spoken-text normalization, WER, repeated-word, and critical-item checks
# ---------------------------------------------------------------------------

_CONTRACTION_EXPANSIONS: dict[str, str] = {
    "i'd": "i would",
    "i'll": "i will",
    "i'm": "i am",
    "i've": "i have",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "won't": "will not",
    "can't": "cannot",
    "couldn't": "could not",
    "shouldn't": "should not",
    "wouldn't": "would not",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "let's": "let us",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "we'll": "we will",
    "you'll": "you will",
}

_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)


def _int_to_words(n: int) -> str:
    """Convert non-negative integer < 10000 to canonical English words."""
    if n < 0:
        return f"minus {_int_to_words(-n)}"
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TENS[tens] if rem == 0 else f"{_TENS[tens]} {_ONES[rem]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        if rem == 0:
            return f"{_ONES[hundreds]} hundred"
        return f"{_ONES[hundreds]} hundred {_int_to_words(rem)}"
    thousands, rem = divmod(n, 1000)
    if rem == 0:
        return f"{_int_to_words(thousands)} thousand"
    return f"{_int_to_words(thousands)} thousand {_int_to_words(rem)}"


def _expand_numeric_forms(text: str) -> str:
    """Expand common currency, time, and small integer literals into spoken words."""

    def _repl_currency(match: re.Match[str]) -> str:
        dollars = int(match.group(1))
        cents = int(match.group(2)) if match.group(2) is not None else 0
        d_word = "dollar" if dollars == 1 else "dollars"
        if cents == 0:
            return f"{_int_to_words(dollars)} {d_word}"
        c_word = "cent" if cents == 1 else "cents"
        return f"{_int_to_words(dollars)} {d_word} and {_int_to_words(cents)} {c_word}"

    def _repl_time_meridiem(match: re.Match[str]) -> str:
        hour = int(match.group(1))
        minute = int(match.group(2))
        mer = "a m" if match.group(3).lower().startswith("a") else "p m"
        if minute == 0:
            return f"{_int_to_words(hour)} {mer}"
        if minute < 10:
            return f"{_int_to_words(hour)} oh {_int_to_words(minute)} {mer}"
        return f"{_int_to_words(hour)} {_int_to_words(minute)} {mer}"

    def _repl_time(match: re.Match[str]) -> str:
        hour = int(match.group(1))
        minute = int(match.group(2))
        if minute == 0:
            return _int_to_words(hour)
        if minute < 10:
            return f"{_int_to_words(hour)} oh {_int_to_words(minute)}"
        return f"{_int_to_words(hour)} {_int_to_words(minute)}"

    def _repl_int(match: re.Match[str]) -> str:
        val = int(match.group(0))
        if val < 10000:
            return _int_to_words(val)
        return match.group(0)

    out = re.sub(r"\$(\d+)(?:\.(\d{2}))?", _repl_currency, text)
    out = re.sub(
        r"\b(\d{1,2})[.:](\d{2})\s*(a\.?m\.?|p\.?m\.?)\b",
        _repl_time_meridiem,
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"\b(\d{1,2}):(\d{2})\b", _repl_time, out)
    out = re.sub(r"\bp\.m\.?\b", "p m", out, flags=re.IGNORECASE)
    out = re.sub(r"\ba\.m\.?\b", "a m", out, flags=re.IGNORECASE)
    out = re.sub(r"\b\d+\b", _repl_int, out)
    return out


def normalize_spoken_tokens(text: str, *, expand_contractions: bool = True) -> list[str]:
    """Normalize English text into lowercase word tokens suitable for ASR comparison."""
    cleaned = text.replace("\u2019", "'").replace("\u2018", "'")
    cleaned = cleaned.replace("\u2014", " ").replace("\u2013", " ")
    cleaned = _expand_numeric_forms(cleaned).lower()
    # Normalize "pm" / "am" standalone tokens to "p m" / "a m" for parity with "p.m."
    cleaned = re.sub(r"\bpm\b", "p m", cleaned)
    cleaned = re.sub(r"\bam\b", "a m", cleaned)
    # Remove punctuation other than internal apostrophes
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", cleaned)
    raw_tokens = [tok.strip("'") for tok in cleaned.split() if tok.strip("'")]
    tokens: list[str] = []
    for tok in raw_tokens:
        if expand_contractions and tok in _CONTRACTION_EXPANSIONS:
            tokens.extend(_CONTRACTION_EXPANSIONS[tok].split())
        else:
            tokens.append(tok.replace("'", ""))
    return [t for t in tokens if t]


def _normalize_room_number_variants(tokens: list[str]) -> list[str]:
    """Collapse common spoken variants like 'two oh four' / 'two zero four' -> 'two hundred four'."""
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        # Pattern: "<digit> oh|o|zero <digit>" -> "<digit> hundred <digit>"
        if (
            i + 2 < n
            and tokens[i] in _ONES[1:10]
            and tokens[i + 1] in {"oh", "o", "zero"}
            and tokens[i + 2] in _ONES[1:10]
        ):
            out.extend([tokens[i], "hundred", tokens[i + 2]])
            i += 3
            continue
        # Pattern: "hundred and <X>" -> "hundred <X>"
        if tokens[i] == "and" and i > 0 and tokens[i - 1] == "hundred":
            i += 1
            continue
        out.append(tokens[i])
        i += 1
    return out


def compute_word_error_metrics(reference_text: str, hypothesis_text: str) -> dict[str, Any]:
    """Compute word-level Levenshtein alignment, WER, and trailing-word deletion checks."""
    ref = _normalize_room_number_variants(normalize_spoken_tokens(reference_text))
    hyp = _normalize_room_number_variants(normalize_spoken_tokens(hypothesis_text))

    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "I"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                back[i][j] = "M"
            else:
                sub = dp[i - 1][j - 1] + 1
                dele = dp[i - 1][j] + 1
                ins = dp[i][j - 1] + 1
                best = min(sub, dele, ins)
                dp[i][j] = best
                if best == sub:
                    back[i][j] = "S"
                elif best == dele:
                    back[i][j] = "D"
                else:
                    back[i][j] = "I"

    subs = dels = ins = 0
    ops: list[tuple[str, str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op = back[i][j]
        if op == "M":
            ops.append(("M", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif op == "S":
            subs += 1
            ops.append(("S", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif op == "D":
            dels += 1
            ops.append(("D", ref[i - 1], None))
            i -= 1
        else:
            ins += 1
            ops.append(("I", None, hyp[j - 1]))
            j -= 1
    ops.reverse()

    trailing_deleted_words: list[str] = []
    for op, r_tok, _h_tok in reversed(ops):
        if op == "D" and r_tok is not None:
            trailing_deleted_words.append(r_tok)
        elif op in ("M", "S"):
            break
    trailing_deleted_words.reverse()

    edit_distance = subs + dels + ins
    wer = (float(edit_distance) / float(n)) if n > 0 else (0.0 if m == 0 else 1.0)
    return {
        "ref_word_count": n,
        "hyp_word_count": m,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "edit_distance": edit_distance,
        "wer": round(wer, 4),
        "trailing_deleted_words": trailing_deleted_words,
        "trailing_truncation_suspected": len(trailing_deleted_words) > 0,
    }


def detect_repeated_words(
    hypothesis_text: str,
    reference_text: str = "",
    *,
    max_ngram: int = 4,
) -> dict[str, Any]:
    """Detect consecutive repeated words or short n-grams absent from the reference text."""
    hyp_tokens = normalize_spoken_tokens(hypothesis_text, expand_contractions=False)
    ref_tokens = normalize_spoken_tokens(reference_text, expand_contractions=False)

    ref_consecutive: set[tuple[str, ...]] = set()
    for n in range(1, max_ngram + 1):
        for idx in range(0, max(0, len(ref_tokens) - 2 * n + 1)):
            seg = tuple(ref_tokens[idx : idx + n])
            if seg == tuple(ref_tokens[idx + n : idx + 2 * n]):
                ref_consecutive.add(seg)

    repeated_events: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()
    for n in range(max_ngram, 0, -1):
        idx = 0
        while idx <= len(hyp_tokens) - 2 * n:
            seg = tuple(hyp_tokens[idx : idx + n])
            if seg == tuple(hyp_tokens[idx + n : idx + 2 * n]) and seg not in ref_consecutive:
                span = (idx, idx + 2 * n)
                if not any(s0 <= idx and idx + 2 * n <= s1 for s0, s1 in seen_spans):
                    seen_spans.add(span)
                    repeated_events.append(
                        {
                            "ngram_len": n,
                            "phrase": " ".join(seg),
                            "token_index": idx,
                        }
                    )
                idx += n
            else:
                idx += 1

    return {
        "repeated_word_flag": len(repeated_events) > 0,
        "repeated_event_count": len(repeated_events),
        "repeated_events": repeated_events,
    }


def check_critical_items(
    hypothesis_text: str,
    critical_items: Sequence[tuple[str, Sequence[str]]],
) -> dict[str, Any]:
    """Verify critical numbers, prices, times, or names against accepted spoken forms."""
    hyp_norm = " " + " ".join(normalize_spoken_tokens(hypothesis_text)) + " "
    hyp_raw = " " + re.sub(r"\s+", " ", hypothesis_text.lower().strip()) + " "
    results: list[dict[str, Any]] = []
    passed = 0
    for label, accepted_variants in critical_items:
        matched_variant: str | None = None
        for variant in accepted_variants:
            v_norm = " " + " ".join(normalize_spoken_tokens(variant)) + " "
            v_raw = " " + re.sub(r"\s+", " ", variant.lower().strip()) + " "
            if (len(v_norm.strip()) > 0 and v_norm in hyp_norm) or (
                len(v_raw.strip()) > 0 and v_raw in hyp_raw
            ):
                matched_variant = variant
                break
        ok = matched_variant is not None
        if ok:
            passed += 1
        results.append(
            {
                "item": label,
                "matched": ok,
                "matched_variant": matched_variant,
            }
        )
    total = len(critical_items)
    return {
        "total_critical_items": total,
        "matched_critical_items": passed,
        "all_critical_matched": passed == total,
        "items": results,
    }


# ---------------------------------------------------------------------------
# Pure-CPU waveform diagnostics: clipping, silences, tail cutoff, pitch
# ---------------------------------------------------------------------------


def _estimate_f0_pure_numpy(
    pcm: np.ndarray,
    sample_rate: int,
    *,
    fmin_hz: float = 75.0,
    fmax_hz: float = 380.0,
) -> tuple[float | None, float | None, float]:
    """Estimate voiced median F0 (Hz), IQR (Hz), and voiced fraction cleanly on CPU."""
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if len(arr) < int(sample_rate * 0.08):
        return None, None, 0.0

    # Downsample by integer factor toward ~16 kHz for fast, accurate autocorrelation F0.
    decim = max(1, int(round(sample_rate / 16_000)))
    if decim > 1:
        # Simple boxcar anti-alias before decimation (sufficient for < 400 Hz F0).
        usable = (len(arr) // decim) * decim
        sig = arr[:usable].reshape(-1, decim).mean(axis=1).astype(np.float64)
        sr = float(sample_rate) / float(decim)
    else:
        sig = arr.astype(np.float64)
        sr = float(sample_rate)

    win = max(64, int(round(0.04 * sr)))  # 40 ms analysis window
    hop = max(32, int(round(0.01 * sr)))  # 10 ms hop
    min_lag = max(1, int(math.floor(sr / fmax_hz)))
    max_lag = min(win - 2, int(math.ceil(sr / fmin_hz)))
    if len(sig) < win or max_lag <= min_lag:
        return None, None, 0.0

    frame_starts = range(0, len(sig) - win + 1, hop)
    rms_vals: list[float] = []
    frames: list[np.ndarray] = []
    for st in frame_starts:
        fr = sig[st : st + win]
        fr = fr - np.mean(fr)
        rms_vals.append(float(np.sqrt(np.mean(fr * fr))))
        frames.append(fr)

    if not frames:
        return None, None, 0.0

    rms_arr = np.asarray(rms_vals, dtype=np.float64)
    active_thresh = max(0.008, float(np.percentile(rms_arr, 35)) * 0.8)
    f0_estimates: list[float] = []
    active_frames = 0

    for fr, fr_rms in zip(frames, rms_vals):
        if fr_rms < active_thresh:
            continue
        active_frames += 1
        # Normalized autocorrelation via FFT (O(N log N))
        n_fft = 1 << (2 * win - 1).bit_length()
        spec = np.fft.rfft(fr, n=n_fft)
        acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
        energy0 = float(acf[0])
        if energy0 <= 1e-12:
            continue
        norm_acf = acf / energy0
        seg = norm_acf[min_lag : max_lag + 1]
        peak_rel = int(np.argmax(seg))
        peak_val = float(seg[peak_rel])
        if peak_val < 0.45:
            continue
        lag = min_lag + peak_rel
        # Parabolic interpolation around peak lag
        if 0 < peak_rel < len(seg) - 1:
            y0, y1, y2 = seg[peak_rel - 1], seg[peak_rel], seg[peak_rel + 1]
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                lag_f = lag + 0.5 * (y0 - y2) / denom
            else:
                lag_f = float(lag)
        else:
            lag_f = float(lag)
        if lag_f > 0:
            hz = sr / lag_f
            if fmin_hz <= hz <= fmax_hz:
                f0_estimates.append(hz)

    voiced_frac = (
        float(len(f0_estimates)) / float(active_frames) if active_frames > 0 else 0.0
    )
    if len(f0_estimates) < 3:
        return None, None, round(voiced_frac, 4)

    arr_f0 = np.asarray(f0_estimates, dtype=np.float64)
    med = float(np.median(arr_f0))
    iqr = float(np.percentile(arr_f0, 75) - np.percentile(arr_f0, 25))
    return round(med, 1), round(iqr, 1), round(voiced_frac, 4)


@dataclass
class ClipAcousticDiagnostics:
    """Objective waveform diagnostics for clipping, silences, tail cutoffs, and pitch."""

    sample_rate: int
    num_samples: int
    duration_ms: float
    non_finite_samples: int
    dc_offset: float
    peak_abs: float
    peak_dbfs: float
    rms_dbfs: float
    active_rms_dbfs: float
    crest_factor_db: float
    clipped_samples_099: int
    clipped_samples_0999: int
    clipped_fraction_0999: float
    max_consecutive_clipped_0999: int
    clipping_flag: bool
    initial_silence_ms: float
    trailing_silence_ms: float
    active_speech_ms: float
    speech_ratio: float
    internal_silence_count: int
    max_internal_silence_ms: float
    total_internal_silence_ms: float
    internal_silence_segments: list[dict[str, float]] = field(default_factory=list)
    long_silence_flag: bool = False
    tail_30ms_rms_dbfs: float = -120.0
    abrupt_tail_flag: bool = False
    f0_median_hz: float | None = None
    f0_iqr_hz: float | None = None
    voiced_fraction: float = 0.0
    words_per_second_active: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_waveform_diagnostics(
    pcm: np.ndarray,
    *,
    sample_rate: int = PRESENTATION_SAMPLE_RATE,
    reference_word_count: int | None = None,
    frame_ms: float = 10.0,
    silence_rms_threshold: float = 0.01,
    silence_peak_threshold: float = 0.02,
    internal_pause_min_ms: float = 350.0,
    long_silence_flag_ms: float = 900.0,
    initial_silence_flag_ms: float = 500.0,
) -> ClipAcousticDiagnostics:
    """Run deterministic pure-CPU acoustic diagnostics on mono float32 PCM."""
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    n = len(arr)
    duration_ms = samples_to_ms(n, sample_rate)
    finite_mask = np.isfinite(arr)
    non_finite = int(n - int(np.sum(finite_mask)))
    safe = np.where(finite_mask, arr, 0.0).astype(np.float64, copy=False)

    if n == 0:
        return ClipAcousticDiagnostics(
            sample_rate=sample_rate,
            num_samples=0,
            duration_ms=0.0,
            non_finite_samples=0,
            dc_offset=0.0,
            peak_abs=0.0,
            peak_dbfs=-120.0,
            rms_dbfs=-120.0,
            active_rms_dbfs=-120.0,
            crest_factor_db=0.0,
            clipped_samples_099=0,
            clipped_samples_0999=0,
            clipped_fraction_0999=0.0,
            max_consecutive_clipped_0999=0,
            clipping_flag=False,
            initial_silence_ms=0.0,
            trailing_silence_ms=0.0,
            active_speech_ms=0.0,
            speech_ratio=0.0,
            internal_silence_count=0,
            max_internal_silence_ms=0.0,
            total_internal_silence_ms=0.0,
            internal_silence_segments=[],
            long_silence_flag=False,
            tail_30ms_rms_dbfs=-120.0,
            abrupt_tail_flag=False,
            f0_median_hz=None,
            f0_iqr_hz=None,
            voiced_fraction=0.0,
            words_per_second_active=None,
        )

    dc_offset = float(np.mean(safe))
    abs_sig = np.abs(safe)
    peak_abs = float(np.max(abs_sig))
    rms = float(np.sqrt(np.mean((safe - dc_offset) ** 2)))
    peak_dbfs = 20.0 * math.log10(max(peak_abs, 1e-6))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-6))

    clip_099 = int(np.sum(abs_sig >= 0.99))
    clip_0999_mask = abs_sig >= 0.999
    clip_0999 = int(np.sum(clip_0999_mask))
    max_run = 0
    cur_run = 0
    if clip_0999 > 0:
        for val in clip_0999_mask:
            if val:
                cur_run += 1
                if cur_run > max_run:
                    max_run = cur_run
            else:
                cur_run = 0

    # Leading silence via canonical V3 SpeechOnsetDetector
    detector = SpeechOnsetDetector(
        sample_rate=sample_rate,
        frame_ms=frame_ms,
        rms_threshold=silence_rms_threshold,
        peak_threshold=silence_peak_threshold,
        min_consecutive_ms=20.0,
    )
    detector.observe(safe.astype(np.float32))
    initial_silence_ms = samples_to_ms(detector.initial_silence_samples, sample_rate)

    # Frame-level activity map for trailing silence, internal pauses, and active RMS
    frame_samples = max(1, ms_to_samples(frame_ms, sample_rate))
    n_frames = n // frame_samples
    active_flags: list[bool] = []
    active_frame_sq: list[float] = []
    for f_idx in range(n_frames):
        st = f_idx * frame_samples
        fr = safe[st : st + frame_samples]
        fr_c = fr - float(np.mean(fr))
        f_rms = float(np.sqrt(np.mean(fr_c * fr_c)))
        f_peak = float(np.max(np.abs(fr_c)))
        is_act = f_rms >= silence_rms_threshold and f_peak >= silence_peak_threshold
        active_flags.append(is_act)
        if is_act:
            active_frame_sq.append(f_rms * f_rms)

    if active_frame_sq:
        active_rms = math.sqrt(float(np.mean(active_frame_sq)))
    else:
        active_rms = rms
    active_rms_dbfs = 20.0 * math.log10(max(active_rms, 1e-6))
    crest_factor_db = peak_dbfs - active_rms_dbfs

    # First & last active frame indices
    active_indices = [idx for idx, flag in enumerate(active_flags) if flag]
    if active_indices:
        first_act = active_indices[0]
        last_act = active_indices[-1]
        trailing_silence_samples = max(0, n - (last_act + 1) * frame_samples)
        trailing_silence_ms = samples_to_ms(trailing_silence_samples, sample_rate)
    else:
        first_act = n_frames
        last_act = -1
        trailing_silence_ms = duration_ms

    # Internal silence gaps strictly between first_act and last_act
    internal_segments: list[dict[str, float]] = []
    min_gap_frames = max(1, int(math.ceil(internal_pause_min_ms / frame_ms)))
    if first_act < last_act:
        gap_start: int | None = None
        for idx in range(first_act, last_act + 1):
            if not active_flags[idx]:
                if gap_start is None:
                    gap_start = idx
            else:
                if gap_start is not None:
                    gap_len = idx - gap_start
                    if gap_len >= min_gap_frames:
                        start_ms = samples_to_ms(gap_start * frame_samples, sample_rate)
                        end_ms = samples_to_ms(idx * frame_samples, sample_rate)
                        internal_segments.append(
                            {
                                "start_ms": round(start_ms, 1),
                                "end_ms": round(end_ms, 1),
                                "duration_ms": round(end_ms - start_ms, 1),
                            }
                        )
                    gap_start = None

    max_internal_ms = max((seg["duration_ms"] for seg in internal_segments), default=0.0)
    total_internal_ms = sum(seg["duration_ms"] for seg in internal_segments)
    active_speech_ms = samples_to_ms(len(active_indices) * frame_samples, sample_rate)
    speech_ratio = (active_speech_ms / duration_ms) if duration_ms > 0 else 0.0

    # Tail 30 ms energy check for abrupt consonant/word cutoffs
    tail_samples = min(n, max(1, ms_to_samples(30.0, sample_rate)))
    tail_seg = safe[-tail_samples:]
    tail_rms = float(np.sqrt(np.mean((tail_seg - float(np.mean(tail_seg))) ** 2)))
    tail_rms_dbfs = 20.0 * math.log10(max(tail_rms, 1e-6))
    abrupt_tail_flag = bool(
        active_indices
        and trailing_silence_ms < 20.0
        and tail_rms >= max(silence_rms_threshold, active_rms * 0.25)
    )

    f0_med, f0_iqr, voiced_frac = _estimate_f0_pure_numpy(
        safe.astype(np.float32), sample_rate
    )
    wps: float | None = None
    if reference_word_count is not None and active_speech_ms > 0:
        span_s = max(
            active_speech_ms / 1000.0,
            (duration_ms - initial_silence_ms - trailing_silence_ms) / 1000.0,
        )
        if span_s > 0:
            wps = round(float(reference_word_count) / span_s, 2)

    clipping_flag = bool(clip_0999 > 0 or peak_abs >= 0.999)
    long_silence_flag = bool(
        max_internal_ms >= long_silence_flag_ms
        or initial_silence_ms >= initial_silence_flag_ms
    )

    return ClipAcousticDiagnostics(
        sample_rate=int(sample_rate),
        num_samples=int(n),
        duration_ms=round(duration_ms, 3),
        non_finite_samples=non_finite,
        dc_offset=round(dc_offset, 6),
        peak_abs=round(peak_abs, 5),
        peak_dbfs=round(peak_dbfs, 2),
        rms_dbfs=round(rms_dbfs, 2),
        active_rms_dbfs=round(active_rms_dbfs, 2),
        crest_factor_db=round(crest_factor_db, 2),
        clipped_samples_099=clip_099,
        clipped_samples_0999=clip_0999,
        clipped_fraction_0999=round(clip_0999 / float(n), 6),
        max_consecutive_clipped_0999=max_run,
        clipping_flag=clipping_flag,
        initial_silence_ms=round(initial_silence_ms, 2),
        trailing_silence_ms=round(trailing_silence_ms, 2),
        active_speech_ms=round(active_speech_ms, 2),
        speech_ratio=round(speech_ratio, 4),
        internal_silence_count=len(internal_segments),
        max_internal_silence_ms=round(max_internal_ms, 2),
        total_internal_silence_ms=round(total_internal_ms, 2),
        internal_silence_segments=internal_segments,
        long_silence_flag=long_silence_flag,
        tail_30ms_rms_dbfs=round(tail_rms_dbfs, 2),
        abrupt_tail_flag=abrupt_tail_flag,
        f0_median_hz=f0_med,
        f0_iqr_hz=f0_iqr,
        voiced_fraction=voiced_frac,
        words_per_second_active=wps,
    )


# ---------------------------------------------------------------------------
# Clean metadata-free WAV I/O & strict blind-pack leakage verifier
# ---------------------------------------------------------------------------


def write_clean_pcm16_wav(
    path: Path,
    pcm: np.ndarray,
    *,
    sample_rate: int = PRESENTATION_SAMPLE_RATE,
) -> dict[str, Any]:
    """Write a metadata-free mono 16-bit PCM WAV (RIFF/fmt/data chunks only) and return metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0)
    int16_pcm = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(int16_pcm.tobytes())
    raw = path.read_bytes()
    return {
        "path": str(path),
        "sample_rate": int(sample_rate),
        "samples": int(len(arr)),
        "duration_ms": round(samples_to_ms(len(arr), sample_rate), 3),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
    }


def read_wav_mono_float32(path: Path) -> tuple[np.ndarray, int]:
    """Read a PCM_16 WAV file into mono float32 [-1, 1] without external dependencies."""
    with wave.open(str(path), "rb") as wf:
        sr = int(wf.getframerate())
        channels = int(wf.getnchannels())
        sampwidth = int(wf.getsampwidth())
        n_frames = int(wf.getnframes())
        raw = wf.readframes(n_frames)
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={sampwidth} in {path}")
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32), sr


def inspect_wav_chunks(path: Path) -> list[str]:
    """Return top-level RIFF chunk IDs in a WAV file (verifies absence of LIST/INFO metadata)."""
    raw = Path(path).read_bytes()
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Not a valid RIFF/WAVE file: {path}")
    chunks: list[str] = []
    pos = 12
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4].decode("latin-1", errors="replace")
        csize = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        chunks.append(cid)
        pos += 8 + csize + (csize % 2)
    return chunks


DEFAULT_FORBIDDEN_BLIND_TOKENS: tuple[str, ...] = (
    "dots",
    "fulltext",
    "incremental",
    "paced",
    "stts",
    "interleave",
    "instruction_tts",
    "unblinded",
    "condition_key",
    "warm_grounded",
    "soft_reflective",
    "clear_everyday",
    "calm_british",
    "seed_202",
    "seed_203",
    "seed_301",
    "seed_303",
    "fixture",
)


def verify_blind_pack_hygiene(
    blind_dir: Path,
    *,
    forbidden_tokens: Sequence[str] = DEFAULT_FORBIDDEN_BLIND_TOKENS,
) -> dict[str, Any]:
    """Verify zero condition/provider/seed leakage across filenames, text files, and WAV headers."""
    root = Path(blind_dir)
    issues: list[str] = []
    wav_files = sorted(root.rglob("*.wav"))
    text_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".json", ".md", ".csv", ".txt"}
    )
    lowered_forbidden = [tok.lower() for tok in forbidden_tokens if tok]

    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix().lower()
        for tok in lowered_forbidden:
            if tok in rel:
                issues.append(f"Forbidden token {tok!r} in blind path: {rel}")

    for tf in text_files:
        content = tf.read_text(encoding="utf-8").lower()
        rel = tf.relative_to(root).as_posix()
        for tok in lowered_forbidden:
            if tok in content:
                issues.append(f"Forbidden token {tok!r} in blind file: {rel}")

    for wf in wav_files:
        rel = wf.relative_to(root).as_posix()
        try:
            chunks = inspect_wav_chunks(wf)
            extra = [c for c in chunks if c not in {"fmt ", "data"}]
            if extra:
                issues.append(f"Unexpected WAV metadata chunks {extra} in {rel}")
            pcm, sr = read_wav_mono_float32(wf)
            if sr != PRESENTATION_SAMPLE_RATE:
                issues.append(f"Unexpected sample rate {sr} in {rel}")
            if len(pcm) == 0:
                issues.append(f"Empty WAV file: {rel}")
        except Exception as exc:
            issues.append(f"Invalid WAV {rel}: {exc}")

    return {
        "ok": len(issues) == 0,
        "blind_dir": str(root),
        "wav_count": len(wav_files),
        "text_file_count": len(text_files),
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# Optional strictly offline local Whisper ASR verifier
# ---------------------------------------------------------------------------

DEFAULT_LOCAL_WHISPER_CHECKPOINT: Path = Path("/mnt/data/runtime-caches/whisper/base.en.pt")


class OfflineWhisperVerifier:
    """Strictly offline Whisper ASR diagnostic wrapper (zero downloads)."""

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_LOCAL_WHISPER_CHECKPOINT,
        *,
        device: str = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path).expanduser()
        self.device = device
        self._model: Any | None = None
        self.sha256: str | None = None
        self.available: bool = False
        self.unavailable_reason: str | None = None

        if not self.checkpoint_path.is_file():
            self.unavailable_reason = f"Local Whisper checkpoint missing: {self.checkpoint_path}"
            return
        try:
            import whisper

            self.sha256 = hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()
            self._model = whisper.load_model(str(self.checkpoint_path), device=self.device)
            self.available = True
        except Exception as exc:
            self.unavailable_reason = f"Failed to load local Whisper checkpoint: {exc}"

    def transcribe(self, wav_path: Path) -> str | None:
        if not self.available or self._model is None:
            return None
        use_fp16 = self.device.startswith("cuda")
        res = self._model.transcribe(str(wav_path), language="en", fp16=use_fp16)
        return str(res.get("text", "")).strip()

    def provenance(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "checkpoint_path": str(self.checkpoint_path),
            "sha256": self.sha256,
            "device": self.device,
            "unavailable_reason": self.unavailable_reason,
        }
