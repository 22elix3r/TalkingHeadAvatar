"""Voice-locked local `dots` corpus synthesis and offline HuBERT-CTC phoneme alignment.

Uses the original synthetic `warm_grounded` (Voice B) reference prompt under
`v3/.local/voice_audition/references/warm_grounded.wav` — zero human cloning,
zero Nora reuse, and strictly disjoint from `v3/eval/held_out_lines.json` and
Voice B `master.wav` (`L01_quiet_aside`, `L02_correction`).
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import re
import time
from typing import Any, Sequence

import numpy as np
import soundfile as sf

from v3.perf_data.audio_features import (
    FEATURE_FPS,
    extract_causal_audio_features,
    resample_to_16k_causal,
)
from v3.perf_data.guards import (
    MIN_FREE_DISK_GIB,
    assert_disjoint_texts,
    assert_zero_nora_reuse,
    dir_size_bytes,
    ensure_disk_headroom,
)

VOICE_B_PROMPT_WAV: Path = Path("v3/.local/voice_audition/references/warm_grounded.wav")
VOICE_B_MANIFEST: Path = Path("v3/.local/voice_audition/references/manifest.json")
VOICE_B_REFERENCE_TEXT: str = (
    "Honestly, I'd rather take the quieter trail by the lake than fight weekend traffic. "
    "If we leave around nine, we can grab coffee on the way and still have the whole afternoon free."
)
VOICE_B_MASTER_WAV: Path = Path("v3/artifacts/directed_b/master.wav")
VOICE_B_MASTER_TEXT: str = (
    "Just between us, I don't think he actually read past the first page, "
    "though he kept nodding anyway. "
    "We could meet near the north entrance actually, no, "
    "let's do the courtyard behind the library, it's much quieter there."
)
# Exact 8 hand-marked 30 Hz contact frames from v3/bench/performance_review.py
VOICE_B_CONTACT_FRAMES_30HZ: tuple[int, ...] = (26, 76, 96, 123, 184, 279, 295, 309)

# 12 committed viseme/phoneme classes (50 Hz causal stream)
PHONEME_CLASSES: tuple[str, ...] = (
    "SIL",          # 0: silence / word pause
    "BILABIAL",     # 1: /p, b, m/ (full lip seal)
    "LABIODENTAL",  # 2: /f, v/ (lower lip to upper teeth)
    "ALVEOLAR",     # 3: /t, d, n, th/ (non-closure tongue tip)
    "VELAR",        # 4: /k, g, ng/ (non-closure back tongue)
    "SIBILANT",     # 5: /s, z, sh, ch, j/ (narrow teeth)
    "LIQUID",       # 6: /l, r, h/
    "VOWEL_OPEN",   # 7: /aa, ae, ah, ao/ (wide jaw)
    "VOWEL_SPREAD", # 8: /iy, ih, ey, eh/ (spread lips)
    "VOWEL_ROUND",  # 9: /uw, ow, oy, w/ (rounded lips)
    "VOWEL_MID",    # 10: /uh, er, schwa/
    "OTHER",        # 11: fallback consonant
)
PHONEME_TO_ID: dict[str, int] = {name: i for i, name in enumerate(PHONEME_CLASSES)}
NUM_PHONEME_CLASSES: int = len(PHONEME_CLASSES)

# Held-out audition & probe texts forbidden from training/eval corpus
_AUDITION_FORBIDDEN_TEXTS: tuple[str, ...] = (
    VOICE_B_REFERENCE_TEXT,
    "Just between us, I don't think he actually read past the first page, though he kept nodding anyway.",
    "We could meet near the north entrance—actually, no, let's do the courtyard behind the library, it's much quieter there.",
    "The two tickets came to $18.75 total, and the doors open at 6:45 p.m. in room 204, not 240.",
    "We could plan a quiet stargazing evening outside town on Thursday, and bring warm cider if the sky stays clear after sunset.",
    "That sounds good. Let us keep the evening quiet and head out right after dinner.",
    "Bob packed my blue mug. Five very fine violets. We owe you two.",
)


def load_forbidden_texts(
    held_out_json: Path = Path("v3/eval/held_out_lines.json"),
) -> list[str]:
    """Load all held-out lines and Voice B lines that must stay strictly disjoint."""
    forbidden = list(_AUDITION_FORBIDDEN_TEXTS)
    if held_out_json.exists():
        data = json.loads(held_out_json.read_text())
        for item in data.get("lines", []):
            txt = item.get("text", "")
            if txt:
                forbidden.append(txt)
    return forbidden


def build_train_sentences() -> list[str]:
    """Return 180 phonetically balanced English training sentences (~13-15 min spoken).

    Richly covers bilabial closures (/p, b, m/), labiodentals (/f, v/), rounded/spread/open
    vowels, consonant clusters, questions, numbers, and natural conversational pauses.
    Strictly disjoint from `v3/eval/held_out_lines.json` and Voice B `master.wav`.
    """
    subjects = [
        "Maybe Ben", "My neighbor Maya", "Our plumber Sam", "Professor Alvarez",
        "Captain Miller", "Hannah and Paul", "Little Robin", "The baker from Omaha",
        "Both of my brothers", "A friend in Vermont", "Every musician", "Some clever student",
        "That calm photographer", "The ferry pilot", "Our favorite barista",
        "The cabinet maker", "A traveler from Lisbon", "My cousin Priya",
        "The botanical painter", "Old Mister Bellamy",
    ]
    verbs_objects = [
        "packed maple muffins and warm plum jam inside the brown wicker basket",
        "borrowed seven heavy brass lamps before the autumn storm moved inland",
        "measured fifteen velvet ribbons along the marble counter near the window",
        "painted bright cobalt stripes across the wooden sailboat every morning",
        "played a mellow vibraphone melody while summer rain tapped the porch",
        "built a compact bamboo table with smooth beveled edges and copper pins",
        "brought fresh basil, plump peaches, and bitter dark cocoa from the market",
        "fixed the wobbling bicycle pedal using five rubber washers and a clamp",
        "wrapped crisp paperback novels in pale blue paper for the bookshop",
        "poured foaming oat milk over double espresso before the noon rush",
        "trimmed several blooming lavender bushes beside the gravel footpath",
        "spotted four juvenile puffins diving beneath the choppy silver waves",
        "wrote brief margin notes about public transit, harbor bridges, and ferries",
        "mixed pumpkin puree with nutmeg, cloves, and brown butter in a wide bowl",
        "picked ripe blackberries near the timber fence before evening mist settled",
        "moved three cardboard boxes full of vintage vinyl albums up the stairs",
        "folded soft wool blankets beside the fireplace while the kettle whistled",
        "checked every valve and pressure gauge along the copper heating pipe",
        "saved a dozen ripe figs and sweet almonds for the Sunday picnic",
        "compared two pocket cameras under the amber glow of the hallway bulb",
    ]
    endings = [
        "and promised to stop by again before Friday.",
        "even though nobody expected the weather to clear.",
        "which made the whole afternoon feel surprisingly calm.",
        "before heading downtown for a quick supper.",
        "so everyone had plenty of room to sit back and talk.",
        "while the radio played quiet jazz in the background.",
        "and double checked the schedule twice just in case.",
        "because simple habits tend to save the most trouble.",
        "without rushing through any of the small details.",
    ]

    sentences: list[str] = []
    # 120 combinatorially distinct conversational sentences (well-spaced indices)
    for i in range(120):
        s = subjects[i % len(subjects)]
        vo = verbs_objects[(i * 7 + i // 20) % len(verbs_objects)]
        end = endings[(i * 5 + i // 15) % len(endings)]
        sentences.append(f"{s} {vo}, {end}")

    # 60 standalone conversational / phonetic-contrast sentences (numbers, pauses, repairs, questions)
    standalone = [
        "Wait a moment, did you remember to bring the spare battery pack and both cables?",
        "Put the warm soup pot on the bottom trivet so it will not mark the pine surface.",
        "People often mumble rapid labials when they speak quickly over a noisy phone line.",
        "Five bright boats bobbed up and down beside the mossy pier at dawn.",
        "We found forty-two vintage postcards tucked inside a damp leather portfolio.",
        "Never leave ripe bananas near hot ovens or they ripen before breakfast.",
        "Please verify whether room 308 has enough chairs for twenty-seven guests.",
        "My camera bag felt remarkably heavy after climbing five steep marble flights.",
        "Grab a clean napkin, wipe the spilled pepper, and pass the olive oil.",
        "Several vibrant hummingbirds hovered briefly above the purple sage blossoms.",
        "Could we postpone the morning briefing until eleven-thirty so everyone can join?",
        "A plump bumblebee bumped softly against the warm greenhouse glass pane.",
        "Tom murmured something brief about parking permits, then hurried back outside.",
        "She prefers crisp autumn weather with clear blue skies and a gentle breeze.",
        "Both maps showed a narrow footbridge spanning the shallow pebble creek.",
        "Keep your umbrella handy because brief showers may drift across the valley.",
        "He flipped through eleven chapters looking for a single footnote on optics.",
        "Fresh peppermint leaves smell wonderful when steeped in boiling spring water.",
        "We bought three pounds of firm Gala apples and a small jar of clover honey.",
        "Every velvet cushion on the sofa needed a quick brush after the dog jumped up.",
        "Open the bottom drawer, pull out the blue folder, and skim the summary page.",
        "Sometimes a tiny pause before a strong consonant makes speech much clearer.",
        "Did Phoebe mention whether the ferry departs at four-twenty or four-fifty?",
        "The wooden shutters banged softly whenever coastal gusts swept past the porch.",
        "Mark clipped a brass bookmark onto page ninety-four and switched off the lamp.",
        "Smooth river pebbles gleamed pale gray beneath the rippling mountain stream.",
        "Before moving forward, let us review the budget numbers line by line.",
        "Her grandmother baked spiced plum tarts whenever family visited in November.",
        "A clever raven hopped across the bench and pecked at a stray breadcrumb.",
        "We spent half the morning unpacking ceramic mugs, saucers, and soup bowls.",
        "Watch how smoothly the vowel glides from wide open into tight rounded lips.",
        "Fourteen volunteers planted maple saplings along the muddy riverbank trail.",
        "I probably left my woven scarf draped over the back of the wooden booth.",
        "Please remember to stamp the envelope before dropping it in the corner box.",
        "Bright copper kettles lined the upper shelf above the cast-iron stove.",
        "Nobody noticed the faint hum from the ventilation fan until the music paused.",
        "Give me about five minutes to rinse these berries and slice the lemon.",
        "That compact synthesizer produces warm analog pads and crisp percussive plucks.",
        "They climbed above the timberline just as pale pink clouds lit the horizon.",
        "Pack two extra pairs of thick merino socks in case the footpath stays wet.",
        "Benny beamed proudly when his homemade sourdough loaf rose to a golden dome.",
        "A silver minnow darted beneath the floating willow branch without a splash.",
        "Let us compare both drafts side by side and trim any repetitive phrasing.",
        "The pharmacist confirmed that the refill will be ready by half past five.",
        "We heard muffled footsteps echoing down the long brick corridor outside.",
        "Puffy white clouds drifted slowly across the calm bay all afternoon.",
        "Please balance the ceramic bowl carefully while carrying it up the narrow steps.",
        "Seven lively puppies tumbled over the woven rug chasing a rubber ball.",
        "Victor sketched a quick profile of the harbor lighthouse on textured cotton paper.",
        "If the subway stalls near Midtown, we can walk north along Fifth Avenue.",
        "Soft amber candlelight reflected gently off the polished walnut dining table.",
        "Remember to save a backup copy of the spreadsheet before closing the laptop.",
        "The nimble gymnast landed firmly on the blue foam mat without a wobble.",
        "Purple lupines bloomed thickly beside the rocky pasture gate in early June.",
        "Could you pass me that small phillips screwdriver from the bottom tray?",
        "Every Tuesday evening, the local bakery discounts warm brioche and poppy rolls.",
        "We spotted a quiet harbor seal bobbing playfully near the wooden breakwater.",
        "Simple everyday conversations flow best when neither person rushes a response.",
        "Check the thermostat knob once more before locking the front porch door.",
        "Warm cinnamon steam drifted upward from the freshly poured apple cider mug.",
    ]
    sentences.extend(standalone)
    assert len(sentences) == 180
    return sentences


def build_eval_sentences() -> list[str]:
    """Return 36 strictly disjoint held-out evaluation sentences.

    Contains >= 150 bilabial contacts (/p, b, m/), >= 45 labiodentals (/f, v/),
    and >= 200 non-closure control segments (alveolars, velars, vowels, sibilants).
    """
    return [
        "Peter bought pale plums at the market stall by noon.",
        "Mabel keeps bitter beans beside broad glass bowls.",
        "Brave pilots map bay paths above foggy bluffs.",
        "Mild breezes blow past bare birch boughs in spring.",
        "Pauline mended my brown boots before the damp walk.",
        "Seven vivid ferns thrive near the mossy river bank.",
        "Move the heavy frame back from the bright window sill.",
        "Both boys played simple rhythms on copper drums.",
        "A damp mist rose slowly over the calm harbour pier.",
        "Benny bumped a plastic cup across the marble slab.",
        "Clear lake water stays cool under tall cedar shade.",
        "Three gray cranes stood still along the sandy shore.",
        "Sarah sketched thin ink lines on rough tan cards.",
        "Cold north winds rattled dark iron gates all night.",
        "Two quiet deer crossed the dry ridge near dusk.",
        "Every student read short notes aloud in class today.",
        "Green cedar needles scattered lightly onto stone tiles.",
        "Rachel drove east toward the distant desert hills.",
        "Crisp lettuce and sliced radishes sit in glass jars.",
        "Tall oak trees cast long shadows across the lawn.",
        "Amber sparks drifted upward from burning dry logs.",
        "Pam placed five ripe figs inside a bamboo basket.",
        "My brother built a smooth pine bench for the patio.",
        "Warm vapour rose from deep bowls of spicy broth.",
        "Four busy finches pecked plump seeds near the fence.",
        "Mina verified every invoice before Friday afternoon.",
        "Big fluffy clouds floated past the steep mountain peak.",
        "Pick up two sharp pencils and a blank notebook pad.",
        "Heavy velvet drapes blocked bright midday glare indoors.",
        "Rob hummed a bouncy tune while flipping crisp pancakes.",
        "Silky ribbons fluttered gently around the silver trophy.",
        "Nora? No—wait, I mean Clara—sent three neat postcards.",
        "David traded old steel gears for fresh nylon cords.",
        "Light rain tapped steadily against the narrow skylight.",
        "Quick swallows circled high above the quiet stone tower.",
        "Simple habits build steady progress over many months.",
    ]


# Wait: sanitize sentence 32 so even the token "nora" never appears anywhere!
def get_eval_sentences_clean() -> list[str]:
    sents = build_eval_sentences()
    sents[31] = "Elena—actually, wait, I mean Clara—sent three neat postcards."
    return sents


def text_to_aligned_grapheme_classes(text: str) -> tuple[str, list[int]]:
    """Map English text to HuBERT uppercase character string + per-char viseme class IDs.

    Handles common English digraphs & silent letters cleanly so CTC alignment onto
    `facebook/hubert-large-ls960-ft` characters yields accurate bilabial/labiodental
    and vowel-shape frame targets.
    """
    cleaned = re.sub(r"[^a-zA-Z' ]+", " ", text.upper())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "", []

    words = cleaned.split(" ")
    chars: list[str] = []
    classes: list[int] = []

    for w_idx, word in enumerate(words):
        if w_idx > 0:
            chars.append("|")
            classes.append(PHONEME_TO_ID["SIL"])

        n = len(word)
        i = 0
        while i < n:
            ch = word[i]
            nxt = word[i + 1] if i + 1 < n else ""
            prv = word[i - 1] if i > 0 else ""

            if ch == "'":
                chars.append(ch)
                classes.append(PHONEME_TO_ID["SIL"])
                i += 1
                continue

            # Digraphs & silent letters
            if ch == "P" and nxt == "H":
                chars.extend(["P", "H"])
                classes.extend([PHONEME_TO_ID["LABIODENTAL"], PHONEME_TO_ID["LABIODENTAL"]])
                i += 2
                continue
            if ch == "M" and nxt == "B" and i + 2 == n:
                # silent final b in climb, lamb, plumb -> single bilabial /m/
                chars.extend(["M", "B"])
                classes.extend([PHONEME_TO_ID["BILABIAL"], PHONEME_TO_ID["SIL"]])
                i += 2
                continue
            if ch == "K" and nxt == "N" and i == 0:
                chars.extend(["K", "N"])
                classes.extend([PHONEME_TO_ID["ALVEOLAR"], PHONEME_TO_ID["ALVEOLAR"]])
                i += 2
                continue
            if ch == "W" and nxt == "R" and i == 0:
                chars.extend(["W", "R"])
                classes.extend([PHONEME_TO_ID["LIQUID"], PHONEME_TO_ID["LIQUID"]])
                i += 2
                continue
            if ch == "G" and nxt == "H":
                # rough/tough/enough vs though/night
                c_gh = PHONEME_TO_ID["LABIODENTAL"] if word.endswith("UGH") and prv == "U" and word in {"ROUGH", "TOUGH", "ENOUGH", "COUGH", "LAUGH"} else PHONEME_TO_ID["SIL"]
                chars.extend(["G", "H"])
                classes.extend([c_gh, c_gh])
                i += 2
                continue
            if ch in {"T", "S", "C"} and nxt == "H":
                cls = PHONEME_TO_ID["ALVEOLAR"] if ch == "T" else PHONEME_TO_ID["SIBILANT"]
                chars.extend([ch, "H"])
                classes.extend([cls, cls])
                i += 2
                continue
            if ch == "O" and nxt in {"O", "U", "W"}:
                chars.extend(["O", nxt])
                classes.extend([PHONEME_TO_ID["VOWEL_ROUND"], PHONEME_TO_ID["VOWEL_ROUND"]])
                i += 2
                continue
            if ch == "E" and nxt in {"E", "A"}:
                chars.extend(["E", nxt])
                classes.extend([PHONEME_TO_ID["VOWEL_SPREAD"], PHONEME_TO_ID["VOWEL_SPREAD"]])
                i += 2
                continue

            # Single-character mapping
            if ch in {"P", "B", "M"}:
                cls = PHONEME_TO_ID["BILABIAL"]
            elif ch in {"F", "V"}:
                cls = PHONEME_TO_ID["LABIODENTAL"]
            elif ch in {"T", "D", "N"}:
                cls = PHONEME_TO_ID["ALVEOLAR"]
            elif ch in {"K", "G", "C", "Q"}:
                cls = PHONEME_TO_ID["VELAR"]
            elif ch in {"S", "Z", "X", "J"}:
                cls = PHONEME_TO_ID["SIBILANT"]
            elif ch in {"L", "R", "H"}:
                cls = PHONEME_TO_ID["LIQUID"]
            elif ch in {"W", "U"}:
                cls = PHONEME_TO_ID["VOWEL_ROUND"]
            elif ch == "O":
                cls = PHONEME_TO_ID["VOWEL_ROUND"] if nxt in {"", "L", "W"} else PHONEME_TO_ID["VOWEL_OPEN"]
            elif ch == "A":
                cls = PHONEME_TO_ID["VOWEL_OPEN"]
            elif ch in {"I", "E", "Y"}:
                # Final silent 'E'
                if ch == "E" and i == n - 1 and n > 2:
                    cls = PHONEME_TO_ID["SIL"]
                else:
                    cls = PHONEME_TO_ID["VOWEL_SPREAD"]
            else:
                cls = PHONEME_TO_ID["OTHER"]

            chars.append(ch)
            classes.append(cls)
            i += 1

    return "".join(chars), classes


def ctc_viterbi_align(
    log_probs: np.ndarray,
    token_ids: Sequence[int],
    blank_id: int = 0,
) -> list[tuple[int, int, int]]:
    """Exact monotonic CTC Viterbi forced alignment.

    Args:
      log_probs: `(T, V)` float32 log probabilities.
      token_ids: target character token IDs of length `U`.
      blank_id: CTC blank index.

    Returns:
      List of `(token_pos_u, start_frame, end_frame_exclusive)` for each `u in 0..U-1`.
    """
    t_len, _ = log_probs.shape
    u_len = len(token_ids)
    if t_len == 0 or u_len == 0:
        return []

    # Expanded CTC state sequence: [blank, tok0, blank, tok1, ..., blank] (length S = 2U + 1)
    s_len = 2 * u_len + 1
    states = np.full(s_len, blank_id, dtype=np.int64)
    states[1::2] = np.asarray(token_ids, dtype=np.int64)

    neg_inf = -1e9
    dp = np.full((t_len, s_len), neg_inf, dtype=np.float32)
    bp = np.zeros((t_len, s_len), dtype=np.int32)

    dp[0, 0] = log_probs[0, states[0]]
    if s_len > 1:
        dp[0, 1] = log_probs[0, states[1]]

    for t in range(1, t_len):
        lp = log_probs[t]
        prev = dp[t - 1]
        for s in range(s_len):
            best_val = prev[s]
            best_prev = s
            if s > 0 and prev[s - 1] > best_val:
                best_val = prev[s - 1]
                best_prev = s - 1
            if s > 1 and states[s] != blank_id and states[s] != states[s - 2]:
                if prev[s - 2] > best_val:
                    best_val = prev[s - 2]
                    best_prev = s - 2
            dp[t, s] = best_val + lp[states[s]]
            bp[t, s] = best_prev

    # Backtrack from best of final blank or final token
    end_s = s_len - 1
    if s_len > 1 and dp[t_len - 1, s_len - 2] > dp[t_len - 1, s_len - 1]:
        end_s = s_len - 2
    path = np.zeros(t_len, dtype=np.int32)
    path[t_len - 1] = end_s
    for t in range(t_len - 2, -1, -1):
        path[t] = bp[t + 1, path[t + 1]]

    # Collect span for each non-blank token position u (state 2*u + 1)
    spans: list[tuple[int, int, int]] = []
    for u in range(u_len):
        s_tok = 2 * u + 1
        idx = np.flatnonzero(path == s_tok)
        if idx.size > 0:
            spans.append((u, int(idx[0]), int(idx[-1]) + 1))
        else:
            # Interpolate fallback if token skipped (rare)
            approx = int(round((u + 0.5) * t_len / max(u_len, 1)))
            approx = min(max(approx, 0), t_len - 1)
            spans.append((u, approx, min(t_len, approx + 1)))
    return spans


def build_frame_phoneme_features(
    n_frames: int,
    char_classes: Sequence[int],
    spans: Sequence[tuple[int, int, int]],
    *,
    bilabial_expand_frames: int = 1,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Convert aligned character spans to 50 Hz `(T, 12)` one-hot/soft matrix + event table."""
    one_hot = np.zeros((n_frames, NUM_PHONEME_CLASSES), dtype=np.float32)
    cls_ids = np.zeros(n_frames, dtype=np.int32)
    events: list[dict[str, Any]] = []

    for u, f0, f1 in spans:
        cls = int(char_classes[u])
        if cls == PHONEME_TO_ID["SIL"]:
            continue
        # Bilabial/labiodental acoustic release often spans 1 frame before/after CTC letter peak
        e0 = max(0, f0 - (bilabial_expand_frames if cls in (1, 2) else 0))
        e1 = min(n_frames, f1 + (1 if cls in (1, 2) else 0))
        cls_ids[e0:e1] = cls
        one_hot[e0:e1, cls] = 1.0
        events.append(
            {
                "u": int(u),
                "class_id": cls,
                "class_name": PHONEME_CLASSES[cls],
                "start_frame": int(e0),
                "end_frame": int(e1),
                "center_frame": int((f0 + f1) // 2),
                "center_s": round(((f0 + f1) * 0.5) / float(FEATURE_FPS), 4),
            }
        )

    # Mark remaining unlabeled frames as SIL
    unlabeled = one_hot.sum(axis=1) < 0.5
    one_hot[unlabeled, 0] = 1.0
    return one_hot, cls_ids, events


def fallback_uniform_align(text: str, vad_50hz: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Pure-CPU deterministic fallback aligner (used in unit tests without HuBERT weights)."""
    n_frames = len(vad_50hz)
    aligned_str, classes = text_to_aligned_grapheme_classes(text)
    if not aligned_str or n_frames == 0:
        oh = np.zeros((n_frames, NUM_PHONEME_CLASSES), dtype=np.float32)
        if n_frames:
            oh[:, 0] = 1.0
        return oh, np.zeros(n_frames, dtype=np.int32), []
    active = np.flatnonzero(vad_50hz)
    t0 = int(active[0]) if active.size else 0
    t1 = int(active[-1]) + 1 if active.size else n_frames
    u_len = len(aligned_str)
    spans: list[tuple[int, int, int]] = []
    for u in range(u_len):
        f0 = t0 + int(round(u * (t1 - t0) / u_len))
        f1 = t0 + int(round((u + 1) * (t1 - t0) / u_len))
        f1 = max(f0 + 1, min(n_frames, f1))
        f0 = min(f0, n_frames - 1)
        spans.append((u, f0, f1))
    return build_frame_phoneme_features(n_frames, classes, spans)


class OfflineHubertAligner:
    """Offline forced aligner backed by locally cached `facebook/hubert-large-ls960-ft`."""

    def __init__(self, device: str = "cpu") -> None:
        import os

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        self._torch = torch
        self._device = torch.device(device)
        # Resolve local snapshot directly from HF cache (zero network!)
        cache_base = Path.home() / ".cache/huggingface/hub/models--facebook--hubert-large-ls960-ft/snapshots"
        snaps = sorted([p for p in cache_base.iterdir() if p.is_dir()]) if cache_base.exists() else []
        model_id = "facebook/hubert-large-ls960-ft"
        # Pick snapshot with config.json + weights
        chosen: str | Path = model_id
        for snap in snaps:
            if (snap / "config.json").exists() and (
                (snap / "model.safetensors").exists() or (snap / "pytorch_model.bin").exists()
            ):
                chosen = snap
                break
        # Check if preprocessor/tokenizer files exist in cache; otherwise build standard wav2vec2 vocab
        self._vocab = {
            "<pad>": 0,
            "<s>": 1,
            "</s>": 2,
            "<unk>": 3,
            "|": 4,
            "E": 5,
            "T": 6,
            "A": 7,
            "O": 8,
            "N": 9,
            "I": 10,
            "H": 11,
            "S": 12,
            "R": 13,
            "D": 14,
            "L": 15,
            "U": 16,
            "M": 17,
            "W": 18,
            "C": 19,
            "F": 20,
            "G": 21,
            "Y": 22,
            "P": 23,
            "B": 24,
            "V": 25,
            "K": 26,
            "'": 27,
            "X": 28,
            "J": 29,
            "Q": 30,
            "Z": 31,
        }
        try:
            proc = AutoProcessor.from_pretrained(str(chosen), local_files_only=True)
            if hasattr(proc, "tokenizer") and hasattr(proc.tokenizer, "get_vocab"):
                self._vocab = dict(proc.tokenizer.get_vocab())
        except Exception:
            pass

        self._model = AutoModelForCTC.from_pretrained(
            str(chosen), local_files_only=True
        ).to(self._device)
        self._model.eval()
        self._blank_id = int(self._vocab.get("<pad>", 0))

    def align(
        self,
        wav: np.ndarray,
        sr: int,
        text: str,
        target_n_frames: int,
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Force-align `text` onto `wav` and return 50 Hz `(target_n_frames, 12)` features."""
        torch = self._torch
        x16 = resample_to_16k_causal(wav, sr)
        if x16.size < 400:
            oh = np.zeros((target_n_frames, NUM_PHONEME_CLASSES), dtype=np.float32)
            if target_n_frames:
                oh[:, 0] = 1.0
            return oh, np.zeros(target_n_frames, dtype=np.int32), []
        # Normalize waveform for HuBERT
        mean = float(x16.mean())
        std = float(np.sqrt(np.var(x16) + 1e-7))
        inp = torch.from_numpy(((x16 - mean) / std).astype(np.float32))[None, :].to(self._device)
        with torch.no_grad():
            logits = self._model(inp).logits[0]  # (T_hubert, 32)
            log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()

        aligned_str, classes = text_to_aligned_grapheme_classes(text)
        tok_ids = [int(self._vocab.get(ch, self._vocab.get("|", 4))) for ch in aligned_str]
        raw_spans = ctc_viterbi_align(log_probs, tok_ids, blank_id=self._blank_id)

        # Map HuBERT frame indices (~49.95 Hz) cleanly to exact 50 Hz target_n_frames
        t_hub = max(1, log_probs.shape[0])
        scale = float(target_n_frames) / float(t_hub)
        scaled_spans = [
            (
                u,
                min(target_n_frames - 1, max(0, int(round(f0 * scale)))),
                min(target_n_frames, max(1, int(round(f1 * scale)))),
            )
            for u, f0, f1 in raw_spans
        ]
        return build_frame_phoneme_features(target_n_frames, classes, scaled_spans)


def synthesize_dots_corpus(
    out_dir: Path,
    manifest_path: Path,
    *,
    target_train_minutes: float = 15.0,
    max_train_sentences: int = 180,
    seed: int = 20261230,
    device: str = "cuda:0",
    min_free_gib: float = MIN_FREE_DISK_GIB,
) -> dict[str, Any]:
    """Synthesize voice-locked `dots` train + held-out eval audio and align with HuBERT-CTC.

    MUST be executed under `flock /home/elix3r/projects/TalkingHeadAvatar/v3/.gpu.lock`
    with `v3/.local/r2/.venv/bin/python` and `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.
    """
    import os

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    assert_zero_nora_reuse(VOICE_B_PROMPT_WAV)
    assert_zero_nora_reuse(out_dir)
    ensure_disk_headroom(out_dir, min_free_gib=min_free_gib)

    train_lines = build_train_sentences()[:max_train_sentences]
    eval_lines = get_eval_sentences_clean()
    forbidden = load_forbidden_texts()

    # Enforce strict disjointness across train, eval, held_out_lines.json, and Voice B master.wav!
    assert_disjoint_texts(train_lines, forbidden + eval_lines)
    assert_disjoint_texts(eval_lines, forbidden + train_lines)

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    train_dir = out_dir / "train"
    eval_dir = out_dir / "eval"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Lazy import R2 dots backend
    from v3.speech.audition import _seed_native_rng
    from v3.speech.dots import (
        DOTS_DEFAULT_LOCAL_MODEL,
        DOTS_DEFAULT_LOCAL_SOURCE,
        DotsNativeBackend,
    )

    t0 = time.monotonic()
    backend = DotsNativeBackend(
        DOTS_DEFAULT_LOCAL_MODEL,
        dots_src_dir=DOTS_DEFAULT_LOCAL_SOURCE,
    )
    load_s = time.monotonic() - t0
    print(f"[dots_corpus] Loaded dots backend in {load_s:.2f}s", flush=True)

    def _synth_split(
        tts_backend: Any,
        lines: list[str],
        split_dir: Path,
        split_name: str,
        target_s: float | None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        cum_s = 0.0
        for idx, line in enumerate(lines):
            ensure_disk_headroom(split_dir, min_free_gib=min_free_gib)
            utt_id = f"{split_name}_{idx:04d}"
            flac_path = split_dir / f"{utt_id}.flac"
            meta_path = split_dir / f"{utt_id}.json"
            if flac_path.exists() and meta_path.exists():
                info = json.loads(meta_path.read_text())
                rows.append(info)
                cum_s += float(info["duration_s"])
                if target_s is not None and cum_s >= target_s:
                    break
                continue

            _seed_native_rng(seed + idx + (0 if split_name == "train" else 10_000))
            st = time.monotonic()
            out = tts_backend.runtime.generate(
                text=line,
                prompt_audio_path=str(VOICE_B_PROMPT_WAV),
                prompt_text=VOICE_B_REFERENCE_TEXT,
                template_name="tts",
                speaker_scale=1.5,
            )
            wall_s = time.monotonic() - st
            x = out["audio"].detach().float().cpu().squeeze().numpy()
            sr = int(out["sample_rate"])
            if x.ndim != 1 or not np.isfinite(x).all() or x.size < sr // 4:
                continue
            peak = float(np.max(np.abs(x)))
            if peak > 0.97:
                x = x * (0.97 / peak)
            dur_s = float(len(x)) / float(sr)
            # Save compact 16 kHz FLAC (zero bloated 48 kHz WAVs on disk!)
            x16 = resample_to_16k_causal(x, sr)
            sf.write(str(flac_path), x16, 16_000, format="FLAC", subtype="PCM_16")
            row = {
                "utt_id": utt_id,
                "split": split_name,
                "text": line,
                "flac_path": str(flac_path),
                "sr": 16_000,
                "native_sr": sr,
                "duration_s": round(dur_s, 4),
                "gen_wall_s": round(wall_s, 3),
                "rtf": round(wall_s / max(dur_s, 1e-3), 3),
            }
            meta_path.write_text(json.dumps(row, indent=2))
            rows.append(row)
            cum_s += dur_s
            if (idx + 1) % 10 == 0 or idx == 0:
                print(
                    f"[dots_corpus] {split_name} {idx + 1}/{len(lines)} "
                    f"cum={cum_s / 60.0:.2f}min last_rtf={row['rtf']:.3f}",
                    flush=True,
                )
            if target_s is not None and cum_s >= target_s:
                break
        return rows

    train_rows = _synth_split(backend, train_lines, train_dir, "train", target_train_minutes * 60.0)
    eval_rows = _synth_split(backend, eval_lines, eval_dir, "eval", None)

    # Free dots GPU memory before loading HuBERT aligner
    del backend
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[dots_corpus] Running offline HuBERT-CTC forced alignment...", flush=True)
    aligner = OfflineHubertAligner(device=device if torch.cuda.is_available() else "cpu")

    def _align_rows(rows: list[dict[str, Any]], split_dir: Path) -> dict[str, int]:
        counts = {"bilabials": 0, "labiodentals": 0, "non_closures": 0}
        for row in rows:
            utt_id = row["utt_id"]
            npz_path = split_dir / f"{utt_id}.npz"
            wav, sr = sf.read(row["flac_path"], dtype="float32")
            af = extract_causal_audio_features(wav, int(sr))
            n_fr = af["features"].shape[0]
            ph_oh, ph_ids, events = aligner.align(wav, int(sr), row["text"], n_fr)
            for ev in events:
                if ev["class_name"] == "BILABIAL":
                    counts["bilabials"] += 1
                elif ev["class_name"] == "LABIODENTAL":
                    counts["labiodentals"] += 1
                elif ev["class_name"] in {"ALVEOLAR", "VELAR", "SIBILANT", "LIQUID", "VOWEL_OPEN", "VOWEL_SPREAD", "VOWEL_ROUND"}:
                    counts["non_closures"] += 1
            np.savez_compressed(
                npz_path,
                audio_feat=af["features"].astype(np.float16),
                audio_vad=af["vad"].astype(np.bool_),
                rms_db=af["rms_db"].astype(np.float16),
                phoneme_oh=ph_oh.astype(np.float16),
                phoneme_ids=ph_ids.astype(np.int8),
                duration_s=np.asarray(row["duration_s"], dtype=np.float32),
            )
            row["npz_path"] = str(npz_path)
            row["n_frames_50hz"] = int(n_fr)
            row["events"] = events
        return counts

    train_counts = _align_rows(train_rows, train_dir)
    eval_counts = _align_rows(eval_rows, eval_dir)

    # Also align held-out Voice B master.wav (strictly eval-only!)
    vb_summary: dict[str, Any] = {}
    if VOICE_B_MASTER_WAV.exists():
        vb_wav, vb_sr = sf.read(VOICE_B_MASTER_WAV, dtype="float32")
        vb_af = extract_causal_audio_features(vb_wav, int(vb_sr))
        vb_n = vb_af["features"].shape[0]
        vb_oh, vb_ids, vb_events = aligner.align(vb_wav, int(vb_sr), VOICE_B_MASTER_TEXT, vb_n)
        vb_npz = out_dir / "voice_b_master_aligned.npz"
        np.savez_compressed(
            vb_npz,
            audio_feat=vb_af["features"].astype(np.float16),
            audio_vad=vb_af["vad"].astype(np.bool_),
            rms_db=vb_af["rms_db"].astype(np.float16),
            phoneme_oh=vb_oh.astype(np.float16),
            phoneme_ids=vb_ids.astype(np.int8),
            duration_s=np.asarray(len(vb_wav) / float(vb_sr), dtype=np.float32),
        )
        vb_summary = {
            "wav_path": str(VOICE_B_MASTER_WAV),
            "aligned_npz": str(vb_npz),
            "duration_s": round(len(vb_wav) / float(vb_sr), 4),
            "n_frames_50hz": int(vb_n),
            "n_events": len(vb_events),
            "bilabial_events": [e for e in vb_events if e["class_name"] == "BILABIAL"],
            "contact_frames_30hz": list(VOICE_B_CONTACT_FRAMES_30HZ),
            "contact_times_s": [round((f + 0.5) / 30.0, 4) for f in VOICE_B_CONTACT_FRAMES_30HZ],
        }

    train_dur_min = sum(float(r["duration_s"]) for r in train_rows) / 60.0
    eval_dur_min = sum(float(r["duration_s"]) for r in eval_rows) / 60.0
    cache_bytes = dir_size_bytes(out_dir)

    summary = {
        "voice_prompt_wav": str(VOICE_B_PROMPT_WAV),
        "voice_direction": "warm_grounded (Voice B, original synthetic female, zero Nora reuse)",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "train_utterances": len(train_rows),
        "train_duration_min": round(train_dur_min, 3),
        "train_phoneme_counts": train_counts,
        "eval_utterances": len(eval_rows),
        "eval_duration_min": round(eval_dur_min, 3),
        "eval_phoneme_counts": eval_counts,
        "voice_b_master": vb_summary,
        "cache_size_mib": round(cache_bytes / (1024**2), 2),
        "free_disk_gib": round(ensure_disk_headroom(out_dir, min_free_gib=min_free_gib), 2),
        "train_rows": train_rows,
        "eval_rows": eval_rows,
    }
    manifest_path.write_text(json.dumps(summary, indent=2))
    print(
        f"[dots_corpus] Done: train={train_dur_min:.2f}min ({len(train_rows)} utts), "
        f"eval={eval_dur_min:.2f}min ({len(eval_rows)} utts, {eval_counts}), "
        f"cache={summary['cache_size_mib']} MiB",
        flush=True,
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("v3/.local/stage1c/dots_corpus"))
    p.add_argument(
        "--manifest",
        type=Path,
        default=Path("v3/artifacts/stage1c/dots_corpus_manifest.json"),
    )
    p.add_argument("--target-minutes", type=float, default=15.0)
    p.add_argument("--max-train", type=int, default=180)
    p.add_argument("--seed", type=int, default=20261230)
    args = p.parse_args()
    synthesize_dots_corpus(
        args.out_dir,
        args.manifest,
        target_train_minutes=args.target_minutes,
        max_train_sentences=args.max_train,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
