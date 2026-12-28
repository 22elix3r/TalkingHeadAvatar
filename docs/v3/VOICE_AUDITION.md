# V3 First Blind Voice Audition Pilot (`banana01`)

**Status:** Open for blind human review · **No voice selected** · Measured local pilot recorded **28 December 2026**

[V3 Plan (§1.3)](../../V3_ONE_AVATAR_PLAN.md#13-give-this-person-a-voice) · [Trial Protocol (§2)](TRIALS.md) · [R2 Speech README](../../v3/speech/README.md) · [Audition Runner](../../v3/speech/audition.py)

This document defines and records the first local blind listening pilot for the approved fictional adult woman still at `v3/.local/r1/banana01/master-720.png` (SHA-256 `f8439a5ad4d1db38f0e5a1363b2ee350152cf57dfda0202aba628ba3f8ced25c`). Voice selection remains open. Automated diagnostics below check technical hygiene only and never substitute for human listening preference or face+voice judgment.

> **Blinding note:** This document intentionally omits the mapping from blind codes (`voice_a`–`voice_d` and `pair_01`–`pair_20` X/Y sides) to voice directions and delivery modes so you can read it before listening. Open `v3/artifacts/voice_audition/pilot_v1/private/condition_key.json` **only after** recording all blind ratings.

---

## 1. Blind Listening Paths (Start Here)

Share and open **only** the `blind/` folder during rating:

- **Blind listening guide:** `v3/artifacts/voice_audition/pilot_v1/blind/README.md`
- **Blind listener rating form (Markdown):** `v3/artifacts/voice_audition/pilot_v1/blind/blind_listener_form.md`
- **Blind rating sheet (CSV):** `v3/artifacts/voice_audition/pilot_v1/blind/blind_ratings_template.csv`
- **Blind manifest (JSON, anonymized):** `v3/artifacts/voice_audition/pilot_v1/blind/blind_manifest.json`
- **Part 1 — Voice candidates (`voice_a`–`voice_d`, 20 WAVs, 48 kHz PCM_16):** `v3/artifacts/voice_audition/pilot_v1/blind/part1_voices/`
- **Part 2 — Matched side-by-side delivery pairs (`pair_01`–`pair_20`, 40 WAVs, 48 kHz PCM_16):** `v3/artifacts/voice_audition/pilot_v1/blind/part2_delivery_ab/`
- **Approved still for the face+voice pass:** `v3/.local/r1/banana01/master-720.png`

Keep these unblinded files closed until all blind ratings are saved:

- **Private condition key:** `v3/artifacts/voice_audition/pilot_v1/private/condition_key.json`
- **Technical diagnostics:** `v3/artifacts/voice_audition/pilot_v1/private/diagnostics.json`
- **Run provenance:** `v3/artifacts/voice_audition/pilot_v1/private/run_provenance.json`
- **Streaming trace & R0-validated events:** `v3/artifacts/voice_audition/pilot_v1/private/trace.jsonl`, `v3/artifacts/voice_audition/pilot_v1/private/events.jsonl`
- **Immutable synthetic reference prompts:** `v3/.local/voice_audition/references/`

### Recommended listening procedure (~10–15 minutes)

1. **Part 1, Pass 1 (sound-only):** Listen to `voice_a` through `voice_d` across all five matched lines (`01_quiet_aside.wav` through `05_restart.wav`) without looking at the still. Note naturalness, warmth, announcer cadence, breathing, pronunciation, and any defect timestamps (`mm:ss`).
2. **Part 1, Pass 2 (face+voice fit):** Open `v3/.local/r1/banana01/master-720.png` at normal video-call size and replay 2–3 lines per candidate. Score explicitly whether the voice feels like it belongs to the same individual.
3. **Part 2 (blind A/B delivery parity):** Listen to `pair_01` through `pair_20` (`sample_x.wav` vs `sample_y.wav`). Each pair uses the same voice and text through two synthesis paths in randomized order. Record `X`, `Y`, or `Tie` and note any audible differences (initial pause, phrasing, numbers, pauses, endings).

---

## 2. Verified Local Resources & Explicit Exclusions

No human voice cloning, legacy audio reuse, external uploads, paid services, global installs, or large downloads were performed.

| Resource | Role in pilot | License | Decision & candid rationale |
| --- | --- | --- | --- |
| `dots-studio/dots.tts-mf-2steps-stts` (`9e7be6817ceda3fd6474af4d089ca6227918ccec`) + pinned `dots.tts` (`4cf7d6b13f42066f97784e7d7cf2a9ed5f956997`) in `v3/.local/r2/` | **Used** (synthetic voice design + paired full-text + paired paced incremental streaming) | Apache-2.0 | SHA-256 verified weights, safe `latent_stats.pt` opcode audit + `weights_only=True`, pinned runtime tree digest verified. Supports native `instruction_tts` natural-language voice design with zero human prompt audio, full-text `tts`, and incremental `tts_interleave_pair`. |
| `openai-whisper` `base.en` (`/mnt/data/runtime-caches/whisper/base.en.pt`) | **Diagnostic only** (offline ASR) | MIT | Strictly offline local checkpoint used to compute automated WER, repeated-word, trailing-truncation, and critical-number diagnostics. |
| `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | Not locally cached | Apache-2.0 | Not present in local cache (~3.5 GB download disallowed for this bounded local pilot). Remains an optional future voice-design comparison if provisioned explicitly. |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` & `OpenMOSS-Team/MOSS-TTS-Realtime` | Not locally cached | Apache-2.0 | Not present in local cache; multi-provider sequential voice comparison remains an open R2 gate. |
| `ResembleAI/chatterbox` (local HF cache) | **Excluded** | MIT | Ships a single pre-baked `conds.pt` speaker pickle of unvetted voice provenance, lacks text-to-voice-design or incremental token streaming, and is outside the V3 shortlist. |
| `espeak-ng` / `flite` (system binaries) | **Excluded** | GPL-3.0 / BSD | Formant/concatenative synthesis does not represent a plausible human conversational voice. |

---

## 3. Experimental Design

### Synthetic adult female voice directions (zero human cloning)

Four original synthetic adult female reference clips (~8.3–9.8 s each, 48 kHz mono PCM_16) were generated unconditionally from natural-language voice descriptions via `dots.tts` `instruction_tts` (`prompt_audio_path=None`) using one shared conversational reference script disjoint from all evaluation lines:

> *"Honestly, I'd rather take the quieter trail by the lake than fight weekend traffic. If we leave around nine, we can grab coffee on the way and still have the whole afternoon free."*

All four references passed acoustic hygiene (zero clipping, zero non-finite samples, 0–5.9% offline Whisper WER where the single non-zero reference WER was Whisper mishearing non-rhotic British *"quieter"* as *"choir to"*). Extracted CAM++ 512-dim speaker embeddings (`xvector_extractor`) confirm four genuinely distinct synthetic voices (off-diagonal pairwise cosine similarities **`0.248` to `0.528`**):

| Synthetic direction (unblinded ID) | Design seed | Duration (ms) | Median F0 / IQR (Hz) | RMS / Peak | Whisper ref WER | Pairwise CAM++ sim to other 3 refs |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `warm_grounded` | 202 | 9,280 | 177.0 / 26.6 | −16.98 dBFS / 0.876 | 0.00% | `0.248`, `0.313`, `0.409` |
| `soft_reflective` | 203 | 9,440 | 208.9 / 36.4 | −24.29 dBFS / 0.415 | 0.00% | `0.299`, `0.409`, `0.528` |
| `clear_everyday` | 301 | 8,320 | 210.0 / 73.1 | −22.69 dBFS / 0.678 | 0.00% | `0.248`, `0.360`, `0.528` |
| `calm_british` | 303 | 9,760 | 212.0 / 107.4 | −21.98 dBFS / 0.702 | 5.88%* | `0.299`, `0.313`, `0.360` |

*\*Manual audio check confirmed `calm_british` clearly spoke "quieter trail" in non-rhotic British English.*

### Matched original evaluation lines

All four directions were synthesized on the exact same five original English lines using paired conditioning (`prompt_audio_path` + exact `REFERENCE_PROMPT_TEXT`, `speaker_scale=1.5`) across two delivery modes (`4 × 5 × 2 = 40` clips):

| Line ID | Category | Matched evaluation text | Paced incremental split stress |
| --- | --- | --- | --- |
| `L01_quiet_aside` | Quiet aside | *"Just between us, I don't think he actually read past the first page, though he kept nodding anyway."* | Contraction (`don't`), clause pauses (140 ms), mid-word split (`nod` + `ding`) |
| `L02_correction` | Correction | *"We could meet near the north entrance—actually, no, let's do the courtyard behind the library, it's much quieter there."* | Em-dash repair pivot (`entrance` + `—actually,`), mid-word split (`court` + `yard`) |
| `L03_numbers` | Numbers | *"The two tickets came to $18.75 total, and the doors open at 6:45 p.m. in room 204, not 240."* | Split currency (`$18` + `.75`), split time (`6:45` + `p.m.`), split digits (`room 20` + `4`) |
| `L04_extended_explanation` | Everyday extended explanation | *"The tricky part with making sourdough at home isn't the kneading at all, it's just waiting long enough in a cool kitchen. Most recipes say four hours, which sounds tidy on paper, except winter rooms run five or six degrees colder than a bakery. So I usually watch how the dough feels instead of the clock—once it looks lightly domed and springs back slowly when you press it, you're ready to shape it."* | ~19 s multi-sentence passage, 35 paced UTF-8 deltas, sentence/em-dash pauses |
| `L05_restart` | Restart | *"Got it—scratch Tuesday then. Let's keep Thursday afternoon open instead, and I'll send the shorter version in five minutes."* | Immediate cutoff recovery (`Got it` + `—scratch`), day contrast (`Tuesday` vs `Thursday`) |

### Delivery modes compared

1. **`fulltext_paired` (`template_name="tts"`):** Complete utterance text visible to the model before decoding audio patch 0, using paired reference audio + exact transcript.
2. **`paced_incremental_paired` (`template_name="tts_interleave_pair"`):** Real wall-clock paced UTF-8 fragments (`pace_scale=1.0`, ~40–60 ms inter-fragment cadence plus 110–160 ms clause/punctuation pauses) fed through `IncrementalTextFeeder` (prefix-stability verification + revisable suffix holdback) into `DotsIncrementalUtterance`, genuinely emitting 48 kHz PCM before later words of the sentence arrive.

---

## 4. Measured Technical Diagnostics (`pilot_v1`)

Environment: NVIDIA GeForce RTX 4070 Ti SUPER (16,376 MiB, driver `580.178.04`), Python `3.14.4`, PyTorch `2.10.0+cu128`, Transformers `5.2.0`, `bfloat16`, eager (`--optimize` off), `HF_HUB_OFFLINE=1`, serialized via `flock v3/.gpu.lock`, `trace_kind="measured_model"`. Blind pack hygiene verified (`60` clean RIFF/fmt/data 48 kHz PCM_16 WAVs, `0` metadata chunks, `0` leaked tokens). R0 `events.jsonl` validated cleanly.

### Overall comparison by delivery mode (20 matched clips per mode)

| Diagnostic metric | `fulltext_paired` (`tts`) | `paced_incremental_paired` (`tts_interleave_pair`) |
| --- | ---: | ---: |
| Clipped clips (`peak >= 0.999`) | **0 / 20** (`max peak 0.944`) | **0 / 20** (`max peak 0.994`) |
| Abrupt tail-cutoff flags | **0 / 20** | **0 / 20** |
| Offline Whisper repeated-word flags | **0 / 20** | **0 / 20** |
| Offline Whisper trailing-truncation flags | **0 / 20** | **0 / 20** |
| Offline Whisper mean WER (max WER) | **0.78%** (9.68%) | **1.14%** (5.26%) |
| Critical numbers/items all matched | **20 / 20** | **20 / 20** |
| Prefix stability violations | 0 | **0** |
| Clips emitting useful speech before final UTF-8 delta | 0 / 20 (non-streaming) | **20 / 20** (median **2,070 ms** before last delta) |
| Initial leading silence median (min–max) | **715.0 ms** (500–1,050 ms; 20/20 flagged `>=500 ms`) | **90.0 ms** (60–260 ms; **0 / 20** flagged) |
| Max internal pause across all clips | 720.0 ms | 800.0 ms |
| First useful speech arrival median (wall-clock) | 1,724.2 ms (wait for full synthesis) | **380.0 ms** (includes paced token wait + prefill) |
| 160 ms useful PCM arrival median (wall-clock) | 1,724.2 ms | **667.8 ms** (includes paced UTF-8 arrival cadence) |
| Total RTF median | 0.259 | 0.646 (includes real-time text pacing wait) |
| Max inter-chunk gap (streaming) | N/A | 433.4 ms (reflects paced clause hold + decode) |
| CAM++ speaker cosine to reference median (min) | **0.895** (0.868) | **0.888** (0.856) |
| Observed NVML process VRAM peak (`torch` max alloc) | **7,436 MiB** (6,093 MiB) | **7,436 MiB** (6,093 MiB) |

### Per-line timing and genuine incremental streaming proof (`paced_incremental_paired`, median over 4 voices)

| Line | Full-text dur (ms) | Incremental dur (ms) | Full-text elapsed (ms) | Incremental 1st useful (ms) | Incremental 160 ms useful (ms; from tok 1) | Useful speech emitted **before** last UTF-8 delta (ms) | Max chunk gap (ms) | Full-text vs incremental CAM++ sim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L01_quiet_aside` | 5,120 | 4,640 | 1,397 | 522 | 659 (361) | **1,580** | 226 | 0.891 |
| `L02_correction` | 6,240 | 5,760 | 1,649 | 378 | 805 (649) | **2,070** | 433 | 0.923 |
| `L03_numbers` | 8,480 | 7,760 | 2,179 | 375 | 516 (362) | **2,550** | 281 | 0.914 |
| `L04_extended_explanation` | 19,200 | 18,880 | 5,185 | 365 | 508 (358) | **8,460** | 262 | 0.938 |
| `L05_restart` | 6,720 | 6,240 | 1,677 | 583 | 722 (456) | **1,910** | 232 | 0.889 |

### Key technical observations for listeners and integrators

1. **Leading silence difference between full-text `tts` and streaming `tts_interleave_pair`:** On this STTS-trained checkpoint, `template_name="tts"` consistently produced `500–1,050 ms` (`median 715 ms`) of initial silence after prompt continuation, whereas `tts_interleave_pair` started crisply in `60–260 ms` (`median 90 ms`). Raw unedited audio is preserved in `blind/` without stripping silence.
2. **Subtle pronunciation details caught by spot listening:** Offline Whisper achieved `0.78%` (full-text) and `1.14%` (incremental) mean WER with `20/20` critical items matched in both modes (most diffs were homophones like *"kneading"*/*"needing"* or punctuation phrasing like *"Got it—scratch"*/*"Got it scratched"*). However, direct spot listening caught a mild slur of *"dollars"* (`"eighteen doss and seventy-five cents"`) on `calm_british__L03_numbers__fulltext_paired` that did not appear in the matched paced-incremental clip. Listen closely to numbers, em-dash restarts (`L02`, `L05`), and extended breathing (`L04`).
3. **Long-utterance VRAM spike:** While short R2 probe runs stayed at `~6,158 MiB` NVML process VRAM, combining a ~9.5 s paired reference prompt with the ~19 s extended explanation (`L04_extended_explanation`) raised peak NVML process VRAM to **`7,436 MiB`** (`6,093 MiB` PyTorch peak allocated), exceeding the `6,400 MiB` planned isolated TTS budget in `V3_ONE_AVATAR_PLAN.md §3.4` by `1,036 MiB`. Testing shorter ~5–6 s paired prompts, fixed-character KV snapshotting, and streaming-only vocoder decode is recommended before co-load qualification.
4. **Loudness spread across synthetic directions:** `soft_reflective` naturally renders quieter (`−24.3 dBFS` ref RMS) than `warm_grounded` (`−17.0 dBFS` ref RMS). Clips were left un-normalized so listeners hear true raw dynamics; adjust playback volume gently if needed, and note loudness ergonomics on the rating form.

---

## 5. Candid Gaps & What Remains Open

This pilot delivers a playable, verified first blind listening set, **not** a completed R2 voice lock:

- **Human listening is pending:** Zero human ratings have been recorded yet. No candidate voice is promoted or rejected automatically.
- **Single local TTS family tested:** Only pinned `dots-studio/dots.tts-mf-2steps-stts` was locally available without large downloads. Matched sequential comparison against `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (and `OpenMOSS-Team/MOSS-TTS-Realtime` if memory-viable) and optional `Qwen3-TTS-12Hz-1.7B-VoiceDesign` prompts remain open.
- **Pilot scale vs full `TRIALS.md` gate:** This pilot covers 4 directions × 5 lines × 2 delivery modes (40 unique clips). Full R2 voice qualification in `docs/v3/TRIALS.md §2` requires 30 lines, at least six 60 s passages, browser Opus transport parity (`complete-text` vs `paced streaming` vs `Opus`), and 12 independent listeners.
- **Still-only face+voice check:** Part 1 pairs audio against the approved still (`master-720.png`). Live speaking-face alignment waits for R3 motion driving on the selected voice.
- **Latency & co-load gates remain open:** Paced arrival latency reflects simulated LLM token timing (`pace_scale=1.0`) on an isolated GPU; actual CPU LLM token arrival traces and simultaneous R1 portrait rendering are owned by the co-load benchmark track.

---

## 6. Reproducible Commands

Run all commands from the repository root (`/home/elix3r/projects/TalkingHeadAvatar`):

### Offline CPU tests & lint (zero GPU, zero downloads)

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m pytest -v v3/tests/audition
ruff check v3/speech/audition.py v3/speech/audition_diagnostics.py v3/tests/audition
```

### Offline CPU fixture dry-run (`trace_kind="synthetic_fixture"`)

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.speech.audition \
  --backend fixture \
  --skip-asr \
  --pace-scale 0 \
  --run-id fixture_pilot \
  --references-dir v3/.local/voice_audition/fixture_refs \
  --output-dir v3/artifacts/voice_audition/fixture_pilot
```

### Full local GPU blind audition pilot (`trace_kind="measured_model"`)

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 flock v3/.gpu.lock \
  v3/.local/r2/.venv/bin/python -m v3.speech.audition \
  --backend dots \
  --run-id pilot_v1 \
  --references-dir v3/.local/voice_audition/references \
  --output-dir v3/artifacts/voice_audition/pilot_v1 \
  --precision bfloat16 \
  --base-seed 42 \
  --blind-seed 20261228 \
  --pace-scale 1.0 \
  --speaker-scale 1.5 \
  --asr-checkpoint /mnt/data/runtime-caches/whisper/base.en.pt \
  --asr-device cuda
```

Pass `--reuse-references` to keep existing immutable WAVs in `v3/.local/voice_audition/references/` when re-running evaluation lines or changing seeds.
