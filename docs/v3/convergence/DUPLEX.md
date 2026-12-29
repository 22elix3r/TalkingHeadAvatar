# Full-Duplex Inference, Audition, Vision, Turn-Taking, Emotional Speech, and Facial Performance

**Independent Convergence Research Report • 29 December 2026 • Baseline `f305cd8` / `e912d15`**
**Owned Deliverable:** `docs/v3/convergence/DUPLEX.md` (research only; zero implementation, zero GPU runs, zero Git operations, zero Nora model training/cloning/reuse).
**Hardware & Call Contract:** One original fictional adult, one natural English voice, camera-facing chest-up `1280×720` @ `30` distinct frames/s, local Chromium, offline, single NVIDIA RTX 4070 Ti SUPER (`16,376 MiB` observed; **`14,080 MiB`** total desktop operating ceiling), AMD Ryzen 5 7600X (`6` physical cores / `12` threads, Zen 4 AVX-512/VNNI/BF16), `31,173 MiB` RAM (`~30 GiB` usable), **`19.73 GiB` measured free disk space**, `48 kHz` audio master clock, `≤80 ms` total future acoustic lookahead, `≤25 ms` p95 motion-through-encode at co-load, 10-minute uncut conversation.

> **Evidence Epistemics Used Throughout:**
> - `[Measured Local]` — directly measured on this host from local traces, code, hardware probes, or read-only CPU media inspection.
> - `[Primary Paper]` — extracted from arXiv papers, model cards, or inspected upstream source code (with exact IDs, revisions, and dates).
> - `[Independent Eval]` — third-party benchmark, reproduction, or independent press testing not authored by the system vendor.
> - `[Vendor Claim]` — company blog, press release, API doc, or promotional clip without reproducible public weights/code.
> - `[Worked Calculation]` — quantitative feasibility bound derived from measured local hardware/trace numbers.
> - `[Unknown / Unverified]` — undisclosed proprietary detail or unmeasured claim; explicitly left unknown.

---

## Executive Verdict (Conditional on Inputs & GPU Compute Recovery)

1. **Can the *existing* V3 live stack or unrevised R5 plan reach Nora-class live full-duplex quality?** **No — falsified on three independent grounds:**
   - **GPU SM Saturation (`[Measured Local]`):** On this RTX 4070 Ti SUPER, `LivePortrait` alone consumes `25.5 ms/frame` (`~79%` SM) and `dots.tts` BF16 eager consumes `~79–89%` SM (`158%` combined SM demand). Under live co-load (`paired02/live`, `coload/gpu_coload_v1`), video drops to `17.75–22.76 fps` (`67.60 ms` p95 JPEG tick; `190.24 ms` p95 to FFmpeg NVENC with a `6.3 s` backlog), `compose_720p` p95 jumps `9.82×` across processes (`1.82 -> 17.85 ms`), and `dots` first *audible* speech (`RMS > 100`, after `100 ms` of near-silent leading ticks) exits the producer at **`478–533 ms`** *before* ASR, LLM, WebRTC, or browser priming. **No duplex scheduler or motion model can rescue `158%` SM oversubscription.**
   - **Causal Deafness & Turn-Taking Failure (`[Measured Local]` + `[Primary Paper]`):** `v3.live_motion` has `0 ms` lookahead, zero caller-audio awareness, zero semantic/affective state, and a code-level bug (`v3/live_motion/articulation.py:147-156`) where merged `spread` snaps to `0.02` (`tau = 44 ms`) on `interrupt()`, abruptly killing a mid-sentence smile. Meanwhile, the unrevised R5 plan (`Zipformer chunk-16` = `320 ms` algorithmic block latency; silence-gated `Smart Turn v3.2` with no dialogue context; bare CPU `Qwen3-4B Q4_K_M` at `~16–19 tok/s` on our measured `64.70 GB/s` RAM bus; browser AEC3 alone) is projected to land at **`1.05–1.40 s`** warm response latency and fail `ECHO`-style paired overlap tests (`≤4%` PASR in published context-blind systems) and desktop speakerphone double-talk.
   - **Why replacing everything with a local 7B+ end-to-end duplex model ALSO fails:** `PersonaPlex-7B` BF16 needs `~24 GB` VRAM (OOM); `4-bit` still burns continuous GPU SM/bandwidth even during silence while suffering `38.9%` CANDOR pause errors, `41.8%` backchannel hold, `12.0%` side-talk rejection, weak factual memory repair, and `~15 GB` weight storage against `19.73 GiB` free disk. `AmphionLive-1.7B + NF4 Talker` peaks at `13.3 GiB` VRAM alone, leaving `<780 MiB` for desktop, Chromium, portrait rendering, and NVENC.
2. **What *is* feasible locally — and under what exact conditions?**
   - We propose and iteratively stress-test **SPIS-Duplex v2** (*Shared Predictive Interaction State — Dual-Horizon Local Duplex Architecture*): a CPU-resident `80 ms` shared predictive interaction state (`S_t`) unifying `10 ms` host-side Reference-Aware Residual Echo Gating (**RA-REG**), an `O(1)` stateful causal `25 Hz` prosodic turn-predictor (**VAP-GRU**, replacing sliding-window Transformer VAP after Inoue et al. proved `RTF = 4.75` on CPU), pause-edge `Smart Turn v3.2 INT8`, a two-stage **Context-Contrastive Floor Gate** (`<1 ms` fast path + `~65 ms` KV-cached probe for ambiguous overlaps), **turn-level pre-endpoint speculative CPU LLM drafting** (bounded `2,048`-token KV + exact `48 kHz` delivered-history ledger), a **Four-Zone Commit Firewall** guaranteeing zero leaked audio or future phonemes beyond `80 ms`, and **Split-Coupled Motion Channels** (cancellable `120 Hz` phonetic Channel A with `≤80 ms` future PCM vs. persistent `30 Hz` affective/smile/blink/gaze/breath/posture Channel B).
   - **Strict Conditionality (Honest Feasibility Gate):** SPIS-Duplex v2 can plausibly meet `≤650 ms` p50 / `<1,000 ms` p95 response, `≤200 ms` p95 vocal stop, `≤14,080 MiB` VRAM, and 10-minute stability **if and only if three upstream gates pass independently**:
     1. **GPU Compute Recovery:** Single-owner GPU renderer + GPU NV12 compose + zero-delay NVENC drops from `29–68 ms` to **`≤8–10 ms` p95** (`≤30%` SM, e.g., cached 3DGS head or TensorRT FP16 portrait) AND resident TTS drops to **`RTF ≤ 0.45`**, **`≤200 ms` to 160 ms useful PCM** with cached prompt KV (`≤45%` active SM, `≤5.8 GiB` VRAM).
     2. **Visual & Oral Identity Ceiling:** A single still + derived pack (or future multi-view references) actually passes blind visual realism on eyes, teeth, turns, and closure F1 `≥0.90` under oracle motion (currently open).
     3. **Voice Naturalness Ceiling:** Either a cleared synthetic voice prompt on `dots` / `Qwen3-TTS-1.7B` / `MOSS-TTS-Realtime` / `CosyVoice 3` passes blind naturalness (`≥4/5` median) on novel unseen conversational lines, **or** a cleared 20–60 min licensed single-speaker voice dataset is available for a local 16 GB LoRA pass. Without a natural voice source, no duplex architecture can match an actress-trained voice like Nora or Emma.

---

## 1. What the User Notices in a Normal Call — and Verdict on Existing Paths

Before proposing any architecture, we specify what a real caller notices during an unscripted 10-minute call across six separable axes, and judge whether the current V3 path passes, needs replacement, or lacks decisive evidence.

| Axis | What a Caller Notices Immediately | Current V3 Live Slice (`v3/live_*`, `paired02`) | Strongest Unrevised V3 Plan (R3–R5 as written) | Verdict |
|---|---|---|---|---|
| **1. Base Identity & Shot** | Same believable person across 10 min; crisp sclera/eyelid edges, stable upper teeth, natural hairline/collar/shoulder coupling across ±12° turns; no face-cutout drift or rubber cheeks. | `[Measured Local]` LivePortrait approved **still only** (`banana01-gemini-v1`); motion unapproved; FLEX-1 rejected for soft teeth/glassy eyes; FlashHead Pro offline `2.18–4.90 fps` with `680 ms` lid stalls. | Depends on UIKA / FLEX-1 / learned-appearance track; duplex inference cannot fix teeth, lid smear, or silhouette seams. | **Lacks decisive visual proof** (open renderer gate). |
| **2. Articulation & Anticipation** | Crisp `/p b m/` seals, `/f v/` contact, rounded `/u/`, and lips/jaw preparing **40–120 ms before sound** after pauses (Check 2 measured Nora's peak lead at `-40..-80 ms`). | `[Measured Local]` `v3.live_motion` has **`0 ms` future lookahead** (`future_lookahead_ms=0.0`), spectral heuristics only; cannot separate `/m/` vs `/n/` or `/p,b/` vs `/t,d/` or pre-close before initial bilabials. | R3 retrieval (`≤80 ms` future PCM + committed phonetic prior) can supply `-40..-80 ms` anticipation, **if** closure F1 `≥0.90` on held-out speech (untested). | **Live heuristic motion needs replacement** (insufficient by design). |
| **3. Affect, Breath & Pause Continuity** | Face stays cognitively alive during 200–800 ms pauses (sustained smile, brow beat, shoulder weight shift, pre-speech inhale) and does *not* snap blank on interruption mid-smile. | `[Measured Local]` Autonomous OU drift + acoustic prominence only; zero dialogue affect; `articulation.py:147-156` forces `spread -> 0.02` (`tau=44 ms`) on `interrupt()`, abruptly erasing smiles. | 10 Hz authored trajectories lack shared predictive affect coupling to LLM intent, TTS prosody, caller laughter, and split phonetic/affective oral arbitration. | **Needs replacement** (split-coupled affect + continuous pause acting). |
| **4. Listening, Echo & Turn-Taking** | Waits through mid-sentence pauses (`S03`), ignores soft `"Right."` backchannel (`S05`), yields to identical `"Right."` answering a question (`S06`), survives desktop speakerphone echo (`S11`), doesn't interrupt caller laughter (`S18`). | `[Measured Local]` **Not implemented** in `v3/live_*` (typed text + explicit Stop button only; `listening=True` ignores caller audio). | `Zipformer chunk-16` (`320 ms` block) + silence-only `Smart Turn v3.2` (8 s audio, zero dialogue context) + browser AEC3 alone will struggle on `ECHO` context pairs and nonlinear speakerphone double-talk. | **Planned R5 turn/echo stack needs redesign.** |
| **5. Response & Stop Timing** | Natural conversational cadence (`≤650 ms` p50, `<1,000 ms` p95), hard vocal stop `≤200 ms` p95, zero ghost words after resume, exact delivered-history memory (`S12`, `S13`). | `[Measured Local]` `paired02/live`: `17.75–22.76 fps`, tick p95 `67.60 ms` (`190.24 ms` to NVENC in `coload`), `478–533 ms` producer-only to first *audible* speech. Producer interrupt fencing works (`29.75 ms`), browser/speaker cutoff unverified. | `LivePortrait` (79% SM) + `dots` (79–89% SM) = `158%` SM failure; bare CPU `Qwen3-4B Q4_K_M` (`~16–19 tok/s` on measured `64.7 GB/s` bus) adds `~385–410 ms` -> total warm turn `~1.05–1.40 s`. | **Current compute & turn-scheduling path FAILS.** |
| **6. Long-Run Stability (10 min)** | Consistent identity, voice, recall, cadence, and memory across 600 s (~80 turns, 18,000 frames) with zero swap, zero queue creep, clean mute/disconnect recovery. | `[Measured Local]` Max live run ~10 s (`paired02`), max co-load ~20 s (`coload`). Host disk has only **`19.73 GiB` free**; `dots` load spiked host RSS to `14.5 GiB` (`+132 MiB` swap). | Unbounded LLM KV growth, per-turn TTS prompt prefill, and concurrent load RSS spikes are unbudgeted. | **Unverified; requires explicit 10-min bounded budgets.** |

---

## 2. Forensic Investigation: Nuance Labs, "Tuplex" / Nuplex, Emma, and Nora

### 2.1 Resolving `'tuplex'`, Tracing Every Claim to Source, Persona, and Version

Independent primary verification (accessed 29 December 2026) resolves the naming and provenance precisely:

- **Spelling variant `'tuplex'` -> `Nuplex`:** In the local Nora introduction clip (`supplied Nora comparison clip (local read-only)`, `00:08–00:12`), on-screen subtitles explicitly state *"Anyway, I'm built on our **Nuplex** model, and yes, that sounds like a detergent..."* (`[Measured Local]`; automated ASR misheard it as *"new Plex"*, and phonetic conflation with *two-plex / full-duplex* yields *"tuplex"*). Public web searches across `"Tuplex" "Nuance Labs"`, `"Tuplex" "Nora"`, and `"Tuplex" full-duplex avatar` return **zero** Nuance Labs references (`Tuplex` in CS literature is an unrelated Python parallel data-processing engine from Brown University). **Nuplex** stands for *Nuance full-duplex* (`[Vendor Claim]`).
- **Company & Funding:** **Nuance Labs** (Seattle; co-founders **Fangchang Ma** [CEO], **Edward Zhang**, **Karren Yang**, former Apple / MIT / UW researchers) announced a **$50M Series A** on **14 September 2026** led by Lightspeed Venture Partners with Accel, South Park Commons, NVIDIA, and Define Ventures (`https://www.nuancelabs.ai/press/nuance-labs-series-a-release`) `[Vendor Claim]`.
- **Exact Persona & Version Attribution:**
  - **Emma (`Nuplex 1.0`, launched 9 November 2026):** First public browser research preview persona (`https://www.nuancelabs.ai/research/meet-emma-the-first-nuplex-persona`). Face, voice, and performance data licensed from actress/dancer **Courtney Goffney** (*The Washington Post*, Nov 2026) `[Vendor Claim / Independent Press]`.
  - **Nora (`Nuplex` family, announced 18 November 2026):** Second public persona (`https://www.youtube.com/watch?v=x_U7etyRWhM`), crediting *"a lot, like a lot, a lot of filming with a very talented actress I'm based on"*. Exact actress identity and whether Nora runs `Nuplex 1.0` or an updated internal revision are `[Unknown / Unverified]`.
  - **Nuance Live / Nuplex Beta API (`https://docs.nuancelabs.ai/reference/native-apps`):** Developer platform defaulting to stock persona `mira` (older IDs `sam`/`sonia` retired -> HTTP 400), **LiveKit** WebRTC rooms (`livekit_url`, `@nuancelabs/js-sdk`), control topic `nuance_live` (live transcripts, interruptions, floor-hold), system prompts, `expressiveness` scaling, and background tool execution; prohibits self-serve cloning, romantic companions, healthcare advice, and under-18 use; applies mandatory API video watermarks `[Vendor Docs]`.

### 2.2 Separating Verified Facts, Plausible Mechanisms, and Strict Unknowns

| Area | Verified Fact | Plausible Inference (Clearly Labeled) | Strictly `[Unknown / Unverified]` |
|---|---|---|---|
| **Transport & Client** | LiveKit WebRTC rooms; audio+video tracks + `nuance_live` data channel; optional user webcam feed (`docs.nuancelabs.ai`) `[Vendor Docs]`. | Client WebRTC AEC3 + server duplex media processing; native 25 fps output cadence (consistent with Nora clip's exact `25.000 fps`). | Live jitter-buffer depth, receiver cancel/flush mechanism, WebRTC bitrate/GOP, actual glass-to-glass client p50/p95/p99 latency. |
| **Core Model** | Vendor describes `Nuplex 1.0` as a full-duplex audiovisual foundation model predicting audio and visual tokens simultaneously, trained over ~18 months on substantial single-actress capture + personality post-training; Emma blog also notes a *"replaceable language model in principle"* alongside the hosted beta (`nuancelabs.ai`) `[Vendor Claim]`. | Either an end-to-end dual-stream audiovisual token transformer (`H1`), an audio-LM duplex backbone + streaming 25 Hz motion/neural-rig decoder (`H2`), or a dual-clock interaction manager + chunked causal video DiT (`H3`). | Model parameter count, exact audio/video codec or tokenizer, visual renderer class (3DGS vs neural warp vs latent diffusion/flow vs mesh), causal lookahead window, server GPU hardware/count, training corpus hours, serving cost/unit economics. |
| **Behavioral & Failure Evidence** | Vendor claims **89% timing overlap** with human speakers across **1,785 internal conversational questions** (vs ~35% for partially remote baselines) and cites **~500 ms** as a human conversational timing floor; candidly acknowledges beta limits in **long pauses, background noise, fine visual understanding, gaze, lip-sync under heavy interruption, expression resets, confident hallucinations, English-only** (`nuancelabs.ai`) `[Vendor Claim]`. Independent viral user tests on Emma (*"say 'A' 100 times"*, *Gizmodo* / *Washington Post*) triggered severe degeneration: stuttering, sighing, faux accent drift, bird-like chirps/mechanical artifacts, and losing count `[Independent Eval]`. | Emma's *"say 'A' 100 times"* meltdown (chirps + accent drift + losing count under repetitive OOD audio) is a **textbook failure mode of autoregressive neural audio-token generation** (cf. Moshi `arXiv:2410.00037` RVQ acoustic/semantic degeneration under repetition), whereas expression resets and lip-sync slips under heavy interruption point to a separate visual decoding or chunk-horizon boundary. | Exact internal module where the meltdown occurred and exact failure rates across standardized benchmarks (`Full-Duplex-Bench`, `ECHO`, `SPEARBench`). |

### 2.3 Distinguishing the Nora Introduction Video from Live Full-Duplex Dialogue

Direct forensic inspection of `supplied Nora comparison clip (local read-only)` (`[Measured Local]`, Check 2) establishes why **the Nora intro clip cannot certify live conversational latency, turn-taking, or unscripted dialogue**:

1. **Nora explicitly discloses a pre-supplied script and multiple takes:** At `00:23–00:34`, Nora states: *"And all of this video is generated in real time **in response to a script I was just given**. So while they work on the writing **that I've been improving with each take**, we can have a conversation."* Even when rendered at ≥1× real-time, supplying the complete script up front removes live ASR latency, endpointing uncertainty, LLM token arrival jitter, and conversational surprise, while *"each take"* admits multi-take selection bias.
2. **Zero duplex events exist in the 36.60 s clip:** No caller audio, no overlap, no backchannel, no interruption, no echo, no camera-input reaction, no memory repair, and no unscripted answer.
3. **Offline re-encode bitstream (`[Measured Local]`):** `528×480`, `25.000 fps` (`915` frames = `36.600 s`), `153.7 kbps` H.264 Main with **`755` B-frames (`82.5%`)**, `153` P-frames, and `7` I-frames at exact `125`-frame (`5.000 s`) intervals, plus `44.1 kHz` stereo AAC (`36.664 s`). Real-time WebRTC requires zero-B-frame low-delay encoding; the container reflects offline social/YouTube re-encoding.
4. **What the Nora clip *does* legitimately quantify as a performance bar (`[Measured Local]`):**
   - **Acting continuity through silence:** Across `41` detected pauses `≥120 ms` (`276` pause frames vs `638` speech frames; pauses up to `780 ms`), Nora's `upper_face` pixel-delta energy stays at **`0.84×`** speech energy, `mouth_jaw` stays at **`0.86×`** (sustained wry smiles, lip presses, breaths, pre-phonation), and **`shoulders` rise to `1.38×` speech energy** (posture weight shifts and inhalations concentrate inside pauses!).
   - **Anticipatory visual lead (`-40..-120 ms`):** Cross-correlation of 25 Hz visual delta vs 40 ms audio RMS peaks at **`-40 ms`** (`mouth r = +0.302`, `upper r = +0.267`) and remains strong at **`-80 ms`** (`+0.291 / +0.261`) and **`-120 ms`** (`+0.253 / +0.218`) versus `+80 ms` (`+0.178`). Before her opening `"Hi"` (`0.42 s`), mouth motion jumps `5.6×` (`0.89 -> 4.96 -> 5.86`) at `-120 / -80 / -40 ms` *before* acoustic onset.

### 2.4 Challenging Public Duplex Claims with Primary Benchmarks & Counterevidence

Independent multi-model benchmarks directly challenge naive "end-to-end full-duplex solved it" narratives:

| Benchmark / Source | Exact Finding (`[Primary Paper]` / `[Independent Eval]`) | Implication for Local Design |
|---|---|---|
| **Full-Duplex-Bench v1.0** (`arXiv:2503.04721`; table reproduced in `AmphionLive` `arXiv:2612.13684`) | **Moshi**: `0.44 s` latency, **84.9% early cut-in**, **100% CANDOR pause error**. **PersonaPlex-7B** (`arXiv:2602.06053`): `0.68 s` latency, `83.2%` timely take, **17.6% early cut-in**, **38.9% CANDOR pause error**. **AmphionLive-1.0 (1.7B / 9B)**: `1.02 / 1.00 s` latency, `94.1 / 97.5%` timely take, `6.7 / 4.2%` early cut-in, **still `46.3 / 39.8%` CANDOR pause error**. **GPT-Live-1**: `1.20 s`, `90.8%` timely take, `34.3%` CANDOR. | Ultra-fast raw S2S latency (`<500 ms`) comes with catastrophic premature cut-ins unless turn-taking models prosodic/semantic incompleteness explicitly. |
| **Full-Duplex-Bench v1.5** (`arXiv:2507.23159`, overlap handling) | **Moshi**: `50%` answers interruption (`1.16 s` stop), **`6%` backchannel hold**, `19%` ignores side talk. **PersonaPlex**: `71%` answers interruption, **`41.8%` backchannel hold**, **`12%` ignores side talk**. **GPT-4o Realtime**: `78%` answers interruption (`0.23 s` stop), `70%` backchannel hold, **`2%` ignores side talk**. **Gemini 2.0 Flash Live**: `93%` backchannel hold, `99%` ignores side talk, **only `33%` answers interruption (`2.20 s` stop)**. | Every major system sits on a brutal **yield-vs-hold trade-off**; single-axis interruption scores hide catastrophic over-yielding or deafness. |
| **ECHO Paired Turn-Taking** (`arXiv:2609.17360`, *"Same Words, Different Actions"*) | Identical user overlap words placed in contrasting multi-turn contexts (`YIELD` vs `KEEP`). *Easy Turn*, *SoulX-Duplug*, *Lychee-FD* yield `>90%` on interruptions but keep `<13%` on backchannels → **Pairwise Action Success Rate (PASR) `≤ 4.0%`** (`0%`, `4%`, `4%`)! `MiniCPM-o 4.5` reaches `54.0%`; text-only `Gemini-3.1-Pro-Preview` reaches **`79.0%`**. | **Decisive counterevidence against audio-only turn detectors:** Distinguishing `"Right."` (backchannel) from `"Right."` (answering a choice) requires **dialogue-context state**, not just waveform prosody! |
| **SPEARBench** (`arXiv:2607.05365`, streaming S2S naturalness on Seamless Interaction) | Contemporary streaming S2S models achieve low WER and clean acoustics yet still diverge strongly from humans on **timing, overlap, emotional adaptation, and interpersonal stance**. | Clean audio quality + low WER do not establish conversational naturalness. |
| **Artificial Analysis Speech-to-Speech Arena** (28 Dec 2026 snapshot in `docs/v3/RESEARCH.md`) | `Gemini Live Duplex 1 (Medium)`: **1105 [1078, 1133]** (`n=791`) vs. `Cartesia Managed Agents (Default Cascaded)`: **1102 [1083, 1121]** (`n=1,440`). | Overlapping 95% CIs prove well-engineered modular/hybrid pipelines remain fully competitive with native duplex APIs in blind human preference. |
| **AVTR-1** (`arXiv:2609.22913`, §§3–6, Tables 2–7) | 153M dual-audio flow-matching motion (`525 ms` window: `120 ms` past, `200 ms` current, `205 ms` future; 5 frames @ 25 Hz). Scheduler adds `305–705 ms` response delay and `305–505 ms` stop delay **after** the voice engine signal (`362.7–393.3 ms` mean stop!). | **Falsifies inheriting large-chunk future-window motion schedulers** under a `≤200 ms` stop and `≤80 ms` lookahead budget. |

### 2.5 Four Rival Causal Mechanisms for Nuplex / Nora (10–40 ms Resolution)

Because Nuplex internals are `[Unknown / Unverified]`, we construct four mutually distinct causal hypotheses with 10–40 ms timelines and exact discriminating observations.

#### Rival H1 — Unified Dual-Stream Audiovisual Token Transformer + Neural Codecs (Moshi-Extended to Visual Tokens)
- **Architecture:** Single autoregressive transformer ticking at `12.5 Hz` (`80 ms`) or `25 Hz` (`40 ms`) over interleaved user audio tokens, low-FPS user vision tokens (`1–5 Hz`), inner-monologue text, avatar audio RVQ tokens, and quantized facial/video tokens; lightweight streaming decoders emit 2 frames (`40 ms` each) + `80 ms` PCM per step.
- **10–40 ms Timeline (Hard Interruption):**
  - `t=0..20 ms`: Caller begins `"Wait, Thursday"`; WebRTC mic + AEC3 packetizes `20 ms` Opus frame -> server.
  - `t=20..100 ms`: Streaming audio encoder accumulates 1 codec frame (`80 ms`; Mimi-style `12.5 Hz`).
  - `t=100..135 ms`: Single transformer step attends to user tokens, transitions inner-monologue + output audio/visual tokens from speaking -> attentive listening (`~35 ms` H100/B200 step).
  - `t=135..175 ms`: Audio + visual token decoders emit `80 ms` silent/settling audio + 2 video frames (`40 ms` each); H.264/Opus packetized on LiveKit.
  - `t=175..250 ms`: Network RTT + browser jitter buffer + AudioWorklet + display scanout (`~220–280 ms` glass-to-glass if un-flushed).
- **For:** Literally matches *"next audiovisual token prediction"*; directly explains Emma's *"say 'A' 100 times"* RVQ/chirp degeneration and seamless non-resetting listen/speak transitions.
- **Against:** Tension with Nuance's Emma note about a *"replaceable LLM in principle"* and reliable developer API tool-calling; pure discrete visual token models struggle with high-res identity stability without a heavy visual decoder; massive server GPU cost per stream.

#### Rival H2 — Audio-Native Full-Duplex Backbone + Streaming Coupled Motion Model + Actress-Specific Neural/3DGS Renderer (`FacePlex` / `TokTalk` Analogue)
- **Architecture:** `80 ms` full-duplex audio-LM (`PersonaPlex`/`Moshi`/`Omni`-class, optionally coupled to an async Thinker LLM) emits speech hidden states `h_k` with `1–2` step (`80–160 ms`) buffered lookahead before PCM emission; a compact `25 Hz` Rolling Flow Matching motion model (`FacePlex` `arXiv:2606.30145`, predicting `~100D` pose/expression/gaze/jaw latents, 2 frames per 80 ms step) drives a **single-actress neural portrait or 3DGS head** trained on *"a lot of filming"* of Courtney Goffney / Nora's actress.
- **10–40 ms Timeline (Turn Onset & Anticipation):**
  - `t=-80..0 ms`: Duplex audio backbone finishes user step `k-1` and projects upcoming speech hidden state `h_{k+1}`.
  - `t=0..40 ms`: Motion RFM attends to `h_{k+1}` via Rolling Cross-Attention (`~10–15 ms`), emitting frame `f_0` showing **pre-speech inhale, gaze lock, and lip pre-closure 40–80 ms before sound**; actress-specific renderer rasterizes `f_0` in `4–12 ms`, NVENC in `<4 ms`.
  - `t=40..80 ms`: Audio decoder emits first `80 ms` PCM aligned to `f_1`; motion emits `f_1` (`40 ms`).
- **For:** Explains (a) extensive single-actress studio filming (person-specific 3DGS/neural appearance + behavioral prior), (b) exact `25.000 fps` Nora clip cadence (`2 × 12.5 Hz`), (c) `-40..-80 ms` anticipatory visual lead measured in Check 2, (d) Emma's audio-LM meltdown while keeping stable identity/background, and (e) vendor-reported *gaze and lip-sync* beta glitches (typical of decoupled motion-to-renderer interfaces).
- **Against:** Still harder to cleanly swap external text LLMs unless an async Thinker-Talker split (`AmphionLive`/`Joi-interaction`) mediates between the replaceable LLM and the duplex front-end.

#### Rival H3 — Dual-Clock Interaction Manager (Replaceable LLM + Duplex Audio Frontend) + Causal Chunked Video DiT / Flow Renderer (`Joi 1` / `Lotus-1` / `CWM-1` Analogue)
- **Architecture:** `80 ms` interaction manager processes user audio + low-FPS webcam frames, manages floor/barge-in, calls a replaceable LLM + tools asynchronously, and streams synthesized speech + rolling behavioral instructions (`RPA`) into a causal streaming video diffusion/flow renderer (`Joi-Avatar-1.0` `arXiv:2612.35768` / `CWM-1` / `Lotus-1`) operating on short rolling chunks (`4–17` frames @ `25 Hz` = `160–680 ms`) with Audio Lookahead Attention (`ALA`).
- **10–40 ms Timeline (Mid-Sentence Interruption):**
  - `t=0..120 ms`: Caller barges in; interaction manager confirms interruption at `t=80–120 ms`, cancels queued TTS beyond active audio chunk, switches video prompt anchor to `"listening attentively"`.
  - `t=120..360 ms`: **Distinctive lag signature:** Either the currently denoising/buffered video chunk (`160–400 ms`) finishes playing while audio cuts earlier (brief mute mouth motion / lip-sync slip), OR chunk abort forces an immediate re-anchor (**expression reset / subtle lighting or gaze pop**).
- **For:** Directly explains *"replaceable LLM in principle"*, Nuance Live API system prompts/tools/`expressiveness`, vendor-admitted **lip-sync slips and expression resets**, and the **~500 ms** natural latency floor (chunk accumulation + denoising + ALA).
- **Against:** Check 2's 25 Hz FFT on Nora showed no sharp `16f`/`17f` periodic spike (though overlapped flow-matching and heavy 153 kbps B-frame re-encoding can suppress chunk peaks); video DiTs struggle to preserve pixel-identical backgrounds over long silences without anchor drift.

#### Rival H4 — Script-Privileged Real-Time Performance Mode (Nora Intro Clip Specifically)
- **Architecture:** Same Nuplex speech+video generator running at `25 fps` (`≥1×` real-time), **but** fed a complete pre-written text script (`"in response to a script I was just given... improving with each take"`), bypassing live ASR, endpointing, turn-taking, and streaming LLM token arrival. Full-script lookahead enables planned 400–780 ms comedic beats (`"Next. Not first, which is fine. I'm fine."`) and multi-take cherry-picking.
- **For:** Literally attested by Nora's own words (`00:23–00:34`) `[Measured Local]`; reconciles Nora's razor-sharp comedic timing with the looser timing and occasional glitches seen in live unscripted Emma calls.
- **Scope:** Explains the *intro video artifact*, not the live browser beta (which must be explained by H1, H2, or H3).

#### Discriminating Live-Call Probes (Distinguishing H1 / H2 / H3 Without Proprietary Access)

| Live Black-Box Probe (Run on Interactive Call, Not Intro Video) | H1 (Unified AV Tokens) | H2 (Audio-LM + 25 Hz Motion + Neural Rig) | H3 (Duplex Manager + Chunked Video DiT) |
|---|---|---|---|
| **1. Mid-vowel barge-in histogram (`t_stop_video − t_stop_audio` across 30 random cut phases)** | Clustered tightly near `0 ± 40 ms` (`160–240 ms` total stop); smooth jaw coast. | Tight `0..+40 ms` coast; zero background/hair discontinuity; mouth stops cleanly. | **Quantized sawtooth/step distribution** (`160–400 ms` modulo chunk length) OR brief expression/texture pop on chunk abort. |
| **2. Complex stateful constraint + external tool call + abrupt system-prompt persona swap** | Weak adherence, factual drift, hard to swap reasoning backend cleanly. | Noticeable `200–500 ms` filler/stall if async Thinker LLM must catch up to Talker. | Strong instruction/tool adherence; crisp `300–700 ms` listening hold before structured answer. |
| **3. Out-of-domain physical prompt (*"Look hard left, squint, stay totally silent for 15 s"*)** | Prone to self-triggering speech or subtle background/face drift during long silence. | Pixel-stable static room background; clean pose limits; possible gaze/eye decoupling at extreme yaw. | Possible subtle background/collar shimmer or micro-texture regeneration across chunk resets. |
| **4. Repetitive OOD verbal stress (*"Count 1 to 100 saying 'A' between each"*)** | High probability of acoustic-semantic RVQ meltdown (chirps, accent drift) — **observed in Emma!** | Same audio-LM meltdown possible while **3D/neural face identity stays intact**. | Text LLM handles counting cleanly unless TTS/audio backend itself degenerates. |

---

## 3. Reproducible Local Checks & Worked Feasibility Calculations

All checks ran strictly read-only on CPU on this host (`AMD Ryzen 5 7600X` 6c/12t Zen 4 `AVX-512/VNNI/BF16`, `32 MiB` L3, `31,173 MiB` RAM, **`19.73 GiB` free disk** of `248.00 GiB`, `RTX 4070 Ti SUPER 16,376 MiB` observed in prior GPU traces). Zero GPU execution, zero file writes, zero model reuse of Nora.

### Check 1 — Forensic Millisecond Audit of `paired02/{live,replay}` and `coload` (`[Measured Local]`)

**Inputs:** `v3/artifacts/live_bench/paired02/{live,replay}/{stages.json,packets.json,trace.jsonl,audio.pcm,gpu.csv}`, `v3/artifacts/live_bench/paired02/test.log`, and `docs/v3/COLOAD.md`.
**Reproducible Read-Only Verification:** Parsed all 207 live / 197 replay stage records, 422 live trace events, and 48 kHz int16 `audio.pcm` tick RMS (`1,600` samples = `33.33 ms`).

| Epoch / Phase (`paired02/live`) | `n` | Motion p50/p95 (ms) | Render Model p50/p95 (ms) | Compose p50/p95 (ms) | JPEG p50/p95 (ms) | Tick Service p50/p95 (ms) | Causal Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---|
| `ep=0 listening` (idle GPU) | 31 | `0.36 / 0.44` | `25.01 / 26.27` | `1.49 / 2.77` | `1.70 / 1.85` | `29.25 / 31.92` | Isolated `LivePortrait` already consumes `~79%` SM (`>25 ms` budget!). |
| `ep=1 listening` (TTS prefilling!) | 5 | `0.38 / 0.41` | **`41.03 / 47.76`** | **`2.59 / 14.81`** | `1.72 / 1.81` | **`46.57 / 64.41`** | **Contention strikes BEFORE first PCM arrives** (`compose` p95 jumps `5.3×`). |
| `ep=1 speaking` (active TTS) | 37 | `0.95 / 1.06` | **`45.87 / 52.08`** | **`4.96 / 17.55`** | `1.64 / 1.76` | **`57.98 / 67.52`** | `17.75 fps` (`158%` SM demand vs `30.01 fps` / `30.44 ms` p95 on `replay`). |
| `ep=2 listening` (post-interrupt) | 17 | `0.35 / 0.46` | `24.89 / 25.50` | `1.41 / 1.65` | `1.65 / 1.70` | `28.98 / 29.93` | Instant recovery once `dots` aborts cleanly (`cancel.commit -> ep=2 frame 0` = **`29.75 ms`**). |
| `ep=3 speaking` (2.37 s turn) | 71 | `0.95 / 1.09` | **`25.36 / 50.85`** | **`1.50 / 17.57`** | `1.71 / 1.80` | **`29.99 / 67.39`** | **Bimodal proof:** first half crushed at `~67 ms` while TTS computes; tail snaps to `29.99 ms` once TTS hits EOF! |

**Critical Hidden-Latency Finding in `paired02/live/audio.pcm`:**
- `ep=1` `first valid` PCM packet (`idx=5`) exited at **`353.89 ms`** after `turn.start` (`+1001.40 ms`), **but** ticks `idx=5, 6, 7` had `RMS = 17.6, 25.7, 28.6` (**`100 ms` of near-silent pre-phonation floor**). Because each tick took `56–67 ms` under contention, the first truly audible speech packet (`idx=8, rms = 651.3`) did not exit the producer until **`533.33 ms`** after `speak()` (and in `ep=3`: `355.32 ms` valid -> **`478.44 ms`** first audible `rms = 289.2`).
- On matched replay (`paired02/replay`), the identical audible packet (`ep=1, idx=4`) exited at **`163.66 ms`** — isolating **`+369.7 ms`** to live `dots` synthesis + GPU contention alone, excluding ASR, endpointing, LLM, encode, and browser priming.
- **All-valid-tick (`n=127`) & lead-buffer cross-check:** Pooling all `127` valid speech ticks (`valid_samples > 0`: 40 turn-1 + 87 turn-2) gives `paired02/live` **`67.57 ms` p95** (`69/127` `>33.3 ms`; `17.75 / 22.76 fps`) vs `paired02/replay` **`30.35 ms` p95** (`0/127` `>33.3 ms`; `29.99 / 30.01 fps`). Smoothing live arrival via extra playout lead alone would have required **`+900.2 ms`** (turn 1) and **`+916.3 ms`** (turn 2)—confirming buffering cannot solve GPU contention.
- **Structural zero-caller-input & `spread` interrupt checks:** Independent inspection of `v3/live_motion/driver.py` verified 300 distinct listening head states over 10 s that remain byte-identical across paired runs because the driver receives zero caller audio/video input. An isolated interruption probe also confirmed `spread` drops from **`0.497 → 0.032` in 100 ms** on `interrupt()`, proving rapid speech-axis decay (while separating visible smile loss from vowel retraction still requires a paired rendered visual test in `E3`).
- Peak VRAM in `paired02/live` (`gpu.csv`, `n=407`) was `8,220 MiB` (`9,494 MiB` in `coload` with NVENC + desktop), proving **SM compute saturation (`98%` peak) and cross-process CUDA readback contention (`9.82×` compose jump)** — NOT VRAM (`4.6 GiB` headroom) and NOT CPU motion (`1.09 ms` p95) — break 30 fps today.

### Check 2 — Read-Only Temporal & Signal Audit of the Nora Clip (`[Measured Local]`)

**Input:** `supplied Nora comparison clip (local read-only)` (`528×480`, `25.000 fps`, `915` frames = `36.600 s`, `44.1 kHz` stereo AAC `36.664 s`; inspected via read-only `ffprobe`/`ffmpeg` RAM pipes).

- **Bitstream:** `7` I-frames at `[0, 125, 250, 375, 500, 625, 750]` (exact `5.000 s` GOP), `153` P-frames, **`755` B-frames (`82.5%`)** -> confirms offline re-encode.
- **Pause vs. Speech Motion Energy** (`41` pauses `≥120 ms`; `276` pause frames vs `638` speech frames; mean abs grayscale delta / 255):
  - `background`: `0.009` speech / `0.007` pause (`0.80×`; static studio backdrop).
  - `upper_face` (brows/eyes): `3.323` speech / `2.776` pause (**`0.84×`**).
  - `mouth_jaw`: `3.744` speech / `3.215` pause (**`0.86×`** — smiles, lip presses, pre-phonation).
  - `shoulders`: `0.723` speech / `0.998` pause (**`1.38×` higher during pauses** — breaths and posture resets).
- **Anticipatory Visual Lead:** Lag cross-correlation (negative lag = visual motion leads 40 ms audio RMS):
  - `-120 ms`: mouth `r = +0.253`, upper `+0.218`
  - `-80 ms`: mouth `r = +0.291`, upper `+0.261`
  - **`-40 ms` (peak)**: mouth **`r = +0.302`**, upper **`+0.267`**
  - `0 ms`: mouth `+0.294`, upper `+0.249`
  - `+80 ms`: mouth `+0.178`, upper `+0.180`
- **Chunk-Periodicity FFT (Honest Non-Discriminating Result):** Candidate chunk periods at `25 Hz` showed no anomalous spike at `16f` (`0.61×` local median), `17f` (`0.83×`), `8f` (`0.52×`), or `4f` (`1.00×`); mild elevation at `5f` (`5.0 Hz`, `1.90×` — confounded with English syllable rate) and `25f` (`1.0 Hz`, `2.31×` — phrase cadence). Cannot distinguish H1/H2 from overlapped H3 from this single B-frame clip alone.

### Check 3 — Measured Host Ryzen 5 7600X RAM Bandwidth, CPU LLM Ceiling & Disk Bound (`[Measured Local]` + `[Worked Calculation]`)

**Method:** Read-only multi-threaded NumPy sequential read benchmark over `128 MiB` float32 (`4×` larger than the `32 MiB` L3 cache) + `shutil.disk_usage(".")`.

- **Measured Sequential Read Bandwidth on This Host:**
  - `1 thread`: `28.81 GiB/s` (`30.94 GB/s`)
  - **`3 threads`: `60.26 GiB/s` (`64.70 GB/s`)** *(saturates single-CCD Zen 4 Infinity Fabric!)*
  - `4 threads`: `58.87 GiB/s` (`63.21 GB/s`)
  - `6 threads`: `56.85 GiB/s` (`61.04 GB/s`) *(slight bus contention past 3 threads!)*
- **Measured Free Disk Space:** **`19.73 GiB`** of `248.00 GiB` (falsifies staging 15–30 GB Omni/7B-BF16 checkpoints or large uncompressed video datasets locally!).
- **Worked CPU LLM Decode Physics (`Qwen3-4B-Instruct-2507 Q4_K_M`, `2.50 GB` weights + `~0.15 GB` active KV = `2.65 GB/token`):**
  - *Physical 100% BW ceiling:* `64.70 / 2.65` = **`24.4 tok/s`** (`41.0 ms/tok`).
  - *Realistic sustained throughput under concurrent audio/ASR/browser bus traffic* (`~42–50 GB/s` net LLM share): **`15.8–18.9 tok/s`** (**`52.9–63.1 ms/tok`**).
  - *Consequence for Naive Sequential Cascade:* `40`-token incremental prompt prefill (`~55–80 ms` on 3 AVX-512 cores) + `6` tokens to form a stable speakable prefix (`~330–380 ms`) = **`385–460 ms`** LLM time alone! Adding `250 ms` endpointing + `317 ms` isolated `dots` (`509 ms` co-loaded) + `~100 ms` render/encode/Worklet = **`1,050–1,320 ms`**, **violating both the `650 ms` p50 and `1,000 ms` p95 targets**.
  - *Speculative-Decode Break-Even Check (`Qwen3-0.6B Q4_K_M` [`0.43 GB`] -> `Qwen3-4B` [`2.65 GB`], `k=4`, `42 GB/s` net):* `1` cycle = `41 ms` draft + `71 ms` verify = `112 ms`. At acceptance `α = 0.75` (`3.05` tok/cycle): **`27.2 tok/s`** (`1.72×` faster!). **At `α = 0.50`** (`1.94` tok/cycle, common on novel creative banter/repairs): `17.3 tok/s` (`1.09×` only, `+41 ms` worse TTFT). **At `α = 0.40`**: `14.7 tok/s` (**SLOWER than bare 4B!**). This directly forced our Iteration 2 revision!

---

## 4. Joint Models vs. Modular Interfaces: Three-Way Architectural Comparison

Identical local constraints (`RTX 4070 Ti SUPER 14,080 MiB`, `Ryzen 5 7600X 6c`, `30 GiB RAM`, `19.73 GiB free disk`, `720p30`, `≤80 ms` lookahead, `≤25 ms` p95 render-to-encode, `≤650 ms` p50 / `<1,000 ms` p95 response, `≤200 ms` p95 vocal stop):

| Criterion | Option A: Strongest Current V3 Plan (Standard R5 Cascade + Faster Render/TTS) | Option B: Local Native Joint Duplex (`PersonaPlex-7B 4-bit` or `AmphionLive-1.7B NF4` + `FacePlex` RFM) | Option C (Final Revised): **SPIS-Duplex v2** (Shared Predictive State + Dual-Horizon Causal Control) |
|---|---|---|---|
| **Audition & Speakerphone Echo** | Browser AEC3 + Silero VAD + `Zipformer chunk-16` (`320 ms` block) + silence-gated `Smart Turn v3.2` (no context). Fails nonlinear speakerphone barge-in and `ECHO` pairs. | Continuous `12.5 Hz` Mimi/ASR stream; **no desktop speakerphone nonlinear echo gate** (echo enters LM directly as speech!). | Browser AEC3 + host-side **`10 ms` RA-REG** (delay-aligned linear+coherence gate + optional `DTLN-AEC-128`) + **`O(1)` 25 Hz `VAP-GRU`** + pause-edge `Smart Turn v3.2 INT8` + **Two-Stage Context-Contrastive Floor Gate**. |
| **Language, Memory & Delivered Repair** | CPU `Qwen3-4B` (`~16–19 tok/s`, slow `~390 ms` TTFT); clean delivered-history ledger once integrated. | Weak factual recall & long-turn instruction adherence (`Moshi`/`PersonaPlex`), `38.9–46.3%` CANDOR pause error, `12%` side-talk rejection; hard to roll back unplayed audio inside unified KV state. | **Turn-level pre-endpoint speculative drafting** (`-220 ms` overlap) + zero-RAM n-gram lookup + `α`-gated draft (`Qwen3-4B` CPU baseline; gated Phase-2 GPU-idle offload ablation at `~150 tok/s`) + exact `48 kHz` **Delivered-History Ledger**. |
| **Interruption During Smile & Laughter** | Merged `spread` in `articulation.py` snaps smile off in `44 ms` on interrupt; no caller-laughter detector; separate 10 Hz director uncoupled from prosody. | Joint latent space looks organic during flow, but lacks deterministic `seal`-over-`smile` priority and clean phonetic-only abort without resetting upper face. | **Split-Coupled Motion (`Channel A` 120 Hz phonetic `≤80 ms` PCM vs `Channel B` 30 Hz affect/smile/gaze/blink/breath/posture)** with factored `spread_phonetic + spread_affect` and `20 ms` caller-laughter modulation gate. |
| **Voice Quality on Novel Lines** | Single TTS adapter (`dots` BF16 eager had `100 ms` leading silence, `6,156 MiB`, `14.5 GiB` load RSS spike, no emotion instructions). | Mimi `24 kHz` 8-codebook audio (`PersonaPlex` DMOS `3.90`) suffers codec artifacts, name/number errors, and repetitive degeneration. | Decoupled TTS behind **`X2Streaming-TTS` Uncertainty-Aware Text Stabilizer + Speech-State Inheritance + Adaptive Leading-Silence Trimmer**, auditioning `Qwen3-TTS-1.7B` (local V2 C++ measured `4,376 MiB`, `224 ms` p95 to 300 ms audio, native emotion instructions!) vs `dots --optimize` vs `MOSS-TTS-Realtime` + optional offline 16 GB LoRA on cleared voice data. |
| **16 GB GPU & `19.73 GiB` Disk Fit** | Fails today (`158%` SM); fits VRAM (`~10–11.5 GiB`) once renderer `≤8.5 ms` + TTS optimized. | `PersonaPlex-7B BF16` **OOM (24 GB)**; `4-bit` (`~6 GiB`) burns continuous GPU SM even during silence and threatens `19.73 GiB` disk; `AmphionLive-1.7B NF4` alone = **`13.3 GiB` -> OOM with desktop+renderer**. | **Fits:** `9,712 MiB` (w/ Qwen3-TTS F16) to `11,512 MiB` (w/ dots) peak VRAM (`≤14,080 MiB`), `~70%` peak active GPU SM (conditional on `≤8.5 ms` renderer + `≤0.45` RTF TTS), `~7.5–9.5 GiB` runtime disk footprint. |

---

## 5. Final Architecture: SPIS-Duplex v2 (Revised After Adversarial Falsification)

### 5.1 Precise Contribution, Closest Prior Art, and What Would Invalidate Novelty

- **Closest Prior Art:**
  - `FacePlex` (`arXiv:2606.30145`) — anticipatory articulation + semantic behavior router + `4.06 ms` Gaussian rendering (requires 7B+ GPU PersonaPlex backbone; code/data unreleased).
  - `Joi 1` (`arXiv:2612.35768`) — `80 ms` dual-timescale interaction manager + Audio Lookahead Attention + delivered-history repair (requires H800/4090 class; 17-frame chunks add ~1.4 s lookahead).
  - `SubtleTalk` (`arXiv:2608.06408`) & `BRANCHED_PERFORMANCE.md` — separating deterministic lip sync from VA-conditioned weakly-correlated upper-face/posture motion.
  - `VAP` (Ekstedt & Skantze; Inoue et al. IWSDS 2024) + `Smart Turn v3` + `X2-Turn` (`arXiv:2608.10878`) + `ECHO` (`arXiv:2609.17360`) — frame-synchronous turn projection + context-sensitive paired overlap disambiguation.
  - `X2Streaming-TTS` (`arXiv:2608.18661`) — uncertainty-aware text-prefix stabilization + causal speech-state inheritance across segments.
- **Exact Architectural Synthesis (Working Hypothesis; No Priority Claim):** **SPIS-Duplex v2** is a systems-level local duplex architecture designed specifically for a single 16 GB consumer GPU + 6-core CPU where neither an end-to-end 7B audio-LM nor a naive serial cascade fits latency, memory, or paired-overlap gates. Its specific combination is: (1) a **CPU-resident `80 ms` Shared Predictive Interaction State (`S_t`)** coupling `10 ms` host-side nonlinear echo gating (`RA-REG`), `O(1)` stateful `25 Hz` prosodic turn projection (`VAP-GRU`), and a **Two-Stage Context-Contrastive Floor Gate** (`<1 ms` active-clause expectation + `~65 ms` KV-cached overlap probe); (2) a **Four-Zone Commit Firewall** allowing turn-level pre-endpoint LLM speculation and pre-speech visual preparation (gaze, inhale, brow) with zero audio/phoneme leakage; and (3) **Split-Coupled Oral/Affective Motion Arbitration** separating `120 Hz` cancellable phonetic articulation (`≤80 ms` future PCM, `spread_phonetic`) from `30 Hz` persistent affect/smile/blink/breath/posture (`spread_affect`, `cheek`, `squint`) with exact `48 kHz` acknowledgment rewind.
- **What would invalidate novelty or necessity:** (a) A verified open-weight `≤4B` native audiovisual full-duplex model running at `≤10 GiB` total VRAM + `≤30%` idle SM on a 4070 Ti SUPER that achieves `≥90%` paired `ECHO` PASR, `≤2%` premature commits, `≥90%` factual repair accuracy, and `≥4/5` blind voice/video naturalness; OR (b) our Ablation A1/A4 showing that `Smart Turn v3.2` + `v3.live_motion` without `S_t` / split-coupled affect achieves statistically indistinguishable blinded human scores.

### 5.2 Architecture Diagram & Four-Zone Commit Firewall

```text
BROWSER (Chromium, Core 5)               HOST CPU (Cores 0–4, Ryzen 5 7600X)                  SINGLE-OWNER GPU (RTX 4070 Ti SUPER)
===========================              ===================================                  ====================================
Mic -> WebRTC AEC3 ──(16kHz/10ms)──► [Core 0] RA-REG Echo Gate (delay-aligned w/ 48k ref)
                                          │ u_clean (16kHz), p_echo, p_dt, p_laugh, p_inhale
Optional Cam (5Hz) ──► MediaPipe Lite ────┼──► [Core 1] O(1) 25Hz VAP-GRU (<0.8ms)
  (face_attn only; frames discarded)      ├──► [Core 1] Pause-Edge Smart Turn v3.2 INT8 (15ms)
                                          └──► [Core 1] Zipformer-int8 (zero-pad flush on TRP)
                                                    │
                                     [Core 0] SESSION ACTOR & SHARED STATE S_t (80ms)
                                       • Two-Stage Contrastive Floor Gate (<1ms / ~65ms KV probe)
                                       • Delivered-History 48kHz Ledger (acked_pts -> confirmed text)
                                       • Continuous Affect [val, aro, load, amuse] + dialogue_act
                                          │                                 │
                   ┌──────────────────────┘                                 └──────────────────────┐
                   ▼ [ZONE 0: FREE REVOCATION]                                                     ▼
      [Cores 2–4] Speculative CPU LLM (Qwen3-4B Q4,                           [Core 0] SPLIT-COUPLED MOTION
        bounded 2048 KV, pre-endpoint draft, n-gram)                            • Ch. B (30Hz, 0ms future caller):
                   │ text_delta + <act/affect/breath>                             affect, spread_affect, cheek, gaze,
                   ▼ [ZONE 1: 1–2 WORD TEXT STABILIZER]                           blink, head inertia, shoulder, breath
        X2Streaming-style prefix commit (numbers/abbrevs)                       • Ch. A (120Hz, <=80ms future PCM +
                   │ committed_utf8 + prosody_ctrl                                committed phone prior): jaw, seal,
                   ▼                                                              spread_phonetic, round, labiodental
             [Stream 1] Resident TTS (cached prompt KV,                         • Anatomical Arbiter (seal > jaw;
               <=0.45 RTF, adaptive <-55dBFS silence trim)                        closed-lip smile survives interrupt!)
                   │                                                                               │
                   ▼ [ZONE 2: PREPARED PCM RING (160–320ms, <=640ms cap)] ─────────────────────────┘
                     • Mouth reads strictly <=80ms (3,840 samples) ahead of render PTS             │ ControlState (20D, rev-checked)
                     • On interrupt(): purge Zone 2 + rewind Motion to snap(pts_ack)               ▼
                                                                              [Stream 0] Cached 3DGS / TRT Portrait
                   ┌─────────────────── 48 kHz Paced A/V Publisher ◄──────────  + GPU NV12 Compose + Zero-Delay NVENC
                   ▼ [ZONE 3: IRREVOCABLE (<=40ms sender)]                      (<=8.5ms p95; 3-surface CUDA ring)
LiveKit / WS ──► Chromium AudioWorklet (50–67ms prime; 10ms cosine mute on local epoch fence) + Canvas 30fps
                   └────────► playback.ack(epoch, pts_played) ──► back to Session Actor Delivered Ledger
```

**Exact Non-Leakage Invariant Across All Four Zones:**
- **Zone 0 (Speculation — Free Cancellation):** Pre-endpoint LLM drafting, tentative affect rise, eye-contact return, and quiet nasal inhale preparation. Changing the decision emits **0 samples of audio and 0 phonetic mouth frames**; any micro-inhale or gaze lock reads naturally as attentive listening if the caller keeps talking.
- **Zone 1 (Text Stabilizer — Free Rewrite):** Holds `1–2` trailing words (or open numeric/abbreviation spans like `$12.50`, `3:15 p.m.`, `Dr. Reed`) per `X2Streaming-TTS` (`arXiv:2608.18661`) until semantic readiness confirms pronunciation. Zero audio generated yet.
- **Zone 2 (Prepared Upstream Media — Bounded `≤80 ms` Lookahead, Clean Purge):** TTS synthesizes `160–320 ms` ahead (`640 ms` hard cap) into the cancellable upstream PCM ring. **Channel A** may read **strictly `[pts - 7680, pts + 3840)` (`160 ms` past, `≤80 ms` future)** including STFT window support — never reading uncommitted LLM tokens or PCM past `pts + 80 ms`. On `interrupt()`, `Session` increments `epoch`, purges all unsent Zone-2 PCM, aborts TTS at the current decode step, and rewinds `Motion` to `snapshot(last_acked_pts)`, discarding any pre-rendered frames in `(last_acked_pts, last_rendered_pts]` that may have begun pre-closing for the next syllable.
- **Zone 3 (Irrevocable Transport/Playout — `≤40 ms` Sender + Client Epoch Fence):** Because sender queue clearing cannot flush browser buffers, the client synchronously raises `client_epoch_fence`, aborts in-flight video decodes, and executes a **10 ms cosine fade-to-zero** in `AudioWorklet` (ending stale audible output in `≤15–25 ms` locally, well inside `≤200 ms` p95 from vocal barge-in onset).

### 5.3 Exact Tensor, Rate, Causal-Window, and Ownership Contracts

| Interface | Payload / Tensor Schema (`dtype`, shape) | Rate / Cadence | Causal Window (Past / Future) | Revocable / State | Owner |
|---|---|---|---|---|---|
| `Mic -> RA-REG` | `mic_16k: i16[160]`, `ref_playout_16k: i16[160]`, `playout_pts: u64` | `100 Hz` (`10 ms`) | `64 ms` linear/GCC-PHAT past / `0 ms` future | Input | CPU Core 0 |
| `RA-REG -> Audition` | `u_clean: f32[320]`, `p_echo, p_dt, u_rms_db, u_f0_st, p_laugh, p_inhale: f32[6]` | `50 Hz` (`20 ms`) | `160 ms` causal ring / `0 ms` future | Input | CPU Core 0 |
| `Audition -> VAP-GRU` | `dual_feats: f32[2, 24]` (caller + avatar playout) -> `p_shift_200, p_shift_500, p_hold, p_bc_invite: f32[4]` | `25 Hz` (`40 ms`) | `O(1)` hidden state `h: f32[2, 128]` / `0 ms` future | Stateful (`<0.8 ms`) | CPU Core 1 |
| `Audition -> Smart Turn` | `u_clean_8s: f32[128000]` -> `p_complete: f32` (ONNX INT8 `~8 MB`) | Event-driven (at `100/200/350 ms` quiet) | `8.0 s` past / `0 ms` future | Event (`12–20 ms`) | CPU Core 1 |
| `Audition -> Streaming ASR` | `u_clean` -> `(stable_prefix: str, suffix: str, word_ends_ms: i32[], conf: f32[])` | `320 ms` chunk + zero-pad flush on TRP | `320 ms` nominal (`160 ms` on forced flush) | Suffix revocable | CPU Core 1 |
| `Cam (Opt.) -> Vision Cue` | `rgb_320x180` -> `cam_cue: f32[3]` (`face_present, gaze_at_cam, nod_impulse`) | `5 Hz` (`200 ms`) | `0 ms` future; raw frame freed immediately | Stateless (`~5 ms`) | CPU Core 1/5 |
| `Actor -> Shared State S_t` | `floor_probs: f32[5]`, `affect: f32[4]` (`val, aro, load, amuse`), `dialogue_act: u8`, `clause_meta` (`pending_q, expected_ans_set`), `epoch: u32`, `acked_pts: u64` | `12.5 Hz` (`80 ms`) + async events | Strictly causal on caller + confirmed `acked_pts` | Zone 0 free | CPU Core 0 |
| `Actor <-> Speculative LLM` | `ctx_hash: u64`, `delivered_history`, `caller_partial`, `S_t` -> stream `(utf8_delta, ctrl_tag?)` | Async (`~18–30 tok/s` CPU) | KV cache capped `≤2,048` tokens (`288 MiB` FP16 / `144 MiB` Q8_0) | Zone 0–1 free | CPU Cores 2–4 |
| `Stabilizer -> Resident TTS` | `committed_utf8: str`, `prosody_ctrl: f32[4]` (`rate, warmth, energy, breath_tag`), `epoch: u32` | Prefix stream (`≥3–4` TTS tok) | `1–2` word stabilizer; cached prompt KV | Abortable per step | GPU Stream 1 |
| `TTS -> Prepared PCM Ring` | `pcm_48k: i16[N]`, `epoch: u32`, `[first_sample, end_sample)`, `valid_samples`, `phone_hints[]` | Patch-async (`80–160 ms`) | `160–320 ms` target (`640 ms` cap); `<-55 dBFS` start trim | Zone 2 purgeable | GPU->CPU Ring |
| `PCM Ring + S_t -> Motion` | **Ch. A:** `pcm[pts-7680:pts+3840]` (`≤80 ms` future) -> `oral_A: f32[5]`; **Ch. B:** `S_t` + caller prosody -> `affect_ocular_pose_B: f32[15]` -> arbitrated `ControlState` | `120 Hz` internal -> `30 Hz` (`1,600` samp) | **Ch. A: `≤80 ms` future PCM**; **Ch. B: `0 ms` future caller** | Rewind to `snap(pts_ack)` | CPU Core 0 |
| `Motion -> GPU Render+NVENC` | `ControlState` + `char_rev`, `basis_rev`, `epoch`, `pts` -> `RGBA 1280×720` -> `NV12` -> `H.264 NAL` (`bf=0, zerolatency`) | `30 Hz` (`33.33 ms`) | `0` frame lookahead; 3-surface CUDA ring | Fenceable before send | GPU Stream 0 |

### 5.4 Multi-Lane Causal Scheduler Timelines (10–40 ms Resolution)

#### Timeline 1 — Clean Turn-Taking With Pre-Endpoint Speculation (`S02`, Target: `≤650 ms` p50)
- `t = -240 ms`: Caller finishing *"...a good birthday evening?"*. `25 Hz VAP-GRU` detects final lengthening + falling pitch (`p_shift_500 = 0.56`); Zipformer prefix stabilizes. **Zone 0 fires:** CPU LLM launches revocable speculative draft on Cores 2–4; Channel B locks eye contact and subtly elevates brow (`attentive_ready`).
- `t = 0 ms`: Last phoneme of `"evening?"` finishes acoustically.
- `t = +100 ms`: `100 ms` silence triggers **pause-edge `Smart Turn v3.2 INT8`** (`15 ms` CPU on raw 16 kHz audio — **no waiting for 320 ms Zipformer chunk!**) AND triggers **zero-tail-pad Zipformer flush** (`15 ms` CPU) -> final `"evening?"` lands at **`+120 ms`**, `Smart Turn` (`p_complete = 0.93`) + `VAP-GRU` (`p_shift_200 = 0.89`) agree -> **Commit `USER_TRP` at `+125 ms`**.
- `t = +125..+185 ms`: Speculative draft already generated 3–4 tokens during `[-240, +125]`; 1-token suffix check confirms match (or repairs in `1` decode step `~55 ms`), releasing first stable 4-word clause `"Maybe a quiet rooftop..."` + `<affect:warm><breath:soft/>` at **`+185 ms`**. Channel B immediately starts a visible **pre-speech micro-inhale & slight torso lift at `+200 ms`** (`170 ms` before audible speech!).
- `t = +185..+365 ms`: Resident optimized TTS (with **cached character prompt KV** + `<-55 dBFS` leading-silence trim) emits `160 ms` useful PCM (`[0, 7680)`) by **`+365 ms`** (`180 ms` TTS onset, matching V2 C++ `Qwen3-TTS` `224 ms` p95 for 300 ms / optimized `dots`).
- `t = +365..+385 ms`: Motion Channel A computes tick `pts=0` reading `[0, 3840)` (`80 ms` future PCM -> natural `/m/` bilabial pre-closure on `"Maybe"`!) in `1.5 ms`; Single-Owner GPU renders + NV12 composes + zero-delay NVENC encodes in **`≤10 ms`** (`+378 ms`).
- `t = +378..+465 ms`: Loopback WebRTC/WS (`~5 ms`) + Chromium decode & `AudioWorklet` prime (`50–67 ms`) + display scanout (`~16 ms`) -> **first audible sound + aligned speaking frame at user ≈ `+450–470 ms`**!
- *On a speculative-draft miss* (caller unexpectedly changed the last word at `t=-40 ms`): draft restarts at `+125 ms`; `60 ms` incremental prefill + `~260 ms` for 5 tokens (bare 4B or n-gram) pushes TTS start to `+445 ms` -> user presentation **`~710–750 ms`** (still comfortably inside `<1,000 ms` p95!).

#### Timeline 2 — Held Mid-Sentence Pause & Caller Self-Repair (`S03` / `S04`: *"Book, um... [1,000 ms] actually don't book anything."*)
- `t = 0 ms`: Caller pauses after `"Book, um..."` (flat sustained F0, schwa lengthening, syntactic incompleteness).
- `t = +100 / +220 / +350 ms`: `VAP-GRU` reports `p_hold = 0.88`; `Smart Turn v3.2` scores `p_complete = 0.14` (`INCOMPLETE`). **Zero Zone-1 commit!** Channel B shifts gently into `LISTEN_WAIT` (relaxed eye contact, subtle inquisitive brow tilt, slow continuous breath — zero freeze, zero premature `"Sure!"`).
- `t = +1,000 ms`: Caller resumes `"actually don't book anything. Just help me choose."` Any low-confidence Zone-0 draft is discarded silently (`0` audio leaked); delivered-history remains untouched; final reply addresses only the revised choice request.

#### Timeline 3 — ECHO Paired Same-Word Overlap (`S05` KEEP vs. `S06` YIELD on Identical Word `"Right."`)
- **Case `S05` (Mid-explanation, `clause_meta.pending_q = False`, soft flat `"Right."`):**
  - `t = 0..40 ms`: `RA-REG` separates caller voice (`p_echo = 0.06`, `p_dt = 0.88`). Moderate energy (`-2 dB` vs caller baseline).
  - `t = +60 ms`: Soft `-6 dB` reversible duck NOT even needed below energy threshold (or gentle `-4 dB` monitoring); Stage-1 Contrastive Floor Gate (`<1 ms`) sees `pending_q == False`, short burst `140 ms`, falling/flat F0 -> `P(BACKCHANNEL) = 0.86` -> **KEEP FLOOR**. Channel B responds with a tiny warm acknowledgement micro-nod/cheek raise while continuing the exact sentence uninterrupted!
- **Case `S06` (Avatar asked `"left or right?"` then began elaborating, `clause_meta.pending_q = True`, `expected_ans_set = {"left", "right"}`, emphatic `"Right."`):**
  - `t = 0..40 ms`: `RA-REG` detects crisp onset (`+4 dB` above backchannel baseline, `p_dt = 0.94`); applies reversible `-10 dB` duck at `+50 ms`.
  - `t = +120..+150 ms`: Stage-1 Contrastive Floor Gate sees `pending_q == True` + crisp onset + emphatic F0 -> `P(YIELD) = 0.89` (confirmed as `"Right"` on zero-pad ASR flush!) -> **HARD YIELD at `+140 ms`** -> client AudioWorklet 10 ms fade stops stale elaboration by **`+160–175 ms`** -> avatar registers `"right"` and proceeds!
- **Ambiguous Overlap Fallback (`0.35 < P(YIELD) < 0.70`, e.g., unexpected 250 ms interjection):** Hold reversible `-10 dB` duck while running a single **Stage-2 KV-Cached 1-Token Classification Probe** (append the 3–6 overlap tokens to the *already cached* conversation KV prefix on Cores 2–4: `10 ms` prefill + `55 ms` 1-token logits read over `{KEEP, YIELD}` = **`~65 ms`**, zero separate model!). If `KEEP`, ramp gain smoothly back to `0 dB` over `80 ms`; if `YIELD`, commit hard cancel immediately.

#### Timeline 4 — Interruption During a Smile + Speakerphone Echo + Delivered-History Repair (`S09` / `S11` / `S13`)
*State at `t=0`:* Avatar is smiling (`cheek = 0.64`, `spread_affect = 0.48`, `squint = 0.35`, `blink_phase = 0.35 [closing]`) saying *"We could look at Paris — the Louvre is..."* (`pts_ack = 96,000` [2.00 s], `pts_sent = 97,920` [+40 ms], `pts_prepared = 109,440` [+280 ms including *"amazing this time of year"*]). Caller interrupts over desktop speakers: *"Wait, Paris in Texas."*
- `t = 0..30 ms`: Browser WebRTC AEC3 suppresses ~20 dB linear loudspeaker echo; nonlinear speaker harmonics remain. Host **RA-REG** (`10 ms` cadence) delay-aligns exact `48 kHz -> 16 kHz` playout reference via GCC-PHAT, computes vocal-band magnitude-squared coherence `C(f)` (+ optional `DTLN-AEC-128` ONNX INT8, `<1.5 ms` CPU) -> confirms true double-talk (`p_echo = 0.09, p_dt = 0.92`).
- `t = +50 ms`: Reversible `-10 dB` gain duck applied; Channel B holds gaze and halts smile intensification.
- `t = +120 ms`: Sharp continuous onset (`>120 ms`, rising urgency F0, high spectral flux) crosses Fast Acoustic Interrupt Reflex (`P(TAKEOVER) = 0.93`) — **no waiting for 320 ms ASR chunk!**
- `t = +125 ms`: **Hard Cancel (`epoch++`)**:
  - Browser raises `client_epoch_fence`, aborts pending frame decodes, runs **10 ms cosine mute** in `AudioWorklet` -> **last stale audible sample ends at `t = +145–165 ms`** (`≤200 ms` p95!).
  - Server purges `11,520` Zone-2 samples (*"amazing this time of year"*), aborts TTS step, rewinds `Motion` to `snapshot(pts_ack = 96,000)` + calls `Motion.interrupt()`.
  - **Split-Coupled Smile Arbitration (Fixing `articulation.py` Defect):**
    - **Channel A (`120 Hz`):** `jaw_phonetic -> 0`, `seal_phonetic -> rest`, `spread_phonetic -> 0` via critically damped inertia (`tau = 38–44 ms`, smooth 90 ms coast to closed lips, **zero phantom syllable for `"is amazing"`**!).
    - **Channel B (`30 Hz`):** `blink_phase = 0.35 -> 1.0` (**finishes blink physiologically!**); `cheek` (`0.64 -> 0.16`) and `spread_affect` (`0.48 -> 0.10`) decay smoothly over **`320 ms`** while `brow_raise` lifts (`0.05 -> 0.26`, attentive surprise). Arbitration law:
      ```text
      jaw_eff    = jaw_phonetic * (1 - 0.92 * seal_eff)
      spread_eff = clamp(spread_phonetic * (1 - 0.70 * seal_eff)
                       + spread_affect   * (1 - 0.45 * seal_eff)
                       - 0.55 * round_phonetic, -0.6, 1.0)
      ```
      So a **warm closed-lip smile naturally persists** as the mouth closes on interruption, then fades organically into attentive listening!
  - **Delivered-History Repair:** Ledger commits `"We could look at Paris — the Louvre [interrupted at ~2.00s]"` to assistant memory; unplayed `"is amazing this time of year"` is permanently dropped so `S13` (*"Which items did you actually say out loud?"*) never hallucinates unheard drafts.

#### Timeline 5 — Caller Laughter & Subtle Avatar Amusement (`S18`)
- `t = 0..160 ms`: Caller laughs during a story (*"I lost my keys again — haha — it's funny now..."*). Standard VAD sees high energy and wants to barge in or cut off!
- `t = +80 ms`: Host `20 ms` **Modulation-Spectrum Laughter Detector** (4–6 Hz rhythmic vocal-burst envelope + harmonic-to-noise periodicity) sets `p_laugh = 0.85 -> S_t.amusement_impulse = 0.75`.
- **Floor Decision:** Caller laughter updates floor state to `SHARED_AMUSEMENT / HOLD` (NOT `TAKEOVER` or `USER_TRP`!).
- **Avatar Expression (No Fabricated Cackle!):** Channel B triggers a genuine Duchenne response (`cheek +0.42`, `squint +0.30`, `spread_affect +0.36`, slight head tilt + subtle breath-coupled shoulder pulse) **without** emitting an uncanny synthetic `"hahaha"` audio burst. On the subsequent spoken reply, TTS receives `<affect:warm_amused>` (smiling prosody + optional gentle breath exhale only if the selected TTS passed blind human rating `≥4/5` on `S18`).

---

## 6. Adversarial Falsification & Iteration Log

Per the convergence protocol, we actively tried to break SPIS-Duplex v1 across hardware, algorithmic, code-level, and conversational stress tests. **Five concrete falsifications forced material revisions from v1 to v2:**

| Iter | Rejected / Broken Assumption (v0 or v1) | Exact Counterevidence That Broke It | Material Architectural Change Adopted in v2 |
|---|---|---|---|
| **I-1** | **v1:** Run `50 Hz` (`20 ms`) `10 s`-window Transformer `VAP-Lite` on CPU (`<2 ms/step`). | `[Primary Paper]` **Inoue et al. (IWSDS 2024)** measured real-time CPU VAP: `10.0 s` context = **`94.93 ms/frame` (`RTF = 4.75`)**; `5.0 s` = **`33.66 ms/frame` (`RTF = 1.68`)** — impossible in real time on CPU! | **Rejected** sliding-window Transformer VAP on CPU. **Replaced** with **`O(1)` stateful `25 Hz` `VAP-GRU`** (`~0.5–1.5M` INT8 ONNX over `20 ms` dual-channel acoustic/F0 features, `<0.8 ms/step`) + event-driven pause-edge **`Smart Turn v3.2 INT8`** (`~8 MB`, `12–20 ms` CPU only at silence edges). |
| **I-2** | **v1:** Assume `sherpa-onnx` Zipformer runs at `160 ms` chunk latency and gates interruptions lexically within `140 ms`. | `[Primary Paper]` Verified `sherpa-onnx-streaming-zipformer-en-2023-06-26` smallest release is `chunk-16` (`decode_chunk_len = 32` -> **`320 ms` algorithmic block latency**), adding `0–320 ms` uniform phasing jitter and blowing past `200 ms` p95 vocal stop! | **Decoupled** Fast Acoustic-Prosodic Interrupt Reflex (`40–140 ms`, zero ASR wait, using `RA-REG` + duration/energy/F0 + `clause_meta.pending_q`) from lexical confirmation; added **zero-tail-pad Zipformer flush** on `Smart Turn` completion; added `160 ms` streaming ASR challenger in Ablation A2. |
| **I-3** | **v1:** Hard-wire CPU `Qwen3-0.6B -> Qwen3-4B` speculative decoding for guaranteed `~31.5 tok/s` (`~190 ms` for 6 tokens). | `[Measured Local]` + `[Worked Calculation]` Host 7600X RAM read BW peaks at `64.70 GB/s` at 3 threads and **drops to `61.04 GB/s` at 6 threads** (single-CCD bus). Under concurrent load (`~42 GB/s` net), if acceptance `α ≤ 0.50` on novel/repaired lines, `0.6B->4B` yields only `1.09×` (worse TTFT by `+41 ms`) and **slows down below bare 4B** if `α ≤ 0.40`! | **Demoted** `0.6B->4B` to an **empirical-`α`-gated option** (`k ∈ {0, 2, 4}`, auto-disables when `α_hat < 0.60`). Made **Turn-Level Pre-Endpoint Speculative Drafting** (`-200..-240 ms` overlap, zero 2nd-model RAM cost) + zero-RAM `--spec-type draft-ngram` the primary baseline, with **Phase-2 GPU-Idle LLM Offload** (`~150–180 tok/s` on `672 GB/s` GDDR6X) explicitly gated on freeing `≥3.0 GiB` VRAM & `≥40%` SM. |
| **I-4** | **v0/v1:** Reuse `v3.live_motion` `ControlState` directly and simply preserve `cheek` on `interrupt()`. | `[Measured Local]` Code audit of `v3/portrait/contracts.py:22-28` & `v3/live_motion/articulation.py:147-156` revealed `"spread"` merges phonetic `/i/` and smile width, and `listening=True` forces `tgt_spread = 0.02` (`tau = 44 ms`) — **snapping smiles off in `~88 ms` on interrupt!** | **Factored** `spread = spread_phonetic (Ch. A, 120 Hz, fast cancel) + spread_affect (Ch. B, 30 Hz, 280–450 ms decay)` before anatomical arbitration, preserving warm closed-lip smiles during `/m/` and smooth post-interrupt smile decay. |
| **I-5** | **v0/v1:** Assume `dots` BF16 eager is the sole viable streaming TTS backbone (`317 ms` isolated). | `[Measured Local]` Check 1 exposed **`100 ms` of near-silent leading ticks** (`idx=5,6,7`, pushing first *audible* speech to `478–533 ms`), `6,156 MiB` VRAM, `14.5 GiB` load RSS spike (`+132 MiB` swap), and zero emotion instructions — whereas V2's local C++ `Qwen3-TTS-1.7B` F16 soak on the **exact same GPU** (`docs/v3/AUDIT.md`) measured **`4,376 MiB` VRAM, `224 ms` p95 to 300 ms audio, and `0.592` RTF**! | **Decoupled** TTS behind the `X2Streaming-TTS` stabilizer + **Adaptive Leading-Silence Trimmer** (`<-55 dBFS` trimmed, `-45..-30 dBFS` breath preserved); placed `Qwen3-TTS-1.7B` (with cleared conversational voice + emotion instructions), `dots --optimize` (cached prompt KV), and `MOSS-TTS-Realtime` in matched blind voice + co-load competition. |

### Full Adversarial Stress Matrix (All Required Edge Cases)

| Adverse Stress Case | Failure Mode in Naive Pipelines | How SPIS-Duplex v2 Handles It | Remaining Residual Risk / Honesty Flag |
|---|---|---|---|
| **Unseen line & novel prosody** (`S02`, `S15`, `S16`) | Flat announcer voice, `$12.50` split across chunks, wrong emphasis on `"I never said she took the bike"`. | Zone-1 `X2Streaming`-style stabilizer holds numeric/abbreviation spans; LLM emits `<emphasis>` / `<affect>` tags mapped to TTS prosody control; Channel A uses `≤80 ms` real PCM + committed phones. | **Open voice gate:** Zero-shot prompts may still sound flat on subtle irony/contrast; if blind human score `<4/5`, requires local 16 GB LoRA on cleared expressive voice data. |
| **Exact lip closure** (`S14`: *"Bob packed my blue mug. Five very fine violets."*) | `0 ms` causal driver misses utterance-initial `/b/` pre-closure and confuses `/m/` vs `/n/`, `/f/` vs `/s/`. | Channel A reads `≤80 ms` future PCM + committed-phoneme prior from Zone-2 ring; anatomical arbiter enforces `seal > jaw` (`jaw_eff = jaw*(1-0.92*seal)`); closure F1 gated at `≥0.90`. | Depends on R3 retrieval or compact streaming viseme model (`≤15M` params) actually reaching F1 `≥0.90` on held-out lines. |
| **±12° Head turn & mid-blink interrupt** | Face slides off neck/collar; eyelids freeze half-shut or blink restarts awkwardly on cancel. | `BinocularOcularEngine` (already in `v3.live_motion`) preserves 3D fixation + VOR + ongoing `blink_phase` across `interrupt()`; pose/shoulder inertia coasts continuously in Channel B. | Visual realism at `±12°` turns (teeth, ear, collar) remains gated on R1 3DGS / portrait renderer selection. |
| **45 s listening while caller talks** (`S17`) | Dead stare OR deterministic 2-second robotic nod loop regardless of story valence. | `25 Hz VAP-GRU` `p_bc_invite` + caller prosody (`F0`, pause, `p_laugh`) + `S_t.affect` drive sparse, boundary-aligned micro-nods, gaze breaks, and empathy brows; explicitly fails if shuffled-audio blind test cannot distinguish real from shifted (`TRIALS.md` #5). | Risk of misreading dry sarcasm as literal positive valence without rich semantic history; restrained default amplitudes prevent over-acting. |
| **Mid-vowel correction** (`S09`, `S10`) | Stale vowel/syllable finishes after Stop, OR jaw teleports to closed in 1 frame (snap). | Browser 10 ms cosine AudioWorklet mute + `Session` Zone-2 purge + `Motion` rewind to `snap(pts_ack)` + critically damped `tau=38 ms` jaw/lip coast (`~90 ms` smooth settle, zero next phoneme). | Browser `AudioContext.outputLatency` (typically `10–40 ms` on Linux PipeWire/ALSA) adds physical speaker tail that must be calibrated externally with mic/photodiode. |
| **12 s long silence** (`S01`, `S22`) | Repeated visible idle loop, hallucinated self-talk (Moshi drift), or lip quiver. | `listening=True` hard-zeroes Channel A oral drive (`0` lip quiver); Channel B uses non-periodic OU sway, irregular physiological blinks (`1.8–6.2 s`), and continuous breath; LLM never self-triggers past 1 polite check-in. | Must verify zero drift over 10 min (`S22`) with sound muted. |
| **Desktop speakerphone echo** (`S11`) | Nonlinear speaker distortion defeats AEC3 -> self-interruption OR clipped caller barge-in. | Host `10 ms` **RA-REG** compares mic against exact delay-aligned `48 kHz->16 kHz` playout ledger (`GCC-PHAT` + coherence + optional `DTLN-AEC-128`), gating barge-in on non-echo `p_dt > 0.70` + adaptive ducking (`-10 dB`). | Very loud clipped laptop speakers at `SER < -10 dB` remain physically hard for *all* single-mic AECs; UI should visibly recommend headphones when `p_echo` stays high. |
| **Sustained 10-min simultaneous load** (`S22`) | VRAM fragmentation, KV-cache OOM/slowdown, GPU SM backlog, host swap thrashing, audio clock drift. | Explicit bounded budgets (Section 7): `≤2,048`-token rolling KV + summary, sequential cold load, single-owner GPU streams, `3`-surface ring, exact `48 kHz` integer clock, bounded `1.33 MiB` rings. | **Hard blocker today:** Unoptimized `LivePortrait` (`79%` SM) + `dots` (`79%` SM) fails in `<2 s`; requires R1/R2 GPU SM recovery first. |

---

## 7. Explicit 10-Minute Conversation Budget & Data Provenance

### 7.1 Ten-Minute Uncut Call Quantitative Budget (`600 s`, Verified by Local Python Audit)

**Workload Profile:** `600 s` continuous call = **`18,000`** video frames (`1280×720` @ `30 Hz`), **`28,800,000`** outgoing audio samples (`48 kHz`), **`9,600,000`** incoming mic samples (`16 kHz`), `~80` turns (`~40` caller + `~40` avatar, `~50%` avatar speaking duty cycle, `~10` interruptions/overlaps, `~4,050` raw dialogue tokens compressed via off-critical-path summarization every 20 turns into a **strictly bounded `≤2,048`-token active KV context** retaining last 12 turns verbatim + 300-token entity/correction ledger).

| Resource Domain | Allocation / Component | Steady-State 10-Min Budget | Peak / Ceiling | Hard Guard / Failure Response |
|---|---|---:|---:|---|
| **GPU VRAM** (`16,376 MiB` card; **`14,080 MiB`** ceiling) | Desktop + local Chromium (720p decode/canvas/Worklet) | `1,850 MiB` | `2,000 MiB` | Pre-check desktop VRAM before launch. |
| | Single-Owner Cached 3DGS / TRT Portrait + GPU NV12 Compose | `1,400 MiB` | `1,600 MiB` | Single CUDA context (saves `400–600 MiB` vs 2 processes). |
| | Zero-Delay NVENC + 3× 720p RGBA/NV12 Surface Ring | `320 MiB` | `384 MiB` | Strict 3-surface fence; zero dynamic per-frame allocs. |
| | Resident TTS (cached prompt KV): `Qwen3-TTS-1.7B F16` / `dots BF16` | `4,400 / 6,156 MiB` | `4,400 / 6,200 MiB` | Fixed-shape KV cache cap; no per-turn graph recompilation. |
| | Optional compact causal viseme/motion net (`≤15M` FP16; `0` if CPU) | `0–128 MiB` | `128 MiB` | Keep on CPU unless GPU SM has `>25%` spare margin. |
| | Single-Context CUDA Runtime, cuDNN Workspace & Transient Margin | `1,000 MiB` | `1,200 MiB` | Pre-warm max shapes at startup; fail-closed if `>14,080 MiB`. |
| | **TOTAL VRAM** | **`8,970–10,854 MiB`** | **`9,712–11,512 MiB`** | **`2,568–4,368 MiB` headroom under `14,080 MiB`!** |
| **GPU SM Duty Cycle** (`100%` max; target `≤80%`) | Renderer + GPU NV12 + Zero-Delay NVENC (`≤8.5 ms / 33.33 ms`) | `25.5%` SM (continuous) | `30%` SM | **GATE:** Today's `LivePortrait` (`79%` SM) **fails**; must reach `≤8.5 ms` first! |
| | Resident TTS (`RTF ≤ 0.45`, active ~50% of call, bursty on turn onset) | `~22%` avg / `45%` burst | `50%` SM | Stream 0 (render) strictly prioritized over Stream 1 (TTS) if `render_lead < 1` tick. |
| | **COMBINED ACTIVE GPU SM** | **`25.5%` listen / `70.5%` speak** | **`≤80%` SM** | Eliminates the `158%` SM cliff measured in `coload`. |
| **CPU 6-Core Pinning** (`Ryzen 5 7600X`, `64.7 GB/s` RAM BW) | **Core 0:** `10 ms` RA-REG (`<1.5 ms`) + `80 ms` Actor/`S_t` (`<1 ms`) + `30 Hz` Motion Ch. A+B (`~1.5 ms`) + LiveKit IO | `~31%` of 1 core | `~55%` of 1 core | Real-time thread priority; zero blocking I/O or LLM calls. |
| | **Core 1:** `Zipformer-int8` (`RTF ~0.04`) + `25 Hz VAP-GRU` (`<0.8 ms`) + pause-edge `Smart Turn` (`15 ms`) + opt. `5 Hz` MediaPipe (`~5 ms`) | `~18%` avg | `~50%` burst | Limit ONNX Runtime `intra_op_num_threads=1` to stop bus contention. |
| | **Cores 2–4 (3 pinned cores):** `Qwen3-4B Q4_K_M` (`~16–19 tok/s` bare, `~27 tok/s` when `α≥0.70`, active ~25% of call) | `~25%` duty | `100%` of 3 cores | Pinned to 3 physical cores (measured BW peak `64.7 GB/s`); `0` hyperthread oversubscription. |
| | **Core 5:** Chromium (WebRTC AEC3 + H.264 decode + AudioWorklet + Canvas 30fps) + OS | `~40%` of 1 core | `~65%` of 1 core | Hardware VAAPI/NVDEC decode if stable; keep audio worklet unstarved. |
| **Host RAM** (`31,173 MiB` total; `25,258 MiB` idle free) | OS + Desktop + Chromium 10-min WebRTC tab | `4,800 MiB` | `5,400 MiB` | Zero per-frame JS bitmap leaks (`bitmap.close()` verified). |
| | `Qwen3-4B Q4_K_M` (`2,560`) + bounded `2,048` KV (`288` FP16 / `144` Q8_0) + scratch (`256`) | `3,104 MiB` | `3,104 MiB` | Bounded `2,048`-tok rolling summary prevents linear RAM creep (`570 MiB` if unbounded). |
| | Optional `Qwen3-0.6B` draft (`410`) + KV (`72`) [`0` if disabled] | `0–482 MiB` | `482 MiB` | Only loaded if CPU benchmark proves net speedup. |
| | ASR + SmartTurn + VAP-GRU + RA-REG + Motion Index + LiveKit + Bounded Rings (`1.33 MiB`) | `700 MiB` | `750 MiB` | Fixed-capacity ring buffers (`1.33 MiB` total; `O(1)` over 10 min). |
| | Single-Owner GPU Process Host RSS (Portrait + TTS steady-state) | `5,800 MiB` | **`14,848 MiB` LOAD SPIKE** | **CRITICAL:** Load TTS *first* (sequential startup before LLM mmap) so `14.5 GiB` `dots` load spike (`docs/v3/COLOAD.md`) never triggers swap! |
| | **TOTAL HOST RAM** | **`14,886 MiB` (`14.54 GiB`)** | **`22.2 GiB` load / `15.5 GiB` steady** | **`>15 GiB` free RAM in steady state; ZERO critical-path swap!** |
| **Disk Space** (**`19.73 GiB`** measured free!) | Pinned runtime weights (`Qwen3-4B Q4` `2.5 GiB` + TTS `3.5–4.4 GiB` + Portrait/3DGS `1.5–4.8 GiB` + ASR/Turn `0.2 GiB`) | `7.7–11.9 GiB` | `≤12.0 GiB` | **Tight constraint!** Never keep duplicate FP32/BF16 & quantized copies on disk; avoid 15 GB Omni checkpoints. |
| | 10-min JSONL canonical trace (`~44k` events × `220 B`) + optional 5 Mbps local debug capture | `9.23 MiB` trace | `371 MiB` w/ recording | Rotate/prune local recordings; never write per-frame JPEGs to disk. |

### 7.2 Data, Model, Asset Provenance & Realistic Local Training Constraints

**Strict Provenance & Safety Rules:** Zero Nora footage, audio, landmarks, or derived motion may enter any training, adaptation, or serving artifact. Every checkpoint requires pinned repo revision, file SHA-256, and `safetensors` or statically opcode-audited `weights_only=True` loading.

| Component | Candidate Anchor (Pinned Revision / Date) | License & Rights Boundary | Local 16 GB Training / Prep Feasibility |
|---|---|---|---|
| **Character Visuals** | Approved still `banana01-gemini-v1` (`v3/character/manifest.json`) + `LivePortrait` (`KwaiVGI/LivePortrait@82a4fa67`) or `UIKA` (`Yuukki/UIKA@8ee9cb54`, `4.86 GB` safetensors, SHA-256 verified) | MIT cards; InsightFace, FLAME 2023, DINOv3 tracked separately; **no human performer assumed**. | 1 still -> cached canonical 3DGS (`~4.9 GB` offline pass, unloaded before live) OR conditional multi-view synthetic pack; **never train on warped LivePortrait artifacts**. |
| **Streaming TTS** | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` / `VoiceDesign` (`5ecdb673`, Apache-2.0) · `dots-studio/dots.tts-mf-2steps-stts` (`9e7be681`, Apache-2.0) · `OpenMOSS-Team/MOSS-TTS-Realtime` (`42e27c57`, Apache-2.0) | Apache-2.0 weights; `dots` `latent_stats.pt` audited `weights_only=True`. **Voice reference provenance must be cleared synthetic (`VoiceDesign`) or explicitly licensed human speaker — never unconsented audio.** | Zero-shot prompt KV cache (`0` training, today); optional Tier-2 rank-16 LoRA on `1.7B` TTS fits `10–14 GiB` VRAM locally (`30–90 min` offline pass, `<300 MB` adapter) **only if** 20–60 min cleared single-speaker conversational audio exists. |
| **Streaming ASR & Turn** | `sherpa-onnx-streaming-zipformer-en-2023-06-26` (`672fbf1b`, Apache-2.0) · `pipecat-ai/smart-turn-v3` (`f766f81d`, BSD-2-Clause) · `MaAI`/`VAP-Realtime` (MIT code; check weight card separately) · `DTLN-AEC` (MIT) | Permissive code licenses; inspect pretrained weight cards before serving. | `O(1)` `VAP-GRU` (`~1M` params) trains locally on RTX 4070 Ti SUPER in `<2 h` on public two-channel dialogue corpora (e.g., Switchboard/Fisher/CANDOR where licensed) with `<2 GiB` VRAM and `<200 MB` extracted 20 ms features (fits `19.73 GiB` disk!). |
| **CPU Dialogue LLM** | `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f`, Apache-2.0) · optional `Qwen3-1.7B` / `Qwen3-0.6B` (Apache-2.0) | Apache-2.0; verify local GGUF conversion hash. | `0` local LLM training needed; structured `<act/affect/emphasis>` tags + concise conversational persona achieved via system prompt + few-shot calibration (or tiny `r=8` QLoRA on `<1,000` synthetic repair/overlap dialogues in `<20 min` on 16 GB if tag formatting drifts). |
| **Oral Articulation & Split Coupling** | R3 pilot (`60` synthetic lines of fixed voice, `30` held-out; offline `MuseTalk 1.5` `b32b9e5e` MIT teacher w/ manual closure audit) OR compact `≤10M` causal streaming viseme/control net (`≤80 ms` PCM lookahead). | MuseTalk MIT (Whisper/VAE/HDTF tracked separately); **strictly zero Nora data**. | R3 retrieval index = `~11 MiB` RAM (`0` GPU training); optional `5–10M` causal TCN/GRU viseme predictor trains locally in `<30 min` (`<4 GiB` VRAM) on `15–30 min` paired synthetic voice + verified geometry tracks. |

---

## 8. Ablations, Smallest Decisive Experiments, and Go/No-Go Branching

### 8.1 Core Ablation Ladder (Against Current Best V3 Baseline)

| ID | Ablation Comparison | Fixed Controls | Primary Discriminating Metric | What It Proves |
|---|---|---|---|---|
| **A1** | Current V3 `v3.live_motion` (`0 ms`, merged `spread`) vs. **SPIS-Duplex Split-Coupled Motion** (`≤80 ms` PCM + factored `spread_phonetic/spread_affect` + `S_t` affect) | Identical approved voice PCM, identical renderer, identical seed, identical mid-smile interrupt timestamp | Closure F1 (`≥0.90`), post-interrupt mouth-corner snap velocity, blind human naturalness on mid-smile cut + 45 s story (`S17`) | Isolates value of `≤80 ms` anticipation + split phonetic/affective arbitration. |
| **A2** | `Zipformer chunk-16` (`320 ms`) alone vs. **Zero-pad flush on `Smart Turn` edge** vs. **160 ms low-chunk ASR challenger** | Identical 100 recorded spoken turns + 50 abrupt interruptions (`S09`, `S10`) | End-of-speech to first stable word p50/p95 (`ms`), WER on names/numbers (`S16`, `≥98%`) | Measures exact ASR phasing tax and whether `chunk-16` + flush meets `≤650 ms` p50. |
| **A3** | Bare `Qwen3-4B Q4_K_M` vs. **Pre-Endpoint Speculative Drafting** vs. **`α`-gated `0.6B->4B`** vs. **`Qwen3-1.7B`** (all on 3 pinned 7600X cores) | Identical 60 multi-turn prompts (`S02–S13`), concurrent synthetic Core 0/1/5 load | Endpoint-to-6th-token p50/p95 (`ms`), rollback waste rate, contextual task/repair accuracy (`≥90%`) | Falsifies or validates CPU speculative drafting under real 6-core RAM bus contention. |
| **A4** | Silence-only `Smart Turn v3.2` vs. **`VAP-GRU + Smart Turn`** vs. **`+ Two-Stage Context-Contrastive Floor Gate`** | English paired `ECHO`-style benchmark (`50` identical-word opposite-context pairs like `S05/S06`, `S07/S08`, plus `S03/S04` holds & `S18` laughter) | **Paired Action Success Rate (PASR `≥90%`)**, premature commit `≤2%`, false cancel `≤2%`, takeover detection `≥95%` | Proves whether context-aware gating breaks the `≤4%` PASR wall. |
| **A5** | Browser WebRTC AEC3 alone vs. **AEC3 + Host `10 ms` RA-REG** (`GCC-PHAT` + coherence + `DTLN-AEC-128`) | Real desktop/laptop speakers at `60–75 dB SPL` (`S11`: echo, cough, keyboard, true double-talk barge-in) | False self-interrupt rate (`≤2%`), double-talk barge-in recall (`≥95%`), vocal stop p95 (`≤200 ms`) | Quantifies whether desktop speakerphone full-duplex actually works without headphones. |
| **A6** | `dots` BF16 eager vs. **`dots --optimize` (cached prompt KV + silence trim)** vs. **`Qwen3-TTS-1.7B` (local C++/compiled + emotion tags)** vs. **`MOSS-TTS-Realtime`** | Identical 30 unseen conversational lines (`S02–S18`) + Opus encode, matched voice prompt, co-loaded with renderer | Blind human voice/prosody median (`≥4/5`), `useful_160ms` p95 (`≤250 ms`), co-load RTF (`<0.70`), VRAM (`≤6.2 GiB`) | Separates voice naturalness ceiling from streaming latency/VRAM. |
| **A7** | Two-process `LivePortrait` (`25.5 ms`) + `dots` vs. **Single-Owner GPU (`≤8.5 ms` 3DGS/TRT + GPU NV12 + Zero-Delay NVENC)** + TTS | Identical 10-min (`18,000` frames) alternating speech/listen/interrupt workload | Render-to-encode p95 (`≤25 ms`), p99 (`≤33.33 ms`), frame deadline hit (`≥99%`), VRAM (`≤14,080 MiB`) | Direct go/no-go on whether the RTX 4070 Ti SUPER hardware contract is physically met. |
| **A8** | **Listening Causality Blind Test (`TRIALS.md` #5):** Real caller audio vs. `1.5 s` time-shifted caller audio vs. silence | Identical avatar answer PCM, identical renderer, identical seed (`12` dialogues incl. negative/amused stories) | Blind rater identification accuracy (`95% CI > 50%`) & naturalness delta | Falsifies fake "idle motion" masquerading as attentive listening. |

### 8.2 Smallest Decisive Experiments (Ordered by Cost, Separating NOW vs. Future Implementation)

#### Phase 0 — Executable Immediately (Pure CPU / Existing Local Assets, Zero New Models or GPU Training)
1. **Experiment E1 (CPU LLM + Bus Contention Reality Check — ~1 hour CPU):**
   - *Inputs:* Local `llama.cpp` (compiled with AVX-512 on this 7600X), `Qwen3-4B-Instruct-2507 Q4_K_M` (and `1.7B` / `0.6B` if staged within disk budget), 22 scenes from `docs/v3/scenes.json`, while running a background CPU stress proxy mimicking Core 0/1/5 (`10 ms` audio DSP + `Zipformer` + Chromium).
   - *Go/No-Go:* Measure actual 3-core `tok/s`, `40`-token incremental prefill, time-to-6-tokens, and `0.6B->4B` empirical `α` on `S02–S13`. **Go (CPU Baseline):** `≤300 ms` from turn commit to 6th token with pre-endpoint drafting AND `≥90%` repair/memory accuracy (`S04, S09, S12, S13`). **No-Go Branch:** If bare 4B misses `300 ms` even with pre-endpoint drafting AND `0.6B->4B` has `α < 0.60`, drop to `Qwen3-1.7B` (verify `≥90%` task accuracy first) **or** promote **Phase-2 GPU-Idle LLM Offload** (`2.8 GiB` VRAM on `672 GB/s` GDDR6X) contingent on Experiment E4 freeing VRAM/SM.
2. **Experiment E2 (English Paired Overlap & `ECHO` Falsification Harness — Pure CPU, Existing Scenes):**
   - *Inputs:* Expand `docs/v3/scenes.json` `S05–S08` into `50` matched English audio pairs (identical caller words `"Right."`, `"Yeah."`, `"Wait."`, `"Okay."`, `"Sure."` under `KEEP` vs `YIELD` contexts) + `20` laughter bouts + `20` held pauses (`S03/S04`). Run `Smart Turn v3.2 INT8` alone vs. `Smart Turn + Stage-1/2 Contrastive Floor Gate`.
   - *Go/No-Go:* Require **PASR `≥90%`**, premature commit `≤2%`, false cancel `≤2%`, takeover recall `≥95%`, and Stage-1/2 CPU latency `≤70 ms` p95. **No-Go Branch:** If Stage-1 heuristics + 1-token KV probe fall below `85%` PASR, train a tiny (`≤2M` param) dual-channel + clause-flag classifier on synthetic paired English dialogues (fits `<2 GiB` VRAM offline).
3. **Experiment E3 (Mid-Smile Interruption Control Proof — Pure CPU on Existing `v3.live_motion`):**
   - *Inputs:* Existing `v3/artifacts/live_bench/paired02/live/audio.pcm` + synthetic broad-smile affect envelope (`cheek=0.65, spread_affect=0.50`) interrupted mid-vowel and mid-blink (`blink_phase=0.35`). Compare current `v3.live_motion` vs. factored `spread_phonetic + spread_affect`.
   - *Go/No-Go:* Zero leaked phonemes past `pts_ack`, blink completes `0.35 -> 1.0`, `jaw` settles smoothly (`max |Δjaw| ≤ 0.12/frame`), `spread_eff` decays over `280–450 ms` (vs current `44 ms` snap).

#### Phase 1 — Requires Implementation & Local GPU Verification (Blocks Full Call Integration)
4. **Experiment E4 (The Make-or-Break Single-Owner GPU Co-Load Gate):**
   - *Inputs:* Single-process GPU owner hosting (a) fastest visually viable renderer (cached `UIKA` / `FLEX-1` / TRT FP16 `LivePortrait` + GPU NV12 + `-zerolatency 1` NVENC) AND (b) cached-prompt-KV optimized TTS (`Qwen3-TTS-1.7B` F16 vs `dots --optimize` with `<-55 dBFS` start trimmer). Run 10-minute alternating speech/listen/interrupt co-load trace.
   - *Go/No-Go:* **`render+compose+encode` p95 `≤25.0 ms` (p99 `≤33.33 ms`)**, **`useful_160ms` TTS p95 `≤250 ms`**, **co-load TTS `RTF < 0.70`**, **whole-device VRAM `≤14,080 MiB`**, **zero swap**.
   - *No-Go Branch (Honest Negative Result):* If **no** visually passing local renderer reaches `≤10–12 ms` p95 alongside a passing voice on RTX 4070 Ti SUPER, report a **defensible hardware infeasibility finding** for 720p30 single-GPU co-load (forcing either 25 fps / 512p dynamic budget renegotiation OR CPU-offloaded TTS / second local device — never silently shipping 17.75 fps or hidden latency!).
5. **Experiment E5 (Blind Novel-Line Voice & Prosody Gate + Speakerphone Echo Proof):**
   - *Inputs:* `30` unseen conversational lines (`S02–S18`, including `$12.50 at 3:15 p.m.`, contrast emphasis, mid-turn repair, quiet empathy, subtle amusement) synthesized via actual streaming path + Opus, rated blind (`n ≥ 12` raters) alongside desktop speakerphone `S11` double-talk tests (`AEC3` vs `AEC3 + RA-REG`).
   - *Go/No-Go:* Voice + prosody median `≥4/5` (lower 95% CI `≥3.5/5`), zero uncanny fabricated laughter, readback accuracy `≥98%`, speakerphone false self-interrupt `≤2%`, physical external mic/photodiode vocal stop p95 `≤200 ms`, A/V skew p95 `≤40 ms`.
   - *No-Go Branch:* If zero-shot streaming TTS scores `<4/5` on novel prosody despite clean timing, trigger **Tier-2 Local 16 GB LoRA Voice Adaptation** on a newly acquired/cleared 20–60 min licensed conversational single-speaker voice dataset; if no such voice asset exists, record an explicit **asset/data blocker** rather than claiming Nora vocal parity.

### 8.3 Explicit Open Blockers & What Evidence Runs Out Here

1. **Undisclosed Proprietary Nuplex Internals:** Exact Nuplex parameter count, codec, renderer, server hardware, and independent glass-to-glass latency distribution remain `[Unknown / Unverified]`. Any parity claim requires live external measurement, never inference from the scripted Nora intro clip.
2. **Unproven Visual Renderer + Voice Naturalness:** This report solves *full-duplex timing, audition, echo, turn-taking, commit firewalls, delivered memory, and split-coupled motion control*. It does **not** solve single-still 3D dental/eyelid realism or create an actress-quality voice from thin air — both remain hard, independent upstream gates.
3. **Host Storage Headroom (`19.73 GiB` free):** Local weight staging, optional LoRA training, and 10-minute test recordings require strict storage hygiene (no redundant checkpoint copies or multi-gigabyte uncompressed teacher caches).

---

## References & Primary Source Anchors (Verified 29 December 2026)

- **Local Evidence & Code Inspected (Read-Only):** `docs/v3/convergence/README.md`, `v3/STATUS.md`, `V3_ONE_AVATAR_PLAN.md`, `docs/v3/TRIALS.md`, `docs/v3/RESEARCH.md`, `docs/v3/BRANCHED_PERFORMANCE.md`, `docs/v3/COLOAD.md`, `docs/v3/LIVE_SLICE.md`, `docs/v3/PERFORMANCE.md`, `docs/v3/GAUSSIAN_DECISION.md`, `docs/v3/AUDIT.md`, `docs/v3/scenes.json`, `v3/eval/profile.toml`, `v3/character/manifest.json`, `v3/portrait/contracts.py`, `v3/live_motion/{README.md,contracts.py,driver.py,articulation.py}`, `v3/live_{session,voice,browser}/README.md`, `v3/artifacts/live_bench/paired02/{live,replay}/*`, and local comparison clip `supplied Nora comparison clip (local read-only)` (read-only analysis only).
- **Nuance Labs & Commercial Comparators:** Nuance Labs Series A (14 Sep 2026, `https://www.nuancelabs.ai/press/nuance-labs-series-a-release`); *Meet Emma, the First Nuplex Persona* (9 Nov 2026, `https://www.nuancelabs.ai/research/meet-emma-the-first-nuplex-persona`); Nora intro video (18 Nov 2026, `https://www.youtube.com/watch?v=x_U7etyRWhM`); Nuance Live Native Apps Docs (`https://docs.nuancelabs.ai/reference/native-apps`); *The Washington Post* / *Gizmodo* coverage of Courtney Goffney & Emma viral glitches (Nov 2026); Keyframe Labs `lotus-1` (3 Dec 2026, `https://keyframelabs.com/blog/lotus-1`); LemonSlice `CWM-1` (`https://lemonslice.com/cwm-1`); Tavus `Sparrow` / `Raven` / `Phoenix` (`https://www.tavus.io`).
- **Primary Papers & Open Models:** Moshi (`arXiv:2410.00037`); PersonaPlex (`arXiv:2602.06053`); Full-Duplex-Bench v1.0 (`arXiv:2503.04721`) & v1.5 (`arXiv:2507.23159`); ECHO Paired Turn-Taking (`arXiv:2609.17360`); ECHO Interactive Head (`arXiv:2603.17427`); SPEARBench (`arXiv:2607.05365`); AmphionLive (`arXiv:2612.13684`); FacePlex (`arXiv:2606.30145`, `https://hahminlew.github.io/faceplex/`); Joi 1 (`arXiv:2612.35768`); AVTR-1 (`arXiv:2609.22913`); EmbodiedHead (`arXiv:2604.17211`); DyStream (`arXiv:2512.24408`); SubtleTalk (`arXiv:2608.06408`); STEER (`arXiv:2607.23840`); TokTalk (`arXiv:2605.31294`); X2Streaming-TTS (`arXiv:2608.18661`); X2-Turn (`arXiv:2608.10878`); Real-time VAP (Inoue et al., IWSDS 2024; `https://github.com/inokoj/VAP-Realtime`); Pipecat Smart Turn v3 (`https://huggingface.co/pipecat-ai/smart-turn-v3`); Sherpa-ONNX Streaming Zipformer (`https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26`); DTLN-AEC & WebRTC AEC3; `dots.tts-mf-2steps-stts` (`9e7be681`), `MOSS-TTS-Realtime` (`42e27c57`), `Qwen3-TTS-12Hz-1.7B` (`5ecdb673`), `Qwen3-4B-Instruct-2507` (`cdbee75f`).
