# Independent Skeptical Convergence Audit: Can V3 Reach or Exceed Nuance Labs Nora on One Local 16 GB GPU?

> **Reconciled Skeptical Audit & Challenger A (`MS-UV3DGS-Dyadic`).** Synthesized with [`MSSR-Avatar`](APPEARANCE.md), [`FP-TSL`](PERFORMANCE_DATA.md), [`SPIS-Duplex v2`](DUPLEX.md), and [`FEASIBILITY.md`](FEASIBILITY.md) in [`DECISION.md`](DECISION.md). *Reconciliation notes:* the negative verdict applies to scaling the unchanged V3/FlashHead trajectory (unbuilt replacement variants remain open to Stage 1–2 empirical testing); the 28-frame FlashHead seam was subsequently reproduced across all six takes (`1.335–1.630×` whole, `1.293–1.573×` bg), and checking `±2` native 25 Hz frames (`±80 ms`) around the 8 Voice B marks finds `<0.01` gaps in `8/8` windows, indicating timing lag/offset rather than wholly absent closures.

**Audit date:** 29 December 2026 · **Role:** Independent skeptical research reviewer · **Scope:** Read-only code, artifact, web-primary-source, and CPU quantitative audit (no GPU workloads, installs, model downloads, training, application edits, or Git operations).
**Input context audited:** [`docs/v3/convergence/README.md`](../../../docs/v3/convergence/README.md) (baseline `f305cd8`; task prompt reference `e912d15`), [`V3_ONE_AVATAR_PLAN.md`](../../../V3_ONE_AVATAR_PLAN.md), [`v3/STATUS.md`](../../../v3/STATUS.md), [`docs/v3/TRIALS.md`](../../../docs/v3/TRIALS.md), [`docs/v3/RESEARCH.md`](../../../docs/v3/RESEARCH.md), [`docs/v3/BRANCHED_PERFORMANCE.md`](../../../docs/v3/BRANCHED_PERFORMANCE.md), [`docs/v3/FLEX1_CALL.md`](../../../docs/v3/FLEX1_CALL.md), [`docs/v3/FLEXAVATAR.md`](../../../docs/v3/FLEXAVATAR.md), [`docs/v3/GAUSSIAN_DECISION.md`](../../../docs/v3/GAUSSIAN_DECISION.md), [`docs/v3/VIDEO_CEILING.md`](../../../docs/v3/VIDEO_CEILING.md), [`docs/v3/COLOAD.md`](../../../docs/v3/COLOAD.md), [`docs/v3/PERFORMANCE.md`](../../../docs/v3/PERFORMANCE.md), [`docs/v3/LIVE_SLICE.md`](../../../docs/v3/LIVE_SLICE.md), live/offline `v3/` source code, and local CPU measurements against the user-supplied Nora reference clip (comparison only; never reused as training or control).

---

## 0. Executive Verdict

**Short verdict: No — the unchanged V3 trajectory (including the FlashHead Pro counterfactual distillation path in [`BRANCHED_PERFORMANCE.md`](../../../docs/v3/BRANCHED_PERFORMANCE.md) and single-still `LivePortrait`/`FLEX-1` rendering) will NOT converge to Nuance Labs Nora's acting or photorealistic call quality on this machine, and requires architectural replacement across four distinct layers.** *(Unbuilt replacement renderers and causal motion architectures remain open to empirical Stage 1–2 qualification in [`DECISION.md`](DECISION.md).)*

Crucially, this negative verdict does **not** straw-man the current [`v3/live_motion`](../../../v3/live_motion/driver.py) timing scaffold as the whole plan. Even if we evaluate the **strongest intended version** of the complete V3 plan — counterfactual `SoulX-FlashHead Pro` distillation into an expression-conditioned 3D Gaussian head (`FLEX-1`/`UIKA`), `V3_ONE_AVATAR_PLAN.md §1.4` PCM-to-mouth retrieval, `dots.tts` incremental speech, and CPU `Qwen3-4B` + `Zipformer` + `Smart Turn` dialogue — it hits **four independent, empirically measured structural walls** (with unbuilt-variant projections explicitly labeled):

1. **The proposed offline teacher (`SoulX-FlashHead Pro`) is already far below Nora on acting, gaze, timing, and closures.** Fresh CPU MediaPipe measurements controlling for duration (25 sliding 12.27 s windows on Nora) show FlashHead Pro has **2×–9× smaller head yaw**, **4×–12× smaller head roll**, **5×–6.5× smaller horizontal gaze excursion**, **near-zero Duchenne smile coupling** (`r = 0.006–0.100` vs Nora `0.400`), an **80 ms audio-to-lip phase deficit** (`−40 ms` lag vs Nora `+40 ms` anticipatory lead), **3/8 completely open bilabial contacts** (`0.059–0.116` eye spans), **pathological blink stalls** (`680–1,240 ms` at `39–45 blinks/min`), and **background shimmer** (`0.65–0.96 MAD/frame` vs Nora `0.000`). Distilling a teacher with a lower ceiling than the target cannot converge to the target.
2. **The counterfactual speech-vs-noise separation in [`BRANCHED_PERFORMANCE.md`](../../../docs/v3/BRANCHED_PERFORMANCE.md) fails its own causality and disentanglement premises on the repo's actual fork clips.** Re-analyzing `v3/artifacts/forks/counterfactual_b_probe/seed_77_bg2/cutoff_s126720_f66` (local only) at the landmark level proves that FlashHead Pro leaks future speech **≥400 ms before the cutoff** (`lip_gap` pre-80ms `w = S/(S+N) = 0.738`, `max_abs_rgb = 152–199` vs `0` identical-replay noise) AND entangles post-cutoff eyelid stalls with speech (`lid` `w = 0.669`, `brow` `w = 0.688`). Projecting FlashHead Pro through 2D landmarks into SH0 `FLEX-1` discards the very skin/crease/lip micro-appearance that made FlashHead Pro look photographic while keeping its stiff acting.
3. **Both current visual renderers (`LivePortrait` and `FLEX-1`) fail the shared-GPU SM compute budget — and fail Nora's visual bar even under oracle motion.** Measured co-load (`79%` LivePortrait SM + `79–89%` dots SM = `158%` SM demand) collapses delivery to `17.75–17.94 fps` (`67.6–69.2 ms` pipe p95, `190.2 ms` encode p95). Even with **Nora's exact motion** (`LP_NoraTransfer`), LivePortrait loses 25% yaw, 36% roll, 41% brow asymmetry, blurs teeth (`>140` luminance fraction `0.130` vs Nora `0.283`), introduces a `14.03 MAE / 54 p95` wall halo from an uncalibrated GPT-Image `plate-720.png` exposure mismatch (`−9 RGB` bias), and was already rejected by the user. `FLEX-1` FP32 runs `23.2 ms` isolated (leaving `<2 ms` for encode + TTS), uses SH degree 0 (glassy eyes), softens facial texture (`lap_face = 1429` vs source `2457`), and shows `teeth > 140 = 0.101`.
4. **No conversational acting/listening brain exists yet, and the planned CPU `Qwen3-4B` + eager `dots` stack misses the warm turn latency SLO.** None of R5 (`recognize.py`, `floor.py`, `actor.py`, `history.py`, `behavior/director.py`) is implemented. On 6 Ryzen 5 7600X physical cores (3 allocated to LLM), DDR5 memory bandwidth bounds `Qwen3-4B Q4_K_M` to ~12–20 tok/s, while measured co-loaded `dots` takes `394–652 ms` to emit 160 ms of useful speech (`RTF 0.84–0.93`, NVML peak `7,436 MiB` on a 19 s reply).

### Axis-by-Axis Convergence Assessment (Conditional on Available Inputs)

| User-noticed call axis | Current live scaffold (`v3/live_*`) | Strongest current V3 plan (`FLEX-1` + FlashHead distill + §1.4 + §2) | Strongest feasible local redesign (Sec. 9: Multi-state pack + fast UV-3DGS/SH1 + causal 80 ms articulator + dyadic prior) | Can local 16 GB **exceed** Nora? |
|---|---|---|---|---|
| **1. Base identity & framing** | Fails (wall halo `MAE 7.9`, static bust) | Partial pass (clean plate, soft SH0 skin/eyes, missing mouth interior from 1 still) | **Plausible pass** conditional on multi-expression/angle character pack + matched plate + SH1 eyes | **Yes on bitrate/sharpness** (720p30 5 Mbps vs Nora clip's 528×480 154 kbps); conditional on source pack |
| **2. Speech articulation & oral anatomy** | Fails (`gap_p95 0.078`, `−33 ms` lag, 0 ms heuristics) | **At risk / fails** (FlashHead teacher has `−40 ms` lag & 3/8 open bilabials; FLEX-1 soft lower teeth) | **Plausible pass** (committed-text + 80 ms PCM causal articulator → `+40 ms` lead, F1 ≥0.90 + explicit skull/jaw oral rig) | **Plausible parity** on closures & timing; tongue/micro-wetness remains harder without real capture |
| **3. Expressive affect & whole-body acting** | Fails (nearly frozen) | **Fails** (FlashHead teacher is 2×–12× below Nora on yaw/roll/gaze/Duchenne; distillation bottleneck) | **Lacks decisive evidence / conditional** (requires real dyadic motion prior e.g. Seamless Interaction / DualTalk / audited STEER; authored curves alone fall short of actress nuance) | **Unlikely to exceed** actress-captured comedic nuance without performer data or strong dyadic prior |
| **4. Listening behavior & presence** | Fails (autonomous random idle, zero mic/caller awareness) | **Lacks decisive evidence** (0% implemented; FlashHead counterfactuals cannot teach contingent listening) | **Plausible pass** on contingent turn-taking/nods/gaze if trained on dyadic corpora & blinded-ablation verified | **Plausible parity** (Emma/Nora also suffer documented eager-interruption glitches) |
| **5. Timing, interruption & memory** | Fails throughput (`17.8 fps`, `67.6 ms` p95); **passes** session epoch/clock invariants | **Fails** SM compute & warm latency SLO without renderer <8 ms, zero-latency NVENC, KV-cached optimized TTS, and faster LLM | **Plausible pass** if renderer ≤7 ms (UIKA/FlashAvatar-class), `dots --optimize` + KV cache (`RTF ~0.40`), zero-latency NVENC, and fast ≤3B/speculative LLM | **Yes on reliability/interrupt control/privacy** (no cloud jitter or documented 30–45 s Nuplex freeze bugs) |
| **6. 10-minute stability on 16 GB** | Unverified in browser; misses 30 fps during speech | **Fails** VRAM/RAM margins on long turns (`7.44 GiB` TTS + `14.5 GiB` load RSS spike + 19.7 GiB free disk blocks Wan-14B/LongCat) | **Plausible pass** under strict single-GPU owner, bounded KV cache, serialized startup, 3-surface ring, and fixed-anchor 3DGS (zero autoregressive drift) | **Yes** (deterministic local anchor avoids drift; 30-min/8-hr soak still required) |

**Preservation headline:** Keep [`v3/live_session`](../../../v3/live_session/session.py), [`v3/eval`](../../../v3/eval/replay.py), [`v3/speech`](../../../v3/speech/dots.py) safety/streaming contracts, [`v3/uika`](../../../v3/uika/model_runtime.py) cached 3DGS mechanics (`4.60 ms`!), and [`v3/bench/coload.py`](../../../v3/bench/coload.py). **Stop** scaling `FlashHead Pro` counterfactual distillation, `lid_recovery` donor patching, and `LivePortrait` rendering for live use until the visual representation and motion prior decisions are resolved.

---

## 1. What a User Actually Notices in a Normal 10-Minute Call

Before advocating or rejecting any architecture, we anchor evaluation to what an uncoached human caller actually perceives at normal desktop call size (1280×720 / 640×360 stage, headset or speakers, ten unedited minutes, [`TRIALS.md`](../../../docs/v3/TRIALS.md)):

1. **First-second photographic coherence (Base Identity & Framing):** Does the person inhabit the room with consistent lighting, hairline, skin reflectance, wet catchlights in the sclera/iris, and a collar/shoulders that move coherently with the neck? Users spot a pale wall halo, a rubber neck seam, glossy dead eyes, or a static pasted bust within two seconds — even before a word is spoken.
2. **Oral believability during ordinary speech (Articulation):** Not raw landmark RMS, but whether `/p b m/` actually seal cleanly, `/f v/` touch teeth to lower lip, open vowels reveal a single plausible upper dental arch and shaded interior rather than gray mush or double teeth, and lip closure *precedes* plosive bursts (~30–70 ms anticipatory coarticulation) rather than flapping behind loudness.
3. **Coordinated communicative affect (Acting):** Human speakers do not move a mouth inside a statue. In a single 10-second exchange, a believable partner combines eye-led gaze breaks, asymmetric brow raises, cheek lift narrowing the lower eyelids during genuine warmth (Duchenne coupling), lateral head roll/yaw weight shifts, and shoulder follow-through — with phrasing that changes between irony, uncertainty, emphasis, and soft reassurance.
4. **Contingent listening and presence (Listening):** While the caller tells a 45-second story, hesitates mid-thought, or falls silent for 10 seconds, does the avatar stay present without freezing, looping, nodding mechanically on every clause, or staring dead-center? When the caller says *"right"* as an acknowledgment vs. as an answer, does the avatar keep the floor in one case and yield in the other?
5. **Conversational turn rhythm & hard interruption (Timing):** When the caller finishes a clear question, does a relevant reply start speaking *and moving in sync* within ~650 ms (p95 <1 s)? When the caller interrupts mid-sentence (*"Wait, Thursday"*), do stale words stop at the speakers within ≤200 ms, does the mouth settle smoothly without snapping, and does the avatar **not** hallucinate that the caller heard the cut-off words?
6. **Ten-minute endurance (Stability):** Zero unexplained >100 ms stalls, zero audio clicks/underruns, zero gradual identity/color/eyelid drift, zero repetitive idle cycles, zero stale-epoch resurrection, and zero swap/OOM crashes on the single local desktop.

---

## 2. Audit of Real V3 Code, Prior Failures & Complete Proposed Plan

To avoid straw-manning, we separate **four distinct layers** in the repository: (a) the live timing scaffold, (b) the offline portrait/3DGS renderers, (c) the offline video teacher & repair probes, and (d) the full unimplemented plan & distillation proposal.

### 2.1 What Is Actually Built vs. Unbuilt (Source Inspection)

| Layer | Inspected real code | Verified strengths | Verified failures / structural defects |
|---|---|---|---|
| **R0 Clock & Replay** | [`v3/eval/replay.py`](../../../v3/eval/replay.py), [`v3/eval/profile.toml`](../../../v3/eval/profile.toml) | Strict 48 kHz integer intervals, honest `synthetic_or_measured` tagging, privacy audits | None blocking; preserves exact accounting |
| **Live Timing Scaffold (`v3/live_*`)** | [`v3/live_session/session.py`](../../../v3/live_session/session.py), [`v3/live_voice/worker.py`](../../../v3/live_voice/worker.py), [`v3/live_motion/driver.py`](../../../v3/live_motion/driver.py), [`v3/live_render/liveportrait.py`](../../../v3/live_render/liveportrait.py), [`v3/live_browser/server.py`](../../../v3/live_browser/server.py) | Clean epoch fencing, bounded unacked lead (6 ticks), motion snapshot rewind on cancel, safe R2 IPC credit/cancel without drain (`0.35–0.59 ms` cancel-to-stop in R2 probe), 122+ CPU tests | **Live throughput collapse:** `paired02` dropped from `30.0 fps` replay (`30.4 ms` tick p95) to **`17.75 / 22.76 fps` live (`67.6 ms` tick p95)**; `live_motion` is strictly 0 ms spectral heuristics (`acoustic.py:1–15`, `gap_p95 0.078`, `−33 ms` lag, zero caller audio); JPEG transport (not NVENC/LiveKit); browser host audio/video & mic unverified; `live_bench` CLI unfinished |
| **R1 LivePortrait + Compositor** | [`v3/portrait/render.py`](../../../v3/portrait/render.py), [`v3/portrait/compose.py`](../../../v3/portrait/compose.py), [`v3/character/manifest.json`](../../../v3/character/manifest.json) | Safe SHA-256 + opcode-audited weights, fixed source feature caching, rotation sign fix (`same_pose` nose-relative error `12.34 → 0.48 px`) | **Three code-level bottlenecks:** (1) `render.py:555` decimates `512→256` (`INTER_AREA`) before `appearance_feature_extractor`, permanently losing 75% source area; (2) `compose.py:473–490` calls `.item()` twice + `.cpu().numpy()` every frame, causing 3 synchronous GPU stalls (`compose_720p` p95 explodes **9.82×** from `1.82 → 17.85 ms` under co-load!); (3) `plate-720.png` (GPT Image) is `~7–9 RGB` brighter than `master-720.png` (Gemini Nano Banana), creating a visible halo (`MAE 14.03 / p95 54.0` in `LP_NoraTransfer`) through `_whole_head` blending; **isolated `render_512` alone consumes `25.5–26.0 ms` (`78–81%` GPU SM)** |
| **R1 3DGS Comparators (`UIKA`, `FLEX-1`)** | [`v3/uika/model_runtime.py`](../../../v3/uika/model_runtime.py), [`v3/flex1/call_probe.py`](../../../v3/flex1/call_probe.py), [`v3/flex1/model.py`](../../../v3/flex1/model.py) | Both load safely without `.pkl` execution; exact cached-identity parity (`0.0` diff); true 3DGS alpha kills wall halo (`MAE 2.90`); **UIKA cached renders at `4.60 ms` p50 / `5.01 ms` p95** in `872 MiB` VRAM (`covariance_corrected_pose` gains `+32–41 dB` vs stock) | **User rejected best FLEX-1 take (`call_probe/detail/take.mp4`).** `FLEX-1` uses SH degree 0 (glassy static eye catchlights), 8-layer transformer (`15.8–16.4 ms` FP32 / `10.6–11.0 ms` BF16 at 512²), `call_probe.py` rasterizes at `1270²` + `avg_pool2d(2)` + CPU readback (`23.2 ms` isolated!), rigid collar (`anchor_neck` heuristic), and soft skin/teeth (`teeth > 140 = 0.101`). `UIKA` has static canonical Gaussians (`add_teeth=false`, no dynamic creases, stretched blink crease speckling) |
| **R2 Speech (`dots STTS`)** | [`v3/speech/dots.py`](../../../v3/speech/dots.py), [`v3/speech/audition.py`](../../../v3/speech/audition.py) | Proven genuine incremental streaming before text EOF (20/20 clips, median `2,070 ms` before last delta), clean `0.35–0.59 ms` cancel teardown, `--optimize` cuts RTF `0.530 → 0.401` | **Heavy GPU & RAM footprint:** `79–89%` GPU SM during decode; NVML VRAM hits **`7,436 MiB`** on 19 s reply (`VOICE_AUDITION.md`, `+1,036 MiB` over its `6,400 MiB` budget!); load-time CPU RSS spikes to **`14.5 GiB`** (`COLOAD.md`); co-loaded `useful_160ms` is `509–548 ms` complete / `642–652 ms` paced UTF-8 (vs `≤250 ms` target); `110 ms` leading silence even with `initial_silence_audio_tokens=0`; human voice selection & Qwen3/MOSS comparisons still open |
| **Offline Teacher & Repair (`flashhead`, `forks`, `ocular`, `eye_surface`, `lid_recovery`)** | [`v3/flashhead/probe.py`](../../../v3/flashhead/probe.py), [`v3/forks/runner.py`](../../../v3/forks/runner.py), [`v3/lid_recovery/pipeline.py`](../../../v3/lid_recovery/pipeline.py) | Bit-exact counterfactual replay (`max_abs_rgb = 0` after 5 intervening branches); clean 25 Hz trace validation; photographic skin/lip micro-texture | `FlashHead Pro` runs at `4.90 fps` (512²) / `2.18 fps` (720²), consumes `1.12 s` audio chunks + `8 s` bidirectional `wav2vec2`, exhibits severe blink stalls (`680–1,240 ms`), missed bilabial contacts (3/8 open), `−40 ms` lip lag, dead-ahead gaze, weak yaw/roll, and wall shimmer. `lid_recovery` failed strict defaults twice, required relaxing `seam_p95` `32 → 56` (actual `55.2`), used future frames (`+1.4 s`), and froze donor frame `57` for 7 consecutive frames (`diagnostics.json:250–266`) |
| **Proposed Distillation & R3–R6 Stack** | [`V3_ONE_AVATAR_PLAN.md`](../../../V3_ONE_AVATAR_PLAN.md), [`BRANCHED_PERFORMANCE.md`](../../../docs/v3/BRANCHED_PERFORMANCE.md), [`FLEX1_CALL.md`](../../../docs/v3/FLEX1_CALL.md) | Conceptually sound goals: fixed-identity reuse, ≤80 ms causal horizon, delivered-history repair, blinded listening/overlap ablations | **0% implemented** for R3 retrieval (`motion/build_index.py`, `search.py`), R4 LiveKit/NVENC (`media/clock`, `media/publisher`, `web/playout.ts`), R5 dialogue (`dialogue/recognize.py`, `floor.py`, `actor.py`, `history.py`, `behavior/director.py`), and the proposed `BRANCHED_PERFORMANCE` / `FLEX1_CALL` expression-residual distillation trainer. Two-frame hidden FFmpeg NVENC buffer (`+65 ms`, `COLOAD.md`) unresolved |

### 2.2 History of Prior Failures: The Unbroken Pattern

Reviewing [`v3/STATUS.md`](../../../v3/STATUS.md) chronologically reveals a striking structural pattern across **seven successive visual iterations** on `banana01-gemini-v1`:

1. **R1 initial LivePortrait** → facial seam cut across moving cheek/mouth; reversed yaw sign; unnatural motion.
2. **R1 `rotation_final`** → fixed cheek seam (`0.48 px` nose-relative error) and yaw sign, but introduced the `plate-720` vs `master-720` wall halo; user still found voiced pilot motion unnatural (`voiced_pilot`, `directed_b`, `expressive_b`).
3. **R1 `performance` (Nora motion transfer)** → user selected Nora as target; handed LivePortrait Nora's exact 36.6 s motion; **still rejected** by user due to blurred teeth, rubber cheeks, compressed roll/yaw, wall halo, and pasted torso.
4. **R1 `UIKA` & `FLEX-1` Phase A** → solved 3D head rotation and wall halo; FLEX-1 won provisional expressive comparison over UIKA (which has static canonical Gaussians and soft blink creases).
5. **R1 `FLEX-1` full-shot `call_probe/detail`** → added brow calibration, gaze, Nora pose/placement, neck anchor, and 75-step DC color sharpening; **user still rejected it** (soft lower teeth, glassy SH0 eyes, porcelain cheeks, frozen collar).
6. **R1 `FlashHead Pro` offline takes** → user preferred `b_77_512` overall appearance over FLEX-1, immediately flagged temporal eye instability (`f59–75` 680 ms stall, `f252–253` iris smear).
7. **R1 `ocular` + `eye_surface` + `lid_recovery`** → 3 iterations of offline eye patching still left heavy lids elsewhere (`f50`, `f225`, `f275`), froze donor frame `57` × 7, needed future frames and relaxed seam gates, and **cannot run live**.

**Diagnosis of the pattern:** Every time the project improved *motion* on a weak renderer (`LP_NoraTransfer`, `FLEX1_CallDetail`), renderer/single-still defects broke the illusion. Every time the project improved *texture* with a full-frame diffusion model (`FlashHead Pro`), temporal/causal/acting/eyelid defects broke the illusion and throughput collapsed `6×–14×` below real time. The proposed bridge (`BRANCHED_PERFORMANCE.md` + `FLEX1_CALL.md` distillation) assumes FlashHead Pro can supply *both* Nora-level acting and clean pixel targets for a fast 3DGS student — an assumption we falsify quantitatively in §4.

---

## 3. Fresh Verification of Nuance Labs, Nuplex / Tuplex, Emma & Nora — Plus Rival Architectural Explanations

### Public evidence and attribution

The consolidated [Nuplex evidence review](NUPLEX_EVIDENCE.md) replaces the duplicate vendor summaries and transcripts in this notebook. Nora names the family. The published Nuplex 1.0 benchmark describes Emma. The alternate models below are hypotheses.

### 3.2 Strictly Undisclosed / Unknown Details

From all public primary sources inspected on 29 December 2026, the following remain **strictly unknown** (must NOT be guessed or attributed as fact):
- Exact model architecture, parameter count, token rates, and neural audio/video codec.
- Exact image renderer (2D neural warp, 3DGS / Codec-Avatar-style volumetric decoder, causal video diffusion, or hybrid).
- Exact studio capture setup (single-camera vs. multi-view rig, lighting dome, hours filmed per actress).
- Server hardware, GPU model/count per concurrent stream, batching, internal queue/lookahead depth, cancellation protocol, and measured client-to-client p50/p95/p99 latency.
- Native WebRTC resolution/FPS in live calls (public docs abstract adaptive WebRTC track constraints; our local clip is a 528×480, 25 fps, 154 kbps social/video re-encode).

### 3.3 Competing Mechanistic Explanations of Nuplex / Nora

| Hypothesis | Proposed mechanism | Evidence FOR | Evidence AGAINST / Tension | Distinguishing observations (how to tell apart) |
|---|---|---|---|---|
| **H1: Monolithic Joint Audiovisual Token LM + Neural Video Decoder** | Single full-duplex transformer predicting interleaved user-in / avatar-out audio+visual tokens (Moshi / Joi-1 / AURA lineage) decoded directly to pixels on datacenter GPU(s) | Literal reading of Nuance's *"next audiovisual token prediction"* and *"single full-duplex audiovisual foundation model"*; seamless coupling of vocal comedic timing with brow/cheek/shoulder motion; $60M funding + NVIDIA backing consistent with heavy H100/B200 training/serving | Emma blog says LLM is **replaceable in principle** and API exposes `system_prompt` + `delegation` tools; the **"kaboom" Spanish-switch 30–45 s freeze** looks like a semantic/text LLM drifting out-of-distribution into an English-only downstream audiovisual generator/codec rather than a purely unified token stream; `0.000` background MAD on static backdrop suggests clean foreground/studio invariance harder for unconstrained pixel tokenizers | Test rapid unseen multi-language / numeric / code-switching prompts + abrupt mid-syllable barge-in: a pure unified audiovisual LM degrades jointly in audio+video without a 30 s pipeline deadlock and cannot swap external text LLMs cleanly without re-training |
| **H2: Duplex Interaction/Speech-Motion LM ("Thinker-Talker") + Person-Specific Neural Avatar / Volumetric Decoder** | Replaceable reasoning LLM + full-duplex speech-and-motion backbone (predicting audio + dense expression/pose/latent appearance codes concurrently from both sides, analogous to FacePlex/AVTR-1) driving a **person-specific neural portrait / 3DGS / Codec-Avatar renderer** trained on hours of studio capture of each actress | Directly aligns with founders' exact Apple lineage (**Edward Zhang** graphics/avatars, **Karren Yang** audio-visual synthesis); explains **why "a lot, a lot of filming with a very talented actress"** is needed *per persona* (Emma, Nora, Mira — zero user-uploaded faces allowed!); explains `0.000` background shimmer, rock-solid identity, crisp upper+lower teeth/tongue/creases, replaceable LLM/`system_prompt`/`delegation`, AND why a Spanish LLM slip choked the English-only speech/motion/avatar frontend | Nuance marketing contrasts itself sharply against "cascaded" pipelines; a strictly parametric FLAME-only renderer typically shows residual collar/hair/earring stiffness unless the person-specific decoder operates in dense latent/neural-texture space (like Meta Codec Avatars or volumetric neural radiance/splat fields with dynamic appearance) | Inspect extreme head turns (`>25°`), hands/hair/earrings crossing jawline, and long-call identity drift: a person-specific 3D/neural-texture renderer shows zero identity drift and physically consistent earring/neck parallax, whereas 2D warpers stretch and pure video diffusion flickers micro-textures |
| **H3: Full-Duplex Audio Model + Low-Latency Per-Actress Distilled Causal Video Diffusion** | Duplex audio-in/audio-out model (or Thinker-Talker) driving a heavily actress-fine-tuned causal/streaming video diffusion student (analogous to `arXiv:2612.18661` or FlashHead-class DiT running on H100/H200 TensorRT) | Explains natural hair wisps, earring swing, soft t-shirt fabric folds, dynamic forehead/nasolabial creases, and why extensive per-actress studio video is required; fits 25 fps native cadence of the Nora clip | Public character-specific distilled video diffusion (`2612.18661`) still requires **600 ms** audio lookahead and H200 INT8 for `416×720`; pure diffusion struggles with `0.000` static background MAD without matting/compositing; abrupt mid-word interruptions cause either chunk lag or visual pops unless using frame-level rolling flow matching | Measure exact barge-in visual cutoff latency (caller onset → avatar mouth stop) and inspect fine hair/earring consistency across 5+ minutes: chunked video diffusion exhibits periodic chunk-boundary cadence/texture jumps and >300 ms visual stop lag, whereas per-frame neural/volumetric decoders stop within 1–2 frames |

**Audit takeaway from H1–H3:** Crucially, **ALL THREE** credible explanations of Nora share two decisive ingredients that our current V3 build lacks: **(1) rich, multi-state/multi-hour identity-specific visual & performance data** (not one closed-mouth frontal still), and **(2) a genuine full-duplex/dyadic behavioral & prosodic signal** driving upper face, gaze, posture, and anticipatory articulation together (not an offline 1.12 s-chunk single-speaker diffusion teacher).

---

## 4. Quantitative Local CPU Comparison: Nora vs. Representative V3 Outputs

All measurements below were executed strictly read-only on CPU (`CUDA_VISIBLE_DEVICES=""`, `LIBGL_ALWAYS_SOFTWARE=1`, MediaPipe Face Landmarker `0.10.33` `Delegate.CPU`, verified SHA-256 `64184e229b26...`, `0` detection failures across all `4,462` video frames analyzed).

### 4.1 Codec, Resolution, Framing & Edit-Continuity Control (`ffprobe` + Frame-Diff Audit)

| Clip | Native Res & PixFmt | FPS | Frames / Dur | Video Bitrate | Audio | Speech Frac | Native Canthus / Face H (`%H`) | Max / p99 Adj-Frame MAD | Continuity / Provenance |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| **`Nora_Ref`** | `528×480` `yuv420p` | 25 | `915` / `36.60 s` | **154 kbps** | AAC 44.1k 2ch | `0.769` | `102.3` / `192.5 px` (`40.1%`) | `3.75` / `2.26` | **Zero jump cuts** (uncut selected scripted take; watermark + subtitles burned in) |
| **`LP_NoraTransfer`** | `1280×720` `yuv420p` | 30 | `1,098` / `36.60 s` | 2,543 kbps | AAC 48k 2ch | `0.764` | `182.5` / `327.9 px` (`45.5%`) | `4.09` / `3.69` | Offline LivePortrait driven by Nora's extracted motion (oracle-motion probe) |
| **`LP_VoiceB`** | `1280×720` `yuv420p` | 30 | `368` / `12.27 s` | 2,485 kbps | AAC 48k 1ch | `0.704` | `184.1` / `331.4 px` (`46.0%`) | `3.12` / `2.79` | Offline LivePortrait + Voice B + Nora upper-face/pose slices |
| **`FLEX1_CallDetail`** | `1280×720` `yuv420p` | 30 | `368` / `12.27 s` | 1,344 kbps | AAC 48k 1ch | `0.704` | `184.6` / `333.4 px` (`46.3%`) | `2.57` / `2.38` | Offline FLEX-1 + Voice B + Nora pose/placement + 75-step DC color fit |
| **`FLEX1_CallBase`** | `1280×720` `yuv420p` | 30 | `368` / `12.27 s` | 748 kbps | AAC 48k 1ch | `0.704` | `183.9` / `336.3 px` (`46.7%`) | `0.99` / `0.61` | Offline FLEX-1 + Voice B without Nora pose/brow calibration |
| **`FlashHead_B77`** | `512×512` `yuv420p` | 25 | `307` / `12.28 s` | 1,954 kbps | AAC 48k 1ch | `0.707` | `132.1` / `236.1 px` (`46.1%`) | `4.97` / `4.45` | Offline FlashHead Pro 1.3B teacher, seed 77 (`4.90 fps` GPU) |
| **`FlashHead_B42`** | `512×512` `yuv420p` | 25 | `307` / `12.28 s` | 1,991 kbps | AAC 48k 1ch | `0.707` | `132.0` / `236.8 px` (`46.3%`) | `4.83` / `4.20` | Offline FlashHead Pro 1.3B teacher, seed 42 |
| **`FlashHead_B77_LidRec`** | `512×512` `yuv420p` | 25 | `307` / `12.28 s` | 1,853 kbps | AAC 48k 1ch | `0.707` | `131.9` / `235.9 px` (`46.1%`) | `5.03` / `4.51` | Offline FlashHead B77 + `lid_recovery v2 (p56)` + `eye_surface selective` |
| **`FlashHead_Aud77`** | `512×512` `yuv420p` | 25 | `469` / `18.76 s` | 1,904 kbps | AAC 48k 1ch | `0.680` | `132.5` / `235.0 px` (`45.9%`) | `2.96` / `2.45` | Offline FlashHead Pro on 5-line reference-voice audition (`4.81 fps`) |
| **`LiveScaffold_Paired01`** | `1280×720` `yuvj420p` | 30 | `205` / `6.83 s` | 2,174 kbps | AAC 48k 1ch | `0.483` | `186.4` / `327.6 px` (`45.5%`) | `0.68` / `0.59` | **Actual live causal run** (`17.1/22.3 fps` live; nominal 30 fps mux hides stalls) |
| **`LP_VoicedPilot`** | `1280×720` `yuv420p` | 30 | `192` / `6.40 s` | 5,673 kbps | AAC 48k 1ch | `0.401` | `185.5` / `325.4 px` (`45.2%`) | `1.55` / `1.15` | Offline LivePortrait hand-aligned articulation (`articulation_s14.wav`) |

**Key codec control finding:** Our local V3 clips carry **5× to 37× higher video bitrate** (`748–5,673 kbps`) and **1.3× to 1.8× larger native face scale** (`132–186 px` vs `102.3 px` canthus span) than the Nora reference clip (`154 kbps`). Any visual victory by Nora therefore occurs **despite** severe codec and resolution handicaps on the Nora clip.

### 4.2 Expressive Motion, Articulation, Ocular & Timing Comparison (Controlled for Duration & Speech Activity)

To eliminate duration bias (`36.6 s` vs `12.27 s`), rows marked `12s-win` report the **median [IQR]** across **25 sliding 12.27 s windows** (step 1 s) on `Nora_Ref` and `LP_NoraTransfer`, and 7 windows on `FlashHead_Aud77`. Bracketed `[lo, hi]` on `Yaw`, `Gap95`, and `Brow` are **500-draw 1-second moving-block bootstrap 95% CIs**. Distances are normalized by per-frame outer canthus span (`33–263`); blink runs use **personal baseline normalization** (`<45%` of each subject's own 75th-percentile open aperture `lid_p75`, controlling for anatomical eye-shape differences between Brinda Dixit `0.1167` and `banana01` `0.104–0.118`). Audio-lip lead is peak cross-correlation lag of `lip_gap(t)` vs `audio_rms(t+k)` (`+ms` = lips **lead** sound; `−ms` = lips **lag** sound).

| Clip | Yaw ° `p95-p05` [95% CI] | Roll ° `p95-p05` | Pitch ° `p95-p05` | Lip Gap `p95` (Speech) [95% CI] | Brow Span [95% CI] / Asym `p95` | Gaze X Span | Duchenne `r(mw,-lid)` | Blink Max (ms) / Rate `/min` | Audio-Lip `r` / Lead (ms) | Torso MAD `/s` | BG MAD `/f` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Nora_Ref` (full 36.6 s)** | `13.74` [11.1, 17.4] | `13.94` | `8.50` | `0.240` (`0.238`) [.223, .277] | `0.104` [.064, .118] / **`0.026`** | **`0.172`** | **`+0.400`** | `880`* / `27.9` | `0.211` / **`+40.0`** | **`99.6`** | **`0.000`** |
| **`Nora_Ref` (`12s-win` med [IQR])** | **`11.93`** [11.7, 14.8] | **`13.98`** [13.8, 16.2] | **`8.19`** [7.3, 8.7] | **`0.227`** [.218, .269] | **`0.098`** [.088, .112] | — | — | — | — | — | — |
| **`LP_NoraTransfer` (full 36.6 s)** | `10.36` [9.0, 12.3] | `8.89` | `7.61` | `0.201` (`0.200`) [.183, .241] | `0.084` [.065, .095] / `0.015` | `0.150` | `+0.364` | `800`* / `18.0` | `0.194` / `+33.3` | `92.0` | `0.000` |
| **`LP_NoraTransfer` (`12s-win` med)** | `10.09` [8.7, 10.7] | `8.88` [8.8, 9.2] | `6.67` [6.5, 8.0] | `0.184` [.172, .222] | `0.080` [.067, .087] | — | — | — | — | — | — |
| **`LP_VoiceB` (12.27 s)** | `7.78` [4.6, 11.8] | `5.98` | `7.38` | `0.136` (`0.147`) [.126, .163] | `0.087` [.060, .091] / `0.018` | `0.118` | `+0.256` | `467` / `24.5` | `0.711` / `0.0` | `75.8` | `0.006` |
| **`FLEX1_CallDetail` (12.27 s)** | `7.59` [4.6, 11.6] | `5.52` | `6.38` | `0.177` (`0.187`) [.170, .192] | `0.093` [.069, .112] / `0.012` | `0.034` | `+0.647`† | `133` / `14.7` | `0.655` / `+33.3` | `75.8` | `0.001` |
| **`FLEX1_CallBase` (12.27 s)** | `3.25` [1.4, 4.2] | `2.88` | `2.05` | `0.189` (`0.198`) [.172, .200] | `0.032` [.025, .046] / `0.007` | `0.036` | `+0.706`† | `133` / `14.7` | `0.654` / `+33.3` | `61.2` | `0.002` |
| **`FlashHead_B77` (12.28 s)** | **`3.00`** [1.3, 4.9] | **`2.82`** | `5.10` | `0.132` (`0.148`) [.114, .164] | `0.055` [.048, .062] / `0.013` | **`0.026`** | **`+0.043`** | **`680`** / **`44.0`** | `0.467` / **`−40.0`** | `71.2` | **`0.823`** |
| **`FlashHead_B42` (12.28 s)** | `6.09` [2.6, 6.8] | `3.67` | `4.01` | `0.137` (`0.143`) [.118, .160] | `0.044` [.038, .050] / `0.012` | **`0.038`** | **`+0.006`** | **`800`** / **`39.1`** | `0.514` / **`−40.0`** | `68.8` | **`0.796`** |
| **`FlashHead_B77_LidRec` (12.28 s)** | `2.93` [1.4, 4.9] | `2.76` | `4.83` | `0.133` (`0.148`) [.114, .161] | `0.055` [.046, .061] / `0.014` | **`0.027`** | **`+0.035`** | `240`‡ / **`44.0`** | `0.465` / **`−40.0`** | `71.7` | **`0.962`** |
| **`FlashHead_Aud77` (`12s-win`)** | **`1.34`** [1.3, 1.4] | **`1.28`** | `4.78` | `0.102` (`0.103`) [.091, .105] | `0.044` [.039, .051] / `0.012` | **`0.028`** | **`+0.100`** | **`1,240`** / **`44.8`** | `0.333` / **`−40.0`** | `54.6` | **`0.652`** |
| **`LiveScaffold_Paired01` (6.83 s)** | **`1.38`** [0.8, 1.7] | **`0.86`** | `2.23` | `0.072` (`0.078`) [.065, .078] | `0.017` [.014, .022] / `0.007` | **`0.019`** | `+0.291` | `167` / `17.6` | `0.781` / **`−33.3`** | `49.9` | `0.000` |
| **`LP_VoicedPilot` (6.40 s)** | `8.31` [3.3, 8.8] | `1.46` | `3.95` | `0.076` (`0.084`) [.037, .080] | `0.014` [.010, .021] / `0.008` | `0.028` | `+0.254` | `67` / `37.5` | `0.756` / `−33.3` | `56.2` | `0.000` |

*\*Nora's 880 ms eye closure is a deliberate comedic deadpan close at ~21.5 s ("a lot of filming"), whereas FlashHead's 680–1,240 ms closures occur mid-speech with droopy lid stalls and excessive 39–45 blinks/min. †FLEX-1's high `duchenne_r` comes from a single NeRSemble smile vector (`EMO-1-shout+laugh`) that hard-couples lid closure to mouth width (`call_probe.py:216`). ‡`LidRec` cut max closure from `680 → 240 ms` only by pasting future donor frames `+1.4 s` ahead and repeating frame `57` seven times.*

### 4.3 Matched Face-Scale (`90 px` Canthus) & Codec-Matched (`154 kbps`) Sharpness, Teeth Contrast, and Wall-Halo Audit

Every clip was warped to an identical `90 px` canthus span inside a `256×256` canonical crop (`INTER_AREA` downscale across 100% of V3 frames [`127–186 px` native] and >98% of `Nora_Ref` frames [`102.3 px` median]; only extreme-yaw `Nora_Ref` frames dip to `88.1 px`, a max `1.02×` linear adjustment). Separately, three V3 clips were transcoded in RAM through FFmpeg to Nora's exact `528×480 @ 25 fps, 154 kbps` H.264 profile to isolate compression effects.

| Clip | Condition | Face LapVar | Eye LapVar | Cheek LapVar | Open-Mouth LapVar (`n`) | Inner-Mouth `p10 / p90 / Δ` | Bright Teeth Frac (`>140`) | Eye Specular Proxy | Wall-Ring MAE / p95 (`biasRGB` vs `plate-720`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Nora_Ref`** | Native `154 kbps` | `706.8` | `1,704.9` | `36.5` | `1,696.6` (`125`) | `77.0 / 166.0 / 87.0` | **`0.283`** | `34.0` | N/A (uniform studio gray, `BG MAD 0.000`) |
| **`LP_NoraTransfer`** | Native `2,543 kbps` | `2,466.3` | `4,991.9` | `430.9` | `5,414.9` (`103`) | `25.0 / 146.0 / 119.0` | `0.130` | `119.0` | **`14.03 / 54.0`** (`[-15.0, -13.8, -13.3]`) |
| **`FLEX1_CallDetail`** | Native `1,344 kbps` | `1,428.6` | `2,653.5` | `170.4` | `2,818.8` (`113`) | `26.4 / 140.5 / 113.1` | **`0.101`** | `122.0` | **`2.90 / 4.0`** (`[-2.9, -2.7, -2.8]`) |
| **`FlashHead_B77`** | Native `1,954 kbps` | `1,875.1` | `4,070.4` | `248.2` | `4,487.0` (`54`) | `23.5 / 157.8 / 131.5` | `0.167` | `117.0` | N/A (`512²` uncomposited; `BG MAD 0.823`) |
| **`LiveScaffold_Paired01`** | Native `2,174 kbps` | `3,110.0` | `7,064.1` | `773.2` | `3,387.2` (`3`) | `23.6 / 110.4 / 86.8` | **`0.009`** | `122.0` | **`7.93 / 17.0`** (`[-8.6, -7.7, -7.3]`) |
| **`LP_NoraTransfer`** | **Codec-matched `154 kbps`** | `1,439.0` | `2,829.9` | — | `4,068.9` | `Δ = 133.0` | `0.212` | — | — |
| **`FLEX1_CallDetail`** | **Codec-matched `154 kbps`** | `907.7` | `1,668.3` | — | `1,578.2` | `Δ = 109.0` | **`0.089`** | — | — |
| **`FlashHead_B77`** | **Codec-matched `154 kbps`** | `1,271.5` | `2,911.9` | — | `2,851.3` | `Δ = 123.6` | `0.129` | — | — |
| **`master-720.png`** | Uncompressed PNG | `2,456.5`* | `5,193.4`* | `1,763.9`* | closed mouth | — | — | — | **`7.98 / 14.0`** (`[-9.0, -7.6, -6.9]`, outer wall `7.04`) |

*\*`master-720.png` measured at `110 px` canthus scale.*

**Two forensic surprises from this controlled comparison:**
1. **Nora is NOT winning on raw pixel sharpness.** Even after matching both face scale (`90 px`) AND codec (`528×480 @ 154 kbps`), Nora has *lower* skin Laplacian variance (`706.8`) than all three V3 pipelines (`907.7–1,439.0`). Nora wins perceptually on **visible oral/dental anatomy** (`teeth > 140 = 0.283` vs `0.089–0.167` — **2×–3× more genuine dental luminance structure**), **dynamic creases/folds** (nasolabial, forehead, lower-lid orbicularis), **coherent neck/shoulder movement** (`99.6 u8/s`), **gaze/roll/brow range**, and **+40 ms anticipatory lip timing**.
2. **The LivePortrait wall halo is an asset-pack bug (`plate-720.png` exposure shift).** `master-720.png` itself differs from `plate-720.png` by `−9.0 / −7.6 / −6.9` RGB on the static wall (Gemini still vs. GPT-Image inpainted plate). Blending LivePortrait's opaque crop over `plate-720.png` creates a `7.93–14.03 MAE` (`54 p95`) halo ring visible in every frame of `LP_NoraTransfer` and `LiveScaffold_Paired01`. `FLEX-1`'s genuine 3DGS alpha eliminates it (`2.90 MAE`).

### 4.4 Empirical Falsification of the `BRANCHED_PERFORMANCE.md` Counterfactual Disentanglement Assumption

We ran CPU MediaPipe across all 6 active arms (`continue`, `controlled_stop`, `different_suffix` × `matched`, `alt_noise`) of `v3/artifacts/forks/counterfactual_b_probe/seed_77_bg2/cutoff_s126720_f66` (local only) (branch boundary `f56`, cutoff `f66 = 2.64 s`, permitted causal lead `f64–65 = 80 ms`, identical-replay error `0.0` bit-exact):

| Facial channel | **Pre-80 ms (`f56–63`, −400 to −120 ms)**: `RMS_stop` / `RMS_diff` / `RMS_noise` → `w = S/(S+N)` | **Permitted lead (`f64–65`, −80 to −40 ms)**: `RMS_stop` / `RMS_diff` / `RMS_noise` → `w` | **Post-cutoff (`f66–83`, 0 to +680 ms)**: `RMS_stop` / `RMS_diff` / `RMS_noise` → `w` |
|---|---|---|---|
| **`lip_gap`** | `0.0095 / 0.0137 / 0.0070` → **`w = 0.738`** (acausal leak!) | `0.0589 / 0.0892 / 0.0074` → **`w = 0.990`** | `0.0735 / 0.0628 / 0.0096` → **`w = 0.981`** |
| **`mouth_w`** | `0.0170 / 0.0160 / 0.0133` → `w = 0.605` | `0.0338 / 0.0749 / 0.0204` → `w = 0.890` | `0.0334 / 0.0405 / 0.0090` → `w = 0.944` |
| **`lid`** | `0.0094 / 0.0238 / 0.0189` → `w = 0.478` | `0.0428 / 0.0837 / 0.0349` → `w = 0.784` | `0.0498 / 0.0577 / 0.0380` → **`w = 0.669`** (entangled!) |
| **`brow`** | `0.0070 / 0.0087 / 0.0103` → `w = 0.374` | `0.0112 / 0.0256 / 0.0136` → `w = 0.679` | `0.0174 / 0.0261 / 0.0149` → **`w = 0.688`** (entangled!) |
| **`yaw` (°)** | `0.314 / 0.305 / 0.240` → `w = 0.625` | `0.575 / 0.620 / 0.575` → `w = 0.520` | `0.351 / 0.239 / 0.220` → **`w = 0.650`** |
| **`pitch` (°)** | `0.432 / 1.082 / 0.659` → `w = 0.610` | `0.973 / 2.227 / 1.202` → `w = 0.672` | `1.545 / 1.449 / 0.408` → **`w = 0.931`** |
| **`roll` (°)** | `0.215 / 0.235 / 0.175` → `w = 0.624` | `0.450 / 0.272 / 0.426` → `w = 0.433` | `0.472 / 0.791 / 0.381` → **`w = 0.745`** |
| **`gaze_x`** | `0.0089 / 0.0102 / 0.0106` → `w = 0.447` | `0.0124 / 0.0088 / 0.0091` → `w = 0.584` | `0.0066 / 0.0104 / 0.0088` → `w = 0.498` |

**Three decisive findings from the counterfactual fork data:**
1. **Substantial acausal leakage before −80 ms:** Because `wav2vec2-base-960h` applies bidirectional self-attention + whole-window `do_normalize=True` across 8 s AND FlashHead Pro's DiT attends bidirectionally across 33 frames (`1.32 s`), changing speech at `f66` measurably mutates pixels starting at `f56` (**400 ms early**, `max_abs_rgb = 84 → 152` on stop, `199` on different suffix) and gives `lip_gap` `w = 0.738` BEFORE the 80 ms boundary.
2. **80 ms lookahead IS sufficient for anticipatory bilabial closure:** At `f64–65` (`−80/−40 ms`), `continue` closes the lips (`0.0027`, `0.0027`) ahead of the `f66–67` plosive while `controlled_stop` stays open (`0.0669`, `0.0503`), giving `w = 0.990`. This confirms the V3 ≤80 ms causal horizon is physically well-placed for oral coarticulation.
3. **The 680 ms B77 blink stall is a speech×noise entanglement defect, breaking `w = S/(S+N)`:** At `f66–74`, `continue__matched` keeps eyes shut (`lid = 0.004–0.010`) for 680 ms, while **both** `controlled_stop__matched` (`lid` pops open to `0.059 → 0.107` immediately at `f66`!) **and** `continue__alt_noise` (`lid` opens to `0.047 → 0.104` at `f67`!) reopen normally. Consequently, `BRANCHED_PERFORMANCE.md`'s formula assigns `w = 0.669` to eyelids and `0.688` to brows — which would wrongly surrender upper-face/eyelid control to outgoing speech audio!

### 4.5 Explicit Confound Controls & Uncertainty Budget

Every quantitative gap above must be interpreted under five explicit confounds and uncertainties:
1. **Script & Prosody Confound (MAJOR):** Nora delivers a rehearsed comedic monologue (*"Not first, which is fine, I'm fine..."*, *"a lot, like a lot, a lot"*) written specifically to showcase ironic pauses, smiles, and deadpan eye closures. Voice B (*"We could meet near the north entrance—actually, no..."*) is calmer, and `paired01` uses a flat synthetic technical voice. Even so, `LP_NoraTransfer` controls for script **100% identically** (same soundtrack and motion) and STILL fails visually, while `FlashHead_Aud77` across five varied emotional lines drops to `yaw 1.34° / roll 1.28° / gaze_x 0.028` — confirming the acting gap is **not** merely a script artifact.
2. **Demographics, Anatomy & Lighting Confound (MODERATE):** Brinda Dixit has a different resting eye aperture (`0.1167` vs `0.1042` on `banana01`), fuller front fill lighting (`eye_spec 34` vs `117–122`), earrings/necklace that accentuate head motion, and a flat medium-gray studio backdrop vs. `banana01`'s side-lit textured room. Normalizing distances by outer canthus span and blinks by personal `lid_p75` mitigates geometry scale but cannot equate lighting or facial-hair/skin reflectance.
3. **Codec & Resolution Confound (CONTROLLED):** Controlled explicitly via `90 px` zero-upscale crops and in-memory `528×480 @ 154 kbps` transcoding (§4.3).
4. **Causality & Editing Confound (UNKNOWN ON NORA):** Zero jump cuts exist inside the 36.6 s Nora clip (`max_adj_frame_mad = 3.75`), but Nora's script confirms multi-take selection of a scripted prompt. Live response latency, interruption cutoff, and listening behavior of Nuplex are **unmeasured** by this clip.
5. **Detector & Small-Sample Uncertainty:** MediaPipe 2D landmark jitter is `~0.5–1.5 px` (`~0.004–0.012` canthus units), 25 vs. 30 fps quantizes audio-lip cross-correlation lag to `±20 ms / ±16.7 ms` (so Nora `+40 ms` vs FlashHead `−40 ms` = `80 ± 28 ms` phase separation — statistically robust), and local V3 cohorts cover `N = 1` identity and `1–5` clips per condition (1-second block-bootstrap CIs remain wide on single 12 s takes, e.g. `FlashHead_B77` yaw `[1.31°, 4.92°]`, yet still completely disjoint from Nora's 12 s window IQR `[11.65°, 14.80°]`).

---

## 5. Four Independent Ceiling Evaluations

To isolate *what* actually limits convergence to Nora, we hold three system axes fixed and relax one axis to its theoretical optimum at a time — grounded wherever possible in already-measured empirical probes from this repository.

### 5.1 Ceiling A: Perfect Source Portrait (Keeping Current Renderers, Motion & 16 GB Runtime)

- **What changes if we replace `banana01-gemini-v1` with an ideal studio-lit, razor-sharp, multi-view / multi-expression source pack + exposure-matched clean room plate?**
  - **Immediate gains:** Matching `plate-720.png` to the portrait's wall luminance (`<1.0 MAE` vs current `−9.0 RGB` bias) eliminates the `14.03 MAE / 54 p95` wall halo in LivePortrait instantly. Supplying true same-identity views of upper/lower teeth, tongue, closed eyelids, and `±25°` turns gives 3DGS fitters (`FLEX-1` multi-view batch fitting, `UIKA --extra-ref`, or an explicit oral/eye rig) actual ground-truth anatomy instead of hallucinated mush.
  - **What STILL fails hard:**
    1. `LivePortrait` still downsamples the crop `512 → 256` (`render.py:555`), compresses identity into a `64×64×16` volume driven by `21×3` sparse keypoints, consumes `25.5 ms` isolated (`79%` SM), and collapses to `17.75 fps` under `dots` TTS co-load.
    2. Stock `FLEX-1` still uses degree-0 SH (glassy static catchlights), runs `23.2 ms` isolated in 720p FP32 (busting co-load), and still suffers `anchor_neck` rigid collar coupling.
    3. `v3/live_motion` still has 0 ms lookahead (`−33 ms` lip lag), `gap_p95 = 0.078`, zero caller listening, and `1.38°` yaw.
    4. Even on `FlashHead Pro`, changing the source still cannot remove its 1.12 s chunking, 4.90 fps speed, or bidirectional future leakage.
- **Ceiling A Verdict:** A better single still helps ~10–15% (halo + static likeness); a **curated multi-expression/multi-angle reference pack** is a *necessary prerequisite* to fix dental/lid/side-view anatomy, but **cannot alone reach Nora** under current renderers or drivers.
- **Explicit Separation — Single Still vs. Recoverable From Still vs. Emergent Only in Motion:**
  - *Shortcomings inherent to a single closed-mouth frontal still (`master-720.png`):* Missing upper/lower dental geometry, tongue/palate shading, closed-eyelid fold albedo, side-profile ear/jaw/hair depth, and dynamic expression wrinkles (`plate-720.png`'s `−9 RGB` exposure shift is an avoidable asset-pack defect, not an intrinsic still limit).
  - *Recoverable from a single still alone (using strong 3D priors):* Neutral facial geometry, static frontal skin albedo, approximate canonical head shape for moderate turns (`±15°`), and clean alpha separation over a matched room plate.
  - *Emergent only in motion (unrecoverable from any single still):* Anticipatory bilabial/labiodental coarticulation (`+40 ms`), view-dependent corneal catchlights during gaze shifts, nasolabial/forehead dynamic creases, Duchenne lower-lid orbicularis coupling, decoupled collar/neck/shoulder follow-through, and partner-contingent conversational beat timing & listening presence.

### 5.2 Ceiling B: Perfect Motion (Empirically Tested via `LP_NoraTransfer` & `FLEX1_CallDetail`)

We do **not** have to speculate about the perfect-motion ceiling — the repository already executed two empirical oracle-motion probes:

1. **`LP_NoraTransfer` (`v3/artifacts/performance/reference/take.mp4`):** LivePortrait driven by Nora's own exact 36.6 s extracted performance.
   - **Measured degradation despite oracle motion:** Yaw compressed `13.74° → 10.36°` (`12s-win` `11.93° → 10.09°`); roll compressed `13.94° → 8.89°` (`−36%`, capped by `manifest.json` `±5°` + `tanh` limit); brow asymmetry cut `−41%` (`0.0259 → 0.0154`); blink rate dropped `27.9 → 18.0/min`; lateral eye-midpoint shift **overshot by +23%** (`0.506 → 0.624`, causing head-floating); open-mouth bright dental fraction stayed less than half of Nora (`0.130` vs `0.283`); dynamic forehead/nasolabial folds stretched rubberily instead of creasing; and the user **explicitly rejected it**.
2. **`FLEX1_CallDetail` (`v3/artifacts/gaussian/call_probe/detail/take.mp4`):** Fitted 200-step FLEX-1 driven by Nora's pose/placement + hand-timed Voice B lips + Jacobian-fitted brows + 75-step DC color correction.
   - **Measured degradation despite oracle timing/pose:** Matched-scale face sharpness dropped from `2,457` (source) and `1,089` (`FLEX1_CallBase`) down to `865` (`110 px`) / `1,429` (`90 px`) due to `1270² → avg_pool2d(2)` + bilinear `place_subject`; `teeth > 140` dropped to **`0.101`** (`0.089` at 154 kbps); SH0 eyes looked glassy (`gaze_x_span = 0.034` vs Nora `0.172`); collar remained stiff; isolated 720p service was `23.2 ms` (no encode, no TTS); and the user **explicitly rejected it**.
- **Ceiling B Verdict:** **Empirically falsified as sufficient.** Perfect motion alone **cannot** reach Nora through LivePortrait, stock UIKA (which breaks on blink creases in `compare.png` (local only)), or current single-view SH0 FLEX-1.

### 5.3 Ceiling C: Perfect Renderer (Keeping Current Portrait, Motion/Conversation Plan & 16 GB Runtime)

Suppose we had an idealized 5 ms, artifact-free, zero-drift, photorealistic renderer with crisp teeth, wet dynamic catchlights, natural wrinkles, and coherent shoulders — while keeping the rest of the V3 stack unchanged:

- **With `v3/live_motion` (current live driver):** Fails immediately. A photorealistic actor with `1.38°` yaw, `0.86°` roll, `0.019` gaze X, `0.017` brow span, `−33 ms` lip lag, and zero response to the caller looks like an eerily photographic robot.
- **With `V3_ONE_AVATAR_PLAN.md §1.4` (PCM retrieval from MuseTalk/FlashHead) + §2.3 (6 authored trajectories):** Solves basic lip-sync on spoken words (if MuseTalk/forced alignment fixes FlashHead's `−40 ms` lag and 3/8 missed bilabials), **but** 6 recombined hand-authored trajectories cannot produce the rich, context-sensitive comedic/emotional micro-acting, asymmetric brow commentary, or nuanced listening transitions seen in Nora — AND none of R5 (`Zipformer`, `Smart Turn`, `Qwen3-4B`, `history.py`, `director.py`) exists yet.
- **With current `dots STTS` eager + CPU `Qwen3-4B` on 16 GB / 6-core Ryzen 7600X:** Even a 5 ms renderer still faces `~865–1,400 ms` warm turn latency (§7.3) because LLM prefill/decode + `dots` first useful 160 ms PCM (`317–668 ms` isolated/paced, `509–652 ms` co-loaded) dominate conversational responsiveness!
- **Ceiling C Verdict:** Necessary, **not sufficient**. A perfect renderer exposes the missing dyadic acting/listening brain and the CPU-LLM + TTS turn-latency wall.

### 5.4 Ceiling D: Unlimited Runtime (Removing 16 GB, 25 ms & 80 ms Constraints — Keeping Current Single Still & Open Models)

Suppose we ran `SoulX-FlashHead Pro` (or a multi-GPU cluster) with unlimited VRAM, unlimited latency, and offline future context on `master-720.png`:

- **Measured failure on the repo's own `FlashHead Pro` clips (`B77`, `B42`, `Aud77`, `Warm720`):**
  - Even with 1.12 s future audio chunks, 8 s bidirectional `wav2vec2`, and zero speed cap, FlashHead Pro produces **2×–9× smaller yaw** (`1.34°–6.09°` vs Nora `11.93°`), **4×–12× smaller roll** (`1.15°–3.67°` vs `13.98°`), **5×–6.5× smaller gaze X** (`0.026–0.038` vs `0.172`), **zero Duchenne coupling** (`r = 0.006–0.100` vs `0.400`), **`−40 ms` audio-lip lag** (vs `+40 ms` lead), **3/8 open bilabial contacts** (`0.059–0.116`), **680–1,240 ms blink stalls** at `39–45 blinks/min` (persisting even at `720×720` in `warm_42_720/take.mp4` where 2 of 3 sampled seconds have closed eyes!), **milky/smeared irises on group boundaries** (`shifted_b_77_252_probe/eyes.png` (local only)), and **0.65–0.96 MAD/frame wall shimmer**.
  - **What about heavier offline video teachers (`LongCat-Video-Avatar 1.6`, `Vidu S3`, `AURA 5B`, `SenseNova-Realita`)?** Even with unlimited runtime, *single-speaker audio-to-video* diffusion models do not take caller audio/video or dialogue intent, cannot perform contingent listening while the caller speaks, and still suffer chunked lookahead (`~0.6–1.4 s`) that prevents interactive interruption.
- **Ceiling D Verdict:** **Unlimited compute alone STILL fails to reach Nora** using the current single still + single-speaker video teacher (`FlashHead Pro`). The bottleneck is **data/representation + dyadic behavioral supervision**, not merely desktop GPU size.

---

## 6. Irreversible Information Loss Ledger, End-to-End Survival & Preserve-vs-Discard Audit

### 6.1 Where Information Is Irreversibly Lost

| Stage / Code Location | Exact Loss Mechanism | What Is Destroyed Permanently | Recoverable Downstream? |
|---|---|---|---|
| **1. Single closed-mouth frontal still** (`master-720.png` (local only)) | Single viewpoint, closed lips (`gap 0.0012`), open eyes (`lid 0.1042`) | Upper/lower teeth geometry, tongue/palate, closed eyelid crease & lash shading, profile ear/jawline/back-hair depth, expression-induced nasolabial/forehead wrinkle albedo | **No** — any renderer must hallucinate these (causing soft teeth, speckly UIKA blinks, or flat cheeks) unless supplied via multi-state references or explicit anatomical geometry |
| **2. Plate generation mismatch** (`plate-720.png` (local only)) | Separate GPT-Image inpaint shifted wall RGB by `+7 to +9` levels vs Gemini still | Seamless foreground-to-wall luminance continuity (`7.98 MAE` at rest, `14.03 MAE / 54 p95` in motion) | **Yes (trivial fix)** — color-match `plate-720` to unmasked `master-720` wall pixels (and use true alpha-matted 3DGS) |
| **3. LivePortrait 256² downsample & 21-kp bottleneck** ([`render.py:555`](../../../v3/portrait/render.py#L555), [`manifest.json`](../../../v3/character/manifest.json)) | `512→256` (`INTER_AREA`, −75% area) → `64×64×16` canonical grid; 11–13 linear control axes | Fine eyelid/iris edges, non-linear cheek folding, asymmetric brows, independent tongue/teeth occlusion | **No** inside LivePortrait |
| **4. Pose clamp in shot contract** ([`manifest.json:38`](../../../v3/character/manifest.json#L38)) | Hard `roll ∈ [−5°, +5°]` (10° total span) | Nora's `13.94°` roll range (`13.98°` median in 12 s windows) — physically prevents expressive comedic head tilts | **Yes** — widen roll bound to `±9–10°` once 3D head + shoulder/neck rigging supports it |
| **5. FLEX-1 SH0 + supersampled bilinear warp** ([`call_probe.py:254–290`](../../../v3/flex1/call_probe.py#L254-L290)) | Degree-0 SH (`shs` constant across view angles) + `1270² → avg_pool2d(2)` + `place_subject` bilinear warp | View-dependent corneal catchlights (glassy eyes) and high-frequency skin micro-texture (`lap_face 2,457 → 865` at 110 px) | **No** without SH1+ eye/skin reflectance and native-resolution 3DGS rendering |
| **6. FlashHead Pro → Landmark → FLEX-1 distillation** ([`BRANCHED_PERFORMANCE.md`](../../../docs/v3/BRANCHED_PERFORMANCE.md), [`FLEX1_CALL.md`](../../../docs/v3/FLEX1_CALL.md)) | 25 Hz 1.12 s bidirectional chunking + 8 s bidirectional `wav2vec2` → 2D MediaPipe/FLAME tracking → 135-D control + small Gaussian residual | Loses causal temporal sharpness (`≥400 ms` pre-cutoff leak), loses non-parametric lip/crease/hair detail during landmark bottleneck, while *preserving* teacher defects (lag, missed bilabials, weak gaze/roll, speech-entangled lids) | **No** — wrong teacher and lossy supervision projection |
| **7. `v3/live_motion` 0 ms spectral heuristics** ([`acoustic.py:1–15`](../../../v3/live_motion/acoustic.py#L1-L15)) | Zero future PCM, formant/energy heuristics only, no committed-text phonetics or caller audio | Cannot anticipate bilabials before acoustic silence (`−33 ms` lag) or distinguish `/p b m/` vs `/t d n/` vs `/k g/`; zero listener contingency | **No** without ≤80 ms causal lookahead + phonetic/committed-text + dyadic caller conditioning |
| **8. Compositor sync readback & 2-frame FFmpeg NVENC buffer** ([`compose.py:473–490`](../../../v3/portrait/compose.py#L473-L490), [`COLOAD.md`](../../../docs/v3/COLOAD.md)) | 2× `.item()` + `.cpu().numpy()` per frame + separate CUDA process + buffered FFmpeg `h264_nvenc` pipe | Destroys GPU co-load tail (`compose_720p` 9.82× jump to `17.85 ms`) and hides `+65 ms` of irreversible encoder latency (`67.4 ms` vs `1.6 ms` EOF flush) | **Yes** — single GPU owner, zero per-frame `.item()/.cpu()`, direct GPU NV12 → zero-latency NVENC |

### 6.2 Which Gains Survive End-to-End & What to Preserve vs. Discard

| Decision | Components | Rationale (Measured Evidence) |
|---|---|---|
| **PRESERVE** | [`v3/live_session`](../../../v3/live_session/session.py), [`v3/eval`](../../../v3/eval/replay.py), [`v3/bench/coload.py`](../../../v3/bench/coload.py), [`v3/bench/gaussian_review.py`](../../../v3/bench/gaussian_review.py) | Exact 48 kHz integer sample ledger, epoch-fenced cancellation, bounded ack backpressure, motion snapshot rewind, alternating co-load benchmark, and strict blind privacy audits are production-grade systems foundations. |
| **PRESERVE & OPTIMIZE** | [`v3/speech/dots.py`](../../../v3/speech/dots.py) (`--optimize` + fixed-prompt KV cache + bounded KV/RSS), [`v3/live_motion/governor.py`](../../../v3/live_motion/governor.py) & `articulation.py` physical inertia, [`v3/uika`](../../../v3/uika/model_runtime.py) cached 3DGS + `covariance_corrected_pose` mechanics | `dots` proves real incremental token-to-PCM streaming (`0.401` RTF with `--optimize`, `0.35–0.59 ms` cancel); critically damped kinematic inertia guarantees snap-free interrupt settling; cached UV-3DGS (`4.60 ms` p50, `+32–41 dB` root covariance fix) is the **only** local renderer with real co-load SM headroom. |
| **HOLD AS BASELINE / DIAGNOSTIC ONLY** | [`v3/flex1`](../../../v3/flex1/model.py) (as expression-conditioned quality reference), [`v3/flashhead`](../../../v3/flashhead/probe.py) & [`v3/forks`](../../../v3/forks/runner.py) (strictly as offline texture/counterfactual probes) | Useful comparative evidence, but **do not** scale FlashHead Pro corpus generation or ship FLEX-1's 8-layer FP32 transformer on the live 16 GB call path. |
| **DISCARD FROM LIVE / CONVERGENCE PATH** | `LivePortrait` as live renderer; `lid_recovery` offline donor eye patching ([`v3/lid_recovery`](../../../v3/lid_recovery/pipeline.py)); `eye_surface` post-hoc iris repaint; `BRANCHED_PERFORMANCE.md` Step 3 naive `w = S/(S+N)` teacher weighting; JPEG-over-WebSocket as final media transport; `Wan2.1-Fun-14B` / `LongCat` / `Vidu S3` local training/generation | LivePortrait fails BOTH visual oracle ceiling (`LP_NoraTransfer`) and SM co-load (`158%`); `lid_recovery` needs `+1.4 s` future frames and freezes donor frame `57` × 7; naive `w = S/(S+N)` entangles eyelids (`0.669`) and leaks >400 ms pre-cutoff; 14B/61 GiB models exceed the 16 GB GPU and `19.71 GiB` free disk. |

---

## 7. Worked Local Feasibility Budgets & Competing Mechanisms Comparison

All calculations below are tied directly to measured host telemetry (`RTX 4070 Ti SUPER 16,376 MiB`, `Ryzen 5 7600X 6 physical cores / 12 threads`, `30.44 GiB` RAM / `23.60 GiB` currently available, `19.71 GiB` free repo disk after `20 GiB` in `v3/.local/`, `swap_allowed_on_critical_path = false`).

### 7.1 Worked VRAM, GPU SM %, Host RAM & Disk Budgets

| Resource | Measured Current Live (`LivePortrait` + `dots` eager, 2 procs, no LLM/browser) | Strongest Current Plan (`FLEX-1` BF16 + `dots` eager + CPU `Qwen3-4B` + Chromium) | Proposed Hybrid Redesign (Sec. 9: Single-owner GPU, UV-3DGS+Residual + `dots --optimize` KV-capped + NVENC + Fast LLM) | Gate / Hard Limit |
|---|---:|---:|---:|---:|
| **Desktop + Chromium WebRTC** | `1,646–1,898 MiB` (no Chromium) | `~2,200–2,500 MiB` (est.) | `~2,200–2,500 MiB` (est.) | `2,000 MiB` target |
| **TTS Resident (`dots STTS`)** | `6,156 MiB` short / **`7,436 MiB`** 19 s | `6,156–7,436 MiB` (exceeds `6,400`!) | `~5,900–6,340 MiB` (`--optimize`, 5–6 s prompt + KV cap) | `6,400 MiB` |
| **Portrait + Compose + Residual** | `1,374 MiB` (LivePortrait) | `~736–1,100 MiB` (FLEX-1 cached + residual) | `~550–850 MiB` (pruned UV-3DGS `~430` + 2M residual + GPU compose) | `3,000 MiB` |
| **Causal Audio+Dyadic Motion** | `0 MiB` (CPU heuristics) | `~100–300 MiB` (CPU retrieval or small net) | `~150–300 MiB` (2M oral TCN + 10M dyadic causal prior FP16) | `512 MiB` |
| **NVENC + 3-Surface Ring** | `238 MiB` | `~260 MiB` | `~260 MiB` | `768 MiB` |
| **Duplicate CUDA Context / Transient** | `~500 MiB` (2 Python GPU procs) | `~700–1,000 MiB` | `~500–700 MiB` (**1 unified GPU process!**) | `1,400 MiB` |
| **Total GPU VRAM (CPU LLM)** | `9,494 MiB` (no browser/19 s/LLM) | `~10,150–12,596 MiB` (**FITS** if LLM on CPU) | **`~9,560–10,950 MiB`** (**3.1–4.5 GiB reserve!**; optionally fits GPU 1.7B–3B INT4 LLM `+1.8–2.4 GiB` → `~12.0–13.3 GiB`) | **`≤ 14,080 MiB`** |
| **GPU SM Duty @ 30 Hz (Isolated Render)** | `78–81%` (`25.5 ms`) | `~38–44%` (`11.0 ms` BF16 512² + `2–3 ms` compose) | **`~18–24%`** (`4.6 ms` UV-3DGS + `1.5 ms` residual + `1.0 ms` GPU compose = `7.1 ms`) | Must leave room for TTS! |
| **GPU SM Burst During TTS Speech** | **`158%` SATURATED** (`17.8 fps`, `67.6 ms` p95) | **`118–128%` OVERLOAD** (`44%` + `79–89%` eager `dots`) | **`~82–94%` FEASIBLE** (`22%` render + `~60–70%` `dots --optimize` @ `RTF 0.40`, single-owner streams) | **`≤ 25 ms` p95 (`<100%` SM)** |
| **Host RAM (Active / Load Spike)** | `12.8 GiB` active / `18.6 GiB` load (`tts` spiked `14.5 GiB`!) | `~21–24 GiB` active / **`~31–33 GiB` load → SWAP RISK!** | `~18–21 GiB` active (serialized startup + fix `dots` load RSS spike) | **`< 30.4 GiB`, zero critical-path swap** |
| **Free Disk Space Impact** | `19.71 GiB` free | Fails if adding Wan-14B (`46 GiB`), LongCat (`~30 GiB`), or raw multi-hour teacher video | Needs `<2–4 GiB` (multi-state pack + compact FLAME/dyadic motion tracks + <100M student weights) | **`≤ 19.71 GiB` free** |

### 7.2 Worked CPU Core & Memory-Bandwidth Budget (Ryzen 5 7600X, 6 Physical Cores)

- **Core allocation in [`V3_ONE_AVATAR_PLAN.md §3.4`](../../../V3_ONE_AVATAR_PLAN.md):** `1` media/LiveKit + `1` streaming Zipformer ASR & Smart Turn v3.2 + `3` `llama.cpp` `Qwen3-4B Q4_K_M` + `1` Chromium & OS/motion = **`6/6` physical cores (zero headroom)**.
- **DDR5 bandwidth bound on `Qwen3-4B Q4_K_M` (2.68 GB weights):** On a single-CCD Zen 4 Ryzen 5 7600X (~55–65 GB/s peak DRAM read across 6 cores; ~35–48 GB/s effective on 3 cores under concurrent Chromium/ASR L3 cache contention), pure CPU decode is memory-bandwidth-capped at **`~13–18 tok/s`** (`55–77 ms/token`). Prefilling 500–800 context tokens on 3 AVX-512 cores adds `~150–300 ms` (reduced to `~40–90 ms` only when rolling KV prefix caching hits cleanly).
- **Resulting first-speakable-prefix delay:** `dots STTS` requires `3` TTS tokens (`initial_lookahead=3`, [`dots.py:139`](../../../v3/speech/dots.py#L139)) plus `IncrementalTextFeeder` suffix holdback (1–2 words ≈ `2–4` tokens) = `5–7` LLM tokens → `330–500 ms` after prefill (`~400–650 ms` total LLM delay), **exceeding the `+150 ms` (`+400 ms` cumulative) plan milestone!**

### 7.3 Worked Warm End-to-End Turn Latency Budget (Annotated Caller Endpoint → Audible Sound + Aligned Pixel)

*Note: When `dots STTS` emits its first 160 ms PCM patch (`7,680` samples), the ≤80 ms acoustic lookahead window for the first speaking video frame lives **inside** that 160 ms patch — it does **not** add an extra 80 ms on top of the 160 ms PCM arrival.*

| Warm Turn Stage | V3 Plan Target (`TRIALS.md`) | Unoptimized Current Components (Projected from `COLOAD.md`) | Strongest Current Plan (Optimized `dots` + CPU `Qwen3-4B` + `FLEX-1` BF16) | Proposed Hybrid (Sec. 9: KV-cached `dots --optimize` + ≤3B fast/GPU LLM + 7 ms UV-3DGS + 0-delay NVENC) |
|---|---:|---:|---:|---:|
| 1. Caller endpoint (ASR + Smart Turn) | `250 ms` | `250 ms` (unbuilt) | `220–250 ms` | `200–240 ms` |
| 2. LLM prefill + 6-token speakable prefix | `+150 ms` (`400`) | `+450 ms` (`700`) | `+320–480 ms` (`540–730`) | **`+80–160 ms`** (`280–400`, GPU 1.7B–3B INT4 or speculative fast CPU) |
| 3. TTS to 160 ms useful PCM (incl. `110 ms` dots leading silence!) | `+250 ms` (`650`) | **`+509–652 ms`** (`1,209–1,352` measured co-load!) | `+280–380 ms` (`820–1,110`) | **`+200–260 ms`** (`480–660`, prompt KV cache `-55 ms` + `--optimize` `RTF 0.40`) |
| 4. Motion (≤80 ms inside 160 ms patch) + Render + NVENC | `+80 ms` (`730`) | **`+190 ms`** (`1,399–1,542` measured 2-frame FFmpeg buffer!) | `+25–45 ms` (`845–1,155`, SM burst risk) | **`+12–20 ms`** (`492–680`, 7 ms render + 2 ms zero-latency NVENC) |
| 5. LiveKit WebRTC + Opus + Browser decode + vsync | `+220 ms` (`950`) | `+110 ms` (`1,509–1,652`) | `+100–130 ms` (`945–1,285`) | **`+90–120 ms`** (`582–800`) |
| **Total Warm Turn p50 / Projected p95** | **`≤650 / <1,000 ms`** | **`~1,510 / >1,900 ms` (FAIL)** | **`~950 / ~1,300 ms` (MISSES SLO)** | **`~580–800 ms` p50 / `~850–1,050 ms` p95 (BORDERLINE / REACHABLE)** |

### 7.4 Head-to-Head Comparison of Three Competing Architectures Under Identical Local Constraints

| Dimension | Mechanism 1: Strongest Current V3 Plan (`FLEX-1` + FlashHead counterfactual distill + §1.4 retrieval + CPU `Qwen3-4B`) | Mechanism 2: Character-Specific Autoregressive Video Distillation (`arXiv:2612.18661`-style 6.6M step net + VAE + mouth expert) | Mechanism 3: Proposed Hybrid (Sec. 9: Multi-state Pack + Fast UV-3DGS/SH1 Residual + Explicit Oral/Eye Rig + Causal 80 ms Articulator + Dyadic FLAME Motion Prior) |
|---|---|---|---|
| **Photorealistic creases & dynamic skin** | Weak–moderate (SH0 FLEX-1 softens skin; landmark distillation discards teacher micro-creases) | **Highest** (direct pixel/latent decoding preserves dynamic wrinkles, hair, collar folds) | **High** (UV differential-position residual synthesizes dynamic creases/folds without 2D warping, anchored to crisp 3DGS + SH1) |
| **Eyes & teeth realism** | Fails (SH0 glassy eyes; soft lower teeth from 1 still; FlashHead teacher smears irises & stalls lids) | Good teeth if trained on strong teacher; **inherits every teacher eye defect** (680–1,240 ms stalls if FlashHead) | **High** (conditional on curated multi-expression pack + skull/jaw oral interior + SH1 specular eye globes + decoupled physiological blink/gaze) |
| **Causal ≤80 ms lip sync & closures** | At risk (FlashHead lags `−40 ms`, misses 3/8 bilabials, leaks >400 ms) | **Fails `≤80 ms` gate natively** (`2612.18661` requires **600 ms** lookahead; degrading to 80 ms hurts stability/lip-sync) | **Strongest** (`+40 to +70 ms` anticipatory closure via forced-aligned synthetic voice + committed-text prior inside existing 160 ms TTS patch) |
| **Mid-vowel interrupt & 10-min stability** | Good geometry stability; no listening/acting prior | **High risk** (autoregressive latent state lacks explicit pose/blink/jaw inertia; resets pop, silence drifts over 10 min) | **Strongest** (explicit continuous pose/gaze/blink/jaw physics; fixed canonical anchor guarantees zero 10-min identity drift) |
| **Contingent listening & expressive acting** | Weak (6 authored curves; FlashHead is single-speaker, 5× smaller gaze, 4×–12× smaller roll) | **Fails** (single-speaker audio-only teacher has zero caller-contingent listening) | **Strongest feasible without performer capture** (causal dyadic FLAME prior trained on public DualTalk/Seamless Interaction corpora, conditioned on both audio streams + intent) |
| **Local 16 GB co-load & offline prep feasibility** | Fails SM co-load (`118–128%`) & warm latency (`~950 ms`); offline teacher 5–120 min | **Fails local prep** if using stronger teacher (LongCat = ~100 hr/hr, exceeds 19.7 GiB disk); `2612.18661` speed only proven on H200 TensorRT INT8 at `416×720` | **Fits** (`~9.6–11.0 GiB` VRAM, `~7–8 ms` render, `~82–94%` SM burst, `<4 GiB` disk, overnight local training feasible) |

---

## 8. Adversarial Stress-Testing & Iteration Log

### 8.1 Eight Mandatory Adverse-Case Stress Tests

1. **Unseen line (out-of-vocabulary names, numbers, rapid clusters):**
   - *Current plan:* `v3/live_motion` fails place-of-articulation (`/p/` vs `/t/`); §1.4 nearest-neighbor retrieval on 60 pilot lines suffers coverage gaps and seam discontinuities on rare consonant clusters.
   - *Proposed hybrid (Sec. 9):* Forced-aligned causal TCN/Conformer trained on 15–30 minutes of phonetically balanced synthetic speech from this exact voice generalizes smoothly across unseen phoneme combinations using both log-mel `[−160, +80 ms]` and committed G2P/text-token priors.
2. **Exact bilabial closure (`/p b m/` in `"Bob packed my blue mug"`):**
   - *Disproof of FlashHead teacher:* Measured `b_77_512/review.json` left 3 of 8 bilabial contacts wide open (`0.059`, `0.100`, `0.116`).
   - *Proposed hybrid fix:* Explicit bilabial/labiodental contact head + kinematic priority (`seal` overrides `jaw` and `smile`, preserving exact `≥40 ms` contact plateau before acoustic plosive burst).
3. **Head turn (`±12°` yaw, `±10°` roll):**
   - *Disproof of LivePortrait & stock UIKA:* LivePortrait blurs/halos the wall (`14.03 MAE`) and slides over a 2D torso; stock UIKA distorts hair/lid covariance (`alpha_max 0.298`).
   - *Proposed hybrid fix:* Root `covariance_corrected_pose` (`+32–41 dB`), widened roll bound (`±9°`), multi-view (`0°, ±25°`) character fitting, and decoupled neck/collar blend with lagged torso motion.
4. **Natural blink (vs. FlashHead's 680–1,240 ms stalls):**
   - *Disproof of stock UIKA & `lid_recovery`:* Visual check of `compare.png` (local only) proved static UIKA Gaussians create grey double-crease artifacts on blink; `lid_recovery` froze frame `57` × 7 and needed `+1.4 s` future frames.
   - *Proposed hybrid fix:* Expression-conditioned UV residual trained explicitly with closed-eye reference(s) from the multi-state pack + autonomous physiological blink controller strictly decoupled from speech audio.
5. **Listening while the caller talks (45 s story, ambiguous *"right"*, negative story where nodding is inappropriate):**
   - *Disproof of all single-speaker teachers & pure idle loops:* Neither FlashHead Pro nor random OU sway can pass `TRIALS.md §5` (aligned vs. 1.5 s displaced vs. silent caller audio).
   - *Proposed hybrid fix:* Dyadic motion prior receives live 16 kHz caller audio prosody/VAD + semantic intent tag (`neutral_listen`, `concerned_listen`, `amused_listen`) from the session actor so nods are suppressed on negative/disagreement content and timed to real caller phrase boundaries.
6. **Mid-vowel correction (*"We could go on Tuesday—"* → *"Wait, Thursday."*):**
   - *Disproof of chunked video diffusion:* 1.12 s FlashHead chunks or 600 ms autoregressive lookahead either leak stale syllables visually or pop on hard reset.
   - *Proposed hybrid fix:* On confirmed interrupt, `Session` bumps epoch, purges unsent TTS PCM & oral track buffer, freezes only the last acknowledged physical `(pose, vel, blink, gaze, jaw)` state, coasts jaw/lips smoothly to rest via critically damped springs (`~65 ms`), and keeps gaze/head/blink continuous while switching dyadic intent to `yield_interrupt`.
7. **10 seconds of voluntary silence:**
   - *Adverse case:* Autoregressive latent video models drift in color/identity or fall into dead staring; heuristic idle loops repeat visibly.
   - *Proposed hybrid fix:* Canonical UV-3DGS anchor guarantees zero appearance drift; dyadic prior + non-periodic binocular fixation/saccade/micro-sway + respiratory chest/neck coupling maintain natural presence without repeating cycles.
8. **10-minute sustained simultaneous load (single 16 GB GPU + 6-core CPU + Chromium):**
   - *Adverse case:* `dots` VRAM climbed from `6,158 → 7,436 MiB` on a single 19 s utterance (`VOICE_AUDITION.md`) and `tts_worker` spiked to `14.5 GiB` CPU RSS on load (`COLOAD.md`); two-process CUDA scheduling caused `compose_720p` to spike `9.82×` (`1.82 → 17.85 ms`).
   - *Proposed hybrid fix:* Single GPU owner process; per-turn KV reset / capped sequence length (`max_sequence_length` bounded); serialized startup before accepting calls; strict 3-surface GPU ring directly feeding zero-latency NVENC; continuous 30-min soak gate.

### 8.2 Honest Iteration Log (How Disconfirming Evidence Changed Our Conclusions)

| Iteration | Initial Working Hypothesis | Disconfirming Evidence Discovered | Resulting Revision |
|---|---|---|---|
| **Iter 1** | "Maybe the live scaffold (`v3/live_*`) is weak, while the planned FlashHead Pro → FLEX-1 counterfactual distillation path (`BRANCHED_PERFORMANCE.md`) can converge to Nora once implemented." | Fresh CPU measurements on `FlashHead_B77`, `B42`, `Aud77`, `Warm720` proved the teacher itself is 2×–12× below Nora on yaw/roll/gaze/Duchenne, lags audio by `−40 ms`, misses 3/8 bilabials, stalls eyelids `680–1,240 ms` even at 720², and leaks future audio ≥400 ms before cutoff (`w=0.738` pre-80ms; `lid w=0.669` entangled post-cutoff). | **Rejected** FlashHead Pro as a motion/acting/distillation teacher. Shifted from "optimize distillation" to "replace both teacher and supervision pathway." |
| **Iter 2** | "Nora looks much sharper than V3 because of higher-res rendering; maybe V3 just needs higher resolution or FLEX-1 detail sharpening." | `ffprobe` + strict `90 px` zero-upscale & `154 kbps` codec-matched CPU test proved Nora's clip is only `528×480 @ 154 kbps` with *lower* skin Laplacian variance (`707`) than all three V3 pipelines (`908–1,439` @ 154 kbps)! Nora wins instead on oral/dental visibility (`teeth > 140 = 0.283` vs `0.089–0.167`), dynamic creases, whole-body acting amplitude, gaze (`0.172` vs `0.026–0.038`), and `+40 ms` anticipatory timing. Also discovered LivePortrait's ugly wall halo (`14.03 MAE / 54 p95`) is a `−9 RGB` `plate-720` exposure mismatch bug. | **Rejected** resolution/sharpening-first tuning (which actually made `FLEX1_CallDetail` *softer* via `1270²` pool + bilinear warp!). Prioritized multi-state oral/eye anatomy, dynamic creases, and dyadic acting range. |
| **Iter 3** | "Use cached `UIKA` (`4.60 ms`, `872 MiB`, `covariance_corrected_pose`) directly as the live renderer to solve the GPU SM saturation crisis immediately." | Direct visual inspection of `v3/artifacts/gaussian/compare.png` (local only) exposed severe grey double-crease artifacts on UIKA's static-Gaussian blinks and soft lower teeth, whereas expression-conditioned FLEX-1 produced clean eyelids and mouth depth. | **Revised** renderer spec from static cached UIKA to **fast UV-anchored FLAME 3DGS (`~4–5 ms`) + tiny FlexAvatar++/GauBlend-style expression-conditioned UV appearance residual (`~1.5 ms`) + SH1 eye speculars + explicit skull/jaw oral arch**. |
| **Iter 4** | "Keep `Qwen3-4B Q4_K_M` strictly on 3 CPU cores per `V3_ONE_AVATAR_PLAN.md §3.4` so GPU stays free for TTS + render." | Worked DDR5 memory-bandwidth calculation on Ryzen 5 7600X (`~35–48 GB/s` on 3 cores ÷ `2.68 GB` = `~13–18 tok/s`) + measured co-loaded `dots` latency (`394–652 ms` to 160 ms useful PCM) showed CPU `Qwen3-4B` pushes warm turn p50 to `~950 ms` (missing the `650 / 1,000 ms` SLO), whereas reclaiming VRAM via single-owner GPU + `~0.7 GiB` UV-3DGS leaves `~3.1–4.5 GiB` headroom under `14,080 MiB` — potentially fitting a fast GPU 1.7B–3B INT4 LLM (or requiring a fast ≤2–3B CPU model with speculative partial drafting). | **Revised** dialogue budget to require an explicit A/B latency benchmark between fast GPU 1.7B–3B INT4 (bursting before TTS decode) vs. speculative fast CPU ≤3B before locking `Qwen3-4B` CPU. |
| **Iter 5** | "Can our redesigned local hybrid reliably *match or exceed* Nora on every axis without human actress capture?" | Re-checking Nora's transcript (*"a lot, like a lot, a lot of filming with a very talented actress"*), Nuance's $60M + Apple graphics/AV team, and the gap between generic public dyadic datasets (DualTalk/Seamless Interaction) and an individual actress's rehearsed comedic timing showed **no verifiable proof** that a zero-performer procedural or generic-prior system matches actress-specific micro-acting over 10 unedited minutes. | **Downgraded** acting-parity claim to an **explicit conditional / open-evidence verdict**: visual/articulation/timing/reliability parity is plausibly achievable locally; full Nora-level expressive acting nuance remains **unproven without either a strong validated dyadic motion prior or licensed performer motion capture**. |

---

## 9. Proposed Novel Hybrid Alternative (Conditional End-to-End Spec)

*This architecture is proposed ONLY if the project commits to replacing LivePortrait, FlashHead Pro distillation, and 0 ms heuristic motion. Every claim below is a verifiable engineering hypothesis subject to the §10 kill criteria — not a claim of proven Nora parity.*

### 9.1 Precise Contribution, Closest Prior Art & What Would Invalidate Novelty

- **Core design:** **Decoupled Multi-State UV-3DGS + Dual-Timescale Committed-Text-Anticipatory & Dyadic-Prior Avatar (`MS-UV3DGS-Dyadic`)** running inside one unified 16 GB GPU owner:
  1. **Multi-State Character Pack → Expression-Residual UV-3DGS + Explicit SH1 Eye/Oral Rig:** Instead of fitting a single closed-mouth frontal still or distilling an unstable full-frame video diffusion teacher, curate a small same-identity multi-state pack (neutral, `±25°`, wide Duchenne smile, open `/ɑ/`, rounded `/u/`, closed blink, brow raise/furrow, matched room plate) and train a compact UV-space differential-position residual (`~1.5M` params) on top of a `~5 ms` cached FLAME-anchored UV-3DGS head with **SH1 eye catchlights** and **depth-occluded skull/jaw dental arches**.
  2. **Committed-Text-Assisted ≤80 ms Causal Oral Articulator:** Exploits the exact architectural property of local streaming TTS (`dots STTS` receives committed text tokens 150–300 ms early and emits 160 ms PCM patches): a `~2M`-param causal 100 Hz TCN/Conformer consumes `[−160, +80 ms]` outgoing PCM (already inside the 160 ms TTS buffer -> **0 ms added turn latency**) plus soft committed-text phoneme embeddings, supervised purely by forced-aligned synthetic speech of **this exact voice** with explicit bilabial/labiodental contact constraints (`+40–70 ms` anticipatory lead).
  3. **Partner-Conditioned Causal Dyadic Motion Prior (Strictly Decoupled from Oral & Blinks):** A `~10M`-param causal 25→30 Hz flow/autoregressive FLAME upper-face + head/shoulder motion model trained on cleared public dyadic human video-call corpora (Apache-2.0 **DualTalk** and/or research-licensed **Meta Seamless Interaction** — never Nora), conditioned on live caller prosody, outgoing speech prosody (past+80 ms), and discrete session-actor intent (`listen`, `think`, `warm`, `repair`, `emphatic`, `yield`), while an autonomous physiological ocular controller owns blinks and binocular VOR fixation.
- **Closest prior art & explicit differences:**
  - *FlexAvatar++ (`2612.23969`)* & *GauBlend (`2611.38753`)*: supply UV differential-position residual & blendable appearance; neither solves live duplex audio/dialogue, committed-text oral anticipation, or 16 GB co-load with TTS/LLM, and neither has verified public weights.
  - *FacePlex (`2606.30145`)*, *AVTR-1 (`2609.22913`)* & *STEER (`2607.23840`)*: supply dyadic flow-matching FLAME motion priors and 3DGS integration; AVTR-1's 525 ms encoder window adds 305–505 ms stop lag, STEER's released sampler uses 100-frame windows and unrestricted pickle, and FacePlex has no released code/weights.
  - *Character-specific distillation (`2612.18661`)*: uses 600 ms lookahead, multi-hour diffusion teacher renders, and no explicit persistent pose/interrupt state.
- **What would invalidate novelty (and immediately win if true):** If `FacePlex` releases public weights/code fitting 16 GB with ≤80 ms causal interruption and better blinded scores, or if an open Apache-2.0 single-GPU full-duplex audiovisual model fits ≤14,080 MiB at 720p30 with ≤200 ms stop time, adopt it directly instead of building this custom stack.

### 9.2 Interfaces, Rates, Causal Windows, Learned State & Failure Recovery

| Interface | Payload & Rate | Causal Window | Learned / Persistent State | Failure / Interruption Recovery |
|---|---|---|---|---|
| **Mic → ASR / Floor** | 16 kHz mono PCM, `320` samples / `20 ms` + 200 ms pre-roll | `0 ms` future (strictly causal) | Streaming Zipformer transducer state + Smart Turn v3.2 + 3-way overlap classifier (`keep/yield/uncertain`) | Audio drop/echo → conservative hold; never trigger avatar lips from caller audio |
| **Actor → LLM → TTS** | Stable UTF-8 prefix + revisable suffix; discrete intent tag at `10 Hz` | Causal on heard/confirmed history only | Delivered-span ledger (confirmed via browser playout ack); `dots --optimize` KV-cached prompt (`max_seq` capped) | On `interrupt()`: bump epoch, cancel LLM & `dots` without draining (`<1 ms`), discard unpresented text from assistant history |
| **TTS → Fast Oral Articulator** | 48 kHz mono int16 PCM in `7,680`-sample (`160 ms`) patches + committed TTS token timestamps | `[−160 ms, +80 ms]` PCM (entirely inside 160 ms prepared lead) | Causal TCN hidden state + critically damped jaw/lip `(pos, vel)` at `100 Hz` sampled at `30 Hz` (`1,600` samples/frame) | On `interrupt()`: purge unpublished PCM & phonetic state immediately; coast jaw/lips to rest with `65 ms` spring inertia (zero snap) |
| **Both Audio Streams + Intent → Slow Dyadic Prior** | Caller 16 kHz causal features (`0 ms` future) + avatar causal prosody + 10 Hz intent | `0 ms` future caller audio; `≤80 ms` avatar prosody | Continuous `(yaw, pitch, roll, brow, cheek, shoulder)` state + velocity + autonomous binocular fixation & blink phase | On `interrupt()`: **never reset** pose, velocity, gaze, or ongoing blink; smoothly transition intent to `yield_interrupt` / `listen` |
| **Motion → UV-3DGS Renderer → NVENC → LiveKit** | Canonical 100-D FLAME exp + jaw + neck + eyes + head pose + character/basis revision hash at `30 Hz` | Per-frame (`0 ms` lookahead) | Cached canonical UV Gaussians (`~430 MiB`), tiny UV residual net (`~2M` params), SH1 eyes, oral arches, 3-surface GPU ring, GPU NV12 → `-zerolatency 1` NVENC | Revision mismatch = fatal error; threatened underrun sheds speculative LLM/optional micro-wrinkles first, never silently drops speech; on hard cancel retire track pair or switch onto prewarmed silent pair with fresh IDR keyframe |

### 9.3 Supervision, Provenance, Training Stages & Local Resource Feasibility

- **Data provenance (zero Nora contamination, zero unauthorized human cloning):**
  - *Appearance pack:* Pending next approved fictional character references (curated 12–16 static multi-expression/angle references derived strictly from the approved fictional adult + exposure-matched room plate, human-vetted for identity lock). Optional narrow lip/crease augmentation ONLY from cleared local renders that pass `<1.5 px` landmark alignment and zero blink-stall filters.
  - *Oral articulator:* 20–30 minutes of phonetically balanced English synthetic speech generated locally by the locked R2 voice (`dots`), forced-aligned with a local acoustic aligner (e.g. `wav2vec2`/Montreal Forced Aligner on CPU) + manually verified bilabial/labiodental contact labels on held-out dev/test sets.
  - *Dyadic prior:* Public cleared **DualTalk** (Apache-2.0) and/or **Meta Seamless Interaction** (research access verified separately; record license independently).
- **Local training stages (separate offline passes on RTX 4070 Ti SUPER, ≤14,080 MiB VRAM, <4 GiB disk):**
  - *Stage 1 (Appearance & Rig, ~30–60 min GPU):* Fit canonical UV-3DGS + explicit skull/jaw oral arches + SH1 eyes on the multi-state pack; train the 1.5M-param UV differential-position residual with L1 + SSIM + mouth/eye LPIPS (`weight 10×` on mouth/eyelids per FlexAvatar++ Table 4) + zero-at-neutral regularization; validate on 4 held-out expressions & unseen angles.
  - *Stage 2 (Causal Oral Articulator, ~15–30 min GPU):* Train 2M-param causal TCN on 25 min forced-aligned synthetic voice pairs; verify `≥0.90` bilabial closure F1 and `+40 ms` anticipatory lead on held-out sentences.
  - *Stage 3 (Causal Dyadic Prior, ~2–6 hr GPU):* Train/adapt 10M-param causal dyadic upper-face/head motion model on DualTalk/Seamless FLAME tracks mapped explicitly via FLAME basis (never raw LivePortrait keypoints); validate aligned vs. 1.5 s shifted caller audio (`TRIALS.md §5`).

### 9.4 Ablation Against Current Best Baseline & Smallest Decisive Experiment

- **Ablation ladder (identical fixed voice, held-out unseen lines, 720p30 encoded output):**
  1. `Baseline-0`: Current `LivePortrait` + `v3/live_motion` (`17.8 fps` live, halo fixed as fairness control).
  2. `Baseline-1`: `FLEX-1` BF16 + `call_probe` controls (`no Nora tracks`, causal `live_motion`).
  3. `Ablation-A` (Representation): Replace renderer with Multi-State UV-3DGS + SH1 eyes + oral arch + UV residual (still under oracle/aligned motion to isolate renderer ceiling first!).
  4. `Ablation-B` (Articulation): Swap `0 ms` heuristics for `≤80 ms` committed-text+PCM causal oral articulator (`0 / 40 / 80 ms` lookahead sweep).
  5. `Ablation-C` (Acting & Listening): Swap heuristic posture/idle for dyadic FLAME prior; run aligned vs. 1.5 s shifted vs. silent caller audio blind test.
- **Smallest decisive experiment (can run BEFORE any R5 dialogue build or dyadic training!):**
  - *Checkable right now vs. requires new inputs:*
    - **Checkable immediately (no new references):** (a) Fix `plate-720.png` wall exposure bias (`−9 RGB`), strip `.item()/.cpu()` from `WholeShotCompositor`, enable `dots --optimize` + prompt KV snapshot, and run `v3.bench.coload` with zero-latency NVENC + cached `UIKA` (`4.6 ms`) vs `FLEX-1` BF16 (`11.0 ms`) to measure exact real co-load SM headroom and p95 encode latency (`Go`: p95 `≤25 ms`, `0` underruns at 160 ms lead, NVML `≤12,500 MiB`); (b) Benchmark `Qwen3-4B Q4_K_M` vs a `1.7B–3B Q4_K_M` model on local Ryzen 5 7600X (3 cores) and on GPU (under `dots --optimize` co-load) to measure actual TTFT + 6-token speakable-prefix latency (`Go`: `≤200 ms`).
    - **Requires next approved character references (before scaling any training):** Build a **10-image multi-state pack** for the next approved fictional adult (neutral, `±20°`, wide smile with teeth, open `/ɑ/`, round `/u/`, closed blink, brow raise, matched room plate) and fit Stage 1 UV-3DGS + UV residual (`~1 hr` GPU). Render the 25-cell grid + a 15 s unseen spoken clip + fixed-expression `±12°/±20°` turn.
  - **Numerical Go / No-Go Criteria for Smallest Decisive Experiment:**
    - `Go` to Stage 2/3 ONLY IF: (1) Isolated render + GPU compose + zero-latency NVENC p95 **`≤ 10.0 ms`** (co-loaded with `dots --optimize` **`≤ 25.0 ms` p95** / `≤ 33.3 ms` p99); (2) Held-out multi-expression PSNR/SSIM improves over static UV-3DGS & SH0 FLEX-1 with zero blink double-crease, zero wall halo (`wall-ring MAE < 2.0`), and open-mouth bright dental fraction `>140` **`≥ 0.20`** (up from FLEX-1's `0.101`); (3) Blinded human preference beats `FLEX1_CallDetail` and `FlashHead_B77_LidRec` at call size (`≥ 65%` preference, no axis `< 3.5/5`).
    - `No-Go` branch: If multi-state UV-3DGS + residual STILL looks synthetic/plastic on held-out expressions, **stop** investing in local 3DGS-from-stills; either (a) acquire real consented multi-view/monocular human performer footage (changing the project scope explicitly) or (b) pivot to waiting for / adopting an open causal low-lookahead neural video model on ≥24–32 GB hardware.

---

## 10. Decisive Decision Tree, Blinded Perceptual Protocol & Self-Kill Criteria

### 10.1 Decisive Branching Decision Tree

```text
START (Implementation paused; current portrait provisional, next character references pending)
  │
  ├─ GATE 1 [Compute & Co-Load Check — Run NOW on local 4070 Ti SUPER + 7600X]:
  │   Test single-owner GPU (dots --optimize + prompt KV cache + zero-latency NVENC + 5 ms UV-3DGS proxy)
  │   + benchmark CPU vs GPU LLM (6-token speakable prefix latency).
  │   ├─ FAIL (co-load encode p95 > 25 ms OR warm LLM+TTS > 500 ms OR VRAM > 13.5 GiB)?
  │   │   └─► STOP FULL-LOCAL CONVERGENCE CLAIM. Either relax SLO (e.g., 1.2–1.5 s turn / 24 fps / 540p)
  │   │       OR move LLM/TTS off the 16 GB desktop. Do NOT chase visual polish on a broken real-time budget.
  │   └─ PASS ──► Proceed to GATE 2 (once next fictional character multi-state references are approved)
  │
  ├─ GATE 2 [Visual & Anatomical Ceiling — Multi-State UV-3DGS + Residual vs. Baselines]:
  │   Render 25-cell grid + ±20° turn + 15 s unseen speech (oracle timing). Blind review vs FLEX-1 & FlashHead.
  │   ├─ FAIL (glassy eyes, soft teeth <0.20, blink creases, collar break, or human score < 3.8/5)?
  │   │   ├─ Single isolated defect (e.g., teeth or collar only)? ──► ONE targeted Blender/oral-arch fix; re-test Gate 2.
  │   │   └─ Broad plastic/uncanny face? ──► STOP 3DGS-FROM-STILLS. Only viable convergence paths remaining are
  │   │       (i) consented real-performer capture for person-specific Codec/3DGS avatar, OR (ii) server-class hardware.
  │   └─ PASS ──► Proceed to GATE 3
  │
  ├─ GATE 3 [Causal Oral Articulation — ≤80 ms Lookahead + Committed Text]:
  │   Held-out 30-line test (≥100 bilabials, ≥100 non-closures). Compare 0 / 40 / 80 ms lookahead.
  │   ├─ FAIL (closure F1 < 0.90 OR audible/visible lag > 25 ms OR mid-vowel cancel snap)?
  │   │   └─► Inspect forced-alignment quality & G2P prior; if still <0.90 at 80 ms, test 120 ms lookahead
  │   │       (explicitly logging +40 ms added turn latency if exceeding TTS patch buffer).
  │   └─ PASS ──► Proceed to GATE 4
  │
  ├─ GATE 4 [Dyadic Acting & Listening Parity — Blinded Ablation & Nora-Bar Calibration]:
  │   Train/evaluate causal dyadic FLAME prior (DualTalk / Seamless Interaction — NEVER Nora).
  │   Run blinded listening ablation (aligned vs 1.5 s shifted vs silent caller) + acting range check.
  │   ├─ FAIL (listeners cannot beat chance on aligned vs shifted, OR acting median < 4.0/5)?
  │   │   └─► RECORD REASONED NEGATIVE ON ZERO-PERFORMER ACTING PARITY: ship a clean, honest, responsive
  │   │       local conversational avatar (accepting lower comedic acting nuance than actress-filmed Nora),
  │   │       OR explicitly authorize consented performer motion capture.
  │   └─ PASS ──► Proceed to GATE 5
  │
  └─ GATE 5 [Full Unedited 10-Minute Offline Chromium Call (`TRIALS.md`)]:
      Fresh offline boot, LiveKit + Chromium, headset & speakerphone, unscripted callers, fault injection, 8-hr soak.
      ├─ FAIL on any hard gate (skew >40 ms p95, stop >200 ms p95, stale word, OOM/swap, stall >100 ms)?
      │   └─► Fix the measured bottleneck; never soften `TRIALS.md` thresholds after seeing results.
      └─ PASS ──► QUALIFIED LOCAL DEMO.
```

### 10.2 Blinded Perceptual Evaluation Protocol (Controls for All Confounds, Zero Nora Reuse)

To make visual and acting judgments scientifically valid (resolving the confounds identified in §4.5):

1. **Zero Nora Reuse Rule:** The user-supplied Nora clip is **never** used for training, fine-tuning, motion extraction, gesture lookup, or voice prompting. If included at all in an evaluation harness, it may serve *solely* as a separately labeled, non-matched *external rubric anchor* — never in a direct uncalibrated A/B against a different script/voice/bitrate!
2. **Matched-Stimulus A/B Design (Internal Challengers & Ablations):**
   - **Matched inputs:** Hold identical unseen script (30 held-out lines covering correction, quiet aside, numbers, `/p b m/`, `/f v/`, emotional shift, 10 s silence, and mid-word interruption), identical locked R2 synthetic voice PCM (`48 kHz`), identical duration (`10–15 s` per clip), identical output resolution (`1280×720 @ 30 fps`), identical face height (`350 ± 15 px`), and **identical H.264/Opus encoding** (`5 Mbps` for call-quality evaluation; optional `528×480 @ 154 kbps` secondary control only when calibrating bitrate sensitivity).
   - **Four separate evaluation passes (randomized order, stripped metadata via `verify_blind_output_privacy`):**
     - *Pass A (Audio-only):* Voice naturalness, prosody, pronunciation, streaming vs. full-text parity.
     - *Pass B (Muted video at call size 640×360, then 1280×720):* Isolates base identity, oral closures, teeth, eyelids, dynamic creases, gaze, posture, and collar without voice halo effects.
     - *Pass C (Combined A/V):* Lip sync, face-voice fit, expressive affect, comedic/conversational beat alignment, and mid-vowel interruption smoothness.
     - *Pass D (Live unscripted interactive call, 10 min):* Turn-taking rhythm, listening contingency (plus offline aligned vs. 1.5 s shifted vs. silent caller-audio ablation per `TRIALS.md §5`), barge-in stop, delivered-history accuracy.
3. **Statistical Power & Scoring:**
   - Minimum **12 independent non-developer raters**, `≥5` judgments per randomized item, `≥30` scenes; **1–5 anchored rubric** (`1` = obviously synthetic/broken, `3` = plausible with distracting defects, `5` = indistinguishable from real webcam call) plus mandatory defect timecodes.
   - **Promotion rule:** Paired preference (ties = 0.5) lower 95% block-bootstrap CI `> 50%` (bootstrapping over callers, scenes, and raters — never frames!), per-axis median `≥ 4.0/5`, lower 95% CI on mean `≥ 3.5/5`, zero critical defects (double teeth, >300 ms stalled blinks, exposed halos, ghost words), WER degradation `≤ 1.0 pp`, A/V skew degradation `≤ 5 ms`.

### 10.3 Explicit Self-Kill Criteria (What Would Falsify This Audit's Own Recommendation)

This audit's recommendations (both its rejection of the current FlashHead→FLEX-1 path and its conditional proposal of `MS-UV3DGS-Dyadic` in §9) must be **killed and reversed** if any of the following falsification measurements occur:

1. **Kills our rejection of `FlashHead Pro` / video-diffusion distillation:** If a clean, reproducible local experiment demonstrates a **new open causal video teacher** (or modified FlashHead) running on this 16 GB machine that (a) passes strict prefix invariance (`max_abs_rgb == 0` for all frames earlier than `−80 ms` before an audio cutoff), (b) achieves held-out bilabial closure F1 `≥ 0.90` with `≥ +20 ms` anticipatory audio-lip lead, (c) matches Nora's `12s-win` dynamic range (`yaw ≥ 10°`, `roll ≥ 10°`, `gaze_x ≥ 0.12`, `duchenne_r ≥ 0.30`) with zero >250 ms stalled blinks and `< 0.10` background MAD, AND (d) distills into a student running `≤ 25 ms` p95 at 720p30 under `dots` co-load.
2. **Kills our proposed Stage 1 Multi-State UV-3DGS + Residual renderer (§9):**
   - If curated multi-expression synthetic views of the fictional character fail identity consistency (raters detect identity shifts across smile/open/blink/turn in `>10%` of clips), OR
   - If the UV residual + SH1 eye/oral rig exceeds **`12 ms` p95 isolated** (leaving insufficient SM margin for `dots --optimize` co-load), OR
   - If blinded human raters at call size still score its held-out moving clips `< 3.5/5` on teeth/eyes/skin naturalness under oracle motion.
3. **Kills our proposed Stage 2 Committed-Text + 80 ms Causal Articulator (§9):**
   - If held-out unseen lines yield bilabial closure F1 `< 0.90` or perceptual lip-sync rating `< 4.0/5` despite 80 ms lookahead + committed text, OR if `dots STTS` text-to-PCM timing jitter breaks the alignment prior on pauses/numbers/restarts.
4. **Kills our proposed Stage 3 Dyadic FLAME Prior (§9):**
   - If a model trained on DualTalk / Seamless Interaction fails the blinded listening ablation (raters fail to distinguish aligned caller audio from 1.5 s displaced caller audio with 95% CI > 50%), OR if retargeting public FLAME tracks onto the fictional character's rig introduces unnatural expression distortion.
5. **Kills local single-GPU full-duplex feasibility altogether (forcing a hardware or scope change):**
   - If single-owner GPU scheduling + `dots --optimize` + prompt KV caching + fast LLM STILL cannot simultaneously hold `≤ 14,080 MiB` VRAM, `≤ 25 ms` p95 render-to-encode, `0` audio underruns at `160 ms` lead, and `< 1,000 ms` warm turn p95 across a 30-minute continuous Chromium call without host swapping.

---

## Appendix A: Primary Sources & Verification Index (Accessed 29 December 2026)

- **Nuance Labs / Nuplex / Emma / Nora:**
  - Nora announcement clip: `https://www.youtube.com/watch?v=x_U7etyRWhM` & local comparison copy `supplied Nora comparison clip` (`528×480`, 25 fps, 915 frames, 154 kbps H.264, SHA-256 `dd7a3eb3b5ea...`, Brinda Dixit licensed likeness).
  - Emma research report (9 Nov 2026): `https://www.nuancelabs.ai/research/meet-emma-the-first-nuplex-persona` (Nuplex 1.0, 89% vs 35% timing overlap on 1,785 internal questions, Courtney Goffney licensed likeness via *Washington Post* Dec 2026).
  - Series A announcement (Sep 2026): `https://www.nuancelabs.ai/press/nuance-labs-series-a-release` ($50M Series A incl. NVIDIA NVentures; founders Fangchang Ma, Edward Zhang, Karren Yang).
  - Nuance Live developer docs: `https://docs.nuancelabs.ai/` (LiveKit WebRTC transport, `@nuancelabs/js-sdk`, `persona_id="mira"`, `personality.system_prompt`, `interface_setup.delegation`, English-only).
  - Spelling variant check: `"Tuplex"` verified unrelated (Brown Univ LLVM data framework & `tuplex.ai`).
- **Key Competing Research & Datasets Verified:**
  - *From Diffusion to Real Time* (`arXiv:2612.18661`, Dec 2026, Petrović et al.): 6.6M autoregressive student + isolated mouth expert, few hours teacher renders, 416×720, H200 TensorRT INT8 3.5–3.9 ms/latent, **0.6 s audio lookahead**.
  - *FlexAvatar++* (`arXiv:2612.23969v2`, Dec 2026, Peng et al.): UV differential-position MobileUNet (1.325 ms + 0.628 ms Table 5, excludes raster/delivery), mouth LPIPS 10× ablation; no public weights verified. Separate from *Kirschstein FLEX-1* (`tobias-kirschstein/flexavatar@6e009870`, CC BY-NC 4.0).
  - *UIKA* (`arXiv:2601.07603`, CVPR 2026; `ant-research/UIKA@c539f41d`): cached FLAME 3DGS measured locally at `4.60 ms` p50 / `872 MiB` VRAM; static canonical Gaussians break on blinks.
  - *FacePlex* (`arXiv:2606.30145`, Jun 2026): rolling flow matching + rolling cross-attention + anticipatory articulation + semantic behavior router + 3DGS; code/weights TBD.
  - *STEER* (`arXiv:2607.23840`, SIGGRAPH Asia 2026, Teotia et al.): steerable causal flow-matching dyadic FLAME prior; released script uses 100-frame windows & unsafe pickle (audit before any reuse).
  - *AVTR-1* (`arXiv:2609.22913`, Sep 2026): 153M autoregressive dyadic motion generator; 525 ms encoder window adds 305–505 ms stop lag.
  - *SubtleTalk* (`arXiv:2608.06408`), *AnyTalk* (`arXiv:2608.16143`), *EDGAR* (`arXiv:2611.07909`), *Emo-LiveSync* (`arXiv:2611.09074`), *GauBlend* (`arXiv:2611.38753`), *SoulX-FlashHead* (`arXiv:2602.07449`).
  - *Dyadic Motion Corpora:* **DualTalk** (Apache-2.0, derived from RealTalk) and **Meta Seamless Interaction** (mid-2025, 4,000+ hrs, 4,000+ participants, research access).
- **Local V3 Artifacts Measured Read-Only on CPU:** `Nora_Ref`, `v3/artifacts/performance/{reference,voice_b}/take.mp4`, `v3/artifacts/gaussian/call_probe/{detail,baseline}/take.mp4`, `v3/artifacts/gaussian/compare.png`, `v3/artifacts/flashhead/{b_77_512,b_42_512,audition_77_512,warm_42_720}/take.mp4`, `v3/artifacts/lid_recovery/b_77_512_v2_p56/selective/corrected.mp4`, `v3/artifacts/live_motion/paired01/preview.mp4`, `v3/artifacts/voiced_pilot/voiced_pilot_720p30.mp4`, `v3/artifacts/forks/counterfactual_b_probe/seed_77_bg2/cutoff_s126720_f66/*/take.mp4`, `v3/artifacts/forks/shifted_b_77_252_probe/{shifted_summary.json,eyes.png}`, `v3/artifacts/live_bench/paired02/{live,replay}/stages.json`, `v3/artifacts/r2/{dots_gpu_eager_pair,dots_gpu_opt_pair}/summary.json`, `v3/.local/r1/banana01/{master-720.png,plate-720.png,alpha.png}`.
- **Reproducible CPU Measurement Conditions & Retrieval Failures:**
  - *CPU test harness:* `CUDA_VISIBLE_DEVICES="" LIBGL_ALWAYS_SOFTWARE=1`, Python `3.12` (`.venv`), `mediapipe 0.10.33` `FaceLandmarker` (`Delegate.CPU`, local model `face_landmarker.task` SHA-256 `64184e229b26...`), `0` detection failures across `4,462` video frames + `168` counterfactual fork frames; codec-matched control transcoded in RAM via `ffmpeg -vf scale=528:480,fps=25 -c:v libx264 -b:v 154k -pix_fmt yuv420p` (no temp media persisted to repo); `500`-draw 1-second moving-block bootstrap for 95% CIs; 25 sliding `12.27 s` windows (step 1 s) on `36.6 s` clips.
  - *Web retrieval failure recorded:* One broad multi-clause web query (`"Nuance Labs" "Nuplex" "next audiovisual token" OR "Codec" OR "NVIDIA" OR "LiveKit" OR "actress" hours capture`) returned `no summary returned from GenerateContent`; resolved by issuing narrower individual queries that verified every sub-claim (Series A NVIDIA NVentures, LiveKit docs, Emma/Nora actress reports, and Nuplex 1.0 press/research pages). All 14 targeted queries succeeded.
