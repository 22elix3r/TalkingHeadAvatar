# Systems, Compute, and End-to-End Feasibility of a Local Ten-Minute Nora-Level Duplex Call

**Report role:** Independent convergence feasibility & falsification audit · **Date:** 29 December 2026 · **Baseline:** `e912d15` (`README.md` baseline `f305cd8`)
**Target hardware (measured host):** 1× NVIDIA GeForce RTX 4070 Ti SUPER (`16,376 MiB` NVML observed; `14,080 MiB` full-desktop operating ceiling; 66 SMs, 672.3 GB/s GDDR6X, dual 8th-gen NVENC, driver `580.178.04`), AMD Ryzen 5 7600X (6 physical cores / 12 threads, AVX-512F/VNNI/BF16, 32 MiB L3), `31,173 MiB` (`30.44 GiB`) RAM, **20 GiB free on `/` (`/home`) and 20 GiB free on `/mnt/data`**, local Chromium browser, fully offline.
**Evidence discipline:** Every number below is explicitly tagged as **[Measured local]**, **[Source inspection]**, **[Analytical roofline / worked model]**, **[Author report — external hardware, not extrapolated]**, or **[Unverified hypothesis]**. No hardware extrapolation as fact, no hand-waved speedup multipliers, and no softening of `docs/v3/TRIALS.md` quality gates.

---

## 0. Executive Verdict (Conditional on Inputs and Architecture)

| Question | Verdict | Decisive Basis |
|---|---|---|
| **Can the current V3 live stack (`LivePortrait` + `dots` + heuristic `live_motion` + JPEG/FFmpeg pipe + CPU LLM) pass a 10-minute Nora-level call?** | **NO — PROVEN INFEASIBLE** | **[Measured local + Roofline]** Violates GPU conservation of time (`122%–137%` GPU demand during speech), fails `25 ms` p95 even with zero TTS (`30.17–30.42 ms` on `paired02/replay`), and fails the human visual bar (user rejected both LivePortrait performance transfer and FLEX-1 `call_probe`). |
| **Can GPU scheduling alone (single owner, MPS, stream priorities, removing D2H syncs, KV caching) rescue the current V3 stack?** | **NO — MATHEMATICALLY IMPOSSIBLE** | **[Worked 18,000-frame simulation]** Even under an idealized zero-overhead `2 ms` preemptive video-priority scheduler, `LivePortrait` (`26.6 ms` = `80%` GPU) leaves only `5.6 ms/frame` (`16.9%` GPU) for TTS; `dots` accumulates **`92.9 s` (`--optimize`) to `242.9 s` (eager)** of audio starvation over 10 min. Even an optimistic TensorRT FP16 LivePortrait (`18 ms` floor) + `dots --optimize` sits at `96%–103%` GPU and collapses under `10%` browser/compositor load (`4.2 s` audio lag on a 60 s monologue). |
| **Is a credible local 10-minute fully offline 720p30 duplex call *systems-feasible* on this exact machine?** | **CONDITIONALLY YES — ONLY AFTER JOINT ARCHITECTURAL REDESIGN** | **[Worked model + local 3DGS bounds]** Requires **both**: (1) cutting per-frame video GPU cost to **`g_vid ≤ 8–10 ms`** (3DGS + small identity-specialized dynamic shading + GPU-only NV12 compose + zero-delay NVENC ASIC) AND (2) splitting all non-video GPU workloads into **`B_max ≤ 8 ms` cooperative micro-quanta** inside one GPU owner, with fixed-character TTS prompt KV caching, unified single-layer upstream buffering, zero-delay LiveKit/WebRTC loopback, and active clock-drift tracking. Even then, warm turn `p95 < 1,000 ms` is tight on CPU LLM (**Path 4A**) and reaches comfortable headroom only if a `≤ 3.2 GiB` quantized/compact TTS allows co-resident GPU `Qwen3-4B Q4_K_M` (**Path 4B**). |
| **Can one local character reach *indistinguishable Nora parity* in appearance & acting without a performer or capture studio?** | **UNPROVEN — LIKELY INFEASIBLE FROM A SINGLE CLOSED-LIP STILL ALONE; CONDITIONALLY TESTABLE WITH CURATED MULTI-EXPRESSION REFERENCES** | **[Local R1/Pro evidence]** A single closed-lip still (`banana01-gemini-v1`) physically lacks ground truth for teeth, tongue, closed-lid creases, and side views. Local `FlashHead Pro` (`4.8–4.9 fps` @ 512²) exhibits `680 ms` eyelid stalls, iris smearing, and lip-closure misses. Passing `TRIALS.md` (`≥4/5` human median) requires solving unobserved oral/ocular appearance *before* building full duplex integration; Nora-identical spontaneous acting without multi-hour actor performance capture remains an open research risk. |

---

## 1. What the User Notices in a Normal Ten-Minute Call (Working Backward)

Before proposing or rejecting any model, define the exact failure modes a normal caller notices over 600 uninterrupted seconds (18,000 frames at 30 Hz, ~35–45 conversational turns, ~45% avatar speaking / ~55% listening, silence, backchannels, and interruptions):

1. **Base identity & still vs. motion separation:**
   - *Still shortcomings (fixed at asset creation, unrecoverable by motion/scheduling):* unnatural skin airbrushing, plastic lighting, asymmetrical gaze artifacts, messy hair across lips, bad webcam perspective, or inconsistent collar/room lighting.
   - *Recoverable from a still + calibrated geometry:* rigid 3D head parallax (`±12°` yaw, `±7°` pitch, `±5°` roll), clean hairline silhouette over fixed room plate, steady eye contact via vestibulo-ocular reflex (VOR), subtle chest/shoulder breathing lag, and monotonic jaw kinematics.
   - *Emergent in motion (physically absent from a single closed-lip still):* upper/lower dental arches and wet speculars during smiles and open vowels (`/ɑ/`, `/ɪ/`), tongue tip on alveolar/interdental consonants (`/l/`, `/t/`, `/θ/`), dynamic nasolabial/glabellar/crow's-feet wrinkles, eyelid crease texture and occlusion over moving irises during blinks, soft collar/neck skin folding, and non-repeating conversational micro-reactions while listening.
2. **Articulation (`closure F1 ≥ 0.90`, `≤ 80 ms` future PCM):** Exact bilabial contact on `/p b m/` ("Bob packed my blue mug"), labiodental tuck on `/f v/` ("Five very fine violets"), genuine lip protrusion on `/u oʊ/`, zero duplicated tooth rows, zero mouth quiver during silence, and anticipatory pre-phonation mouth opening (`40–80 ms` before voice onset) rather than lagging energy-driven jaw flapping.
3. **Affect & active listening:** The caller immediately detects a "frozen puppet waiting for a transcript" or a deterministic nod loop. Credible listening requires eye contact that shifts naturally during a 45 s caller story, subtle brow/cheek micro-responses tied to caller prosody within `100–250 ms` (never waiting for final ASR), restraint during negative stories (`S18`), and zero face reset between listening and speaking.
4. **Conversational timing & duplex floor:**
   - Warm response `p50 ≤ 650 ms`, `p95 < 1,000 ms`, `p99 ≤ 1,500 ms` from intended caller end to *later* of meaningful audible voice and aligned speaking frame.
   - Distinguishing soft backchannels ("mm-hm", "right" in `S05/S07` → keep floor) from genuine answers/redirects ("Right" in `S06`, "Wait, Paris in Texas" in `S09` → yield within **`p95 ≤ 200 ms`**).
   - **Coast-through interruption:** Cutting mid-vowel must kill stale audio and upcoming syllables immediately while letting physical jaw inertia, an ongoing blink, and head momentum settle naturally — zero teleport/pop, zero ghost words after resume, and delivered-history tracking (`S12/S13`) so the LLM never believes the caller heard words that were purged before playback.
5. **Ten-minute stability & media invariants:** 30 **distinct** frames/s at `1280×720` (`≥ 99%` frame deadlines met, zero unexplained `> 100 ms` stalls), A/V presentation skew `p95 ≤ 40 ms` / `p99 ≤ 80 ms` across all 600 s without quartz clock drift, zero VRAM/RAM leak or critical-path swap, and stable voice/identity from minute 0 to minute 10 (`S22`).

---

## 2. Independent Verification of Nora / Nuplex Public Claims

Every claim below was re-verified from public web sources on 29 December 2026 and separated by persona, version, date, and verification status.

### 2.1 Claim-by-Claim Attribution Table

| Claim / Fact | Actual Persona / Version | Source & Date | Status & Boundaries |
|---|---|---|---|
| Nuance Labs founded in Seattle (2025) by former Apple AI researchers Fangchang Ma (CEO), Edward Zhang (CTO), Karren Yang (Chief Scientist) | Company | Company & press coverage; Series A release (Sept 2026) | **Verified public claim** (`nuancelabs.ai`). |
| $50M Series A ($60M total) led by Lightspeed with Accel, South Park Commons, NVIDIA NVentures, Define Ventures | Company | `nuancelabs.ai/press/nuance-labs-series-a-release` (Sept 2026) | **Verified public claim.** Does not disclose serving hardware SKU or inference cost. |
| **Nuplex 1.0** ("Nuance Full-duplex") described as a unified full-duplex audiovisual foundation model predicting audiovisual tokens concurrently rather than a rigid ASR→LLM→TTS→avatar turn-based cascade | **Emma** (explicitly **Nuplex 1.0**) & **Nora** (clip names *"Nuplex"* without minor version) | `nuancelabs.ai/research/meet-emma-the-first-nuplex-persona` (9 Nov 2026); `nuancelabs.ai` | **Company architectural claim (high-level only).** Exact architecture, token schedule, parameter count, and image decoder remain **UNDISCLOSED**. |
| Emma built with extensive licensed actress performance data (secondary sources name Courtney Goffney); Nora video explicitly credits "huge amount of data" from a talented actress (secondary sources name Brinda Dixit) | Emma (9 Nov 2026); Nora (18 Nov 2026) | YouTube `https://www.youtube.com/watch?v=x_U7etyRWhM` ("Introducing Nora, from Nuance Labs", 18 Nov 2026); secondary press | **Verified primary claim (extensive actress capture).** Exact capture hours, rig/multi-camera setup, and per-persona training recipe are **UNDISCLOSED**. Secondary actor attributions are unconfirmed by primary technical docs. |
| **89% timing overlap** with human speakers across **1,785 questions** from recorded human conversations (vs. 35% next-closest baseline) | Emma / Nuplex 1.0 | `nuancelabs.ai/research/meet-emma-the-first-nuplex-persona` (9 Nov 2026) | **Author-reported internal benchmark on own recordings.** Measures reply-timing distribution overlap against partially remote baselines; it is **NOT** a fraction of convincing calls, **NOT** an independent evaluation, and **NOT** a verified 500 ms client-side p95 SLO. |
| **500 ms latency target / floor** | Nuplex 1.0 | `nuancelabs.ai` / press | **Design target / marketing statement**, not an audited glass-to-glass client p95/p99 measurement. |
| Documented limitations: English-only, long pauses mid-sentence, occasional turn-taking misjudgments, expression resets / drifting back to neutral, visual understanding / gaze / lip-sync edges | Emma / Nuplex 1.0 | `nuancelabs.ai` Emma report & independent user tests | **Verified public admission.** Confirms even a $60M datacenter-hosted full-duplex model still struggles with long pauses and expression resets. |
| Transport uses **LiveKit** WebRTC rooms for browser and native clients | Platform API (`app.nuancelabs.ai`, `platform.nuancelabs.ai`) | `docs.nuancelabs.ai/reference/native-apps` | **Verified public API documentation.** Says nothing about server-side GPU renderer or count. |
| Spelling variant **"Tuplex"** | None at Nuance Labs | Web search verification (29 Dec 2026) | **Verified non-existent in Nuance Labs ecosystem.** "Tuplex" is a phonetic/typographical corruption of "Nuplex" (unrelated to Brown University's Tuplex Python data-processing compiler). |
| Local user comparison clip (local read-only, SHA-256 `dd7a3eb3...`) | Nora introduction clip | Local `ffprobe` inspection (29 Dec 2026) | **[Measured local metadata]** `528×480` H.264, `25.0 fps` (`915` frames), `36.664 s`, `44.1 kHz` stereo AAC, `284.5 kbps`. **A prerecorded scripted introduction at 528×480/25 fps CANNOT establish live response latency, interruption speed, 720p30 sharpness, or single-GPU feasibility.** |

### 2.2 Strictly Unknown Internals & Competing Mechanistic Explanations

**Explicitly unknown from all public sources:** Nora's exact Nuplex revision, whether Nora uses a separate replaceable LLM in production, audio/visual codec token rates, total parameter count, neural video renderer family (diffusion vs. flow matching vs. neural codec avatar vs. 3DGS), training data hours/cameras, GPU SKU/count per session (e.g., H100/B200 vs. multi-GPU pipeline), server batching/queue depth, hard cancellation protocol, and true client glass-to-glass p50/p95/p99 latency.

| Competing Hypothesis for Nuplex/Nora | Mechanistic Sketch | Evidence For | Evidence Against / Risks | Distinguishing Observations (Black-Box Tests) |
|---|---|---|---|---|
| **H1: End-to-End Multimodal Token Backbone + Causal Video Diffusion/Flow Decoder (server-class GPU(s))** | Joint audiovisual transformer emits 12.5–25 Hz speech + visual latents (akin to `Joi 1` / `Moshi` + video decoder); hosted on H100/B200 or 2-GPU split. | Matches Nuance's "next audiovisual token prediction" framing, unified rich lighting/hair/clothing coupling, and NVIDIA NVentures backing. | Video diffusion decoders typically incur multi-frame chunk lookahead (`0.3–1.4 s`), struggle with `≤200 ms` lip-exact cancellation, and risk identity drift over long calls. | Rapid mid-vowel cutoffs: if mouth finishes a cancelled phoneme for `200–500 ms` or flashes/resets on hard interrupt, strongly favors chunked video generation; inspect background pixel noise stability during stillness. |
| **H2: Full-Duplex Speech+Motion Latent Transformer Driving a Persona-Specific Neural/3DGS Head Renderer** | Full-duplex 12.5 Hz speech+motion transformer (akin to `FacePlex` / `PersonaPlex` + motion head) predicts continuous 3D/latent motion tokens; a lightweight character-specific neural/3DGS decoder trained on multi-hour studio capture renders 25–30 fps cleanly. | Explains crisp identity consistency, natural blink/gaze persistence through interruptions, low-latency reactions (`<500 ms`), and why each persona requires "huge amounts of actress data" (per-persona neural codec / 3DGS training). | Explains Nuance's admitted "expression resets" less naturally unless the motion transformer's sliding context window drops state; pure 3DGS struggles with free-moving clothing/hair unless hybrid neural shading is used. | Large rapid head turns (`>20°`) and shoulder/clothing folds: strict 3D geometric rigidity with slight collar decoupling favors 3DGS/neural rig; hallucinated background warping or flickering collar texture favors 2D video decoder. |
| **H3: Tightly Coupled Streaming Audio-LLM + Speculative Turn-Taking + Character-Distilled Neural Renderer** | Replaceable streaming LLM (mentioned in Emma report as replaceable in principle) coupled via hidden states/embeddings to a streaming speech+motion predictor and distilled single-character autoregressive decoder (akin to `arXiv:2612.18661` or `Emo-LiveSync`). | Directly reconciles Nuance's Emma note about a replaceable LLM in principle, lower serving cost at scale, and strong factual/reasoning coherence in viral user stress tests (`app.nuancelabs.ai`). | Requires explicit cross-module clock synchronization; pure audio-only motion loses subtle visual-reactive cues unless a parallel visual encoder feeds the behavior head. | Probe semantic-timing decoupling: ask a complex multi-step math/logic puzzle while making sudden facial expressions into the webcam. If visual reaction latency (`~200 ms`) stays decoupled from heavy reasoning delay (`>1 s`), favors split/dual-timescale architecture (H2/H3) over monolithic single-clock decode (H1). |

**Takeaway for local V3 feasibility:** Regardless of whether Nuplex is H1, H2, or H3, **Nuance Labs runs on hosted datacenter GPUs with multi-hour studio actress capture and LiveKit WebRTC delivery**. Replicating Nora's *experience* on one local 16 GB RTX 4070 Ti SUPER without an actress cannot rely on datacenter-scale video diffusion (H1); it can only be approached via an ultra-compact single-identity representation + dual-timescale duplex engine (closest in spirit to a heavily constrained local H2/H3).

---

## 3. Forensic Audit of Actual Shared-GPU `paired02` Data, `coload`, `r2`, and V3 Code

Auditing the actual raw artifacts in `v3/artifacts/live_bench/paired02/`, [`COLOAD.md`](../COLOAD.md), and [`v3/speech/dots.py`](../../../v3/speech/dots.py) alongside the V3 source code exposes **five concrete mechanistic findings** that directly constrain feasibility.

### 3.1 Audit Finding 1 — Why `InstrumentedVoice` Iterator Wait Does NOT Establish GPU Compute

Inspecting [`v3/live_bench/wrappers.py` (L530–L563)](../../../v3/live_bench/wrappers.py#L530-L563), [`v3/live_session/session.py` (L819–L900)](../../../v3/live_session/session.py#L819-L900), [`v3/live_voice/client.py` (L854–L926)](../../../v3/live_voice/client.py#L854-L926), [`v3/live_voice/config.py` (L25–L26)](../../../v3/live_voice/config.py#L25-L26), and [`v3/live_voice/worker.py` (L390–L455)](../../../v3/live_voice/worker.py#L390-L455) proves a structural decoupling between iterator waits and GPU execution:

1. **`InstrumentedVoice._iter_stream()`** (`wrappers.py:530-563`) wraps `next(inner_iter)` with `(wait_start_ns, chunk_ns)` and appends that interval to `active_compute_spans_ns`.
2. **Hidden double-buffering (`1,280 ms` total!):** `Voice` initializes the R2 subprocess with `initial_credit_samples = DEFAULT_MAX_BUFFERED_SAMPLES = 30,720` (`640 ms`, `live_voice/config.py:25`). Independently, `Session` maintains a *second* `30,720`-sample `_pcm_buf` (`640 ms`, `session.py:139`). Together they allow **`61,440` samples (`1,280 ms`)** of asynchronous upstream TTS burst!
3. **False negatives AND false positives in `active_compute_spans_ns`:**
   - Once `Session._pcm_buf` hits `30,720` samples (`paired02/live` Epoch 1 `tk=19`, Epoch 3 `tk=19`), `Session._voice_loop` blocks inside `_enqueue_pcm_chunk()` on `self._pcm_cond.wait()` — measured at **`81` waits totaling `3,793.0 ms`** in `v3/artifacts/live_bench/paired02/test.log`!
   - While `Session._voice_loop` is asleep inside `_enqueue_pcm_chunk()`, the R2 worker process (`worker.py`) **continues saturating the GPU** until `Voice._active.queue` ALSO fills `30,720` samples.
   - When `Session` finally frees 1,600 samples and calls `next(inner_iter)`, a chunk is **already sitting in `Voice._active.queue`**, so `next()` returns in `< 0.1 ms` (recording near-zero `active_compute_spans_ns`), *and immediately sends `CMD_CREDIT` (`client.py:926`)*, triggering a **`~120 ms` GPU compute burst on the R2 worker AFTER `next()` has already returned!**
   - Conversely, if `next()` waits on worker teardown, IPC framing, or initial process scheduling, wait time overstates GPU kernel execution.
   - **Rule for future profiling:** Never attribute GPU contention using Python iterator wait windows; use CUPTI/Nsight Systems kernel timelines or worker-side CUDA events bracketing `_decode_audio_chunk()`.

### 3.2 Audit Finding 2 — Exact Regime Decomposition of `paired02/live` vs `paired02/replay`

Re-analyzing every single rendered frame in `v3/artifacts/live_bench/paired02/{live,replay}/{stages.json,packets.json,trace.jsonl,gpu.csv}` (**[Measured local]**):

| Condition & Sub-Regime | Ticks `n` | Effective FPS | `render_model` p50 / p95 (ms) | `compose` p50 / p95 (ms) | `jpeg` p50 / p95 (ms) | `tick_service` p50 / p95 / max (ms) | Physical Cause Verified in Trace |
|---|---:|---:|---:|---:|---:|---:|---|
| **Replay: Epoch 0 listening** | 30 | 30.11 | 25.13 / 26.41 | 1.57 / 2.08 | 1.68 / 1.94 | 29.44 / 31.00 / 32.61 | Isolated LivePortrait (`torch.compile` FP16); **already misses 25 ms p95!** |
| **Replay: Epoch 1 valid speech** | 40 | 29.99 | 24.98 / 25.43 | 1.46 / 1.56 | 1.68 / 1.73 | 29.71 / 30.42 / 30.97 | Zero TTS GPU load; exact matched PCM bytes (`128,000 B`). |
| **Replay: Epoch 3 valid speech** | 87 | 30.01 | 25.01 / 25.50 | 1.59 / 1.73 | 1.66 / 1.74 | 29.73 / 30.17 / 31.10 | Zero TTS GPU load; exact matched PCM bytes (`276,480 B`). |
| **Live: Epoch 0 & 2 listening** | 30 / 18 | 30.11 / 29.98 | 25.01 / 26.25 | 1.48 / 1.95 | 1.69 / 1.85 | 29.22 / 30.84 / 32.94 | No active TTS; matches replay within 0.2 ms. |
| **Live: Epoch 1 `tk=5..34` (continuous TTS burst)** | 30 | **16.36** | **46.46 / 50.17** | **11.19 / 17.62** | 1.69 / 1.76 | **60.86 / 67.13 / 68.39** | Both 30,720-sample buffers filling; GPU 100% saturated (`gpu.csv` 98%). |
| **Live: Epoch 1 `tk=35..44` (credit-paced TTS)** | 10 | **23.26** | **25.41 / 57.60** | **1.67 / 6.92** | 1.61 / 1.64 | **30.03 / 67.68 / 67.74** | Every 4.8 ticks (160 ms), 1 credit wakes `dots` → hits 2 frames (`50.5 ms, 67.7 ms`), then 2–3 clean frames (`29.8 ms`)! |
| **Live: Epoch 3 `tk=6..46` (active TTS)** | 41 | **17.70** | **45.79 / 57.32** | **4.72 / 17.64** | 1.74 / 1.80 | **57.94 / 67.61 / 69.87** | Identical collapse to Epoch 1 while TTS is actually running. |
| **Live: Epoch 3 `tk=47..92` (POST-TTS-EOF drain!)** | **46** | **30.10** | **24.98 / 25.44** | **1.44 / 1.56** | 1.68 / 1.76 | **29.57 / 30.40 / 31.05** | **TTS already finished (`EOF`)! 52.9% of Epoch 3 speech ticks had ZERO concurrent TTS**, falsely inflating reported Epoch 3 turn rate from `17.70 fps` to `22.76 fps`! |

**Pooled `127`-tick & lead-buffer verification:** Across all `127` valid speech ticks (`40` ep1 + `87` ep3), `paired02/live` hits **`67.57 ms` p95** (`69/127` >33.3 ms) vs `paired02/replay` **`30.35 ms` p95** (`0/127` >33.3 ms). Smoothing live arrival purely with extra playout lead would have required **`+900.2 ms`** (turn 1) and **`+916.3 ms`** (turn 2)—independently falsifying buffering as a fix.

**Critical empirical proof of linear GPU serialization:**
During continuous burst (`paired02/live` Epoch 1 `tk=5..33`), frames strictly alternate in exact 2-tick periods (`odd: mod≈45.6 ms, cmp≈17.5 ms, tot≈66.5 ms`; `even: mod≈49.5 ms, cmp≈4.7 ms, tot≈57.5 ms`), totaling **`124.0 ms` per 2 video frames + 1 `dots` patch** (`7,680` samples arrive every 2 ticks). Compare to isolated work:
- 2 isolated LivePortrait frames (GPU): `2 × (25.0 + 1.5) = 53.0 ms` (+ `6.0 ms` CPU = `59.0 ms`).
- 1 isolated `dots` eager patch (GPU, from `COLOAD.md` / `R2`): `74.9–85.2 ms`.
- **Sum of serialized isolated GPU work:** `53.0 + 74.9 = 127.9 ms` vs. **`124.0 ms` measured** (`~97%` pure serialization!).
- **Steady-state credit-paced conservation check:** In one `160 ms` period (4.8 video ticks + 1 `dots` patch), GPU demand is `4.8 × 26.5 + 74.9 = 202.1 ms` → predicted serialized throughput `30 × (160 / 202.1) = 23.75 fps` vs. **`23.26 fps` measured** in `paired02/live` `tk=35..44`!

### 3.3 Audit Finding 3 — Why `compose_ns` Exploded `11.3×` (`1.56 ms → 17.61 ms`)

Inspecting [`v3/portrait/render.py` (L809–L819)](../../../v3/portrait/render.py#L809-L819) and [`v3/portrait/compose.py` (L390–L416)](../../../v3/portrait/compose.py#L390-L416) reveals why `compose_ns` spikes to `17.5 ms` under co-load even though `render_delta_exp()` *already* called `ev.synchronize()` right before `compose()`:
1. `_compose_cuda()` executes ~20 small 720p PyTorch kernels interleaved with **five blocking GPU→CPU synchronization points every frame**:
   - `bool(self._g_seam_ring.any())` (`compose.py:394`) — syncs the GPU every frame on a **static mask that never changes!**
   - `float(seam_diff[self._g_seam_ring].mean().item())` (`compose.py:394`) — blocking D2H sync #2.
   - `bool(pure_bg.any())` (`compose.py:410`) — blocking D2H sync #3.
   - `float((fr_u8[pure_bg] - bg_u8[pure_bg]).abs().mean().item())` (`compose.py:413`) — blocking D2H sync #4.
   - `u8_gpu.cpu().numpy()` (`compose.py:417`) — blocking `2.76 MB` D2H readback #5 (followed by CPU `frame_rgb.copy()` in `stamp_disclosure_and_evidence()` and CPU `cv2.cvtColor` + `cv2.imencode` JPEG!).
2. Because `v3.live_render` (R1 process) and `v3.live_voice` (R2 process) own **separate CUDA contexts without MPS**, every blocking host sync inside `_compose_cuda()` can yield the GPU to an active `dots` CUDA time-slice (`~15–17 ms` hardware context preemption quantum!), producing the exact bimodal `4.7 ms / 17.5 ms` distribution observed in both `paired02` and `coload` (`compose <=3ms: 37`, `3..10ms: 176`, `>10ms: 56` with `p50=17.74 ms`).

### 3.4 Audit Finding 4 — Hidden Async CUDA Timing Trap in `v3/speech/dots.py`

Auditing [`v3/speech/dots.py` (L1732–L1764)](../../../v3/speech/dots.py#L1732-L1764) against raw timestamps in `v3/artifacts/r2/dots_gpu_{eager,opt}_pair/trace.jsonl` exposed a **2× underreporting bug** in `push_text_token.service_ns`:
- `self._native.push_text_token(tid)` returns an **asynchronous CUDA tensor** (`raw_out`). `dots.py` stops `service_ns` *before* calling `_normalize_pcm_output(raw_out)`, which blocks on `raw_out.detach().float().cpu().numpy()`, and only *afterward* emits the `push_text_token` trace timestamp.
- **Measured consequence on RTX 4070 Ti SUPER (`warm_complete_feed`, 160 ms/patch):**
  - **`dots` eager BF16:** `service_ns = 70.0 ms` (launch only) vs. **true GPU wall time = `84.5–86.0 ms/patch` (`53.3%` GPU duty)** during `push_text_token` and **`74.0–75.4 ms/patch` (`46.6%` duty)** during `finish_text` (`overall warm RTF = 0.530`).
  - **`dots --optimize` BF16 (CUDA graphs):** `service_ns = 25.5–34.4 ms` (launch only) vs. **true GPU wall time = `57.0–66.2 ms/patch` (mean `61.6 ms`, `38.5%` GPU duty)** during `push_text_token` and **`47.0–51.5 ms/patch` (`30.6%` duty)** during `finish_text` (`overall warm RTF = 0.401`, cold compile **`63.94 s`**, first patch **`134.6 ms`** after **`60.3 ms`** prefill).
- Furthermore, inspecting upstream `dots_tts/runtime_double_streaming.py` (`4cf7d6b1`, L400–L467, local `v3/.local/r2/src/...`) confirms `DoubleStreamingSession._prefill_pair_prompt()` **reloads the WAV file from disk, re-runs speaker encoder + VAE encoder + full prompt prefill + 1 dummy tail patch on EVERY single utterance** (`58–60 ms` isolated, `113.3 ms` co-loaded), and `config.json` shows the `180.9M`-param `vocoder.safetensors` runs in **FP32 (`690.1 MiB`) with `use_cuda_kernel: false`** (unfused PyTorch SnakeBeta kernels!).

### 3.5 Audit Finding 5 — Exact Per-Frame Hardware Roofline of Local Renderers

Using exact PyTorch `meta`-tensor MAC tracing on [`v3/portrait/liveportrait_model.py`](../../../v3/portrait/liveportrait_model.py), [`v3/flex1/model.py`](../../../v3/flex1/model.py), and measured local traces on this RTX 4070 Ti SUPER (66 SMs @ `2,775 MHz` observed → **`93.77 TFLOP/s` dense FP16/FP32-acc Tensor peak**, `672.3 GB/s` GDDR6X):

| Renderer (Local Measured / Audited) | Live Per-Frame Params | Exact Per-Frame Compute / Architecture | Isolated GPU Time (p50 / p95) | Implied Isolated GPU Duty @ 30 Hz | Cached Resident VRAM (alloc / res) | Visual Gate Status |
|---|---:|---|---:|---:|---:|---|
| **LivePortrait `W+G+S`** (`paired02`, `coload`) | `100.94M` (`192.5 MiB` FP16) | **`616.82 GMACs` = `1,233.65 GFLOPs`** (`W`: 342.1 + `G`: 891.6 GFLOPs; **`37.01 TFLOP/s` @ 30 fps**!) | `25.0 / 25.5 ms` (`+1.56 ms` compose) | **79.7%** (already 52.6% of FP32-acc peak!) | `724 / 1,090 MiB` (`1,374 MiB` NVML) | **Rejected** (2D warp drift, soft teeth, flat acting) |
| **LivePortrait TensorRT FP16 (roofline)** | `100.94M` | `1,233.65 GFLOPs` (hard roofline @ 75% FP32-acc peak = `17.5 ms`; community RTX 4070 reports `18–25 ms`) | `~18.0 ms` **[Roofline / ext. ref, unmeasured]** | **54.0%** | `~1,100 MiB` | **Same rejected visual ceiling** |
| **FLEX-1 cached FP32 / BF16** (`FLEX1_RUN.md`) | `118.78M` (`_head_transformer` 162.4M total incl. enc.; `63.6M` unloaded) | 32×32×768 8-layer expr transformer + StyleGAN2 UV decoder (`58,361` 3DGS) + `gsplat` 512² | FP32: `15.84 / 16.38 ms`<br>BF16: **`10.63 / 10.98 ms`** | FP32: `47.5%`<br>BF16: **`31.9%`** (512² only) | `608 / 736 MiB` (FP32) | **Rejected** (`call_probe` 1270² SSAA FP32 = `23.2 ms` p95: soft lower teeth, glassy eyes, rigid collar) |
| **UIKA cached FLAME LBS + 3DGS** (`UIKA_RUN.md`) | FLAME LBS + `133,541` canonical 3DGS (`8.66 MiB`) | Linear blend skinning + root quat rotation + `diff-gaussian-rasterization` 512² | **`4.59 / 5.01 ms`** GPU (`4.88 / 5.30 ms` +D2H) | **`13.8%–15.0%`** (512² only) | `872 / 974 MiB` (`~330 MiB` if unused shape/pose dirs pruned) | **Open/Weak dynamics** (static canonical color/opacity → blink crease speckles, soft mouth interior, rigid collar) |
| **FlashHead Pro 512² / 720²** (`VIDEO_CEILING.md`) | `~1.3B` DiT + Wan VAE + wav2vec2 | 28-frame (`1.12 s`) audio-conditioned video diffusion chunks @ 25 Hz | 512²: **`205 ms/frame`** (`4.85 fps`)<br>720²: **`460 ms/frame`** (`2.18 fps`) | **615% / 1,380%** @ 30 Hz | `6,196 / 7,512 MiB` (512²); `8,801 / 10,194 MiB` (720²) | **Offline teacher candidate only** (`680 ms` lid stall, iris smear at 252–253) |

**Also audited in `COLOAD.md` and `live_browser`:**
- **Hidden FFmpeg `h264_nvenc` buffering:** Pipe-enqueue vs. AVC NALU stdout proved a **2-frame (`67.38 ms` p50) internal FFmpeg buffer** (`encode_tail_after_pipe` dropped to **`1.60 ms`** on EOF flush; NVENC ASIC utilization was only **`1–2%`**!). Live R4 MUST use zero-delay NVENC (`-zerolatency 1` / direct NVENC SDK) with GPU NV12 input.
- **Browser audio-master playout (`playout_core.js`, `worklet_processor.js`):** Current `v3.live_browser` uses WebSocket JPEG (`~92 KiB/frame` = `22.1 Mbps` loopback), `DEFAULT_PRIME_TICKS = 2` (`66.7 ms` playout prime), and caps audio-output-latency compensation at `(maxUnackedTicks - 3) * 33.33 ms = 100 ms` (`playout_core.js:762`). It has **no microphone capture, no WebRTC/LiveKit, no AEC, and no host browser measurement yet**.

---

## 4. Quantitative Necessary Conditions & Realistic Headroom (10-Minute Offline Call)

Let $T_f = 1000/30 = 33.333\text{ ms}$ be the exact 30 Hz video period (`1,600` samples @ 48 kHz). Over a 600 s call (`18,000` distinct frames, ~40 turns, worst-case 60 s continuous speech monologue + interruptions), **four simultaneous mathematical inequalities** are necessary for feasibility.

### Condition 1 — Conservation of GPU Time (Sustained Throughput & Headroom)

Because `paired02` and `coload` prove `~97%` linear serialization between compute-bound video and TTS on this 66-SM GPU (even optimistic MPS overlap of heterogeneous kernels rarely exceeds `10–15%`), total fractional GPU occupancy during active speech must satisfy:
$$U_{\text{gpu}} = \frac{u_{\text{vid}} + u_{\text{tts,steady}} + u_{\text{mot,gpu}} + u_{\text{llm,gpu}}}{1 - u_{\text{bg}}} \;\le\; U_{\max} \approx 0.75\text{ (target } \le 0.65\text{ for burst recovery)}$$
where $u_{\text{vid}} = g_{\text{vid}} / 33.333\text{ ms}$, $u_{\text{tts,steady}} = t_{\text{patch}} / 160\text{ ms}$, and $u_{\text{bg}} \in [0.04, 0.10]$ covers desktop compositor + Chromium hardware WebRTC decode/display + NV12/NVENC overhead.
- **Hard instability boundary:** $U_{\text{gpu}} \ge 1.00$ guarantees unbounded backlog (video fps collapse OR audio starvation) on any sustained speech turn (e.g., `S17`/`L04`/60 s passages).
- **Necessary renderer bound with `dots --optimize` ($u_{\text{tts}} = 61.6/160 = 0.385$) and $u_{\text{bg}} = 0.10$:**
  $$u_{\text{vid}} \le 0.75 \times (1 - 0.10) - 0.385 = 0.290 \implies \mathbf{g_{\text{vid}} \le 9.7\text{ ms}}$$
  (Relaxing $U_{\max}$ to $0.85$ with zero GPU motion/LLM yields $g_{\text{vid}} \le 12.7\text{ ms}$, leaving minimal headroom for startup bursts!)

### Condition 2 — Non-Preemptive Tail-Latency Blocking Quantum (`p95 ≤ 25 ms`, `p99 ≤ 33.33 ms`)

Even if $U_{\text{gpu}} \ll 1.0$, Ada Lovelace consumer GPUs do **not** offer hardware MIG partitioning, and CUDA graphs / large kernels cannot be preempted cleanly at sub-millisecond cost across processes. If a video frame becomes ready just after a non-video GPU quantum of duration $B_q$ starts executing, worst-case frame completion latency is:
$$L_{\text{frame,worst}} \;\ge\; \frac{g_{\text{vid}} + B_q}{1 - u_{\text{bg}}} + c_{\text{ovh}} \;\le\; 25.0\text{ ms (p95)} \quad\text{and}\quad \le 33.33\text{ ms (p99)}$$
where $c_{\text{ovh}} \approx 1.8\text{ ms}$ covers CPU motion step (`~1.0 ms` measured in `paired02`) + NVENC zero-delay completion (`1.6 ms` async on ASIC, `~0.8 ms` sync/packetization). Therefore:
$$\mathbf{B_{\max}(\text{p95}) \;\le\; 25.0(1 - u_{\text{bg}}) - g_{\text{vid}} - 1.8(1 - u_{\text{bg}})}$$

| Video GPU Time $g_{\text{vid}}$ | $B_{\max}$ for `25 ms` p95 ($u_{\text{bg}}=4\% / 10\%$) | $B_{\max}$ for `33.33 ms` p99 ($u_{\text{bg}}=4\% / 10\%$) | Survives Unsplit `dots --optimize` (`61.6 ms`)? |
|---:|---:|---:|---|
| `26.6 ms` (Current LivePortrait) | **`−4.3 / −5.7 ms`** (Impossible) | `+3.7 / +1.8 ms` | **NO** |
| `18.0 ms` (Optimistic LP TRT) | `+4.3 / +2.9 ms` | `+12.3 / +10.4 ms` | **NO** |
| `11.5 ms` (FLEX-1 BF16 + GPU compose) | `+10.8 / +9.4 ms` | `+18.8 / +16.9 ms` | **NO** (needs `B_q ≤ 8 ms`) |
| **`6.0 ms` (UIKA / Specialized 3DGS + GPU compose)** | **`+16.3 / +14.9 ms`** | **`+24.3 / +22.4 ms`** | **NO** (needs `B_q ≤ 8–12 ms`) |

**Key proof:** *Neither* faster rendering alone *nor* faster scheduling alone satisfies Conditions 1 and 2. Every non-video GPU workload (TTS LLM/DiT/vocoder steps, optional GPU LLM decode/prefill, optional GPU motion) **must** yield to the 30 Hz video deadline in micro-quanta of **`B_q ≤ 8 ms`**!

### Condition 3 — Can Scheduling Alone Ever Suffice? (10-Minute & 60-Second Simulation Proof)

**Worked simulation specification (reproducible on CPU, zero GPU required):** Discrete-event single-GPU priority queue over `18,000` periodic 30 Hz frames (`600 s`, $T_f = 33.333\text{ ms}$), `~40` randomized turns (`seed=42`, `3–11 s` speech / `4–11 s` listening, `45%` speaking duty, `25%` interrupted, `2`-patch `320 ms` TTS startup burst per turn, `cpu_ovh = 1.8 ms`, `bg_gpu_frac = 4%` nominal and `10%` Chromium WebRTC stress), plus a worst-case `60 s` (`1,800`-frame, `375`-patch) `100%`-speech monologue stress test tied strictly to measured RTX 4070 Ti SUPER stage timings (`LP 26.6 ms`, `FLEX-1 BF16 11.5 ms`, `Spec-3DGS 6.0 ms`, `dots` eager `85.2 ms`, `dots --optimize` `61.6 ms`).

| Configuration (10-Min Call: 18,000 frames / 60-s Monologue Sensitivity) | $U_{\text{gpu}}$ (4% / 10% bg) | 10-min Speech `p95 / p99` (ms) | `≤33.33 ms` Deadlines | Max TTS Lag (10-min / 60-s @ 10% bg) | Verdict vs. `TRIALS.md` |
|---|---:|---:|---:|---:|---|
| **0a. Current V3** (`LP 26.6 ms` + `dots` eager `85.2 ms`, FIFO 2-proc) | `1.39 / 1.48` | `62,508 / 66,172` | `0.7%` | `67,277 ms` / unbounded | **FAIL** (matches `coload` `6.3 s` backlog in `15.6 s`) |
| **0b. Scheduling-ONLY on Current V3** (`LP 26.6 ms` + `dots` eager, idealized `2 ms` preemption + video prio + KV cache) | `1.39 / 1.48` | `31.6 / 31.6` | `100%` (video only!) | **`242,899 ms`** (catastrophic audio starvation!) | **FAIL — PROVES SCHEDULING ALONE CANNOT SUFFICE** |
| **0c. Scheduling-ONLY + `dots --optimize`** (`LP 26.6 ms` + `61.6 ms`, idealized `2 ms` preemption + KV cache) | `1.23 / 1.32` | `31.6 / 31.6` | `100%` (video only!) | **`92,884 ms`** (catastrophic audio starvation!) | **FAIL — STILL >100% GPU DEMAND** |
| **0d. LP-TRT (`18.0 ms`) + `dots --optimize`** (`5 ms` / `2 ms` quanta) | **`0.96 / 1.03`** | `25.3 / 25.8` (5 ms) | `100%` | `297 ms` / **`4,216 ms`** @ 10% bg! | **FAIL** (cliff collapse under real browser GPU load) |
| **3a. FLEX-1 BF16 (`11.5 ms`) + `dots --optimize` UNSPLIT (`61.6 ms` burst)** | `0.76 / 0.81` | **`70.1 / 76.8`** | `78.6%` | `176 ms` / — | **FAIL** (architectural speedup without micro-quanta fails tail!) |
| **3b. FLEX-1 BF16 (`11.5 ms`) + `dots --optimize` SPLIT (`8 ms` quanta)** | `0.76 / 0.81` | `21.2 / 21.9` | `100%` | `200 ms` / `226 ms` | **PASS (tight)** (`22.9 ms` p95 @ 10% bg; fragile to GPU motion) |
| **4a. Spec-3DGS (`6.0 ms`) + `dots --optimize` UNSPLIT (`61.6 ms` burst)** | `0.59 / 0.63` | **`64.4 / 71.0`** | `86.0%` | `147 ms` / — | **FAIL** (proves even `6 ms` renderer fails without micro-quanta!) |
| **4b. Spec-3DGS (`6.0 ms`) + `dots --optimize` SPLIT (`8 ms` quanta) + CPU LLM** | **`0.59 / 0.63`** | **`15.2 / 16.1`** | **`100%`** | **`160 ms` / `170 ms`** | **PASS WITH HEADROOM** (`15.2 ms` p95 @ 10% bg; survives 60 s monologue) |
| **4c. Spec-3DGS (`6.0 ms`) + Fast/Q4 TTS (`32 ms`, `8 ms-q`) + GPU 4B LLM (`9 ms-q`)** | **`0.40 / 0.42`** (TTS+vid) | **`15.1 / 16.3`** | **`100%`** | **`194 ms` / `91 ms`** | **PASS WITH LARGE HEADROOM** (`15.1 ms` p95 even with GPU LLM bursts!) |
| **2a. PersonaPlex-7B INT4 (`30 ms`/80 ms UNSPLIT) + Spec-3DGS (`6.0 ms`)** | `0.58 / 0.62` | **`35.5 / 38.5`** | `96.3%` | `150 ms` | **FAIL** (fails `≤25 ms` p95 & `≥99%` unless step is split!) |
| **2b. PersonaPlex-7B INT4 (`30 ms`/80 ms SPLIT `8 ms-q`) + Spec-3DGS (`6.0 ms`)** | `0.58 / 0.62` | `15.2 / 16.1` | `100%` | `156 ms` | **COMPUTE PASS** (fails VRAM/quality checks below) |

#### Duty Cycles and Worst Simultaneous Overlap Window

Across a 10-minute duplex call, subsystems have sharply different duty cycles; **sizing for average duty fails during the `150–400 ms` turn-onset and interruption-recovery bursts**:

| Call Phase (Typical 10-Min Duty) | Active Simultaneously on GPU (SM / ASIC) | Active Simultaneously on 6-Core CPU | Worst-Case Overlap Hazard |
|---|---|---|---|
| **Listening / Silence (`~50%`)** | `30 Hz` 3DGS + compose (`18%`), NVENC (`1–2%` ASIC), Chromium decode (`4–8%`) → **`~22–26%` GPU** | `Zipformer int8` (`~0.15` core), `Smart Turn` (`15 ms` bursts), `Behavior/Motion` (`<0.05`), `LiveKit` + `Chromium` (`~1.2`) | Lowest GPU load; risk is *visual* (idle loops, frozen face, drift). |
| **Turn-Onset Burst (`~5%`, `150–400 ms` per turn — WORST OVERLAP)** | `30 Hz` 3DGS (`18%`) + **TTS 2-patch startup fill (`100%` demand until 320 ms buffered)** + *(Path 4B: GPU LLM prefill+decode `100%` demand)* + Chromium (`6–10%`) + NVENC | *(Path 4A: CPU `Qwen3-4B` 3–4 threads + DDR5 BW saturation)* + continuous `Zipformer` + `Smart Turn` + `LiveKit` + `Chromium` | **Peak GPU/CPU contention.** Unsplit TTS/LLM bursts break `25 ms` p95; CPU DDR5 saturation doubles LLM TTFT on Path 4A. |
| **Steady Speaking (`~40%`, up to `60 s` continuous)** | `30 Hz` 3DGS (`18%`) + paced TTS (`38.5%` `dots-opt` or `20%` fast TTS) + Chromium (`6–10%`) + NVENC → **`~42–63%` GPU** | Continuous `Zipformer` (listening for overlap/interrupt!), `Motion` (`~1 ms/tick`), `LiveKit` + `Chromium`, occasional LLM continuation | Sustained GPU conservation test ($U_{\text{gpu}} \le 0.75$ mandatory) + TTS KV VRAM climb (`7,436 MiB` risk if uncapped). |
| **Mid-Vowel Interruption & Replacement (`~5%`, `S09/S10`)** | Old TTS abort (`<1 ms`) + immediate `30 Hz` 3DGS coast-through + new LLM prefill + new TTS startup fill + Chromium track/epoch switch | Fast double-talk onset + AEC + `Smart Turn` + `Session` epoch bump & motion rewind + `LiveKit` track handover | Stale PCM leaking past `200 ms`, face/eyelid snap, or orphaned GPU workspace leaking memory/latents across turns. |

### Condition 4 — End-to-End Warm Turn Latency, Interruption, Clock Drift, CPU/RAM/VRAM/Disk Bounds

#### 4.1 Warm Turn Response Critical Path (`p50 ≤ 650 ms`, `p95 < 1,000 ms`, `p99 ≤ 1,500 ms`)

From annotated caller intended speech end to `max(first_meaningful_audible_sound, first_aligned_speaking_frame)` at the user's speakers/display:
$$L_{\text{turn}} = L_{\text{cap+ASR}} + L_{\text{endpoint}} + L_{\text{LLM,prefill}} + L_{\text{LLM,quota}} + L_{\text{TTS,useful}} + \max(0,\, L_{\text{mot}} + L_{\text{ren+enc}} - L_{\text{audio\_prime}}) + L_{\text{net+play}}$$

| Stage (Same-Trace Breakdown) | Current V3 (Unoptimized) | Path 4A: Spec-3DGS + KV-Cached `dots-opt` + **CPU `Qwen3-4B Q4_K_M`** | Path 4B: Spec-3DGS + `≤3.2 GiB` Fast/Q4 TTS + **GPU `Qwen3-4B Q4_K_M`** | Adversarial p95 (Hesitant Turn / CPU Contention) |
|---|---:|---:|---:|---:|
| Mic capture (20 ms) + WebRTC AEC + Zipformer int8 tail | `60 ms` | `50 ms` | `45 ms` | `70 ms` |
| Turn endpoint pause + Smart Turn v3.2 CPU (`~12–25 ms`) | `250 ms` | `180 ms` (`120–220 ms` clear turn + spec draft) | `160 ms` | `380 ms` (hesitant pause `S03`) |
| LLM incremental prefill (30–40 new toks, cached prefix KV) | `150 ms` | `80–120 ms` (Ryzen 7600X 3t AVX-512; **UNMEASURED**) | **`20–35 ms`** (GPU 4070 Ti SUPER) | `220 ms` (CPU contended) |
| LLM first speakable prefix (`4–6` tokens to meet `dots` quota `3` + holdback `1`) | `250 ms` | `180–250 ms` (at `20–28 tok/s` CPU DDR5; **UNMEASURED**) | **`45–60 ms`** (at `~100 tok/s` GPU) | `420 ms` (at `12 tok/s` CPU DDR5 contention) |
| TTS onset to useful speech + motion lookahead (`≤80 ms` inside `160 ms` PCM lead) | `509 ms` (co-load `dots` eager) | `250 ms` (`dots-opt` KV-cached: `~195 ms` to first useful + `60 ms` to 160 ms; **KV cache UNMEASURED**) | **`110–150 ms`** (e.g. Q4/0.6B/streaming TTS; **UNMEASURED**) | `360 ms` (unsmoothed pause/long prompt) |
| Render + compose + zero-delay NVENC (overlaps audio prime if `≤33 ms`) | `+190 ms` (2-frame FFmpeg + LP) | `+15 ms` (marginal after PCM lead) | `+10 ms` | `+25 ms` |
| Loopback LiveKit SFU + Opus 20 ms + AudioWorklet prime (1–2 ticks) + OS audio + 60 Hz vsync | `140 ms` | `75 ms` (zero-jitter loopback, 1-tick prime = `33 ms`) | `65 ms` | `110 ms` |
| **Overlapped Critical Path Total** | **`~1,550 ms`** (**FAIL**) | **`~760–880 ms` p50** (misses `650 ms` p50 unless speculative LLM drafting + `80 ms` onset lead work!) | **`~460–520 ms` p50** (**PASS**; p95 `~750–900 ms`) | **`~1,585 ms`** (CPU Path 4A breaches `1,000 ms` p95!) |

**Crucial latency insight:** On **Path 4A (CPU `Qwen3-4B`)**, `dots`'s measured `110 ms` initial silence + `258 ms` to 160 ms useful PCM (`dots_gpu_opt_pair`) PLUS `~260–370 ms` of CPU LLM prefill + first 5 tokens ALREADY consumes `~520–630 ms` **before** endpointing (`180 ms`), ASR (`50 ms`), and playback (`75 ms`)! Without either (a) **speculative LLM prefill/drafting starting 200 ms *before* endpoint commit** (`V3_ONE_AVATAR_PLAN.md §2.2`), OR (b) moving the 4B LLM onto the GPU (**Path 4B**), warm `p50 ≤ 650 ms` and `p95 < 1,000 ms` will miss even with a `6 ms` renderer!

#### 4.2 Hard Interruption Latency (`p95 ≤ 200 ms`, `p99 ≤ 350 ms`)

- **Sender clear ≠ receiver flush:** Even if `Session.interrupt()` + `Voice.cancel()` stops GPU work in `0.38 ms` (measured in `R2` cancel receipt), audio already pushed into WebRTC/LiveKit + browser AudioWorklet + OS audio buffer continues playing unless gated on the client.
- **Necessary budget for `≤ 200 ms` vocal stop:**
  - Mic capture (`20 ms`) + onset/AEC double-talk detection (`40–60 ms`) + fast local **reversible** AudioWorklet gain duck (`≤ 5 ms` to fade out, preventing audible stale words during confirmation!) + actor takeover confirmation (`40–80 ms`) + epoch bump & old track-pair retirement (`≤ 10 ms`) + OS audio output drain (`15–30 ms` ALSA/PipeWire low-latency; **note: Bluetooth/high-latency sinks >80 ms will breach 200 ms regardless of software!**).
  - **Irreversible sender exposure cap:** Must stay **`≤ 40 ms` (`1,920` samples)** (`V3_ONE_AVATAR_PLAN.md §3.1`), NOT `1,280 ms` as currently buffered across `Voice` + `Session` if pushed eagerly to transport!
  - **Clean resume gap:** Prewarmed silent alternate LiveKit track pair (or local AudioWorklet epoch gate on loopback WebRTC DataChannel/track switch) avoids `300–800 ms` WebRTC ICE/track renegotiation freezes.

#### 4.3 Clock Drift Over a 10-Minute (`600 s`) Call

Standard PC motherboards, USB microphones, and browser `AudioContext` output clocks have independent quartz tolerances of **`±20 to ±200 ppm`** (cheap USB headsets can exceed `300–500 ppm`):

| Relative Clock Skew | Accumulated Drift over 600 s | Samples @ 48 kHz | Video Frames @ 30 Hz | Impact on `TRIALS.md` (`p95 ≤ 40 ms`, `p99 ≤ 80 ms`) |
|---:|---:|---:|---:|---|
| `20 ppm` | `12.0 ms` | `576` | `0.36` | Safe if initial alignment `< 20 ms` |
| `50 ppm` | `30.0 ms` | `1,440` | `0.90` | Consumes 75% of `40 ms` p95 A/V skew budget |
| **`100 ppm`** | **`60.0 ms`** | **`2,880`** | **`1.80`** | **DIRECTLY VIOLATES `40 ms` p95 SKEW GATE** (and causes AudioWorklet underrun/overflow every ~5 min!) |
| **`200 ppm`** | **`120.0 ms`** | **`5,760`** | **`3.60`** | **VIOLATES `80 ms` p99 SKEW GATE & CAUSES VISIBLE LIP DESYNC + BUFFER OVERFLOW** |

**Necessary architectural fix:**
1. **Playback side:** Server MUST pace video production against **browser-reported `AudioWorklet` played-sample feedback (`ack`)** (not open-loop `CLOCK_MONOTONIC` alone!), or adjust fractional video release deadlines continuously so `Session` production rate locks onto the physical audio DAC crystal without stretching speech pitch. Note that `v3/live_session/session.py` currently paces on `EpochPacer` (`host-monotonic`) with a hard 6-tick ack stall! If the DAC runs `100 ppm` slower than `CLOCK_MONOTONIC`, `EpochPacer` hits ack backpressure every `~1,000 s` (or earlier if prime buffer is 2 ticks); if the DAC runs `100 ppm` faster, the AudioWorklet **starves/underruns** every `~333 s` (inside a 10-minute call!) unless `Session` tracks `clock_drift_ppm` and slightly speeds up tick release (still exact `1,600` samples/tick!) to keep receiver queue depth centered at 2–3 ticks!
2. **Capture side:** Caller 16 kHz mic capture clock MUST remain strictly separate from 48 kHz playout with online `ClockMapping(offset, drift_ppm, uncertainty)` (`v3.eval.schema` / `avatar-av-sync`) before computing `intended_end → response` latency.

#### 4.4 Full-Machine Resource Budget (VRAM, CPU 6 Cores, DDR5 RAM, and 20 GiB Free Disk!)

**VRAM Budget on RTX 4070 Ti SUPER (`16,376 MiB` card / `14,080 MiB` operating ceiling):**

| Component | Current V3 (2-proc) | Alt 1 (FlashHead Pro Live) | Alt 2a / 2b (PersonaPlex INT8 / INT4 + 3DGS) | **Path 4A (Spec-3DGS + `dots-opt` + CPU LLM)** | **Path 4B (Spec-3DGS + `≤3.2 GiB` TTS + GPU 4B LLM)** |
|---|---:|---:|---:|---:|---:|
| Desktop + Chromium (WebRTC H.264 decode + compositor) | `2,000` | `2,000` | `2,000` / `2,000` | `2,000` | `2,000` |
| Resident TTS (steady + long-utterance KV/vocoder spike) | `6,156 + 1,280` | `6,156 + 1,280` | `9,900+500` / `6,250+500` *(all-in-one S2S)* | `6,338 + 600` *(capped context + KV snapshot)* | `3,200 + 300` *(Q4/FP8 `dots` or `Qwen3-TTS-0.6B`)* |
| Resident LLM (GPU `Qwen3-4B Q4_K_M` + 4k Q8 KV) | `0` (CPU) | `0` (CPU) | `0` (inside S2S) | `0` (CPU) | `3,400` |
| Portrait renderer + compositor (cached identity) | `1,374` | `6,912` (512²) | `974` | `850` | `850` |
| Audio-to-motion / behavior head | `0` (CPU) | `0` | `400` | `150` | `150` |
| NVENC + rotating 720p RGBA/NV12 surface ring (≥3) | `238` | `400` | `450` | `450` | `450` |
| Shared CUDA runtime / single-owner transient scratch | `600` | `600` | `600` | `600` | `800` |
| **Estimated Peak Full-Desktop VRAM (MiB)** | `11,648` | **`17,348` (OOM!)** | **`14,824` (FAIL)** / `11,174` | **`10,988`** (`+3,092` margin) | **`11,150`** (`+2,930` margin) |

**CPU & Host RAM Budget (Ryzen 5 7600X: 6 physical cores / 12 threads, `30.44 GiB` RAM, zero critical-path swap):**
- **Memory bandwidth bottleneck on Path 4A:** Dual-channel DDR5 sustains `~55–75 GB/s` practical stream bandwidth. `Qwen3-4B Q4_K_M` (`~2.7 GiB` weights) reads `2.7 GB/token` → physical ceiling `20–27 tok/s` alone on 3–4 threads, dropping to **`~12–18 tok/s`** if contending with Chromium + LiveKit + `Zipformer int8` (`~0.13` core, `~150 MiB`) + `Smart Turn v3.2` (`8.6 MB` ONNX, `~12–25 ms` bursts) + `Motion` (`~1 ms/tick`) + `dots` Python RSS (`4.9–5.2 GiB` active, **`14.5 GiB` load-time spike** measured in `COLOAD.md`!).
- **CRITICAL RAM SPIKE FINDING:** In `COLOAD.md`, host RAM hit **`18,642 MiB`** during TTS load (`tts_worker` spiked to `14.5 GiB` RSS and triggered **`+132 MiB` host swap**!). Adding `Qwen3-4B` (`~3.5 GiB`), Chromium (`~2.0 GiB`), LiveKit (`~0.5 GiB`), and R1 renderer (`~2.2 GiB`) during simultaneous startup would hit **`~26.8 GiB` RAM** — dangerously close to the `30.4 GiB` ceiling and guaranteed to swap unless **models load sequentially at boot** (load TTS → settle to `5.0 GiB` → load renderer → load LLM → launch browser).
- **CRITICAL DISK FINDING (`df -h` measured 29 Dec 2026):** `/` (`/home`) has **only `20 GiB` free** (`226G / 249G = 92%` full) and `/mnt/data` has **only `20 GiB` free** (`195G / 226G = 92%` full).

#### 4.5 Local Preparation & Training Feasibility (Single 4070 Ti SUPER, 20 GiB Free Disk)

Tied directly to measured local `FlashHead Pro` throughput (`5.75 s` per `1.12 s` 28-frame chunk @ 512² = **`5.13×` real time**; `12.90 s` @ 720² = **`11.52×` real time**) and `FLEX-1` latent fitting (`11.50 s`, `1,998 MiB` peak reserved for 200 steps):

| Offline Prep / Training Task | Local GPU Time | Peak VRAM | Disk Needed | Locally Feasible on This Machine? |
|---|---:|---:|---:|---|
| Single-still / 5-view 3DGS identity latent fit (`FLEX-1` / `UIKA`) | `12–60 s` | `2.0–7.6 GiB` | `< 0.1 GiB` | **YES** (already measured locally) |
| Generate `10–30 min` synthetic character performance corpus via `FlashHead Pro` 512² | `0.86–2.57 h` | `7.5–8.9 GiB` | `0.29–0.88 GiB` (CRF 14 MP4) vs **`11–33 GiB` raw RGB!** | **YES (compressed MP4/cropped only)** — raw RGB exceeds 20 GiB free disk! Quality gated on fixing Pro's eye/mouth defects first! |
| Train tiny single-identity dynamic Gaussian residual (`2–6M` params, e.g., UV MobileUNet + mouth/eye losses, 10–30k steps @ 512², batch 1–2) | `~1–4 h` | `~6–10 GiB` | `< 1 GiB` (checkpts + tracked FLAME params) | **YES** (single-pass offline, zero live overhead; similar scale to `FLEX-1` fitting + `FlexAvatar++` lightweight dynamic head) |
| Train causal audio-to-articulation TCN/Conformer (`2–5M` params) on `30–60 min` fixed-voice pairs | `~0.5–2 h` | `~4–6 GiB` | `< 0.5 GiB` (10 ms log-mel + 3D rig tracks) | **YES** (easily fits in one offline pass) |
| Train `Wan2.1-Fun-14B-Control` camera LoRA (`FlexAvatar++` recipe: 30.5 GiB weights, 3.88M frames = 8.15 TiB) | Days on 8×80 GB | `> 40 GiB` | `> 46 GiB` weights alone | **NO — STRICTLY INFEASIBLE** (exceeds both 16 GB VRAM and 20 GiB free disk) |
| Character-specific video diffusion distillation (`arXiv:2612.18661`, "few hours" of teacher video, 6.6M step net) | `15–25 h` (3–5 h Pro-512 footage) + `~8–16 h` train | `~10–14 GiB` | `5–9 GiB` (compressed) | **COMPUTE MARGINAL, KILLED BY `600 ms` LOOKAHEAD** (violates `≤ 80 ms` causal budget by `7.5×`!) |

---

## 5. Falsification Matrix: Trying to Kill Five End-to-End Alternatives

All five end-to-end alternatives are evaluated against identical constraints (`720p30` distinct, `≤ 25 ms` p95 / `≤ 33.33 ms` p99 render-to-encode, `≤ 14,080 MiB` VRAM, `≤ 80 ms` acoustic lookahead, `p50 ≤ 650 ms / p95 < 1,000 ms` turn, `≤ 200 ms` stop, 10-min offline call, Nora-tier perceptual goal).

### Alternative 0: Current V3 Baseline (`LivePortrait` + `dots` + R3 Retrieval + CPU `Qwen3-4B` + LiveKit)
- **Attempt to kill:**
  1. **Compute kill (DECISIVE):** Exact `LivePortrait` per-frame compute is `1.234 TFLOPs/frame` (`25.0 ms` GPU measured; `~18 ms` optimistic TRT floor). Combined with `dots --optimize` (`61.6 ms/160 ms`), total GPU occupancy is `122%` current / `96%–103%` optimistic TRT — zero headroom on 60 s monologues (`4.2 s` audio lag under 10% browser load).
  2. **Visual kill (DECISIVE):** Already failed human review on both directed B and full Nora performance transfer (`v3/STATUS.md`, `PERFORMANCE.md`): 2D warp flattens side turns (`13.74° → 10.36°`), hallucinates soft/absent upper teeth (`upper_half_bright_fraction_gt145 = 0.0` in `GAUSSIAN_REVIEW.md`), and shears around cheeks/collar.
  3. **Motion kill:** Pure acoustic retrieval has zero semantic/affective awareness and cannot anticipate phrase stress or maintain listening intent without a separate behavior model.
- **Verdict:** **KILLED.** Retain only as the instrumented engineering baseline (`paired02`/`coload`) for regression comparisons.

### Alternative 1: Direct Streaming Video Diffusion / World-Model Family (`FlashHead Pro/Lite`, `Joi 1`, `AURA`, `LightningHead`, `arXiv:2612.18661`)
- **Attempt to kill:**
  1. **Causality / Interruption kill (DECISIVE):** Every published model in this family uses multi-frame latent video chunks (`FlashHead`: `28 frames = 1,120 ms` @ 25 Hz; `Joi 1`: `17–34 frames = 708–1,417 ms` @ 24 Hz; `LightningHead`: `32 frames = 1,280 ms`; `AURA`: `16 frames = 1,000 ms` @ 16 Hz; `2612.18661` distilled student: `600 ms` audio lookahead). All violate our **`≤ 80 ms` acoustic lookahead** by **`7.5×–17.7×`** and break **`≤ 200 ms` mid-vowel cancellation** (you either play out stale syllables or hard-cut video chunks causing visible pops/resets).
  2. **Hardware / Throughput kill (DECISIVE):** Local `FlashHead Pro` measured `4.85 fps` @ 512² (`615%` of 30 Hz budget) and `2.18 fps` @ 720² (`1,380%`!), peaking at `8.9–11.6 GiB` VRAM alone (`17.3 GiB` combined with `dots` → hard OOM!). Author numbers on RTX 4090/5090/H800 (`FlashHead Lite` 96 fps on 4090, `Joi 1` 35.13 fps on H800) **cannot be extrapolated** to a co-loaded 16 GB RTX 4070 Ti SUPER (4090 has `1.94×` more SMs and `1.50×` higher memory BW; `Tight Studio` independent test flagged weak Lite mouth movement on L40S).
  3. **Cadence & 10-min drift kill:** Native `16–25 Hz` generators cannot honestly produce `30 distinct fps` without temporal interpolation artifacts, and autoregressive video diffusion exhibits cumulative drift/eyelid stalls (`680 ms` lid stall observed locally on `b_77_512`) over 600 s.
- **Verdict:** **KILLED as a live renderer.** Eligible *strictly* as an offline synthetic performance teacher if eye/mouth quality gates pass.

### Alternative 2: Native Full-Duplex Speech-to-Speech Backbone + Fast 3DGS Head (`PersonaPlex-7B` / `Moshi` + `AVTR-1`/FacePlex-style motion + `UIKA`/`FLEX-1`)
- **Why attractive:** Collapses ASR + endpointing + LLM + TTS into one 12.5 Hz (`80 ms`) continuous full-duplex transformer (`~200–270 ms` turn response, natural overlaps/backchannels).
- **Attempt to kill:**
  1. **VRAM ceiling kill in FP16 & INT8 (DECISIVE):** `PersonaPlex-7B` / `Moshi` needs `14.7–16.9 GiB` in FP16 (OOM!) and `~9.7–10.0 GiB` in INT8/FP8 → full desktop with Chromium (`2.0 GiB`) + 3DGS (`1.0 GiB`) + motion (`0.4 GiB`) + NVENC/runtime (`1.05 GiB`) peaks at **`~14.8 GiB` > `14,080 MiB` ceiling**!
  2. **INT4 Quality & Task-Compliance kill (STRONG):** INT4 drops weights to `~6.1 GiB` (`~11.2 GiB` desktop peak), **but** (a) NVIDIA does not officially support 4-bit PersonaPlex and community evaluations report **degraded semantic coherence and repetitive/garbled audio at 4-bit**; (b) 7B audio-native models struggle on `TRIALS.md` strict factual/numeric/auditing gates (`S12` multi-turn correction memory across 10 min, `S13` exact audit of delivered vs. undelivered items without a text ledger, `S16` `≥98%` exact readback of `$12.50 at 3:15 p.m.`); and (c) Mimi codec voice fidelity and expressiveness vs. directed English voice design is unproven locally.
  3. **Tail-latency blocking kill:** Even at INT4, an unsplit 12.5 Hz (`~30 ms` GPU) step breaks `25 ms` p95 (`35.5 ms` p95 / `96.3%` deadlines in Simulation Row `2a`) unless rewritten to yield in `≤ 8 ms` micro-quanta.
- **Verdict:** **CONDITIONALLY KILLED for primary V3 path** due to INT8 VRAM breach and INT4 semantic/audit/readback risk. Keep *only* as a future fallback benchmark for turn-taking if modular floor control fails paired overlap (`S05–S08`) AND an 8-bit/4-bit local quality test clears `S12/S13/S16`.

### Alternative 3: Modular Split-Device Baseline (`UIKA` or `FLEX-1 BF16` Unmodified + Lightweight/CPU TTS [`Kokoro-82M` / `Pocket TTS`] + CPU `Qwen3-4B`)
- **Why attractive:** Immediately solves GPU occupancy (`u_tot ≈ 0.22–0.56`) and VRAM (`~6.0–9.5 GiB`) with zero custom model training.
- **Attempt to kill:**
  1. **Visual Nora-bar kill (DECISIVE):** User **already rejected** `FLEX-1` (`call_probe` detail take: glassy eyes, soft lower teeth, rigid collar), and `UIKA` has purely static canonical Gaussian color/opacity (stretched blink creases, soft oral interior, zero dynamic wrinkles or view-dependent eye highlights). Faster rendering preserves a rejected face!
  2. **Voice & Prosody kill:** `Kokoro-82M` (StyleTTS2 non-autoregressive) lacks conversational breathing, subtle hesitations, and natural mid-sentence restarts (`L02/L05`); `Pocket TTS` (100M CPU CALM, `RTF 0.16–0.76` on CPU) has unverified naturalness on hard English dialogue AND competes directly with `Qwen3-4B Q4_K_M`, `Zipformer`, `Smart Turn`, `Chromium`, and `LiveKit` on our **6-core Ryzen 5 7600X**, worsening LLM latency!
- **Verdict:** **KILLED on visual/vocal quality bar.** Proves that raw speed without expression-dependent appearance and conversational voice prosody fails the demo.

### Alternative 4 (Creative From-First-Principles Design): Single-Identity Neural-Shaded 3DGS Rig + Cooperative Micro-Quanta Single-GPU Owner + Dual-Stream Causal Actor

#### 5.1 First-Principles Design & Precise New Contribution
Instead of paying `1.234 TFLOPs/frame` for a generic 2D identity warper (`LivePortrait`) or `162M` params/frame for a generic multi-identity transformer (`FLEX-1`), exploit the **exact invariants of the V3 problem**: **one fixed identity, one fixed room, fixed diffuse optics, and bounded `±12°` webcam pose**.

1. **Identity-Specialized Dynamic 3DGS Renderer (`~5.5–7.5 ms` GPU target — `16–22%` SM, `~850 MiB` VRAM):**
   - **Base geometry:** Cached canonical 3DGS head (`~50k–80k` splats on a jaw/eye/neck-rigged template mesh like `UIKA`/`FLAME` or `FLEX-1`/`gghead`, with **root covariance rotation** so rigid turns match exact inverse camera optics to `>80 dB` PSNR as proven in `UIKA_RUN.md`).
   - **Tiny single-identity expression-dependent appearance predictor (`~2–6M` params, `< 2.0 ms` FP16/BF16 CUDA graph):** Inspired by `FlexAvatar++` MobileUNet (`1.33 ms` author-reported) + `GauBlend` + `EDGAR` offline distillation, maps local 3D mesh displacement/strain UV field + `(jaw, lips, gaze, lids, velocity)` → per-Gaussian residuals `(Δpos, Δcolor_sh0, Δopacity, Δscale)` strictly for this **one character**. Because it only represents *one* adult's skin creases, eyelid folds, and lip compression rather than 10,000 identities, a `2–6M` network replaces `FLEX-1`'s `162M` transformer!
   - **Explicit anatomical oral + ocular sub-rig (eliminates the single-still tooth/eye failure):** Skull-anchored upper dental arch, jaw-anchored lower dental arch + dark oral cavity (zero alpha at bilabial seal, depth-occluded behind inner lip contour), and explicit rotating eyeballs with physically consistent corneal specular highlight behind occluding eyelids — authored/curated once offline (from curated multi-expression fictional reference stills + optional one-time Blender pass) and rendered inside the same single-pass GPU pipeline (no second face enhancer, no post-hoc `lid_recovery` future lookahead!).
   - **Fused GPU-only 720p30 linear-light torso/collar compositor + BT.709 NV12 conversion → zero-delay NVENC ASIC (`< 1.0 ms` GPU SM + `1.6 ms` NVENC ASIC):** Eliminates ALL five D2H syncs in `compose.py`, eliminates CPU JPEG/RGB pipe copies, and removes FFmpeg's 2-frame (`67.4 ms`) hidden buffer via native zero-delay NVENC (`-bf 0 -zerolatency 1` / PyNvVideoCodec/C++ NVENC).
2. **Dual-Stream Factorized Causal Performance Controller (`< 1.5 ms` CPU/GPU, `≤ 80 ms` acoustic lookahead):**
   - *Articulation head (`1–5M` causal TCN/Conformer, `40–80 ms` future outgoing PCM only):* Trained offline on paired `(fixed-voice PCM → verified/repaired offline teacher → 3D rig parameters)` with explicit bilabial closure (`/p b m/`) and labiodental (`/f v/`) contact losses. Owns jaw, lips, lower cheek, tongue visibility; hard-suppressed on `interrupt()`.
   - *Continuous dyadic behavior policy (`10–30 Hz`, strictly causal on past caller audio prosody/VAD + floor state + LLM turn-intent tags, ZERO future caller samples):* Owns binocular gaze fixation (VOR-stabilized), blinks, brow/cheek warmth, posture lean, and breathing. Uses the continuous speech-vs-behavior weight split from `BRANCHED_PERFORMANCE.md` so **interruption drops upcoming syllables while blinking, gaze, and posture coast smoothly with zero face reset**.
3. **Single-Process Cooperative Micro-Quanta GPU Owner (`B_max ≤ 8 ms`):**
   - Consolidates video render, TTS, and (in Path 4B) LLM into **one CUDA owner / MPS domain** with a host-paced EDF dispatcher keyed to exact 30 Hz (`1,600`-sample) audio-master deadlines.
   - Video frame (`~6–8 ms`) always preempts at the next `≤ 8 ms` boundary; TTS steps (1–2 text tokens / 1 ODE step / 1 vocoder sub-chunk) and LLM decode tokens (`~8–9 ms` each on GPU in Path 4B, or CPU in Path 4A) execute strictly in the `~25 ms` inter-frame slack!
   - **Fixed-character TTS prompt KV cache:** Snapshot the paired reference prompt's post-prefill KV state once at startup (`0 ms` per-turn prefill instead of `58–113 ms`), and collapse the current `2 × 640 ms` double buffer into **one** `320 ms` upstream prepared queue + `≤ 40 ms` irreversible sender cap.
   - **Two sub-variants (decision gated by measured TTS quality + CPU LLM speed):**
     - **Path 4A (Conservative VRAM):** `dots --optimize` (KV-cached + micro-quanta split, `6.3 GiB`) on GPU + `Qwen3-4B Q4_K_M` on Ryzen 7600X CPU (with speculative drafting before endpoint commit to meet `p50 ≤ 650 ms`).
     - **Path 4B (Low-Latency Preferred if TTS Quality Parity Holds):** Quantized `dots` (W4A16/FP8) or `Qwen3-TTS-0.6B` (`≤ 3.2 GiB`, `≤ 32 ms/160 ms`) on GPU + **`Qwen3-4B Q4_K_M` on GPU** (`~3.4 GiB`, `~100 tok/s`), cutting warm response p50 from `~780 ms` to **`~480 ms`** and freeing the 6-core CPU for `Zipformer int8`, `Smart Turn v3.2`, `LiveKit SFU`, and `Chromium`!

#### 5.2 Adversarial Attack — Trying to Kill Alternative 4!

We apply the exact same falsification bar to Alt 4:

| Adversarial Stress Case | How It Tries to Kill Alt 4 | Survives or Fails? | Required Mitigation / Stop Condition |
|---|---|---|---|
| **A1. Single-still unobserved anatomy (teeth, blink crease, side ear)** | A single closed-lip still (`banana01-gemini-v1`) has zero pixel observations of teeth or closed eyelids; training dynamic 3DGS solely on `FlashHead Pro` renders risks distilling Pro's `680 ms` lid stalls, iris smear, and `2–4 px` tracking blur. | **HIGHEST RISK — CAN KILL ALT 4!** | **Do NOT train from one closed-lip still + raw Pro.** Require (a) 5–10 curated same-identity fictional reference stills (neutral, open teeth, smile, blink, `±25°`) OR Blender anatomical oral/eye anchors, AND (b) strict teacher QC (reject tracking residual `> 2 px`, reject ocular stalls) before distilling dynamic appearance. |
| **A2. Unseen line + exact `/p b m/` & `/f v/` closure + rapid speech** | Causal `40–80 ms` articulation head misses brief bilabial contacts or lags fast plosives ("Bob packed my blue mug"). | **Conditioned on lookahead & data** | Sweep `0/40/80 ms` future PCM on held-out `v3/eval/held_out_lines.json`; require `closure F1 ≥ 0.90` on `≥100` bilabials + `100` controls. If `40 ms` fails, keep `80 ms` (already fits inside `160 ms` PCM startup lead!). |
| **A3. Mid-vowel interruption during blink & head turn (`S09/S10`)** | Stopping TTS mid-vowel leaves stale PCM in WebRTC jitter buffer (`>200 ms`) OR snaps mouth/lids closed unnaturally. | **Survives with explicit architecture** | Local client AudioWorklet reversible duck (`≤ 5 ms`) + confirmed epoch fence + prewarmed silent alternate LiveKit track; jaw decays via `interrupt_settle_tau_s` while blink/gaze/head momentum persist continuously. |
| **A4. Listening during 45 s story (`S17`) & negative affect (`S18`) + backchannel pair (`S05–S08`)** | Modular `Smart Turn v3.2` + `Zipformer` misclassifies "Right." or triggers constant nodding during a frustrated story. | **Open empirical gate** | Require `≥90%` matched-pair accuracy (`S05/S06`, `S07/S08`) and blind displaced-audio (`1.5 s` shift) listening ablation before declaring pass. |
| **A5. 60 s continuous monologue (`L04`) + 10-min sustained load (`S22`)** | Unsplit `dots` patch (`61.6 ms`) or long-utterance KV growth (`7,436 MiB` observed in `VOICE_AUDITION.md`) spikes tail latency or breaches VRAM; `100 ppm` crystal drift accumulates `60 ms` skew. | **Survives ONLY if micro-quanta + KV cap + drift lock exist** | Enforce `B_q ≤ 8 ms` splitting, cap TTS generation context / chunk long monologues at sentence boundaries without prosody reset, and lock `Session` tick release to browser `AudioWorklet` played-sample feedback. |
| **A6. High-latency audio sink (e.g. Bluetooth `150–250 ms`)** | `playout_core.js:762` caps latency compensation at `100 ms`; physical speaker stop exceeds `200 ms` regardless of GPU speed. | **Physical hardware limit** | Specify wired/low-latency desktop audio (`≤ 40 ms` OS buffer) in the qualification profile; disclose Bluetooth latency as an external sink floor. |
| **A7. Python dependency split (`R1` vs `R2` venvs) blocking single-process GPU owner** | `dots` needs `transformers 5.2` while `FlashHead`/other tools used `4.57`, preventing a single Python process without a clean unified venv or CUDA MPS + IPC fence. | **Engineering hurdle (solvable)** | Unify live inference only (`3DGS + gsplat + dots + llama.cpp` — FlashHead is offline-only!) into one pinned live venv, OR measure CUDA MPS + explicit micro-quanta IPC semaphore on this RTX 4070 Ti SUPER before assuming parity. |
| **A8. `20 GiB` free disk exhaustion during offline preparation** | Raw RGB teacher datasets (`33 GiB` for 30 min) fill `/home` and abort training/desktop. | **Survives with compressed storage** | Store teacher video as CRF-14 H.264 (`0.88 GiB` / 30 min), decode frames on-the-fly in DataLoader, and clean unused temporary caches before staging new checkpoints. |

**Novelty & closest prior art check:** Alt 4 does **not** claim algorithmic novelty over `FlexAvatar++` (mobile UV dynamic 3DGS), `UIKA` (cached FLAME 3DGS), `EDGAR` (offline diffusion refinement distilled to 3DGS), `FacePlex` (full-duplex + fast 3DGS), `SubtleTalk` / `AVTR-1` (dual-stream listener/speaker motion), or `BRANCHED_PERFORMANCE.md` (speech-vs-behavior control split). Its contribution is the **systems-coupled single-identity synthesis under hard 16 GB consumer desktop constraints**: specifically unifying a `< 8 ms` dynamic-attribute 3DGS+anatomical-oral/ocular renderer with a **`B_max ≤ 8 ms` cooperative micro-quanta single-GPU owner** and audio-master drift-locked LiveKit transport. Novelty would be invalidated if an open single-GPU end-to-end audiovisual model already passes 720p30 + `≤ 14,080 MiB` + `≤ 80 ms` lookahead + `≤ 200 ms` stop + `≥ 4/5` human realism on a 16 GB consumer GPU (none verified as of 29 Dec 2026).

---

## 6. Iteration Log (Rejected Ideas & Why Recommendations Changed)

| Iteration | Initial Hypothesis | Falsification Test / Evidence Found | Outcome & Revision |
|---|---|---|---|
| **Iter 1** | "Optimize `LivePortrait` scheduling, remove `compose.py` D2H syncs, enable `dots --optimize` and KV cache — scheduling + minor optimization will make V3 hit 30 fps." | Audited `paired02/live` frame-by-frame (`16.36 fps` burst, `23.26 fps` credit-paced), traced exact LivePortrait `meta`-tensor MACs (`1,233.65 GFLOPs/frame` = `52.6%` of GPU FP32-acc peak already!), uncovered `dots.py` async `.cpu()` bug (`dots --optimize` true GPU cost is `61.6 ms/patch`, NOT `30 ms`!), and ran 18,000-frame discrete-event simulation. | **REJECTED.** Proved conservation-of-GPU-time violation (`122%–137%` GPU demand; even `18 ms` TRT LivePortrait collapses to `4.2 s` audio lag under 10% browser load). Forced architectural replacement of LivePortrait. |
| **Iter 2** | "Switch renderer to `UIKA` (`4.59 ms` GPU) or `FLEX-1 BF16` (`10.63 ms` GPU) — that solves co-load completely." | Ran 18,000-frame simulation with `6.0 ms` renderer + unsplit `dots --optimize` (`61.6 ms` quantum): `spk p95 = 64.4 ms`, `p99 = 71.0 ms`, `86%` deadlines! Simultaneously audited visual review (`FLEX1_CALL.md`, `UIKA_RUN.md`): user already rejected `FLEX-1` (glassy eyes, soft lower teeth, rigid collar) and `UIKA` lacks expression-dependent appearance. | **REJECTED (as-is).** Established TWO joint requirements: (1) **cooperative micro-quanta (`B_max ≤ 8 ms`)** are mandatory even with a `6 ms` renderer, AND (2) **identity-specialized dynamic appearance + anatomical oral/ocular fidelity** are mandatory to clear Nora's visual bar. |
| **Iter 3** | "Use `FlashHead Lite/Pro` or `Joi 1` / `arXiv:2612.18661` directly for live Nora-level rendering." | Audited local `FlashHead Pro` runs (`4.85 fps` @ 512², `2.18 fps` @ 720², `8.9–11.6 GiB` VRAM, `1.12 s` chunk lookahead, `680 ms` lid stall, iris smear) and primary papers (`Joi 1` 0.71–1.42 s lookahead, `2612.18661` 600 ms lookahead). | **REJECTED for live serving.** Relegated video diffusion strictly to *gated offline synthetic teacher* (only if eye/mouth defects pass QC). |
| **Iter 4** | "Replace the entire ASR+LLM+TTS cascade with native full-duplex `PersonaPlex-7B` (Moshi) + `6 ms` 3DGS." | Audited VRAM ledger (FP16 `14.7–16.9 GiB` OOM; INT8 `~14.8 GiB` breaches `14,080 MiB` ceiling; INT4 community coherence degradation + missing explicit text audit for `S12/S13/S16` + `30 ms` unsplit step breaks `25 ms` p95). | **REJECTED as primary path.** Kept only as a secondary timing fallback if modular floor control fails paired overlap (`S05–S08`). |
| **Iter 5** | "Alt 4A (`Spec-3DGS 6 ms` + KV-cached micro-quanta `dots-opt` + CPU `Qwen3-4B`) solves everything." | Computed end-to-end warm-turn critical path (`cap_asr 50 + endpoint 180 + CPU LLM prefill+5tok 280 + dots_opt 250 + ren 15 + net/play 75 = ~850 ms` p50, `~1,585 ms` adversarial p95!) AND checked host `df -h` (`20 GiB` free disk!). | **REVISED into Dual-Branch Alt 4A / 4B.** Added Path 4B (quantized/compact `≤3.2 GiB` GPU TTS + GPU `Qwen3-4B Q4_K_M`, hitting `~480 ms` p50) and added strict CPU-LLM + speculative-drafting + compressed-corpus gates! |

---

### Host Toolchain Verification Note (Verified 30 Dec 2026)

Direct binary inspection on this host confirmed a critical execution trap for **Path 4A vs. Path 4B**: system `/usr/bin/llama-server` and `/usr/bin/llama-cli` are Fedora ROCm/HIP builds targeting the Ryzen 5 7600X integrated AMD `gfx1036` iGPU, **not** NVIDIA CUDA. Python `llama_cpp 0.3.21` (`llama_supports_gpu_offload() == True`), however, is compiled against CUDA 12.8 and detects the RTX 4070 Ti SUPER (`sm_89`, `15,940 MiB`) directly. All **E3** benchmarks must use Python `llama_cpp` (`n_gpu_layers=0, n_threads=3` for Path 4A; `n_gpu_layers=-1` for Path 4B) or a locally CUDA-compiled `llama.cpp` binary. Pre-built C++ V2 TTS (`v2/var/build/tha_qwen_worker-graphs-async`), `gsplat 1.5.3` (`v3/.local/flex1/.venv`), and Nsight Systems (`/usr/local/bin/nsys`) are verified present on disk.

## 7. Interface Contracts & Smallest Decisive Experiments (Go / No-Go Gates)

All interfaces preserve `V3_ONE_AVATAR_PLAN.md §3.1` (`session, turn, epoch, sequence, clock_id, monotonic_ns`, integer 48 kHz `[first_sample, end_sample)`, `character_revision`, `basis_revision`):

- **Mic Ingress → ASR/Floor (`16 kHz`, `320` samples / `20 ms`, `200 ms` pre-roll):** Carries independent `capture_clock_id` + `ClockMapping(offset_ns, drift_ppm, uncertainty_ns)`.
- **Floor/Actor → LLM (`event-driven`):** Emits `speculative_draft_start`, `turn_commit(delivered_history_hash)`, `turn_cancel(epoch)`.
- **LLM → TTS (`UTF-8 stable prefix`):** Token-safe prefix feeder (`IncrementalTextFeeder`) with revisable suffix holdback (`1` token); never passes raw LLM token IDs across tokenizers.
- **TTS → Motion & Publisher (`48 kHz` int16 PCM spans + `valid_samples`, `kind`):** Single unified prepared queue (`160–320 ms` target, `480 ms` cap); irreversible transport queue **`≤ 40 ms` (`1,920` samples)**; GPU work executed in **`≤ 8 ms` micro-quanta** yielded to the single GPU owner.
- **Motion → Renderer (`30 Hz`, exact `1,600`-sample PTS):** Continuous `ControlState` + `behavior_state` (gaze, lids, posture, affect) + `articulation_state` (jaw, lips, seal, tongue, `≤ 80 ms` future outgoing PCM only). On `interrupt()`, resets `articulation_state` smoothly while inheriting `behavior_state` at the last acknowledged frame.
- **Renderer → Zero-Delay NVENC → LiveKit Pre-Encoded Publisher → Browser (`1280×720 @ 30 Hz`, H.264 `-bf 0 -zerolatency 1` + Opus `20 ms`):** Rotating `≥ 3` GPU NV12 surface ring; browser `AudioWorklet` is presentation master and returns `ack(epoch, pts, played_sample, queued_samples, clock_drift_ppm)` to lock server tick pacing.

### Learned State, Supervision/Provenance, Training Stages, Ablations & Failure Recovery

- **Immutable vs. learned state & provenance:** Static character pack (`master-720.png`, `plate-720.png`, `alpha.png`, curated multi-expression fictional stills, canonical 3DGS splats + anatomical oral/eye sub-rig, fixed voice prompt WAV+transcript, SHA-256 pinned, zero Nora pixels/audio/motion). Mutable per-call state: LLM rolling context + delivered-clause ledger, per-utterance TTS KV tail (reset cleanly to cached prompt snapshot on EOF/cancel), continuous 30 Hz motion/ocular/posture state (`snapshot()`/`restore()` on ack), and rotating GPU NV12 ring.
- **Offline training stages (all single-pass on local RTX 4070 Ti SUPER, compressed CRF-14 storage inside `20 GiB` disk budget):**
  1. *Stage 0 (Asset curation):* Approve fictional adult frontal + 5–10 multi-expression/angle stills (open teeth, smile, blink, `±25°`) + optional Blender oral/eye pass; fit canonical 3DGS base (`12–60 s`, `2–7.6 GiB`).
  2. *Stage 1 (Dynamic appearance, gated on E1):* Synthesize `10–30 min` QC-filtered character video (`0.9–2.6 h` @ 512² if teacher passes ocular/mouth QC; discard frames with tracking residual `> 2 px` or lid stalls); train `2–6M` UV dynamic Gaussian residual with mouth/eye perceptual + temporal losses (`1–4 h`, `6–10 GiB`).
  3. *Stage 2 (Causal articulation & behavior):* Train `2–5M` causal TCN/Conformer (`≤ 80 ms` future outgoing PCM) with explicit `/p b m/` and `/f v/` closure supervision (`0.5–2 h`, `4–6 GiB`); calibrate dual-stream speech-vs-behavior weights (`BRANCHED_PERFORMANCE.md`) so listening/gaze/blinks persist across interruptions.
- **Required ablations against current best baseline (`LivePortrait` + `dots` eager + `live_motion` heuristic + FFmpeg pipe):**
  1. *Renderer ablation (fixed oracle motion & PCM):* `LivePortrait` vs. `UIKA` cached vs. `FLEX-1 BF16` vs. `Alt 4` (3DGS + dynamic residual + oral/ocular sub-rig), measuring blind human call-size score and `g_vid`.
  2. *Scheduling/transport ablation (fixed renderer & PCM):* 2-process unsplit + FFmpeg pipe vs. single-owner GPU + `B_max ≤ 8 ms` micro-quanta + GPU NV12 + `-zerolatency 1` NVENC.
  3. *Articulation & listening ablations:* `0 ms` heuristic (`live_motion`) vs. `40 ms` / `80 ms` learned causal articulator (`closure F1`), and aligned vs. `1.5 s`-shifted vs. muted caller audio (`TRIALS.md §5`).
  4. *Dialogue placement ablation:* Path 4A (CPU `Qwen3-4B` + KV-cached `dots-opt`) vs. Path 4B (GPU `Qwen3-4B` + `≤ 3.2 GiB` quantized/compact TTS).
- **Failure recovery contract (10-minute offline call & `TRIALS.md` injected faults):**
  - *TTS stall / threatened underrun:* Shed speculative LLM drafts and optional secondary motion first; if safe lead empties, explicitly fail the epoch (`media.starvation`), transition smoothly to attentive listening posture, never silently drop spoken words.
  - *Dropped IDR / brief LiveKit reconnect / stale decode:* Request immediate inline IDR+SPS/PPS; on reconnect allocate fresh session/track SIDs, increment epoch before blocking work, drop late decodes (`pts ≤ lastPresented.pts`), and re-prime with neutral listening silence.
  - *GPU worker exit / OOM guard / mic or autoplay refusal:* Surface explicit non-live recovery UI (never show a live indicator on stale video), tear down pending inference and device tracks cleanly, and guarantee zero VRAM/FD leaks on rejoin.

### Smallest Decisive Experiments (Ordered by Risk & Zero Wasted Engineering)

Execute strictly in sequence; **stop or branch on any NO-GO** (note: no GPU execution was run for this report; every gate below uses reproducible local inputs and existing or minimal scripts):

| # | Decisive Experiment | Inputs & Assets (Now vs. Future) | Observable Outcomes | Numerical Go / No-Go Criteria | Branch on NO-GO |
|---|---|---|---|---|---|
| **E1** | **Visual Ceiling Gate (Oracle Motion, Zero Live Stack):** Compare (a) `UIKA` cached, (b) `FLEX-1` cached, (c) `FLEX-1/UIKA + curated multi-expression dynamic residual + anatomical oral/ocular sub-rig` on held-out Voice B + 3 unseen lines (720p30 raw & H.264, muted + voiced, blind call-size review). | *Checkable now (a,b):* existing `v3/artifacts/gaussian/{uika,flex1}` + `banana01-gemini-v1`. *Needs new references (c):* 5–10 consistent curated fictional stills (open teeth, smile, blink, `±25°`) + small dynamic residual fit. | Blind human call-size rating (teeth, eyes, blink creases, hairline, collar, turns); isolated GPU frame time `g_vid` (512²/635² + GPU-only 720p compose + NV12). | **GO:** Blind visual pass (`≥4/5` median on identity, eyes, teeth, lips, stability; zero double teeth / glassy eyes / collar shear) **AND** isolated `g_vid ≤ 10.0 ms` p95 (ideally `≤ 8.0 ms`) and VRAM `≤ 1,500 MiB`. | **NO-GO on visual:** Do NOT build R3–R6 live stack; either upgrade fictional character reference pack + Blender anatomical rig, or declare local single-still Nora visual parity infeasible. **NO-GO on speed (`>12 ms`):** Distill to smaller UV MobileUNet (`2–6M` params) on `UIKA` base. |
| **E2** | **Single-Owner Micro-Quanta + Zero-Delay NVENC Co-Load Gate:** Run best `≤ 10 ms` 3DGS renderer + GPU-only linear compose + `-zerolatency 1` NVENC concurrently with `dots --optimize` (KV-cached prompt, split into `≤ 8 ms` host-yielded steps) over a **60 s continuous monologue** + 4 interruptions (alternating isolated/co-load, measuring true CUDA-event GPU time — NOT iterator wait!). | *Checkable after E1 + `dots` KV/quanta hook:* existing `v3/.local/r2/` + `v3/bench/coload.py` harness + real `Chromium` tab open decoding 720p30 H.264. | Completed AVC NALU latency (`end_to_end_to_encode`), `≥99%` 30 Hz deadlines, TTS RTF & underruns @ 160 ms lead, NVML whole-desktop VRAM peak. | **GO:** Co-load `end_to_end_to_encode` **`p95 ≤ 25.0 ms`, `p99 ≤ 33.33 ms`**, **`≥99%`** deadlines, **0** audio underruns at 160 ms lead, NVML VRAM **`≤ 12,000 MiB`** (leaving `≥ 2,080 MiB` headroom). | **NO-GO on tail (`>25 ms`):** Audit Nsight trace for any unsplit kernel `> 8 ms` (especially `dots` FP32 SnakeBeta vocoder) and split/FP16-convert it. **NO-GO on VRAM/RTF:** Trigger **E3** TTS compaction (`Q4/FP8 dots` or `Qwen3-TTS-0.6B`). |
| **E3** | **Full-Stack Turn Latency & Path 4A vs 4B Gate:** Measure actual `Qwen3-4B Q4_K_M` prefill + decode tok/s on this **Ryzen 5 7600X** under real `Zipformer int8` + `Smart Turn v3.2` + `Chromium` + `LiveKit` CPU load (Path 4A) vs. GPU `Qwen3-4B` + `≤ 3.2 GiB` quantized/compact TTS (Path 4B). | *Requires local staging:* `Qwen3-4B Q4_K_M` (~2.8 GiB), `Zipformer int8` (~100 MiB), `Smart Turn v3.2` (8.6 MiB), loopback `livekit-server`. (Check `20 GiB` free disk first!) | Same-trace warm turn latency (`endpoint → first useful audible sound & aligned speaking frame`), blind voice parity (`dots` BF16 vs quantized/compact TTS), CPU/DDR5 contention, RAM peak (`0` swap). | **GO (4A):** CPU decode `≥ 25 tok/s` under co-load AND warm turn `p50 ≤ 650 ms, p95 < 1,000 ms` with speculative drafting. **GO (4B):** Quantized/compact TTS passes blind voice parity (`≤ 0.2/5` loss, `≤ 3.5 GiB` VRAM) AND full-stack VRAM `≤ 14,080 MiB` AND warm turn `p50 ≤ 650 ms, p95 < 1,000 ms`. | If **4A misses latency** AND **4B loses voice naturalness**, test smaller CPU/GPU LLM (`Qwen3-1.7B` or `3B`) against `S02/S12/S13` contextual completion (`≥90%`); if neither passes, report honest negative result on `p95 < 1,000 ms` with natural 2.4B TTS on this 6-core/16 GB machine. |
| **E4** | **Causal Articulation (`≤80 ms`), Listening Ablation & 10-Min Drift/Soak Gate:** Drive the E1 renderer with the causal dual-stream motion controller on held-out lines (`closure F1`), displaced-audio listening (`1.5 s` shift), matched backchannel pairs (`S05–S08`), hard mid-vowel interrupt (`S09/S10`), and a full uncut **10-min (`600 s`) + 30-min** local Chromium LiveKit call with external optical/acoustic skew measurement. | *Requires E1–E3 GO + approved voice lock (R2) + LiveKit loopback publisher.* | Held-out `closure F1`, blind listening preference, matched-pair accuracy, physical speaker stop `p95`, physical A/V skew over 600 s (`clock_drift_ppm`), whole-desktop VRAM/RAM stability. | **GO:** `closure F1 ≥ 0.90`, matched-pair `≥ 90%`, vocal stop `p95 ≤ 200 ms`, A/V skew `p95 ≤ 40 ms` across all 600 s (zero drift trend), `0` stale post-resume words, `0` swap, `≥ 4/5` blind human median (`TRIALS.md`). | Diagnose by failing axis: `closure F1 < 0.90` → widen causal horizon inside `80 ms` or add phonetic posterior input; `skew > 40 ms` → tune audio-master drift servo; `stop > 200 ms` → inspect browser jitter buffer / OS audio sink latency. |

### Missing Measurements Blocking a Final Positive Claim Today

1. **No local measurement of `Qwen3-4B Q4_K_M` + `Zipformer` + `Smart Turn v3.2` + `Chromium` + `LiveKit` CPU/DDR5 contention** on this Ryzen 5 7600X.
2. **No Nsight Systems / CUDA-event GPU kernel trace** separating `dots` LLM vs. DiT vs. FP32 vocoder step times and proving `≤ 8 ms` micro-quantum splitting + post-prompt KV snapshotting.
3. **No local measurement of a visually approved `≤ 10 ms` 3DGS + dynamic-appearance renderer** (E1) on `banana01-gemini-v1` (or next character references).
4. **No physical browser AudioWorklet + WebRTC/LiveKit loopback + optical/acoustic A/V skew & vocal-stop measurement** on this host.

---

## 8. Primary Sources & Repository References

**Local repository & measured evidence audited:**
- Project convergence & plans: [`README.md`](README.md), [`V3_ONE_AVATAR_PLAN.md`](../../../V3_ONE_AVATAR_PLAN.md), [`TRIALS.md`](../TRIALS.md), [`v3/STATUS.md`](../../../v3/STATUS.md), [`RESEARCH.md`](../RESEARCH.md), [`BRANCHED_PERFORMANCE.md`](../BRANCHED_PERFORMANCE.md), [`COLOAD.md`](../COLOAD.md), [`FLEX1_RUN.md`](../FLEX1_RUN.md), [`FLEX1_CALL.md`](../FLEX1_CALL.md), [`UIKA_RUN.md`](../UIKA_RUN.md), [`GAUSSIAN_DECISION.md`](../GAUSSIAN_DECISION.md), [`GAUSSIAN_REVIEW.md`](../GAUSSIAN_REVIEW.md), [`VIDEO_CEILING.md`](../VIDEO_CEILING.md), [`VOICE_AUDITION.md`](../VOICE_AUDITION.md), [`PERFORMANCE.md`](../PERFORMANCE.md), [`FLEXAVATAR.md`](../FLEXAVATAR.md), [`LIVE_SLICE.md`](../LIVE_SLICE.md), [`v3/eval/profile.toml`](../../../v3/eval/profile.toml).
- Audited runtime source: [`v3/live_bench/wrappers.py`](../../../v3/live_bench/wrappers.py#L530-L563), [`v3/live_session/session.py`](../../../v3/live_session/session.py#L139-L900), [`v3/live_voice/client.py`](../../../v3/live_voice/client.py#L854-L926), [`v3/live_voice/config.py`](../../../v3/live_voice/config.py#L25-L26), [`v3/live_voice/worker.py`](../../../v3/live_voice/worker.py#L390-L455), [`v3/portrait/render.py`](../../../v3/portrait/render.py#L809-L819), [`v3/portrait/compose.py`](../../../v3/portrait/compose.py#L390-L417), [`v3/portrait/liveportrait_model.py`](../../../v3/portrait/liveportrait_model.py), [`v3/speech/dots.py`](../../../v3/speech/dots.py#L1732-L1764), [`v3/live_browser/static/playout_core.js`](../../../v3/live_browser/static/playout_core.js#L762), [`v3/live_browser/static/worklet_processor.js`](../../../v3/live_browser/static/worklet_processor.js), [`v3/flex1/call_probe.py`](../../../v3/flex1/call_probe.py).
- Audited local artifacts: `v3/artifacts/live_bench/paired02/{test.log,live/*,replay/*}`, `v3/artifacts/live_motion/paired01/test.log`, `v3/artifacts/coload/gpu_coload_v1/{summary.json,pass1_02_coload/*}`, `v3/artifacts/r2/dots_gpu_{eager,opt}_pair/{summary.json,trace.jsonl}`, `v3/artifacts/flashhead/*/run.json`, `v3/artifacts/gaussian/{liveportrait,uika,flex1,call_probe}/run.json`.

**External primary & literature links (checked 29 December 2026):**
- Nuance Labs / Nuplex / Emma / Nora: [Emma report (9 Nov 2026)](https://www.nuancelabs.ai/research/meet-emma-the-first-nuplex-persona), [Series A release (Sept 2026)](https://www.nuancelabs.ai/press/nuance-labs-series-a-release), [Nora introduction YouTube `x_U7etyRWhM` (18 Nov 2026)](https://www.youtube.com/watch?v=x_U7etyRWhM), [Native client / LiveKit docs](https://docs.nuancelabs.ai/reference/native-apps).
- Avatars, rendering & distillation: [FlexAvatar++ (`arXiv:2612.23969`)](https://arxiv.org/abs/2612.23969), [UIKA (`arXiv:2601.07603`)](https://arxiv.org/abs/2601.07603), [Kirschstein FLEX-1](https://github.com/tobias-kirschstein/flexavatar/tree/6e009870cad61150163da30b7ee4fedca316d773), [EDGAR (`arXiv:2611.07909`)](https://arxiv.org/abs/2611.07909), [GauBlend (`arXiv:2611.38753`)](https://arxiv.org/abs/2611.38753), [LivePortrait (`arXiv:2407.03168`)](https://arxiv.org/abs/2407.03168), [Emo-LiveSync (`arXiv:2611.09074`)](https://arxiv.org/abs/2611.09074), [From Diffusion to Real Time (`arXiv:2612.18661`)](https://arxiv.org/abs/2612.18661), [SoulX-FlashHead (`arXiv:2602.07449`)](https://arxiv.org/abs/2602.07449), [Joi 1 (`arXiv:2612.35768`)](https://arxiv.org/abs/2612.35768), [Tight Studio deployment benchmark](https://github.com/tight-studio/open-source-talking-avatar-benchmark/blob/main/REPORT.md).
- Full-duplex speech, motion & transport: [FacePlex (`arXiv:2606.30145`)](https://arxiv.org/abs/2606.30145), [AVTR-1 (`arXiv:2609.22913`)](https://arxiv.org/abs/2609.22913), [PersonaPlex (`arXiv:2602.06053`)](https://arxiv.org/abs/2602.06053), [SubtleTalk (`arXiv:2608.06408`)](https://arxiv.org/abs/2608.06408), [dots STTS (`dots-studio/dots.tts-mf-2steps-stts`)](https://huggingface.co/dots-studio/dots.tts-mf-2steps-stts), [LiveKit pre-encoded video publishing](https://docs.livekit.io/transport/media/pre-encoded/), [Smart Turn v3](https://huggingface.co/pipecat-ai/smart-turn-v3).
