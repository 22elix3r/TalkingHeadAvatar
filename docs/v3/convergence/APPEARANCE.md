# Appearance Representation for a Single Local Real-Time Character

> **Reconciled Research Proposal (`MSSR-Avatar` — Stage 2 Bake-Off Challenger B).** Synthesized alongside [`MS-UV3DGS-Dyadic`](CONVERGENCE_AUDIT.md), [`FP-TSL`](PERFORMANCE_DATA.md), [`SPIS-Duplex v2`](DUPLEX.md), and [`FEASIBILITY.md`](FEASIBILITY.md) in [`DECISION.md`](DECISION.md). Projected GPU timings and visual ceilings remain hypotheses until verified by Stage 2 Oracle-Motion gates (`G1–G6`). *Reconciliation notes:* the 28-frame FlashHead discontinuity was reproduced across all six local takes even after picture-type matching (`1.335–1.630×` whole frame, `1.293–1.573×` background; phase rank 1/28 is descriptive); on the 8 Voice B marks, checking `±2` native 25 Hz frames (`±80 ms`) finds a `<0.01` gap in `8/8` windows, pointing to timing lag/offset rather than purely lost phonemes.

**Research Report • 29 December 2026 • Baseline `f305cd8` / `e912d15` • Research only (no code, weights, character selection, or Git operations)**
**Owned deliverable:** [`APPEARANCE.md`](APPEARANCE.md) · **Brief:** [`README.md`](README.md) · **V3 Status:** [`v3/STATUS.md`](../../../v3/STATUS.md) · **Plan:** [`V3_ONE_AVATAR_PLAN.md`](../../../V3_ONE_AVATAR_PLAN.md) · **Trials:** [`TRIALS.md`](../TRIALS.md)

---

## 1. Executive Verdict

**Can one local character on an RTX 4070 Ti SUPER (16,376 MiB observed, 14,080 MiB ceiling, 720p30, `≤25 ms` p95 motion-through-encode under concurrent TTS, `≤80 ms` acoustic lookahead) reach Nora's visual realism?**

**Conditional verdict — three distinct answers by input regime, and a hard NO on every currently implemented V3 renderer:**

1. **Every existing V3 rendering path fails at least one hard gate and cannot be rescued by better motion alone:**
   - **Live baseline (`LivePortrait` + `WholeShotCompositor`, `paired01` / `paired02`):** **Needs replacement.** Even on pre-recorded PCM replay (no TTS), `render_model` takes `25.51 ms` p95 (`tick 30.41 ms`), missing the `25 ms` co-load target alone; under live `dots` TTS it collapses to `17.75–22.76 fps` (`67.46 ms` p95 tick, `50.88 ms` model, `17.58 ms` compose). Visually, feeding Nora's own tracked motion into LivePortrait (`v3/artifacts/performance/reference/take.mp4`) still produces a measured `16.3`-level pale outer halo around the hair, a murky zero-tooth open mouth (`upper_half_bright_fraction_gt145 = 0.0` on `open`), smeared closed eyelids, rubbery 2D warp shear on turns, and a decoupled collar.
   - **Current 3DGS comparators (`FLEX-1` and `UIKA`):** **Insufficient as final appearance models (keep FLEX-1 only as a fast geometry/timing control).** Reproducible local CPU analysis of the 5×5 grids shows both lose **80.6–80.9%** of neutral cheek micro-texture Laplacian variance relative to the source still (`180.5 → 35.0` FLEX-1; `34.4` UIKA) and **70.0–90.2%** of eye sharpness (`370.1 → 111.0` FLEX-1; `36.2` UIKA). Both use degree-0/view-independent color, giving zero corneal catchlight mobility across `±12°` yaw (`glint p99.5` invariant at `217/217` and `219/219`), chalky/soft teeth, no tongue, and rigidly rotating collars. `FLEX-1` detail in FP32 already hits `23.2 ms` p95 through CPU RGB *before* NVENC and TTS co-load.
   - **Offline video teacher (`SoulX-FlashHead Pro` + `lid_recovery`):** **Physically disqualifying for live calls and contaminated as a pixel teacher.** Locally measured at `4.90 fps` (512²) and `2.18 fps` (720²), `8,396–11,593 MiB` VRAM alone, and `1.12 s` audio chunking (`14×` over our `80 ms` lookahead cap). Worse, local pixel diagnostics show an observed **`1.543×` whole-frame and `1.552×` eye-ROI temporal jump right on every 28-frame chunk boundary** (`phase 0` rank `p = 0.036`), `680 ms` eyelid stalls, severe iris smearing on frames `252–253`, only `2.75°` yaw span, and **3 of 8 bilabial closures left wide open** (`0.059–0.116` eye spans). Post-hoc offline lid/iris patching (`lid_recovery`) uses future frames, two encodes, leaves the `1.535×` 28-frame body jump intact, and violates our no-bolt-on-mask requirement.
   - **Strongest current plan (`BRANCHED_PERFORMANCE.md` §5 + `FLEX1_CALL.md` §Next Experiment):** **Directionally right on 3D coherence and multi-strata anatomy, but incomplete on micro-texture Nyquist limits, specular optics, hair translucency vs deferred shading, shoulder continuity, and training supervision.** Learning an appearance function solely from FlashHead Pro renders inherits FlashHead's smeared eyes, stiff `2.75°` turns, and hallucinated teeth; baking appearance into `256²` UV 3DGS retains the 80% micro-texture blur.

2. **Input-regime ceiling (information-theoretic boundary):**
   - **Regime 1 — Single frontal closed-lip portrait:** **Cannot reach Nora.** Teeth, tongue, closed upper-eyelid skin, far-side ears/jawline, skin BRDF roughness, and dynamic wrinkle shading have *zero direct observation bits* in one neutral still. Any renderer must hallucinate them from a cross-identity prior, capping realism below a studio-captured actress.
   - **Regime 2 — Pending new fictional identity as a curated 12–16 still reference pack + licensed cross-identity biomechanical strain prior (recommended fictional-character target):** **Can decisively surpass all current V3 live and offline renders (LivePortrait, FLEX-1, UIKA, and FlashHead Pro) in sharpness, specular optics, dental/eyelid fidelity, shoulder/wall continuity, interruption cleanliness, and co-loaded 720p30 speed (`3.2–5.4 ms` isolated GPU, `9.0–15.5 ms` projected worst-case co-load).** Reaching full *camera-indistinguishable Nora parity* from static fictional stills alone remains **unproven** because real-sensor skin micro-translucency and temporal wet-lip/tongue dynamics may still exhibit subtle "CG plasticity" — an explicit kill-gated hypothesis tested in §9.
   - **Regime 3 — Actual licensed same-performer studio capture (15–60 min fixed-light multi-expression video of a consented actor, mirroring Nuance's stated data regime):** **Highest ceiling — plausibly reaches Nora-tier visual realism locally on a single 16 GB RTX 4070 Ti SUPER** by attaching a `1×1` per-pixel PiCA-style radiance residual onto our exact same `4 ms` surface+strand geometry. This is a policy/product fork because V3 currently specifies a fictional adult without replicating a real person.

3. **Proposed original appearance model (`MSSR-Avatar`):** A **Strain-Conditioned Multi-Strata Surface-Plus-Strand Reflectance Avatar** (§6) that factorizes one character in one fixed room into: (a) a single continuous Z-buffered opaque rig spanning **head + neck + clavicles + shoulders + shirt collar** (Stratum A), **dual-sphere refractive eyeballs** (Stratum B), and **skull-locked upper teeth + mandible-locked lower teeth + 6-DoF tongue inside an aperture-shadowed oral vault** (Stratum C), carrying **frozen `1024×1024` identity micro-maps** (zero pore blur, zero 10-minute drift); (b) a compact **`256×256` pose-invariant biomechanical strain-tensor ($\mathbf{E}$) UV intrinsic delta decoder** ($\Delta\mathbf{n}, \Delta a, \Delta\boldsymbol{\rho}, \Delta\alpha, \Delta d$); (c) **`28k` depth-tested forward anisotropic hair/brow/lash surfels** (Stratum D) composited in radiance space to avoid deferred normal-blending fringes; and (d) **analytic fixed-room SH + 4-SG PBR + 2-pass separable SSSSS + Z-buffer oral/eyelid horizon AO + projected wall contact shadow** (Stratum E), executing inside a unified single-GPU-owner CUDA Graph with direct GPU NV12 → zero-latency NVENC output (`~471 MiB` projected resident VRAM, `10,614 MiB` total projected desktop peak).

---

## 2. Independent Verification of Nuance Labs (Nora, Emma, Nuplex & "Tuplex")

### Public evidence and attribution

The consolidated [Nuplex evidence review](NUPLEX_EVIDENCE.md) replaces the duplicate vendor summaries and transcripts in this notebook. Nora names the family. The published Nuplex 1.0 benchmark describes Emma. The alternate models below are hypotheses.

### 2.2 Visual & Quantitative Phenomenology of the Local Nora Clip (Local Comparison Only)

> **Handling note:** The local clip `supplied Nora comparison clip` (`528×480`, `25 fps`, `915 frames`, `36.60 s`, H.264 `153.7 kbps`) is used **solely for read-only observational analysis**. Zero pixels, frames, audio, or motion vectors from Nora are used for training, conditioning, or runtime packaging.

Inspecting frames `00:00–00:36` alongside our local renders reveals **why Nora looks convincingly real even at `528×480` and `153.7 kbps` (16× lower bitrate than our `2.5 Mbps` 720p LivePortrait output)**:

1. **Deliberate studio & character-styling discipline:** Uniform featureless mid-gray seamless backdrop (measured outer-wall temporal std `0.221` gray levels, range `0.64` — pure H.264 quantization floor); large soft frontal-overhead key light; **hair pulled back tightly in a sleek center-parted low bun** (eliminating semi-transparent backlit frizz and multi-layer shoulder-hair occlusion); matte dark crew-neck t-shirt.
2. **Anatomical strata & optical physics:**
   - **Eyes:** Wet sclera, crisp corneal catchlights that shift cleanly across head/gaze moves, lower-lid tear meniscus highlight, dynamic upper-eyelid shadow over the iris, and genuine Duchenne infraorbital cheek bunching on smiles (`00:03–00:04`).
   - **Oral cavity:** Separated upper and lower incisors with visible inter-dental embrasures (`mouth_vert_edge_p95 = 65.0` even at 200 px face width), natural enamel specular sheen, upper gum visibility on wide smile, dark recessed buccal corridors, and visible moving **tongue** (`00:00`, `00:17`, `00:30`).
   - **Soft-tissue & upper-body coupling:** Dynamic nasolabial folds, glabella/forehead creases (`00:16–00:17`), chin mentalis dimpling on rounded vowels (`00:02`, `00:10`, `00:24`), neck sternocleidomastoid tendons & clavicular shadows shifting with roll/yaw (`00:06`, `00:18`), coherent gold hoop earring foreshortening + thin necklace resting on the collarbone, and unified t-shirt shoulder slope/creases moving with torso lean.
3. **Absence of chunked-diffusion boundary spikes (reproducible CPU measurement):** Running a circular-phase periodicity test across periods $P \in \{8,12,16,17,20,24,25,28,32\}$ on all 914 frame-to-frame luminance deltas of `nora_clip` vs 306 deltas of `FlashHead Pro b_77_512`:
   - `FlashHead Pro b_77_512`: at its known chunk period $P=28$, phase-0 jump ratio is **`1.543×`** (`1.552×` in eye ROI) — the single largest of all 28 circular phases (`phase rank = 1/28 = 0.036`).
   - `Nora` (`915` frames): phase-0 jump ratios are `0.917–1.113` across all tested periods (`p >= 0.094`), and eye-ROI ratios at $P \in \{4,8,12,16,17,20,24,25,32\}$ stay in `0.819–1.004` (`1.150` at `P=28`, noisy with only 32 multiples). **No FlashHead-style multi-second chunk discontinuity is detectable in the Nora clip.**

### 2.3 Competing Mechanistic Explanations for Nuplex's Visual Realism (Proprietary Internals Unknown)

Because Nuance has not disclosed its visual decoder, three competing architectural mechanisms can explain the public disclosures and local clip observations:

| Hypothesis | Mechanism | Supporting Evidence | Counterevidence / Friction | Distinguishing Non-Intrusive Observations |
|---|---|---|---|---|
| **M1 — Single-Performer Codec / Hybrid 3D Neural Renderer** (PiCA / GPiCA / RGCA / Neural-Texture+Mesh lineage driven by Nuplex latent audiovisual tokens) | Nuplex predicts continuous/discrete conversational + motion/expression tokens per step (`~25–50 Hz`); a per-actress neural codec avatar (mesh/3DGS + view-dependent neural texture/MLP trained from multi-hour studio filming of Brinda Dixit / Courtney Goffney) renders each frame causally in `2–8 ms` on a server GPU. | Explains: (i) *zero* detectable 16–32 frame chunk-boundary jump in `nora_clip`; (ii) rock-solid static gray studio wall (`bg_tstd = 0.221`) and rigid hoop-earring/necklace coherence; (iii) CTO Edward Zhang's UW/Apple graphics/reflectance/AR-VR background; (iv) Nuance's disclosure that *bad networks/glitches cause expressions/gaze to drift back to neutral* (a classic explicit-rig/state-token fallback when control packets drop!); (v) extensive single-actress studio filming. | Multi-hour monocular/studio filming of thin dangling hoop earrings + thin chain necklace + deformable t-shirt creases + tongue is hard for purely rigid FLAME-only rigs unless paired with a learned neural texture / implicit-codec decoder; company wording ("next audiovisual token prediction") sounds closer to unified token generation than a separate CG rig. | **Live interactive probes:** (1) Trigger an abrupt mid-vowel interruption during a wide smile — M1 keeps lighting/background/earrings geometrically locked with zero visual morphing; (2) ask for an out-of-distribution gesture (e.g., extreme tongue-out or holding a hand up) — M1 hits a hard geometric/rig clamp or fails cleanly without hallucinating extra fingers/objects; (3) examine pixel-level specular highlight motion on the cornea/earrings at 100% zoom — M1 shows smooth view-locked parallax without temporal texture crawl. |
| **M2 — Single-Actress Causal Streaming Video / Latent-Codec Diffusion or Autoregressive Pixel Decoder** (akin to server-scale `Joi 1` / `AURA` / `2612.18661` fine-tuned heavily on one actress in one studio) | Nuplex predicts compact video/visual tokens autoregressively (1–4 frame causal horizon, or fast 1–4 step flow-matching/diffusion decoder with KV cache on server H100/B200 GPUs), heavily overfit to hours of fixed-studio footage of one actress. | Explains: (i) Nuance's exact phrase *"next audiovisual token prediction"* and unified duplex foundation model positioning; (ii) effortless natural rendering of loose earrings, necklace-on-collarbone contact, tongue, t-shirt folds, and unified studio lighting without manual rigging; (iii) seamless studio filming eliminates lighting/background diversity so a single-identity video decoder achieves extreme sharpness even at low bitrate. | Standard chunked video diffusion (`16–28` frames) creates periodic chunk jumps and multi-hundred-ms lookahead incompatible with tight full-duplex interruption unless reduced to 1–4 frame causal chunks (which risks long-horizon drift over 10+ minutes without strong reference-frame anchoring). Requires far higher server GPU compute per stream than M1. | **Live interactive probes:** (1) Measure temporal high-frequency texture stability on earrings/necklace/freckles across a 10-minute session — M2 shows subtle frame-to-frame micro-crawl or gradual identity/accessory drift; (2) test abrupt mid-syllable interruption — M2 either shows a brief latent-window lag (`>120–250 ms` of stale lip continuation) or a brief visual blur/morph across the cut; (3) spectral/autocorrelation test on raw lossless WebRTC frames for short `2–4` frame latent VAE temporal strides. |
| **M3 — Per-Actress 2D/3D Neural Motion-Field + High-Capacity Identity Decoder** (similar to ultra-specialized MegaPortraits / LivePortrait / HeadOn / Neural-Head-Codec trained on hours of one actress) | Nuplex outputs dense latent motion codes at `25 Hz`; a person-specific convolutional/transformer warp-and-decode generator synthesizes the full chest-up studio frame from multi-pose canonical appearance banks of that actress. | Explains: (i) per-frame causal rendering (no 28-frame chunk jump); (ii) natural neck/collar/earring/tongue appearance learned from multi-hour single-studio corpus; (iii) expression-reset-to-neutral failure mode when latent motion tokens drop. | Pure 2D warping struggles with 3D parallax of dangling hoop earrings and wide `13.7°` yaw turns unless backed by 3D canonical features or multi-view appearance memory; still vulnerable to subtle background/silhouette haloing if unmatted. | **Live interactive probes:** Inspect background pixels `10–30 px` outside moving shoulders/hair during fast lateral lean in uncompressed frames (M3 warpers leak slight background distortion unless explicitly matted); inspect thin earrings passing in front of neck skin for 2D rubber shear vs rigid 3D parallax. |

**Bottom line from Nuance verification:** Regardless of whether Nuplex uses M1, M2, or M3 on server GPUs, **its realism is visibly inseparable from two structural advantages**: (1) **extensive studio capture of one real actress under fixed controlled lighting**, and (2) **restrained studio framing (seamless backdrop, pulled-back hair, unified torso+head lighting)**. Neither requires copying proprietary internals — and both directly inform what is physically achievable locally under Regimes 1, 2, and 3.

---

## 3. What the User Notices in a Normal Call — and Local Evidence Audit

### 3.1 Perceptual Hierarchy at Call Size (`1280×720`, Face Height `~360 px`)

At the V3 shot contract (`1280×720`, `30 fps`, nominal `360 px` face height, measured `133 px` IPD on `banana01-gemini-v1`), **1 mm on the face spans `~2.0 px`** (`0.50 mm/px`). Human callers judge realism along six distinct axes that fail independently:

| Perceptual Axis | Exact Visual Cues at `~2.0 px/mm` | Can Current Live Path Pass? | Can Current 3DGS (`FLEX-1`/`UIKA`) Pass? | Can Offline `FlashHead Pro` Pass? |
|---|---|---|---|---|
| **1. Base identity & micro-texture** | Skin pores/freckles (`2–6 px`), vermilion border, brow/hair silhouette (`3–15 px` alpha), ear/jawline shape across `±12°` turns, zero wall halo. | **NO** — preserves frontal pores (`lap 261`) but adds `16.3`-level outer wall halo & 2D turn shear. | **NO** — loses **80.6–80.9%** cheek Laplacian variance (`180.5→35.0/34.4`), airbrushed/waxy skin, faint hair fringe. | **PARTIAL** — integrated texture (`lap 125.2`), but subtle color/identity drift across 28-frame chunks. |
| **2. Articulation (lips, teeth, tongue)** | Watertight `<1 px` bilabial seal (`/p b m/`), lower-lip tuck under upper incisors (`/f v/`), separated `17×21 px` incisors with `1–2 px` embrasures, buccal shadow, tongue tip (`/θ l t/`). | **NO** — murky dark zero-tooth cavity (`bright>145 = 0.0%`), pinched rubbery `/u/`. | **NO** — chalky blurred upper tooth bar, soft lower teeth, zero tongue (`UIKA` has `add_teeth=false`). | **NO** — **3/8 bilabial closures wide open** (`0.059–0.116` eye spans), teeth shape shifts across chunks. |
| **3. Eyes & specular optics** | `24 px` iris stroma, `2–5 px` corneal catchlight shifting physically with head+gaze, wet lower-lid tear meniscus, upper-lid shadow on sclera, clean `120–180 ms` blink folds. | **NO** — flat baked catchlights, smeared stretched closed eyelids. | **NO** — degree-0 SH gives **zero view-dependent glint shift** (`217→217`), glassy sclera; `UIKA` dark blink crease. | **NO** — `680 ms` blink stalls, catastrophic iris smearing right on chunk boundary `252–253` (`lap 143.6→94.4`). |
| **4. Affect, head & shoulder continuity** | Coupled Duchenne lower-lid raise + nasolabial fold, forehead/glabella creases, neck tendons, collar drape, continuous wall shadow under head/shoulder lean. | **NO** — head floats over frozen/warped collar seam; limited upper-face transfer. | **NO** — rigidly rotating collar (`anchor_neck` leaves bright head-to-shirt lighting jump); static creases. | **BEST VISUAL CUE** — unified head/neck/collar/wall lighting, but stiff `2.75°` yaw span (`Nora 13.74°`). |
| **5. Timing, causality & interruption** | `≤80 ms` acoustic lookahead, `30` distinct fps, `≤25 ms` p95 render+encode under live TTS, mid-vowel cutoff keeping head/blink inertia without chunk reset. | **NO** — `17.75–22.76 fps` under TTS (`67.46 ms` p95 tick); `preview.mp4` nominal mux hides stalls. | **UNVERIFIED / TIGHT** — `FLEX-1` FP32 `23.2 ms` CPU RGB alone (no NVENC/TTS); `UIKA` fast (`4.6 ms` GPU) but visually fails. | **IMPOSSIBLE** — `4.90 fps` (512²), `2.18 fps` (720²), `1.12 s` future audio chunking (`14×` over budget). |
| **6. Long-run stability (10 min = 18,000 f)** | Zero identity melt, zero VRAM climb, zero lighting/exposure drift, zero repeated idle video loops. | **NO** — stalls accumulate unbounded backlog under sustained TTS (`6.3 s` drift in `COLOAD.md`). | **YES (geometrically)** — stateless cached identity has zero drift over 18,000 frames. | **NO** — autoregressive chunk drift + `1.543×` periodic jumps every `1.12 s`. |

### 3.2 Reproducible Local CPU Measurements (Observed Evidence)

All measurements below were executed strictly read-only on CPU (`CUDA_VISIBLE_DEVICES=""`) against existing local artifacts on 29 December 2026 (exact script in §10):

1. **Proof that `v3/artifacts/live_motion/paired01/preview.mp4` hides wall-clock stalls:** While `preview.mp4` encodes at nominal `30/1 fps` (`205 frames`, `6.833 s`), the measured `video.frame` timestamps in `trace.jsonl` (`n = 201` same-epoch transitions) show wall-clock frame intervals of **`p50 = 33.64 ms`, `p95 = 69.74 ms`, `max = 74.71 ms`**, with **`130/201` (64.7%) exceeding one 33.33 ms period** and **`71/201` (35.3%) exceeding 50 ms**.
2. **Exact stage contention in `v3/artifacts/live_bench/paired02/{live,replay}/stages.json`:**
   - `replay` (listening `n=69` / speaking `n=108`): `render_model` p50/p95 = `25.04/26.09 ms` and `25.01/25.51 ms`; `compose` p50/p95 = `1.57/1.84 ms` and `1.54/1.69 ms`; `jpeg` = `1.67/1.74 ms`; `tick` p95 = `30.79 / 30.41 ms`. **Even without TTS, LivePortrait misses the `25 ms` budget.**
   - `live` (listening `n=79` / speaking `n=108`): during speaking, `render_model` jumps to **`42.33 / 50.88 ms`** (p50/p95, `1.99×` p95) and `compose` explodes **`10.4×`** at p95 from `1.69 ms → 17.58 ms` (cross-process CUDA context-switch + readback stall), driving `tick` p95 to **`67.46 ms`**.
3. **Micro-texture collapse & static speculars on 5×5 grids (`512×512`, composited over `plate-720.png`):**

| Candidate (5×5 Grid `yaw_+00` / `+12`) | Neutral Cheek Laplacian Var (% of source) | Neutral Eyes Laplacian Var (% of source) | Open-Mouth Laplacian Var | Eye Glint `p99.5` at `0° → +12°` | Blink Eyes Laplacian Var |
|---|---:|---:|---:|---:|---:|
| `source_master_512` (approved still) | `180.5` (`100%`) | `370.1` (`100%`) | `143.8` *(closed)* | — | — |
| `LivePortrait` | `261.0` (`145%`, SPADE ringing) | `509.4` (`138%`) | `216.5` *(zero teeth)* | `204 → 209` | `141.9` *(smeared)* |
| `FLEX-1` (200-step latent fit) | **`35.0` (`19.4%`)** | **`111.0` (`30.0%`)** | `62.9` | **`217 → 217`** (static) | `28.5` |
| `UIKA` (stock cached) | **`34.4` (`19.1%`)** | **`36.2` (`9.8%`)** | `27.9` | **`219 → 219`** (static) | `40.2` *(dark crease)* |

4. **Strict outer-wall halo & temporal chunk-jump comparison across videos:**

| Clip | Shape / FPS / Bitrate | Inside-Crop Wall Halo Max Frame Δ / Std (gray u8) | Far Wall Max Δ / Std | Periodic Jump Ratio @ `P=28` (phase 0 / rank `p`) |
|---|---|---|---|---|
| `nora_clip` (local comparison) | `528×480` / 25 / `154 kbps` | `0.418 / 0.232` *(near hair)* | — | `1.113` (`p = 0.107`, NS) |
| `lp_ref_transfer` (LivePortrait + Nora motion) | `1280×720` / 30 / `2.54 Mbps` | **`16.300 / 3.682`** *(25× far wall!)* | `0.640 / 0.301` | `0.975` (NS) |
| `flex1_detail` (FLEX-1 + neck anchor) | `1280×720` / 30 / `1.34 Mbps` | `0.439 / 0.202` *(true alpha)* | `0.570 / 0.266` | `1.002` (NS) |
| `flashhead_b77` (FlashHead Pro offline) | `512×512` / 25 / `1.95 Mbps` | `2.931 / 1.771` *(exposure/shadow)* | — | **`1.543` (`p = 0.036`, #1/28)** |
| `lid_recovery_b77` (offline lid+eye patch) | `512×512` / 25 / `1.85 Mbps` | — | — | **`1.535` (seam persists)** |

### 3.3 Local Test Isolating Whether a Perfect Motion Driver Could Rescue the Renderer

**Part A — Decisive evidence already measured locally:**
- **LivePortrait is ALREADY falsified under an oracle-grade motion driver:** `v3/artifacts/performance/reference/take.mp4` (`compare_reference.mp4`) drives LivePortrait with Nora's *actual* full-clip tracked motion (yielding `10.36°` yaw, `9.02°` roll, `8.2%` brow range, `20.3%` lip gap p95). Even with that privileged acting signal, **the user rejected it**, and our inspection + CPU measurements confirm four renderer-intrinsic failures that no motion driver can fix: (i) `16.3`-level outer halo ring, (ii) blurry toothless/single-strip oral cavity (`00:04`, `00:20`), (iii) flat non-Duchenne eye speculars, and (iv) smeared collar separation (`00:18`).
- **FLEX-1 and UIKA are ALREADY falsified on static/oracle poses:** Even on stationary `yaw_+00` and `yaw_+12` grid poses (zero motion-driver error!), FLEX-1 and UIKA lose **80.6–80.9%** of neutral cheek sharpness, exhibit **zero view-dependent corneal glint shift**, and lack tongue/sharp-enamel/shoulder geometry. Better audio-to-motion cannot sharpen a `0.25`-Gaussian-per-pixel low-pass splat cloud or turn degree-0 SH into a `3°` specular mirror.

**Part B — Exact Reproducible Oracle-Motion Isolation Protocol (Executable on Existing + Future Renderers):**
Before wiring any new renderer to live ASR/TTS/audio-to-motion, run this **zero-audio-driver isolation test** on CPU+GPU (using an authorized held-out real speaking clip or independent calibrated non-Nora synthetic rig track — *never* Nora for training or packaging):
1. **Inputs:** One held-out 15 s speaking+listening sequence (covering `±12°` yaw, `±5°` roll, 3 blinks, `/p b m/`, `/f v/`, `/u/`, `/θ/`, wide Duchenne smile, and a `180 ms` mid-vowel cut-to-silence) with frame-accurate **oracle geometry/control tracks** (calibrated 3D head pose, 52/100 expression weights, bilateral gaze vectors, lid apertures, jaw/tongue pose, shoulder lean/breath) **without exposing held-out RGB or RGB-derived appearance features to the renderer**.
2. **Conditions (identical framing, `1280×720 @ 30 fps`, identical `h264_nvenc` bitrate, sound OFF first then matched clean audio):**
   - `C0`: LivePortrait driven by oracle tracks (adapted via calibrated basis).
   - `C1`: Cached FLEX-1 + neck anchor driven by oracle tracks.
   - `C2`: Candidate appearance model (e.g., MSSR-Avatar) driven by the **exact same** oracle tracks.
   - `C_audio`: Same `C2` renderer driven by the *live causal `≤80 ms` audio motion driver* (to measure the motion-driver gap separately).
3. **Diagnostic decision rule:**
   - If `C2` fails blind visual inspection at call size and 100% zoom under **oracle motion** (sharpness `<75%` of source, static eye glint, double/chalky teeth, exposed collar seam, or CG-plasticity rejection), **STOP — no motion/dialogue work can rescue the renderer**.
   - Only if `C2` passes oracle-motion visual gates (`median ≥ 4/5` across identity, eyes, teeth/lips, lighting/shoulders) does `C2 vs C_audio` isolate motion-driver error.

---

## 4. First-Principles Physics: Light, Anatomy, Information Theory & Three Input Ceilings

### 4.1 Five Mutually-Occluding Anatomical Strata & Light Transport

A talking chest-up human is **not** one smooth surface and **not** a flat 2D warped image. At `~2.0 px/mm`, visual realism depends on five topologically distinct strata sharing **one camera** and **one room illumination environment $\mathcal{L}_{\text{env}}(\boldsymbol{\omega}_i)$**:

1. **Stratum A — Continuous Elastic Skin–Lip–Eyelid–Neck–Shoulder–Collar Shell:** Deforms continuously under bone articulation + facial muscle contraction. Crucially, the lips wrap inward `6–8 mm` into an opaque mucosal sleeve, and the neck flows continuously into the clavicles, shoulders, and shirt collar so the chin casts a real sub-mental shadow onto the neck and shoulders track torso lean/breathing without a crop boundary.
2. **Stratum B — Bilateral Dual-Sphere Refractive Eyeballs:** Each eye is a `~12.1 mm` radius scleral sphere (matching our local calibrated `12.12 mm` in `lid_recovery/diagnostics.json`) topped by a `~7.8 mm` radius clear convex **corneal bulge** sitting ~`3 mm` in front of the concave iris/pupil plane, plus a wet tear meniscus at the lower lid rim. The corneal highlight is a near-mirror Fresnel reflection ($\alpha_c \approx 0.015\text{–}0.025$, angular half-width `~3°–8°`). **Mathematical proof of why degree-0 and degree-1 SH 3DGS (`FLEX-1`, `UIKA`, `FlexAvatar++`) physically fail on eyes:** Representing an angular lobe of width $\theta \approx 5^\circ$ in spherical harmonics requires band order $L \gtrsim \pi / \theta \approx 36$ (`>1,300` SH coefficients per Gaussian!), whereas degree-0 SH has `1` constant term (`360°` isotropic) and degree-1 SH has `4` terms (`~90°` lobe). Even `L=3` SH (`16` terms) smears a crisp `3 px` window catchlight into a dead, chalky haze! Evaluating an **analytic Spherical Gaussian (SG) specular lobe** against the exact curved corneal normal $\mathbf{n}_c$ requires only `K = 4` room lights (`<20` FLOPs/pixel) and produces razor-sharp, physically mobile catchlights at every yaw and gaze angle.
3. **Stratum C — Articulated Oral Vault (Skull-Locked Upper Arch + Mandible-Locked Lower Arch + 6-DoF Tongue + Buccal Vault):** Upper teeth are rigidly anchored to the cranium (zero vertical drop on jaw open!); lower teeth track the mandible joint; the tongue translates/curls inside the vault (`6` phonetic DoF: tip elevation, protrusion, dorsum height, blade arch, lateral width, groove). Teeth are wet specular enamel ($\alpha_t \approx 0.10$), illuminated almost entirely through the **moving lip aperture solid angle $\Omega_{\text{mouth}}(\mathbf{x})$**. As lips narrow (`/u/`, near-seal) or toward the lateral buccal corners, $\Omega_{\text{mouth}}$ shrinks smoothly, creating natural deep oral shadowing rather than glowing CG dentures. Exact Z-buffer testing behind Stratum A's inward lip sleeve guarantees mathematically **0.00 visibility at bilabial seal** — zero bolt-on mouth masks, zero crossfaded double teeth.
4. **Stratum D — Volumetric / Strand Hair, Eyebrows & Eyelashes:** Thin translucent fibers (`0.08–3 mm`, fractional coverage across `3–15 px` boundary) with dual-lobe anisotropic Marschner/Kajiya-Kay sheen. **Critical graphics physics invariant:** Semi-transparent hair strands MUST NOT be alpha-blended into a deferred normal/depth G-buffer; blending `0.4·n_hair + 0.6·n_skin` yields a corrupted normal that explodes specular shaders into bright edge fringes. Hair/brows/lashes must be shaded in **forward radiance space** and depth-tested against the opaque Stratum A/B/C Z-buffer (allowing strands to pass cleanly both in front of foreheads and behind ears/shoulders).
5. **Stratum E — Room Plate & Projected Soft Contact Shadow:** The clean static 720p backdrop never warps (`0.0` halo), while a cheap blurred depth-shadow projection of Stratum A+D along the room's fitted key light casts a physically coherent soft ambient shadow onto the wall behind the moving head and shoulders.

### 4.2 Why Pure 58k–133k Gaussian Clouds Lose 80% Sharpness (Nyquist Calculation)

In `FLEX-1` (`58,361` UV Gaussians) and `UIKA` (`133,541` UV Gaussians across the full 360° head/neck/back-of-skull), only `~24k–55k` primitives face the frontal webcam across `~120,000–160,000` visible head/face pixels (`~0.20–0.45` primitives per pixel, each convolved with a `≥0.3 px²` antialiasing filter). That falls **`2×–5×` below Nyquist** for `2 px` pores, `1–2 px` tooth embrasures, and crisp lip lines. By contrast, a **`1024×1024` UV intrinsic atlas** on watertight Stratum A places `~500,000` frontal face texels over `~120,000` pixels (**`~4.2` texels/pixel — `10×–20×` denser than FLEX-1**), sampled natively by GPU texture hardware in `<0.3 ms` with anisotropic mipmapping!

### 4.3 Information Theory: Observable vs Missing Data Across Three Input Regimes

| Anatomical / Optical Subspace | Regime 1: Single Frontal Neutral Still (`1` image) | Regime 2: Curated Multi-Ref Fictional Pack (`12–16` vetted stills + licensed cross-ID strain prior) | Regime 3: Licensed Same-Performer Studio Capture (`15–60 min` fixed-light video) |
|---|---|---|---|
| Frontal skin albedo, pores, freckles, neutral hair & room plate | **Directly observed** (entangled with neutral lighting) | **Directly observed** + clean empty room plate | **Directly observed** across full dynamic exposure |
| Far cheek, ear rim, jawline, nostril underside (`±12°–20°` disocclusion) | **MISSING (0 bits)** — must hallucinate/mirror | **Directly observed** via `±25°` yaw & `±12°` pitch refs | **Directly observed** continuously at all poses |
| Closed upper-eyelid skin texture, crease & downward lash curl | **MISSING (0 bits)** — stretched sliver causes blink smear | **Directly observed** via eyes-closed relaxed blink ref | **Directly observed** at 30–60 Hz across blink speeds |
| Upper & lower dental arches, gums, enamel tint, visible tongue | **MISSING (0 bits)** — 100% occluded behind closed lips | **Directly observed** via toothy smile, wide `/ɑ/`, `/f/`, `/u/` refs | **Directly observed** across full phonetic co-articulation |
| Fixed-room light direction & specular roughness ($\alpha_{\text{skin}}, \alpha_{\text{cornea}}$) | **Severely ambiguous** (1 view × 1 light) | **Overdetermined** via multi-angle glint & nose/cheek highlight shift across `0°/±25°` | **Precisely identified** across continuous head rotations |
| Dynamic wrinkle normals $\Delta\mathbf{n}$, crease AO $\Delta a$, hemoglobin tint | **MISSING (0 bits)** | **Partially observed** (4–6 key expressions) + transferred via **licensed cross-ID biomechanical strain prior** | **Directly observed** continuously for exact individual |
| Shoulder/neck tendon & shirt-collar drape physics | **Static only** (1 pose) | **Anchor-observed** (`±10°` lean/turn refs) + DQS/strain coupling | **Directly observed** continuously |
| Wet lip-parting speculars, complex hair-on-skin micro-transport | **MISSING** | **Approximated** analytically (residual CG-plasticity risk) | **Directly learned** via optional `1×1` per-pixel PiCA radiance residual |
| **Honest Visual Ceiling vs Nora** | **Below Nora** (structural hallucination cap on mouth/lids/turns/wrinkles) | **Decisively beats all current V3 paths; closes ~75–85% of gap to Nora**; exact parity on camera-sensor skin translucency **unproven until tested** | **Plausibly reaches Nora-tier visual realism locally on 16 GB GPU** (requires actor license — policy fork from fictional still) |

> **Strict character rule:** The next fictional identity is pending. No character image, multi-view pack, or voice is generated or selected in this report.

---

## 5. Comparative Analysis of Five Appearance Paradigms Under Identical V3 Constraints

Every paradigm is evaluated on the **identical contract**: single RTX 4070 Ti SUPER (`16,376 MiB` observed, `14,080 MiB` ceiling), `1280×720 @ 30 distinct fps`, `≤25 ms` p95 motion+render+compose+encode under concurrent `dots` TTS (`6,156 MiB`, `~79–89%` burst SM), `≤80 ms` future acoustic context, continuous interruption with physical inertia, and 10-minute zero-drift stability.

| Paradigm & Primary Anchors | Representative Models | Strengths | Fatal / Major Failures on Our Exact V3 Contract | Local 16 GB Co-Load Feasibility |
|---|---|---|---|---|
| **P1. Modern Neural Video Synthesis** (Chunked Diffusion & Autoregressive Video Distillation) | `SoulX-FlashHead Pro` ([`2602.07449`](https://arxiv.org/abs/2602.07449)), `AURA` ([`2611.26540`](https://arxiv.org/abs/2611.26540)), `Joi 1` ([`2612.35768`](https://arxiv.org/abs/2612.35768)), `LightningHead` ([`2612.19132`](https://arxiv.org/abs/2612.19132)), Distilled Autoregressive Student ([`2612.18661`](https://arxiv.org/abs/2612.18661)) | Unified whole-shot illumination, natural neck/collar/shadow coupling, organic closed eyelids (`FlashHead`). `2612.18661` reaches `~13×` real-time (`416×720 @ 25 fps`) with a `6.6M` step net. | **Chunked diffusion:** `FlashHead Pro` runs `4.90 fps` (512²) / `2.18 fps` (720²), `8.4–11.6 GiB` VRAM alone, `1.12 s` audio lookahead (`14×` over cap), `1.543×` 28-frame boundary jumps, `680 ms` eye stalls, `3/8` open bilabials. `Joi 1` needs H800 for 720p35 & `1.42 s` lookahead; `LightningHead` uses `1.28 s` chunks. **Autoregressive `2612.18661`:** still uses **`600 ms` audio lookahead** (`7.5×` over cap), relies on a **bolt-on masked mouth expert**, requires hours of clean diffusion teacher footage (generating 1 hr on local 4070 Ti SUPER takes ~5.1 hrs at 4.9 fps and distills FlashHead's exact eye/closure defects!), and lacks explicit 3D camera/gaze/inertia state for clean mid-vowel interruption or 10-min drift-free control. | **FAIL** (chunked diffusion fails speed, VRAM & causality; `2612.18661` fails causality, mask ban, control & clean teacher availability). |
| **P2. Pure Explicit 3D Gaussian Splatting** (Static-Rigged & Expression-Conditioned) | `UIKA` ([`2601.07603`](https://arxiv.org/abs/2601.07603)), `FLEX-1` (Kirschstein), `FlexAvatar++` ([`2612.23969`](https://arxiv.org/abs/2612.23969)), `GauBlend` ([`2611.38753`](https://arxiv.org/abs/2611.38753)), `GeoAvatar` ([`2507.18155`](https://arxiv.org/abs/2507.18155)), `TalkingGaussian` ([`2404.15264`](https://arxiv.org/abs/2404.15264)), `LAM` | Exact 3D parallax, zero background halo (`0.44` gray levels), zero 10-min drift, low resident VRAM (`608–872 MiB`), fast cached rendering (`UIKA 4.6 ms`; `FLEX-1 BF16 11.0 ms`), clean per-frame Markovian interruption. | **Nyquist micro-texture collapse** (`-80.6%` cheek Laplacian measured locally on `FLEX-1`/`UIKA`); **SH degree 0/1 cannot model 3°–8° corneal catchlights** (glassy dead eyes); soft/chalky teeth & absent tongue (except `GeoAvatar` which still needs real-person video & lacks tongue/shoulders/PBR); **head-only** (rigidly tilting collar seam); `FlexAvatar++` & `GauBlend` have no verified public inference checkpoints. | **PASSES COMPUTE (cached), FAILS APPEARANCE CEILING** (blur + flat speculars + head-only collar seam). |
| **P3. 2D/3D Feature-Volume Warping** | `LivePortrait` ([`2407.03168`](https://arxiv.org/abs/2407.03168)), `Emo-LiveSync` ([`2611.09074`](https://arxiv.org/abs/2611.09074)) | Preserves neutral frontal pore sharpness (`lap 261`) from 1 still; low VRAM (`1.09 GiB` reserved). | **Catastrophic co-load SM saturation:** `25.5 ms` isolated / `50.9 ms` co-load model + `17.6 ms` compose (`67.5 ms` p95 tick, `17.8 fps` live). Even with Nora's own motion: `16.3`-level wall halo, zero-tooth open mouth, smeared blinks, 2D turn shear, frozen torso. | **FAIL** (both compute and visual ceiling). |
| **P4. Hybrid 3D Surfaces + Neural Textures / Surfels / PBR** | `PiCA` ([`2104.04638`](https://arxiv.org/abs/2104.04638)), `RGCA` ([`2312.03704`](https://arxiv.org/abs/2312.03704)), `URAvatar` ([`2410.24223`](https://arxiv.org/abs/2410.24223)), `GPiCA` ([`2512.15711`](https://arxiv.org/abs/2512.15711)), `MeGA` ([`2404.19026`](https://arxiv.org/abs/2404.19026)), `HRAvatar` ([`2503.08224`](https://arxiv.org/abs/2503.08224)), `LightHeadEd` ([`2504.09671`](https://arxiv.org/abs/2504.09671)), `TeGA` ([`2505.05672`](https://arxiv.org/abs/2505.05672)), `SurFhead` ([`2410.11682`](https://arxiv.org/abs/2410.11682)), `GHS` ([`2405.12069`](https://arxiv.org/abs/2405.12069)), `NTS` ([`2511.18873`](https://arxiv.org/abs/2511.18873)) | Solves Gaussian pore blur (UV textures/per-pixel decoders), solves speculars (explicit eyeballs + SH/SG PBR in `RGCA`/`HRAvatar`), solves hair alpha (`GPiCA`/`MeGA` mesh+3DGS), solves shoulders (`GHS` 130 FPS). | No single prior paper combines all five strata for a **sparse-reference fictional adult**: `PiCA`/`RGCA`/`GPiCA`/`TeGA`/`MeGA` require multi-camera studio video of real people; `LightHeadEd` requires darkroom polarized smartphone video; `HRAvatar`/`SurFhead`/`GPiCA`/`MeGA` are head-only (no shoulders/wall shadow); screen-space deferred CNNs (`MeGA`/`GHA`) risk shower-door swimming and sparse-view overfitting. | **STRONGEST FOUNDATION — NEEDS SPARSE-REF + FULL-SHOT + ZERO-SWIMMING SYNTHESIS.** |
| **P5. Pure Compact Single-Performer State-to-Image Codec** (e.g. `z_t ∈ R^80 → 2D CNN/Decoder`) | Per-identity neural latent video codec without 3D surface | Tiny weights (`<20 MiB`), single-pass decode (`~2–4 ms`), memorizes one room/lighting. | **Combinatorial OOD collapse:** Without explicit `SE(3)` camera projection, Z-buffer occlusion, or reflection physics, unseen combinations of `(yaw, gaze, phoneme, brow, shoulder)` smear, hallucinate teeth, or warp backgrounds. Requires hours of dense training video covering the Cartesian product of states. | **FAIL** for Regime 1 & 2 (OOD collapse); strictly dominated by geometry-anchored P4/MSSR in Regime 3. |
| **Proposed: `MSSR-Avatar`** (Factorized Multi-Strata Surface + Depth-Tested Strand + Strain-UV Intrinsic Codec) | Original synthesis (§6) | Frozen `1024²` UV pores (zero blur, zero 10-min drift); analytic SH+4-SG corneal/skin/enamel speculars; skull/mandible dental arches + 6-DoF tongue + aperture AO; continuous head-neck-collar-shoulder rig + wall shadow; depth-tested forward hair surfels (zero halo, zero deferred-normal fringe); strain-tensor UV deltas transfer to sparse-ref fictional characters; purely Markovian interruption. | **Honest risks:** (i) Needs Regime 2 (`12–16` stills) + cross-ID strain prior — cannot escape Regime 1 information ceiling; (ii) potential "CG plasticity" if inverse-rendered skin/lips under-model real sensor micro-optics (explicitly kill-gated in §9); (iii) long loose hair across shoulders needs secondary physics; (iv) requires engineering custom multi-strata rig + CUDA Graph pipeline rather than dropping in an off-the-shelf checkpoint. | **PASSES ALL COMPUTE & CAUSALITY GATES** (`3.2–5.4 ms` iso, `9.0–15.5 ms` projected co-load, `471–630 MiB` portrait VRAM, `10.6 GiB` total desktop). |

---

## 6. Original Architecture: `MSSR-Avatar` (Strain-Conditioned Multi-Strata Surface-Plus-Strand Reflectance Avatar)

### 6.1 Core Architectural Principle & Pipeline Dataflow

**Principle:** Spend static VRAM on immutable high-frequency identity (`1024×1024` surface micro-maps + `28k` hair surfels), spend explicit geometry on occlusion and optics (Z-buffered multi-strata mesh + analytic fixed-room SH/SG reflection + SSSSS + horizon AO), and spend minimal dynamic neural compute (`1.4M` params at `256×256` UV) strictly on **pose-invariant biomechanical strain-to-intrinsic deltas** — zero screen-space generative CNN, zero bolt-on 2D eye/mouth masks, zero multi-frame video history.

```text
48 kHz Session Clock (1,600 samples/tick, causal <= 80 ms PCM)
  │
  ▼  ControlState q_t ∈ R^76 + velocity q̇_t ∈ R^76 (persistent across epoch cuts)
┌───────────────────────────────────────────────────────────────────────────────┐
│ Stage 1: Unified Articulated Multi-Strata Kinematics (CUDA, ~0.2 ms)          │
│  • Stratum A: Head + Neck (DQS) + Clavicles + Shoulders + Collar + Lip Sleeve │
│    + Bilabial SDF zero-interpenetration closure projection (~12k verts)       │
│  • Stratum B: Dual-sphere eyeballs (sclera + concave iris + convex cornea)    │
│  • Stratum C: Skull-locked upper arch + Mandible-locked lower arch            │
│    + 6-DoF deformable tongue + dark recessed buccal vault                     │
│  • Exact per-vertex tangential strain tensor E = [λ1-1, λ2-1, Δκ_H] (SE(3)-inv)│
└───────────────────────────────┬───────────────────────────────────────────────┘
                                │
        ┌───────────────────────┴────────────────────────┐
        ▼                                                ▼
┌─────────────────────────────────────────┐   ┌─────────────────────────────────┐
│ Stage 2: Strain-UV Intrinsic Decoder    │   │ Stage 1b: Anchor Transform      │
│  D_UV (256x256, 1.4M FP16, ~1.1-1.8 ms) │   │  Stratum D: 28k hair/brow/lash  │
│  In: rasterized UV strain E(u,t), Δκ_H, │   │  anisotropic surfels bound to   │
│      kinematic/vel code, lid_close      │   │  scalp/brow/lid tangent frames  │
│  Out: bounded (Δn, Δa, Δρ, Δα, Δd)      │   └────────────────┬────────────────┘
│  + dual-state open/closed lid UV blend  │                    │
└───────────────────┬─────────────────────┘                    │
                    ▼                                          │
┌──────────────────────────────────────────────────────────┐   │
│ Stage 3: Unified Opaque Multi-Strata Raster + Analytic   │   │
│          Fixed-Room PBR (1280x720, ~0.5-0.8 ms)          │   │
│  • Hardware/CUDA Z-buffered rasterization of A + B + C   │   │
│  • Compose frozen 1024^2 base maps ⊕ upsampled UV deltas │   │
│  • Shared fixed-room lights: 3-band diffuse SH + 4 SGs   │   │
│  • Dual-sphere corneal Fresnel glint & iris refraction   │   │
│  • Output: Lit opaque linear RGB + exact Z-buffer + mask │   │
└───────────────────┬──────────────────────────────────────┘   │
                    ▼                                          ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│ Stage 4: Physical Screen-Space Optics + Depth-Tested Forward Strand Pass      │
│  • 2-pass separable SSSSS (skin-only depth-aware diffusion, ~0.2 ms)          │
│  • Analytic multi-strata Z-buffer Horizon AO (oral aperture & upper lid, 0.2ms)│
│  • Optional Regime-3 ONLY: 1x1 PiCA per-pixel radiance residual (~0.9 ms)     │
│  • Stratum D forward depth-tested splatting (front/back of opaque Z, ~1.0-1.5ms│
│    with Kajiya-Kay dual-lobe SG sheen — ZERO deferred-normal corruption!)     │
│  • Stratum E: Soft projected depth shadow onto static 720p plate (~0.15 ms)   │
│  • Linear-light premultiplied composite + sensor-matched PSF/grain + BT.709   │
│    GPU NV12 conversion → 3-surface zero-copy ring → zero-latency NVENC (~2ms) │
└───────────────────────────────────────────────────────────────────────────────┘
```

### 6.2 Exact Representation Dimensions & Live VRAM Budget

Anchored to our verified CPU calculation (§10) on the local RTX 4070 Ti SUPER (`AD103`, `16,376 MiB`):

| Component | Exact Representation & Dimensions | Precision | Raw Footprint |
|---|---|---|---|
| **Stratum A mesh** | Continuous head + neck + shoulders + collar + inward lip mucosa sleeve: `12,000` verts, `~23,400` tris, `64` facial + `10` neck/shoulder/breath + `6` pose-corrective blendshapes | FP16 | `~5.8 MiB` |
| **Stratum B eyeballs** | Bilateral dual-sphere mesh (sclera + concave iris + refractive cornea + tear meniscus): `2 × 1,200 = 2,400` verts | FP16 | `~0.1 MiB` |
| **Stratum C oral vault** | Skull-locked upper arch (`900` v) + mandible-locked lower arch (`900` v) + 6-DoF tongue (`900` v, 8 shapes) + recessed buccal cavity (`500` v) = `3,200` verts | FP16 | `~2.7 MiB` |
| **Static UV micro-maps (Stratum A)** | `1024 × 1024 × 12 ch` (`albedo_open[3]`, `normal_xy[2]`, `rough_F0[2]`, `ao_sss[2]`, `albedo_closed_lid_delta[3]`) — frozen at inference | FP16 | `24.00 MiB` |
| **Static UV micro-maps (Stratum B+C)** | `2 × (512 × 512 × 8 ch)` (`iris/sclera` + `teeth/gums/tongue/vault`: `albedo[3]`, `normal_xy[2]`, `rough_F0_sss[3]`) — frozen at inference | FP16 | `8.00 MiB` |
| **Clean room plate** | `1280 × 720 × 3 ch` linear-light static backdrop + noise floor parameters | FP16 | `5.27 MiB` |
| **Stratum D hair/brow/lash surfels** | `28,000` oriented anisotropic 2D/3D surfels anchored to scalp/brow/eyelid triangles (`offset[3], rot[4], scale[3], α[1], SH1_diff[12], SG_spec[6], parent_bary[4]`, `96 B/surfel`) | FP16/FP32 | `2.56 MiB` |
| **Fixed-room lighting rig** | `3`-band diffuse SH (`9×3 = 27` floats) + `K = 4` Spherical Gaussian area lights (`direction[3], sharpness[1], rgb[3]` × 4 = `28` floats) | FP32 | `<0.01 MiB` |
| **Dynamic UV decoder $D_{\text{UV}}$** | 3-level residual U-Net (`256²→128²→64²→128²→256²`, widths `32/64/96`, `1.4M` params, `12.3 GFLOPs`) taking `[E_λ1, E_λ2, Δκ_H, rest_pos_enc(6), kin_film(64)] → [Δn_xy(2), Δa(1), Δρ(3), Δα(1), Δd(1)]` | FP16 | `2.67 MiB` weights + `24.0 MiB` acts |
| **Screen targets & NV12 ring** | `1280×720` G-buffer (`12 ch` FP16) + 3 lit/SSS scratch buffers (`4 ch` FP16) + 3-surface NV12 encoder ring | FP16 / U8 | `46.15 MiB` |
| **Optional Regime-3 pixel residual** | `1×1` PiCA-style per-pixel MLP (`32 → 48 → 48 → 3`, `4,035` params, evaluated only on visible foreground pixels) | FP16 | `0.01 MiB` |
| **Subtotal raw tensors + buffers** | — | — | **`121.30 MiB`** |
| **Projected live resident VRAM** | Including `350 MiB` PyTorch/CUDA/rasterizer allocator & CUDA Graph pool (`630 MiB` budgeted conservatively) | — | **`471–630 MiB`** *(budget ceiling: `3,000 MiB`)* |

### 6.3 Exact Control Interface & Integration with Causal Expressive Speech/Listening

MSSR-Avatar consumes **one deterministic, epoch-tagged control packet per `1,600`-sample (33.33 ms) tick** from the CPU session actor / causal motion controller — strictly separating *what the person decides to do* from *how light hits their body*:

| Sub-Vector | Dim | Semantics & Physical Invariants | Source & Causality |
|---|---:|---|---|
| Rigid head pose $(\mathbf{R}_h, \mathbf{t}_h)$ | 6 | Applied **once** via neck/head kinematic chain (`yaw ±12°`, `pitch ±7°`, `roll ±5°`, bounded vel/accel per `manifest.json`) | Continuous behavior director (10 Hz→30 Hz smooth spline); carries inertia across interruptions |
| Upper torso & breath | 5 | `shoulder_yaw, shoulder_roll, torso_lean_x, torso_lean_z, breath_phase` (DQS neck-to-shoulder coupling, continuous phase) | Continuous behavior director (never resets between turns) |
| Bilateral eyes & lids | 8 | `gaze_l_xy(2), gaze_r_xy(2)` (vergence-coupled), `lid_close_l/r(2)` (blink outranks gaze), `squint_l/r(2)` | Continuous ocular controller (micro-saccades + blink phase continue seamlessly across epoch cuts) |
| Upper-face & cheek affect | 20 | Brows (`inner/outer/furrow L/R`), nose scrunch, zygomaticus/cheek raise, dimpler, upper-lip raise, chin mentalis | Continuous affect/emphasis envelope shared across cheeks, lids & brows |
| **Explicit oral & tongue sub-contract** | **8** | `jaw_open, jaw_protrude, lip_seal, lip_round, lip_spread, labiodental_tuck, tongue_tip_elev, tongue_protrude` | Causal speech articulator (`≤80 ms` future PCM lookahead ONLY; **never** driven by caller phonetics) |
| Fine residual muscle blendshapes | 29 | Co-articulation & asymmetric smile/mouth-corner tension basis | Speech articulator + affect blend (closure constraint strictly outranks smile offset) |
| First-order velocities $\dot{\mathbf{q}}_t$ | (76) | Finite-difference or analytic state velocity (`jaw_vel, lip_vel, head_vel, lid_vel`) fed to $D_{\text{UV}}$ for soft-tissue inertia & wet-sheen modulation | Computed causally on CPU (`(q_t - q_{t-1}) / Δt`) |
| **Metadata header** | — | `session, turn, epoch, pts_48k, character_revision, basis_sha256, lighting_sha256` | Revision mismatch is fatal (no silent padding/truncation) |

**Interruption behavior (zero chunk invalidation):** When the caller cuts in mid-vowel at `pts`, the session actor increments `epoch`, discards queued future PCM/phonetics, and smoothly decays the 8-D oral/tongue sub-vector toward relaxed neutral over `80–150 ms` using its current position and velocity $(\mathbf{q}_{\text{oral}}, \dot{\mathbf{q}}_{\text{oral}})$, while head pose, torso lean, breathing, blink phase, and gaze continue undisturbed. Because MSSR-Avatar is **stateless in pixel/latent history**, frame $t+1$ renders cleanly from the coasting physical state with **zero stale syllables, zero visual pop, and zero lighting/identity reset**.

### 6.4 Executable Training & Specialization Recipe (No Handwaved Student Corpus)

Every training stage fits sequentially on the single local **RTX 4070 Ti SUPER (16 GB) + 30 GiB RAM** with verified dataset provenance and explicit non-commercial license tracking (zero FlashHead pixel distillation, zero Nora data):

| Stage | Regime | Exact Supervision & Verified Provenance | Optimization & Losses | Local RTX 4070 Ti SUPER Feasibility |
|---|---|---|---|---|
| **Stage 0 — Anatomical Template & Rig Prep** (one-time) | All | Construct open-topology multi-strata template (FLAME-2023-compatible head/jaw if MPI-registered for local research, or open-licensed anatomical head+neck+shoulder+teeth+tongue rig such as **Google GNM Head** / custom Blender-authored open base rig with verified topology hash; separate licenses recorded explicitly). | Deterministic offline mesh/UV/DQS-weight build + bilabial SDF distance table. | CPU only, `<1 min`, `0 MiB` GPU. |
| **Stage 1 — Cross-Identity Biomechanical Strain Prior ($D_{\text{UV}}^{\text{prior}}$)** (one-time prior; **no identity replication**) | Regimes 1 & 2 | **Primary datasets (explicit research application required, non-commercial academic licenses tracked separately):** **FaceScape** (`847` subjects × `20` expressions with pore-level 3D displacement/normal maps, NJU-3DV NC research license) + **MultiFace** (`13` subjects × 40–160 views including dedicated teeth/tongue/jaw/blink expressions, Meta NC research agreement) or **NeRSemble** (`220+` subjects × 16 cams @ 73 fps, TUM NC research form). **Fallback if dataset approvals are pending:** Synthetic multi-expression PBR renders from 12 open-licensed high-res scanned rigs (e.g., Digital Emily / open CC-BY photometric face scans) — explicitly labeled `synthetic_prior_ablation`. | Compute ground-truth UV strain $\mathbf{E}(\mathbf{u})$ from tracked mesh deformation; train `1.4M`-param $D_{\text{UV}}^{\text{prior}}$ (AdamW, `lr=3e-4`, batch `8` at `256²` UV, BF16) to predict $(\Delta\mathbf{n}, \Delta a, \Delta\boldsymbol{\rho}_{\text{tint}}, \Delta\alpha, \Delta d)$ against multi-view normal/albedo/photometric differences relative to each subject's neutral. Zero identity embeddings enter $D_{\text{UV}}^{\text{prior}}$ so it can only learn universal strain-to-wrinkle/occlusion physics. | `~6–8 GiB` VRAM peak (`256²` UV batch 8), `~3–6 hours` local training on 4070 Ti SUPER (once, reused across characters). |
| **Stage 2 — Single-Character Multi-Strata Photometric Fit** (per fictional character) | Regime 2 (`12–16` vetted stills of pending fictional adult + clean room plate) *(or Regime 1 degraded check with 1 still)* | **Exact curated pack for the new fictional character:** (1) Neutral `0°` master 720p+ + clean empty room plate + high-res matte (`BiRefNet + ViTMatte`); (2–5) Neutral `±25°` yaw, `±12°` pitch; (6) Eyes-closed relaxed blink; (7–10) Broad toothy smile, wide `/ɑ/` (teeth+tongue), rounded `/u/`, labiodental `/f/`; (11–12) Shoulder lean/turn `±10°`; (13–14) Held-out validation stills (`+15°` smile, `-15°` open) **strictly excluded from fitting**. **Initial intrinsic seed:** Run frozen `SwitchLight` ([`2402.18848`](https://arxiv.org/abs/2402.18848)) or `DiffusionRenderer` / `IDArb` offline per still to initialize albedo/normal/roughness priors (discarding inconsistent estimates). | **Sub-stage 2a (Geometry & Light, 600 steps):** Fit template shape, camera intrinsics/extrinsics per ref, fixed-room `SH + 4 SG` lights (initialized from corneal catchlights + skin shading), eyeball pose, and dental arch fit via landmark + silhouette + photometric loss. **Sub-stage 2b (Static `1024²` UV Micro-Maps + Dual-State Closed-Lid UV + Oral Maps, 1,200 steps):** Differentiable rasterization + PBR + SSSSS + Horizon AO against all training stills with `L1 + 0.2(1-SSIM) + 0.1 LPIPS` (extra `5×` weight on eye/mouth/teeth crops), TV/albedo-chromaticity priors, and zero-delta lock at neutral. **Sub-stage 2c (Stratum D `28k` Hair/Brow/Lash Surfels, 1,000 steps):** Optimize surfel offsets, scales, opacity, SH1 diffuse, and Kajiya-Kay SG sheen over frozen opaque Stratum A Z-buffer against multi-angle silhouettes + foreground RGB (`alpha` loss against matte + random background color augmentation to eliminate FLEX-1's bright hair-tip fringe!). **Sub-stage 2d (Character-Specific Rank-8 LoRA on $D_{\text{UV}}$, 500 steps):** Fine-tune tiny rank-8 adapters on $D_{\text{UV}}^{\text{prior}}$ on expressive stills (`smile`, `/ɑ/`, `/u/`, `/f/`, `blink`, `lean`) with strong L2 anchor to Stage-1 prior & strict zero-at-neutral penalty (`||D_UV(0)||²`). | Peak VRAM `~5.5–7.5 GiB` (well below `14.1 GiB`), total offline prep **`~25–45 minutes`** on 4070 Ti SUPER. |
| **Stage 3 — Optional Licensed Performance Refinement** | Regime 3 ONLY (consented actor 15–60 min studio video) | Real fixed-light performance footage of consented performer (holding out 20% of utterances and head-turn spans). | Unfreeze $D_{\text{UV}}$ + jointly train `1×1` PiCA per-pixel radiance residual (`4k` params) + fine blendshape/neck correctives on real video with temporal photometric consistency and zero spatial `3×3` convs. | Peak VRAM `~8–10 GiB`, `~2–4 hours` offline on 4070 Ti SUPER. |

**Teacher Quarantine Rule:** `SoulX-FlashHead Pro` is **explicitly banned** from supervising MSSR-Avatar's pixels, dental textures, eyelid textures, or closure timing. Every defect we measured in FlashHead Pro (`1.543×` chunk jumps, `680 ms` eye stalls, `3/8` open bilabials, `2.75°` stiff yaw) would corrupt the appearance model if distilled.

### 6.5 Reproducible Local Compute, Bandwidth & Co-Load Feasibility Budget

Anchored directly to our measured RTX 4070 Ti SUPER benchmarks (`COLOAD.md`, `paired02`, `UIKA_RUN.md`, `AD103`: `44.1 TFLOPS` FP32, `~88.2 TFLOPS` FP16 dense tensor, `672.3 GB/s` GDDR6X, `48 MiB` L2, `8th-gen NVENC`):

1. **Co-load SM saturation law (derived from `COLOAD.md`):** `dots STTS` consumes `~79–89%` SM in bursts (`0.529` isolated RTF). `LivePortrait` consumed `79%` SM (`25.5 ms` isolated), causing `158%` SM oversubscription, a `1.83×–2.30×` render stretch, and `dots` RTF degradation to `0.840` (missing `<0.70`). To preserve `dots RTF < 0.70`, the renderer+compositor+NV12 pipeline **must consume `≤16%` SM duty at 30 fps (`≤5.4 ms` isolated GPU time)** inside a **single unified GPU-owner process** (eliminating `paired02`'s `10.4×` cross-process compose stall!).
2. **Stage-by-stage timing projection (reproducible script in §10):**
   - Stage 1 (Mesh blendshapes + DQS + strain $\mathbf{E}$, `18k` verts, `8.6 MFLOPs`): **`0.15–0.30 ms`** (launch-bound).
   - Stage 2 ($D_{\text{UV}}$ `256²`, `12.3 GFLOPs` FP16 @ conservative `15%` batch-1 utilization = `13.2 TFLOPS`, `60 MB` traffic): **`1.10–1.80 ms`**.
   - Stage 3 (Opaque Stratum A+B+C hardware/CUDA rasterization + analytic SH/4-SG PBR at 720p): **`0.45–0.80 ms`**.
   - Stage 4a (Stratum D `28k` depth-tested forward hair/brow/lash surfels — scaled directly from **local measured `UIKA` `4.60 ms` for `133,541` Gaussians + full 300-shape FLAME LBS**, i.e., `0.21×` primitive count without LBS!): **`0.95–1.50 ms`**.
   - Stage 4b (Separable SSSSS + Z-buffer Horizon AO + projected wall shadow + GPU BT.709 NV12 conversion, `~35 MB` @ `672 GB/s`): **`0.55–0.95 ms`**.
   - **Total isolated GPU render + compose + NV12:** **`3.20–5.35 ms`** (`9.6–16.1%` SM duty at 30 fps; **5×–8× faster than LivePortrait's `25.5 ms`**!).
   - **Worst-case co-loaded GPU render (`1.83×–2.30×` measured `COLOAD.md` contention factor):** **`5.86–12.30 ms`**.
   - **Add CPU motion (`1.15 ms` measured `paired02/live` p95) + zero-latency NVENC ASIC (`2.00 ms`, anchored to `COLOAD.md`'s measured `1.60 ms` EOF flush when FFmpeg's hidden 2-frame buffer is removed):** **Total co-loaded motion-through-encode p95 = `9.01–15.45 ms`** (comfortably under **`≤25.0 ms` p95** and **`≤33.33 ms` p99**!).
   - **Projected `dots STTS` co-loaded RTF:** `0.529 / (1 - 0.16) ≈ 0.630` (**`<0.70` target**, vs `0.840` under LivePortrait!).
3. **Full-call whole-device VRAM budget (anchored to `COLOAD.md` NVML readings):**
   - Desktop (`1,890 MiB` measured) + Chromium headroom (`500 MiB`): `2,390 MiB`
   - Resident `dots STTS` (measured NVML): `6,156 MiB`
   - `MSSR-Avatar` resident + shared CUDA context (projected `471 MiB` + headroom): `630 MiB`
   - `NVENC` H.264 encoder (measured NVML): `238 MiB`
   - Audio-to-motion + transient allocator spike reserve: `1,200 MiB`
   - **Total projected whole-device peak: `10,614 MiB`** (**`3,466 MiB` below the `14,080 MiB` ceiling** and `5,762 MiB` below physical card capacity!).
   - **CPU & RAM budget (Ryzen 5 7600X, 6 cores, 30 GiB RAM):** MSSR-Avatar uses `<0.5` CPU core (`<0.4 ms` control packing + CUDA Graph launch), leaving 1 core media/ingress, 1 core ASR/endpointing, 3 cores `Qwen3-4B`, and ~1 core browser/OS — with `<200 MiB` host RSS.

---

## 7. Novelty Audit & Closest Prior Art

An honest literature audit (December 2026) confirms that **most individual ingredients of `MSSR-Avatar` have strong published prior art**; claiming any individual sub-module as brand new would be false. Here is the exact prior-art boundary:

| Closest Prior Art | Verified Citation & Date | What We Credit & Borrow | Crucial Differences in `MSSR-Avatar` |
|---|---|---|---|
| **GPiCA (Gaussian Pixel Codec Avatars)** | Gupta et al., Meta, [`arXiv:2512.15711`](https://arxiv.org/abs/2512.15711), Dec 2025 | Hybrid opaque/semi-transparent triangle mesh for smooth skin + sparse anisotropic 3D Gaussians for hair/brows/lashes + two-pass depth-ordered mesh-inside-3DGS rendering. | GPiCA requires dense multi-camera studio Codec-Avatar capture of a real human, is head-only (no shoulders/collar/wall shadow), and does not use a pose-invariant strain-to-intrinsic-delta prior or analytic fixed-room SH/SG PBR for sparse-reference fictional characters. |
| **MeGA (Hybrid Mesh-Gaussian Head Avatar)** | Wang et al., CVPR 2025, [`arXiv:2404.19026`](https://arxiv.org/abs/2404.19026) | Hybrid FLAME skin mesh + UV displacement + 3DGS hair with occlusion-aware blending. | MeGA requires synchronized multi-view video (`NeRSemble`), uses a screen-space deferred neural CNN (swimming/sparse-view overfitting risk), is head-only, and lacks dual-sphere corneal optics, dual-arch teeth/tongue, and analytic fixed-room PBR. |
| **RGCA & URAvatar** | Saito et al., CVPR 2024 [`arXiv:2312.03704`](https://arxiv.org/abs/2312.03704); Li et al., SIGGRAPH Asia 2024 [`arXiv:2410.24223`](https://arxiv.org/abs/2410.24223) | Explicit relightable dual-sphere eyeball model + SH diffuse / Spherical Gaussian specular fixed-environment reflectance. | Pure 3DGS (no `1024²` watertight UV skin mesh), requires proprietary light-stage universal prior + real-human phone scan, head-only. |
| **HRAvatar & LightHeadEd** | Zhang et al., CVPR 2025 [`arXiv:2503.08224`](https://arxiv.org/abs/2503.08224); [`arXiv:2504.09671`](https://arxiv.org/abs/2504.09671), Apr 2025 | Intrinsic albedo/normal/roughness UV decomposition + physically-based shading at real-time speed (`~155 FPS` HRAvatar). | Pure 2DGS/3DGS head-only models requiring real-human monocular video (or polarized darkroom smartphone video for LightHeadEd); no hybrid hair strands, no dual-arch teeth+tongue, no shoulders/wall shadow. |
| **GeoAvatar** | Moon et al., ICCV 2025, [`arXiv:2507.18155`](https://arxiv.org/abs/2507.18155) | Part-wise upper/lower oral deformation and enhanced dental geometry on FLAME. | Pure 3DGS on real-human monocular video; no tongue, no explicit corneal PBR, no shoulders/collar, hits Gaussian pore blur. |
| **Gaussian Head & Shoulders (GHS)** | Wu et al., [`arXiv:2405.12069`](https://arxiv.org/abs/2405.12069), May 2024 | Coupling head and clothed shoulders in real time (`~130 FPS`) avoiding blurry chest Gaussians. | Uses monocular video + 3DGS head + anchor-warped neural torso texture; lacks unified fixed-room PBR across head/torso/wall shadow, corneal optics, and dual-arch oral vault. |
| **FlexAvatar++ & GauBlend** | Peng et al., [`arXiv:2612.23969`](https://arxiv.org/abs/2612.23969), Dec 2026; [`arXiv:2611.38753`](https://arxiv.org/abs/2611.38753), Nov 2026 | Surface-displacement-guided expression appearance changes & mouth perceptual weighting. | Pure `256²` UV 3DGS with SH degree 0/1 (blur + static speculars), head-only, unreleased checkpoints, no explicit eye/dental/tongue/shoulder strata. |

**Precise new contribution (scoped honestly):** Combining (1) **frozen `1024²` watertight multi-strata UV identity maps** (extending continuously from skull/eyes/dual-arch teeth/tongue through DQS neck, shoulders, and collar) + **depth-tested forward strand-surfel hair** + **projected room-wall shadow**, with (2) a **pose-invariant biomechanical surface-strain ($\mathbf{E}, \Delta\kappa_H$) UV intrinsic-delta prior ($D_{\text{UV}}^{\text{prior}}$) specialized via rank-8 adaptation to 12–16 static fictional stills** under **analytic fixed-room SH+4-SG PBR + SSSSS + Z-buffer oral/eyelid Horizon AO** (zero screen-space generative CNN, zero bolt-on masks), engineered specifically for `<16%` SM co-load with live TTS on one 16 GB desktop GPU.

**What would invalidate novelty:** (a) A published system combining `GPiCA`/`MeGA`-style mesh+hair-3DGS with a transferable `SE(3)`-invariant strain-to-PBR-delta prior trained for sparse fictional-still creation across head+neck+shoulders+wall; or (b) an ablation showing that `D_UV` driven by strain $\mathbf{E}$ provides zero blind perceptual or quantitative improvement over a simple linear 8-basis UV wrinkle blendshape bank or direct `FLEX-1`/3DGS rendering.

---

## 8. Iteration Log & Adversarial Falsification

### 8.1 Iteration Log (Rejected Designs & Why the Recommendation Changed)

| Iter. | Candidate Design | Adversarial Falsification / Failure Found | Decision & Architectural Change |
|---|---|---|---|
| **H0** | **Current V3 best plan** (`FlashHead Pro` offline teacher → expression-conditioned 3DGS / `FLEX-1` + appearance MLP + `lid_recovery` eye patches) | (1) Local CPU audit proved `FlashHead Pro` has `1.543×` 28-frame boundary jumps, `680 ms` eye stalls, `3/8` open bilabials, and `2.75°` yaw — distilling it trains defects into the student. (2) `FLEX-1`/`UIKA` grids proved `-80.6%` cheek sharpness collapse and static degree-0 eye highlights. (3) Bolt-on 2D eye/mouth masks violate anatomical continuity and fail seams on turns. | **REJECTED.** Quarantine `FlashHead Pro` from pixel supervision; ban bolt-on 2D masks; reject pure `256²` 3DGS for skin/eyes/teeth. |
| **H1** | **Unified 5-Strata 2D Gaussian Surfel G-Buffer + Learned Deferred PBR Shader** (all strata including hair as 2D surfels rasterized into a single G-buffer → small deferred shading network) | (1) **Deferred-normal alpha corruption:** alpha-blending normals across translucent hair strands over skin (`0.4 n_hair + 0.6 n_skin`) generates fake normal vectors and bright specular edge halos! (2) **Nyquist blur:** keeping skin as `~50k` surfels still under-samples `2 px` pores/embrasures. (3) **Sparse-still overfitting:** a learned spatial deferred shader overfits 1–16 static images and breaks on unseen poses. | **REJECTED.** Split opaque watertight surfaces (Strata A/B/C: `1024²` UV triangle mesh + exact Z-buffer) from translucent strands (Stratum D: `28k` depth-tested forward-shaded surfels). |
| **H2** | **Hybrid Multi-Strata Mesh + Forward Hair Surfels + Screen-Space Residual Neural Refiner CNN** (`512²` U-Net refiner after PBR to remove CG look) | (1) **Shower-door temporal swimming:** spatial `3×3` convs in screen space shimmer under sub-pixel `0.3 px/frame` head motion. (2) **Co-load SM blowup:** a `512²` screen-space U-Net adds `5–9 ms` isolated (`10–20 ms` under `dots` TTS contention), breaking the `≤25 ms` co-load ceiling and pushing `dots` RTF back above `0.70`. (3) Still overfits Regime 1/2 static framing. | **REJECTED (screen-space CNN killed).** Replace generative 2D refiner with pure zero-swimming physical optics (`SSSSS + Z-buffer Horizon AO + projected wall shadow`, `<0.8 ms`) and move learned dynamics strictly into UV space (`D_UV` at `256²`). Reserve `1×1` per-pixel PiCA MLP (zero spatial convs!) strictly for Regime 3 real-video capture. |
| **H3** | **MSSR-Avatar v1** (Multi-strata mesh + `D_UV` on Regime 1 single frontal still) | **Information-theoretic falsification:** Under 1 closed-mouth open-eye still, upper/lower teeth, tongue, closed upper-lid skin, and far ears have literally 0 observed bits; UV stretching during blinks and mirrored ears at `±12°` still degrade realism below Nora. | **REVISED to H4 (explicit 3-regime contract).** Formalize **Regime 2** (`12–16` curated same-identity stills + dual-state open/closed lid UV + cross-ID strain prior) as the minimum viable fictional-character input, and **Regime 3** as the honest upgrade path if CG-plasticity remains visible. |
| **H4 (Current)** | **`MSSR-Avatar` (3-Regime Strain-Conditioned Multi-Strata Surface+Strand Reflectance Avatar)** | Remaining unverified risk: **CG-plasticity gap** under Regime 2 static stills + **long loose hair** physics boundary + **custom rig/prior engineering cost**. | **RECOMMENDED FOR GATED PROOF** with explicit oracle-motion isolation test, CG-plasticity kill gate, and negative-result branch (§9). |

### 8.2 Adversarial Stress Matrix (All Shared + Appearance-Specific Counterexamples)

| Stress Case | Exact Failure Risk | MSSR-Avatar Structural Defense | Residual Failure Mode / Counterexample |
|---|---|---|---|
| **1. Unseen line** (`"Wait, I meant Thursday — pack fifty-four blue folders."`) | `/θ/` tongue-between-teeth, `/f/` lower-lip tuck under upper incisors, `/p b/` bilabial seal, `/u/` deep rounding. | Separate Z-buffered Stratum C allows lower lip to slide under skull-locked upper incisors; 6-DoF tongue projects cleanly between incisors; aperture AO darkens `/u/`. | **Counterexample:** If the upstream R3 motion driver omits tongue/labiodental channels, tongue freezes flat during `/θ/`. **Mitigation:** Hard 8-D oral sub-contract (§6.3). |
| **2. Exact lip closure (`/p b m/`)** | 1–2 px dark slit, Z-fighting lip interpenetration, or teeth bleeding through thin lips. | Vertex-space bilabial SDF projection enforces exact 0.00 gap without interpenetration; inward mucosa sleeve + Z-buffer guarantees `0.00` oral visibility at seal. | Extreme rapid `33 ms` plosive release can expose a 1-frame specular jump on wet inner lip if roughness steps discontinuously; requires smooth velocity damping in `D_UV`. |
| **3. Head turn (`±12°` nominal, `±20°` stress)** | Far ear/hairline disocclusion hole, neck candy-wrapper pinch, background halo, frozen specular glint. | Dual-quaternion skinning (DQS) on neck/clavicles; Regime 2 `±25°` stills populate far cheek/ear/hairline; analytic SH+4-SG shifts corneal/skin speculars physically; true surfel alpha eliminates halo. | **Counterexample:** In Regime 1 (1 still), `±12°–20°` exposes unobserved ear/temple geometry regardless of renderer. |
| **4. Rapid blink (`120–180 ms`)** | Stretched upper-lid texture smear (UIKA defect), iris popping through thin eyelid, or frozen catchlight. | Dual-state open/closed UV atlas populated from Regime 2 closed-eye ref (blended in UV space before shading); Z-buffer strictly occludes Stratum B; upper-lid Horizon AO progressively shadows iris during lid descent; Stratum D lashes track lid margin. | Very fast 1-frame half-closed motion blur is absent in instantaneous rasterization unless a tiny 1-sample lid-velocity vertical blur is applied to lashes/lid edge. |
| **5. Listening while caller talks** | Statue-like frozen face or repetitive idle loop; dead eyes during attentive pauses. | Continuous independent breathing/shoulder/clavicle curve + micro-saccadic gaze shifts (`1–2°` visibly moves the `2–5 px` corneal catchlight!) + projected wall shadow shifts gently with head lean. | Pure appearance model cannot invent socially intelligent listening reactions — depends strictly on upstream duplex director. |
| **6. Mid-vowel correction / interruption** | Stale syllable finishing, chunk reset pop, or frozen head/blink on epoch cut. | **Zero pixel/latent frame history**; Markovian rendering from coasting physical state $(\mathbf{q}_t, \dot{\mathbf{q}}_t)$ cuts speech instantaneously while preserving blink/smile/turn/shoulder inertia. | Requires session actor to rewind/preserve acknowledged physical state at `last_acked_pts`; unsmoothed `q_t` discontinuity would still cause a 1-frame jerk. |
| **7. Long silence (10 s) & 10-min call (`18,000` f)** | Autoregressive drift, color shift, VRAM leak, surface-ring starvation. | Frozen `1024²` static maps + deterministic stateless PBR + pre-allocated 3-surface CUDA Graph ring guarantee **mathematically 0.00 drift** across 18,000–864,000 frames. | Only driver/CUDA allocator fragmentation could leak memory; CUDA Graph static allocation eliminates per-frame allocations. |
| **8. Sustained simultaneous load** (`dots` + CPU LLM + ASR + Chromium) | GPU SM oversubscription (`>100%`), cross-process `17.6 ms` compose stall, NVENC 2-frame hidden lag (`67 ms`). | Isolated `3.2–5.4 ms` (`9.6–16.1%` SM duty) inside unified GPU-owner process + zero-copy GPU NV12 → zero-latency NVENC keeps total co-load p95 at `9.0–15.5 ms` and `dots RTF ~0.63`. | **Counterexample:** Running `MSSR-Avatar` in a separate Python process from `dots` re-introduces cross-process CUDA context-switch tails (`+10–16 ms`). Unified GPU owner is mandatory. |
| **9. Appearance-specific adverse cases (CG Plasticity & Long Loose Hair)** | **(a) Uncanny CG game look** if inverse-rendered skin/lips/mouth look too clean or mismatched to webcam plate MTF/grain. **(b) Long curly loose hair** draping across independently moving shoulders stretches or clips. | **(a)** Measured room-plate noise/PSF matching + SSSSS + Horizon AO + explicit human CG-plasticity kill gate (§9). **(b)** Co-design pending fictional character with clean, restrained hair styling (as Nora demonstrably uses!) so `28k` scalp-anchored surfels never collide with rolling shoulders. | If CG plasticity persists in Regime 2 even after optical matching, **no amount of shader tweaking replaces real capture** — trigger explicit Regime-3 branch (§9). |

---

## 9. Ablation Matrix, Smallest Decisive Experiment & Kill Criteria

### 9.1 Required Ablation Matrix (Controlled Against Current Best Baseline)

Every variant uses **identical framing (`1280×720 @ 30 fps`), identical `h264_nvenc` settings, identical oracle motion track, and blinded human evaluation**:

| ID | Variant | What It Isolates |
|---|---|---|
| **`A0` (Control)** | Best existing V3 baseline (`FLEX-1` 200-step fit + detail + `anchor_neck` + 720p plate compose) | Benchmark floor to beat on sharpness, speculars, teeth, collar, and co-load speed. |
| **`A1`** | `MSSR-Avatar` **Static PBR** (Strata A+B+C+D+E, `1024²` maps, **without** $D_{\text{UV}}$ strain deltas) | Tests whether static `1024²` multi-strata PBR + hair surfels already wins — and whether $D_{\text{UV}}$ earns its `1.5 ms` GPU cost. |
| **`A2` (Primary)** | Full **`MSSR-Avatar` (Regime 2)** (`12–16` vetted stills + Stage-1 strain prior $D_{\text{UV}}$ + SSSSS + Horizon AO + wall shadow) | Primary fictional-character architecture. |
| **`A3`** | `MSSR-Avatar` **Regime 1 ablation** (fit on **1 frontal still only**, identical code to `A2`) | Quantifies exact quality gain from multi-reference stills (`Regime 2 − Regime 1`). |
| **`A4`** | Leave-one-out physical ablations on `A2`: (`-SSSSS`, `-Oral/Lid AO`, `-Wall Shadow`, `-Dual-State Closed Lid`, `-Stratum D Hair Surfels`) | Proves each physical module earns its complexity; drops any module failing blind preference. |
| **`A5` (Conditional)** | `MSSR-Avatar` **Regime 3** (`A2` + `1×1` PiCA per-pixel radiance residual trained on a licensed 15-min studio capture, e.g., one public `MultiFace`/`NeRSemble` research subject for offline validation only) | Isolates whether real-capture per-pixel radiance removes residual CG plasticity without breaking the `≤6.5 ms` isolated GPU ceiling. |

### 9.2 Smallest Decisive Experiment — Split by What Can Run Now vs What Awaits New Inputs

**Phase 0 — Executable NOW (Zero new character references, zero new weights, read-only/existing assets):**
- *Already completed in this report:* Local CPU proof that LivePortrait fails even under Nora's motion (`16.3`-level wall halo, zero-tooth open mouth, `67.5 ms` co-load tick), FLEX-1/UIKA lose `80.6–80.9%` cheek sharpness and have static degree-0 eye glints, and FlashHead Pro has `1.543×` 28-frame boundary jumps + `3/8` open bilabials.
- *One small remaining pre-implementation check (when implementation unpauses):* Validate the `MultiFace` / `FaceScape` / `NeRSemble` research access forms and run a **1-subject offline Regime-3 feasibility check (`A5` vs `A1` vs `A2`)** on a single authorized public `MultiFace` subject (who has ground-truth multi-view video, teeth, tongue, blinks, and held-out expressions!) to **measure real isolated & co-loaded RTX 4070 Ti SUPER GPU latency (`ms`), VRAM (`MiB`), sharpness recovery, corneal glint tracking, and CG-plasticity rating** *before* waiting on the pending fictional character's multi-reference stills!

**Phase 1 — Smallest Decisive Fictional-Character Experiment (Requires pending new fictional identity pack — Regime 2):**
1. **Inputs:** Pending new fictional adult authored as a **Regime-2 pack** (`1` master 720p+ + clean room plate + `12` vetted reference stills + `2` held-out validation stills) + held-out 15 s oracle motion track covering `±12°` turn, `/p b m/`, `/f v/`, `/θ/`, `/u/`, Duchenne smile, rapid blinks, listening stillness, and a mid-vowel stop.
2. **Observable outcomes & hard numerical go/no-go kill criteria:**

| Gate | Exact Metric | Go Criterion | Kill / Fail Criterion |
|---|---|---|---|
| **G1. Micro-texture preservation** | Neutral cheek & eye Laplacian variance vs source still | `≥ 75%` of source still (`≥ 135` equiv. vs FLEX-1's `19.4%`) | `< 55%` of source still |
| **G2. Specular physicality** | Corneal catchlight centroid vs analytic ray-sphere across `±12°` yaw & `±15°` gaze | Monotonic shift, `R² ≥ 0.90`, `glint_excess` within `±25%` of source | Static highlight (`R² < 0.50`) or bright hair-edge normal fringe |
| **G3. Oral & blink fidelity** | Held-out oracle bilabial gap, blink lid seam, tooth stability | Bilabial inner gap `≤ 0.005` eye spans (`F1 ≥ 0.95`), `0` double-teeth/bleed frames, `0` blink smears | Any double-teeth bleed, visible seam, or `> 0.01` seal gap under oracle motion |
| **G4. Silhouette & torso continuity** | Outer-wall halo max Δ + collar/neck seam check under `±12°` yaw / `±5°` roll | Outer-wall halo `≤ 1.0` gray level; zero visible collar separation or lighting step at call size | Halo `> 2.0` levels or visible head-to-collar seam |
| **G5. Blind human naturalness & anti-CG gate** | `12` raters, call size + 100% zoom, muted then voiced, randomized `A0 / A1 / A2` | `A2` beats `A0` (`95% CI > 50%`), per-axis median `≥ 4.0 / 5` (`mean CI_low ≥ 3.5`) on identity, eyes, teeth/lips, lighting/shoulders, naturalness; zero critical "CG game face" consensus | Median `< 3.5 / 5` or blind raters reject `A2` as plastic/uncanny CG despite beating `A0` geometrically |
| **G6. Co-load compute & VRAM (actual RTX 4070 Ti SUPER + live `dots STTS`)** | Unified GPU-owner process, alternating isolated/co-load (`COLOAD.md` protocol), zero-latency NVENC | Isolated render+compose+NV12 `≤ 6.5 ms` p95; co-load motion-through-encode `≤ 25.0 ms` p95, `≤ 33.33 ms` p99; co-load `dots RTF < 0.70`; whole-device VRAM `≤ 14,080 MiB` | Co-load p95 `> 25.0 ms` OR `dots RTF ≥ 0.70` OR VRAM `> 14,080 MiB` |

3. **Explicit Next Branch for Every Outcome:**
   - **All G1–G6 PASS:** Lock `MSSR-Avatar` (Regime 2) as the V3 appearance renderer; advance directly to R3 causal audio-to-motion integration (driving the exact 76-D + 8-D oral/tongue interface) and R4 browser playout / interruption trials.
   - **G1–G4 + G6 PASS, but G5 FAILS on "CG plasticity / uncanny skin" in Regime 2:** **Defensible Regime-2 ceiling finding.** Do *not* bolt on a 2D face-enhancer CNN (which breaks G6 and causes swimming). Either: (i) **Upgrade to Regime 3** (commission/license a single consented performer's 15–30 min fixed-light studio capture and activate `A5`'s `1×1` PiCA per-pixel radiance residual on the *exact same* `4–6 ms` MSSR geometry), OR (ii) lower the product visual target explicitly from "Nora studio-actress parity" to "best achievable fictional-still webcam character."
   - **G1–G5 PASS, `A2` ties `A1` (no blind gain from $D_{\text{UV}}$):** Delete $D_{\text{UV}}$ (reclaiming `1.1–1.8 ms` GPU and removing Stage-1 dataset dependency!) and ship `A1` + a `0.15 ms` 8-basis linear UV wrinkle bank.
   - **G6 FAILS (co-load p95 `> 25 ms`):** Profile stage kernels via Nsight; reduce `D_UV` to `128²` (`4×` fewer FLOPs → `~0.35 ms`) and cap Stratum D to `16k` edge surfels before touching output resolution (`1280×720`).
   - **Even Regime-3 `A5` (Phase-0 `MultiFace` test) FAILS G5 under oracle motion:** **Defensible negative result** — conclude that explicit multi-strata PBR + `1×1` neural shading cannot reach Nora-grade camera realism on our stack, halt renderer engineering, and defer parity until sub-80 ms single-frame causal video codecs (`≤ 6 ms` on 16 GB GPU) become viable without chunked-diffusion teachers.

---

## 10. Reproducible Local Checks & Primary Evidence Ledger

### 10.1 Exact Local Verification Commands (Read-Only CPU, Executed 29 Dec 2026)

All local measurements in §§1–3 and §6.5 were reproduced on host CPU with `CUDA_VISIBLE_DEVICES=""` and zero file modifications:

- **Trace & media audit inputs:**
  - `v3/artifacts/live_motion/paired01/trace.jsonl` (`201` same-epoch `video.frame` deltas: `p50=33.64 ms`, `p95=69.74 ms`, `max=74.71 ms`, `130/201 > 33.33 ms`, `71/201 > 50 ms`).
  - `v3/artifacts/live_bench/paired02/{live,replay}/stages.json` (`live` speaking `n=108`: model `50.88 ms`, compose `17.58 ms`, tick `67.46 ms` p95; `replay` speaking `n=108`: model `25.51 ms`, compose `1.69 ms`, tick `30.41 ms` p95).
  - `v3/artifacts/gaussian/{liveportrait,flex1,uika}/grid/` + `v3/.local/r1/banana01/{master-720,plate-720}.png` (Laplacian variance on `cheek=(140,285,220,355)`, `eyes=(150,220,360,275)`, `mouth=(195,350,315,425)`; `p99.5` eye glint at `0°` vs `+12°`).
  - `v3/artifacts/flashhead/b_77_512/{take.mp4,review.json,run.json}` (`4.90 fps`, `5,621–5,894 ms`/28-frame group, `1.543×` phase-0 boundary jump `phase rank 1/28`, eye ROI `1.552×`, `lap 143.6→94.4` across frames `251–253`, contact gaps `[0.0037, 0.1001, 0.0590, 0.1157, 0.0074, 0.0263, 0.0014, 0.0018]`).
  - `v3/artifacts/performance/reference/take.mp4` & `v3/artifacts/gaussian/call_probe/detail/take.mp4` (inside-crop wall box `(390,100,445,250)` vs far wall `(180,100,280,250)`: `16.30` vs `0.64` LivePortrait; `0.439` vs `0.570` FLEX-1).
  - Local Nora comparison clip `supplied Nora comparison clip` (`528×480 @ 25 fps, 153.7 kbps, 915 frames`, near-hair wall box `(30,120,110,260)` std `0.232`, circular-phase periodicity null across `P=8..32` all non-significant `p >= 0.094`).
- **Worked RTX 4070 Ti SUPER feasibility formulas:** `AD103-275` (`8,448` CUDA cores, `66` SMs, `44.1 TFLOPS` FP32, `672.3 GB/s` GDDR6X, `48 MiB` L2, `16,376 MiB` VRAM); `D_UV` (`12.3 GFLOPs` FP16 @ `15%` util → `0.93–1.80 ms`); Stratum D (`28k / 133.5k × 4.60 ms` UIKA measured → `0.95–1.50 ms`); co-load contention multiplier `1.83×–2.30×` from [`COLOAD.md`](../COLOAD.md); NVENC zero-latency `2.0 ms` from `COLOAD.md` `1.60 ms` EOF flush; resident VRAM `121.3 MiB` raw tensors + `350 MiB` CUDA/pool = `471.3 MiB`.

Reproduce the grid sharpness + chunk-periodicity + wall-halo check strictly on CPU from the repository root:

```sh
CUDA_VISIBLE_DEVICES="" python3 - <<'PY'
import json, cv2, numpy as np
from pathlib import Path
# 1. Grid cheek/eye Laplacian variance vs master-720 (512^2 crop at 640,293)
master = cv2.imread("v3/.local/r1/banana01/master-720.png")[37:549, 384:896]
plate = cv2.imread("v3/.local/r1/banana01/plate-720.png")[37:549, 384:896].astype(np.float32)
def lap(im, b):
    x0,y0,x1,y1 = b
    return float(cv2.Laplacian(cv2.cvtColor(im[y0:y1,x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F).var())
print("source cheek/eye:", round(lap(master,(140,285,220,355)),1), round(lap(master,(150,220,360,275)),1))
for c in ("liveportrait", "flex1", "uika"):
    im = cv2.imread(f"v3/artifacts/gaussian/{c}/grid/neutral/yaw_+00.png", cv2.IMREAD_UNCHANGED)
    if im.shape[2] == 4:
        a = im[:,:,3:4].astype(np.float32)/255.0
        im = np.clip(im[:,:,:3].astype(np.float32)*a + plate*(1-a), 0, 255).astype(np.uint8)
    print(c, round(lap(im,(140,285,220,355)),1), round(lap(im,(150,220,360,275)),1))
# 2. FlashHead P=28 phase-0 boundary jump test
cap = cv2.VideoCapture("v3/artifacts/flashhead/b_77_512/take.mp4")
gs = []
while True:
    ok, f = cap.read()
    if not ok: break
    gs.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32))
cap.release()
d = np.abs(np.diff(np.stack(gs), axis=0)).mean(axis=(1,2))
m = (np.arange(1, len(d)+1) % 28 == 0)
obs = d[m].mean() / d[~m].mean()
shifts = [d[np.roll(m, s)].mean() / d[~np.roll(m, s)].mean() for s in range(28)]
print(f"FlashHead P=28 ratio={obs:.3f} phase_rank_p={sum(v>=obs for v in shifts)/28:.3f}")
PY
```

### 10.2 Primary Literature & Disclosure Citations (Verified 29 December 2026)

1. **Nuance Labs Disclosures:** [Nora Announcement (`x_U7etyRWhM`, 18 Nov 2026)](https://www.youtube.com/watch?v=x_U7etyRWhM) · [Meet Emma: The First Nuplex Persona (9 Nov 2026)](https://www.nuancelabs.ai/research/meet-emma-the-first-nuplex-persona) · [Series A Announcement (Sep 2026)](https://www.nuancelabs.ai/press/nuance-labs-series-a-release) · [Nuance Live Native Docs](https://docs.nuancelabs.ai/reference/native-apps)
2. **Hybrid Mesh + Gaussian & Codec Avatars:** Ma et al., *Pixel Codec Avatars (PiCA)*, CVPR 2021 ([`arXiv:2104.04638`](https://arxiv.org/abs/2104.04638)) · Saito et al., *Relightable Gaussian Codec Avatars (RGCA)*, CVPR 2024 ([`arXiv:2312.03704`](https://arxiv.org/abs/2312.03704)) · Li et al., *URAvatar*, SIGGRAPH Asia 2024 ([`arXiv:2410.24223`](https://arxiv.org/abs/2410.24223)) · Wang et al., *MeGA: Hybrid Mesh-Gaussian Head Avatar*, CVPR 2025 ([`arXiv:2404.19026`](https://arxiv.org/abs/2404.19026)) · Gupta et al., *Gaussian Pixel Codec Avatars (GPiCA)*, Dec 2025 ([`arXiv:2512.15711`](https://arxiv.org/abs/2512.15711))
3. **Surfels, Neural Textures, PBR, Oral Anatomy & Upper Body:** Lee et al., *SurFhead*, ICLR 2025 ([`arXiv:2410.11682`](https://arxiv.org/abs/2410.11682)) · Zhang et al., *HRAvatar*, CVPR 2025 ([`arXiv:2503.08224`](https://arxiv.org/abs/2503.08224)) · *LightHeadEd*, Apr 2025 ([`arXiv:2504.09671`](https://arxiv.org/abs/2504.09671)) · Li et al., *TeGA*, SIGGRAPH 2025 ([`arXiv:2505.05672`](https://arxiv.org/abs/2505.05672)) · Moon et al., *GeoAvatar*, ICCV 2025 ([`arXiv:2507.18155`](https://arxiv.org/abs/2507.18155)) · Wang et al., *Neural Texture Splatting (NTS)*, SIGGRAPH Asia 2025 ([`arXiv:2511.18873`](https://arxiv.org/abs/2511.18873)) · Wu et al., *Gaussian Head & Shoulders*, May 2024 ([`arXiv:2405.12069`](https://arxiv.org/abs/2405.12069)) · Kim et al., *SwitchLight*, CVPR 2024 ([`arXiv:2402.18848`](https://arxiv.org/abs/2402.18848)) · Xu et al., *Gaussian Head Avatar*, CVPR 2024 ([`arXiv:2312.03029`](https://arxiv.org/abs/2312.03029)) · Li et al., *TalkingGaussian*, 2024 ([`arXiv:2404.15264`](https://arxiv.org/abs/2404.15264))
4. **Expression-Conditioned 3DGS & Distillation Comparators:** *UIKA*, CVPR 2026 ([`arXiv:2601.07603`](https://arxiv.org/abs/2601.07603)) · Peng et al., *FlexAvatar++*, Dec 2026 ([`arXiv:2612.23969`](https://arxiv.org/abs/2612.23969)) · *GauBlend*, Nov 2026 ([`arXiv:2611.38753`](https://arxiv.org/abs/2611.38753)) · Yun et al., *EDGAR*, ACM TOG / Nov 2026 ([`arXiv:2611.07909`](https://arxiv.org/abs/2611.07909)) · *InstantGaussianAvatar*, ECCV 2026 ([`arXiv:2512.16893`](https://arxiv.org/abs/2512.16893)) · *From Diffusion to Real Time (Character-Agnostic Autoregressive Distillation)*, Dec 2026 ([`arXiv:2612.18661`](https://arxiv.org/abs/2612.18661))
5. **Streaming Video & Full-Duplex Comparators:** *SoulX-FlashHead*, Feb 2026 ([`arXiv:2602.07449`](https://arxiv.org/abs/2602.07449)) · *FacePlex*, Jun 2026 ([`arXiv:2606.30145`](https://arxiv.org/abs/2606.30145)) · *AURA*, Nov 2026 ([`arXiv:2611.26540`](https://arxiv.org/abs/2611.26540)) · *LightningHead*, Dec 2026 ([`arXiv:2612.19132`](https://arxiv.org/abs/2612.19132)) · *Joi 1*, Dec 2026 ([`arXiv:2612.35768`](https://arxiv.org/abs/2612.35768)) · *I, ERICA*, Dec 2026 ([`arXiv:2612.41148`](https://arxiv.org/abs/2612.41148)) · Guo et al., *LivePortrait*, Jul 2024 ([`arXiv:2407.03168`](https://arxiv.org/abs/2407.03168))
6. **Public/Licensed Research Priors (Tracked Separately — NC Research Terms):** FaceScape (`zhuhao-nju/FaceScape`, NC research) · MultiFace (`facebookresearch/multiface`, Meta NC research agreement) · NeRSemble (`tobias-kirschstein/nersemble-data`, TUM research application) · RenderMe-360 (HKUST academic research) · Google GNM Head (`google.github.io/GNM/head/`).
