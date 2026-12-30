# Can one local character reach Nora's quality?

**[Unified V3.5 Decision & Kill-Gated Execution Plan](DECISION.md)** · [Nuplex Evidence](NUPLEX_EVIDENCE.md) · [Local 16 GB Feasibility](FEASIBILITY.md) · [Duplex Behavior (`SPIS-Duplex v2`)](DUPLEX.md) · [Appearance (`MSSR-Avatar`)](APPEARANCE.md) · [Skeptical Audit (`MS-UV3DGS-Dyadic`)](CONVERGENCE_AUDIT.md) · [Performance Data (`FP-TSL`)](PERFORMANCE_DATA.md)

All six full investigation reports have been reconciled with direct local verification checks and synthesized into [`DECISION.md`](DECISION.md). Projected GPU timings, visual ceilings, and unbuilt architecture claims remain explicitly marked as hypotheses until verified by Stage 1–3 experimental gates under [`TRIALS.md`](../TRIALS.md).

## Stage status

- **Baseline:** `f305cd8` (V3 live scaffold). The FlashHead Pro counterfactual pixel-teacher path ([`BRANCHED_PERFORMANCE.md`](../BRANCHED_PERFORMANCE.md)) is retired from training supervision.
- **Stage 1 (complete — verified 30 Dec 2026):** All zero-photo Phase-0 tracks (`1A–1D`) plus simultaneous 3-way GPU residency proof (`Path 4B GPU Qwen3-4B` + FP16 6-stage `dots` + 720p30 3DGS/NVENC = `11,551 MiB` NVML, `9.38 ms` p95, `100%` deadlines) completed; see [`DECISION.md` §5](DECISION.md#5-stage-1-measured-gate-decisions-verified-30-december-2026) and [`v3/STATUS.md`](../../../v3/STATUS.md).
- **Stage 2 (ready — waiting on new character reference pack):** Run `python3 -m v3.character_intake.bible_gate <pack_dir>` then execute the head-to-head Oracle-Motion bake-off between `MS-UV3DGS-Dyadic` and `MSSR-Avatar` (`Gates G1–G6`).
- **Stage 3 (gated on Stages 1 & 2):** Uncut 10-minute + 30-minute offline LiveKit + Chromium qualification (`TRIALS.md` `S01–S22`).

---

## Original Investigation Brief (Preserved for Provenance)

The following text records the original research brief that produced the six reports above.

### Evidence to read first

Read the V3 project guidance, [status](../../../v3/STATUS.md), [plan](../../../V3_ONE_AVATAR_PLAN.md), [trials](../TRIALS.md), [prior work](../RESEARCH.md), [controlled branches](../BRANCHED_PERFORMANCE.md) and the repository avatar-research-evidence skill. Challenge those choices. Separate the live timing baseline, the offline teacher and the proposed eventual learned renderer. Each can fail for a different reason.

Nuance Labs' [Nora announcement](https://www.youtube.com/watch?v=x_U7etyRWhM) credits original acting and names Nuplex. Check its [Emma discussion](https://www.nuancelabs.ai/research/meet-emma-the-first-nuplex-persona) and [full-duplex claims](https://www.nuancelabs.ai/press/nuance-labs-series-a-release). Verify everything afresh. Trace each claim to its actual persona, version and source. Search spelling variants including Tuplex. Keep undisclosed details unknown. Provide competing mechanistic explanations, evidence against each, and observations that could distinguish them. A prerecorded introduction cannot establish response latency.

Local evidence includes `v3/artifacts/live_bench/paired02/{live,replay}`, `v3/artifacts/live_motion/paired01/preview.mp4` (nominal mux hides stalls), `v3/artifacts/flashhead/b_77_512/take.mp4` and `v3/artifacts/lid_recovery/b_77_512_v2_p56/selective/corrected.mp4` (offline future access). The user's supplied Nora comparison clip is treated strictly as a local read-only comparison only. Never upload, train on, clone, reuse motion or condition a model on Nora. Never upload private inputs or copy media into Git.

### Shared constraints

One distinct fictional adult, English voice and camera-facing chest-up shot. 720p, 30 distinct frames/s, local Chromium, single RTX 4070 Ti SUPER, 14,080 MiB total operating target, Ryzen 7600X and about 30 GiB RAM. Include local preparation and training feasibility, concurrent speech, listening, language and interruption. Account for 48 kHz audio clock, at most 80 ms acoustic lookahead and 25 ms p95 motion through encode. Budget the entire call and test the ten-minute trial. A server GPU result, unlimited offline teacher, hidden latency, fixed dialogue or a still face with lip patches cannot establish feasibility. A reasoned infeasibility finding is useful.
