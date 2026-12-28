---
name: avatar-realtime-benchmark
description: Design, run or review TalkingHeadAvatar latency, quality, co-load and perceptual benchmarks with explicit measurement boundaries, provenance and acceptance gates (V3 default; legacy V2 scoped).
---

# Avatar real-time benchmarking

Default to V3. Use [TRIALS.md](../../../docs/v3/TRIALS.md), [profile.toml](../../../v3/eval/profile.toml), [V3_ONE_AVATAR_PLAN.md](../../../V3_ONE_AVATAR_PLAN.md), [v3/STATUS.md](../../../v3/STATUS.md) and existing characterization reports ([COLOAD.md](../../../docs/v3/COLOAD.md), [PERFORMANCE.md](../../../docs/v3/PERFORMANCE.md), [VOICE_AUDITION.md](../../../docs/v3/VOICE_AUDITION.md), [VOICED_PILOT.md](../../../docs/v3/VOICED_PILOT.md)).

Benchmark against the V3 target: **one local full-duplex call** on the RTX 4070 Ti SUPER (16,376 MiB observed, 14,080 MiB proposed full-desktop ceiling), 6-core CPU and local Chromium browser with the internet disconnected. Do not require V2 multi-session admission sweeps on V3, and never claim hosted concurrency from a single local demo.

Define the tested claim and boundary before measuring:

- Separate isolated microbenchmarks, pipe-write render time, completed encoder output (e.g., `v3.bench.coload` distinguishes pipe enqueue from AVC NALU stdout), offline mux/landmark checks and end-to-end user presentation (`max(first_meaningful_audio, first_aligned_speaking_frame) - intended_end` on calibrated client clocks with external camera/mic or photodiode/audio capture).
- Always tag `trace_kind` (`synthetic` vs `measured`) and `evidence_class`. Never claim a visual, voice, articulation or playback pass from synthetic fixtures, landmark ranges alone, unapproved technical probe voices or privileged offline reference takes (`v3.motion.directed`, `v3.motion.pilot`, `v3.motion.performance`). Keep held-out lines (`v3/eval/held_out_lines.json`) disjoint from prompts and motion indexes; never leak future text/audio or reference clips into live qualification.
- Use implemented V3 runners only—do not invent unbuilt CLIs or gates: `v3.eval.replay`, `v3.eval.probe_trace`, `v3.bench.device`, `v3.bench.ceiling`, `v3.bench.performance_review`, `v3.speech.probe` (withhold continuation at 3/4/6/10 tokens for 500/1,500 ms, cold/warm, cancel), `v3.speech.audition` (blind WAVs + private `condition_key.json`) and `v3.bench.coload` (alternating isolated vs co-load passes). Serialize real GPU runs with `flock v3/.gpu.lock`, keep `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` and validate exported `events.jsonl` via `python3 -m v3.eval.replay validate`.

Enforce [TRIALS.md](../../../docs/v3/TRIALS.md#acceptance-card) statistical and human-evaluation discipline:

- Proposed targets remain open until measured end-to-end: warm response p50 ≤650 ms, p95 <1,000 ms, p99 ≤1,500 ms (same-trace milestones +250/+400/+650/+730/+950 ms); vocal stop p95 ≤200 ms, p99 ≤350 ms; presentation A/V skew p95 ≤40 ms, p99 ≤80 ms; 720p30 ≥99% deadlines; co-load render+compose+convert+encode p95 ≤25 ms, p99 ≤33.33 ms; TTS RTF <0.7 and 160 ms useful PCM p95 ≤250 ms; held-out closure F1 ≥0.90 (≥100 bilabials + ≥100 controls); listening/overlap ablations (matched-pair ≥90%, ≤2% premature commit, ≤2% false cancel); 30 min co-load with 40/80/160/320 ms starvation injection; 2 h rehearsal and 8 h reliability soak.
- Never sum stage p95 values to claim joint p95, or extrapolate isolated FPS to co-loaded capacity. Report cold/warm, trial order, clock uncertainty (unresolved if it spans a threshold) and both success-only distributions and all-attempt violation rates (counting timeouts, premature starts and missed overlaps). Require ≥1,000 eligible turns for p95 and ≥10,000 for p99; for small cohorts report p50, range and individual failures while keeping percentile claims pending.
- Human trials must be blind and randomized without leaked condition or provider metadata (`blind/` only during rating): ≥12 independent raters, ≥5 judgments/item, ≥30 scenes, separate audio-only, muted-video, combined and live passes, per-axis median ≥4/5 and 95% lower bound ≥3.5/5, bootstrapping over callers/clips/raters (never frames). Never soften targets after seeing results.

Freeze full run provenance (git digest, pack/model hashes, flags, hardware/driver, contention, seed, order) and keep private recordings/keys under ignored paths (`v3/artifacts/`, `v3/.local/`). Do not install global packages, change host drivers or run large downloads just to make a baseline appear runnable. Finish with the measured gate decision, provenance paths and unresolved blockers.

## Legacy V2 scope

Only when explicitly benchmarking V2, follow [VALIDATION_PROTOCOL.md](../../../docs/v2/VALIDATION_PROTOCOL.md), [Q0](../../../docs/v2/MODEL_QUALITY_BENCHMARKS.md#6-staged-quality-qualification-q0) (with Qwen3-TTS reference-vs-streaming parity), [IMPLEMENTATION_BACKLOG.md](../../../docs/v2/IMPLEMENTATION_BACKLOG.md) (1/2/4/8/16 sweep, open-loop offered load, forced TURN) and the offline diagnostic [audit_probe.py](../../../docs/v2/benchmarks/audit_probe.py).
