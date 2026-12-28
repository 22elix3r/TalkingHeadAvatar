---
name: avatar-gpu-media
description: Profile and improve TalkingHeadAvatar CUDA scheduling, 16 GB residency, tensor/surface ownership and render-to-encoder transfers without sacrificing tail latency (V3 default; legacy V2 scoped).
---

# Avatar GPU and media analysis

Default to V3. Read [the live system](../../../V3_ONE_AVATAR_PLAN.md#3-the-live-system) (§1.2, §3, §3.4 and [Nora revision](../../../V3_ONE_AVATAR_PLAN.md#revision-after-the-nora-comparison)), [COLOAD.md](../../../docs/v3/COLOAD.md), [v3/STATUS.md](../../../v3/STATUS.md), [profile.toml](../../../v3/eval/profile.toml), [v3/portrait/README.md](../../../v3/portrait/README.md) and [v3/speech/README.md](../../../v3/speech/README.md).

Optimize for **one local RTX 4070 Ti SUPER (16,376 MiB observed)** with a **14,080 MiB proposed full-desktop operating ceiling** (2,296 MiB reserve; budgets: desktop/browser 2,000, resident TTS 6,400, portrait/compositor 3,000, audio-to-motion 512, conversion/encode/surfaces 768, transient/shared 1,400 MiB) and 6 physical CPU cores with no swap on the critical path.

Compare against the [previous LivePortrait workload](../../../docs/v3/COLOAD.md). Re-measure for every new renderer. For the [Gaussian comparison](../../../docs/v3/GAUSSIAN_DECISION.md), separate reconstruction peak from steady cached animation. Check RGB and alpha parity before timing, and verify that the reconstruction encoder is absent from the per-frame path.

1. **GPU utilization.** The previous two-worker run reached 97–99% median GPU utilization and about 17.9 fps during speech. Inspect kernels, synchronization and launch gaps before attributing cost. Isolated utilization percentages cannot be added to infer simultaneous demand.
2. **Scheduling and readback.** The previous `compose_720p` p95 rose from 1.82 to 17.85 ms under shared load. Isolate context switching and blocked readback before assigning cause. Test a single GPU owner with explicit streams and events, linear-light composition and a GPU NV12 surface handoff to NVENC.
3. **Hidden FFmpeg/`h264_nvenc` buffering:** Current pipe encoding buffers ~2 frames internally (`encode_tail_after_pipe` ~67 ms vs ~1.6 ms on EOF flush). Always separate pipe enqueue from completed AVC NALU output and qualify zero-delay NVENC submission in R4.
4. **TTS prefill and memory spikes:** `dots` paired prompt prefill doubled under co-load (~59 → 113 ms), long utterances pushed NVML TTS VRAM to 7,436 MiB (>6,400 MiB target) and load-time host RSS spiked to 14.5 GiB. Cache fixed-character post-prompt KV state, keep decode steps bounded and trace host/device allocator peaks before adopting `--optimize` compile modes.

Enforce explicit ownership, measurement and safety contracts:

- Map every owner and lifetime: cached canonical source features (`F`, `M` computed once), resident TTS weights/KV cache, per-turn mutable state, rotating surface ring (≥3 surfaces; never recycle until render, color conversion and encode consumers signal CUDA events), converter and encoder. Identify host/device copies and sync stalls from profiler traces rather than API names.
- Measure completed operation time, device service, queue wait, SM/NVENC utilization, whole-device NVML peaks (noting periodic polling is a lower bound), PyTorch allocator reserved/allocated maxima, desktop VRAM and host RSS/swap under **alternating isolated and simultaneous co-load** (`flock v3/.gpu.lock`, `v3.bench.coload`). Do not infer fit from parameter counts or treat CUDA stream priority as hard preemption; keep audio prioritized when the reserve is low.
- Compilation, CUDA graphs or TensorRT engines require verified static shapes, addresses, local GPU/driver compatibility, pre-call warmup (including partial tail blocks) and quality noninferiority checks against raw/encoded references. Keep the GPU resident across turns and track replacements.
- For R4 pre-encoded LiveKit publishing, test stock SDK first (do not inherit private V2 patches on faith), serialize encoded capture, deliver complete access units with `-bf 0` and IDR + SPS/PPS on attach/request, honor keyframe/rate feedback and qualify one 48 kHz A/V clock. Count small encoded-payload copies separately from raw-frame readback; never claim zero-copy without profiler evidence and lifetime/cancellation tests. If interop is slower or unstable, keep the explicit-copy reference and document the result.

Report performance, memory and visual quality parity at co-loaded operation, not only isolated FPS.

## Legacy V2 scope

Only when explicitly profiling V2, also read [V1_AUDIT.md](../../../docs/v2/V1_AUDIT.md), main-plan sections 11–14 of [V2_RESEARCH_AND_BUILD_PLAN.md](../../../V2_RESEARCH_AND_BUILD_PLAN.md), [E2E_IMPLEMENTATION_SPEC.md](../../../docs/v2/E2E_IMPLEMENTATION_SPEC.md) and [VALIDATION_PROTOCOL.md](../../../docs/v2/VALIDATION_PROTOCOL.md) (including datacenter GPU NVENC checks and shared-GPU LLM prefill admission).
