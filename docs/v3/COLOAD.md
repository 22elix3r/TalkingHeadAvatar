# V3 Initial Local 16 GB GPU Co-Load Benchmark

**Measured 28 December 2026** on `main` (`5fe276b`) · **Engineering characterization only — NOT a qualifying call pass**

This benchmark measures the current verified **LivePortrait + WholeShotCompositor (720p30, FFmpeg `h264_nvenc`)** and **dots native incremental TTS (`dots.tts-mf-2steps-stts`, BF16 eager, paired mode)** on the single local 16 GB GPU, comparing isolated runs against active overlapping co-load across two alternating passes. No weights were changed, no visual quality settings were lowered, and neither renderer nor TTS runtime was modified.

## Setup and provenance

| Item | Pinned local value |
| --- | --- |
| Hardware & driver | NVIDIA GeForce RTX 4070 Ti SUPER (16,376 MiB), driver `580.178.04`, Fedora Linux `x86_64` |
| Runtime | `v3/.local/r2/.venv/bin/python` (Python `3.14.4`, PyTorch `2.10.0+cu128`, FFmpeg `7.1.4`), `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` |
| Portrait pack & model | [`v3/character/manifest.json`](../../v3/character/manifest.json) (`banana01-gemini-v1`, still approved, rotation motion clip still awaiting human review), calibrated basis `basis-564706be04ec1405`, verified KwaiVGI/LivePortrait human weights (`82a4fa67...`), `torch.compile(mode="reduce-overhead")` FP16 + CUDA `WholeShotCompositor` |
| Video encoder | Exact `v3/bench/ceiling.py` flags: `h264_nvenc -preset p4 -tune ll -bf 0 -g 30 -rc vbr -b:v 5000k -maxrate 6500k -bufsize 2500k -pix_fmt yuv420p` (BT.709), streamed via `-flush_packets 1 -f flv pipe:1` to timestamp completed AVC NALU packets separately from `stdin` pipe enqueue |
| TTS model & voice prompt | Verified `dots-studio/dots.tts-mf-2steps-stts@9e7be681...` + pinned `dots.tts@4cf7d6b1...` (BF16 eager, `tts_interleave_pair`). Synthetic technical prompt `v3/.local/r2/probe_ref/dots_uncond_synthetic_ref.wav` (SHA-256 `68d6ccc0...`) with exact `COLD_WARM_TEXT` transcript (`prompt_provenance="synthetic_technical_probe_not_approved_character_voice"`). Not an approved character voice. |
| Execution isolation | Two separate Python worker processes (`portrait`, `tts`) plus the FFmpeg encoder subprocess, coordinated over `CLOCK_MONOTONIC` (`host-monotonic`) after per-worker load and warmup, while a CUDA-free coordinator samples NVML and `/proc` every 50 ms. |
| Trial order | Pass 1: `isolated_video → isolated_tts → coload`; Pass 2: `coload → isolated_tts → isolated_video` (1.5 s cooldown between conditions). Video runs paced at 30.0 fps (450 frames = 15.0 s from active speech/yaw segment `360..809`); TTS runs 4 warm turns per condition (3 complete-token incremental feeds + 1 paced UTF-8 delta feed, 120 ms inter-turn pause). |

## Reproducible commands

Run all commands from the repository root:

```sh
# 1. Lint & offline CPU tests (zero GPU, zero downloads)
ruff check v3/bench/coload.py v3/bench/coload_encoder.py v3/bench/coload_metrics.py v3/tests/coload
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m pytest -v v3/tests/coload

# 2. Controlled 2-pass alternating GPU co-load benchmark (serialized under v3/.gpu.lock)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 flock v3/.gpu.lock \
  v3/.local/r2/.venv/bin/python -m v3.bench.coload \
  --run-id gpu-coload-v1 \
  --out-dir v3/artifacts/coload/gpu_coload_v1 \
  --frames 450 \
  --coload-max-frames 1200 \
  --repeats 2 \
  --pacing paced \
  --tts-utterances 4 \
  --seed 42

# 3. Validate exported canonical R0 events.jsonl files
python3 -m v3.eval.replay validate v3/artifacts/coload/gpu_coload_v1/pass1_02_coload/video/events.jsonl
python3 -m v3.eval.replay validate v3/artifacts/coload/gpu_coload_v1/pass1_02_coload/tts/events.jsonl
```

All raw traces (`video_frames.jsonl`, `video/trace.jsonl`, `tts/trace.jsonl`, `tts_utterances.json`, `device_trace.jsonl`) and validated R0 `events.jsonl` files are preserved under ignored `v3/artifacts/coload/gpu_coload_v1/`. Across all 6 conditions, 100% of enqueued video frames completed at encoder output (`450/450` per video run, 0 dropped), all TTS timelines were contiguous at 48 kHz (`0` empty vocoder returns, `0` prefix stability violations), and all 8 exported `events.jsonl` files passed `v3.eval.replay validate` (`450` video events and `223` TTS events per condition).

## Measured results

### 1. Actual overlap proof (`coload` passes)

| Pass | Video window (ms) | Active TTS utterances (ms) | Active compute-step overlap (ms) | TTS utterances 100% covered by video | Video frames overlapping TTS | Non-overlapping tail frames (control) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pass 1 | 20,668.1 | 15,538.4 | 13,693.5 | 4 / 4 (100.0%) | 285 / 450 (63.3%) | 165 (`render_512` p50 `25.75 ms`, `34.53 fps`) |
| Pass 2 | 20,697.9 | 15,606.0 | 13,734.2 | 4 / 4 (100.0%) | 287 / 450 (63.8%) | 163 (`render_512` p50 `25.76 ms`, `34.61 fps`) |

Video started 500 ms before TTS turn 1 and ran until both TTS finished and 450 frames completed. Because GPU co-load cut video rate to ~17.9 fps while TTS ran, ~286 frames executed under active TTS overlap and the final ~164 frames executed immediately after TTS ended to finish the 450-frame target—providing an internal control where `render_512` snapped right back to its isolated `25.75 ms` p50 while draining the 6.3 s backlog.

### 2. Video (720p30): Pipe enqueue vs completed encoder output

Pooled across both passes (Pass 1 and Pass 2 agreed within ~1% on every metric; `5,394 kbps` encoded H.264 bitrate, `3` frames in flight at enqueue in every condition):

| Metric (30 Hz period = 33.33 ms) | Isolated Video (`n=900`) | Co-Load: TTS-Overlapping (`n=572`) | Co-Load: All Frames (`n=900`) | Overlapping Delta / Ratio |
| --- | ---: | ---: | ---: | ---: |
| Effective FPS at encoder output | **30.13 fps** | **17.94 fps** | 21.81 fps | −12.19 fps (0.60×) |
| `render_512` p50 / p95 (ms) | 25.51 / 26.03 | **46.61 / 59.93** | 41.32 / 59.81 | +21.10 / +33.90 ms (1.83× / 2.30×) |
| `compose_720p` p50 / p95 (ms) | 1.56 / 1.82 | **5.98 / 17.85** | 3.18 / 17.78 | +4.42 / +16.03 ms (3.83× / **9.82×**) |
| `pipe_write` p50 / p95 (ms) | 0.85 / 1.00 | 0.89 / 1.08 | 0.89 / 1.08 | +0.04 / +0.08 ms |
| **Pipe boundary:** `service_to_pipe` p50 / p95 / p99 (ms) | 28.53 / 29.09 / 29.45 | **56.83 / 69.24 / 73.92** | 47.63 / 69.00 / 70.46 | +28.30 / +40.15 ms (2.38× p95) |
| **Encoder boundary:** `encode_tail_after_pipe` p50 / p95 (ms) | **67.38 / 68.03** | **118.80 / 125.18** | 110.28 / 124.40 | +51.42 / +57.15 ms (1.84× p95) |
| **End-to-end:** `end_to_end_to_encode` p50 / p95 / p99 (ms) | **95.92 / 96.49 / 96.94** | **172.24 / 190.24 / 194.22** | 164.49 / 189.16 / 192.82 | +76.32 / +93.75 ms (1.97× p95) |
| `schedule_to_encode` p95 (ms) | 96.49 | **6,098.26** | 6,098+ | +6,001.8 ms (6.3 s backlog) |
| `encoder_output_gap` p50 / p95 / max (ms) | 33.34 / 33.95 / 36.63 | **57.09 / 69.36 / 79.28** | 47.68 / 69.04 / 79.28 | +23.75 / +35.41 / +42.65 ms |
| `output_cadence_drift` max (ms) | 1.11 – 3.79 | — | **6,308 – 6,340** | Falls behind ~6.3 s over 15.6 s TTS |
| Missed periods: `service_to_pipe > 33.33 ms` | **0 / 900 (0.0%)** | **524 / 572 (91.6%)** | 525 / 900 (58.3%) | 0% → 91.6% |
| Missed periods: `schedule_to_pipe > 33.33 ms` | **0 / 900 (0.0%)** | **568 / 572 (99.3%)** | 872 / 900 (96.9%) | Backlog never recovers during TTS |
| Missed periods: `encoder_output_gap > 35 / > 50 / > 100 ms` | 1 / 0 / 0 (of 898) | **520 / 360 / 0** (of 564) | 523 / 360 / 0 (of 898) | Severe cadence collapse, 0 >100 ms stalls |

**Key measurement finding (pipe enqueue vs encoder output):** Separating encoder stdout completion from `stdin` pipe enqueue revealed a **2-frame internal FFmpeg/`h264_nvenc` buffer** (`in_flight_at_enqueue = 3` right after write). Even in isolation, while `service_to_pipe` stayed inside one period (`29.09 ms` p95, `0/900` missed pipe deadlines, `30.13 fps` steady output with only `1.1–3.8 ms` cadence drift), `encode_tail_after_pipe` added **67.38 ms p50** (2 × 33.33 ms), placing true `end_to_end_to_encode` at **96.49 ms p95**. On EOF flush of the last frame (`frame 449`), `encode_tail_after_pipe` dropped to **1.60 ms**, confirming the ~65 ms excess is hidden encoder pipeline buffering rather than NVENC compute time (NVENC ASIC utilization was only **1–2%**).

### 3. TTS (`dots` native incremental BF16 paired): Onset, RTF, and PCM continuity

Pooled across both passes (complete-token incremental feed: 6 warm utterances per condition; paced UTF-8 delta feed: 2 warm utterances per condition):

| Metric | Isolated TTS | Co-Loaded TTS | Delta / Ratio |
| --- | ---: | ---: | ---: |
| Complete feed: `session_start_ms` (prompt prefill) p50 (ms) | 59.27 | **113.25** | +53.98 ms (1.91×) |
| Complete feed: `first_pcm_ms` p50 (ms) | 145.37 | **244.31** | +98.93 ms (1.68×) |
| Complete feed: `first_useful_speech_ms` p50 (ms) | 230.21 | **369.86** | +139.65 ms (1.61×) |
| Complete feed: `useful_160ms` from start p50 / max (ms) | 316.87 / 322.11 | **509.16 / 547.90** | +192.28 / +225.79 ms (1.61× / 1.70×) |
| Complete feed: `useful_160ms` from token 1 p50 (ms) | 255.69 | **393.69** | +138.00 ms (1.54×) |
| Complete feed: `rtf_total` p50 / max | 0.529 / 0.533 | **0.840 / 0.849** | +0.311 / +0.316 (1.59×) |
| Complete feed: `inter_chunk_gap` p50 / p95 / max (ms) | 74.9 / 87.31 / 89.07 | **121.4 / 139.22 / 144.72** | +46.5 / +51.91 / +55.66 ms (1.60×) |
| Paced UTF-8 (`$12.50 at 3:15 p.m., Dr. Reed`): `useful_160ms` (ms) | 458.2 – 460.2 | **641.5 – 651.7** | +183 – +192 ms |
| Paced UTF-8: `rtf_total` / max chunk gap (ms) | 0.617–0.623 / 204–209 | **0.927–0.928 / 248–252** | Near 1.0 real-time cliff |
| Simulated 48 kHz playout underruns @ **80 ms** lead (8 utts) | **0** (min reserve `42.8 ms`) | **7 underruns in 4/8 utts** (`90.4 ms` max stall) | Breaks at 80 ms lead |
| Simulated 48 kHz playout underruns @ **160 ms** lead (8 utts) | **0** (min reserve `179.1 ms`) | **0** (min reserve **`38.9 ms`** on paced UTF-8) | Survives with only 39 ms margin |
| Simulated 48 kHz playout underruns @ **320 ms** lead (8 utts) | **0** (min reserve `264.1 ms`) | **0** (min reserve `174.7 ms`) | Continuous |

### 4. Peak memory and GPU utilization

Sampled every 50 ms via `pynvml` + `/proc` (lower bound on true instantaneous peaks; cross-checked against PyTorch allocator maxima):

| Resource | Isolated Video | Isolated TTS | Co-Load (Pass 1 / Pass 2) | Budget / Note |
| --- | ---: | ---: | ---: | --- |
| Whole-device VRAM peak (NVML) | 3,273 – 3,287 MiB | 7,811 – 7,814 MiB | **9,453 / 9,494 MiB** | **4,587 MiB headroom** under 14,080 MiB ceiling |
| `portrait_worker` NVML / PyTorch max reserved | 1,374 / 1,090 MiB | — | **1,374 / 1,090 MiB** | `max_allocated = 724.4 MiB` |
| `ffmpeg_encoder` NVML | 238 MiB | — | **238 MiB** | Constant NVENC allocation |
| `tts_worker` NVML / PyTorch max reserved | — | 6,156 / 5,892 MiB | **6,156 / 5,892 MiB** | `max_allocated = 5,666.9 MiB` |
| Unattributed / desktop VRAM | 1,646 – 1,898 MiB | 1,646 – 1,696 MiB | **1,646 – 1,890 MiB** | Existing desktop session |
| GPU SM utilization p50 / max | **78–79% / 81%** | **79% / 86–89%** | **97–99% / 100%** | **Saturated at co-load** |
| GPU memory controller / NVENC util max | 21% / 1% | 38–40% / 0% | 38–40% / 2% | Not memory-BW or NVENC bound |
| GPU power p50 / max & temp max | 206 W / 208 W · 59 °C | 182 W / 204 W · 57 °C | 229 W / 235 W · 62 °C | No thermal throttling (`2,775 MHz` SM) |
| Host RAM peak (load → active steady-state) | 8,741 MiB | 16,627 MiB | **18,642 MiB** (`12,810 MiB` active) | `tts_worker` RSS spiked to **14.5 GiB** during load, settled to `4.9–5.1 GiB` active |
| Host swap (pre-existing → max) | 2,103 → 2,108 MiB (+5) | 2,103 → 2,122 MiB (+19) | **2,121 → 2,253 MiB (+132 in load, +1 active)** | Pre-existing host swap; +132 MiB occurred during TTS load, not active inference |

### 5. Engineering targets (`v3/eval/profile.toml` & `docs/v3/TRIALS.md`)

| Target | Observed at Co-Load | Status |
| --- | --- | --- |
| Device VRAM operating peak ≤ 14,080 MiB | 9,493.5 MiB (NVML 50 ms sampled) | **MET** (lower bound; excludes browser/ASR/LLM) |
| Render + compose + encode p95 ≤ 25.0 ms | 190.24 ms (`69.24 ms` pipe-only) | **MISSED** (isolated `render_512` alone is `26.03 ms`) |
| Render + compose + encode p99 ≤ 33.33 ms | 194.22 ms (`73.92 ms` pipe-only) | **MISSED** |
| Frame deadline hit rate ≥ 99% | 0.0% at encode (`0.7%` at pipe during overlap) | **MISSED** |
| TTS RTF < 0.70 | 0.840 p50 / 0.849 max (`0.928` paced UTF-8) | **MISSED** (isolated was `0.529`) |
| TTS 160 ms useful PCM ≤ 250 ms | 509.16 ms p50 / 547.90 ms max | **MISSED** (isolated was `316.87 ms`) |

## Explicit missing evidence and limitations

- **Visual motion & voice selection remain open:** The approved still was animated on the scripted R1 timeline, but the revised rotation clip still awaits human review, and TTS used a synthetic technical reference prompt (`dots_uncond_synthetic_ref.wav`) rather than an approved fictional character voice.
- **Partial stack only (2 GPU workloads):** This benchmark excludes CPU LLM (`Qwen3-4B`), streaming ASR (`Zipformer`), endpointing (`Smart Turn v3.2`), R3 live PCM-to-mouth motion retrieval, LiveKit SFU/Opus transport, and Chromium playback. Adding them will increase both CPU/RAM pressure and desktop/browser VRAM.
- **Process architecture:** Unmodified LivePortrait (`torch.compile` CUDA graphs) and dots (`torch.cuda.synchronize()` per session) ran as two separate Python GPU processes rather than a unified R4 single-GPU-owner stream scheduler. Separate CUDA contexts increase hardware context-switching latency and add ~400–600 MiB of duplicate CUDA context overhead.
- **No A/V synchronization or playback proof:** Video and TTS traces share `CLOCK_MONOTONIC` solely to measure overlap and contention. They do not share a live 48 kHz session actor, and simulated playout continuity excludes Opus framing, WebRTC jitter, and acoustic/optical output skew.
- **Small cohort & sampling bounds:** 2 passes (8 utterances per condition, 900 video frames per condition) cannot certify 1,000-turn p95 or 10,000-turn p99 acceptance cards. Periodic 50 ms NVML polling is a lower bound on true instantaneous VRAM peaks.

## Next bottleneck (priority order)

1. **Primary bottleneck — GPU SM compute saturation (`79% + 79% = 158%` SM demand):** VRAM (`9.5 / 14.1 GiB`), memory bandwidth (`38–40%`), and NVENC silicon (`1–2%`) all have substantial headroom. The pipeline fails 30 fps at co-load because `LivePortraitRenderer` alone consumes **25.5 ms/frame (~79% GPU SM)** in isolation, leaving zero room to share the GPU with `dots` (**~79–89% SM** during synthesis). Profile `warping_module` (3D convs) and `spade_generator` first to bring isolated 512² render well below **10–12 ms** without reducing output resolution or visual quality (e.g., TensorRT / static-shape FP16 engine + removing per-frame `.cpu().numpy()` compositor sync stalls).
2. **Secondary bottleneck — Cross-process CUDA context switching & compositor CPU readback:** Under two-process co-load, `compose_720p` p95 jumped **9.82×** (`1.82 ms → 17.85 ms`) because its GPU-to-CPU readback blocks behind the competing process's CUDA context slice. Moving to a unified R4 GPU owner with explicit CUDA streams/priorities and direct GPU NV12 → NVENC surface handoff eliminates both context-switch stalls and the RGB24 CPU pipe copy.
3. **Third bottleneck — Hidden 2-frame FFmpeg/`h264_nvenc` buffering (`+65 ms`):** Even at 30 fps isolated, the current FFmpeg `h264_nvenc` pipeline buffers 2 frames internally (`encode_tail_after_pipe` = `67.4 ms` vs `1.6 ms` on EOF flush). Qualify zero-delay NVENC submission (`-zerolatency 1` / native NVENC SDK) in R4 so encode completion stays inside one frame period.
4. **Fourth bottleneck — `dots` prompt prefill and compute cost:** Paired `session_start_ms` doubled from `59.3 ms → 113.3 ms` under co-load and `useful_160ms` reached `509–548 ms`. Snapshot/cache the fixed character's post-prompt KV state once at startup to remove per-turn prefill overhead, and re-measure `dots --optimize` (compiled/static cache, previously `0.401` isolated RTF vs `0.530` eager) once LivePortrait SM load is reduced and `tts_worker` load-time CPU RSS (`14.5 GiB` spike) is audited.
