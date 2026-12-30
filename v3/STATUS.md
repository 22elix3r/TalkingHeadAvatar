# V3 implementation review • 30 December 2026

**Next milestone — Stage 2 visual ceiling bake-off (`MS-UV3DGS-Dyadic` vs. `MSSR-Avatar`) on the incoming fictional adult Character Bible.** Stage 1 zero-photo Phase-0 falsification gates (`1A–1D`) are complete and verified on the RTX 4070 Ti SUPER (`16,376 MiB`) and Ryzen 5 7600X (`6c/12t`). Browser host playback, external optical/acoustic A/V skew, new character visuals, and blind human rating remain open for Stages 2–3. See [DECISION.md](../docs/v3/convergence/DECISION.md) and [TRIALS.md](../docs/v3/TRIALS.md).

## Stage 1 zero-photo falsification sprint • 30 December 2026

All four disjoint tracks (`1A` GPU media/TTS, `1B` LLM & duplex floor gating, `1C` dyadic data & causal articulation, `1D` character intake & Oracle-Motion harness) executed offline/read-only-safe with serialized `flock v3/.gpu.lock` GPU runs, zero `.mp4` downloads, zero Nora reuse, sealed `DualTalk` `test.zip`/`ood.zip`, and `19 GiB` `/` / `20 GiB` `/mnt/data` free disk preserved.

| Gate / Track | Result | Key Measured Evidence (RTX 4070 Ti SUPER / Ryzen 7600X) | Open Caveats / Branch |
|---|---|---|---|
| **1A: `Gate E2` (60 s + 4 intr., `1280×720@30`)** | **GO (9/9)** | Single-owner cached UIKA 3DGS (`133,541` GS) + zero-sync GPU BT.709 NV12 ring + zero-delay PyAV `h264_nvenc` (`in_flight=0`) + FP16 6-stage `SplitBigVGAN` `dots --optimize` + bit-identical `PromptKVSnapshot` (`max_abs=0.0`, `56.5 → 1.26 ms`) + `gc.freeze()`: `end_to_end_to_encode` **`7.22 / 9.47 / 10.26 / 11.09 ms`** (p50/p95/p99/max vs `≤25/33.33 ms`), **`100.0%`** (`1,800/1,800`) deadlines, **`0`** underruns @ 160 ms lead, cancel-to-stop `0.36–0.41 ms`, `0 / 4,375` TTS quanta > 8 ms (nsys max graph `6.16 ms` vs baseline `30.73 ms`), fresh `useful_160ms` `209.6 / 210.3 ms` (p50/p95, `n=5`), RTF `0.313`, NVML peak **`8,566 MiB`**, `0` swap. | V2 C++ `tha_qwen_worker-graphs-async` blocked by missing `v2/var/models/qwen3-tts-1.7b-base-f16.gguf`; small onset cohort (`n=5` fresh / `n=21` active); `AudioWorklet` drift servo unit-tested over 18,000 ticks (`±200 ppm`) pending live Chromium soak. |
| **1A+1B: Joint 3-Way Single-GPU Co-Load** | **GO (7/7)** | Simultaneous single-process residency of **Path 4B GPU `Qwen3-4B Q4_K_M`** (`n_ctx=2048`) + **FP16 6-stage `dots --optimize`** + **720p30 UIKA 3DGS + NV12 + NVENC** across 3 live LLM→TTS turns (`540` frames): NVML whole-desktop peak **`11,550.9 MiB`** (`2,529 MiB` below `14,080 MiB` cap), `0 MiB` swap, **`100.0%`** (`540/540`) deadlines, `end_to_end_to_encode` **`7.53 / 9.38 / 10.51 / 13.89 ms`**, `0` underruns, `0 / 631` TTS quanta > 8 ms, LLM prefill `2.8–3.0 ms`, `commit → 6 tok` `49.0–55.4 ms`, full-sentence serial `LLM-commit → useful_160ms` `313.3–348.1 ms`, peak GPU util `54%`. | Producer-only (`n=3` turns, no browser Chromium decode or live mic yet); validates residency and cooperative micro-quanta budget directly on silicon. |
| **1B: `Gate E3` (`Path 4A` CPU vs `Path 4B` GPU)** | **Path 4B = GO; Path 4A = NO-GO** | Python CUDA `llama_cpp 0.3.21` (`sm_89`; avoiding Fedora ROCm `/usr/bin/llama-server`): **Path 4A CPU** (`Qwen3-4B Q4_K_M`, 3 cores + bg load) hit `14.77 tok/s` → `569.5 ms` bare / `415.1 ms` spec (`>300 ms` NO-GO). **Path 4B GPU** hit `48.1 ms` iso / `53.2 ms` co-load (`138.3 tok/s`), `4/4 (100%)` core repair/memory (`S04/09/12/13`), `11/12` `S02–S13`, `2,974–3,100 MiB` NVML delta, `0` swap, concurrent 30 Hz CUDA proxy `5.83 ms` p95 (`0` > 25 ms). | Adopt **Path 4B** (`Qwen3-4B-Instruct-2507-Q4_K_M` GPU) and retire Path 4A CPU LLM. |
| **1B: `DUPLEX E2` (`ECHO` 50-pair) & `E3` (Mid-Smile)** | **GO / GO** | **`E2` (140 trials, real `smart-turn-v3.2-cpu.onnx` + real `Qwen3-4B` Stage 2, after RA-REG laughter burst-gate fix):** `Smart Turn` alone `0/50` (`0%` PASR); `+VAP-GRU (<0.04 ms)` `34/50` (`68%`); `+Two-Stage Floor Gate` **`50/50 (100.0% PASR)`**, `0.0%` premature commit, `0.0%` false cancel, `100.0%` takeover recall, **`0` trial failures**, `57.88 ms` p95 CPU (`5.99 ms` Stage-2 on GPU). **`E3`:** split `spread_phonetic`/`spread_affect` + `seal`-over-`jaw` held `spread_eff = 0.352` at `+100 ms` (`8.7×` legacy `0.040`, `386 ms` 90% decay), `0` leaked phonemes, `max |Δjaw| = 0.119`, full `0.35 → 1.0` blink, `±14°` roll unlocked in `profile.toml`/`contracts.py`/`live_motion` (legacy `banana01` `manifest.json` preserved). | `E2` uses prosodically synthesized 16 kHz waveforms and calibrated `VAP-GRU` weights; real human live audio qualification remains Stage 3. |
| **1C: `P0.1` (`Seamless` S3) / `P0.2` (Articulation) / `P0.3` (Dyadic CFM)** | **`P0.1` CONDITIONAL_NO_GO; `P0.2` GO; `P0.3` GO (obj.)** | **`P0.1`:** 1-file v4 probe confirmed **`FAUValue` = `(T, 24)` (NOT 46)**, `is_occluded` empty, `V00`-only imitator movement, `17/100` placeholder-zero v4 tracks needing `movement/` fallback; `37/100` (`37.0%`, `2.225` dyadic h, `92.3 MiB`) passed strict QA (`<60%` Hard Go; gaze std `2.46°`, `25` BFI-2 speakers). **`P0.2`:** HTTP-Range `DualTalk train.zip` (`200` clips, `83 min`, `101.7 MiB`, `test+ood` sealed) + `15.1 min` voice-locked `dots` audio: Ablation (5) (`80 ms` PCM + phonemes + 10× contact) hit **`F1 = 1.000`** (`80 ms` PCM-only floor **`0.8866` / `0.920` ±40 ms** vs heuristic `0.344`), `0%` false seal, **`0/8`** Voice B open exact & ±40 ms, `+22.2/+40.0 ms` lead, **`0.0` exact pre-80ms counterfactual diff**, `0.91 ms` CPU / `0.57 ms` GPU. **`P0.3`:** BFI-2 4-step CFM (`0 ms` future, `0.0` counterfactual diff, `4.29 ms` GPU/s) cleared 9/9 objective gates (`9/12 = 75%` aligned > `+1.5 s` shifted, yaw `10.07°`, roll `16.36°`, asym `0.027`, lip bleed `0.000`, `S09` `228°/s²`, `0` stale syllables) while L1 collapsed (`1.33°` yaw, frozen silence). | **`P0.1` branch:** Hybrid corpus (`DualTalk` train HTTP-Range 50 h backbone + QA-passing `Seamless` pairs as high-precision gaze/shoulder/BFI-2 anchors; `280 MiB` total cache). Live streaming TTS phoneme timing jitter sits between `P0.2` `0.887` PCM-only floor and `1.000` clean-phoneme ceiling. `P0.3` blind human rating (`p03_blind_review/`) remains open. |
| **1D: `P1.1` Intake Gate & `C0/C1/C2` Harness** | **GO (self-verified)** | Pure-CPU MediaPipe `0.10.33` `v3.character_intake.bible_gate` + 76-D causal control contract + 15 s (`450`-frame) deterministic `oracle_15s_30hz.jsonl` + `G1–G4` evaluator + zero-leak blind pack builder. Self-check on `banana01` correctly flagged **Regime 0** and the **`−8.7 RGB` (`wall_mae=8.21`) plate exposure mismatch**; `G1–G4` reproduced `FLEX-1` `-83.9%` / `UIKA` `-71.9%` cheek collapse and static SH0 glints (`G1/G2/G3 FAIL`). | Ready to run immediately on incoming fictional Character Bible stills (`12–24` views/expressions + matched room plate). |

Local artifacts: `v3/artifacts/stage1a/{gate_e2_report,joint_3way_coload,dots_kv_and_quanta_verification,vocoder_dtype_ablation}.json`, `v3/artifacts/stage1a/nsys/nsys_before_after_summary.json`, `v3/artifacts/stage1b/{duplex_e3,duplex_e2_echo,gate_e3_path4a_cpu,gate_e3_path4b_gpu}.json`, `v3/artifacts/stage1c/{p01_schema_probe,p01_seamless_qa_report,p02_articulation_report,p03_dyadic_cfm_report}.json`, and `v3/artifacts/stage1d/{bible_banana01,oracle_15s,visual_gates_selfcheck}/`. Full offline suite: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 flock v3/.gpu.lock python3 -m pytest --import-mode=importlib v3/tests -ra` (`570 passed`) and `ruff check v3 --exclude .local` (`All checks passed!`).

---

## Matched speech replay • producer only (historical baseline `54ea5cf`)

One local paired run at 54ea5cf plus the partial live_bench instrumentation. The CLI, consumer simulation and benchmark tests remain unfinished. Under the GPU lock, system Python, offline, default renderer and default technical speech worker with no workaround. Same setup and scenario as paired01. Wrapped real motion and rendering with InstrumentedMotion and InstrumentedRenderer. Ran fresh speech with InstrumentedVoice then MatchedPcmReplayVoice in a second Session after unloading speech. Concatenated valid PCM bytes matched exactly per speech turn (128000 and 276480 bytes). Different startup silence, motion histories and run order can affect the comparison. Immediate acknowledgments, no browser. Throughput uses first to last valid speech packet. Stage p95 values in ms use the same valid packet indices and are not additive.

| Turn | Condition | fps | Motion | Model | Compose | JPEG | Tick |
|---|---|---:|---:|---:|---:|---:|---:|
| Interrupted | Live | 17.75 | 1.06 | 51.06 | 17.61 | 1.76 | 67.60 |
| Interrupted | Replay | 29.99 | 1.36 | 25.43 | 1.56 | 1.73 | 30.42 |
| Replacement | Live | 22.76 | 1.07 | 50.57 | 17.58 | 1.80 | 67.57 |
| Replacement | Replay | 30.01 | 0.99 | 25.50 | 1.73 | 1.74 | 30.17 |

Local evidence in `v3/artifacts/live_bench/paired02/{live,replay}`. R0 validation passed 422 live and 404 replay events. Desktop memory sampled every 100 ms peaked at 8220 MiB live and 2071 MiB replay. The 25 ms goal is missed even on replay. InstrumentedVoice iterator wait intervals do not establish kernel execution. Profile GPU scheduling and synchronization before assigning the compose tail to a kernel. Next compare an optimized renderer alone and with speech under a fixed playback deadline.

Browser follow-up at 54ea5cf rejected late PTS 0 after presenting 1600 in the Node reproduction below. 64 browser/session CPU tests passed, including 10 Node cases. Browser host playback and partial decode failures at high output latency remain open.

## First combined live producer test • below target

System Python on RTX 4070 Ti SUPER, driver 580.178.04, offline under the GPU lock. Base d421221 plus live_motion. Explicit cuda:0, default compile, preserved R2 venv Python path via in-memory override, technical dots voice, seed 42. Used actual Session, Voice, Motion and Renderer with immediate local consumer acknowledgments. One run. Start 31.60 s. Pulled 30 listening ticks, interrupted after 40 speech packets, listened 18 ticks, spoke again until EOF plus 20 ticks. All 205 JPEG packets distinct with contiguous epoch-local PTS. The first valid speech packets arrived at 367 and 338 ms after speak. This includes no browser or audible onset measurement.

Listening ran at 30.12 and 30.04 fps. Speech-only delivery rates from first through last valid packet were 17.10 and 22.28 fps. All-tick p95 motion 1.17 ms, render including JPEG 68.47 ms, measured tick service 69.52 ms against 25 ms. Peak whole-device memory sampled at 100 ms was 8241 MiB. Cancellation purged 30720 queued speech samples, discarded a stale frame and dropped a stale chunk. Zero producer PCM underruns does not establish continuous speaker output. Rendering during speech is the priority for profiling. The actuator uses causal acoustic heuristics and autonomous gaze. Sampled frames show modest articulation and limited upper-face variation.

Local evidence under `v3/artifacts/live_motion/paired01`. The 30 fps preview mux uses nominal sample timing and hides wall-clock stalls. `python3 -m v3.eval.replay validate v3/artifacts/live_motion/paired01/trace.jsonl` passed 420 measured events. `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest v3/tests/live_* -ra` passed 122 tests. Ruff passed for live_motion and its tests.

## First live components • isolated checks only

[Live slice](../docs/v3/LIVE_SLICE.md) session coordinator and persistent renderer passed 49 CPU tests via `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest v3/tests/live_render v3/tests/live_session -ra`. Session tests use injected providers. Browser, speech and interruption under combined load remain unverified.

System python3 with torch 2.10.0+cu128 on the 4070 Ti SUPER, GPU lock, `V3_LIVE_RENDER_COMPILE=1 V3_LIVE_RENDER_DEVICE=cuda:0`. Bare cuda failed torch.cuda.set_device at startup. The isolated renderer probe started on the main thread and rendered on one worker. For i=0..129 use yaw 5 sin(0.04 i) degrees, breath phase 0.05 i, epoch i // 65 and pts (i % 65) * 1600. All 130 JPEG byte strings distinct. Startup 5.74 s. Excluding first 10 calls, wall time through returned 720p JPEG p50 29.15 ms, p95 31.03 ms, max 34.28 ms, 33.93 fps unpaced. Peak PyTorch reserved 1090 MiB, not whole-device usage. Misses the 25 ms budget even without speech. Sample frame 39 under `v3/artifacts/live_render/probe_1/sample.jpg`. No speaking quality or sustained throughput claim.

### Default CUDA retest

The default renderer now resolves the current visible CUDA device once. Repeated the 130-frame isolated probe above with V3_LIVE_RENDER_DEVICE and V3_LIVE_RENDER_COMPILE unset. Startup, worker-thread rendering across two epochs and caller-thread cleanup succeeded. All 130 distinct JPEGs decoded at 1280×720. Frame 39 matched the prior explicit cuda:0 JPEG byte-for-byte. Startup 5.91 s, warm p50 30.79 ms, p95 31.65 ms and 32.15 fps. This fixes startup only. The combined timing problem remains. Renderer and session CPU tests passed 58 cases, including simulated multi-device tests.

### Speech IPC probe

57 CPU tests passed with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest v3/tests/live_voice v3/tests/live_session -ra`. The first worker version resolved the R2 executable symlink to system Python, causing a missing loguru startup failure. For this diagnostic only, preserved the absolute venv executable path in memory before start. See the default retest below.

Isolated GPU under `flock v3/.gpu.lock`, default dots technical synthetic voice, one warmup and two utterances. Startup 28.62 s. First turn delivered PCM at 151 ms and was cancelled after three packets. Consumer iterator ended before the replacement turn. That turn yielded first PCM at 233 ms and delivered 2.40 s in 16 packets over 1.417 s to EOF. Single observation, no browser or rendering, no acoustic cutoff or character voice claim.

### Speech worker default retest

The interpreter path now preserves the R2 virtual environment symlink. Unmodified Voice() with the technical synthetic prompt started in 26.10 s under the GPU lock. In one isolated run, first PCM arrived at 146 ms. Cancelling after three packets stopped the consumer. The same worker delivered replacement PCM at 148 ms and completed 2.56 s of audio in 1.413 s across 17 packets. These are provider measurements only. The 70 voice and session CPU tests passed, including real subprocess symlink regressions. Ruff passed on the voice package and its tests.

### Browser transport checkpoint

62 tests passed with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest v3/tests/live_browser v3/tests/live_session -ra`. The included Node suite passed 6 checks. A separate loopback WebSocket probe used the real Session with test voice, motion and renderer. Received and acknowledged 12 sequential packets per epoch for start, speak, interrupt and replacement speech. The interrupt epoch contained only listening silence. No browser or GPU in this check.

Additional Node probe reproduced same-epoch presentation reversal. With audio playedSample 3300 and lastPlayedTickPts 1600, deliver decoded frames in order 1600 then 0, calling selectFrameForRender after each. Both were selected in that order. Reject late decodes at or before the last presented timestamp within the same epoch before accepting visual playback.

## Current R1 • six offline Pro takes

The Pro digest passed. See [branch experiments and eye review](../docs/v3/BRANCHED_PERFORMANCE.md) and the [reproduction commands](../docs/v3/VIDEO_CEILING.md). The user prefers the overall appearance of B seed 77 to the previous approach and flags temporal eye instability. Inspect frames 59–75 and 252–253 of `v3/artifacts/flashhead/b_77_512/take.mp4`. The next test must demonstrate selective repair and reliable gaze measurements before integration. No accepted visual or live gate.

All six takes completed with validated 25 Hz events. The warm greeting at 720 square used an additional `--size 720` run. The interrupted audition seed 77 and 720 greeting were rerun from the start. Maximum sampled whole-device use was 8,919 MiB across 512 runs and 11,593 MiB for the 720 greeting. Group throughput from audio features through CPU RGB was 4.81–4.90 fps at 512 and 2.18 fps at 720, excluding encode and concurrent speech. Changing resolution changed the gesture too. The 720 greeting still has heavy lids. Use Pro for offline study only.

### Controlled probes and eye review • experimental

- Ran `v3.forks.cli shifted` in separate offset 0 and 14 runs (resumed after interruption). Each yielded 280 frames with identical trimmed WAV hashes. In `artifacts/forks/shifted_b_77_252_probe/eyes.png` the shifted eyes are clear at 252–253. Blink timing and sampling alignment also changed, so the boundary alone is unproven. In `v3.forks.cli counterfactual` the replay after five other branches matched all 28 RGB frames, final motion and RNG state. This demonstrates repeatability for this probe.
- Ran `python3 -m v3.ocular.cli --take-dir v3/artifacts/flashhead/b_77_512 --out-dir v3/artifacts/ocular/b_77_512`. All 307 gaze samples were rejected (54 occluded, 253 flagged as smeared). The controller treated the long closure as expressive. The longest closure went from 680 to 640 ms. Reject this track for integration.
- Separately ran `python3 -m v3.eye_surface correct --input v3/artifacts/flashhead/b_77_512/take.mp4 --output v3/artifacts/eye_surface/b_77_512_analytic/corrected.mp4 --out-dir v3/artifacts/eye_surface/b_77_512_analytic --mode analytic --dump-frames 59-75,250-255`. This altered 260/307 frames, with zero changed pixels outside the eye masks before encoding. Sharper irises at 252–253 came with overly bright reflections and a questionable glint as lids narrowed at 254. The long closure persists. Keep the original as baseline.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest v3/tests/{ocular,eye_surface,forks,flashhead} -ra` passed 96 tests. Ruff passed on the three new modules and their tests. These checks do not establish visual acceptance.

### B77 recovered gaze and selective repair

Reran the ocular CLI above with output `v3/artifacts/ocular/b_77_512_recovered`. The new controller accepted 222/307 observations, detected two stalls and reduced the longest near-closed run from 680 to 200 ms **in control data only**. The bridge omits eyelid controls and the renderer leaves frames 59–75 closed. Eyelid reconstruction is still needed.

From the repository root, reproduce the external gaze trial with:

```sh
t=v3/artifacts/flashhead/b_77_512
o=v3/artifacts/eye_surface/b_77_512_integrated
mkdir -p "$o"
python3 -m v3.eye_bridge --input v3/artifacts/ocular/b_77_512_recovered/ocular_25hz.jsonl --run-json "$t/run.json" --output "$o/control.jsonl"
python3 -m v3.eye_surface correct --input "$t/take.mp4" --output "$o/corrected.mp4" --out-dir "$o" --mode selective --gaze-track "$o/control.jsonl" --external-fallback passthrough_below_threshold --dump-frames 59-75,250-255
```

External gaze changed 55 frames versus 23 with selective repair alone. No changes outside masks before encoding. Audio hashes matched. Both sharpen 252–253 and leave 254 alone. The extra changes have no demonstrated visual advantage. Keep selective alone as the comparison. Offline focused tests including eye_bridge passed 127 cases. No live or visual gate claimed.

### B77 offline eyelid reconstruction trial

The [lid recovery CLI](lid_recovery/README.md) refused both B77 spans for skin-ring color mismatch at defaults and again with only p95 raised to 48. This diagnostic run relaxed both limits without changing defaults.

```sh
python3 - <<'PY'
from pathlib import Path
from v3.lid_recovery.pipeline import run_lid_recovery
from v3.lid_recovery.contracts import RecoveryConfig
t=Path("v3/artifacts/flashhead/b_77_512")
o=Path("v3/artifacts/lid_recovery/b_77_512_p80")
run_lid_recovery(t/'take.mp4',Path('v3/artifacts/ocular/b_77_512_recovered/ocular_25hz.jsonl'),output_video=o/'corrected.mp4',output_dir=o,run_json_path=t/'run.json',config=RecoveryConfig(max_seam_ring_p95_u8=80.0,max_seam_ring_mae_u8=22.0),auto_dump_stalls=True)
PY
d=v3/artifacts/lid_recovery/b_77_512_p80
mkdir -p "$d/selective"
python3 -m v3.eye_surface correct --input "$d/corrected.mp4" --output "$d/selective/corrected.mp4" --out-dir "$d/selective" --mode selective --dump-frames 250-255
python3 -m v3.ocular.cli --video "$d/selective/corrected.mp4" --out-dir "$d/selective/recheck" --fps 25
```

The trial reconstructed 17 core and two settling frames. Selective iris repair then touched 34 frames. Both encoded outputs measured 200 ms longest near-closure using the same detector on fresh decodes, down from 680 ms. Audio stream SHA-256 matched the source. Brief lid dips remain around frames 77 and 265 as the original lids return. Next match the end of each donor sequence to observed reopening velocity and aperture, then re-evaluate with conservative color limits. This uses future frames and two encodes. It is an offline preview only. All 17 lid recovery tests and focused Ruff checks passed.

### B77 adaptive eyelid transition follow-up

Use `--baseline-v1` for the previous lid trial. The updated planner tests donor skin color before composition and extends settling through reopening. On the same B77 input, default MAE/p95 limits 14.5/32 still refused both spans. 14.5/44 repaired only the second. 16/56 and 22/80 both repaired both spans. These are diagnostic settings on one shot. Keep strict defaults.

```sh
t=v3/artifacts/flashhead/b_77_512
d=v3/artifacts/lid_recovery/b_77_512_v2_p56
o=$d/selective
mkdir -p "$o"
python3 -m v3.lid_recovery recover --input "$t/take.mp4" --ocular-trace v3/artifacts/ocular/b_77_512_recovered/ocular_25hz.jsonl --run-json "$t/run.json" --output "$d/corrected.mp4" --out-dir "$d" --max-seam-ring-mae 16 --max-seam-ring-p95 56 --dump-frames auto
python3 -m v3.eye_surface correct --input "$d/corrected.mp4" --output "$o/corrected.mp4" --out-dir "$o" --mode selective
python3 -m v3.ocular.cli --video "$o/corrected.mp4" --out-dir "$o/recheck" --fps 25
```

24 lid frames reconstructed, 33 iris frames touched. Fresh decode measured 240 ms longest near-closure versus 200 ms for the previous preview and 680 ms original. Audio stream SHA-256 matched. Frame strips show smoother transitions at 77 and 265, with a slower second reopening and residual iris softness at 252–253. Offline only. 128 tests passed across lid_recovery, ocular, eye_bridge and eye_surface. Ruff passed on lid recovery and its tests. Next evaluate the seam test on held-out takes before considering any change to defaults.

## Prior setup • audio-driven video

The user rejected the revised FLEX-1 take. Resume with the [video comparison and exact commands](../docs/v3/VIDEO_CEILING.md) after the FlashHead Pro download. The main weights still need a complete digest check. Speech features and an isolated VAE round trip ran on the 4070 Ti SUPER. There is no generated Pro clip or full-model memory measurement yet. Keep the original B comparison and the reference-voice audition separate. The 25 Hz diagnostic path leaves the 30 Hz default intact.

Validation from the root used `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest v3/tests/flashhead v3/tests/r0 -ra` with 62 passes and `ruff check v3 --exclude .local`.

## Previous R1 result • FLEX-1 in the full shot

Watch `v3/artifacts/gaussian/call_probe/compare.mp4` and `detail/take.mp4` under the same directory. The [call probe](../docs/v3/FLEX1_CALL.md) reproduced the old direction in 720p and tested fitted brow control, lids, gaze, upper-body placement, neck anchoring and per-Gaussian texture correction. Stronger brow and head movement survived with near-closed lips at eight selected contacts. Eye reflections, dental texture and unprompted performance remain open. This is a private B diagnostic using prior reference pose and placement. No new voice, live driving or training on the reference.

Measured 23.2 ms p95 through composed CPU RGB for the detail take on the 4070 Ti SUPER without concurrent speech or encoding. Three runs of 368 frames each, 1,104 validated frame events and zero global audio offset against the B master. See the linked reproduction commands for `v3.flex1.call_probe` and `v3.bench.flex1_review`. From root, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest v3/tests -ra` passed 217 tests. `ruff check v3 --exclude .local` passed.

**Next experiment.** Keep FLEX-1 as the control. Test a single short, offline FlashHead Pro shot on the approved identity before deciding on a new renderer or any training. Pro memory and visual quality are unverified. The [decision and stop conditions](../docs/v3/FLEX1_CALL.md#next-experiment-with-a-stopping-rule) supersede further tuning of the single frontal image. The visual gate remains open.

## Previous R1 results • Gaussian comparison

The [FLEX-1](../docs/v3/FLEX1_RUN.md) and [UIKA](../docs/v3/UIKA_RUN.md) experiments produced real 512 px grids and turn clips. FLEX-1 is Kirschstein’s separate model, with template-based alignment and a reduced fitting loss. It is not Peng’s FlexAvatar++. See the [implementation plan](../docs/v3/FLEXAVATAR.md). The [combined review](../docs/v3/GAUSSIAN_REVIEW.md) ran after both workers finished. All 75 cells passed input validation and the blind pack privacy audit found no issues. Inspect the local `v3/artifacts/gaussian/compare.png` (fixed neutral eye spacing per row) and `flex1/take.mp4` (old B audio). FLEX-1 is the provisional expressive candidate. Dental softness, shoulder cropping and edge quality need work. The matched comparison across both renderers, anchor validation, concurrent speech and encode trials remain open. Human review remains open.

Integration checks from root used `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest -q v3/tests` (209 passes before integration fixes), then 19 comparison and 3 reference tests passed after changes. Ruff passed. Reproduce individual GPU experiments with the linked instructions.

## Reference voice audition

User-supplied reference used locally for a paired dots full-text audition. Use `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 flock v3/.gpu.lock v3/.local/r2/.venv/bin/python -m v3.speech.reference_take "$REFERENCE" "$TRANSCRIPT_FILE" --start 1.29 --end 6.04 --run audition_repeat` with the original mono WAV and verbatim transcript in a private text file. Original local reel is `v3/artifacts/reference_take/audition.wav`. Five lines, three seeds each. Listening selections use wording, pauses and sampled prosody. No independent emotional control or streaming parity has been established. Keep the recording, prompts and generated media out of Git and do not automatically promote to serving.

## Previous reference performance

The user wants the level of acting in the supplied Nora demo. Static hand-authored controls alone have not met that bar. Start with the new `v3/artifacts/performance/voice_b/take.mp4`, then `compare_b.mp4` and `compare_reference.mp4` in the performance directory. Read [performance evidence and commands](../docs/v3/PERFORMANCE.md) and the [revised plan](../V3_ONE_AVATAR_PLAN.md#revision-after-the-nora-comparison). The reference transfer carries the demo soundtrack. B uses the unchanged audition audio, different words and retimed reference gestures. Both use offline information. The approved identity is unchanged. Human visual and voice review remain open.

Both clips decoded in full, 368 and 1,098 validated events. B lip gap p95 increased from 7.8% to 14.3% of eye span. The side turn remains smaller than Nora's, and faster releases and body motion need review. The new standalone B render took 37.68 ms per frame on average through pipe write. This misses 30 fps. The GPU placement path is opt-in. No LAM assets were found in the local project or model caches and no LAM comparison has run. The full offline V3 suite passed 158 tests. Ruff passed.

## Earlier expressive B revision

The user accepted the earlier B lip timing but found the face emotionally flat and the mouth opening too small. Review `v3/artifacts/expressive_b/voice_b.mp4` and `compare.mp4` in that folder (previous left, revision right). The visual gate remains open. Run `flock v3/.gpu.lock python3 -m v3.motion.directed --expressive` to reproduce the standalone take. The comparison is a separate local edit.

This offline study preserves B's two recordings and all contact marks. It opens stressed vowels more, combines cheek lift and lower-lid narrowing during the amused aside, and directs a gaze shift and brow change around “actually, no”. It does not infer emotion or drive new dialogue. The original and revised master WAVs match byte for byte. Both new videos are 368 frames at 30 fps with equal stream durations. MediaPipe landmarks on decoded 512 px crops show p90 vertical lip gap (14 minus 13) rising from 8.45 to 13.86 px and peak from 12.23 to 19.15 px. All eight marked contacts remained within 0.25 px of closed in the revision. Peak frame-to-frame gap change also rose from 8.09 to 10.44 px, so check for snapping. Brow-to-eye spacing (mean vertical distance from 105/334 to 33/263) varied by 4.54 px between p10 and p90 versus 1.07 px previously. This measures movement, not perceived emotion. Twelve motion tests and Ruff passed.

## Earlier voice B and motion review

The user liked B and found the original voiced pilot's movement unnatural. Both final selections remain open. Watch `v3/artifacts/directed_b/voice_b.mp4` for B with the portrait, then `v3/artifacts/pilot_retake/compare.mp4` for the original technical voice with old and revised animation side by side. The original remains available for comparison.

[Directed takes](motion/directed.py) are offline performances tied to exact WAV hashes. From the repository root, run `flock v3/.gpu.lock python3 -m v3.motion.directed` for B or append `--retake` for the same 6.4 s pilot audio. Both need the vetted assets and rotation_final calibration. B uses the two original blind WAVs at 0.6 and 5.8 s with no retiming. Hand marks used waveform inspection and local facebook/hubert-large-ls960-ft CTC letter peaks as timing hints. The pilot retake uses the existing offline phone annotation. Neither path drives arbitrary speech.

The original repeatedly suppressed the jaw as seal increased, with a large single-frame reversal on “Bob”. Here a continuous, smoothed jaw curve and brief consonant contacts feed the calibrated control priorities once. Small phrase gestures replace the yaw sweep. On the same 192 decoded frames, MediaPipe 0.10.33 landmarks 13 and 14 in the 512 px crop gave p95 absolute frame-to-frame lip gap changes of 7.93 px originally and 3.35 px on retake (max 16.89 and 8.82). Peak opening also shrank from 17.22 to 11.33 px. Check for under-articulation as well as snapping. All eight B contact samples had absolute estimated opening below 0.4 px. Master and decoded AAC waveforms aligned at zero correlation lag for both takes. This checks mux timing only. It provides no perceptual sync score or motion approval.

## Integrated pilot results

- [Blind audition](../docs/v3/VOICE_AUDITION.md) has four synthetic voice directions, five lines and 20 matched delivery pairs. All 60 blind WAVs decoded at 48 kHz. Begin with `v3/artifacts/voice_audition/pilot_v1/blind/README.md`. Keep voice selection open for human review. Only dots was compared across delivery modes.
- [Voiced pilot](../docs/v3/VOICED_PILOT.md) uses offline timing for one known technical recording. Video and audio each start at zero and last 6.4 s. All 192 frame events validated. Live speech articulation and perceived sync remain open.
- [GPU co-load](../docs/v3/COLOAD.md) missed the 30 fps target. Encoder output fell from 30.13 fps isolated to 17.94 fps during speech overlap. Peak sampled memory was 9,494 MiB. Prioritize profiling the portrait renderer and reducing encoder buffering before attempting a sustained call.
- The combined offline suite passed 150 tests and Ruff passed. Generated media, references, mapping keys and run traces stay local.

## R1 rotation repair

The user liked the character and reported unnatural motion and lip drift. The [manifest](character/manifest.json) records approval of the **still only**. Motion review remains open. The shot uses the same source, model and expression directions.

The old blend cut across moving cheeks, eyes and lips and revealed a second copy of the face. The real portrait now uses the entire decoded head on CPU and CUDA. Its transition falls outside the original silhouette and into the collar. Positive yaw now faces camera-right in both the head and torso. The pose limiter reserves stopping distance. The directed track reaches −8° at 15 s without the previous overshoot to −9.39° or the subsequent rebound. The ±12° stress grid and oral beat times are preserved.

Review `v3/artifacts/r1/rotation_final/same_pose_comparison.mp4` first, then `ceiling_45s_silent.mp4` in that directory. The 14 s comparison replays frames 390–809 on the new timeline. Each frame feeds the same decoded GPU face to both compositors with the old yaw sign restored for the torso on the left (5786549). The comparison isolates compositing. It does not compare the two timelines.

For an independent landmark check, MediaPipe Face Landmarker 0.10.33 in image mode measured both unencoded 512 px crops and the raw decoder every fifth frame (84 samples). For each corner (61 and 291), subtract the anchor, then measure Euclidean distance to the corresponding raw vector and average both corners. Mean error relative to eye midpoint (33, 263) fell from 3.60 to 0.15 px, nose tip (1) from 6.44 to 0.24 px and chin (152) from 6.75 to 0.23 px. Nose-relative p95 fell from 12.34 to 0.48 px. See `same_pose_measurements.json` locally. This measures compositing distortion only. It cannot establish human motion realism or speech sync.

The final 720p30 render decoded 1,350 frames over 45 s. Replay validated 1,351 events. Local offline throughput was 31.99 fps with 29.42 ms p95 through pipe write. Eight producer gaps exceeded one period. The outer blend now samples some background from the decoder, so the old matte-based background diagnostic also counts the moving silhouette (maximum frame mean 1.07 levels out of 255). Inspect hair, collar, gaze and oral contacts at call speed. No human voice or browser was involved. Offline tests passed (124) and Ruff passed.

## Earlier R1 candidate comparison

The user authorized hosted still generation for this step. The two source images were created with GPT Image and Gemini's built-in Nano Banana respectively. This relaxes the original local preparation target. Both room plates used GPT Image. The exact generator versions were unavailable. Subject masks, calibration, rendering and encoding ran locally. No generated assets or voice references enter Git.

I selected the Gemini still for further work based on its directional daylight, clear eye edges and restrained expression. This was a visual choice between two samples. Both were unapproved previews at the time of the comparison.

Both candidates ran through a five-yaw expression grid and 45 seconds of directed motion. The first automatic fit overcompressed the lips, squinted on blinks and failed rounding. A local sweep of LivePortrait latent directions informed by the [AdvancedLivePortrait expression editor](https://github.com/PowerHouseMan/ComfyUI-AdvancedLivePortrait/blob/main/nodes.py) yielded the shared sparse controls in the manifest. Judge the actual mouth shape even when optical flow reports distinct classes. The matched runs averaged 32.01 fps (GPT Image) and 31.60 fps (Gemini) offline, with 3 and 69 producer intervals over 33.33 ms respectively. These single runs cannot rank model speed or prove live playback.

The side-by-side file at `v3/artifacts/r1/compare-ai.mp4` has GPT Image on the left and Gemini on the right. It predates the silhouette feathering change for the cheek seam. The earlier feathered version is preserved at `v3/artifacts/r1/selected/ceiling_45s_silent.mp4`. At frame 459 the pale wedge beside the cheek was reduced, but a faint doubled crease remains near the mouth. Check the cheek, ear, chin, eyes and mouth through turns. 122 tests passed with offline mode and plugin autoload disabled. No generated speech drives these clips.

## Initial review before the character comparison

| Area | Local evidence on the RTX 4070 Ti SUPER | Remaining risk |
| --- | --- | --- |
| R0 replay | Offline fixtures exercise integer clocks, cancellation, tail handling and stale events. R0 accepted 1,351 portrait events and 843 speech events in separate runs after integration fixes. | The sender and receiver do not yet share a session clock. Two valid files cannot establish A/V sync. |
| R1 portrait | Human LivePortrait weights, a drawn test character and synthetic timing cues. Decoded 1,350 H.264 frames in 45 s at 1280×720 with zero identical adjacent frames in the first review run. | No approved portrait, matte or background. The drawing shows eyelid smearing and loss of lip detail on closure. Optical-flow separation alone cannot establish articulation quality. |
| R2 speech | Native dots paired BF16, synthetic reference, one warm baseline. First raw PCM at 148 ms, detected speech at 233 ms, 160 ms of detected speech at 322 ms, total RTF 0.554. Warm process memory sampled at up to 6,152 MiB. | The warm observation exceeds the 250 ms target. It is a single complete-text feed. Voice quality, paced input and latency percentiles remain open. |

The first R1 repeat averaged 31.12 fps offline. Render through the FFmpeg pipe took 31.14 ms at p95. Of 1,349 consecutive producer intervals, 89 exceeded 33.33 ms. A second repeat after the diagnostic keyframe fix averaged 30.76 fps, with 31.43 ms service p95 and 232 of 1,349 gaps over one period. Both runs include diagnostic overhead. Writing to FFmpeg precedes encode completion and display. The co-loaded target of 25 ms p95 through encode remains unproven. The original agent report counted zero late frames by summing selected stages, while its raw trace had four producer gaps over one frame period. Future reports separate service time, output intervals and playback evidence.

The paired voice probe withheld later token IDs after tokenizing the sentence. At 3, 4, 6 and 10 tokens the detected speech available before resume was 0, 130, 290 and 780 ms for a 500 ms hold, and 0, 130, 320 and 770 ms for a 1,500 ms hold. This establishes incremental synthesis at the token interface. A stable text prefix from real dialogue still needs testing. The detector counts samples after energy onset. It cannot establish the first intelligible word. The cancel probe interrupted between pushes, rejected three stale operations and did not drain the cancelled utterance. Native work in flight and receiver audio buffers remain untested.

## Review fixes and evidence

- Preserved native diagnostics, added canonical event export and cross-component tests, and distinguished prepared TTS chunks from emitted audio. Use `events.jsonl` for R0 validation. Older runs can be converted with `python3 -m v3.eval.probe_trace path/to/trace.jsonl`.
- Protected a new speech turn from a delayed cancellation and rejected PCM after EOF. Enforced the native runtime source digest and model hashes. Removed condition names and provider metadata from listener files.
- Replaced default facial measurement points on vetted portraits with explicit source marks, rejected unsupported crop geometry and fixed mislabeled expression samples. The original frame 505 was between articulation beats.
- 120 tests passed on the host and in a code-only export using the installed Python 3.14 environment. A wheel build succeeded. Use the repository checkout for scenes, references, experiments and tests. Fresh-machine provisioning is still open. The speech environment inherits host packages and the tokenizer warned about its regex. Check numbers and punctuation in listening trials.

Local artifacts under `v3/artifacts/` stay outside Git. The review artifacts are in `r1/review_gpu`, `r1/review_keyframes` and `r2/review_pair`. The runs used the installed caches and were serialized with `flock`. The speech rerun preceded the delayed-cancel guard. Regression tests cover that later change.

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest v3/tests -ra
ruff check v3 --exclude .local
python3 -m v3.portrait.render --preflight-only
flock v3/.gpu.lock python3 -m v3.bench.ceiling --out-dir v3/artifacts/r1/repeat
python3 -m v3.eval.replay validate v3/artifacts/r1/repeat/events.jsonl
```

See [portrait instructions](portrait/README.md) and [speech instructions](speech/README.md) for assets and invocation. The paired rerun used the unconditional warm clip as a synthetic technical prompt with the exact `COLD_WARM_TEXT` transcript, full suite, seed 42 and both hold durations. It did not select the character's voice.

## Next work in order

1. **Review the [3D head comparison](../docs/v3/GAUSSIAN_DECISION.md#acceptance-sequence).** Match framing and add calibrated anchor tracks. Re-drive the mouth from new speech before muxing the new voice. Score novel listening and speech independently from the renderer. None of the reference data belongs in a qualifying run.
2. **Rate the blind voice pilot.** Compare the four directions, then the matched delivery pairs. Keep the technical synthetic prompt separate from selection.
3. **Recover the shared GPU budget.** Repeat the alternating benchmark after each optimization. Time completed encoded frames, GPU contention, memory, underruns and onset. Compare against isolated runs. Profile the renderer and cache fixed voice conditioning before reducing visual quality. Audition anonymized paired voice samples, including corrections, numbers and sustained speech, against matched controls.
4. **Proceed to R3 after the shot works.** Drive that same character from actual PCM on held-out lines. Compare manually timed motion, teacher and low-lookahead retrieval. Require closure F1 ≥0.90 with the trial protocol and visual review. Next comes R4 browser playback and hard interruption, then R5 dialogue and R6 demo acceptance.
