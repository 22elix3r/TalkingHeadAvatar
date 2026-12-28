# V3 R2 Speech — `dots-studio/dots.tts-mf-2steps-stts` Native Incremental Adapter & Probe

This package implements Role **R2** from [V3_ONE_AVATAR_PLAN.md](../../V3_ONE_AVATAR_PLAN.md) (§1.3, §3.1), [docs/v3/RESEARCH.md](../../docs/v3/RESEARCH.md) (§4–5), and [docs/v3/TRIALS.md](../../docs/v3/TRIALS.md) (§2–3).

It provides the real native incremental streaming adapter, safe artifact verifier, 48 kHz integer timeline contracts, prefix-stable UTF-8 text feeder, reproducible falsification probe, and offline CPU test suite for `dots-studio/dots.tts-mf-2steps-stts`.

No voice winner is claimed here. Human audition, Opus comparison, matched challengers (Qwen3-TTS Base, MOSS-TTS-Realtime), and co-loaded GPU qualification remain open gates.

## Module layout

- [contracts.py](contracts.py): Shared 48 kHz integer presentation timeline (`TimelineClock`), immutable half-open media intervals (`AudioSpan`), exact rational `StatefulResampler` (zero-copy 48 kHz passthrough plus chunk-invariant polyphase resampling + EOF flush for non-48 kHz sources), non-destructive `SpeechOnsetDetector` (separating initial silence from useful speech without stripping audio), horizon calculation (`80/160/300/500 ms`), and JSONL `TraceEvent`/`JsonlTraceWriter`.
- [text_stream.py](text_stream.py): `IncrementalTextFeeder` accepting arbitrary UTF-8 text deltas (never foreign LLM token IDs), holding back a revisable suffix for incomplete words, prices (`$12.50`), times (`3:15 p.m.`), abbreviations (`Dr.`, `U.S.`), and BPE leading-space boundaries, and verifying token prefix stability against the target TTS tokenizer.
- [dots.py](dots.py):
  - Pinned artifact manifest (`DOTS_MODEL_REPO`, `DOTS_MODEL_REVISION`, `DOTS_SOURCE_COMMIT`, `DOTS_SHA256SUMS`, `DOTS_EXPECTED_CONFIG`).
  - Artifact & pickle safety checks (`verify_dots_artifact_dir`, `inspect_latent_stats_pickle_safe`, `load_latent_stats_safe`, `inspect_safetensors_header`, `_enforce_weights_only_torch_load`).
  - `DotsNativeBackend` wrapping pinned `DotsTtsRuntimeDoubleStreaming` / `DoubleStreamingSession`.
  - `DotsFixtureBackend` (`trace_kind="synthetic_fixture"`) faithfully modeling dots STTS quota (`3, 1, 2, 1, 2, ...`), vocoder lookahead tail, initial silence patch, and cancellation for offline CPU tests.
  - `DotsIncrementalUtterance` implementing all `push_text_token` returns (including `None`/empty vocoder yields), one normal `finish_text()` drain, tail handling, tagged short-reply right padding, cancel without drain, contaminated session teardown, and epoch-fenced stale callback rejection.
- [probe.py](probe.py): Reproducible CLI (`python -m v3.speech.probe`) executing cold vs warm baselines, withheld continuation at 3, 4, 6, and 10 TTS tokens (default 500 ms and 1,500 ms wall-clock holds), delayed UTF-8 numbers/articulation, short replies, cancel without drain + stale callback rejection + clean next utterance, resource telemetry (`torch.cuda` + `pynvml` + CPU RSS), JSONL traces, and 48 kHz audition WAVs + blind audition manifest.

## Pinned upstream provenance & safety boundary

| Item | Pinned anchor | Notes |
| --- | --- | --- |
| Model repository | `dots-studio/dots.tts-mf-2steps-stts` | Apache-2.0 card |
| Model revision | `9e7be6817ceda3fd6474af4d089ca6227918ccec` | Verified: `model.safetensors` (2,198,091,778 BF16 params), `vocoder.safetensors` (180,869,212 F32 params), `speaker_encoder.safetensors` (7,259,203 params) |
| Runtime source | `https://github.com/studio-dots-ai/dots.tts` @ `4cf7d6b13f42066f97784e7d7cf2a9ed5f956997` | Apache-2.0; staged under ignored `v3/.local/r2/src/` |
| Streaming contract | `buffered_ratio`, `initial_lookahead=3`, `warmup_ta=0`, `ta_per_tta=1` | Quotas: `3, 1, 2, 1, 2, ...`; cumulative patch triggers: `3, 4, 6, 7, 9, 10, ...` |
| Vocoder contract | Causal AudioVAE, `48000 Hz`, `hop_size=1920`, `patch_size=4`, `num_decoder_lookahead=2` | Nominal patch = 7,680 samples (160 ms); first patch emits 3,840 samples (80 ms) while holding 2 frames (80 ms) until next patch or `flush()` |
| Safe `latent_stats.pt` | SHA-256 `047cddab7ae613a43f7147ef0a7dead409f5a3875c2e40ab413fe2e4107d76e0` | Upstream `core.py:720` calls `torch.load(..., weights_only=False)`. `dots.py` statically audits ZIP pickle opcodes against a strict tensor allowlist AND intercepts `torch.load` during model load to enforce `weights_only=True` on the verified file only. |

**Upstream `SHA256SUMS` note:** All binary weight files, `latent_stats.pt`, and tokenizer files match upstream `SHA256SUMS` byte-for-byte. Upstream commit `9e7be6817ceda3fd6474af4d089ca6227918ccec` updated `config.json` (git blob `c9e5d7af29404c2b6d33014828a743b99bdb9127`, SHA-256 `4c42e848c46928df388a90fe6d6d26934ff7506e494f3e315d547b6e3cd5ec26`) and `README.md` without regenerating its `SHA256SUMS` text file. `DOTS_SHA256SUMS` pins the true commit digests.

The native backend verifies the pinned source tree before import and requires the weight digests. The probe writes raw diagnostics to `trace.jsonl` and validated events to `events.jsonl`. For listening tests, share only the generated `audition/blind/` directory. Its manifest uses paths relative to that directory. Keep `unblinded_key.json` private. Comparing multiple providers still requires a combined randomized set.

## Commands

Run all commands from the repository root.

### 1. Offline CPU tests (zero downloads, zero GPU required)

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest -v v3/tests/r2
```

### 2. Offline synthetic fixture probe (`trace_kind="synthetic_fixture"`)

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.speech.probe \
  --backend fixture \
  --run-id fixture_baseline \
  --output-dir v3/artifacts/r2/fixture_baseline \
  --withhold-thresholds 3,4,6,10 \
  --withhold-ms 25 \
  --delayed-scale 0 \
  --suite full
```

### 3. Real GPU probe (`trace_kind="measured_model"`, serialized with `flock v3/.gpu.lock`)

Local R2 dependencies and pinned artifacts live strictly under ignored `v3/.local/r2/`:
- Virtualenv (`--system-site-packages` on Python 3.14 + `loguru`, `langcodes[data]`, `lingua-language-detector`, `WeTextProcessing`, `nvidia-ml-py`, `torchdiffeq --no-deps`): `v3/.local/r2/.venv`
- Pinned upstream source: `v3/.local/r2/src/dots.tts-4cf7d6b13f42066f97784e7d7cf2a9ed5f956997/src`
- Verified model directory: `v3/.local/r2/models/dots.tts-mf-2steps-stts`

```sh
# Unconditional (tts_interleave, initial_silence_audio_tokens=1)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 flock v3/.gpu.lock \
  v3/.local/r2/.venv/bin/python -m v3.speech.probe \
  --backend dots \
  --run-id dots_gpu_eager_uncond \
  --output-dir v3/artifacts/r2/dots_gpu_eager_uncond \
  --precision bfloat16 \
  --withhold-thresholds 3,4,6,10 \
  --withhold-ms 500,1500 \
  --suite full

# Paired reference audio + exact transcript (tts_interleave_pair, initial_silence_audio_tokens=0)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 flock v3/.gpu.lock \
  v3/.local/r2/.venv/bin/python -m v3.speech.probe \
  --backend dots \
  --run-id dots_gpu_eager_pair \
  --output-dir v3/artifacts/r2/dots_gpu_eager_pair \
  --precision bfloat16 \
  --prompt-audio /path/to/cleared_character_voice.wav \
  --prompt-text "Exact transcript spoken in the reference audio." \
  --prompt-provenance approved_character_voice \
  --withhold-thresholds 3,4,6,10 \
  --withhold-ms 500,1500 \
  --suite full
```

Add `--optimize` to enable dots `torch.compile` + `StaticCache` (note: cold first utterance incurs ~63 s compile time and must be prewarmed before accepting a live call).

## Measured RTX 4070 Ti SUPER observations (isolated TTS, 28 Dec 2026)

Hardware: NVIDIA GeForce RTX 4070 Ti SUPER (16,376 MiB), driver 580.178.04, Python 3.14.4, PyTorch 2.10.0+cu128, Transformers 5.2.0, `bfloat16`, `HF_HUB_OFFLINE=1`.
Note: `ref_only` and `pair` runs below used a freshly generated unconditional dots synthetic clip (`prompt_provenance="synthetic_technical_probe_not_approved_character_voice"`) strictly to test conditioning mechanics, NOT an approved character voice.

| Run (`trace_kind="measured_model"`) | Conditioning | Warm start (ms) | Warm 1st PCM (ms) | Warm 1st useful (ms) | Warm 160 ms useful (ms; from tok 1) | Init silence (ms) | Warm RTF (tot / use) | Max chunk gap (ms) | Cancel-to-stop (ms) | NVML proc peak (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dots_gpu_eager_uncond` | `tts_interleave` (`prompt=None`) | 0.4 | 89.3 | 263.6 | 351.3 (349.9) | 250.0 | 0.521 / 0.554 | 92.6 | 157.9* | 5,894 |
| `dots_gpu_eager_ref_only` | `tts_interleave` (ref audio only) | 0.5 | 86.0 | 257.3 | 341.3 (339.7) | 250.0 | 0.510 / 0.547 | 87.5 | 0.313 | 5,868 |
| `dots_gpu_eager_pair` | `tts_interleave_pair` (ref + text) | 57.9 | 143.7 | 228.4 | 314.8 (255.3) | 110.0 | 0.530 / 0.548 | 86.4 | 0.381 | 6,158 |
| `dots_gpu_opt_pair` (`--optimize`) | `tts_interleave_pair` (ref + text) | 60.3 | 196.3 | 253.7 | 319.9 (258.2) | 110.0 | 0.401 / 0.415 | 71.2 | 0.587 | 6,338 |

*\*`dots_gpu_eager_uncond` ran before removing synchronous `gc.collect()` from `cancel()` and adding post-EOF KV release; subsequent runs measured `0.31–0.59 ms` cancel-to-stop and `0.0 MiB` allocated VRAM drift across all turns.*

### Original withheld continuation runs

The original unconditional run used both 500 and 1,500 ms holds. The original reference-only and paired runs used 500 ms. See [review results](../STATUS.md) for the repeat of the paired run at both durations. The detector estimates onset from signal energy. Human intelligibility and audible stop latency require separate tests.

| Mode | K=3 TTS tokens | K=4 TTS tokens | K=6 TTS tokens | K=10 TTS tokens |
| --- | --- | --- | --- | --- |
| `tts_interleave` (`uncond` & `ref_only`, `init_sil=1`) | 80 ms raw PCM / **0 ms useful** | 240 ms raw PCM / **0 ms useful** | 400 ms raw PCM / **150 ms useful** | 880 ms raw PCM / **630–640 ms useful** |
| `tts_interleave_pair` (`eager` & `opt`, `init_sil=0`) | 80 ms raw PCM / **0 ms useful** | 240 ms raw PCM / **130 ms useful** | 400 ms raw PCM / **290 ms useful** | 880 ms raw PCM / **770–780 ms useful** |

### Candid findings, missing inputs, and open gates

1. **Incremental streaming verified:** `dots-studio/dots.tts-mf-2steps-stts` genuinely emits PCM and useful speech while later text is withheld for 500–1,500 ms before `finish_text()`.
2. **Initial silence vs useful speech:** Reporting first raw PCM (86–89 ms) hides 250 ms of initial silence in `tts_interleave`. Paired `tts_interleave_pair` cuts initial silence to 110 ms and emits useful speech by K=4 tokens, at the cost of ~58–63 ms warm prompt prefill per utterance (which can be optimized later by snapshotting the fixed-character post-prompt KV state).
3. **160 ms useful PCM target (`<= 250 ms` in `TRIALS.md`) is NOT YET MET:** Best warm total arrival was `314.8 ms` (`255.3 ms` from first token, `57.9 ms` pair prefill). Warm RTF (`0.401–0.530`) and isolated NVML process VRAM (`5,868–6,338 MiB <= 6,400 MiB`) are within isolated targets, though `--optimize` leaves only 62 MiB of TTS VRAM headroom and costs 62.7 s cold compile.
4. **Upstream tokenizer warning:** Transformers 5.2.0 warns that the checkpoint tokenizer was saved without `fix_mistral_regex=True`; check numbers, contractions, and punctuation readback during human audition.
5. **Missing inputs & open gates:**
   - Approved original fictional character voice prompt + exact transcript (e.g. from offline VoiceDesign audition against the approved R1 portrait still).
   - Blind human voice audition (sound-only and face+voice, 30 lines + six 60 s passages, 12 independent listeners per `docs/v3/TRIALS.md`).
   - Opus transport parity comparison (complete-text vs paced streaming vs browser Opus).
   - Matched sequential comparators (`Qwen/Qwen3-TTS-12Hz-1.7B-Base` control, `OpenMOSS-Team/MOSS-TTS-Realtime`).
   - Co-loaded GPU trace alongside live R1 portrait rendering, CPU LLM, streaming ASR, and Chromium browser.
