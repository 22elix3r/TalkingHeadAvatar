# FlashHead Pro Counterfactual Fork & Shifted-Boundary Trials

Offline single-GPU counterfactual and shifted-boundary probe CLI built strictly on top of `v3/flashhead` verified assets and runner helpers (no edits to `v3/flashhead`). Locked to **B master** (`v3/artifacts/expressive_b/master.wav`) and the **approved fictional adult portrait** (`v3/.local/r1/banana01/master-720.png`) only.

All generated clips, WAV slices, traces, validated events and reports are written under ignored local paths (`v3/artifacts/forks/`). Branch points are held strictly as in-memory snapshots with SHA-256 verification and zero untrusted serialization (`pickle` / `torch.save` / `torch.load` are not used).

## Environment setup (offline, serialized GPU)

Run from the repository root:

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=v3/.local/flashhead/.venv/bin/python
```

## 1. CPU-only plan inspection (no GPU, no model load)

Verify the B master + portrait SHA-256 pins, inspect exact 48 kHz sample cutoffs, donor ranges, theoretical vs measured `resample_poly(1, 3)` leakage bounds, and planned chunk counts before running on GPU:

```sh
python3 -m v3.forks.cli counterfactual --plan-only
python3 -m v3.forks.cli shifted --plan-only
```

## 2. Counterfactual fork trial (default bounded small probe)

Default small probe:
- Base seed `77`, alternate noise seed `1077`, raster `512`
- Branch saved after group `2` (`branch_frame = 56`, `t = 2.24 s`, sample `107,520`)
- Post-branch length `1` group (`frames [56, 84)`, `1.12 s`)
- Sample-accurate inside-group cutoff at offset `10` frames (`frame 66`, `t = 2.64 s`, sample `126,720`): `320 ms` pre-80ms-lead, `80 ms` permitted lead, `720 ms` post-cutoff
- `different_suffix` donor sliced from B master Line 2 starting at frame `191` (`t = 7.64 s`, sample `366,720`)
- Full crossed 3×2 speech × noise matrix plus `continue__matched_replay` executed LAST (checks both numerical determinism and zero cross-branch state contamination):
  1. `continue__matched`
  2. `controlled_stop__matched`
  3. `different_suffix__matched`
  4. `continue__alt_noise`
  5. `controlled_stop__alt_noise`
  6. `different_suffix__alt_noise`
  7. `continue__matched_replay`
- Total: `2` shared prefix chunks + `7 × 1` branch chunks = **9 chunks** (estimated ~51 s on RTX 4070 Ti SUPER; hard default cap `--max-total-chunks 32`).

```sh
flock v3/.gpu.lock "$py" -m v3.forks.cli counterfactual
```

### Extended counterfactual examples

Two seeds, two inside-group cutoffs (including a sub-frame non-multiple-of-3 sample offset), and two post-branch groups (`2 × (2 + 2 × 7 × 2) = 60` chunks; lift `--max-total-chunks` explicitly):

```sh
flock v3/.gpu.lock "$py" -m v3.forks.cli counterfactual \
  --out-dir v3/artifacts/forks/counterfactual_b_sweep \
  --seeds 42 77 \
  --cutoff-offset-samples 11520 26881 \
  --post-groups 2 \
  --max-total-chunks 64
```

Hard-zero stop (0-sample post-cutoff taper) and compact 5-arm mode (skipping `controlled_stop__alt_noise` and `different_suffix__alt_noise`):

```sh
flock v3/.gpu.lock "$py" -m v3.forks.cli counterfactual \
  --out-dir v3/artifacts/forks/counterfactual_b_hardstop \
  --stop-fade-samples 0 \
  --no-alt-speech-cross
```

## 3. Separate shifted-boundary test (B seed 77 frames 252–253)

Prepends deterministic leading 48 kHz digital silence (`offset × 1,920` samples), runs sequentially from shifted frame `0` honoring full accumulated motion/audio/RNG history, trims leading padding and trailing overhang, reindexes to aligned original B frames `[0, end_frame)`, and muxes with untrimmed original B master audio.

Default small probe:
- Seed `77`, offsets `0` (seam right at frame `252`) and `14` (half-group shift centering frames `252–253` at in-group indices `14–15`), `end_frame = 280` (full Groups `0–9` covering `[59, 76)` and `[252, 280)`).
- Total: `10 + 11 = 21` chunks (estimated ~2 min on RTX 4070 Ti SUPER; hard default cap `--max-total-chunks 40`).

```sh
flock v3/.gpu.lock "$py" -m v3.forks.cli shifted
```

### Extended shifted-boundary sweep

Four offsets (`0, 7, 14, 21`) through the complete 307-frame B master (`11 + 12 + 12 + 12 = 47` chunks):

```sh
flock v3/.gpu.lock "$py" -m v3.forks.cli shifted \
  --out-dir v3/artifacts/forks/shifted_b_77_full \
  --offsets 0 7 14 21 \
  --end-frame 307 \
  --max-total-chunks 48
```

## 4. Exported local artifacts and validation

Counterfactual output layout under `--out-dir`:
- `experiment.json` — provenance, plan, estimated vs measured summary, identical replay verification, and causality-zone raw RGB diffs
- `seed_<seed>_bg<g>/snapshot_provenance.json` — captured branch-point tensor/RNG/audio hashes and prefix timing
- `seed_<seed>_bg<g>/cutoff_s<sample>_f<frame>/cutoff_summary.json` — per-cutoff crossed matrix comparisons
- `.../<branch_id>/take.mp4` — native 25 Hz H.264 + 48 kHz AAC clip (`encoder_args` from `v3.flashhead.probe`)
- `.../<branch_id>/audio.wav` — exact 48 kHz mono WAV mux input
- `.../<branch_id>/trace.jsonl` and validated `events.jsonl` (25 Hz, 1,920-sample cadence)
- `.../<branch_id>/run.json` — full branch provenance, restore/post-run state checks, resampling leakage report (`estimated` vs `measured`), source intervals, timing and memory

Shifted-boundary output layout under `--out-dir`:
- `shifted_summary.json` — provenance, seam maps, aligned cross-offset RGB diffs, and seam-vs-interior step diagnostics
- `seed_<seed>_pad_<PP>/{take.mp4,audio.wav,trace.jsonl,events.jsonl,run.json}`

Re-validate any exported 25 Hz `trace.jsonl` / `events.jsonl` via `v3.eval.probe_trace` (1,920 samples per frame at 48 kHz):

```sh
python3 -m v3.eval.probe_trace --video-fps 25 v3/artifacts/forks/counterfactual_b_probe/seed_77_bg2/cutoff_s126720_f66/continue__matched/trace.jsonl
```

## 5. Synthetic CPU unit tests and lint

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest v3/tests/forks -ra
ruff check v3/forks v3/tests/forks
```

## Scope and limitations

- Offline 25 Hz teacher probe only; provides no live 30 Hz, encoder co-load, or browser interruption latency proof.
- `run.json` and `experiment.json` separate `estimated` bounds (FIR half-length, architectural receptive fields, memory ceiling, nominal chunk time) from `measured` values (actual 48 kHz/16 kHz diffs, hashes, chunk service times, sampled GPU memory, raw RGB diffs).
- Raw RGB diffs and temporal step deltas are engineering diagnostics only; perceptual review, head-local eye tracking, and landmark/blendshape analysis belong to separate verification passes.
