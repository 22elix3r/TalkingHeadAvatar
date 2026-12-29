# V3 Offline Same-Take Donor Eyelid Recovery (`v3/lid_recovery`)

Experimental CPU-only offline CLI that renders corrected blink timing on a completed V3 take
directly from the original video (`take.mp4`) and native 25 Hz `v3.ocular` trace (`ocular_25hz.jsonl`).

`v3/eye_bridge` drops eyelid controls because `v3.eye_surface` accepts gaze/occlusion only.
`v3/lid_recovery` consumes `ocular_25hz.jsonl` directly, detects false-stall spans purely from
the trace (zero hardcoded frame indices), reconstructs eye visibility using matched real open and
transitional binocular donor trajectories from the **same take**, and refuses uncertain matches
fail-closed with structured diagnostics.

---

## Key Invariants

- **Direct native trace alignment:** validates `schema_version=1`, `cadence_hz=25`, `resample=null`,
  48 kHz half-open `[i*1920, (i+1)*1920)` intervals, monotonic sequences, non-regressing epochs,
  video frame count & rational FPS parity, and optional `run.json` (`run`, `frames`, `fps`,
  `raster_size`, `padded_samples`). Stale-epoch audit lines (`outcome="rejected_stale_epoch"`) are
  filtered cleanly.
- **Strict protection (zero hardcoded indices):**
  - Directed sustained closures (`directed_sustained_closure=true` or
    `closure_classification="directed_sustained"`), expressive closures
    (`observed_expressive`, `sustained_expressive`, or `expressive_closure_score >= threshold`),
    and all unflagged normal blinks (`stall_corrected=false`) are guaranteed **bit-exact
    passthrough pre-encode**.
  - Bounded adaptive post-stall reopening settling (`--no-post-stall-settle` to disable,
    `--legacy-post-stall-settle` for v1 fixed 1–2 frame behavior, `--max-post-stall-settle-frames`
    default `5`) extends **only along the same reopening** after an accepted stall until the first
    stable naturally reopened frame, aborting immediately on any re-closure onset, spontaneous
    blink, directed closure, or expressive closure.
- **Seam-aware smooth single-trajectory binocular donors & bounded retries:**
  - Both eyes always come from the same donor frame.
  - Open-plateau donors require unoccluded, un-smeared, accepted-gaze, sharp binocular frames;
    reopening-ramp frames match real transitional reopening frames with monotonic closure ordering.
  - Viterbi DP minimizes decomposed pose, blink-phase/closure, gaze, expression, non-lid
    periocular lighting, rigid-anchor geometry, and **actual harmonized per-eye seam ring MAE/p95**
    costs while strongly preferring one contiguous donor sequence (`d, d+1, d+2, ...`) whose exit
    aperture, closure, gaze, and reopening velocity match the first stable naturally reopened
    return frame (avoiding secondary lid dips).
  - Strict color limits (`max_seam_ring_mae_u8=14.5`, `max_seam_ring_p95_u8=32.0`) and brow/cheek
    occlusion protections remain preserved by default. If span-level compositing rejects a planned
    trajectory (e.g., after per-segment temporal gain smoothing), the pipeline logs the exact worst
    frame, donor, eye, MAE, and p95, excludes failing pairs/segments, and retries up to
    `--max-trajectory-retries` (default `5`) bounded alternate coherent donor trajectories before
    failing closed.
- **Stable-anchor periocular geometry & brow/cheek protection:**
  - Fits Huber-IRLS rigid upper-face skull anchors (4 canthi + nasal bridge/dorsum, strictly
    excluding moving lids, brows, cheeks, and jaw) and per-eye canthus-locked affines so closed
    target lids cannot flatten or drift reconstructed eyes.
  - Enforces hard geometric exclusion masks over eyebrows, cheeks, and nasal midline; checks for
    brow/cheek intrusion into the visible donor aperture.
- **Anti-ghosting, anti-double-iris & seamless linear-light compositing:**
  - Core mask (warped donor lid envelope + target closed lash seam + target visible eye aperture)
    is strictly locked at `alpha=1.0` so closed lashes never ghost through open eyes and settling
    frames never crossfade double irises.
  - Bounded spatially-varying linear-light photometric gain fitted on the non-lid periocular skin
    ring, temporally smoothed per contiguous donor segment (preventing exposure bleed across donor
    jumps), followed by screened harmonic (Poisson membrane) seamless boundary matching and C²
    feathering strictly inside the safe orbital mask.
  - Atomic span-level fail-closed refusal: if every bounded trajectory attempt fails match
    confidence, geometry, brow/cheek, or strict seam photometric checks, the entire stall passes
    through unmodified while still logging worst frame/eye MAE and p95 diagnostics.
- **Pre-encode invariants & lossless audio copy:**
  - Asserts `0` changed pixels outside the periocular mask, `0` changed pixels in brow/cheek
    zones, and `0` changed pixels on unaffected, protected, and refused frames prior to encoding.
  - Copies source audio losslessly (`-c:a copy`), preserves frame rate and video timescale, and
    verifies source vs. output audio packet SHA-256 parity.

---

## Invocation (Parent Verification on B77)

Run all commands from the repository root (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, CPU-only).

### 1. Dry-run alignment + seam-aware donor trajectory plan & verification (no video encode)

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.lid_recovery plan \
  --input v3/artifacts/flashhead/b_77_512/take.mp4 \
  --ocular-trace v3/artifacts/ocular/b_77_512_recovered/ocular_25hz.jsonl \
  --run-json v3/artifacts/flashhead/b_77_512/run.json \
  --out-dir v3/artifacts/lid_recovery/b_77_512_v2_plan
```

### 2. Full offline render with strict default color limits + inspection strips & contact sheets

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.lid_recovery recover \
  --input v3/artifacts/flashhead/b_77_512/take.mp4 \
  --ocular-trace v3/artifacts/ocular/b_77_512_recovered/ocular_25hz.jsonl \
  --run-json v3/artifacts/flashhead/b_77_512/run.json \
  --output v3/artifacts/lid_recovery/b_77_512_v2/corrected.mp4 \
  --out-dir v3/artifacts/lid_recovery/b_77_512_v2 \
  --dump-frames auto
```

### 3. Reproducing the 8034053 v1 baseline (strict or explicit diagnostic seam limits)

```sh
# Exact 8034053 v1 baseline with strict defaults (MAE <= 14.5, p95 <= 32.0):
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.lid_recovery recover \
  --baseline-v1 \
  --input v3/artifacts/flashhead/b_77_512/take.mp4 \
  --ocular-trace v3/artifacts/ocular/b_77_512_recovered/ocular_25hz.jsonl \
  --run-json v3/artifacts/flashhead/b_77_512/run.json \
  --output v3/artifacts/lid_recovery/b_77_512_baseline/corrected.mp4 \
  --out-dir v3/artifacts/lid_recovery/b_77_512_baseline \
  --dump-frames auto

# Optional diagnostic seam-limit sweep (explicit CLI flags; defaults stay strict 14.5 / 32.0):
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.lid_recovery recover \
  --max-seam-ring-mae 22.0 --max-seam-ring-p95 80.0 \
  --input v3/artifacts/flashhead/b_77_512/take.mp4 \
  --ocular-trace v3/artifacts/ocular/b_77_512_recovered/ocular_25hz.jsonl \
  --run-json v3/artifacts/flashhead/b_77_512/run.json \
  --output v3/artifacts/lid_recovery/b_77_512_v2_diag/corrected.mp4 \
  --out-dir v3/artifacts/lid_recovery/b_77_512_v2_diag \
  --dump-frames auto
```

### CLI Options Reference

| Flag | Default | Purpose |
| --- | --- | --- |
| `--baseline-v1` | off | Reproduces the 8034053 v1 baseline (`--no-seam-aware-selection`, `--max-trajectory-retries 0`, `--legacy-post-stall-settle`, `--max-post-stall-settle-frames 2`, `--no-per-segment-gain-smooth`). Explicit flags override this preset. |
| `--no-seam-aware-selection` | off | Disables actual harmonized per-eye seam MAE/p95 scoring during donor selection. |
| `--seam-eval-max-per-frame N` | `256` | Caps eligible donors per target frame evaluated for per-eye harmonized seam metrics. |
| `--max-trajectory-retries N` | `5` | Bounded alternate coherent donor trajectory retries if span compositing rejects a trajectory (`0` disables retries). |
| `--no-per-segment-gain-smooth` | off | Reverts temporal gain smoothing from per-contiguous-segment to whole-span smoothing. |
| `--max-seam-ring-mae F` | `14.5` | Strict per-eye harmonized skin-ring MAE limit in uint8 (explicit diagnostic override). |
| `--max-seam-ring-p95 F` | `32.0` | Strict per-eye harmonized skin-ring p95 limit in uint8 (explicit diagnostic override). |
| `--no-post-stall-settle` | off | Restricts edits strictly to `stall_corrected=true` core frames. |
| `--legacy-post-stall-settle` | off | Disables adaptive settling and exit aperture/velocity matching (reverts to v1 fixed 1–2 frame settle). |
| `--max-post-stall-settle-frames N` | `5` | Bounded cap on adaptive post-stall reopening settle frames (`2` under `--baseline-v1`). |
| `--dump-frames SPEC` | off | `auto` or comma-separated frame indices/ranges (e.g. `58-82,252-270`). |

### 4. Inspect run summary (donor IDs, worst MAE/p95 frame & eye, retries, exit continuity, audio parity)

```sh
python3 -m v3.lid_recovery inspect v3/artifacts/lid_recovery/b_77_512_v2
```

### 5. Focused synthetic CPU regression tests & lint

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m pytest v3/tests/lid_recovery -ra
ruff check v3/lid_recovery v3/tests/lid_recovery
```

---

## Outputs

- `corrected.mp4`: H.264 output preserving source 25 Hz frame rate, timescale, dimensions, and
  bit-exact copied audio stream.
- `diagnostics.json`: alignment validation, config, audio stream SHA-256 parity, pre-encode
  invariants, raw vs. controller vs. reconstructed longest near-closed run (ms), per-stall donor
  IDs, segments/jumps, confidences, worst harmonized seam MAE/p95 frame & eye (even on refusal),
  bounded trajectory retry history, exit aperture/velocity continuity metrics, refusal reasons,
  and limitations.
- `donor_plan.json`: donor pool statistics and per-frame unary match breakdowns.
- `frames.jsonl`: per-frame 48 kHz presentation interval, status, donor ID, confidence, closures,
  and pre-encode changed pixel counts.
- `inspection/frame_XXXX_<status>.png` & `inspection/stall_XX_contact_sheet.png`: side-by-side
  full-frame, zoomed binocular periocular crops (`src | donor | out | 8x diff | mask+anchors`),
  and temporal filmstrips when `--dump-frames` is specified.

---

## Limitations

1. Offline experimental post-process over a completed take; not a live streaming renderer and
   provides no GPU latency or live browser playback evidence.
2. Depends strictly on same-take matched binocular donor sequences; stalls lacking compatible
   pose, expression, lighting, gaze, or transitional reopening donors are refused fail-closed.
3. Uses 2D rigid upper-face skull and canthus anchors outside moving lids; large out-of-plane
   rotations (`>6.5°`) or foreign occluders over the orbital ring are rejected rather than
   extrapolated.
4. Pre-encode pixel invariants hold bit-for-bit prior to H.264 encoding; lossy video encoding
   introduces normal codec quantization downstream.
5. Synthetic CPU tests verify contracts, alignment, geometry, planning, refusals, and invariants
   only; real-take visual acceptance requires human inspection of rendered media and strips.
