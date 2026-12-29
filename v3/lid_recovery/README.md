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
  - Optional 1–2 frame post-stall reopening tail settle (`--no-post-stall-settle` to disable)
    only activates immediately after an accepted reconstructed stall when raw lids are still
    monotonically reopening (`observed_lid_phase="reopening"`, `cor_lid_phase="open"`).
- **Smooth single-trajectory binocular donors:**
  - Both eyes always come from the same donor frame.
  - Open-plateau donors require unoccluded, un-smeared, accepted-gaze, sharp binocular frames;
    reopening-ramp frames match real transitional reopening frames with monotonic closure ordering.
  - Viterbi DP minimizes decomposed pose, blink-phase/closure, gaze, expression, non-lid
    periocular lighting, and rigid-anchor geometry costs while strongly preferring one contiguous
    donor sequence (`d, d+1, d+2, ...`) with entry/exit continuity.
- **Stable-anchor periocular geometry & brow/cheek protection:**
  - Fits Huber-IRLS rigid upper-face skull anchors (4 canthi + nasal bridge/dorsum, strictly
    excluding moving lids, brows, cheeks, and jaw) and per-eye canthus-locked affines so closed
    target lids cannot flatten or drift reconstructed eyes.
  - Enforces hard geometric exclusion masks over eyebrows, cheeks, and nasal midline; checks for
    brow/cheek intrusion into the visible donor aperture.
- **Anti-ghosting & seamless linear-light compositing:**
  - Core mask (warped donor lid envelope + target closed lash seam) is locked at `alpha=1.0` so
    closed lashes never ghost through open eyes.
  - Bounded spatially-varying linear-light photometric gain fitted on the non-lid periocular skin
    ring, temporally smoothed across the stall span, followed by screened harmonic (Poisson
    membrane) seamless boundary matching and C² feathering strictly inside the safe orbital mask.
  - Atomic span-level fail-closed refusal: if any frame in a stall fails match confidence,
    geometry, brow/cheek, or seam photometric checks, the entire stall passes through unmodified.
- **Pre-encode invariants & lossless audio copy:**
  - Asserts `0` changed pixels outside the periocular mask, `0` changed pixels in brow/cheek
    zones, and `0` changed pixels on unaffected, protected, and refused frames prior to encoding.
  - Copies source audio losslessly (`-c:a copy`), preserves frame rate and video timescale, and
    verifies source vs. output audio packet SHA-256 parity.

---

## Invocation (Parent Verification on B77)

Run all commands from the repository root (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, CPU-only).

### 1. Dry-run alignment + donor trajectory plan (no video encode)

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.lid_recovery plan \
  --input v3/artifacts/flashhead/b_77_512/take.mp4 \
  --ocular-trace v3/artifacts/ocular/b_77_512_recovered/ocular_25hz.jsonl \
  --run-json v3/artifacts/flashhead/b_77_512/run.json \
  --out-dir v3/artifacts/lid_recovery/b_77_512_plan
```

### 2. Full offline render + inspection strips & stall contact sheets

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.lid_recovery recover \
  --input v3/artifacts/flashhead/b_77_512/take.mp4 \
  --ocular-trace v3/artifacts/ocular/b_77_512_recovered/ocular_25hz.jsonl \
  --run-json v3/artifacts/flashhead/b_77_512/run.json \
  --output v3/artifacts/lid_recovery/b_77_512/corrected.mp4 \
  --out-dir v3/artifacts/lid_recovery/b_77_512 \
  --dump-frames auto
```

Pass explicit frame ranges if desired (e.g., `--dump-frames 58-78,252-266`) or
`--no-post-stall-settle` to restrict modification strictly to `stall_corrected=true` frames.

### 3. Inspect run summary (donor IDs, confidences, refusals, invariants, audio parity)

```sh
python3 -m v3.lid_recovery inspect v3/artifacts/lid_recovery/b_77_512
```

### 4. Focused synthetic CPU regression tests & lint

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m pytest v3/tests/lid_recovery -ra
ruff check v3/lid_recovery v3/tests/lid_recovery
```

---

## Outputs

- `corrected.mp4`: H.264 output preserving source 25 Hz frame rate, timescale, dimensions, and
  bit-exact copied audio stream.
- `diagnostics.json`: alignment validation, audio stream SHA-256 parity, pre-encode invariants,
  raw vs. controller vs. reconstructed longest near-closed run (ms), per-stall donor IDs,
  segments/jumps, confidences, refusal reasons, and limitations.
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
