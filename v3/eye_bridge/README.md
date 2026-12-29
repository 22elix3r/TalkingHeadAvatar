# V3 Ocular-to-Eye-Surface Bridge (`v3/eye_bridge`)

Strict, fail-closed, pure-stdlib standalone CLI adapter converting native 25 Hz
`v3.ocular` JSONL tracks (`ocular_25hz.jsonl`) into `v3.eye_surface --mode external`
`GazeControlFrame` JSONL tracks against the frozen wire contracts at commit **`e755b40`**.

`v3/eye_bridge` performs **no media decode/encode, no rendering, no GPU execution,
no downloads**, and imports **no runtime internals** from `v3.ocular` or `v3.eye_surface`.

---

## Source-Verified Contract Mapping (`e755b40`)

Every correspondence below was verified directly from `v3/ocular/{contracts,geometry,observer,controller}.py`
and `v3/eye_surface/{contracts,geometry,gaze,renderer,pipeline}.py` at `e755b40`:

| Dimension | `v3.ocular` (Producer, `e755b40`) | `v3.eye_surface` (Consumer, `e755b40`) | Bridge Mapping & Invariant |
| --- | --- | --- | --- |
| Head-local 3D axes | `+X` subject-left / camera-right, `+Y` up, `+Z` toward camera | `+X` camera-right / subject-left, `+Y` up, `+Z` toward camera | **Identical axis orientation** (`< 2e-16` unit-vector diff). |
| Head-local 3D origin | **Eyeball midpoint** `(0, 0, 0)` (`eye_centers_head_m`: `(±ipd/2, 0, 0)`) | **Skull/nose template origin** (`calibration.json` eyeballs sit near `(±0.0325, +0.0213, +0.0223)` m) | **DO NOT forward `fixation_point_head_m`** (raw forwarding injects ~`+1.47°` downward pitch bias at 0.85 m). Emit angles only (`fixation_target_head_m=null`, `fixation_target_cam_m=null`). |
| Gaze unit & signs | `version_yaw_rad` (`+X`), `version_pitch_rad` (`-Y` down), `vergence_rad >= 0` (convergence), in **radians** | `yaw_deg` (`+X`), `pitch_deg` (`-Y` down), `vergence_deg >= 0` (`[0, 20]` schema, `[0, 8]` runtime clip), in **degrees** | Exact `math.degrees(...)` conversion, **zero sign flips**. Reject non-finite values, `vergence_deg` outside `[0, 20]`, or `|yaw| > 45°` / `|pitch| > 35°`. |
| Eye side naming | **Anatomical**: `right_eye` (MP `33/133/468`, `-X`), `left_eye` (MP `362/263/473`, `+X`) | **Image-side**: `image_left` (MP `33/133/468`, `-X`), `image_right` (MP `362/263/473`, `+X`) | **Swapped mapping**: `raw.right_*` → `image_left_occluded`; `raw.left_*` → `image_right_occluded`. |
| Cadence & 48 kHz clock | `cadence_hz=25`, `sample_rate_hz=48000`, `resample=null`, `[i*1920, (i+1)*1920)` | Native video frames `0..N-1` (`frame_sample_interval_for_fps(i, 25, 1, 48000)` = `[i*1920, (i+1)*1920)`) | Require `cadence_hz=25`, `resample=null`, contiguous `0..N-1` `outcome=="ok"` frames, exact `1920`-sample intervals. Filter `outcome=="rejected_stale_epoch"` audit lines. Reject `ocular_30hz.jsonl`, gaps, duplicates, or non-zero start. |
| Missing frame behavior | — | Omitted `frame_index` in `ext_map` **silently falls back to `analytic_gaze` with `enabled=True`** | Bridge emits **every** `frame_index` in `0..N-1`; untrusted/ungrounded frames emit explicit `enable_correction=false`, `yaw_deg=null`, `pitch_deg=null`, `confidence=0.0` (guaranteed passthrough under both fallback policies). |
| Output file suffix | — | `load_gaze_track()` switches JSONL vs JSON strictly by `.jsonl` suffix | Output path **must** end with `.jsonl`; written atomically via temp file + `os.replace`, `allow_nan=False`. |

---

## Fail-Closed Grounding, Confidence & Occlusion Rules

### 1. Rejecting all-rejected / ungrounded tracks (including current B77)

In `v3/ocular/controller.py` at `e755b40`, `OcularController` initializes `_gaze_initialized = False`,
`_version_yaw = 0.0`, `_version_pitch = 0.0`, `_vergence = 0.07526 rad` (`4.312°` at `0.85 m`), and
`_last_gaze_ctrl_conf = 1.0`. When gaze observations are rejected from frame 0 onward, `gaze_control_confidence`
still decays slowly from `0.986` down to a `0.30` floor even though no real gaze observation was ever ingested.

On `v3/artifacts/ocular/b_77_512/ocular_25hz.jsonl`, **307/307** frames have `gaze_observation_accepted=false`
(54 occluded, 253 smeared) and zero explicit fixation directives, yet `gaze_control_confidence` is `[0.300, 0.986]`.

To prevent silently overriding video with uninitialized neutral gaze:

- The bridge maintains causal per-segment grounding state:
  - Gaze becomes **grounded** only on a validated accepted iris observation (`gaze_observation_accepted=true` with
    at least one unoccluded, positive-confidence raw iris estimate) or an explicit 3D fixation directive
    (`active_directive_id != null`, `gaze_observation_accepted=false`, `gaze_held_through_occlusion=false`,
    `gaze_phase in ("fixation", "saccade")`, `gaze_control_confidence >= 0.999`).
  - `discontinuity=true` resets grounding unless the discontinuity frame itself is grounded.
  - Sustained tracking loss (`>= 1000 ms`, below `v3.ocular`'s `1200 ms` neutral-relaxation delay) clears grounding.
- Any frame before grounding, during tracking loss, past `--max-hold-ms` (default `1000 ms`), or below
  `--min-frame-confidence` (default `0.20`, matching `v3.eye_surface`'s `min_external_confidence`) emits
  fail-closed passthrough: `yaw_deg=null`, `pitch_deg=null`, `vergence_deg=1.5`, `confidence=0.0`,
  `enable_correction=false`.
- During grounded `OCCLUDED_HOLD` (such as pre-blink smeared frames 252–253 following clean open frames),
  confidence decays from the last grounded anchor via `last_anchor_conf * exp(-hold_decay_rate_s * age_s)`
  (capped by `ocular.gaze_control_confidence` and **without** `v3.ocular`'s `0.30` floor) and expires cleanly
  after `--max-hold-ms`.
- If the entire track has fewer than `--min-accepted-gaze-frames` (default `1`) grounded anchors, below
  `--min-accepted-gaze-fraction`, or yields `0` renderable frames (active with at least one unoccluded eye),
  the bridge raises `UngroundedTrackError`, exits with status **`2`**, writes **no output gaze file**,
  and records structured rejection diagnostics to `--report` if requested.

### 2. Per-eye occlusion semantics

- **`--occlusion-policy pupil_occluded` (default, fail-closed):**
  - `image_left_occluded = true` if `raw.right_iris_occluded` or right-eye landmarks were lost (`right_aperture_norm is null` or `right_lid_edge_confidence <= 0`); else `null`.
  - `image_right_occluded = true` if `raw.left_iris_occluded` or left-eye landmarks were lost; else `null`.
  - Open smeared frames (e.g., pre-blink smear where `raw.*_iris_occluded == false`, `raw.*_iris_smeared == true`,
    `corrected.gaze_held_through_occlusion == true`) keep `image_*_occluded = null`, allowing `v3.eye_surface`
    to repair those irises using the held grounded fixation.
  - Unoccluded eyes emit `null` (never `false`) because `v3.ocular` has no foreign-object occluder detector;
    `null` preserves `v3.eye_surface`'s own gamut-based hand/hair/glasses occluder protection.
- **`--occlusion-policy lost_only` (opt-in):**
  - Only sets `image_*_occluded = true` on landmark loss, deferring lid-narrowing attenuation to
    `v3.eye_surface`'s own eyelid spline aperture ramp (`0.085..0.18`).

---

## Commands

Run all commands from the repository root.

### 1. Dry-run gate check (e.g., verifying B77 fails closed)

```sh
python3 -m v3.eye_bridge \
  --input v3/artifacts/ocular/b_77_512/ocular_25hz.jsonl \
  --run-json v3/artifacts/flashhead/b_77_512/run.json \
  --check-only
```

Expected exit code on current B77: **`2`** (`ungrounded_track_error`, `0/307` accepted gaze observations).

### 2. Convert a grounded 25 Hz ocular track for `v3.eye_surface --mode external`

```sh
python3 -m v3.eye_bridge \
  --input path/to/ocular_25hz.jsonl \
  --run-json path/to/take/run.json \
  --expected-character-revision banana01-gemini-v1 \
  --output path/to/gaze_track.jsonl \
  --report path/to/bridge_report.json
```

### 3. Downstream `v3.eye_surface --mode external` invocation (parent verification)

Pass `--external-fallback passthrough_below_threshold` when you want `v3.eye_surface` to follow the
bridged external angles directly without blending back its own analytic gaze on frames with `confidence < 0.999`:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.eye_surface correct \
  --input path/to/take.mp4 \
  --output path/to/corrected_external.mp4 \
  --out-dir path/to/eye_surface_external \
  --mode external \
  --external-fallback passthrough_below_threshold \
  --gaze-track path/to/gaze_track.jsonl \
  --dump-frames 59-75,250-255
```

### 4. Focused CPU tests and lint

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m pytest v3/tests/eye_bridge -ra
ruff check v3/eye_bridge v3/tests/eye_bridge
```

---

## Unresolved Limitations

1. **No eyelid / stall-recovery transfer:** `v3.eye_surface`'s `GazeControlFrame` at `e755b40` carries
   gaze and per-eye occlusion only; it cannot reopen closed eyelids or apply `v3.ocular`'s false-stall
   recovery (`stall_corrected`) or directed sustained closures (`directed_sustained_closure`). Counts of
   untransferred eyelid controls are surfaced in `bridge_report.json["dropped_controls"]`.
2. **Uncalibrated vs. calibrated eyeball-center offset:** `v3.ocular` assumes a canonical eyeball
   (`R=12 mm`, setback `4 mm`, `y_offset=0`), while `v3.eye_surface` calibrates character-specific 3D
   eyeball centers (`~9.2 mm` behind canthus midpoint; on B77 calibrated neutral gaze is `(+2.37°, -10.52°)`).
   Even once `v3.ocular` emits accepted tracks, a constant character-specific angular offset may exist
   unless both modules share a neutral reference calibration. The bridge intentionally does not guess or
   fabricate this offset.
3. **Current B77 track cannot be converted:** `v3/artifacts/ocular/b_77_512/ocular_25hz.jsonl` rejects
   all 307/307 gaze observations. Bridging B77 requires upstream observer/calibration fixes in `v3.ocular`.
4. **Lid-pupil occlusion vs. foreign-object occlusion:** `v3.ocular` does not detect hands/hair/glasses,
   and its pupil-occlusion gate (`aperture_norm < 0.048` of outer canthus span, ~`0.16` of eye width) is
   wider than `v3.eye_surface`'s closed-lid cutoff (`0.085` of eye width). Under default `pupil_occluded`
   policy, `v3.eye_surface` records `passthrough_external_occluded` (`external_occlusion_fraction=1.0`)
   for lid-occluded eyes rather than smoothly attenuating down to `0.085`.
5. **Minor binocular kinematic differences:** `v3.ocular` solves exact 3D fixation ray intersections
   (small oblique left/right pitch asymmetry, max `0.15°` yaw / `0.88°` pitch across `±32° × ±24° × 8°`)
   with `Ry(yaw) @ Rx(pitch)` rotations and max vergence `0.140 rad` (`8.021°`), whereas `v3.eye_surface`
   uses symmetric `yaw ± vergence/2` with shared `pitch`, Listing's-law zero-torsion rotations, and an
   `8.0°` runtime vergence clip (excess frames are counted in `angle_bounds_stats`).
6. **Native 25 Hz only:** `ocular_30hz.jsonl` resampled tracks are rejected; `v3.eye_surface` operates
   directly on native decoded video frames (`0..N-1`).
7. **Consumer `--external-fallback` default:** `v3.eye_surface` defaults to `analytic_blend`, which
   blends `confidence * external + (1 - confidence) * analytic` whenever `confidence < 0.999`. Use
   `--external-fallback passthrough_below_threshold` for unblended external control.
