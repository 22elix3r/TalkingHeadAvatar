# Phase A Gaussian vs LivePortrait comparison harness

29 December 2026 · V3 R1 Phase A review · [FlexAvatar++ trial](FLEXAVATAR.md) · [Gaussian decision](GAUSSIAN_DECISION.md) · [Trial rules](TRIALS.md) · [Manifest](../../v3/character/manifest.json)

[`v3/bench/gaussian_review.py`](../../v3/bench/gaussian_review.py) is a CPU-friendly independent comparison harness for Phase A of the 3D Gaussian head trial against the approved `banana01-gemini-v1` fictional portrait (`v3/.local/r1/banana01/master-720.png`). It validates candidates following the shared 25-cell artifact convention, generates the genuine matching LivePortrait baseline under `v3/artifacts/gaussian/liveportrait`, runs yaw/framing/mouth/eye and fixed-expression turn diagnostics on valid frames, and exports both labeled inspection sheets and strictly anonymized blind comparison packs.

**No visual quality gate is passed here.** Landmark checks, framing ratios, and inner-mouth luminance measurements are engineering diagnostics only. Final selection requires human blind inspection of all Phase A candidates at call size and zoomed crops.

## Shared artifact convention

Each candidate resides at `v3/artifacts/gaussian/<id>/` (for example `liveportrait`, `uika`, `flex1`, or explicit ablation variants such as `uika_cached`, `flex1_fitted`, `uika_multiview`):

- **25-cell grid:** `grid/{neutral,blink,seal,open,round}/yaw_{-12,-06,+00,+06,+12}.png` using `f"yaw_{yaw:+03d}.png"`.
- **Pixel contract:** `512×512` square sRGB uint8 straight-alpha RGBA PNGs with consistent camera and framing. Do not invent fake static masks or unobserved poses. Renderers without a native per-frame alpha channel (LivePortrait) store uniform `alpha = 255` and disclose that honestly in `run.json`.
- **Pose convention:** `yaw_positive = "subject_left_camera_right"` (at `+12°` the face turns toward camera-right; at `-12°` toward camera-left), `pitch_positive = "chin_down"`, `roll_positive = "clockwise_in_image"`, rotation applied once.
- **Required metadata (`run.json`):** `backend`, `revision`, `character_revision`, `dimensions`, `pose_convention`, `frame_count`, `limitations`, and `timing_boundaries`. Optional view-input provenance fields (`input_view_mode`, `view_count`, `synthesized_reference_views_used`) distinguish the single-view approved frontal still from optional multi-view reference ablations (such as user-authorized Nano Banana angle references).
- **Optional motion & calibrated ground truth:**
  - `turn.mp4` (and optional `turn_meta.json`): fixed-expression smooth yaw sweep for apparent-motion and temporal-jitter diagnostics.
  - `turn_anchors.json`: optional calibrated camera intrinsics (`fx, fy, cx, cy` or `K`, `convention` in `{"opencv", "opengl"}`), canonical 3D head-space anchors (`anchors_3d_head`), and per-frame rigid transforms (`R_head_to_cam, t_head_to_cam` or composed `R_head_to_world, t_head_to_world, R_world_to_cam, t_world_to_cam`) for calibrated 3D slip reprojection.
  - `turn_inverse_camera.mp4`: optional matched inverse-camera turn clip to measure covariance/edge divergence against rigid head rotation (`docs/v3/GAUSSIAN_DECISION.md` §Source-level checks #5).
  - `take.mp4`: optional spoken take clip (recorded in provenance; never mislabeled as a fixed-expression turn).

## Measurement boundaries

1. **Strictly CPU MediaPipe analysis.** `MediaPipeFaceAnalyzer` verifies the pinned `v3/.local/r1/portrait-tools/face_landmarker.task` SHA-256 (`64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`), uses `Delegate.CPU`, and selects Mesa `llvmpipe` software EGL when available so CPU reviews stay off the NVIDIA GPU. Before detection, straight-alpha RGBA crops are composited in linear light over the approved `plate-720.png` 512² crop (or neutral gray if unavailable) so arbitrary transparent RGB background values cannot corrupt detection.
2. **No silent imputation on detection failures.** Missing faces (`num_faces == 0`), multiple faces (`num_faces > 1`), corrupt PNGs, wrong dimensions/channels, and all-zero alpha frames are logged in `detection_failures` or `invalid_cells` and excluded from averages, slopes, and adjacent-frame jitter.
3. **Yaw sign & camera checks.** MediaPipe `facial_transformation_matrixes` are mapped to V3 Euler signs (`yaw = +xyz[1]`, `pitch = +xyz[0]`, `roll = -xyz[2]`, empirically verified on `v3/artifacts/r1/rotation_final`). Both estimated yaw and geometric `nose_dx = (nose_x - eye_mid_x) / eye_span` are checked for sign, gain, span, monotonicity, and cross-coupling; inverted signs, flat spans, non-monotonic jumps, and pose-vs-landmark sign conflicts are flagged separately.
4. **Alpha and mask honesty.** Candidates with non-opaque alpha are checked for static/fake masks across `-12°` vs `+12°` neutral views and for accidentally premultiplied straight-alpha exports. Native opaque RGB (`alpha == 255`) is labeled `opaque_full_crop_no_predicted_matte` rather than treated as a fake mask.
5. **Apparent 2D motion vs measured 3D slip.**
   - **2D apparent motion (`apparent_motion_2d`):** computed on every valid `turn.mp4` and grid row (mouth gap/width constancy, `cos(yaw)`-adjusted width, 2D relative lip-corner shift vs eye midpoint/nose/chin, adjacent-frame jitter). Because 2D measurements include rigid perspective foreshortening and 3D nose parallax, they **cannot** separate perspective change from non-rigid lip slip.
   - **Calibrated 3D anchor reprojection (`calibrated_anchor_reprojection`):** computed **only** when `turn_anchors.json` supplies calibrated camera intrinsics, rigid head poses, and 3D head-space anchors. Frontal observed landmarks are back-projected onto known frontal anchor depths (`z0`) and rigidly reprojected through each frame's transform; pure rigid perspective turns produce `< 1e-4 px` measured slip regardless of foreshortening, isolating true non-rigid slip plus landmark localization noise. When ground truth is absent, `available` is `false` with an explicit reason and zero fabricated slip numbers.
6. **Blind output privacy.** All unblinded reports, `condition_key.json`, `missing_inputs.md`, and labeled contact sheets live under `<out-dir>/private/`. Strictly anonymized grids, independently row-shuffled grouped expression panels, zoomed eye/mouth panels, `README.md`, and `rating_sheet.csv` live under `<out-dir>/blind/`. `verify_blind_output_privacy` audits every blind path, text file, and raw PNG chunk stream, rejecting any backend/candidate/revision/view-mode/path token or `tEXt`/`zTXt`/`iTXt`/`eXIf`/`tIME` metadata chunk.

## Current local run status (29 December 2026)

### Input availability

| Candidate | Status | Valid grid cells | `run.json` | Input view mode | `turn.mp4` | Calibrated 3D anchors |
| --- | --- | ---: | --- | --- | --- | --- |
| `liveportrait` | `complete_valid` | 25/25 | present | `single_view_approved_frontal_still` | yes (91 frames @ 30 fps) | no (2D image-space warper) |
| `uika` | `complete_valid` | 25/25 | present | single frontal still | yes | no |
| `flex1` | `complete_valid` | 25/25 | present | single frontal still | yes | no |

Gates: `phase_a_all_candidates_present = READY_FOR_HUMAN_BLIND_REVIEW`, `human_visual_gate = OPEN_REQUIRES_HUMAN_BLIND_REVIEW`, `blind_privacy_hygiene = PASS` (`13` blind PNGs and `2` text files audited, `0` issues).

The integrated rerun found 75 valid cells. Neutral estimated yaw spans were 16.04° for LivePortrait, 17.86° for FLEX-1 and 23.18° for UIKA. Gaussian eye spans were about 81% and 79% of the reference respectively. Account for this scale difference when reviewing the native grids. No calibrated 3D anchor tracks were supplied, so absolute lip drift remains unverified.

### Genuine LivePortrait baseline measurements (`v3/artifacts/gaussian/liveportrait`)

Generated with `v3/character/manifest.json` (`banana01-gemini-v1`, SHA-256 `f8439a5ad4d1db38f0e5a1363b2ee350152cf57dfda0202aba628ba3f8ced25c`), the five pinned `KwaiVGI/LivePortrait` weights (`82a4fa6735ca58432b6ce39301b4b9ee066dea47`), and the verified `directed_basis` calibration (`basis-5931515d668a6010`) under `flock v3/.gpu.lock`:

- **Timing boundary (isolated 512×512 GPU `render_state` only, uncompiled FP16; excludes 720p composition, NVENC pacing, TTS co-load, LiveKit, and browser playout):** source feature extraction `273.87 ms`; 25-cell grid render p50 `34.86 ms`, p95 `36.37 ms`, max `95.15 ms` (cold first call); 91-frame turn render p50 `33.38 ms`, p95 `36.11 ms`, max `36.94 ms`; CUDA peak allocated `992.44 MiB`, reserved `1,212.0 MiB`.
- **Detections & alpha:** 25/25 valid grid detections and 91/91 valid turn detections (0 failures); alpha mode `opaque_full_crop_no_predicted_matte` (`alpha = 255`, no fake mask).
- **Framing vs approved `master-720.png` 512² crop:** reference `eye_span = 185.71 px`, `face_height = 326.52 px`, `eye_midpoint = [256.68, 249.10]`; LivePortrait neutral `+00` measured `eye_span = 186.07 px` (ratio `1.0019`), `face_height = 327.85 px` (ratio `1.0041`), `eye_midpoint = [257.04, 247.02]` (`2.11 px` offset), max cross-expression center shift `8.39 px`, 0 clipped cells.
- **Yaw sign convention (`subject_left_camera_right`):** all 5 expression rows reported `status = ok`. On `neutral`, commanded `[-12, -6, 0, +6, +12]` produced MediaPipe yaw `[-9.17°, -4.75°, -0.97°, +3.12°, +6.87°]` (slope `0.6656`, realized span `16.04°`), `nose_dx_norm = [-0.1059, -0.0433, -0.0084, +0.0316, +0.0827]`, max pitch coupling `1.93°`, max roll coupling `0.60°`.
- **Directional expression semantics (proxies only, not a quality pass):**
  - `blink_vs_neutral`: `observed_expected_direction` — mean lid closure `90.9%` (min `89.5%`), max oral gap leakage `0.0021` eye spans, mean blink lid asymmetry `0.2405`.
  - `seal_vs_neutral`: `observed_expected_direction` — max inner lip gap `0.0029` (mean `0.0022`), mean outer mouth height delta `-0.0339` (compression), max eye lid leakage `0.0024`.
  - `open_vs_neutral_and_seal`: `observed_expected_direction` — mean inner lip gap `0.1334` (min increase vs seal `0.1259`), mean outer mouth height gain `+0.1274`. At `open/+00`, inner-mouth luminance proxy recorded `p90 = 101.5`, `p10 = 18.4`, `upper_half_bright_fraction_gt145 = 0.0` (consistent with visually soft, shadowed hallucinated upper teeth from the closed-lip source).
  - `round_vs_neutral_and_open`: `observed_expected_direction` — mean mouth width ratio `0.6338` vs neutral (`0.6857` vs open), mean mouth aspect ratio gain `+0.4967`.
- **Fixed-expression `turn.mp4` (91 frames, neutral `0 → +12 → 0 → -12 → 0`):**
  - `apparent_motion_2d`: MediaPipe yaw `p95 − p05 = 15.81°`, inner lip gap mean `0.0017` (`p95 − p05 = 0.0019`), apparent mouth width `p95 − p05 = 0.0235` (`cos(yaw)`-adjusted `0.0284`), lid aperture `p95 − p05 = 0.0070`. Relative 2D lip-corner shift vs frontal p95 was `2.76 px` relative to eye midpoint, `2.78 px` relative to chin, and `17.11 px` relative to nose tip (showing 3D nose-tip parallax during rotation). Adjacent-frame lip-corner delta p95 was `3.03 px` (max `3.22 px`).
  - `calibrated_anchor_reprojection`: `available = false` (no 3D rigid mesh/camera ground truth for LivePortrait).

### Local artifacts (gitignored)

- Baseline candidate: `v3/artifacts/gaussian/liveportrait/` (`grid/*/*.png`, `run.json`, `turn.mp4`, `turn_meta.json`)
- Unblinded review outputs: `v3/artifacts/gaussian/review/private/` (`report.json`, `missing_inputs.md`, `condition_key.json`, `contact_sheets/`)
- Anonymized blind review pack: `v3/artifacts/gaussian/review/blind/` (`README.md`, `rating_sheet.csv`, `grids/`, `grouped_by_expression/`, `zoomed_crops/`)

## Reproduce

Run from the repository root. Keep GPU jobs serialized with `flock v3/.gpu.lock`; the review harness and tests run strictly on CPU.

```sh
# 1. Scoped offline CPU tests and linter
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m pytest -ra v3/tests/gaussian_review
ruff check v3/bench/gaussian_review.py v3/tests/gaussian_review

# 2. Generate the genuine 25-cell LivePortrait baseline (GPU serialized)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 flock v3/.gpu.lock \
  python3 -m v3.bench.gaussian_review generate-liveportrait \
  --out-dir v3/artifacts/gaussian/liveportrait

# 3. Run the CPU comparison harness across all available grids under v3/artifacts/gaussian/
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m v3.bench.gaussian_review review \
  --gaussian-root v3/artifacts/gaussian \
  --out-dir v3/artifacts/gaussian/review

# 4. Standalone blind pack privacy audit
python3 -m v3.bench.gaussian_review check-privacy v3/artifacts/gaussian/review/blind
```

Once `v3/artifacts/gaussian/uika` and `v3/artifacts/gaussian/flex1` (and any optional multi-view ablations) are populated in the shared convention, re-run step 3 to refresh `private/report.json`, cross-candidate contact sheets, and the randomized multi-option `blind/` pack.
