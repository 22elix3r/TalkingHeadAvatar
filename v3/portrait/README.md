# V3 R1 Portrait Subsystem (`v3/portrait/`)

R1 implements the single-character visual ceiling experiment for V3:
fixed human LivePortrait appearance caching, finite-difference control calibration,
bounded pose/expression separation, linear-light 512²-in-1280×720 composition with
layered torso/shoulder/breathing motion, a 5×5 pose/expression grid, a continuous
45 s 30 fps directed performance with interruption, and raw-vs-H.264 diagnostics.

## Architecture and Files

- [`v3/character/manifest.json`](../character/manifest.json) — Versioned manifest pinning
  the LivePortrait human model (`KwaiVGI/LivePortrait@82a4fa6735ca58432b6ce39301b4b9ee066dea47`,
  MIT license, exact SHA-256 digests, InsightFace NC models excluded), shot contract
  (`1280×720@30fps`, `512×512` moving region, `320–400 px` face height, `±12°` yaw,
  `±7°` pitch, `±5°` roll), color/pose conventions, and vetted character pack slots.
- [`v3/portrait/contracts.py`](contracts.py) — Typed controls, 48 kHz integer clock
  (`1,600` samples/frame, half-open intervals `[first_sample, end_sample)`),
  manifest preflight validation, revision-hash checking, control priority rules
  (lip seal outranks smile/cheek; blink outranks gaze), and kinematic velocity/acceleration governor.
- [`v3/portrait/liveportrait_model.py`](liveportrait_model.py) — Clean, auditable PyTorch
  implementation of LivePortrait Human (`AppearanceFeatureExtractor`, `MotionExtractor`,
  `WarpingNetwork`, `SPADEDecoder`, `StitchingRetargetingNetwork`) attributed to
  `KlingAIResearch/LivePortrait@9b294b3d0536135442ea73cb01e6cb3ca7029dd3` (MIT), plus
  static zip/pickle-opcode auditing (`audit_torch_checkpoint_archive`) before
  `torch.load(..., weights_only=True)` and strict key/shape/dtype verification.
- [`v3/portrait/render.py`](render.py) — Fixed source feature cache (`F` and `M` computed once),
  3-surface rotating GPU ring buffer with explicit CUDA event sync (`LivePortraitRenderer`),
  and an offline deterministic `AnalyticFixtureRenderer` strictly labeled as a synthetic fixture.
- [`v3/portrait/calibrate.py`](calibrate.py) — Central finite-difference pose bench probing local
  latent directions and learned eye/lip retargeting tangents, an InsightFace-free optical-flow
  ROI observer (`DenseFlowRegionObserver`), regularized least squares with opposite-region
  leakage penalties, safe range estimation, and distinct `/m/`, `/ɑ/`, `/u/`, `/f/` verification
  across `-12°`, `0°`, and `+12°` yaw.
- [`v3/portrait/compose.py`](compose.py) — Exact IEC 61966-2-1 sRGB ↔ linear-light float32
  compositor placing the 512² moving region into 1280×720. For the fictional portrait,
  LivePortrait owns the moving head through the ears, jaw and hairline. The transition
  to the warped torso and room plate extends outside the original subject matte.
  The drawing fixture retains its face-only mask. Other features include lagged
  shoulder follow, independent breathing, an optional oral interior atlas (`alpha == 0` at seal),
  diagnostic crops, and side-by-side raw-vs-H.264 comparison panels.
- [`v3/bench/ceiling.py`](../bench/ceiling.py) — End-to-end visual ceiling experiment runner
  producing the 5×5 grid, labiodental/bounds sheet, oral-interior ablation, 45 s 30 fps silent and
  synthetic-cue voiced H.264 MP4 clips, raw-vs-H.264 decoded comparisons, V3 JSONL event trace,
  and machine-readable `report.json`.

## Safety and Evidence Boundaries

1. **No untrusted pickle or silent reshaping:** Every `.pth` checkpoint is checked for exact
   file size, SHA-256 digest, PyTorch zip format, and allowlist-only pickle opcodes
   (`collections.OrderedDict`, `torch._utils._rebuild_tensor_v2`, `torch.*Storage`) before
   `torch.load(..., weights_only=True)` and `strict=True` shape/dtype validation.
2. **No unvetted portrait promoted as a visual pass:** If `v3/character/manifest.json` has
   `vetted_by_human: false` or missing source portrait assets, qualifying runs fail preflight
   with exit code `2` and actionable remediation steps.
3. **Synthetic fixtures are always labeled:** Passing `--allow-synthetic-fixture` exercises
   geometry, timing, CUDA inference, and H.264 diagnostics on a synthetic fixture portrait;
   all artifacts, frames, traces, and reports explicitly carry `evidence_class: "synthetic_fixture*"`
   and leave human visual gates marked `OPEN`.
4. **No legacy cache identities:** Existing files in older caches are never treated as an
   approved character source.

## Usage

Run all commands from the repository root. Serialize GPU runs with `flock v3/.gpu.lock`.

### 1. Offline CPU contract & geometry tests (no GPU, no network, no weights)

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest -q v3/tests/r1
```

### 2. Preflight check against the character manifest

```sh
python3 -m v3.portrait.render --preflight-only --manifest v3/character/manifest.json
```

### 3. Supplying a vetted fictional adult portrait (required for a qualifying ceiling run)

1. Prepare an original fictional photorealistic adult portrait (`1280×720+` sRGB PNG,
   chest-up webcam framing, `320–400 px` face height, relaxed closed lips, clear eyes,
   simple collar, stable soft room backdrop) plus `clean_backdrop.png` and `subject_matte.png`.
2. Review the still at 100% and normal call size, confirm provenance and non-replication,
   and save immutable files under `v3/.local/r1/character_pack/`.
3. In `v3/character/manifest.json`, record paths, hashes, provenance, rights, review date,
   status and a frozen character revision. Mark shoulder anchors and an unrotated 512 px
   crop wholly inside the 720p frame. Measure `face_crop_transform.face_height_px` at 720p.
   Set `character_pack.assets.roi_anchors_512` to an object mapping every field of
   [ROIAnchors](contracts.py) to a measured `[x, y]` pair in the crop, with left and right
   as seen on screen. The defaults belong to the drawing. Set `vetted_by_human` to true
   only after the reviewer approves the still.
4. Ensure the five pinned `KwaiVGI/LivePortrait` human checkpoints exist under
   `v3/.local/r1/weights/liveportrait/`.

### 4. Qualifying GPU calibration and 45 s visual ceiling run (once portrait is vetted)

```sh
flock v3/.gpu.lock python3 -m v3.portrait.calibrate \
  --manifest v3/character/manifest.json \
  --out v3/.local/r1/character_pack/calibration.json

flock v3/.gpu.lock python3 -m v3.bench.ceiling \
  --manifest v3/character/manifest.json \
  --out-dir v3/artifacts/r1/ceiling_qualifying
```

### 5. Engineering / GPU timing verification on synthetic fixture (labeled non-qualifying)

```sh
# Real LivePortrait CUDA weights + synthetic fixture portrait (labeled synthetic_fixture_with_real_weights):
flock v3/.gpu.lock python3 -m v3.bench.ceiling \
  --manifest v3/character/manifest.json \
  --out-dir v3/artifacts/r1/ceiling_gpu_fixture \
  --allow-synthetic-fixture

# Fully offline CPU analytic fixture (labeled synthetic_fixture_analytic):
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.bench.ceiling \
  --manifest v3/character/manifest.json \
  --out-dir v3/artifacts/r1/ceiling_cpu_fixture \
  --allow-synthetic-fixture --analytic-only
```

### Unapproved fictional candidate review

The current [manifest](../character/manifest.json) records human approval of the still only. Use the normal run above. The original still, generated room plate and matte stay in the ignored pack. For a future unapproved portrait, point the preview at its own manifest with verified files, measured anchors, a character revision, provenance, `character_status` set to `fictional_candidate` and `vetted_by_human` set to false. A preview cannot pass the visual gate or fall back to a drawing.

```sh
flock v3/.gpu.lock python3 -m v3.bench.ceiling --preview-candidate \
  --manifest path/to/candidate.json --out-dir v3/artifacts/r1/candidate-repeat
```

Optional `directed_basis` entries override named controls with 63 scalar offsets in the human model's 21×3 expression order. Keep them tied to the reviewed source and weights. Calibration checks the norm, measures leakage on the replacement directions and hashes the resulting basis. Inspect the full clip when changing a mask or direction. An independent human decision is still required.
