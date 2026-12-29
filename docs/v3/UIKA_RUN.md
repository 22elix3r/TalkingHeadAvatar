# V3 UIKA Stock vs Cached Head Trial

29 December 2026 · V3 R1 rigged Gaussian head control · [Decision audit](GAUSSIAN_DECISION.md) · [Shot manifest](../../v3/character/manifest.json) · [Trial protocol](TRIALS.md)

This report documents the local implementation and RTX 4070 Ti SUPER execution of the pinned **UIKA** rigged 3D Gaussian head trial on the single approved V3 fictional adult portrait (`banana01-gemini-v1`). No Wan/LoRA training, dataset fine-tuning, Nora reference transfer, or auxiliary view generation was used for this baseline run.

## 1. Pinned Provenance, Safety, and Environment

| Component | Pinned Revision / Digest | Storage / Policy |
| --- | --- | --- |
| Upstream code | `ant-research/UIKA` @ `c539f41df842ff21faba49cd60e65e73774e8fbd` | Cloned read-only under `v3/.local/uika/src/UIKA` (MIT for UIKA-authored files; third-party notices in `LICENSES/THIRD_PARTY_LICENSES.md`) |
| Model checkpoint | `Yuukki/UIKA` @ `8ee9cb54a4b444845d389046e7c459b8e3ad0f2b`, `uika.safetensors` (`4,862,276,736` bytes, SHA-256 `a1d7f56e0e8073de5699f9ad247c08c88f203c79bff37babdfdc84e7641eb46a`) | Downloaded directly to `v3/.local/uika/model_zoo/uika/uika.safetensors` (no HF cache duplication); 1,572 / 1,572 tensors loaded strictly (0 missing, 0 unexpected, 0 mismatched) |
| Auxiliary mesh archive | `human_parametric_models.tar` (SHA-256 `37c3a43694df81a764481a38a488a725bc481f4f45e8f4e48e34402312034f27`); `flame_w_mouth.obj` (`947,447` bytes, SHA-256 `0ee67c4c36ed07625f81ccac6af609c4a038ad0360b37d1f8075e45d1d5a9450`, 5,023 verts, 5,150 UVs, 10,006 faces) | Extracted safely (rejecting links and path traversal); archive deleted after extraction |
| 3DGS CUDA rasterizer | `ashawkey/diff-gaussian-rasterization` @ `8829d14f814fccdaf840b7b0f3021a616583c0a1` (`third_party/glm` @ `5c46b9c07008ae65cb81ab79cd677ecc1934b903`) | Compiled for `sm_89` using CUDA 12.8 (`/usr/local/cuda-12.8`) + `/usr/bin/g++-14` + local glibc-2.41 C23 header guard in `v3/.local/uika/compat_inc/bits/mathcalls.h` (zero system edits) |
| Isolated runtime overlay | `v3/.local/uika/.venv` (`--system-site-packages` on Python 3.14.4, system `torch 2.10.0+cu128`, overlay adds `diff-gaussian-rasterization` and `diffusers==0.32.2` for `qk_norm="rms_norm"`) | Avoids duplicate PyTorch/CUDA stacks; total new storage under `v3/.local/uika` is `4.8 GiB` (`11 MiB` under `v3/artifacts/gaussian/uika`, leaving `25 GiB` free on `/home`) |
| Approved character input | `v3/.local/r1/banana01/master-720.png` (SHA-256 `f8439a5ad4d1db38f0e5a1363b2ee350152cf57dfda0202aba628ba3f8ced25c`) and `alpha.png` (SHA-256 `54f6415b45059d0093a793cbe5106356646f89500fef64cbbd8464710b171cef`) | Uses verified `face_crop_transform` expanded by `1.12x` (`bbox=[353, 6, 927, 580]`) + verified matte directly; third-party `vgg_heads_l.trcd` and `stylematte_synth.pt` are neither downloaded nor loaded |

### Embedded FLAME 2023 Basis and Safety Finding

- **Zero pickle execution:** Inspecting the JSON header of `uika.safetensors` revealed that UIKA persists all 18 `renderer.flame_model.*` buffers directly as safetensors (`v_template [5023,3]`, `shapedirs [5023,3,400]`, `posedirs [36,15069]`, `J_regressor [5,5023]`, `parents [5]`, `lbs_weights [5023,5]`, `full_lmk_faces_idx [1,70]`, `full_lmk_bary_coords [1,70,3]`, `valid_mask_flatten [147456]`, and the 133,541-texel UV-sampled skinning buffers). Our loader (`v3/uika/model_runtime.py`) loads UIKA purely from `uika.safetensors` + plain-text `flame_w_mouth.obj` without opening any `.pkl` or legacy FLAME file and without requiring `pytorch3d`, `xformers`, `timm`, `pytorch_lightning`, or `trimesh`.
- **Basis verification (`basis_sha256`: `be39fe61bbe41cb24db7abf0f00dd81de228d6b4fd4f1277ed3e552aef843111`):** Verified finite tensors, `parents == [-1, 0, 1, 1, 1]`, 300 shape + 100 expression dimensions, `lbs_weights` row-sum error `1.19e-7`, and 749 vertices with jaw skinning weight `> 0.1` (`max = 0.94427`), confirming a jaw-rigged FLAME 2023 basis rather than `flame2023_no_jaw`. Note that 77 of 133,541 UV texels (0.058%) in `pix_bary_flatten` / `lbs_weights_pix` have barycentric sums in `[0.9673, 0.999)` from PyTorch3D sliver UV triangles (`p99` error `< 1e-3`, worst-case `0.03273`).
- **License provenance note:** Because `uika.safetensors` embeds those 18 FLAME 2023 buffers, Max Planck FLAME 2023 non-commercial research terms apply separately from UIKA's MIT code/checkpoint license even when no standalone `.pkl` file is read.
- **Static pickle guard:** `v3/uika/safety.py` retains `audit_pickle_bytes` (`pickletools.genops` allowlist-only static auditor) for safe inspection of any external pickle without execution.

## 2. Stock vs Cached Reconstruction Split and Parity

Stock UIKA (`ModelUIKA.forward`) re-runs `FUVTWrapper`, `Dinov3FusionWrapper` (DINOv3-L), `MMTransformer`, and `UVGSDecoder` on every chunk. Our cached split (`v3/uika/model_runtime.py`) executes reconstruction once offline, persists the 133,541 canonical Gaussians to `v3/.local/uika/cache/banana01-gemini-v1_canonical_gs.safetensors` (`8.662 MiB`) with hash/basis metadata, unloads all reconstruction weights from CUDA, and runs only `FlameSkinningEngine` + `diff_gaussian_rasterization` live.

### Measured Memory and Timing (RTX 4070 Ti SUPER, isolated `512×512`)

| Stage / Metric | Measured Value | Measurement Boundary |
| --- | ---: | --- |
| Checkpoint load to GPU | `6.477 s` | Cold one-time offline load of 1,572 FP32 tensors |
| Offline reconstruction (once per character) | `1,543.52 ms` | Single frontal 512×512 view through FUVT + DINOv3-L + MMTransformer + UVGSDecoder |
| Offline reconstruction peak VRAM | `6,136.71 MiB` alloc (`7,618.0 MiB` res) | Isolated CUDA allocator stats on RTX 4070 Ti SUPER |
| Stock UIKA 3-frame chunk | `1,444.76 ms` / `6,146.59 MiB` alloc | Re-runs full reconstruction + 3-frame white & black render |
| **Live cached peak VRAM (reconstruction unloaded)** | **`871.58 MiB` alloc (`974.0 MiB` res)** | **7.05× VRAM drop** vs stock; well under V3's 3,000 MiB portrait budget (note: dropping unused 300 shape-dir columns from `shapedirs_pix` + unused `posedirs_pix` would reclaim another ~540 MiB) |
| **Live cached warm frame time (GPU only, n=90)** | **mean `4.602 ms`, p50 `4.592 ms`, p95 `5.009 ms`, p99 `5.163 ms`, max `5.175 ms` (217.30 fps implied)** | Warm FLAME LBS skinning + root covariance rotation + 512×512 3DGS rasterization |
| **Live cached warm frame time (+ CPU readback, n=90)** | **mean `4.887 ms`, p50 `4.878 ms`, p95 `5.304 ms`, p99 `5.438 ms`, max `5.454 ms` (204.63 fps implied)** | Adds `.cpu()` tensor copy; **excludes** 720p30 torso/background composition, H.264/NVENC encoding, LiveKit, browser playback, and concurrent TTS co-load |

### Stock vs Cached Numerical Parity (3 diagnostic poses: `neutral yaw 0`, `neutral yaw +12`, `open yaw -12`)

| Comparison | RGB Mean Abs Diff | RGB Max Abs Diff | Mask Max Abs Diff | RGB PSNR | uint8 Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same-reconstruction cache roundtrip (`bg=1.0` white) | `0.0` | `0.0` | `0.0` | `∞ dB` | `100.00%` |
| Same-reconstruction cache roundtrip (`bg=0.0` black) | `0.0` | `0.0` | `0.0` | `∞ dB` | `100.00%` |
| Fresh stock re-reconstruction vs cached (`bg=1.0` white) | `7.06e-6` | `0.02686` | `0.00989` | `82.12 dB` | `99.82%` |
| Fresh stock re-reconstruction vs cached (`bg=0.0` black) | `6.56e-6` | `0.02686` | `0.00989` | `82.42 dB` | `99.84%` |

- **Alpha compositing consistency (`C_white - C_black == 1 - A`):** `max_abs_err = 6.85e-7`, `mean_abs_err = 3.80e-8`. Straight-alpha RGBA frames (`C_straight = C_black / A`) are extracted directly from exact 3DGS accumulated transmittance alpha (`8,894` to `9,730` genuine soft-alpha pixels per 512×512 grid frame; no binary thresholding or fake masks).
- The `~7e-6` mean difference on a fresh stock re-reconstruction comes solely from non-deterministic CUDA atomic `index_add_` float scatter ordering inside `uv_reproject`; cache persistence and unloading reconstruction introduce **zero** numerical error (`0.0` max abs diff).

## 3. Fixed-Expression Yaw vs Inverse Camera Diagnosis

Upstream `UVGSRenderer.animate_gs` transforms Gaussian centers via FLAME LBS while leaving per-Gaussian quaternions unrotated (`original_pose`). We tested this against exact inverse rigid camera motion around the FLAME root pivot `J_0` (`inverse_camera`, with `rotation=0, translation=0` and `c2w_inv = inv(G_head) @ c2w`) and two covariance-corrected variants:
- `covariance_corrected_pose`: rotates every Gaussian quaternion by the head root rotation `R_0` (`q_world = q(R_0) * q_local`), keeping local jaw/neck/eye covariance behavior aligned with stock training.
- `covariance_corrected_lbs`: rotates every Gaussian quaternion by the polar-decomposed per-Gaussian LBS matrix `R_LBS`.

### Quantitative Divergence vs `inverse_camera` (PSNR dB, higher = closer; `alpha_max` = worst alpha error)

| Expression & Yaw | `original_pose` FG / Eye / Mouth PSNR (`alpha_max`) | `covariance_corrected_pose` FG / Eye / Mouth PSNR (`alpha_max`) | `covariance_corrected_lbs` FG PSNR |
| --- | --- | --- | --- |
| `neutral`, `-20°` | `43.18 / 39.21 / 45.21 dB` (`0.2822`) | **`84.65 / 76.13 / 92.35 dB` (`0.0099`)** | `84.65 dB` |
| `neutral`, `-12°` | `48.34 / 45.62 / 54.97 dB` (`0.2349`) | **`82.86 / 82.46 / 96.33 dB` (`0.0041`)** | `82.86 dB` |
| `neutral`, `-6°` | `55.80 / 58.28 / 62.37 dB` (`0.0972`) | **`87.35 / 88.81 / 102.56 dB` (`0.0067`)** | `87.35 dB` |
| `neutral`, `+6°` | `55.43 / 59.05 / 64.55 dB` (`0.1560`) | **`87.84 / 88.98 / 97.92 dB` (`0.0099`)** | `87.84 dB` |
| `neutral`, `+12°` | `48.97 / 50.99 / 58.03 dB` (`0.2979`) | **`81.39 / 79.47 / 89.08 dB` (`0.0142`)** | `81.39 dB` |
| `neutral`, `+20°` | `44.13 / 44.34 / 51.58 dB` (`0.4053`) | **`78.77 / 77.14 / 90.46 dB` (`0.0116`)** | `78.77 dB` |
| `open`, `-12°` | `48.29 / 45.73 / 53.72 dB` (`0.2318`) | **`87.76 / 82.74 / 90.99 dB` (`0.0099`)** | `58.73 dB` |
| `open`, `0°` | `∞ / ∞ / ∞ dB` (`0.0000`) | **`152.91 / 153.49 / 154.02 dB` (`0.0000`)** | `59.76 dB` |
| `open`, `+12°` | `48.92 / 50.83 / 56.12 dB` (`0.2902`) | **`81.63 / 83.39 / 94.94 dB` (`0.0137`)** | `59.38 dB` |

**Findings:**
1. Stock `original_pose` introduces clear anisotropic covariance distortion along the hair silhouette, ear rim, eyelashes, nose ridge, lips, and collar (`alpha_max` up to `0.298` at `±12°` and `0.405` at `±20°`; visible in `v3/artifacts/gaussian/uika/diagnostics/yaw_pose_diagnosis.png`).
2. Root covariance correction (`covariance_corrected_pose`) removes this mismatch almost completely (`+32` to `+41 dB` gain across `±12°` and `±20°`; residual `~0.004–0.014` max comes from FP32 boundary crossing of 3DGS's `alpha < 1/255` early-exit threshold and the 77 sliver UV texels whose `lbs_weights_pix` sum is `< 1.0`).
3. On articulated `open` (`jaw_x = +0.24 rad`), `covariance_corrected_lbs` diverges from `inverse_camera` even at `yaw = 0°` (`59.76 dB`) because stock UIKA was trained without rotating local jaw covariances. Root-only `covariance_corrected_pose` is therefore the exact pose mode consistent with the stock checkpoint and rigid camera equivalence, and was used for the shared 5×5 grid and `turn.mp4`.

### Pose Sign and Fixed-Expression Yaw Drift (MediaPipe 0.10.33)

- **Yaw sign verified:** At `yaw = -12°` vs `+12°`, projected 3D FLAME nose-tip X moves from `199.05 px` to `315.09 px`, and MediaPipe observed nose X moves from `200.33 px` to `316.00 px` — confirming positive yaw faces subject-left / camera-right.
- **Fixed-expression lip gap stability across `[-12°, +12°]`:**
  - `neutral`: lip gap stays within `0.05%–0.24%` of eye span (total range `0.193%`), mouth-midpoint residual vs 3D FLAME rigid projection averages `2.54 px` (max `4.08 px` at `+12°`), chin residual averages `2.37 px` (max `4.42 px`).
  - `open`: lip gap stays within `26.63%–28.27%` of eye span (range `1.64%`), mouth-midpoint residual averages `2.54 px` (max `2.56 px`); chin residual vs rigid FLAME increases to `6.65–8.97 px` due to MediaPipe's 2D silhouette chin landmark sliding along the dropped jaw contour.

## 4. 5×5 Expression/Yaw Grid and Visual Inspection

Expression presets (`v3/uika/expressions.py`) were solved directly against FLAME 2023's exact 70-landmark linear expression Jacobian (`shapedirs[:, :, 300:400]`) plus mandibular `jaw_pose`, with explicit eye/mouth cross-leakage penalties (zero LivePortrait keypoint borrowing).

| Grid Row | Eye Aperture (% eye span) `-12 / 0 / +12` | Inner Lip Gap (% eye span) `-12 / 0 / +12` | Mouth Width (% eye span) `-12 / 0 / +12` | Direct Visual Inspection Notes |
| --- | --- | --- | --- | --- |
| `neutral` | `10.92% / 10.47% / 11.08%` | `0.15% / 0.24% / 0.09%` | `55.92% / 56.53% / 54.71%` | Strong identity fidelity (skin freckles, brows, eyes, hairline, ears) across `±12°` and `±20°`; crisp soft alpha |
| `blink` | `3.92% / 5.27% / 3.87%` | `0.23% / 0.34% / 0.30%` | `56.93% / 56.72% / 55.09%` | Clean bilateral eyelid closure with negligible mouth leakage; close-up inspection shows slight dark speckling along the stretched upper-eyelid crease (canonical Gaussians reconstructed from open eyes) |
| `seal` | `10.93% / 10.33% / 11.29%` | `0.23% / 0.35% / 0.24%` | `54.09% / 54.38% / 53.80%` | Clean bilabial closure with zero eye/brow leakage |
| `open` | `10.74% / 10.27% / 11.10%` | `28.28% / 26.63% / 27.50%` | `57.91% / 57.33% / 59.24%` | Natural wide `/ɑ/` opening with visible upper teeth learned from canonical splats; lower teeth/tongue interior is soft/broad because `add_teeth=false` in stock UIKA |
| `round` | `10.98% / 10.73% / 11.31%` | `15.32% / 14.19% / 15.89%` | `43.63% / 43.67% / 44.90%` | Distinct `/u/` lip rounding (~23% mouth-width narrowing, +4.15 mm 3D lip protrusion) with visible upper incisors and steady eyes |

## 5. Limitations and Open Gates

1. **Neck/collar rigid coupling:** UIKA reconstructs the upper teal shirt collar inside the FLAME head Gaussian cloud, so root yaw tilts the shirt edges slightly at `±12°` / `±20°`. Live 720p30 delivery must mask the head pass cleanly into V3's torso/background compositor rather than relying on UIKA's reconstructed shoulders.
2. **Static canonical appearance:** Cached UIKA Gaussians hold constant RGB/opacity/scale across expressions. Stretched regions (blink upper-eyelid crease, wide-open lower oral interior) show mild splat softness, and dynamic expression wrinkles/shading are not synthesized.
3. **Far hair edge at `±20°`:** Single-view reconstruction over white background leaves a faint pale fringe along the far hair silhouette at extreme `±20°` yaw. Multi-view auxiliary input (`--extra-ref`) is wired for future ablation if needed, while keeping this baseline strictly single-view.
4. **Unclosed V3 gates:** Human visual review (silent and voiced), 720p30 compositor + NVENC timing, Voice B speech alignment, co-loaded TTS GPU trials, and browser playback remain **OPEN**.

## 6. Artifacts and Reproduction

### Produced Local Artifacts (excluded from Git)

- `v3/artifacts/gaussian/uika/grid/{neutral,blink,seal,open,round}/yaw_{-12,-06,+00,+06,+12}.png` — 25 verified `512×512` sRGB straight-alpha RGBA PNGs
- `v3/artifacts/gaussian/uika/turn.mp4` — `512×512`, `30 fps`, `180 frames` (`6.0 s`) H.264 real motion clip (yaw sweep + blink + seal/open/round transitions)
- `v3/artifacts/gaussian/uika/run.json` — full provenance, VRAM, timing, parity, yaw-vs-inverse-camera, MediaPipe, and drift ledger
- `v3/artifacts/gaussian/uika/diagnostics/{character_input_preview,stock_vs_cached_parity,yaw_pose_diagnosis,grid_contact_sheet,stress_yaw_20deg}.png`
- `v3/.local/uika/cache/banana01-gemini-v1_canonical_gs.safetensors` (+ `.json`)

### Commands Executed and Verified

```sh
# 1. Offline CPU tests and lint (no GPU, no network, no weights required)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  v3/.local/uika/.venv/bin/python -m pytest -ra v3/tests/uika
ruff check v3/uika v3/tests/uika
git diff --check

# 2. Preflight verification (hashes, safetensors schema, FLAME 2023 basis, character pack)
v3/.local/uika/.venv/bin/python -m v3.uika.experiment --preflight-only

# 3. Full GPU stock vs cached, yaw diagnosis, 5x5 RGBA grid, and turn.mp4 run
flock v3/.gpu.lock v3/.local/uika/.venv/bin/python -m v3.uika.experiment --run
```
