# Kirschstein FLEX-1 Phase A bounded trial

29 December 2026 · V3 R1 Gaussian comparator · [FlexAvatar++ plan](FLEXAVATAR.md) · [Gaussian decision](GAUSSIAN_DECISION.md) · [Trial rules](TRIALS.md) · [Shot specification](../../v3/character/manifest.json)

**Scope and accurate labeling.** This run evaluates **Kirschstein et al. FLEX-1** (`tobias-kirschstein/flexavatar` commit `6e009870cad61150163da30b7ee4fedca316d773`, checkpoint `ckpt-900k.pt`, CC BY-NC 4.0) against our single approved fictional adult portrait (`banana01-gemini-v1` at `v3/.local/r1/banana01/master-720.png`). No Cheng Peng et al. FlexAvatar++ inference checkpoint was verified or run; FLEX-1 results must not be attributed to FlexAvatar++. No Wan/LoRA training, no full dataset training, no Nora training, no auxiliary Nano Banana views, and no UIKA edits were performed.

**Headline outcome (measured model trial; human visual gate and live co-load gates remain open).**

- **Safe, FLAME-free inference works end-to-end offline on the local RTX 4070 Ti SUPER.** Static zip/pickle auditing confirmed `ckpt-900k.pt` contains pure PyTorch float tensors (`weights_only=True`, 448/448 strict keys, 182,410,142 parameters). DINOv2 runs offline from pinned HuggingFace safetensors. FLEX-1 requires zero FLAME `.pkl` files at inference time (it uses pinned `assets/gghead_template.obj`, 58,361 Gaussians, and a strict 135-D float control vector).
- **Cached identity parity is exact (`0.0` diff) after unloading the image encoder.** Unloading the encoder removes `63,626,496` parameters and drops live resident VRAM from `1,028.29 MiB` to `499.87 MiB` (`608.31 MiB` peak allocated / `736.0 MiB` reserved during 512×512 cached rendering).
- **Single-view bounded latent fitting (`200` steps, `11.50 s`, frozen weights, `optimize_expression_code=False`, labeled `reduced_loss_l1_ssim_dino_no_sam`) lifts frontal reconstruction from `21.41 dB` / SSIM `0.8475` (stock) to `36.27 dB` / SSIM `0.9540`** while holding identity, ear geometry, freckles, hair silhouette, and closed neutral lips across `±12°` and `±20°` camera turns (`lip_gap_norm = 0.0009–0.0026`, zero lip drift).
- **25/25 shared grid PNGs emit true straight-alpha RGBA (`512×512 uint8`)** directly from `gsplat` transmittance (`alpha = 1 - T`, `alpha_min = 0.0`, `alpha_max = 1.0`, `transparent_pixel_fraction >= 0.5145`, `transparent_rgb_max = 0`), with clean eyelids (`blink`), lip closure (`seal`), conversational `/ɑ/` (`open`), lip rounding (`round`), symmetric gaze (`gaze_left` / `gaze_right`), asymmetric squint (`asym_squint`), and realistic upper teeth on `smile`.
- **Isolated 512×512 cached decode + `gsplat` rasterization** measures `15.84 ms` p50 / `16.38 ms` p95 in FP32 and `10.63 ms` p50 / `10.98 ms` p95 in BF16 (`0.585 / 255` RGB MAE vs FP32). This explicitly excludes 720p whole-shot composition, colorspace conversion, NVENC encode, TTS/LLM co-load, and browser playback.

---

## 1. Provenance, revisions, licenses, and storage

| Component | Source / Revision | License | Size | Verified SHA-256 / Safety Audit |
|---|---|---|---:|---|
| Upstream source | `tobias-kirschstein/flexavatar` @ `6e009870cad61150163da30b7ee4fedca316d773` | CC BY-NC 4.0 | 98 MiB (shallow clone in `v3/.local/flex1/src/flexavatar`) | Exact `git rev-parse HEAD` verified by preflight |
| Template mesh | `assets/gghead_template.obj` | CC BY-NC 4.0 | 3,553 verts / 58,361 UV Gaussians | `9bf9b5a602b23ed353e1a0be9c6cd231ecf14738104bff34e05dd0fe3f6ea4ec` |
| Model config | `models/FLEX-1/model_config.json` | CC BY-NC 4.0 | 32×32×768 query grid, 8 expr layers | `e5228c0e87d430f65317631c96c19064fb83bb56b3ccd234397f5135b0e70a83` |
| FLEX-1 weights | `https://kaldir.vc.cit.tum.de/flexavatar/models/FLEX-1/checkpoints/ckpt-900k.pt` | CC BY-NC 4.0 (research) | `729,835,514` B (696 MiB) | `71355c221a899c854bae20a1747bf11f710cd23a8e2b45371a9f5627c27772d7`; zip/pickle opcode audit found ONLY `collections.OrderedDict`, `torch.FloatStorage`, `torch._utils._rebuild_tensor_v2`; loaded via `torch.load(..., weights_only=True)` + strict 448-key match |
| DINOv2 encoder | `facebook/dinov2-with-registers-base` @ `a1d738ccfa7ae170945f210395d99dde8adb1805` | Apache-2.0 | `346,358,296` B (`model.safetensors`, 224 F32 tensors) | `7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362` (header + full SHA-256 verified; offline `local_files_only=True`) |
| Character still | `v3/.local/r1/banana01/master-720.png` (`banana01-gemini-v1`) | V3 approved fictional adult | 1280×720 PNG | `f8439a5ad4d1db38f0e5a1363b2ee350152cf57dfda0202aba628ba3f8ced25c` (matches `v3/character/manifest.json`) |
| Character matte | `v3/.local/r1/banana01/alpha.png` | V3 approved fictional adult | 1280×720 16-bit PNG | `54f6415b45059d0093a793cbe5106356646f89500fef64cbbd8464710b171cef` |
| Isolated Python overlay | `v3/.local/flex1/.venv` (`--system-site-packages` on `/usr/bin/python3.14` + `torch 2.10.0+cu128`) | — | ~130 MiB overlay + `gsplat==1.5.3` sm_89 extension | Zero duplicated CUDA stack; CUDA 12.8 + GCC 14 pinned inside `v3/flex1/renderer.py` |

**Total disk footprint:** `1.2 GiB` in `v3/.local/flex1` (budget limit: `9 GiB`) plus `28 MiB` in `v3/artifacts/gaussian/flex1`.

**Hardware & runtime provenance:** NVIDIA GeForce RTX 4070 Ti SUPER (`15,940.4 MiB` PyTorch reported / `16,376 MiB` NVML), driver `580.178.04`, `torch 2.10.0+cu128`, CUDA `12.8`, `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, GPU exclusive via `flock v3/.gpu.lock`.

---

## 2. Safety, upstream dependency, and tracking investigation

### Upstream safety hazards replaced in `v3/flex1/`

1. **Unrestricted checkpoint load (`flexavatar_model_manager.py:34`)** calls raw `torch.load`. Replaced by static zip/pickle opcode inspection (`audit_pytorch_zip_checkpoint`) + `torch.load(..., weights_only=True)` + strict 448-tensor finite-value check (`v3/flex1/contracts.py`, `v3/flex1/model.py`).
2. **Unrestricted `.frame` load (`pixel3dmm_data_adapter.py:114`)** calls `torch.load(..., weights_only=False)`. Replaced by `_RestrictedFrameUnpickler` allowing only numpy array/scalar reconstruction (`safe_load_pixel3dmm_frame`) for inspecting bundled ITW / NeRSemble `.frame` tracks.
3. **Remote code execution via Torch Hub (`dinov2.py:12`)** calls `torch.hub.load(..., trust_repo=True)`. Replaced by pinned offline HuggingFace `Dinov2WithRegistersModel` safetensors (`v3/flex1/model.py`), verifying token order `[CLS, reg0..reg3, patch0..patch255]`.
4. **Upstream package rot (`elias`, `dreifus`, `visage`, `sheap`, `stylegan_generators`, `diffusers==0.29` SD3/QK-norm API break).** Reimplemented the exact FLEX-1 architecture cleanly in pure PyTorch (`v3/flex1/model.py`, matching StyleGAN2 reference ops to `0.0` DC error and `diffusers>=0.32` SD3 joint attention + `RMSNorm` QK-norm) and verified `strict=True` 1:1 loading of all 448 checkpoint tensors (`182,410,142` params).

### Pixel3DMM and FLAME access audit

- **FLEX-1 inference needs zero FLAME `.pkl` files.** The Gaussian decoder rasterizes `assets/gghead_template.obj` directly in UV space and conditions exclusively on the 135-D float vector.
- **Full Pixel3DMM tracking (`SimonGiebenhain/Pixel3DMM@fcd1fa973c7715b02a8948dfc679dff53cf85924` / `tobias-kirschstein/easy-pixel3dmm`) is blocked for automated local provisioning** because it requires manual MPI FLAME registration (`https://flame.is.tue.mpg.de/` for `FLAME2020.zip` and `FLAME2023.zip`) plus `pytorch3d`, `nvdiffrast`, `facer`, and `MICA`. Zero legacy FLAME `.pkl` files were opened or reused.
- **Labeled permitted fallback (`template_pnp_gghead_fallback`).** In `v3/flex1/tracking.py`, we align the vetted `master-720.png` + `alpha.png` portrait directly against 14 symmetric canonical 3D facial anchors extracted from `assets/gghead_template.obj` using MediaPipe 2D landmarks (`face_landmarker.task`) and `cv2.solvePnP(..., useExtrinsicGuess=True)` (preventing the planar-face Z-flip minimum). On `banana01-gemini-v1`, this achieved **`3.19 px` mean PnP reprojection error** on the 512×512 square head crop, producing a clean head-centric OpenCV camera consistent with FLEX-1's bundled Pixel3DMM cameras (whose conversion itself verified to `3.8–11.6 px` on bundled ITW subjects).

---

## 3. Exact 135-D control basis and single-application pose verification

`Flex1ControlVector` (`v3/flex1/controls.py`) enforces the exact 135-D partition from upstream `expression_config.py` with zero silent padding or truncation (rejecting 12-D, 63-D, 100-D, 134-D, 136-D, or non-finite inputs):

| Slice | Dim | Semantic role | Canonical neutral | Empirical behavior verified on `banana01-gemini-v1` |
|---|---:|---|---|---|
| `[0:100]` | 100 | FLAME expression coefficients (`exp`) | `0.0` | Drives lips/cheeks/brows/teeth (used from bundled NeRSemble tracks for `seal`, `round`, `smile`) |
| `[100:112]` | 12 | Left & right eye 6D rotations (`eyes`) | `[I_6d, I_6d]` | Symmetric `Ry(-30°..+30°)` moves iris `pupil_dx_norm` monotonically from `-0.1278` to `+0.1302` with stable eye aperture (`0.1098–0.1125`) |
| `[112:114]` | 2 | Left & right eyelid closure (`eyelids`) | `[0.0, 0.0]` | Monotonic closure: `0.00 -> 0.1109`, `0.50 -> 0.0760`, `0.75 -> 0.0189`, `1.00 -> 0.0031` (`lip_gap_norm <= 0.0018`, zero mouth leakage) |
| `[114:120]` | 6 | Neck 6D rotation (`neck`) | `I_6d` | Held canonical (`0.0°`) so global pose is not split or doubled |
| `[120:126]` | 6 | Jaw 6D rotation (`jaw`) | `I_6d` | `Rx(+jaw_deg)` opens jaw linearly: `0° -> 0.0009`, `6° -> 0.1012`, `10° -> 0.1676`, `13° -> 0.2134`, `16° -> 0.2712`, `20° -> 0.3495`, `24° -> 0.4192` |
| `[126:132]` | 6 | Global head 6D rotation (`R`) | `I_6d` | **Does NOT rigidly rotate the 3D head** (`-12°..+12°` code sweep changes `mp_yaw` only `-1.07°..-0.58°`, `<0.5°` total) |
| `[132:135]` | 3 | Global head translation (`t`) | `[0, 0, 0]` | Held canonical (`0.0 m`) |

### Global pose applied exactly once & yaw sign convention

Because FLEX-1 represents the head in head-centric canonical space and code `head_rot_6d` does not rigidly turn the splats, **global head pose is owned exclusively by the calibrated orbit camera** (`PoseApplicationMode.CAMERA_ORBIT_CANONICAL_CODE`), while every rendered control vector is clamped and runtime-verified via `verify_global_pose_applied_once(...)` to keep `head_rot_6d = I`, `neck_6d = I`, `head_trans = 0`.

Verified camera orbit sign convention (`positive yaw = subject left toward camera right`, fixed neutral expression):

| Camera yaw | MediaPipe est. yaw | Nose horizontal offset (`nose_dx_px`) | Fixed-neutral `lip_gap_norm` |
|---:|---:|---:|---:|
| `-20°` (stress) | `-16.51°` | `-24.74 px` | `0.0025` |
| `-12°` | `-10.31°` | `-16.44 px` | `0.0026` |
| `-6°` | `-5.31°` | `-7.54 px` | `0.0012` |
| `0°` | `-0.82°` | `-1.37 px` | `0.0009` |
| `+6°` | `+3.88°` | `+5.71 px` | `0.0014` |
| `+12°` | `+8.18°` | `+13.65 px` | `0.0015` |
| `+20°` (stress) | `+15.10°` | `+23.59 px` | `0.0012` |

---

## 4. Bundled sanity check, stock vs cached parity, and bounded fitting

### Bundled upstream ITW sanity (`marble_sculpture`)

Using bundled Pixel3DMM tracking (`pixel3dmm_bundled_tracking`), stock feed-forward FLEX-1 reconstructed `marble_sculpture` at frontal PSNR `20.56 dB` / SSIM `0.7237` / L1 `0.0589` with valid `±12°` turns (`v3/artifacts/gaussian/flex1/bundled_sanity/marble_sculpture_compare.png`). Note: the bundled `marble_sculpture` crop includes opaque background pixels (`alpha_mean = 0.9944`), whereas our matted character portrait produces clean transparent background alpha (`transparent_pixel_fraction >= 0.5145`).

### Stock vs cached parity (image encoder unloaded)

On `banana01-gemini-v1`, comparing full feed-forward inference (`forward_stock`, encoder loaded) against cached latent decoding (`decode_gaussians_from_code` after `model.unload_encoder()`, deleting DINOv2 and `63,626,496` image-encoder parameters):

| Metric | Measured value |
|---|---|
| `encoder_loaded_after_unload` | `false` (`63,626,496` params removed) |
| `avatar_code` / `means` / `scales` / `shs` / `opacities` max abs diff | **`0.0`** (bit-identical) |
| Rendered 512×512 straight-alpha `RGBA u8` / `alpha f32` max abs diff | **`0` / `0.0`** |
| Resident CUDA allocated (encoder loaded -> unloaded) | `1,028.29 MiB -> 499.87 MiB` |
| Peak cached CUDA allocated / reserved (during 512×512 render) | `608.31 MiB` / `736.0 MiB` |

### Bounded single-view latent fitting (`0` vs `50` vs `200` steps)

Per `FLEXAVATAR.md` Phase A.2, all model weights remained frozen (`requires_grad=False`) and `optimize_expression_code=False` (only the `(1024, 1, 768)` `avatar_code` latent was updated). Because no separate SAM checkpoint was provisioned, fitting ran the explicitly labeled **`reduced_loss_l1_ssim_dino_no_sam`** objective (`L1 + 0.2*(1 - SSIM) + 0.5*DINO_patch_L1`).

| Variant | Steps | Wall time | Peak VRAM (alloc / reserved) | Frontal L1 | Frontal PSNR | Frontal SSIM |
|---|---:|---:|---:|---:|---:|---:|
| Stock feed-forward | `0` | `19.6 ms` (encode) | `1,028.3 MiB` (resident) | `0.0461` | `21.41 dB` | `0.8475` |
| Bounded latent fit (short) | `50` | — (snapshot) | — | `0.0090` | `33.75 dB` | `0.9372` |
| Bounded latent fit (long, selected) | `200` | `11.50 s` | `1,761.79 / 1,998.0 MiB` | **`0.0068`** | **`36.27 dB`** | **`0.9540`** |

Visual inspection of `compare_stock_vs_fitted.png` shows stock feed-forward visibly softens skin texture and shifts identity likeness, whereas 200-step latent fitting locks closely onto `banana01-gemini-v1` (freckles, brows, nose bridge, lip shape, hair parting, neckline) without overfitting flat artifacts on novel `±12°` or `±20°` views.

---

## 5. 25-cell RGBA grid, eyes/teeth diagnostics, and motion artifacts

All 25 required shared PNGs exist at `v3/artifacts/gaussian/flex1/grid/{neutral,blink,seal,open,round}/yaw_{-12,-06,+00,+06,+12}.png` (`512×512` sRGB `uint8` straight-alpha RGBA, `alpha in [0.0, 1.0]`, `transparent_pixel_fraction >= 0.5145`, `transparent_rgb_max = 0`).

### Grid and diagnostic measurements (MediaPipe landmarks)

| Expression | Control source | `lip_gap_norm` (across ±12° or yaw 0°) | `mouth_width_norm` | `eye_aperture_norm` | `pupil_dx_norm` |
|---|---|---:|---:|---:|---:|
| `neutral` | Canonical neutral | `0.0009 – 0.0026` | `0.5868 – 0.6003` | `0.1106 – 0.1145` | `+0.0087` (yaw 0°) |
| `blink` | Parametric `eyelids=[1.0, 1.0]` | `0.0012 – 0.0020` | `0.5505 – 0.5677` | **`0.0014 – 0.0038`** | `+0.0045` (yaw 0°) |
| `seal` | `nersemble_240:EXP-4-lips:f114` (neutral eyes) | **`0.0009 – 0.0027`** | `0.5375 – 0.5425` | `0.1203 – 0.1231` | `+0.0115` (yaw 0°) |
| `open` | Parametric `jaw=13.0°` | **`0.2134 – 0.2349`** | `0.5400 – 0.5603` | `0.1111 – 0.1169` | `+0.0149` (yaw 0°) |
| `round` | `nersemble_240:EXP-4-lips:f060` (neutral eyes) | `0.1153 – 0.1327` | **`0.3757 – 0.3970`** | `0.1117 – 0.1163` | `+0.0090` (yaw 0°) |
| `smile` (diag) | `nersemble_240:EMO-1-shout+laugh:f104` | `0.1006` (yaw 0°) | `0.8264` (yaw 0°) | `0.0659` (yaw 0°) | `+0.0043` (yaw 0°) |
| `asym_squint` (diag) | Parametric `eyelids=[0.65, 0.15]` | `0.0010` (yaw 0°) | `0.5950` (yaw 0°) | `0.0868` (`L=12.38 px`, `R=13.29 px`) | `+0.0048` (yaw 0°) |
| `gaze_left` (diag) | Parametric `eyes = Ry(-30°)` | `0.0019` (yaw 0°) | `0.5971` (yaw 0°) | `0.1098` (yaw 0°) | **`-0.1278`** (yaw 0°) |
| `gaze_right` (diag) | Parametric `eyes = Ry(+30°)` | `0.0014` (yaw 0°) | `0.5995` (yaw 0°) | `0.1125` (yaw 0°) | **`+0.1302`** (yaw 0°) |

### Motion renders (`turn.mp4` and Voice B `take.mp4`)

- **`turn.mp4`** (`310` frames, `512×512 @ 30 fps`, silent): smooth fixed-neutral `±12°` turn (`fixed_neutral_yaw12_lip_gap_norm = 0.0009–0.0025`), `±20°` stress turn, followed by `blink`, `gaze_right`, `gaze_left`, `open`, `round`, `seal`, and `smile`. Isolated FP32 decode+render `15.88 ms` p50 / `16.52 ms` p95 / `17.16 ms` max.
- **`take.mp4`** (`368` frames, `512×512 @ 30 fps`, muxed with unchanged `v3/artifacts/expressive_b/master.wav`): maps `v3.motion.directed.build_take(expressive=True)` onto our calibrated 135-D basis (`lip_gap_norm` p05 `0.0010`, p95 `0.1912`, max `0.2190`; FP32 `16.02 ms` p50 / `17.48 ms` p95). **Disclosure:** this uses offline privileged reference timing for visual comparison only; it is NOT a live causal audio-to-expression evaluation.

### Candid visual observations (strengths and observed defects)

- **Strengths:** Strong identity match across all 25 grid cells and `±20°` stress yaws; no obvious slip in the inspected turns (calibrated drift unverified); sharp irises with genuine bidirectional gaze motion; clean full blinks without mouth leakage; convincing upper teeth and cheek/eye crinkles in `smile` and speaking frames of `take.mp4`; clean straight-alpha silhouette.
- **Observed limitations / defects to carry into decision review:**
  1. **Neckline / collar rotates rigidly with the head orbit:** Because FLEX-1 models the upper collar inside the head-centric Gaussian volume and pose is applied via camera orbit, the t-shirt neckline turns with the head at `±12°` / `±20°`. Full-shot 720p composition will need neck/torso blending or stabilization against the fixed room plate.
  2. **Subtle bright hair-tip fringe over mid-gray checkerboard:** Single-view latent fitting targets white-composited RGB (`rgb_masked_white_512`), leaving faint light edges on semi-transparent outer hair tips against mid-gray (`grid_contact_sheet_alpha.png`), even though fully transparent pixels (`alpha == 0`) have `RGB = 0`. Random-background fitting would mitigate this.
  3. **Softer lower dental detail in jaw-only `open` vs `smile`:** Pure parametric `jaw=13°` produces slightly softer lower teeth than the expression-rich `smile` (`EMO-1-shout+laugh`).
  4. **Mild bilateral eyelid coupling on `asym_squint`:** Setting `eyelids=[0.65, 0.15]` yields a visible asymmetric narrowing (`L=12.38 px` vs `R=13.29 px`), but FLEX-1's learned prior couples both lids moderately rather than offering a fully isolated wink without asymmetric FLAME expression weights.

---

## 6. Timing boundaries, memory, and remaining open gates

**Measurement boundary:** `isolated_gpu_cached_decode_plus_gsplat_rasterize_512x512_excluding_720p_compose_nvenc_and_tts_coload` (`trace_kind = "measured"`, warm cached identity, encoder unloaded, single RTX 4070 Ti SUPER under `flock v3/.gpu.lock`, `N=25` grid frames FP32 / `N=30` warm frames BF16 — small cohort; p99 not claimed).

| Measurement | FP32 | BF16 autocast | Notes |
|---|---:|---:|---|
| Cached decode + `gsplat` 512×512 p50 | `15.84 ms` | `10.63 ms` | Excludes 720p compose, colorspace convert, NVENC, TTS/LLM co-load |
| Cached decode + `gsplat` 512×512 p95 | `16.38 ms` | `10.98 ms` | FP32 leaves `<9 ms` headroom under `25 ms` co-load target; BF16 leaves `~14 ms` |
| BF16 vs FP32 RGB MAE | — | `0.585 / 255` | Needs visual check if BF16 is adopted for live co-load |
| Peak cached VRAM (alloc / reserved) | `608.31 / 736.0 MiB` | — | Well under `3,000 MiB` portrait VRAM target |
| Offline 200-step fit peak VRAM (alloc / reserved) | `1,761.79 / 1,998.0 MiB` | — | Offline prep only (`11.50 s`), never in live call process |

**Remaining open gates & blockers:**

1. **Human visual review (OPEN):** Blind comparison of FLEX-1 vs UIKA and LivePortrait baseline at call size (cropped + full 720p30 shot, silent then voiced) is pending parent/human review.
2. **720p whole-shot composition + alternating TTS/NVENC co-load (OPEN):** Must still measure full compose + convert + NVENC output under `v3.bench.coload` (`p95 <= 25 ms`, `p99 <= 33.33 ms`, desktop VRAM `<= 14,080 MiB`).
3. **Causal speech-to-expression driver & held-out closure F1 (OPEN):** Driving FLEX-1's 135-D basis from live incremental PCM (`<= 80 ms` lookahead, held-out bilabial closure F1 `>= 0.90`, interruption handling) is Phase E work.
4. **Full Pixel3DMM tracking & SAMLoss (BLOCKED externally):** Full custom-portrait Pixel3DMM requires manual MPI FLAME registration (`FLAME2020.zip`/`FLAME2023.zip`) plus `pytorch3d`/`nvdiffrast`; `SAMLoss` requires provisioning a verified SAM checkpoint. Single-view `template_pnp_gghead_fallback` + `reduced_loss_l1_ssim_dino_no_sam` already survived `±20°` turns cleanly, so Wan/LoRA multiview synthesis is not needed unless human review flags a multi-view defect.

---

## 7. Owned code, tests, artifacts, and reproduction commands

- **Code:** `v3/flex1/{__init__,contracts,controls,model,renderer,tracking,fitting,experiment}.py`
- **Offline CPU tests:** `v3/tests/flex1/{test_flex1_contracts,test_flex1_model_and_pose}.py` (`16 passed`)
- **Output artifacts (`v3/artifacts/gaussian/flex1/`):**
  - Shared 25-cell RGBA grid: `grid/{neutral,blink,seal,open,round}/yaw_{-12,-06,+00,+06,+12}.png`
  - Metadata: `run.json`
  - Visual contact sheets: `grid_contact_sheet_white.png`, `grid_contact_sheet_alpha.png`, `compare_stock_vs_fitted.png`, `stress_yaw_strip.png`, `diagnostic_eyes_teeth_strip.png`, `diagnostic_smile_yaw_+00.png`, `video_keyframes_check.png`, `bundled_sanity/marble_sculpture_compare.png`
  - Motion clips: `turn.mp4` (310 f, 30 fps), `take.mp4` (368 f, 30 fps, Voice B `master.wav`)
  - Local cached codes & assets (ignored): `v3/.local/flex1/avatar_codes/v3_original_adult_01_{stock,fit50,fit200}.npy`

```sh
# 1. Offline CPU tests & lint (system python3, zero GPU or network)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m pytest v3/tests/flex1 -ra
ruff check v3/flex1 v3/tests/flex1

# 2. Offline preflight verification (checks hashes, pickle audit, safetensors, manifest, deps)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  v3/.local/flex1/.venv/bin/python -m v3.flex1.experiment --preflight-only

# 3. Full offline Phase A GPU trial under exclusive V3 GPU lock (~44 s)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 flock v3/.gpu.lock \
  v3/.local/flex1/.venv/bin/python -m v3.flex1.experiment --mode full
```
