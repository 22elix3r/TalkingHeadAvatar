# V3 Experimental 3D Binocular Eye Surface Correction

Narrowly scoped, CPU-runnable experimental 3D binocular appearance correction for the approved fictional adult (`banana01-gemini-v1`) in offline 512×512 FlashHead Pro clips (motivated by near-blink iris smearing such as `b_77_512` frames 252–253).

No flat 2D eye warps, pasted eye crops, or per-frame generative repair are used. Both eyes are calibrated and ray-traced as coupled 3D spheres with anterior corneal curvature, Listing's-law zero-torsion rotation, stable eye-local spherical polar albedo, camera-space corneal catchlights, upper-lid shadow, and strict visible-aperture clipping.

## Coordinate Conventions & Eye Naming

To eliminate anatomical vs. image-space ambiguity, every API and diagnostic explicitly labels eyes by **image side** alongside anatomical metadata:

| Key | Anatomical side | MediaPipe label | Outer / inner canthus | Iris center / ring |
| --- | --- | --- | --- | --- |
| `image_left` | Subject right | `RIGHT_EYE` | `33` / `133` | `468` / `469–472` |
| `image_right` | Subject left | `LEFT_EYE` | `263` / `362` | `473` / `474–477` |

- **Camera 3D frame (OpenCV):** `+X` right, `+Y` down, `+Z` forward into the scene.
- **Head-local 3D frame (meters):** `+X` camera-right (subject anatomical left), `+Y` up, `+Z` forward toward the camera.
- **Head pose Euler angles (matching `v3/character/manifest.json`):** `+yaw_deg` faces camera-right, `+pitch_deg` pitches chin down, `+roll_deg` tilts clockwise in the image.
- **Binocular gaze angles (head-local):** `+yaw_deg` looks camera-right, `+pitch_deg` looks downward, `vergence_deg >= 0` converges both eyes symmetrically inward (`image_left: yaw + vergence/2`, `image_right: yaw - vergence/2`).

## Calibration Procedure

Calibration (`v3.eye_surface.calibration.calibrate_binocular_model`) anchors both geometry and appearance without touching smeared or closed frames:

1. **Pinned asset verification:** Verifies SHA-256 of `v3/.local/r1/banana01/master-720.png` (matching `v3/character/manifest.json`) and `v3/.local/r1/portrait-tools/face_landmarker.task` (CPU XNNPACK delegate, strictly offline).
2. **Scale-invariant pinhole alignment:** Because FlashHead Pro center-crops `1280×720` to `720×720` and scales uniformly to `512×512`, `focal_px = focal_length_factor * height` with principal point `(W/2, H/2)` preserves the exact vertical FOV and optical axis between full-resolution neutral calibration and `512×512` clips.
3. **Character-specific rigid skull rig:** Uses 14 rigid orbital/nasal/temple MediaPipe landmarks (weighted heavily on canthi `33, 133, 362, 263`; excluding mouth, jaw, chin, brows, and eyelid margins so speech and blinking do not perturb socket pose). Canonical 3D depth relief is retained while neutral 2D rays align XY proportions to the approved portrait.
4. **Joint binocular multi-frame 3D eyeball optimization:** Selects up to `max_calibration_frames` (default 24) temporally stratified, high-confidence, wide-open, low-velocity clip frames (automatically excluding near-blink and smeared frames) and jointly optimizes bilateral 3D eyeball centers, eyeball radius, iris angular half-angle, and per-frame binocular gaze via bounded robust nonlinear least squares.
5. **De-lit spherical polar appearance & corneal catchlights:**
   - Detects specular catchlights on the neutral portrait and reflects viewing rays across the 3D anterior corneal dome normal (`R_eye / R_cornea ≈ 1.54`) to estimate camera-space catchlight lobe direction(s), sharpness, and intensity.
   - Back-projects neutral visible eye pixels (strictly inside an inset lid mask, excluding catchlights) onto the calibrated 3D sphere, divides out diffuse shading and scale-normalized upper-lid/corner shadow in linear RGB, and stores a `(n_theta, n_phi, 3)` eye-local spherical polar albedo map.
   - Completes lid-occluded top-of-iris and catchlight-masked polar cells along their exact radial ring `theta` (preserving pupil/collarette/stroma/limbal-ring structure rather than 2D blurring), borrowing contralateral eye rings if needed.
   - Anchors linear-RGB exposure/white balance to clean sclera pixels across the selected high-confidence open clip frames.
6. **Pickle-free persistence:** Saved via `BinocularCalibration.save()` as `<stem>.json` + `<stem>.npz` with SHA-256 verification and `np.load(..., allow_pickle=False)`.

## Driving Modes & Control Interface

Four independent modes are supported via `CorrectionConfig.mode` / `--mode`:

- **`selective`:** Defect-gated narrow residual repair mode. Retains clean and protected frames **bit-for-bit unchanged before encoding** (`exact_passthrough_pre_encode == True`, `status == "retained_clean_frame"`), measures per-eye iris/limbus blur, contrast loss, diffuse appearance divergence, and corroborating gaze instability against the clip's own clean open-eye baseline (excluding foreign occluders and specular peaks), schedules smooth hysteresis onset/exit (`--selective-onset`, `--selective-exit`), enforces strict narrowing-lid, low-confidence, and occlusion protection (`passthrough_narrowing_lid`, `passthrough_low_gaze_confidence`, `passthrough_low_pose_confidence`, `passthrough_occluded`), composes an asymmetric-bounded narrow residual over the iris/perilimbal defect zone only (leaving peripheral sclera and corners untouched), and caps corneal glints strictly to the clip's calibrated source glint ceiling without inventing bright dots or letting reflections persist into narrowing lids. Also honors `--gaze-track` / `GazeControlFrame` if supplied.
- **`analytic` (default):** Jointly fits binocular `(yaw, pitch, vergence)` per frame from MediaPipe tracked canthi, rigid pose, and iris landmarks and renders full-aperture 3D eye appearance. Applies a confidence-weighted, saccade-preserving head-local stabilizer that rejects rapid pre-blink closure-onset smear frames (`smear_aperture_drop_vel_threshold`) and uncorroborated pre-gap jumps, preserves corroborated open-eye saccades (`saccade_threshold_deg`), holds pre-blink fixation through visible closing frames, and switches across the closed blink apex when gaze shifts during a blink. Use `--causal` for strictly causal hold-forward filtering.
- **`external`:** Driven by an explicit per-frame gaze and confidence track (`--gaze-track <path.json|path.jsonl>` or Python `Mapping[int, GazeControlFrame]`) with zero dependency on other modules' files.
- **`passive`:** Runs the full MediaPipe tracking, 3D pose/gaze fitting, and diagnostics while passing every frame through **bit-for-bit unchanged** prior to encoding (`total_changed_pixels == 0`).

### External Gaze Track Schema (JSONL or JSON)

Each frame record (`GazeControlFrame`) supports either head-local angles or an explicit 3D fixation target:

```json
{
  "frame_index": 252,
  "yaw_deg": -1.2,
  "pitch_deg": 0.4,
  "vergence_deg": 1.6,
  "confidence": 0.9,
  "image_left_occluded": null,
  "image_right_occluded": null,
  "enable_correction": true
}
```

Alternative 3D target fields (when provided, converted analytically to binocular `(yaw_deg, pitch_deg, vergence_deg)`):
- `"fixation_target_head_m": [x, y, z]` (meters in head-local space)
- `"fixation_target_cam_m": [x, y, z]` (meters in OpenCV camera space)

Confidence behavior (`--external-fallback`):
- `analytic_blend` (default): blends explicit external gaze with analytic stabilized gaze by `confidence` (at `1.0`, external gaze is used directly; at `0.0`, falls back to analytic).
- `passthrough_below_threshold`: passes through unchanged when `confidence < min_external_confidence` (default `0.20`).

## Safety Gates, Occlusion Respect & Invariants

- **Fail-closed geometry trust:** Missing/multiple faces, non-finite/out-of-bounds/inverted canthi, PnP failure, out-of-range pose or depth, high canthus reprojection error (`> 5.5%` of outer canthus span), or rotation disagreement with MediaPipe's `facial_transformation_matrixes` (`> 16°`) trigger exact bit-for-bit frame passthrough with explicit reasons logged in `frames.jsonl`.
- **Visible aperture occlusion only:** Each eye's upper and lower eyelid contours are fitted with shape-preserving PCHIP splines in eye-aligned `(s, t)` coordinates. Compositing alpha is strictly `0.0` outside the spline polygon. When aperture drops below `min_render_aperture_px` (`2.2 px`) or `min_render_aperture_norm` (`0.085`), rendering smoothly attenuates to `0.0` (passthrough) — closed eyelids are never fabricated.
- **Genuine external occluder protection:** Out-of-eye-gamut foreign objects (hands, hair strands, glasses rims, colored obstructions) inside the aperture attenuate per-pixel visibility and fail closed to passthrough if external occlusion exceeds `max_external_occlusion_fraction` (`0.55`). Explicit per-eye `image_left_occluded` / `image_right_occluded` control flags also force passthrough.
- **Strict outside-eye invariance before encoding:** Every frame is checked pre-encode (`outside_eye_changed_pixels == 0`, `outside_eye_max_abs_diff == 0`). Violation raises `EyeSurfaceError`.
- **Source timebase & audio preservation:** Output MP4 preserves exact `ffprobe` rational frame rate (`r_frame_rate`), `video_track_timescale`, raster dimensions, BT.709 color matrix, and bit-for-bit stream-copied audio (`-c:a copy`).

## Reproduction Commands (Offline CPU, No GPU)

Run from the repository root with offline flags:

```sh
# 1. Run selective defect-only narrow residual repair on b_77_512 (retaining clean frames bit-for-bit before encode)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.eye_surface correct \
  --input v3/artifacts/flashhead/b_77_512/take.mp4 \
  --output v3/artifacts/eye_surface/b_77_512_selective/corrected.mp4 \
  --out-dir v3/artifacts/eye_surface/b_77_512_selective \
  --mode selective \
  --dump-frames 59-75,250-255

# 2. Run full-aperture analytic 3D correction on b_77_512
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.eye_surface correct \
  --input v3/artifacts/flashhead/b_77_512/take.mp4 \
  --output v3/artifacts/eye_surface/b_77_512_analytic/corrected.mp4 \
  --out-dir v3/artifacts/eye_surface/b_77_512_analytic \
  --mode analytic \
  --dump-frames 59-75,250-255

# 3. Generate matched passive baseline (unchanged pixels + full diagnostics)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.eye_surface correct \
  --input v3/artifacts/flashhead/b_77_512/take.mp4 \
  --output v3/artifacts/eye_surface/b_77_512_passive/baseline.mp4 \
  --out-dir v3/artifacts/eye_surface/b_77_512_passive \
  --mode passive

# 4. Inspect quantitative summary (reason codes, repaired spans, glint boost, retention)
python3 -m v3.eye_surface inspect v3/artifacts/eye_surface/b_77_512_selective

# 5. Standalone calibration + reuse with an explicit external gaze track
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.eye_surface calibrate \
  --portrait v3/.local/r1/banana01/master-720.png \
  --video v3/artifacts/flashhead/b_77_512/take.mp4 \
  --out v3/artifacts/eye_surface/b_77_512_calib/calibration

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.eye_surface correct \
  --input v3/artifacts/flashhead/b_77_512/take.mp4 \
  --output v3/artifacts/eye_surface/b_77_512_external/corrected.mp4 \
  --out-dir v3/artifacts/eye_surface/b_77_512_external \
  --mode external \
  --calibration v3/artifacts/eye_surface/b_77_512_calib/calibration.json \
  --gaze-track path/to/gaze_track.jsonl
```

### Python API Example

```python
from pathlib import Path
from v3.eye_surface import CorrectionConfig, process_video_clip

summary = process_video_clip(
    input_video=Path("v3/artifacts/flashhead/b_77_512/take.mp4"),
    output_video=Path("v3/artifacts/eye_surface/b_77_512_analytic/corrected.mp4"),
    output_dir=Path("v3/artifacts/eye_surface/b_77_512_analytic"),
    config=CorrectionConfig(mode="analytic"),
    dump_frames=[251, 252, 253, 254],
)
assert summary["pre_encode_outside_eye_invariant_ok"]
assert summary["timebase_preserved_ok"]
```

## Assumptions & Current Limitations

- **Single camera-facing adult within restrained pose bounds:** Assumes the V3 shot contract (fixed camera & room lighting, face roughly facing camera; geometry trust fails closed beyond `±45°` yaw / `±35°` pitch / `±30°` roll).
- **Relies on tracked eyelid contours:** Because closed eyelids are intentionally not reconstructed, sub-pixel fidelity of the visible aperture boundary depends on pinned MediaPipe eyelid landmark stability. If MediaPipe's eyelid contour itself collapses prematurely or jumps outward onto lid skin on a severely degraded frame, visual review of the dumped strips (`--dump-frames`) is required.
- **No optical iris refraction or anterior-chamber depth parallax:** Corneal curvature is modeled analytically for 3D specular catchlight normals, while diffuse iris texture is parameterized directly on the calibrated eyeball sphere for exact calibration-to-render invertibility. At extreme oblique gaze angles (`> 25°`), subtle anterior-chamber parallax is approximated.
- **Simple parametric room illumination:** Models one key diffuse directional light plus corneal catchlight lobes detected from the neutral portrait and a bounded sclera white-balance anchor. Complex dynamic reflections (e.g., moving screen light) are not modeled.
- **Lossy H.264 re-encoding of video stream:** While outside-eye pixels are strictly bit-for-bit identical *before* encoding (`pre_encode_outside_eye_changed_pixels_total == 0`), re-encoding the video stream to H.264 (`crf=14`) introduces standard codec quantization differences across macroblocks compared to the source MP4; audio is stream-copied bit-for-bit.
- **Offline CPU prototype only:** Two-pass processing is designed for offline diagnostic clips, not real-time streaming playback or GPU rendering. Visual acceptance on real clips (`b_77_512`, etc.) requires human inspection.
