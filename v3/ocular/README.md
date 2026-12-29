# V3 Ocular Dynamics (`v3/ocular`)

Strictly CPU streaming binocular eye-dynamics controller, head-local Face Landmarker observer,
exact integer 48 kHz resampler (25 Hz → 30 Hz), and CLI exporter implementing the eye-dynamics
component of [docs/v3/BRANCHED_PERFORMANCE.md](../../docs/v3/BRANCHED_PERFORMANCE.md).

This package emits typed per-sample ocular controls and confidences (raw vs. corrected) suitable
for a future 3D head/eye renderer. It performs **no pixel synthesis, no full rendering, no GPU
execution, and no downloads**.

---

## Coordinate Frame, Naming, and Units

All conventions align with [v3/character/manifest.json](../character/manifest.json),
[v3/bench/gaussian_review.py](../bench/gaussian_review.py), and [v3/flex1/controls.py](../flex1/controls.py).

| Quantity | Field Suffix / Example | Unit / Range | Convention |
| --- | --- | --- | --- |
| Presentation timeline | `first_sample_48k`, `end_sample_48k`, `center_sample_48k`, `valid_samples_48k` | exact `int` samples at **48,000 Hz** | Half-open `[first, end)`. Native Pro 25 Hz = **1,920** samples; target render 30 Hz = **1,600** samples. |
| Monotonic clock | `monotonic_ns` | exact `int` nanoseconds | Non-decreasing per session. |
| Head-local 3D frame | `fixation_point_head_m`, `ipd_m` | SI **meters** (`m`) | Right-handed frame centered at the eyeball midpoint: **+X** = subject's anatomical left (camera-right), **+Y** = upward, **+Z** = forward toward camera. |
| Anatomical eyes | `left_eye`, `right_eye` | subject frame | `left_eye` sits at `(+ipd_m/2, 0, 0)` (image-right, MP landmarks `362/263/386/374/473`); `right_eye` sits at `(-ipd_m/2, 0, 0)` (image-left, MP landmarks `33/133/159/145/468`). |
| Head pose | `head_pose_v3.{yaw,pitch,roll}_deg` | **degrees** (`deg`) | V3 signed Euler: `yaw+` = subject-left / camera-right, `pitch+` = chin-down, `roll+` = clockwise in image. |
| Gaze angles | `version_yaw_rad`, `left_gaze_yaw_rad`, `*_pitch_rad` | **radians** (`rad`) | Torsion-free rotation `R = Ry(yaw) @ Rx(pitch)`: `yaw > 0` looks toward `+X` (subject-left / camera-right); `pitch > 0` looks downward toward `-Y` (matching V3 chin-down). |
| Gaze velocities | `version_yaw_vel_rad_s`, `version_pitch_vel_rad_s`, `vergence_vel_rad_s` | **rad/s** | Analytical velocity carried across ticks and C1 Hermite resampling. |
| Binocular vergence | `vergence_rad` | **radians** (`>= 0`) | `vergence_rad = right_gaze_yaw_rad - left_gaze_yaw_rad >= 0` (positive = convergence onto shared 3D `fixation_point_head_m`, clamped to physiological small vergence `[0.008, 0.140]` rad ≈ `0.46°–8.02°`). |
| Eye 6D rotations | `left_eye_rot_6d`, `right_eye_rot_6d` | 6 floats | First two rows of `R_eye = Ry(yaw) @ Rx(pitch)` (Zhou 6D matching `v3/flex1/controls.py`). |
| Eyelid closure | `left_lid_closure`, `right_lid_closure`, `*_upper_lid_gaze_coupled` | dimensionless `[0.0, 1.0]` | `0.0` = neutral open aperture, `1.0` = fully closed. Velocity in `1/s` (`*_lid_closure_vel_s`). |
| Normalized aperture | `*_aperture_norm` | dimensionless | Palpebral vertical opening divided by outer canthus span (`33–263`), matching the `.045` review cue in `BRANCHED_PERFORMANCE.md`. |
| Confidences | `tracking_confidence`, `lid_edge_confidence`, `open_iris_confidence`, `occluded_iris_confidence` | dimensionless `[0.0, 1.0]` | Strictly separated: lid boundary quality stays high on clean blinks while `open_iris_confidence` drops to `0.0` and `occluded_iris_confidence` rises when lids cover the pupil. |
| Texture flicker | `iris_texture_flicker`, `iris_sharpness_ratio` | dimensionless (`>= 0`) | High-frequency exposed eye-ROI texture instability / limbus sharpness ratio, kept separate from closure duration. |
| Dwell durations | `closed_dwell_ms` | **milliseconds** (`ms`) | Continuous time spent in near-closure. |

---

## Architecture & Invariants

1. **Head-local gaze inversion (`geometry.py`)**: Uses a closed-form 3D eyeball-sphere inversion (`g_head = a*r0 + b*r1 + c*r2`) from camera-plane iris displacement and head rotation `R_head`, removing head yaw/pitch/roll leakage without hard-coded camera assumptions.
2. **No iris estimates from occluded pupils (`observer.py`, `contracts.py`)**: When pupil visibility or aperture drops below threshold, `iris_occluded=True`, `open_iris_confidence=0.0`, and raw gaze angles are forced to `None` (enforced by dataclass contract). Smeared iris rings, texture-flicker spikes, and binocular disconjugacy also suppress `open_iris_confidence` without corrupting `lid_edge_confidence`.
3. **Lid state machine (`controller.py`)**: Separates `OPEN`, `CLOSING`, `CLOSED`, `REOPENING`, `SUSTAINED_EXPRESSIVE`, `STALL_RECOVERY`, and `TRACKING_LOSS_HOLD`.
   - **False stalls vs. sustained expressive closures**: Unprompted non-expressive near-closures exceeding `max_spontaneous_closed_dwell_ms` (default `160 ms`) transition into smooth `STALL_RECOVERY` reopening and stay stably open until raw recovers (avoiding oscillation and requiring zero hard-coded frame indices). Closures with periocular expressive co-activation (cheek/lower-lid squint or brow engagement) enter `SUSTAINED_EXPRESSIVE`.
   - **Explicit directed sustained closure**: `OcularDirective(sustained_closure=True, ...)` takes priority and holds closure for its full interval before reopening cleanly.
4. **Anti-smearing binocular gaze (`controller.py`)**: Uses a state-gated fixation deadband, velocity-carrying `SMOOTH_PURSUIT`, and main-sequence minimum-jerk `SACCADE` arcs instead of a low-pass filter. During `OCCLUDED_HOLD` (blinks, pre-blink narrowing, or smeared-iris frames), no iris measurements are ingested and the shared 3D fixation target survives occlusion intact.
5. **Group continuity & epoch-fenced speech cancellation (`controller.py`)**:
   - Physical lid and gaze state carries continuously across 28-frame Pro group boundaries and across `cancel_speech(new_epoch, cutoff_sample_48k=...)`.
   - Speech cancellation immediately drops `speech_coupled=True` directives and rejects stale-epoch observations (`outcome="rejected_stale_epoch"`) without mutating state, resetting an active blink, or dropping non-speech (`speech_coupled=False`) listener directives.
6. **Exact 25 Hz → 30 Hz resampling (`resampler.py`)**: Evaluates bounded C1 cubic Hermite trajectories (Fritsch-Carlson slope limiting, zero overshoot) on exact 1,600-sample 48 kHz ticks, recomputes exact 3D binocular fixation and 6D eye rotations at every 30 Hz frame, never duplicates frames, never interpolates across explicit `discontinuity=True` boundaries, and never fabricates raw gaze across occluded brackets.

---

## CLI Usage

Run from the repository root with `python3 -m v3.ocular.cli` (or `python3 -m v3.ocular`).

### Export corrected tracks from an existing FlashHead Pro take (CPU Face Landmarker)

```sh
python3 -m v3.ocular.cli \
  --take-dir v3/artifacts/flashhead/b_77_512 \
  --out-dir v3/artifacts/ocular/b_77_512
```

- Automatically reads `take.mp4` plus optional `run.json` (chunk starts, expected frame count, `padded_samples`) and `events.jsonl` (`character_revision`, `basis_revision`, `session`) without modifying any file inside `--take-dir`.
- Verifies the pinned local MediaPipe landmarker (`v3/.local/r1/portrait-tools/face_landmarker.task`, SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`) and runs strictly on CPU (`Delegate.CPU` + Mesa software EGL guard).

### Export from a direct video file or pre-extracted observations with directives

```sh
# Direct video input:
python3 -m v3.ocular.cli \
  --video path/to/clip.mp4 \
  --fps 25 \
  --group-frames 28 \
  --directives path/to/directives.json \
  --out-dir path/to/out

# Pre-extracted / synthetic observations (no video decode or Face Landmarker):
python3 -m v3.ocular.cli \
  --from-observations path/to/observations.jsonl \
  --directives path/to/directives.json \
  --trace-kind synthetic \
  --out-dir path/to/out
```

### Directives JSON format

```json
{
  "directives": [
    {
      "directive_id": "pensive_hold_01",
      "epoch": 0,
      "speech_coupled": false,
      "sustained_closure": true,
      "target_closure": 0.96,
      "start_sample_48k": 48000,
      "end_sample_48k": 86400,
      "reason": "directed_pensive_closure"
    }
  ],
  "cancellations": [
    {
      "cutoff_sample_48k": 67200,
      "new_epoch": 1
    }
  ]
}
```

### Output Bundle (`--out-dir`)

| File | Description |
| --- | --- |
| `ocular_25hz.jsonl` | Typed per-sample `OcularSample` records at native 25 Hz (`1,920` samples @ 48 kHz), containing metadata, separated confidences, raw observations, and corrected binocular controls. |
| `ocular_30hz.jsonl` | Typed per-sample `OcularSample` records resampled to 30 Hz (`1,600` samples @ 48 kHz) with `ResampleProvenance` and recomputed 3D binocular fixation + 6D eye rotations. |
| `events_25hz.jsonl` | R0-validated canonical `v3.eval.schema.TraceEvent` (`pose.ocular`) stream at 25 Hz cadence. |
| `events_30hz.jsonl` | R0-validated canonical `v3.eval.schema.TraceEvent` (`pose.ocular`) stream at 30 Hz cadence. |
| `summary.json` | Raw-vs-corrected diagnostics (near-closed runs, false-stall recoveries, expressive/directed holds, rejected occluded/smeared iris frames, saccade count, vergence bounds, R0 validation flags, and explicit limitations). |

---

## Synthetic CPU Tests

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m pytest v3/tests/ocular -ra
ruff check v3/ocular v3/tests/ocular
```

---

## Limitations

- Emits typed control tracks and R0 pose events only; renders no pixels, eyeball textures, or 3D meshes.
- Head-local gaze inversion assumes a spherical adult eyeball (`R = 12 mm`, setback `4 mm`, canonical outer-canthus span `91.2 mm`). Individual anatomy differences can create small constant gaze offsets unless calibrated on a neutral open-eye reference frame.
- Expressive-closure discrimination uses periocular landmark and optional bilateral blendshape cues; quiet intentional closed-eye beats with completely neutral brow/cheeks require an explicit `OcularDirective(sustained_closure=True)`.
- Offline Pro take extraction qualifies track cleanliness only; visual realism, live latency, and browser playout remain separate gates owned outside this package.
