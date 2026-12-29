# How close can the current head get to Nora?

29 December 2026 · [V3 plan](../../V3_ONE_AVATAR_PLAN.md) · [Original fit](FLEX1_RUN.md) · [Performance transfer](PERFORMANCE.md)

**Decision.** Keep the fitted FLEX-1 head as a fast, controllable baseline. Stop spending time on single-view polishing after this trial. First prove that a video model can generate a convincing performance of this particular fictional character. Only then attempt to transfer the improvement to a small renderer for live use. This is a test of the current fit, controls and camera. It cannot establish a ceiling for all Gaussian avatars.

## What to watch

Open `v3/artifacts/gaussian/call_probe/compare.mp4` locally. Both sides use the same B speech, fitted head, background, collar, camera scale, and encoder settings. The comparison crops the two 720p outputs equally. The left re-renders the old direction, so it differs from the old white square. The right adds new direction and the texture experiment. The full takes under that directory separate the changes.

| Take | Difference | What I see at call size |
| --- | --- | --- |
| `baseline/take.mp4` | Original controls in the room | Better framing, still very little movement above the eyes |
| `directed/take.mp4` | Add fitted brow motion, coordinated lids and gaze, reference-derived head pose and body placement | The lift at 2 s, smile near 4.7 s and reconsideration at 7.6 s read more clearly. The shirt follows the lean but has limited independent motion. |
| `detail/take.mp4` | Same new direction, plus an identity-specific color correction on the Gaussians | Small gains around hair and forehead. Watch the lower teeth, eye highlights and jaw during the turn around 9.2 s. The dental texture stays soft and the eyes can look glassy. |

The supplied Nora clip stays local. Only the previous B comparison's pose and placement tracks are reused. No Nora pixels, voice or expression vectors enter the fitted head. The performance still depends on prepared timing and reference movement. Never package those tracks, train on them, or score this as an independent driver. The new voice audition has different timing and was excluded to keep this comparison controlled.

## What changed in the model

- The old FLEX-1 adapter ignored brow raise, furrow, squint and vertical gaze already present in the B control stream. Probe each of 100 expression axes at ±1 on this fitted character. Use the resulting 12 × 100 landmark response matrix and a regularized inverse to lift the brows while minimizing oral displacement. In a neutral frontal check a unit lift raised the two inner brows 11.46 and 10.83 px at 512 resolution. Lip gap changed 0.25 px and mouth width decreased 2.89 px. Coupling remains. Furrow uses the reverse direction.
- Rebuild binocular gaze with partial head compensation. Compose squint and blink so a blink can still close the eyes during a smile. Keep the existing B mouth track. The upper-face changes can indirectly change the lips. There is no independent tongue or dental rig.
- Decode the fixed 200-step identity fit for each frame. Apply head pose once by camera orbit. Blend the lateral neck splat centers toward their neutral position in camera space, leaving the chin free. Rasterize at 1270 square for a 635 px crop, downsample premultiplied foreground in linear light, join at the collar and place the subject over the fixed plate. The neck mask is calibrated only for this shot. The shoulders use the original portrait layer.
- For the detail take only, fit one bounded grayscale color offset per persistent Gaussian index for 75 Adam steps against high frequencies in the approved neutral portrait. Suppress the mouth, eyes, margins and collar in the correction target. No new views or speech data were added. This can sharpen existing texture but cannot reveal unseen teeth or model changing specular reflections. The base decoder uses degree-zero color. Its expression input can change color, but merely changing the camera cannot produce view-dependent lighting.

## Measurements on the RTX 4070 Ti SUPER

The [review code](../../v3/bench/flex1_review.py) uses the prior MediaPipe protocol on decoded video. Ranges are p95 minus p05. Facial distances are divided by outer eye-corner span. The opening column is the p95 inner lip gap. The reference comes from the [previous full-clip review](PERFORMANCE.md). Its words, duration, framing and distribution of expressions differ. The values describe motion and do not measure realism.

| Clip | Frames | Yaw ° | Roll ° | Brow to eye | Lid opening | Lip opening p95 | Frame service p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original direction | 368 | 3.16 | 2.84 | .029 | .034 | .191 | 22.9 ms |
| Revised direction | 368 | 7.36 | 5.63 | .089 | .049 | .184 | 23.1 ms |
| Revised + detail | 368 | 7.36 | 5.65 | .090 | .049 | .184 | 23.2 ms |
| Nora | 915 | 13.74 | 13.94 | .104 | .116 | .239 | unknown |

All three AAC outputs cross-correlate with the 48 kHz B master at zero sample offset. Maximum observed gap at the eight preselected lip contacts was .0026 in the detail take. This checks the mux and a few contacts. It cannot establish phoneme accuracy, realism or live A/V alignment. The new take still has less eyelid variation and slightly smaller peak openings than desired. Increasing all jaw angles would also affect closures.

Service time covers control selection through CPU RGB availability, excluding FFmpeg, concurrent TTS, transport and playback. The run used the cached identity, FP32, Torch 2.10.0+cu128, and no co-load. At 23.2 ms there is little room under the [25 ms co-load target](TRIALS.md). Do not treat this as a streaming pass. Test a GPU-resident path at native crop resolution before budgeting another network.

## Next experiment with a stopping rule

[Nuance's Nora introduction](https://www.youtube.com/watch?v=x_U7etyRWhM) credits extensive actress performances. It establishes the importance of performance data, while the exact renderer and training design remain unknown. [Peng et al.](https://arxiv.org/html/2612.23969v1) report better dental definition than FLEX-1 and UIKA and ablate spatial deformation guidance and mouth-specific perceptual supervision. Their LoRA adapts the multi-view generator. The [project page](https://pengc02.github.io/flexavatarpp/) still offers papers and demos, with no verifiable public inference weights found in this check. This trial used [Kirschstein's separate FLEX-1](https://github.com/tobias-kirschstein/flexavatar).

1. **Qualify an offline source of better motion and appearance.** Try [SoulX-FlashHead Pro](https://github.com/Soul-AILab/SoulX-FlashHead/tree/8ca0f753181ec972eb6eff8455638f0878a74317) first with lossy acceleration off, one process, no TTS, one short utterance, one seed, the approved portrait only. The [weight manifest](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B/tree/74d81686a7bd750b276ec1ade295bc4077c5868a) lists a 6.03 GB Pro safetensors file and a 508 MB Wan VAE .pth, plus a separate wav2vec2 dependency. Verify hashes and inspect the VAE serialization before restricted tensor-only conversion. The [card](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B) lists Apache 2.0 for Pro components. File sizes do not establish VRAM fit. Stop at 14,080 MiB total desktop use. Try serial component offload once if necessary. No new weights downloaded or executed in this review.
2. **Prove a visible advantage before scaling.** If the short run fits, render the B master with two fixed seeds, plus three previously unseen deliveries covering surprise, soft reassurance and a correction. Keep the source cadence, match eye spacing and audio, and log crop loss. Inspect the full uncut shots and muted face crops in randomized order. Reject identity drift, jaw slip, flickering teeth, frozen listening or a neck seam. Require user preference on at least two of three new lines and a visibly better smile and gaze before generating training footage. If Pro fails, test a stronger offline audio-video generator on the same fixtures. Reject poor teacher footage regardless of speed.
3. **Learn only what transfers.** If approved, create a first 60–90 s of varied synthetic performances of this character. Hold out complete lines and seeds. Recover pose, lids, gaze, brows and mouth from each teacher frame and re-render FLEX-1 on those same poses. Reject mismatched tracking and contact frames before pairing. Require ≤2 px median landmark residual at the 360 px target face size on stable anchors. Arbitrary audio-matched frames are unsuitable pixel targets. First fit small expression-dependent offsets on stable Gaussian indices, with additional mouth and eyelid losses and temporal consistency. Compare held-out results with frozen geometry. If missing detail requires new surfaces, test a small neural renderer conditioned on RGB, depth, visibility and audio. Drop it if temporal stability or co-load fails. [EDGAR](https://arxiv.org/html/2611.07909v1) demonstrates offline refinement of other Gaussian systems with unchanged rendering paths. Applying that idea to expression-dependent FLEX-1 is a new experiment.
4. **Separate rendering from conversational performance.** Retire all reference timings. Drive an independent continuous listener/speaker state from incoming and outgoing audio, turn state and planned intent. Preserve closures on interruption. Test three unseen utterances, a silent reaction and a mid-word interruption before the 45 s and live trials. Keep the existing ≤80 ms future audio bound, sample clock and concurrent render/encode gates. Training and deployment need separate memory measurements.

The released [Pro generation loop](https://github.com/Soul-AILab/SoulX-FlashHead/blob/8ca0f753181ec972eb6eff8455638f0878a74317/generate_video.py#L161-L184) groups 28 fresh frames at [25 Hz](https://github.com/Soul-AILab/SoulX-FlashHead/blob/8ca0f753181ec972eb6eff8455638f0878a74317/flash_head/configs/infer_params.yaml), or 1.12 s of audio per step. That is a grouping requirement, not measured end-to-end latency. [Tight Studio](https://github.com/tight-studio/open-source-talking-avatar-benchmark/blob/main/REPORT.md) measured 5,763 MiB for **Lite** on L40S and reported weak mouth movement on one example. That result cannot qualify Pro. [Character-specific distillation](https://arxiv.org/html/2612.18661v1) supports the offline-teacher idea, but its 6.6M step network is part of a larger pipeline and the reported 600 ms future audio dependency exceeds our budget. Neither is a drop-in live engine.

## Reproduce this probe

From the repository root with the exact local [fitted code](FLEX1_RUN.md), approved pack, B WAV and [private motion timeline](PERFORMANCE.md) used for this review, run the following. The probe pins those three generated inputs to this run. Reproducing a different fit or timeline requires reviewing the new inputs and recording their hashes separately.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
flock v3/.gpu.lock v3/.local/flex1/.venv/bin/python -m v3.flex1.call_probe
flock v3/.gpu.lock v3/.local/flex1/.venv/bin/python -m v3.bench.flex1_review
```

The ignored output directory contains run metadata, calibration, per-take traces and validated events, three MP4s, the comparison and review JSON. Only code and measurements belong in Git.
