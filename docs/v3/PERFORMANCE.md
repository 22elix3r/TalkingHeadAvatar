# R1 performance comparison • 29 December 2026

The earlier B clip had acceptable speech timing but the user wanted the expressiveness of the supplied Nuance Labs Nora demonstration. This experiment asks how much of the difference comes from the control signal. It keeps the same approved fictional portrait, five verified LivePortrait checkpoints, room, camera and whole-head compositor.

## Watch at call speed

All paths below are local under `v3/artifacts/performance/`. The inputs, extracted motion, tracks, reports and videos are excluded from Git.

| File | What to inspect |
| --- | --- |
| `voice_b/take.mp4` | 12.27 s with the original B audio. Watch the smile release across the pause, gaze shift near 7.7 s, and the eyelids during the correction. |
| `compare_b.mp4` | Previous expressive B on the left and the new B on the right. Same audio clock and words. Motion and placement both changed. |
| `compare_reference.mp4` | Supplied Nora clip on the left, V3 on the right. Both use the source audio. Look at the broad smile near 4.4 s, shift back to camera at 8.6 s, side glance at 18.1 s and sustained eye closure around 21.5 s. |
| `reference/take.mp4` | Full 720p transfer with the reference soundtrack. The speech describes the source demo, not this project. |

The Nora input is the user's 528×480, 25 fps, 915-frame upload (SHA-256 `dd7a3eb3b5eaa9d54bae29c1ab8f9bd8a0c3e2174a652649207b7bd840cb4f29`). Use only in this local research comparison. No training, redistribution or live use of the supplied performance is assumed. The clip's on-screen claims do not establish how the original system works.

## What drove the clips

1. Track landmarks per frame using MediaPipe Face Landmarker. Estimate translation from the temples, apparent scale from the portrait motion extractor, and rotation from its pose logits. Normalize expression relative to a robust set of closed-mouth, open-eye frames. Use the approved character's canonical geometry and appearance features throughout. Render new frames from the 21×3 expression changes.
2. Interpolate motion to 30 Hz. Preserve quick eye and mouth changes, then limit head velocity and acceleration separately. Use the complete track to distribute corrections before and after a fast turn. Place premultiplied subject pixels and coverage together against the fixed plate in linear light. Shoulder motion is approximated from delayed roll and translation. There is no full body reconstruction.
3. In the transfer, replay the reference performance at its original time. The video covers 36.6 s. The mux trims the reference audio container's approximately 64 ms excess at the end. The audio comes directly from the upload.
4. In B, sample two chosen intervals for gaze, posture and upper-face motion with a transition between lines. Replace the mouth portion using B's existing hand-authored speech landmarks plus vowel-band support measured on the original 48 kHz waveform. Interpolate a local set of oral expression vectors from the reference using target mouth width, opening and pose. Apply the original contact constraints. This uses the full reference, known line timing and future PCM. It is an offline test, and it cannot animate a new sentence unaided.

## Measurements

MediaPipe 0.10.33 processed each decoded frame in image mode. The two V3 takes and the previous B take were center cropped and reduced to the reference dimensions for measurement. Ranges below are p95 minus p05. Lip gap is the distance between landmarks 13 and 14. Brow distance averages 105–33 and 334–263. Facial distances are divided by outer eye-corner spacing (33–263) per frame. Head angles are estimates from the face transformation matrix. They differ from commanded pose.

| Clip | Yaw range | Roll range | Brow distance range | Lip gap p95 |
| --- | ---: | ---: | ---: | ---: |
| Nora, full upload | 13.74° | 13.94° | 10.4% | 23.9% |
| V3, full transfer | 10.36° | 9.02° | 8.2% | 20.3% |
| Previous B | 3.08° | 2.56° | 2.9% | 7.8% |
| Revised B | 7.72° | 6.16° | 8.2% | 14.3% |

Compare the two B takes to each other. Their words, delivery and duration differ from Nora's. The larger range is evidence of movement only. The revised B gap at the eight marked closures stayed under 0.4% of eye span. The largest adjacent change rose from 5.8% to 8.9% of eye span. Check the fast releases for abruptness. The side glance is visibly smaller than the source. Lateral displacement also overshoots the reference on the full transfer (eye midpoint range 0.624 versus 0.506 median eye spans). Check the collar and background near turns, teeth during sustained smiles and whether the look away fits B's words.

Both exported R0 traces validated (368 and 1,098 events). Decoded audio cross-correlation against each input peaked at zero lag. This checks timeline preservation, not perceived lip sync. Mean render through pipe write was 37.68 ms on B and 37.08 ms on the transfer. No compile, concurrent speech generation, encoder completion timing, browser or playout was used for this test. Both miss the 33.33 ms frame period even before the remaining work. The [earlier shared GPU experiment](COLOAD.md) measured a different pipeline.

## Reproduce

Start in the repository root with the approved assets, the pinned landmarker, the exact supplied file, and the original `v3/artifacts/expressive_b/master.wav` and `voice_b.mp4`. The latter two are generated by `python3 -m v3.motion.directed --expressive`. Use the existing R1 environment with FFmpeg, OpenCV, MediaPipe, SciPy, NumPy and CUDA PyTorch. Set `REFERENCE` to the local path of the supplied MP4. The reference hash and B master hash restrict the test to the inspected recordings. The reference extraction and B direction are specific to this pair.

```sh
flock v3/.gpu.lock python3 -m v3.motion.performance "$REFERENCE"
flock v3/.gpu.lock python3 -m v3.bench.performance_review "$REFERENCE"
python3 -m v3.eval.replay validate v3/artifacts/performance/reference/events.jsonl
python3 -m v3.eval.replay validate v3/artifacts/performance/voice_b/events.jsonl
```

The review command produces both labeled comparisons and `review.json`. The [revised plan](../../V3_ONE_AVATAR_PLAN.md#revision-after-the-nora-comparison) describes the next independent test. Do not promote the reference cache to serving assets.
