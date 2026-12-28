# V3 implementation review • 28 December 2026

**Next milestone — prove the shot with one approved fictional adult.** The current checkout has three standalone experiments. It has no live audio-to-face driver, microphone conversation, streaming browser delivery or verified interruption at the speakers. The [V3 plan](../V3_ONE_AVATAR_PLAN.md) and [trial protocol](../docs/v3/TRIALS.md) define the exit criteria.

## Current R1 candidate

The user authorized hosted still generation for this step. The two source images were created with GPT Image and Gemini's built-in Nano Banana respectively. This relaxes the original local preparation target. Both room plates used GPT Image. The exact generator versions were unavailable. Subject masks, calibration, rendering and encoding ran locally. No generated assets or voice references enter Git.

I selected the Gemini still for further work based on its directional daylight, clear eye edges and restrained expression. This was a visual choice between two samples. The default [manifest](character/manifest.json) points to its unapproved local pack. Review the still and silent clip with the user before changing the approval flag. Standard qualifying preflight must continue to fail until then.

Both candidates ran through a five-yaw expression grid and 45 seconds of directed motion. The first automatic fit overcompressed the lips, squinted on blinks and failed rounding. A local sweep of LivePortrait latent directions informed by the [AdvancedLivePortrait expression editor](https://github.com/PowerHouseMan/ComfyUI-AdvancedLivePortrait/blob/main/nodes.py) yielded the shared sparse controls in the manifest. Judge the actual mouth shape even when optical flow reports distinct classes. The matched runs averaged 32.01 fps (GPT Image) and 31.60 fps (Gemini) offline, with 3 and 69 producer intervals over 33.33 ms respectively. These single runs cannot rank model speed or prove live playback.

The side-by-side file at `v3/artifacts/r1/compare-ai.mp4` has GPT Image on the left and Gemini on the right. It predates the silhouette feathering change for the cheek seam. Use `v3/artifacts/r1/selected/ceiling_45s_silent.mp4` for the revised candidate. At frame 459 the pale wedge beside the cheek was reduced, but a faint doubled crease remains near the mouth. Check the cheek, ear, chin, eyes and mouth through turns. 122 tests passed with offline mode and plugin autoload disabled. No generated speech drives these clips.

## Initial review before the character comparison

| Area | Local evidence on the RTX 4070 Ti SUPER | Remaining risk |
| --- | --- | --- |
| R0 replay | Offline fixtures exercise integer clocks, cancellation, tail handling and stale events. R0 accepted 1,351 portrait events and 843 speech events in separate runs after integration fixes. | The sender and receiver do not yet share a session clock. Two valid files cannot establish A/V sync. |
| R1 portrait | Human LivePortrait weights, a drawn test character and synthetic timing cues. Decoded 1,350 H.264 frames in 45 s at 1280×720 with zero identical adjacent frames in the first review run. | No approved portrait, matte or background. The drawing shows eyelid smearing and loss of lip detail on closure. Optical-flow separation alone cannot establish articulation quality. |
| R2 speech | Native dots paired BF16, synthetic reference, one warm baseline. First raw PCM at 148 ms, detected speech at 233 ms, 160 ms of detected speech at 322 ms, total RTF 0.554. Warm process memory sampled at up to 6,152 MiB. | The warm observation exceeds the 250 ms target. It is a single complete-text feed. Voice quality, paced input and latency percentiles remain open. |

The first R1 repeat averaged 31.12 fps offline. Render through the FFmpeg pipe took 31.14 ms at p95. Of 1,349 consecutive producer intervals, 89 exceeded 33.33 ms. A second repeat after the diagnostic keyframe fix averaged 30.76 fps, with 31.43 ms service p95 and 232 of 1,349 gaps over one period. Both runs include diagnostic overhead. Writing to FFmpeg precedes encode completion and display. The co-loaded target of 25 ms p95 through encode remains unproven. The original agent report counted zero late frames by summing selected stages, while its raw trace had four producer gaps over one frame period. Future reports separate service time, output intervals and playback evidence.

The paired voice probe withheld later token IDs after tokenizing the sentence. At 3, 4, 6 and 10 tokens the detected speech available before resume was 0, 130, 290 and 780 ms for a 500 ms hold, and 0, 130, 320 and 770 ms for a 1,500 ms hold. This establishes incremental synthesis at the token interface. A stable text prefix from real dialogue still needs testing. The detector counts samples after energy onset. It cannot establish the first intelligible word. The cancel probe interrupted between pushes, rejected three stale operations and did not drain the cancelled utterance. Native work in flight and receiver audio buffers remain untested.

## Review fixes and evidence

- Preserved native diagnostics, added canonical event export and cross-component tests, and distinguished prepared TTS chunks from emitted audio. Use `events.jsonl` for R0 validation. Older runs can be converted with `python3 -m v3.eval.probe_trace path/to/trace.jsonl`.
- Protected a new speech turn from a delayed cancellation and rejected PCM after EOF. Enforced the native runtime source digest and model hashes. Removed condition names and provider metadata from listener files.
- Replaced default facial measurement points on vetted portraits with explicit source marks, rejected unsupported crop geometry and fixed mislabeled expression samples. The original frame 505 was between articulation beats.
- 120 tests passed on the host and in a code-only export using the installed Python 3.14 environment. A wheel build succeeded. Use the repository checkout for scenes, references, experiments and tests. Fresh-machine provisioning is still open. The speech environment inherits host packages and the tokenizer warned about its regex. Check numbers and punctuation in listening trials.

Local artifacts under `v3/artifacts/` stay outside Git. The review artifacts are in `r1/review_gpu`, `r1/review_keyframes` and `r2/review_pair`. The runs used the installed caches and were serialized with `flock`. The speech rerun preceded the delayed-cancel guard. Regression tests cover that later change.

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest v3/tests -ra
ruff check v3 --exclude .local
python3 -m v3.portrait.render --preflight-only  # exits 2 while the character is missing
flock v3/.gpu.lock python3 -m v3.bench.ceiling --allow-synthetic-fixture --out-dir v3/artifacts/r1/repeat
python3 -m v3.eval.replay validate v3/artifacts/r1/repeat/events.jsonl
```

See [portrait instructions](portrait/README.md) and [speech instructions](speech/README.md) for assets and invocation. The paired rerun used the unconditional warm clip as a synthetic technical prompt with the exact `COLD_WARM_TEXT` transcript, full suite, seed 42 and both hold durations. It did not select the character's voice.

## Next work in order

1. **Review the selected face.** Follow the [character preparation guide](../docs/v3/CHARACTER.md). Review one original fictional adult at call size and full size. Require relaxed closed lips, clear eyes, soft lighting and visible shoulders. Prepare the clean background, subject matte, crop, landmarks and provenance described in the [manifest](character/manifest.json). Keep human approval explicit.
2. **Decide whether the face can carry a call.** Run preflight, calibration, the 25-cell grid and the silent 45 s clip. Inspect the encoded result at normal speed first. Check eyelids, gaze, teeth, lip closure, hairline, jaw and collar across yaw. Record defects by timestamp. After two failed source/control revisions, test the alternate representation in the plan.
3. **Test the shared GPU budget early.** Run a single controlled benchmark with the fixed portrait and streaming speech simultaneously. Time completed encoded frames, GPU contention, memory, underruns and onset. Compare against isolated runs. Profile the renderer and cache fixed voice conditioning before reducing visual quality. Audition anonymized paired voice samples, including corrections, numbers and sustained speech, against matched controls.
4. **Proceed to R3 after the shot works.** Drive that same character from actual PCM on held-out lines. Compare manually timed motion, teacher and low-lookahead retrieval. Require closure F1 ≥0.90 with the trial protocol and visual review. Next comes R4 browser playback and hard interruption, then R5 dialogue and R6 demo acceptance.
