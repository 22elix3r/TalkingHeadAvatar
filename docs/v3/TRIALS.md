# How one avatar earns a demo pass

[Plan](../../V3_ONE_AVATAR_PLAN.md) · [22 development scenes](scenes.json) · [Research](RESEARCH.md)

**Proposed experiments, no recorded scores.** This adapts the [existing validation methodology](../v2/VALIDATION_PROTOCOL.md) to the new single-character goal. It can support claims about this one character, voice, room and machine only. No participant enrollment product or cross-identity performance claim is needed.

## The show test

Use a fresh offline start and an ordinary Chromium window at normal call size. No post-production. Give the caller goals, not avatar lines. Run once with a headset, once through laptop or desktop speakers, and once with a new caller who has not seen the script. Record a continuous view of the actual client and room sound with permission. Retain failed takes. A second machine used solely for measurement must do no inference.

| Minute | Caller direction | What a convincing call looks like |
|---|---|---|
| 0–1 | Join, stay quiet, greet, change volume | Already present, restrained breathing and gaze. No blank panel, lip chatter, delayed autoplay surprise or self-echo |
| 1–2 | Ask a real question about a birthday plan with two constraints | Specific short answer, believable vocal stress, synchronized visible articulation |
| 2–3 | Pause for a second halfway through a thought. Finish it. Change your mind | The person waits without freezing. They honor the correction |
| 3–4 | Say “right” as an acknowledgment, then use it as the answer to an actual choice | The same word leads to two different floor decisions |
| 4–5 | Interrupt mid-sentence, redirect and ask for a shorter answer | Stops promptly, mouth settles, attention returns, correct short answer. No ghost words |
| 5–6 | Tell a story for 45 seconds | Listening behavior follows the story with appropriate restraint. No deterministic nod loop |
| 6–7 | Ask for a sentence with names, numbers, /p b m/ and /f v/ | Same identity, plausible teeth, closures and timing, natural pronunciation |
| 7–8 | Ask a question about a prior answer. Make a second correction | Remembers what was delivered and updates it without contradicting the new instruction |
| 8–9 | Mute, unmute, turn the camera off and resume | Device states are truthful. No stale playback, self-talk or invented visual observation |
| 9–10 | Improvise, fall silent, return to the original plan, hang up | Character and voice have not drifted. Devices release and the next session starts clean |

Additionally inject permission rejection, blocked autoplay, input loss, brief network loss, dropped IDR, TTS stall, late callbacks, GPU worker exit and a second join. Expect bounded, explained recovery or a clean stop. Hang up during each initialization state. A script that sidesteps failure handling cannot pass.

## First experiments and decisions

1. **Silent ceiling.** Export a 25-cell grid (five yaw angles × neutral, blink, seal, open, rounded), then a 45 s continuous performance with 10 s listening, 5 s turn preparation and speech onset, 15 s fast/slow articulation, 5 s interruption and 10 s recovery. Use the actual camera crop, full background and encoded browser path when available. Before voice selection use known marks and a temporary synthetic test signal. Compare silent, voiced and compressed versions. Rate at normal speed before slow motion. Stop after two failed source/control revisions and run the alternative representation.
2. **Voice audition.** Freeze identical text, reference prompt and transcript where supported, mixed accents in caller input and an explicit target accent for the avatar. Use one matched voice, 30 lines including difficult prosody, and at least six 60 s passages. Randomize complete-text, paced streaming and browser Opus output. Record exact conditions, including initial text threshold. First compare dots with the Qwen control, then the survivor against MOSS if viable. Preserve all relative results and use fresh held-out material for the finalist. Evaluate a complete response to real dialogue, not an isolated greeting.
3. **Voice timing falsification.** After a stable initial clause, withhold later text for 500 ms and 1,500 ms. Log token input, first valid sound, first 80/160/300/500 ms of valid PCM, longest gap, silence, finish, late returns, EOS, GPU peak and compute-stop time. Repeat using captured CPU LLM arrival traces, punctuation changes and short text. Any runtime that must see the entire reply is labeled accordingly. Compare output intelligibility, repeated syllables, numbers, boundary clicks and cadence. No stale tail is allowed after cancel.
4. **Mouth test.** Keep search vocabulary and validation sentences disjoint. Hold out entire utterances and templates, including close paraphrases and uncommon sound transitions. Score the same PCM with ideal timing, offline teacher, oracle retrieval and low-lookahead retrieval. Sweep actual future context over 0/40/80/120/260 ms. Keep the short path only if perceptually adequate. Annotate at least 100 bilabial events and 100 non-closure controls. Measure event precision/recall with one-to-one matching within ±2 frames of reviewed visual contact, closure duration, false seals, duplicated teeth and /f v/ accuracy. Target closure F1 ≥0.90. Use natural anticipatory lip motion in the reference. Never retime an utterance after the fact to improve the score.
5. **Listening ablation.** Render the same 12 short dialogues with caller audio aligned, displaced by 1.5 s, or removed, holding answer PCM, actor intent outside listening, pose bounds and seed fixed. Include neutral narration and negative stories where nodding could be inappropriate. Ask which appears to follow, and why. Log first relevant cue, unnecessary nods, repetition and inappropriate affect. If people cannot tell the difference reliably, listener responsiveness is unproven.
6. **Overlap ablation.** Compare VAD-only, semantic endpointing, and endpointing plus overlap policy. Include matched-context pairs, disfluencies, ambient noise, playback echo and redirected questions. Report both sides of the confusion matrix and matched-pair accuracy. Score a pair only if both decisions were correct. Separate voice takeover from the Stop button.
7. **Co-load.** First feed recorded PCM to expose visual-only costs. Repeat with live TTS, then CPU LLM and recognition, then the actual browser, alternating test order between repetitions. Record 30-minute runs in desktop-only and defined CPU contention conditions. Reproduce starvation with controlled 40/80/160/320 ms injection at token, PCM, motion and encode boundaries. Count every failure. Confirm precisely which reserve emptied. Do not enlarge every queue globally.
8. **Final rehearsal.** Repeat on the same frozen build and at least three fresh starts. Run two hours of mixed speech/listening/interruption with an actual browser before showing. Final reliability qualification requires eight hours at one active session, periodic fresh conversations and a clean exit. The one-avatar demo does not imply hosted capacity.

## Acceptance card

These are proposed targets. Do not soften the numbers after looking at the results. Publish a miss, then create a new profile or fix the cause.

| Metric | Required outcome for the stated profile |
|---|---|
| Character | Stable same person and voice at start and finish. Zero visible identity switches, extra teeth rows, exposed mask edges, repeated idle loops, persistent lip quiver or blank transitions in the three show calls |
| Speech | No skipped, doubled or stale words due to transport, cancellation or segmentation. ≥98% critical names/numbers correct on a predeclared ≥100-item readback set, with acceptable pronunciation variants. Review with listeners |
| Interaction | ≤2% premature commits on held pauses, ≤2% false cancellations on benign overlaps, ≥95% genuine takeover detection, ≥90% matched-pair success, ≥90% contextual task completion. Count misses including silence, wrong correction and forgotten context |
| Response | From intended final caller sample to later of useful audible response and aligned speaking frame. Warm p50 ≤650 ms, p95 <1,000 ms, p99 ≤1,500 ms. Cold join to interactive character ≤5 s after model-ready. Report process cold start separately |
| Stop | Intentional vocal interruption onset to last stale audible content p95 ≤200 ms, p99 ≤350 ms. Report explicit Stop independently. Zero stale output after resume. Measure clean restart cost and visible handover gaps separately |
| A/V | Absolute **presentation** skew p95 ≤40 ms, p99 ≤80 ms, no excursion >80 ms lasting >250 ms. Separate content articulation quality from media-clock error |
| Picture | Actual 1280×720/30 output, ≥99% frames meet scheduled deadlines, no unexplained >100 ms stall in a show call. Count missing, duplicate and late frames and actual dynamic crop resolution |
| Render and voice engineering | At co-load, target render + composition + conversion + encode p95 ≤25 ms and p99 within one 33.33 ms period. TTS target RTF <0.7 and p95 to 160 ms useful PCM ≤250 ms. A pass on either never replaces call timing |
| Device | Entire local desktop ≤14,080 MiB planned operating peak. Report true known peaks and sampling limits separately. No out-of-memory, swapping on the critical path, growing outstanding surfaces, unbounded queues or steady resource climb |
| Human quality | Per-axis median ≥4/5 and lower 95% confidence bound on mean ≥3.5/5 for identity, lips/teeth, eyes, temporal stability, voice, prosody, face/voice fit, listening, responsiveness and overall naturalness. No critical defect hidden by a mean |
| Fault recovery | All injected failures stop safely or recover with clean state, zero stale callbacks presented and no device leaks. A degraded call is recorded as a failed quality run |

## Measurement and honest claims

**Playback.** Preserve a 48 kHz index ledger and add test-only equal-PTS clicks and flash markers, plus unique epoch-coded audio and frame marks around a hard cutoff. Record display and loudspeaker with a synchronized external camera/mic or photodiode and audio interface. Calibrate capture and display chain, frame exposure, sound travel and drift at start and end. Use an annotated near-end microphone channel and a separate output reference to distinguish overlap. Recheck with actual speech. A WebAudio analyzer, RTCP stats and frame callbacks localize faults but cannot certify acoustic playback alone. Report uncertainty. If uncertainty spans a threshold, label it unresolved.

**Trace.** Each run records code/diff digest, checkpoint and pack hashes, runtime flags, clocks and uncertainty, hardware, display, browser, audio devices, CPU and GPU contention, codec, pacing, camera permission, disabled features, cold/warm status, seed and trial order. Log bounded numeric events at input, revision, endpoint, first stable text, TTS horizons, pose, render, encode, send, decode, presentation, cancel, last stale and resume. Keep utterances and private recordings separate. Example schema for a future runner, with no invented timestamps:

```text
run, session, turn, epoch, seq, event, clock_id, monotonic_ns,
capture_sample, source_sample_start, source_sample_end, rate_hz,
media_pts, frame_id, queue_age_ns, service_ns, uncertainty_ns, outcome
```

**Timing.** Mark the intended end before evaluating the answer. Calculate `max(first_meaningful_audio, first_aligned_speaking_frame) − intended_end`. Count irrelevant filler, premature starts, wrong replies, timeouts and alignment failures as unsuccessful. Keep intentional backchannels separate. For the stop metric, include overlaps the system entirely missed. Label the last audible stale phoneme even if it occurs after apparent silence. Compare against the intended client clocks, never a server timestamp subtraction without mapping. Report p50, observed range and individual failures for small cohorts. Use at least 1,000 eligible turns for p95 claims, 10,000 for p99, confidence intervals by run/session block, and both success-only distributions and all-attempt violation rates. If these totals are missing, show-call screening can succeed while a percentile claim stays pending.

**People.** Begin with 12 independent listeners/viewers, at least five judgments per randomized item, 30+ scenes, separate audio-only, muted-video, combined and live evaluations. Include real authorized camera/speech examples as rubric anchors where available. Ask raters where the illusion broke and timecode each defect. Use 1 for obviously broken, 3 for plausible with distracting artifacts, 5 for natural webcam quality. Track ties, disagreements, device and intelligibility. Include at least ten unscripted callers beyond developers for the final interactive pilot. Estimate variance and size a new held-out test before declaring superiority. Use paired preference with ties worth half and a 95% lower bound >50% to promote a challenger, with no axis losing ≥0.2/5, WER worsening >1 percentage point absolute or p95 skew worsening >5 ms. Bootstrap callers, clips and raters, never individual frames. An inconclusive comparison stays open.

**Evidence to keep.** Freeze the run manifest, timing rows, admission/device trace, optical/acoustic calibration, scored fixtures, anonymized ratings, failure list and exact launch/recovery instructions. Keep a private uncut recording and diagnostic crops, plus a redacted summary. Retest the entire call if voice, tokenizer, character, render backend, motion index or playback buffering changes. None of the old V2 results can satisfy this card.
