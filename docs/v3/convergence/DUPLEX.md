# What should the face do when the caller changes direction?

29 December 2026 · Research only · Local baseline f305cd8 · [Nuplex evidence](NUPLEX_EVIDENCE.md) · [Hardware feasibility](FEASIBILITY.md)

**Decision.** Keep the audio clock, generation epochs, replay controls and measurement tools. The present motion driver cannot produce caller-specific listening because it never receives caller evidence. It also couples a phonetic mouth shape to smile width. A different reference image may improve appearance, but it cannot resolve either limitation. The experiment below tests whether the avatar can reconsider a reply without visibly resetting the person.

Consider an interruption in the middle of a cheerful answer. The avatar must yield the floor, stop producing the old words and listen. A blink in progress should finish. The jaw should decelerate. Amusement can persist briefly or turn to concern depending on what the caller said. An instant neutral face, frozen smile and continued articulation of discarded speech are three different failures. Score them separately.

## 1. What the current system actually does

### Control replay during a vowel

The [portrait contract](../../../v3/portrait/contracts.py#L25) assigns both vowel width and smile width to spread. Closure also attenuates cheek and positive spread in [constraint enforcement](../../../v3/portrait/contracts.py#L202-L217). During listening the [articulator](../../../v3/live_motion/articulation.py#L159-L170) moves width toward 0.02 with an interrupted time constant of 44 ms in the [default configuration](../../../v3/live_motion/contracts.py#L142-L155).

Reproduction on the ignored local v3/artifacts/live_bench/paired02/live files uses a fresh default [Motion](../../../v3/live_motion/driver.py) and only epoch 1. For each row j of packets.json in that epoch, read 3,200 bytes at file row offset j × 3,200 in audio.pcm. Start pts at zero, advance it by 1,600 samples per step and set listening when the valid sample count is zero. Save the snapshot after maximum spread, tick 38. Restore it, call interrupt, and feed six silent listening ticks in a fresh epoch starting at pts zero.

| Elapsed after interrupt | Spread | Cheek | Jaw | Seal |
|---|---:|---:|---:|---:|
| At cut | 0.497 | 0.051 | 0.447 | 0.000 |
| 33 ms | 0.231 | 0.041 | 0.182 | 0.098 |
| 67 ms | 0.079 | 0.034 | 0.052 | 0.177 |
| 100 ms | 0.032 | 0.030 | 0.014 | 0.207 |
| 200 ms | 0.014 | 0.023 | 0.000 | 0.220 |

These are control values during speech release. This experiment did **not** establish that an intentional visible smile disappears. Use the identical vowel with neutral and smiling direction, then interrupt both. Repeat with smiling lips sealed on /m/, a head turn and a blink. Compare the present shared control with separately supervised upper-lip, corner, cheek and lid motion. Couple them through physical contact and measured tissue deformation. A smile must remain possible with touching lips. A separately animated mouth must never slide over the turning face.

### A packet can precede useful speech

For each valid 48 kHz mono signed 16-bit tick, compute the square root of the mean squared integer sample value in float precision, excluding padding. Measure the first packet above the chosen threshold from each speak command using the [paired trace definition](FEASIBILITY.md).

| Condition | First valid packet | First tick with RMS >100 | RMS at that crossing |
|---|---:|---:|---:|
| Live turn 1 | 353.9 ms | 533.3 ms | 651.3 |
| Live turn 2 | 355.3 ms | 478.4 ms | 289.2 |

Using 150 or 250 gave the same crossing ticks. At 320 or 500 the second turn moved to 535.0 ms. With the same valid PCM, replay crossed 100 at 163.7 and 130.6 ms. Raw amplitude is only a diagnostic. A quiet consonant can matter. Do not trim low-energy starts to improve timing. The traces lack a caller endpoint, recognition, dialogue, output device and actual aligned display. Two examples cannot establish a percentile. The [buffer calculation](FEASIBILITY.md) separately rules out buying smooth playback with additional start delay at these service times.

## 2. Compare mechanisms before adding complexity

| Candidate | Strongest case | Critical challenge |
|---|---|---|
| Current outgoing speech driver with improved appearance and autonomous idle motion | Cheap, repeatable and easy to time. Useful negative control. | Same outgoing silence gives the same state for conflicting caller events. Randomness cannot supply the missing information. |
| Independent floor classifier, streaming voice and caller-conditioned motion | Simplest serious competitor. It can react during silence and is easy to ablate. | A nod may commit to a proposition the language component rejects. Test identical speech with changed conversational implications. |
| Joint audiovisual predictor with private dialogue state | Can learn rich dependencies and natural timing from coupled performances. | Does it retain controllable character identity, meet local deadlines with the full voice, and recover partial words? No evidence yet of local fit. |
| Shared persistent performance state with explicit revision and physical continuity | Allows different update rates, a common intent for speech and face, and direct accounting for what the caller actually heard. | More supervision and bookkeeping. Reject the extra machinery if a simpler caller-conditioned model performs equally well. |

[FacePlex](https://arxiv.org/abs/2606.30145) studies anticipation and semantic reactions. [AVTR-1](https://arxiv.org/abs/2609.22913) studies both participants and scheduling. [SubtleTalk](https://arxiv.org/abs/2608.06408) separates dynamics weakly tied to speech. [Joi 1](https://arxiv.org/abs/2612.35768) provides a streaming generation comparator. [X2Streaming-TTS](https://arxiv.org/abs/2608.18661) addresses stable streaming text and inherited speech state. These are research antecedents. None of these citations validates performance on our machine or discloses Nora's internals.

## 3. The proposed learning experiment

**Question.** Can we predict which pieces of an expression a person can carry across several possible replies, while learning how to release the rest when a prediction is wrong? The proposed contribution is training on alternatives sharing the *same already presented history*, together with a measured cost for inappropriate actions and a cost for doing nothing when acknowledgment is called for. Predicting motion ahead of audio, sharing state and using a separate renderer already have precedents. Novelty remains open.

1. **Branch the conversation.** At an ambiguous prefix create plausible continuations including agreement, correction, hesitation, a benign interjection and a true takeover. Vary delivery and timing independently. Include a matched branch with no cue. Hold the avatar's visible starting state and heard words fixed. Split by conversation family, caller and recording session before expansion.
2. **Annotate commitments.** Reviewers label presence, direction, acceptable timing interval and meaning of possible gaze shifts, nods, smiles, pauses and speech preparations. Label multiple acceptable responses. A look of attention can survive a correction. Agreement or preparation for a particular word may become invalid. Track disagreement explicitly. Use approved original performances or reviewed synthetic examples. Never train on the supplied Nora clip. Still references alone do not supply expression trajectories.
3. **Train a causal predictor.** From observed caller events, delivered self-history and current physical pose, predict a distribution of next actions and their safe duration. At training time only, use alternative endings to identify premature commitments. Penalize unsafe actions, missed opportunities and implausible discontinuities at the cut. Score speech contacts against the surviving actual PCM. Preserve distinct alternatives instead of averaging a shake and a nod. Compare against identical training data without the branch labels.
4. **Train recovery.** Sample cuts inside vowels, closures, blinks, smiles, glances and head turns. Start from the last displayed state and velocity. Reconcile with the last played sample even when picture and sound differ. Teach word-specific motion to release, ongoing body motion to continue and affect to update as new evidence arrives. A fake smile held through bad news is a negative example.
5. **Disprove shortcuts.** Time-shift cues by 1.5 s, shuffle speaker identity, vary silence duration, replace the suffix and mute one modality at a time. Under fixed seeds and identical available inputs, changing an unseen future must never change earlier outputs. Compare rates of stillness and gratuitous motion. Without credible matched examples, defer training and test the simpler caller-conditioned baseline.

## 4. Execution contract to test

All rates below are proposed initial settings. They are not Nuance specifications or measured budgets. One session actor orders events on a 48 kHz timeline and carries turn, epoch, evidence cutoff, exact sample range and sequence. Keep a bounded history and reject stale callbacks.

| Cadence | Inputs and state | Decision |
|---|---|---|
| 10 ms | Microphone, reference to played sound, echo estimate and capture timestamps | Retain raw and echo-reduced evidence for double-talk decisions. Test headset and speakers. |
| 20 ms | Caller prosody, voicing, onset, self-audio and uncertainty | Update takeover evidence continuously. An urgent stop can bypass every slower queue. |
| 40 ms | Current floor, preceding question, provisional transcript with revisions, overlap and available visual cues | Distinguish acknowledgment, answer, interruption, side speech and ambiguous overlap. Acknowledge uncertainty. |
| 80 ms plus event updates | Intended act, affect, gaze target, expression phase, posture, velocity, confidence and recent presented history | Select a compatible partial reaction, keep listening or prepare speech. Language runs independently. |
| On stable text and PCM arrivals | Revisable language prefix, delivery intent, emphasis and sample ranges | Generate speech under the same intent. Correct articulation from actual PCM. Limit outgoing acoustic lookahead to 3,840 samples. Never use future caller evidence. |
| 30 Hz | Joint head, eyes, lips, teeth, neck and torso state every 1,600 samples | Render, encode and acknowledge actual presentation. Retain snapshots at candidate resume boundaries. |

A 5 Hz camera can take 200 ms just to observe a change. A recognizer waiting for 320 ms chunks also misses the proposed interruption budget on its own. Neither should block the stop path. At 4–6 Hz, one laughter cycle takes 167–250 ms. An 80 ms update cannot confidently label laughter from periodicity alone. Allow an uncertain orienting response before a socially specific reaction.

**Separate four kinds of history.** Private candidate text, voice and facial plans can be discarded freely. Prepared but unsent media can be cancelled by epoch. Media already submitted to a receiver needs a confirmed discard or a safe replacement boundary. Physically played samples and displayed frames are irreversible. Retain only delivered words as spoken history, track a partial word explicitly and keep the last visible pose independently. If output acknowledgments are missing, bound the uncertainty and stop cleanly before resuming. Never assume a sender flush clears the speakers.

**Voice is part of the performance.** The [current adapter](../../../v3/live_voice/client.py) receives text per stream call and yields PCM. This does not prove it accepts incremental language revisions. Withhold continuation text for 500 and 1,500 ms. Compare full text, paced prefixes and real CPU language arrivals. Include changed punctuation, emphasis, quiet reassurance and amused interruption. Log first useful PCM, gaps, repetitions, pronunciation, held stress, stale words and recovery. Keep the technical voice as a timing control. Audition the selected speaker on approved material with audio alone, then synchronized footage. Reject a faster voice that loses identity, emotional range or compatibility with the face.

## 5. Experiments that decide whether to proceed

1. **Floor decisions first.** Adapt the [ECHO paired protocol](https://arxiv.org/abs/2609.17360). Reuse the exact same “Right” recording as a continuer during an explanation and as an answer to a pending choice. Include off-topic speech, speaker echo, laughter, a held pause and “Book, um… actually don't.” Compare activity detection, semantic endpointing and contextual overlap. Both sides must pass for pair credit. Require ≥90% paired success, ≥95% true takeovers, ≤2% false cancellations and ≤2% premature commitments. Track missed takeovers even when no stop was issued.
2. **Separate appearance from behavior.** With the new identity, supply reviewed ideal motion first. If eyes, teeth, skin, occlusions or identity still break, change the representation or supervision before training the conversational policy. Then freeze the renderer and compare autonomous, shifted, simple caller-conditioned and branch-trained motion. Include a long silence, an unseen line, a smiling /m/ and a blink interrupted mid-turn. Mark the exact frame and defect.
3. **Test incremental benefit.** Use at least 30 scenes, 12 independent raters and five judgments per item. Compare muted, audio-only, combined and live conditions. Require a paired 95% lower preference bound above 50% against the simpler controller, no material regression under the [trial rules](../TRIALS.md), and per-axis median ≥4/5 with lower 95% bound on mean ≥3.5/5. Require closure F1 ≥0.90 on at least 100 held-out bilabials and 100 non-closures. If the advantage disappears with matched motion energy or false agreement increases, reject the added objective.
4. **Test under contention.** Run local recognition and dialogue with speech, rendering, transport and Chromium for ten minutes. Enforce the [single-device gates](FEASIBILITY.md). Measure useful audio and aligned picture from the intended caller endpoint, whichever arrives later. Target warm p50 ≤650 ms and p95 <1 s. From true interruption onset to last stale sound require p95 ≤200 ms and p99 ≤350 ms, with zero stale content after resume. A ten-minute run screens for failures. Reserve percentile claims for the sample sizes in the protocol.

The strongest negative results today concern the missing caller input and the observed delivery deficit. The smiling interruption, incremental voice, whole-call resource budget and visual ceiling remain open. No new model, character, training run, hosted call or human evaluation was used in this review.
