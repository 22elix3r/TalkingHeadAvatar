# What would justify building the next avatar?

30 December 2026 · Research decision after six independent investigations · V3 runtime baseline f305cd8

**Do not scale the existing FlashHead training plan.** Keep it as a visual comparison and a source of failure cases. We have a repeatable discontinuity in its output and a counterexample to causal timing. The current live prototype also misses the playback budget and cannot see or hear the caller in its motion controller. No test establishes a ceiling for every learned renderer, or proves that a new portrait or a particular number of photos will close the gap. Implementation remains paused.

The most useful next deliverable is **one continuous, held-out shot of the new fictional adult using independently checked motion**. Can the same face turn, speak, blink, keep a smile through a closed mouth, then reconsider a reply without looking repainted? Test this independently of live speech and repeat the identical shot under load. A pass earns the conversation experiments. The final requirement remains a ten-minute, offline, unscripted 720p30 call on the 16 GB desktop.

## Evidence hierarchy

The [Nuplex review](NUPLEX_EVIDENCE.md) distinguishes Nora's scripted performance from Emma's published measurements. The [duplex design](DUPLEX.md) and [resource review](FEASIBILITY.md) define the existing controls and deadlines. The independent [appearance](APPEARANCE.md), [performance data](PERFORMANCE_DATA.md) and [skeptical audit](CONVERGENCE_AUDIT.md) reports preserve alternatives and dissent. They are working notes. Use the checks below when interpretations conflict. Treat labels of novelty, absolute impossibility, specific architecture dimensions, quality assurances and projected utilization in those notes as hypotheses.

| Decision | Supporting observation | Unresolved question |
|---|---|---|
| Retain the session actor, clock, interruption epochs, presentation instrumentation and replay controls | Same speech content in two producer tests gave 67.57 ms live and 30.35 ms replay p95 over 127 valid ticks each. Neither meets 25 ms. | Kernel contention, readback, queueing and language latency need separate observation. No measured 158% GPU utilization or full-call response p50 exists. |
| Exclude unfiltered FlashHead pixels as the primary training target | Six clips show a consistent change at group boundaries. A modified future changes earlier raw frames. | A student with constrained inputs and independently validated targets may avoid these errors. A failed teacher test cannot establish a bound on such a student. |
| Compare two new renderers using exactly the same controls | The existing comparison grid shows soft teeth in the Gaussian reconstructions, a mottled UIKA blink and a dark mouth interior in LivePortrait. The fixed views differ in framing. | These are visual observations on the old character, without matched exposure or a blinded study. Both proposed replacements remain unbuilt. |
| Give listening explicit caller input and persistent expression state | The current interface receives identical observations when two callers act differently over the same outgoing silence. | How much behavior can transfer across identities without imposing an unrelated performer's mannerisms? |
| Keep the voice decision open | The working voice supplied timing traces, with no completed character-fit audition. | Same speaker across natural emphasis, laughter, correction and interruption remains a separate test. |

## New checks on the saved runs

### 1. A discontinuity recurs outside the eyes

I decoded all six local `v3/artifacts/flashhead/*/take.mp4` files sequentially using OpenCV. For each transition into zero-based frame i, compute the spatial mean absolute difference of 8-bit grayscale images after conversion to float32. Divide the mean at positive multiples of 28 by the mean over other transitions. At 25 Hz each group lasts 1.12 seconds. That duration alone does not determine the model's lookahead.

For the codec control, use ffprobe picture types in display order. For each boundary, find nonboundary transitions with the same ordered pair of previous and current picture type in the same clip. Average those control means with one vote per boundary. Divide the mean boundary observation by that control. Repeat over the top-left eighth of the width and top quarter of the height, a background region in this composition.

| Take | Transitions at boundaries | Whole frame ratio | After picture-type matching | Matched background |
|---|---:|---:|---:|---:|
| b_42_512 | 10 | 1.440 | 1.335 | 1.317 |
| b_77_512 | 10 | 1.543 | 1.404 | 1.293 |
| audition_42_512 | 16 | 1.595 | 1.500 | 1.573 |
| audition_77_512 | 16 | 1.722 | 1.569 | 1.392 |
| warm_42_512 | 2 | 1.707 | 1.630 | 1.558 |
| warm_42_720 | 2 | 1.524 | 1.433 | 1.386 |

Phase zero was the largest of the 28 phase ratios on every take. The warm clips contain only two boundaries each. The clips share source material, and neighboring frames are correlated. A rank of 1/28 is descriptive. It is not a calibrated significance test. In B77 the matched background means were only 0.86 versus 0.66 grayscale units. That difference by itself does not establish perceptible flicker. The largest whole-frame boundary in B77 was frame 168, while the conspicuous smeared iris was at 252–253. The shifted run has a different blink trajectory. Do not infer that every group damages the iris or that the eye is the sole cause.

If retaining a video teacher, save linear or uncompressed output from the same state at several group offsets. Compare residuals after accounting for head movement, measure lid occlusion separately, and include a control encoded from a continuous source with identical codec settings. Reject direct supervision for a region if discontinuities follow the generation boundary or reviewers see defects. A whole-frame filter risks hiding genuine articulation.

### 2. The closure dispute was about exact frames

Reproduced with the geometry in [performance_review.py](../../../v3/bench/performance_review.py#L104-L173), CPU MediaPipe image mode, local face landmarker SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`. Resize the square image to 480² with area sampling, replicate 24 pixels at either side and divide distance 13–14 by 33–263. The eight inherited 30 Hz marks map to 25 Hz indices 22, 63, 80, 102, 153, 232, 246 and 257. I inspected seven successive mouth crops around each mark in both takes.

| Take | Gap above 0.05 at the marked frame | Above 0.02 at that frame | At least one gap below 0.01 within ±2 native frames |
|---|---:|---:|---:|
| B77 | 3/8 | 4/8 | 8/8 |
| B42 | 2/8 | 2/8 | 8/8 |

The extra B77 observation was 0.0263 at frame 232, becoming 0.0012 one frame later. The large 0.1157 at frame 102 became 0.0013 at 103. At frame 63 the mouth opened briefly between near-closures. None of these landmarks proves actual lip contact, its duration, or whether a consonant is early, late or duplicated. The ±80 ms diagnostic neighborhood is different from a future-input budget and from ±2 frames at 30 Hz. Neither 3 nor 4 is an established count of lost phonemes. Do not impose a global 80 ms offset. Use reviewed contact intervals, one-to-one event assignment, false seals and nonclosure controls from [TRIALS](../TRIALS.md).

### 3. The future changes the teacher's past

In v3/artifacts/forks/counterfactual_b_probe/seed_77_bg2/cutoff_s126720_f66, all seven WAVs had identical first 126,720 samples at 48 kHz, with three distinct continuations. The [fork runner](../../../v3/forks/runner.py#L983-L1061) compares the original RGB arrays before lossy decoding. Recheck cutoff_summary.json, pairwise_post_branch_rgb_diffs, by_causality_zone, mean_of_mean_abs_rgb. Units are mean absolute 8-bit RGB change between corresponding frames in two branches.

| Change with state held fixed where applicable | Frames 56–63, earlier than allowed | 64–65, within 80 ms | 66–83, after change |
|---|---:|---:|---:|
| Identical replay | 0 | 0 | 0 |
| Stop, matched noise | 2.037 | 5.333 | 5.741 |
| Different suffix, matched noise | 2.731 | 6.293 | 6.631 |
| Change noise, same continuation | 2.171 | 3.237 | 3.206 |

At frame 56 the matched-noise suffix change already gives 1.077 mean absolute change, 400 ms before the audio diverges. Earlier frames were shared by construction. This single fork rejects prefix invariance for this teacher configuration. It does not show how many milliseconds the student needs or establish that speech sensitivity means correct speech. Avoid using a speech-to-noise variance ratio as a label of anatomical correctness. A live model with identical committed text, seed, visible history and permitted samples must be invariant to an unseen suffix. Vary committed text in a separate trial.

## The testable design

**Make agreement between independent sources a training constraint.** The core risk is that one plausible picture silently supplies false supervision for how the person moves. Keep three kinds of evidence separate. Reference pictures constrain visible material and shape. Approved paired conversations constrain behavioral timing. Actual outgoing audio and reviewed contact intervals constrain articulation. Train them together only after each works independently. A novel contribution is possible in how the controller decides which facial actions can persist across alternative replies while respecting the face's physical constraints. The claim must survive comparison with simpler conditioning.

1. **Review the incoming character before expanding it.** Start with whatever references are available. Lock one fictional adult, room, light, camera perspective and wardrobe. Identify which surfaces are actually observed. Prioritize small left and right turns, relaxed and intentional closed lids, visible upper teeth, wide and rounded vowels, a closed smile, and an asymmetric listening expression. A count of 10, 12 or 24 pictures carries no guarantee. Derive missing views only as explicitly synthetic hypotheses. Reject inconsistent teeth, hairline, eye spacing or identity. Do not evaluate against a generated view from the same training process as if it were independent evidence.
2. **Pit two representations against each other.** Fit the same geometry, lids, globe and upper/lower dental anchors, neck, collar, hair and lighting. A uses deformable surface-bound Gaussians with a small expression-dependent appearance correction. B uses textured geometry for opaque skin and oral surfaces, with fine splats for hair, lashes and boundaries. Compare both to static color and to a simpler image-based baseline. [GPiCA](https://arxiv.org/abs/2512.15711) and [MeGA](https://arxiv.org/abs/2404.19026) establish hybrid precedents with richer supervision. Sparse stills do not establish equivalent fit. Test residual effects of local stretch and view direction by disabling each separately.
3. **Challenge dynamic appearance.** Return to the same measured jaw and head pose from opening and closing, then repeat while smiling. Hold out combinations of yaw, gaze and expression from fitting. Compare position-only conditioning with an otherwise matched model that also observes velocity, lid phase and recent contact. Test whether allowing brief motion history improves folds and occlusion without accumulating texture drift on repeated returns to neutral. Separate stable skin landmarks from moving reflections. Reject a residual that moves a tooth relative to its arch or hides iris defects by blurring. If only one static frame works, revisit coverage or representation before dialogue integration.
4. **Study listening without leaking the answer.** [Seamless Interaction](https://github.com/facebookresearch/seamless_interaction/tree/b61b0324461f05221659cc38a1130f854fdd2855) documents paired material, gaze encodings, validity masks, 48 kHz audio, movement and body signals. The README maps FAUValue to **24** dimensions. [The v4 feature list](https://github.com/facebookresearch/seamless_interaction/blob/b61b0324461f05221659cc38a1130f854fdd2855/src/seamless_interaction/constants.py) names arrays without proving their exact shapes or compatibility. Verify headers, clock mapping, missing modalities, gaze convention and cross-mic bleed on one authorized training pair before scaling. Treat gaze features as encodings, not physical angles. No fixed 46-channel assumption, profile-based personality inference or guarantee of alignment. Reject passive lip motion driven by the caller.
5. **Protect held-out data.** For [DualTalk](https://huggingface.co/datasets/ZiqiaoPeng/DualTalk_Dataset/tree/main), inspect a training subset only after access, terms, storage and safe archive parsing are established. Keep test and out-of-distribution archives untouched for final evaluation. Never fit on them to save disk. Split by speaker, recording and phrase family before generating alternatives. An illustrative 50 participant-hours at 96 half-precision values × 30 Hz and 40 × 50 Hz takes 1.64 GiB before metadata. The same duration of raw mono 48 kHz int16 takes 16.09 GiB. Stream and discard temporary data only after checking a real authorized sample. No dataset access, shape validation or training fit is claimed.
6. **Link language, voice and motion at presentation.** Use the [shared state experiment](DUPLEX.md) with caller-conditioned and time-shifted controls. Deliver speech only from stable content. Cancel words while preserving compatible expression, gaze and physical velocity. Compare 0, 40 and 80 ms of committed outgoing audio against an offline longer-context diagnostic. Test phoneme assistance only if the chosen provider actually supplies reliable timing. A smile surviving a correction is useful only while socially appropriate.

## Order of proof and stop rules

| Trial | Decision rule | If it fails |
|---|---|---|
| Appearance with reviewed motion | Freeze the same shot and motion across all arms. Include unseen combinations, a blink during a turn, teeth, a closed smile and quiet listening. Use the [blind quality gates](../TRIALS.md). Look for a sustained defect in any critical region. | Isolate identity inconsistency, missing surfaces and decoder failure with held-out views. Do not start mass synthesis. If neither arm passes, revisit supervision and establish what extra evidence is needed. |
| Playback in parallel with appearance | Use a measured cheap proxy initially, then the actual winning shot. Profile fresh voice against replay, single ownership, copies, completed encode and inference bursts. Require co-loaded p95 ≤25 ms, p99 within 33⅓ ms, total desktop ≤14,080 MiB. | Change scheduling or representation and repeat. A fast proxy never qualifies the final image. No projected millisecond table counts as a pass. |
| Articulation and listening | F1 ≥0.90 on ≥100 held-out bilabials plus ≥100 non-closures. For appropriately timed responses, require paired preference lower 95% bound above 50% over both shifted and simpler controls. Count incorrect agreement. | Reject the failing module or extra loss. Retain the simpler variant if equivalent. |
| Actual call | Meet [all trial gates](../TRIALS.md), including ≥99% picture deadlines, warm median ≤650 ms to useful aligned response, stale speech p95 ≤200 ms and zero stale content after resume. Test speakers, headset and an unfamiliar caller. | Do not claim readiness from a rendered file. Retain every failed take. |

The supplied Nora introduction remains a comparison for visible performance only. Compare matched call-size clips blindly, including a muted pass and a combined pass. Never train on Nora or reuse her motion. Comparable live dialogue is required for an interactive parity claim. No renderer was selected, no new character was generated and no application code changed.
