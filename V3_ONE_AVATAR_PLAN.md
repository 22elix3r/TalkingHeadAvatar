# One face, one voice, one 16 GB GPU

**Research plan • 29 December 2026 • [Measured V3 status](v3/STATUS.md) • Motion and live playback remain open**

[Why V2 feels wrong](docs/v3/AUDIT.md) · [Research and source inspection](docs/v3/RESEARCH.md) · [Trial protocol](docs/v3/TRIALS.md) · [First test scenes](docs/v3/scenes.json)

## The demo we should build

Open a call. A believable person is already there, in a coherent room, making eye contact, breathing and listening. Ask a question, hesitate for a second, then finish it. Say “mm-hm” during the answer and the character continues. Say “Wait, I meant Thursday” and the character stops, follows the correction, and remembers exactly what was discussed. Leave ten seconds of silence. The person still feels present. Run this for ten minutes, unedited, on the actual desktop with the internet disconnected.

Build **one original, fixed, adult character** with a single directed voice, speaking English in a chest-up webcam shot. No onboarding other than device checks. A fictional identity avoids making a specific person's replication a prerequisite. Make the shot excellent at normal call size, including the eyes, teeth, hairline, shoulders and background. A moving face pasted on a frozen bust fails. Disclosure that this is an AI stays visible.

- **Hardware contract:** one RTX 4070 Ti SUPER (16,376 MiB observed), Ryzen 5 7600X, roughly 30 GiB usable RAM, browser on this same machine. All live inference, including language and speech, runs locally. All preparation must also fit this machine, in separate passes. No purchased inference, second GPU, hidden API, downloaded demonstration video or prewritten answers in the qualifying run.
- **Shot contract:** 1280×720 at 30 distinct frames/s, approximately 320–400 px face height, restrained camera-facing conversation, plausible small turns, fixed camera and lighting. Start with ±12° yaw, ±7° pitch, ±5° roll. Prove those bounds. The 512² moving region lives inside a composed 720p shot. Report both resolutions. Extreme poses and hands crossing the face are outside this framing.
- **Interaction contract:** continuously process both sides while talking, including overlap, feedback, self-repair and voluntary silence. Give the caller optional self-view and camera-based attention cues with explicit permission. The avatar must still listen well with the camera off. Object recognition or open-ended visual reasoning would require a separately measured vision model. Never claim to see something the system has no evidence for.
- **Product boundary:** one polished local research demo. No external accounts, user capture or training pipeline, character library, multi-tenant service, admission sweep or virtual camera work on this path. No data from older caches is an implicit character choice. Qwen3-TTS is a control. Voice selection is open.
- **Execution boundary:** new code under `v3/` with its own dependency locks and artifact store. V1 and V2 stay reproducible references. No V2 runtime imports or schema migrations. Keep the useful tests as behavioral requirements. The previous P02–P09 sequence applies only to V2.

## Current decision after the 720p FLEX-1 trial

The [full-shot comparison](docs/v3/FLEX1_CALL.md) shows that the earlier controller left useful expression range unused. The revised direction still leaves soft teeth and glassy eyes. Keep this 3D head for geometry, controls and timing comparisons. First try a short offline video performance of the same character with FlashHead Pro. Require a visible improvement on unseen material before learning expression-dependent appearance from paired frames. Keep the live driver independent of the Nora footage. The following comparison history provides context for this decision.

## Revision after the Nora comparison

The user selected the supplied Nuance Labs Nora video as the quality reference. It shows a scripted performance with visible movement through pauses. The clip alone cannot verify its runtime architecture, response latency or hardware. Our qualifying shot must hold up with fresh dialogue. Keep the still and B's exact PCM fixed during visual comparisons.

**Decision.** Retire tuning individual pulses as the main approach. A closed lip can be timed correctly while the face looks disengaged. Use the [two reference diagnostics](docs/v3/PERFORMANCE.md) to distinguish two problems.

1. **Can the renderer show the performance?** The transfer still fell short in user review. See the [3D head comparison](docs/v3/GAUSSIAN_DECISION.md) in §1.2 and the [full-shot results](docs/v3/FLEX1_CALL.md). Inspect the same moments at 4.4, 8.6, 18.1 and 21.5 s for teeth, jaw slip, background movement, eye asymmetry and collar separation. Keep the reference diagnostic local. Matching landmark ranges alone cannot approve a face.
2. **Can different words keep the acting?** Compare the two B takes at the same sample indices. Score articulation separately from gaze, expression and posture. Remove the reference dependency next. This step uses a clip to diagnose expressive capacity, never to qualify live playback. Do not package the clip, its extracted motion, the reference audio or time-indexed gestures with the runtime.
3. **Generate a new performance from the conversation.** First run three short unseen B lines covering correction, emphasis and a soft reply. Hold directions fixed while varying the words, then repeat the same audio with two intents. Use one continuous posture state with lateral weight shift, depth, shoulder lag and breathing. The director proposes gaze targets and phrase accents with a hold and release. Eye closure, brow motion, cheek lift and mouth-corner tension share the same gesture envelope. Drive speech-specific jaw, lip and tooth visibility from §1.4 with separate closure constraints. The director may anticipate committed intent. Acoustic motion must stay within the measured 80 ms future PCM budget. No reference-frame lookup, hand-timed words or future text on the live branch.
4. **Test removal of each source of information.** Compare the privileged transfer, B with reference gestures, then the independent driver. Run the independent driver with and without body placement, coupled upper-face motion and phonetic context. Keep framing, compression and audio fixed. Include listening and an interruption mid-gesture. Stop if old speech survives the cutoff, if eyelids or mouth snap on resumption, or if the head freezes while awaiting text. Advance to the held-out R3 protocol only after the short independent test works.
5. **Restore the compute margin in parallel.** Measure the new layer in the existing GPU benchmark. Compare GPU-resident composition and encoder handoff against today's readback and FFmpeg path. Profile the portrait warp and decoder, then test fixed voice conditioning reuse and single-owner scheduling. Repeat alternating isolated and simultaneous runs. The 30 fps file clock and the throughput of an isolated renderer cannot establish success on the shared GPU.

## The research bet

**Spend compute on movement and timing. Reuse the identity.** High-quality still appearance, plausible articulation and responsive listening have different computational needs. A full video generator solves all three afresh at a cadence the desktop may not sustain. A bare face rig loses the texture and small behaviors that sell a real call.

I would build a **fixed neural portrait driven by two independent signals**. One determines what this particular voice does to this particular mouth. The other determines what the person does with their attention, posture, eyes and expression throughout a conversation. They share one continuous performance and one audio timeline. The character does not reset between replies.

The experiment specific to this project is to **use the same synthetic voice and face during preparation and serving**. Precompute a small database of validated *motion transitions* for that pair, indexed by the actual sound and phonetic context. At runtime retrieve trajectories, correct them against the PCM about to play and render from one stable appearance. Reuse the expensive offline lip model only to prepare examples. No user footage, fitted individual network, live teacher or prerecorded answer is required. This combines ideas from [Video Rewrite, LivePortrait, Emo-LiveSync, FacePlex and duplex schedulers](docs/v3/RESEARCH.md). The combined result and any claim of novelty remain open research questions.

Three claims are worth testing before building the full application.

| Hypothesis | Cheapest decisive test | If it fails |
|---|---|---|
| A fixed portrait can look like a camera feed through ordinary conversation | Render the same 45 s acting direction with hand-authored perfect timing, then examine the actual encoded output with the sound off | Fix the appearance or change representation before optimizing ASR or TTS |
| A small causal motion search can approach the offline teacher on unheard speech | Compare manual timing, offline teacher, retrieval with ideal phonetic boundaries, and live PCM retrieval on identical held-out utterances | Isolate feature timing from decoder limits. Use a measured streaming neural articulator if retrieval fails |
| Meaningful listening can survive simultaneous local inference | Play the same caller signal correctly timed, shuffled and suppressed, with identical avatar words and random seed. Blind-test the result under speech/GPU load | Fix floor decisions or acting. More idle animation cannot pass this test |

**Stop rule:** if the ideal driver looks artificial, changing the scheduler cannot rescue this portrait. If the ideal driver is good but the live version fails, keep the portrait and fix the measured difference.

## 1. Build the person before wiring the conversation

### 1.1 Art direction and source

Create one high-resolution, original photorealistic adult portrait, provisionally a warm, understated conversational partner. Use a real webcam perspective, diffuse side light, slight asymmetry, visible sclera and eyelid edges, relaxed jaw, lips gently touching, natural skin detail, stable soft background, uncluttered hair, simple collar and shoulders. Avoid beauty filtering, studio anchor posture, a permanent smile, reflections across eyes and stray hair crossing lips. Review at 100% and at call size. Reject a questionable still before animating it.

The fixed pack contains the full backdrop, subject matte, face crop transform, ear/hair/neck boundaries, shoulder anchors, neutral eyes and mouth, oral-interior references for the same identity, a voice prompt with transcript, and a short performance guide. Derive variations from the approved source, inspect them for identity changes and discard inconsistent mouth interiors. Keep an immutable source, version the derived pack, record dimensions, color space, model/basis hashes, pose conventions and provenance. There is one read-only selection at startup.

### 1.2 Make the visual ceiling test first

1. **Build a deterministic pose bench.** Use the human LivePortrait appearance encoder, motion extractor, stitching and warp/decoder modules as parts. Compute canonical features and keypoints once. Probe each local control with small positive and negative changes. Measure effects at eyelids, pupils, brows, mouth corners, inner lip gap and chin. Store finite-difference responses and a safe range for this source. Manually mark the single crop if it simplifies detection. No magic equality between ARKit, FLAME, Claire or latent keypoints.
2. **Separate expression from pose.** Fit bounded control directions for jaw, seal, spread, round, labiodental contact, cheek, blink, squint, brows and gaze. Solve a small regularized least-squares problem over observed landmark displacements. Penalize leakage into the opposite region. Require distinct closed /m/, open /ɑ/, rounded /u/ and /f/ shapes at center and both yaw limits. Apply head rotation once. A scalar mouth-open slider cannot meet this test.
3. **Compose the whole shot.** Render a 512² face/upper-neck region from cached features. Deform a layered hair/neck/collar/shoulder mesh in camera space with the same head transform plus slower shoulder and breathing curves. Feather along stable boundaries in linear light, preserve opaque hairline details, use temporally stable masks and restore the original background in newly exposed regions. Test the jaw against the collar and ear boundaries in motion. Avoid a second whole-frame face enhancer.
4. **Test anatomy at full resolution.** If the decoder invents unstable teeth, test an occlusion-masked oral interior using a tiny, curated same-character atlas indexed by opening, roundness and yaw. Warp in mouth-local coordinates behind the inner lip contour. Fade only inside the aperture. At seal, interior alpha is zero. Never crossfade two sets of teeth. Ablate this layer. Remove it if it creates seams.
5. **Screen the ceiling.** Render a blink, gaze return, breathing, a suppressed smile, quiet listening, question, short laugh, open vowels, “Bob packed my blue mug”, rapid speech and an abrupt stop. Evaluate raw and encoded side by side. Save diagnostic crops and a continuous clip. A visible loop, face sliding over shoulders, rubber cheeks, changing teeth, glass eyes or a wobbling background is a failure even when a similarity score is high.

**Bounded comparison, revised 29 December.** Test [UIKA](https://github.com/ant-research/UIKA) against the existing portrait with the [same camera, B audio and performance targets](docs/v3/GAUSSIAN_DECISION.md#acceptance-sequence). Its public release exposes rig controls and a cacheable canonical Gaussian head. Add the [FlexAvatar++ reproduction trial](docs/v3/FLEXAVATAR.md#local-reproduction-plan) using Kirschstein’s separately released FLEX-1 to test expression-dependent rendering. Compare raw and fitted identity before adaptation. Only investigate a Wan camera LoRA if the turn fails because of missing views. No matching Peng et al. ++ checkpoint was verified. Check tooth visibility, gaze, head rotation versus inverse camera motion, covariance and transparency before any renderer migration. Use the exact supported basis. Retain the background and torso compositor. Try one Blender-authored correction only for an isolated defect in an otherwise convincing shot. [LAM](https://github.com/aigc3d/LAM) remains the fallback if UIKA cannot be provisioned or safely driven. Keep LivePortrait as the baseline until the challenger passes both perceptual and shared GPU trials. If the 3D head loses identity or acting quality, reopen visual research.

### 1.3 Give this person a voice

First experiment with **[dots.tts-mf-2steps-stts](https://huggingface.co/dots-studio/dots.tts-mf-2steps-stts)**, using its native incremental session. Compare **[MOSS-TTS-Realtime](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Realtime)** and the existing Qwen3-TTS Base 1.7B family under matched conditions, sequentially. These are engineering candidates. No verified local human-preference winner was found. The rationale, exact revisions, limitations and higher-memory challengers are in [the research notes](docs/v3/RESEARCH.md).

- Design one original voice offline, for example with [VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) or another cleared synthetic source. Audition a handful of directions against the still. Choose a conversational register, unobtrusive accent, distinctive but understated rhythm, credible low notes and audible breathing without hiss. Reject a weak prompt. Use the same clean prompt and exact transcript where supported. A voice design tool need never run during the call.
- Choose on blind **sound-only** and **face+voice** trials. Include a quiet aside, a number, surprise, disagreement, a two-sentence explanation, a tentative answer, a mid-sentence correction and restarting after being cut off. Reject announcer cadence, repeated intonation resets, clipped consonants, metallic tails, pronunciation drift and fabricated laughter. Use an explicit test for whether the face and voice seem to belong to the same individual.
- Feed stable text into the TTS tokenizer, keeping a revisable suffix for incomplete words, dates, abbreviations and numbers. Verify prefix stability under arbitrary UTF-8/token splits. Never pass LLM vocabulary IDs directly to another tokenizer. Maintain speech state over clauses. Pace delivery with measured punctuation and turn intent. No arbitrary four-word restarts.
- For dots, consume every available audio return from `push_text_token`, then drain `finish_text` once on normal EOF. Account for initial silence and the vocoder tail. Test real token cadence, delayed input and short replies. The pinned configuration can begin its first decode at three TTS tokens. A nominal patch represents 160 ms of audio, but the vocoder can return nothing. [The quota experiment](docs/v3/RESEARCH.md#a-concrete-latency-test-for-the-first-voice) separates token wait, compute, silence and useful speech. The sample script pretokenizes the whole prompt. Demonstrate early PCM while the next text is *withheld*. Do not drain an interrupted utterance into playback. Bound native stop time and destroy contaminated state before reuse.
- Compare a complete-text reference with the **actual** streaming path, both before and after Opus. If no candidate sounds natural, fix the source/performance or audition Breeze TTS 2 eager or dots SOAR with full-clause buffering as a quality ceiling. Requalify the live budget. Model rankings alone never authorize a promotion.

### 1.4 Compile the voice-to-mouth relationship

Do this after the cheapest eye/mouth stress test and voice audition. Build only a small pilot first.

**Offline pilot.** Generate 60 short, phonetically varied lines with the fixed voice. Include silence, breaths, /p b m/, /f v/, rounded vowels, tongue-visible consonants, chained closures and mixed rates. Keep another 30 lines completely unseen. Generate reference mouth motion with MuseTalk 1.5 offline against the same neutral target and augment or correct it by hand. Compare the teacher with the original portrait before trusting it. Align known text to PCM offline and manually correct phoneme/closure landmarks on the scored subset. Annotate visible contact independently of phoneme boundaries.

For each good example re-extract pose-normalized expression with the **same** portrait extractor. Subtract its neutral, strip global motion and upper-face leakage, fit the calibrated oral controls, reject teeth/identity failures. Store 10 ms sound features and timestamped continuous control curves, confidence, incoming/outgoing velocity, context and contact events. Record every excluded example. No full video clip is selected for playback. No new network has to be trained. Expand coverage only where the pilot identifies gaps.

**Live search, initial parameters to test.** Analyze the outgoing PCM using 25 ms windows every 10 ms. Compute normalized log-mel bands, differences, voicing, energy and pitch slope. Use 160 ms history and at most 80 ms future PCM, including analysis support. Phonetic context from normalized committed text is a soft prior. Never trigger mouth movement from predicted text alone. Use 16 nearest candidates, keep 8 paths and allow bounded duration variation. Measure CPU cost before adopting an approximate index.

```text
cost = acoustic mismatch + phonetic mismatch + pose/velocity mismatch at join
     + duration penalty + penalty for an implausible contact sequence
```

Normalize costs on development clips. Start with equal weights per normalized term. Give impossible lip/teeth intersections infinite cost. Prefer continuing a good trajectory. Revise only unpublished controls and lock the earliest 10 ms step. Smooth the joins in control space with velocity continuity, preserving the exact seal plateau. Record the *full* effective future horizon, including any search lag. No comparison may obtain extra future context by accident.

**Diagnostic ladder.** Compare the offline teacher, manually timed curves through our decoder, retrieved curves with oracle alignment, live retrieval, and a simple energy jaw negative control. If oracle retrieval fails, improve the basis or coverage. If only online retrieval fails, compare a streaming viseme posterior or the existing 260 ms-lookahead Claire geometry as a drive signal with explicit landmark calibration. If a token-conditioned motion head later becomes worthwhile, supervise it with paired synthetic speech and corrected motion only after the pilot. A codec token is not a pretrained facial feature. A switch of voice invalidates the acoustic index.

## 2. Make it a conversation

### 2.1 Own the decisions on the CPU

Use one persistent session actor. Keep separate state for caller speech, floor ownership, visible behavior, generation and **presented** speech. Being able to record the mic during an answer is only the first requirement. The user can acknowledge, correct, complete, interrupt, address someone else, or pause mid-thought.

| Component | First implementation | Failure test |
|---|---|---|
| Input | LiveKit mic, browser AEC, 16 kHz mono analysis every 20 ms with 200 ms pre-roll, discontinuity tracking, reference of outgoing audio for echo tests | Speakerphone echo, keyboard, distant talker and real double talk |
| Recognition | CPU sherpa-onnx streaming English Zipformer, int8 where available, keep transducer state. Stable-prefix and revisable suffix events | Local names, digits, correction and accent errors evaluated against a stronger offline transcript. Swap if poor |
| Floor | Fast speech onset + prosody + streaming partials + Smart Turn v3.2 CPU at candidate ends + recent dialogue. Distinct overlap classification | Same word with opposite intent, hesitant user, repeated benign acknowledgments |
| Dialogue | Local llama.cpp, Qwen3-4B-Instruct-2507 Q4_K_M as first CPU trial, bounded rolling context, cached prefix, three or four threads to start. One speculative branch | Measure useful clause time, relevance and changed-final rollback. Shorter context or a smaller measured model if too slow |
| Performance | 10 Hz gesture decisions, continuous curves sampled per output frame. Nonverbal behavior continues during thinking, speech and recovery | Shuffle incoming audio while holding outgoing speech fixed. Listeners must detect the loss of appropriate response |

A compact language model may fail conversational quality. Test follow-up accuracy and specificity before locking it. Track named entities, corrections, unanswered questions, delivered answer spans and unfinished intent separately. Summarize older turns only outside a deadline. Give the character a consistent point of view, contractions, varied answer length and permission to disagree or admit uncertainty. No canned filler to mask delay, obligatory question at the end, or spoken stage directions.

### 2.2 Initial policy to implement and then calibrate

| Observation | Action | What must never happen |
|---|---|---|
| Speech starts | Listen immediately. Update attention after ~100–250 ms. Preserve pre-roll. Continue reading input while GPU work cancels | Wait for a final transcript to animate listening |
| Stable words and possible turn end | Start one revocable LLM draft. Reuse only on matching revision, context and prompt hash. Recheck at commit | Announce a guess or send a tool action before commitment |
| Strong completion cues | Initially evaluate at 120, 220 and 350 ms of quiet. Commit on agreement of acoustic, semantic and stability evidence | Fixed minimum 1.2 s pause on every reply |
| Unfinished clause, inhale or self-repair | Hold, keep listening, cancel the draft on new evidence. Reassess through 500/1000/1500 ms and ask a short clarification only when warranted | Treat every long silence as a completed request |
| Caller says “right” or “mm-hm” while avatar speaks | Estimate keep/yield from duration, pitch, words, prior question and whether the sentence is complete. Keep the answer for a backchannel | Stop on any VAD activity |
| Clear redirection or Stop | Immediately gate old output, cancel the unspoken continuation, orient back to the caller and use their new words | Finish buffered sentences or restart them after unmute |
| Ambiguous overlap | Continue listening. Briefly duck gain when evidence is strong enough, decide with bounded delay. Below the cancel threshold restore smoothly. Record late decisions and false ducks | Treat a duck as proof of silence or ever resume an invalid epoch |
| Caller continues a long story | At an appropriate phrase boundary allow a small nod or occasional short vocal acknowledgment from the same voice. Caller retains the floor | Parrot, interrupt a name/number, or routinely nod in agreement |

Use a calibrated three-way decision (keep, yield, uncertain), with explicit Stop overriding it. Count every premature commit and missed interruption against the policy. Backchannels from the avatar use a separately cancellable short span on the same audio timeline. Disable spoken ones until a matched live test shows benefit without masking user speech. No simultaneous competing avatar voices.

### 2.3 Direct the acting

Create six short, hand-authored control trajectories for this character first. Include attending, following a long explanation, thinking, taking a turn, emphasizing one word and yielding. Each has entry/exit pose and velocity, permissible duration, amplitude and interrupt points. Recombine curves and vary their timing based on the actual conversation. Never replay video loops.

- During listening, model eye contact, a gaze break, occasional eye-led head adjustment and a restrained acknowledgment near a meaningful prosodic boundary. Avoid motion on every syllable. Silence and disagreement often need no nod.
- During speech, use measured stress and pauses from upcoming PCM. Start a gaze shift before a larger head turn. Let shoulders follow slightly later. Keep a slow independent breath phase through transitions. Limit emphasis to one focus per phrase.
- Lip closure and oral geometry outrank smile offsets. Blink outranks gaze. Cancellation removes unpublished speech, while upper-face and posture continue from their current position and velocity. Bound eye travel, angular speed and jerk using the approved shot. Keep distinct seeded variation and log decisions for replay.
- Camera cues, when enabled, stay on-device. Use coarse face presence and head direction as weak attention signals, discard frames by default. No emotion or identity inference. Validate with camera loss, multiple faces and poor light. Never use incoming lips to drive outgoing speech.

## 3. The live system

```text
 browser mic ──► self-hosted LiveKit ──► continuous input + CPU recognition
       │                                       │
       │ local stop                   overlap / floor / attention
       │                                       │
       │                    ┌──── session actor + heard history ────┐
       │                    │                                       │
       │             CPU language model                      behavior curves
       │                    │                                       │
       │           stable text → resident TTS                       │
       │                            │                               │
       │                     exact PCM spans ──► mouth search ──► constrained pose
       │                            │                               │
       │                         48 kHz                  cached neural portrait
       │                            │                    + torso + NV12 + NVENC
       │                            └──────► paced A/V publisher ◄───┘
       └──► receiver gate ◄──── LiveKit audio + video ◄────────┘
                  └───────────► playback evidence → session actor
```

**One room, one persistent performer.** Start the media owner, appearance cache, decoder, encoder and voice before accepting calls. Warm every shape including the last partial block. Start sending an attentive character and a silent clock when the call connects. No new model, GPU context, operating-system process, SFU connection or agent participant per reply. No database, disk writes or web callbacks on the render path. Compare native pre-encoded LiveKit delivery with a copy-based diagnostic sink on the same frames. Test stock SDK first and pin the exact working build. Do not inherit a private V2 patch on faith.

### 3.1 Contracts

- Every event has `session, turn, epoch, sequence, clock_id, monotonic_ns`. Media also carries `[first_sample, end_sample), sample_rate, valid_samples, kind`. Distinguish synthetic silence, real silence, EOF, padding, starvation, cancellation and discontinuity. Each pose has the character/basis revision. A revision mismatch is fatal.
- One logical 48 kHz presentation timeline runs through silence and speech. Audio advances 480 samples per 10 ms, video 1,600 per frame at 30 Hz. Map source rates with integer ratios and a stateful resampler. Track source-to-playout intervals even when adding lead-in silence. Keep the caller capture clock separate with measured offset/drift. Never stretch speech secretly to catch up.
- An utterance begins only when PCM **and** the pose for its first frame have a valid horizon. First try 160 ms PCM lead, with ≤80 ms total future acoustic dependency. Render for a future presentation time. Anchor speaking onset to decoded playout within the running clock. Continue the shared clock through EOF. For short answers flush once with tagged right padding and play only valid samples.
- Report safe lead as `min(pcm_ready_end, motion_ready_end) − next_audio_sample` in one timebase. Log current and worst production gap, time waiting on LLM, TTS, GPU owner, render and capture. Estimate a safe reserve from gap bursts and service times in the co-loaded trace. Vary the render horizon and reserve separately.
- Target 160–320 ms prepared, cap at 640 ms, throttle producers. Limit irreversible sender audio to 40 ms initially, render submission to two frames, and video waiting for capture to one. Measure hidden codec, SDK and browser queues. The prepared buffer lives upstream of cancellation. Queue pressure cannot delete words. On threatened underrun shed optional effects and speculation. If aligned speech is impossible, stop the epoch explicitly, count failure and recover safely.
- Use one device scheduler with traced CUDA streams and events. Keep TTS decode steps bounded and audio first when the reserve is low. Rotate at least three surfaces. Do not recycle until render, color conversion and encoder consumers finish. H.264 low-delay configuration, no B frames, IDR with SPS/PPS on attach and request, serialize encoded capture, apply rate feedback. Check actual frame delivery after compression and SFU forwarding.

### 3.2 What one interruption should look like

Consider a hypothetical trace. The character has said “We could go on ...” and has already synthesized “Tuesday afternoon”. The caller starts “Wait, Thursday.” At 48 kHz the client estimates 96,000 samples presented in the current span, 97,920 sent and 111,360 prepared. There are 40 ms already sent beyond estimated playout and a further 280 ms prepared upstream. These are separate exposures.

- Invalidate the unsent 13,440 samples and their mouth curves. Retire the old binding to suppress the additional 1,920 samples that may be inside the receiver. Use the latest **confirmed** clause before the estimate for history. Do not tell the next language-model turn that the user heard “Tuesday”.
- Maintain the incoming partial “Wait, Thur…” while the previous compute drains. Keep attention directed at the caller. Resume only with a newly authorized pair. Reply briefly using Thursday and test whether the mouth, audio and captions all agree.
- Replay this input with the same model seed but replace the interruption with a soft acknowledgment. If the system kills the answer in both cases, it has failed even if it stops incredibly fast.

### 3.3 Interruption and memory are the same problem

Distinguish generated, queued, sent, received and likely presented content. Only material with adequate presentation evidence enters assistant history. Track clause IDs, PCM ranges and a conservative delivered prefix. Use word boundaries only when aligned and verified. Fall back to fully confirmed clauses plus an interrupted marker. Keep corrections even if the previous response never finished.

1. Client Stop mutes and detaches synchronously. For speech interruptions use a fast local onset/echo check for **reversible** attenuation and send the actor a timestamped hint. Confirmed takeover increments epoch before any blocking work. Continue mic capture throughout. Cancel LLM, TTS and queued speech motion independently.
2. Reject stale callbacks at each sink and purge unpublished samples. A sender clear cannot flush a remote jitter buffer. Invalidate the old track pair on hard cancellation. Bind the replacement to authenticated session, participant, epoch, audio SID and video SID. Require a fresh decoded neutral keyframe and audio priming before opening playback. Reordered control events cannot reopen an older pair.
3. Keep the GPU resident through track replacement. Prewarm a silent alternate publication if replacement is slow. Switch only onto a demonstrably unused or fully retired pair. Keep an immediately available local neutral rendering of the same persona during handover. A visible pop, repeated word or long freeze fails. Measure both stale-stop time and clean resume time. Do not mask failure with a spinner.
4. In ordinary completed turns keep the continuous room and tracks. Obtain conservative progress from a clock-mapped browser audio observation and aligned video callbacks. LiveKit video metadata alone cannot prove heard audio. Calibrate with marked test streams, output capture and external display/sound measurement. Withhold uncertain history. On reconnect allocate fresh identities, invalidate pending callbacks, re-prime with silence and never replay old output.

### 3.4 Working budgets, all unmeasured

| Single-device allocation | Ceiling in MiB | First pressure response |
|---|---:|---|
| Desktop + browser + compositor | 2,000 | Measure at normal desktop load before launching |
| One resident TTS, prompt, codec, caches, activations | 6,400 | Cap context and graph variants. Test eager or quality-checked quantization |
| Portrait, fixed pack, compositor and workspaces | 3,000 | Cache one appearance, constrain shapes, fuse layout conversions |
| Audio-to-motion, optional refinement | 512 | Keep retrieval and small solvers on CPU |
| Conversion, streams, encoder, surfaces | 768 | Count actual retained references and allocated pool |
| Shared runtime overhead and transient allocations | 1,400 | Trace allocator peaks through warmup and cancellation |
| **Total proposed operating limit** | **14,080** | **2,296 MiB reserve on the observed card** |

These are allocation targets. For scale, 2,198,091,778 parameters at two bytes are about 4,193 MiB before activations or runtime. Three 720p RGBA + NV12 pairs need about 14.5 MiB before alignment and encoder allocations. A 30,000-row × 96-component float32 search index is about 11 MiB on the CPU. These calculations do not predict end-to-end fit. Count shared memory once, report whole-device peaks, allocator reservations, scratch, loading spikes, CPU RSS and swap. The large MOSS tokenizer may disqualify that candidate even when the speech backbone fits.

On six physical cores, start with one for media and ingress, one for streaming ASR and endpointing, three for language decoding and one for the browser and remaining work. Treat this as contention to measure. Limit BLAS/ORT thread pools, compare thread affinity across physical and logical cores and test 2/3/4 LLM threads. Measure prompt preparation, language decoding speed and the timestamp of the first speakable words. A voice needing 12 tokens before emission costs 600 ms at a hypothetical 20 tokens/s **after** prefill. This is why the streaming text interface matters. GPU language inference is an ablation only if bandwidth, latency and memory reserve survive.

| Warm turn milestone from annotated caller endpoint | Target arrival | Reason to redesign if late |
|---|---:|---|
| Confident completion for a clear turn | +250 ms | Recognition staleness, oversensitive pause policy |
| Useful speakable prefix | +400 ms | Cold prefill, wrong speculation, excessive text commitment |
| ≥160 ms valid PCM with first motion window | +650 ms | Token starvation, synthesis prefill, initial silence |
| First aligned frame encoded and audio scheduled | +730 ms | Search horizon, GPU contention, hidden batch |
| Useful sound **and** corresponding speaking frame at the user | +950 ms | Queueing, resubscription, jitter or actual device delay |

These are checkpoints on the **same** trace, not independent percentiles. Measure the full distribution including difficult and failed turns. Target p50 ≤650 ms, p95 <1 s, p99 ≤1.5 s. Measure start-of-call, cold path, interruptions and ambiguous pauses separately as well as in the declared mixture. A correct long pause beats talking over the caller. It still counts in the appropriate cohort.

## 4. Ship a call, including the last ten percent

The initial view is the character at call size with a device check, microphone activity, speaker test and Join. After join, fill the stage with the video. Keep an AI label and restrained call controls for mic, camera, captions, Stop speaking and Hang up. No model names, uploader, transcript dashboard, debug timings or synthetic “thinking” loop in the main experience. Make captions optional, distinguish provisional user words and align spoken captions to presentation. Keep diagnostic overlays in a test build.

Autoplay blocked, mic refused, device lost, actor unavailable, disconnect and out-of-memory each need a specific, recoverable state. Never show a live indicator on stale video. Hang up must stop device tracks, output and pending inference. Rejoin with clean state. Bind to loopback, use ephemeral room credentials and same-origin controls. No raw calls, face frames or voice prompts in routine logs. Capture test media only with permission and keep it private.

### Build order

All paths below are proposed under `v3/`. Effort ranges are rough focused engineer-days for one experienced builder with assets and evaluators available. A research failure can invalidate them. They are not a delivery date.

| Order | Work and first files | Exit evidence | Estimate |
|---|---|---|---:|
| R0 | `eval/profile.toml`, `eval/replay.py`, `character/manifest.json`, `bench/device.py`. Freeze one source, fixed voice direction, held-out lines, annotated scenes and device trace format | Immutable pack or explicit missing component, signed-off still, sample clock fixture and run manifest | 1–2 |
| R1 | `portrait/calibrate.py`, `portrait/render.py`, `portrait/compose.py`, `bench/ceiling.py`. Build the ideal-control clip first | Silent and voiced ceiling, expression grid, motion limits, compressed crop review and memory trace. Pass or switch representation | 3–6 |
| R2 | `speech/dots.py`, `speech/probe.py`, then one challenger at a time. Implement cancel before polishing | Blind audition and incremental input proof, tail/cancel fixtures, cold/warm PCM horizons, co-loaded render trace. Lock voice | 3–5 |
| R3 | `motion/build_index.py`, `motion/search.py`, `motion/constraints.py`. Pilot only, no person-specific training | Held-out oracle/live/teacher comparisons, closure labels, ablations and schedule curve. First free-text local speaking face | 5–10 |
| R4 | `media/clock`, `media/publisher`, `web/playout.ts`, `bench/loopback`. Persistent identity and GPU owner, known streamed text, real browser | 30 min on-device run. Physical skew, interruption, safe resume, video cadence and peak resource trace. No offline substitute | 4–8 |
| R5 | `dialogue/recognize.py`, `floor.py`, `actor.py`, `history.py`, `behavior/director.py`. Integrate live mic and language | Unscripted double talk, context corrections, listening ablations and real speakerphone trial. Publish all failures | 5–10 |
| R6 | `web/Call.tsx`, `ops/doctor`, `ops/start`, `eval/acceptance`. Tune shot, performance, captions, onboarding, failure states | Fresh start offline, repeated ten-minute uncut calls, blind quality gate, sustained test and exact evidence bundle | 4–8 |

**First 48 hours of implementation.** Freeze a single portrait and a small synthetic voice-direction sample. Install only the isolated portrait path and measurement harness. Render a 5×5 expression/pose grid, then 45 continuous seconds with manually directed gaze, breath, seals, “oo” and interruption. Compare the compressed result beside the source. Separately, verify whether the selected voice session emits PCM before text EOF on this GPU. End with a recorded go/no-go for the shot and a trace for first speech. If the shot fails, fix it before building the chat shell.

**Definition of done.** One operator starts the pinned local stack offline, another person joins without coaching, and independent viewers judge an uninterrupted real call convincing through silence, speech and corrections. The [acceptance protocol](docs/v3/TRIALS.md) passes on the same build and device. A good clip, a fast kernel, a scripted browser test or an average listener score alone cannot close this project.
