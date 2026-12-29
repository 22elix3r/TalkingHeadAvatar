# What Nora establishes and what V3 still has to prove

29 December 2026 · Primary-source review and local checks · Baseline `f305cd8` · [Research protocol](README.md)

**Decision for this investigation.** Keep the sample clock, interruption and measurement work. Optimizing the current speech-to-face path alone cannot produce reactions specific to a caller during silence. The existing motion interface has no input for what the caller does. A new portrait can improve the first frame. It cannot supply the missing observations. The proposed learned renderer and duplex controller remain experimental. This report does not select a final renderer.

## 1. What Nuance Labs actually discloses

The public name is **Nuplex**, from Nuance and full-duplex. The [Nora introduction](https://www.youtube.com/watch?v=x_U7etyRWhM) identifies the family. Its caption at roughly 8–11 seconds contains no version number. The [Emma research article and FAQ](https://www.nuancelabs.ai/research/meet-emma-the-first-nuplex-persona) explicitly identify Nuplex 1.0 for **Emma**. I found no primary evidence in these materials of a separate Nuance model called Tuplex, or of a particular Nora checkpoint.

| Scope | Evidence | What remains open |
|---|---|---|
| Nora | The [announcement](https://www.youtube.com/watch?v=x_U7etyRWhM) credits substantial original performances by an actress. In the clip the persona describes generating the introduction in real time from a supplied script. | Number of hours, supervision, camera rig, whether the entire script was available before rendering, number of takes, editing and deployment latency. The introduction has no unpredictable caller. |
| Emma | The [research article](https://www.nuancelabs.ai/research/meet-emma-the-first-nuplex-persona) describes licensed voice and likeness, recordings of speaking, reacting and listening, deliberate character design and post-training. It treats gaze returns, emphatic blinks and head motion as part of the performance. | Which traits arose from data, conditioning, policies or hand direction. No basis for assuming identical training recipes for Emma and Nora. |
| Nuplex timing | Under the article's response latency tab, the lab reports 89% overlap between human and model reply-time distributions on 1,785 questions from its recordings. | This is a distribution comparison. It does not mean 89% of replies matched their individual human timing, and gives no Nora client p95, visual reaction delay or interruption tail. |
| Perception | The [lab announcement](https://www.nuancelabs.ai/press/nuance-labs-series-a-release) describes concurrent audiovisual input and output, including reactions as the caller speaks. | The exact signal encoders, update rates, training loss, shared layers, history window and whether visual features affect every inference step. |
| Language | The [Emma FAQ](https://www.nuancelabs.ai/research/meet-emma-the-first-nuplex-persona) describes a replaceable language model and a hosted beta choice. [Developer delegation](https://docs.nuancelabs.ai/recipes/your-own-agent) allows an external agent to participate. | A tool API and a replaceable reasoning model are distinct capabilities. Neither tells us where tokens are fused, how speech is decoded or whether the same network generates pixels. |
| Client | [How a conversation works](https://docs.nuancelabs.ai/reference/how-it-works) describes sending microphone and camera streams, receiving voice and video, and a separate event channel. [Managing conversations](https://docs.nuancelabs.ai/guides/events) exposes an interruption event. [Session settings](https://docs.nuancelabs.ai/reference/session-settings) exposes a 0–2 face/head expressiveness setting. | Published API behavior need not describe the consumer Nora app. A motion control can affect a latent, a prompt or a rig. A stop command alone cannot establish when a speaker falls silent. |
| Inference | A [Nuance inference engineering role](https://job-boards.greenhouse.io/nuancelabs/jobs/4277592009) covers language, audio and diffusion workloads along with distillation and caching. | This is lab-level hiring evidence. It cannot assign diffusion to Nora's video, audio, training system or deployed decoder. |
| Hardware | The local downloaded video file is 528×480 at 25 fps. The agent also observed 704×640 at 25 fps in five Emma web videos. | Delivered files can be cropped, retimed, upscaled or compressed. Their dimensions do not identify model resolution, latent stride, native cadence or per-call GPUs. Retail price cannot determine compute allocation. Keep the 720p30 project target. |

The apparent tension between a unified model and a replaceable language model is resolvable. A continuous model can govern *when and how* to act while drawing language from a separate source. Another implementation could share weights and expose a language interface. Neither the marketing description nor the service contract distinguishes them. No verified public Nora weights, serving graph or complete training recipe emerged from this review.

## 2. Direct checks on the supplied clip

The downloaded comparison has SHA-256 `dd7a3eb3b5eaa9d54bae29c1ab8f9bd8a0c3e2174a652649207b7bd840cb4f29`. FFprobe reports 915 video frames, 36.60 s. Its captions identify the model family, describe filming and mention a supplied script. These are separate from what can be inferred from the pixels.

**A useful moment is 16.96–17.56 s.** Frames 423, 429, 433 and 439 show the head turning and the mouth preparing to resume. The expression changes across the quiet beat rather than simply collapsing to neutral. This is a candidate test of performance through a pause. There is no basis for labeling the beat a reaction to a live user.

| Consecutive frame difference, mean absolute 8-bit channel change | Whole clip | Quiet beat |
|---|---:|---:|
| Backdrop | 0.0016 | 0.00 |
| Face region | 3.29 | 4.36 |
| Collar and shoulder region | 1.13 | 1.67 |

Reproduction uses OpenCV sequential decoded frames and the channel mean of the absolute difference between each pair. In zero-based half-open coordinates, the backdrop uses x 10–70, y 150–260, the face x 160–368, y 110–310 and the collar x 80–450, y 350–400. The beat uses pairs whose first frame is 424 through 438 inclusive. The lower band at y 400–475 contains changing subtitles and is excluded. Decode audio with FFmpeg to mono 16 kHz float PCM. Compute 10 log10 of mean squared amplitude relative to full scale for successive 600 ms windows starting at 16.36, 16.96 and 17.56 s. The values were −25.16, −50.11 and −19.19 dBFS.

The numbers establish movement with low audio energy. They do not measure emotional quality or distinguish head translation from muscle motion. Compression can flatten a backdrop. A stable backdrop is compatible with a fixed plate, a good generator or a studio shot. There is no reliable numerical realism score here. Nora remains a comparison only. No training or transfer of this performance.

## 3. Competing mechanisms

These are possible implementations, not recovered internals. The most consequential distinction is whether behavioral state can change while the system has no outgoing audio.

| Hypothesis | Possible causal path | What could go wrong | What would discriminate |
|---|---|---|---|
| Joint audiovisual prediction with a video decoder | Caller audio and sparse visual features update shared state. A language model supplies content. The state predicts outgoing speech and visual tokens. A fast generative decoder converts them to frames. | Queued chunks survive an interruption, small identity changes accumulate, rendering competes with speech. | Instrument dependencies and flush points on an accessible implementation. Neither a stable background nor a hiring ad identifies the decoder. |
| Shared behavior with a character-specific renderer | A learned controller produces intent, facial geometry, voice timing and torso commands. A cached renderer synthesizes appearance from pose, strain, gaze and lighting. | Weak supervision loses oral interiors and eye occlusion. Rig limits collapse distinct expressions to the same pose. | Drive a candidate with reviewed motion through held-out turns and closures. Failure even with ideal motion rules out improving that candidate through better audio alone. |
| Duplex voice plus conditional video | A speech system tracks the conversation. A separate renderer consumes outgoing audio and optional caller/context features. | Without caller features, a silent listener can move but cannot respond contingently. A rich context link can make the architecture externally resemble the first two. | Change the caller's timing or expression while holding the outgoing acoustic timeline fixed. Test whether blinded observers recover the correct pairing. |
| A single shared audiovisual and language network | One recurrent state predicts the entire interaction, possibly with auxiliary tools. | Expensive data and inference. The literal version with no language interface is difficult to reconcile with the Emma FAQ. | The public material does not establish the weights or whether internal modules share them. No local reproduction claim. |

### What would test these hypotheses

These are future protocols for our own systems or authorized comparators. No external trial was run.

1. **Silent caller cue.** Compare matched silence, a visible cue and a hidden-camera control. Separate visual sensitivity from a periodic idle response.
2. **Same words, different intent.** Say “right” as acknowledgment and as a final answer. Measure floor decisions and false interruption, controlling for the preceding question.
3. **Quiet beat.** Hold the same spoken line and PCM constant. Compare a deliberate pause, an uncertain pause and time-shifted behavior. Ask which continuation the viewer anticipates and where the performance broke.
4. **Mid-vowel stop.** Record audio output and frames at the receiver. Check last audible old word, closure and head velocity, ongoing blink and recovery. Raw decoded browser frames still reflect transport compression.
5. **Expression strength.** Fix content and compare low, medium and high emphasis. Score face, pitch and timing jointly. A change in motion amplitude alone cannot identify a rig.
6. **Long session.** Repeat comparable poses early and late. Inspect teeth, pupils, jaw alignment, hair, collar and background separately. Compare monotonic drift with changes synchronized to packet loss.
7. **Language delay.** Delay a tool result while keeping the interlocutor active. Look for appropriate acknowledgment or waiting behavior without premature claims about the result. Different architectures can pass this test.

## 4. What V3 can and cannot do today

**Structural test.** The current [motion driver](../../../v3/live_motion/driver.py) sees presentation time, outgoing PCM and a listening flag. Warm the default Motion for 90 ticks of 1,600 silent samples each with listening enabled. Save a snapshot, restore it twice and replay ticks 90 through 389 with the same silence. All 300 paired control states matched exactly. All 300 yaw values within one run were distinct. This is a reproducibility check. The reason the distinction matters is in the interface itself. Two callers could be laughing and hesitating, respectively, and the driver would receive identical inputs. Randomizing the seed could vary the animation without recovering the missing information.

**Timing test.** Rechecked [paired02](../../../v3/STATUS.md) using every packet with valid speech samples in both turns. Join packets by epoch and 1,600 times the packet index to the stage timestamp. Compute empirical p95 over the resulting 127 ticks in each condition. The table reports milliseconds. The stage percentiles are independent summaries.

| Condition | Motion | Portrait model | Compose | JPEG | Whole tick | Over 33⅓ ms |
|---|---:|---:|---:|---:|---:|---:|
| Same PCM replay | 1.03 | 25.47 | 1.70 | 1.74 | 30.35 | 0/127 |
| Fresh speech | 1.07 | 50.74 | 17.60 | 1.79 | 67.57 | 69/127 |

One sequential run, fixed technical voice, immediate local acknowledgments. Peak sampled desktop allocation was 8,220 MiB during live speech versus 2,071 MiB during replay. These are producer results. Motion and encoding are small in this trace. Even replay misses 25 ms. At unchanged service time the live p95 must fall by about 63% to meet that target. The data do not separate CUDA scheduling, copies, synchronization or kernel cost. Changing queue length cannot create throughput.

**An illustrative allocation, not a fit result.** Desktop/browser 2,000 MiB, speech 6,200, proposed character renderer including surfaces 2,600, motion 300 and transients 1,400 add to 12,500 MiB. The 1,580 MiB gap to 14,080 MiB assumes language and recognition can run on CPU without stealing audio deadlines. No such combined trial is established. The 6,149 MiB difference between two peak samples is not an isolated voice footprint. The renderer allocation has no demonstrated quality guarantee. Local training memory must be measured separately.

## 5. A candidate to challenge before implementation

**Research question.** Can we learn which parts of a response are safe to show before its wording is settled, and preserve those parts when the caller changes direction? A smile of recognition may be valid under several replies. A nod that signals agreement or a lip closure for a specific word may be wrong. Faster prediction of the wrong reaction makes the interaction worse.

Compare [FacePlex](https://arxiv.org/abs/2606.30145) for anticipatory facial motion, [AVTR-1](https://arxiv.org/abs/2609.22913) for scheduling and interruptions, and [Joi 1](https://arxiv.org/abs/2612.35768) for streaming generation. Joint motion and speech, anticipation and persistence already have precedents. The narrower proposal extends our [branch experiment](../BRANCHED_PERFORMANCE.md) to **counterfactual conversational meaning**. Novelty is unproven.

- **Offline branches.** For a shared conversation prefix, vary the plausible continuation among confirmation, correction, uncertainty and continued listening. Independently vary the voice realization and motion seed. Include intentionally withheld context. Obtain reviewed labels for which behaviors commit the character to a meaning. Use approved performances or vetted synthetic examples only. Estimate a distribution over compatible trajectories rather than averaging conflicting smiles and head shakes. If there are no credible paired examples, this training strategy is blocked.
- **Fast path.** Every 20 ms, a causal caller encoder updates evidence about attention, uncertainty and who holds the floor. A persistent state carries gaze target, blink phase, expression, posture, velocity and confidence. It may express only behavior consistent with likely continuations, including remaining still. Measure false agreement and anticipatory mistakes explicitly. Future caller inputs are forbidden.
- **Speech path.** A local language model proposes a revisable reply. Stable speech intent conditions voice and the same performance state. Articulation can use up to 80 ms of committed future outgoing PCM. Use exact 48 kHz sample ranges. A word-specific lip shape must disappear when its audio is cancelled. Presentation acknowledgment controls conversation history.
- **Presentation.** Evaluate the coupled face, neck and shoulders at 30 Hz. Restore physical state at the last acknowledged boundary, discard stale unplayed work and let the pose relax continuously. Avoid scheduling every nod at a fixed negative offset from speech. Keep 720p30 and the single-device constraints. A cached character renderer must first pass unseen-motion tests. The particular pixel model is still open.

### Experiments that change the decision

| Experiment | Hold fixed and vary | Reject or revise when |
|---|---|---|
| Appearance ceiling | Same approved new character, lighting, framing, motion and voice. Compare a single neutral reference with a consistent expression/view set. Test unseen expressions, including the listening state. First supply reviewed ideal motion. | Eyes, mouth, skin or identity fail the [blind trial](../TRIALS.md) even under ideal motion. Reject that representation or supervision. One failed method does not prove a human capture session is mandatory. |
| Caller contingency | Same renderer, speech and opening pose. Compare autonomous behavior, caller-conditioned behavior, and the same conditioning shifted by 1.5 s. Include silence and a contradiction after an apparent agreement. | Correctly timed behavior fails to beat both controls with a paired 95% lower bound above 50%, or increases false agreement. Separate the benefits of more movement from more appropriate movement. |
| Branch learning | Compare the same caller-conditioned controller trained with and without the meaning-branch objective. Hold architecture, data volume and response timing constant. Test unseen topics and speakers. | No improvement in correction recovery or appropriate acknowledgment, or degraded speech contact. Remove the extra objective. Require F1 ≥0.90 on at least 100 held-out bilabial events plus 100 non-closures. |
| Compute | Alternate matched replay and fresh speech, then change one factor per arm. Isolate GPU ownership, copy/encode path and renderer choice. Include full caller processing and browser playback in the final trial. | p95 motion through completed encode exceeds 25 ms, desktop exceeds 14,080 MiB, or a continuous ten-minute 30 fps trial drops speech or leaks a cancelled turn. Do not relax the target to match a demo file. |

A win over the current prototype is insufficient for Nora parity. The supplied introduction can anchor a matched, blinded **visual** comparison. A claim about interactive superiority requires comparable live dialogue evidence. See the [trial protocol](../TRIALS.md) for sample size, uncertainty, interruption and acceptance criteria.

## Review history

1. The original family attribution survived checking the burned-in text. A specific Nora 1.0 attribution did not. Emma benchmarks stay with Emma.
2. Public engineering and API clues supported several possible architectures. Removed claims that an API control, a job listing, pixel dimensions, pricing or a founder's publications identify the renderer.
3. Excluded the caption band from shoulder measurements and used all valid speech packets in the timing comparison. Removed speculative claims that readback caused the observed stall.
4. Identified a hard information gap in autonomous listening. Proposed a test for whether counterfactual behavior supervision adds anything over a simpler caller-conditioned model. No implementation, training, character generation or hosted session was performed.

## 6. Additional evidence from the published Emma charts and client

A second review recovered evidence missing from the initial summary. The [Emma article](https://www.nuancelabs.ai/research/meet-emma-the-first-nuplex-persona) initially renders its latency tab. For reproducibility, the [page component](https://framerusercontent.com/sites/2ldz8dCUvWiBecC0HOmEIq/KDXZt1ohn.CRziHgNc.mjs) reviewed on 29 December 2026 has SHA-256 `fdf861780bb76c8857ff14356e66ccaf1cf22494d374e99e850230452cf5d3fb`. Read the populated tab blocks and their linked figures. Exclude placeholder text, drafts and inactive defaults. These are laboratory reports about Emma and Nuplex 1.0. They have no independent replication here.

### What the statistics actually measure

The [speech timing figure](https://framerusercontent.com/images/en2pGx6jxWB5gPZd4uaYySK2sEA.webp) labels overlap with the human distribution at 89% for Nuplex 1.0, 35% PersonaPlex, 32% GPT-Live, 17% Moshi and 6% Gemini Live. Both very early and late responses can have low overlap. The graph does not measure correctness, simultaneous GPU load, audiovisual presentation or end-to-end tail latency. Do not convert the mode of a plotted curve into a response target.

The [visual reaction figure](https://framerusercontent.com/images/d9G7DA35YqEj6pbwleAeUZI8sJQ.webp) is conditional on visible movement before the reply. The lab derived the timing with facial landmarks, used one tester in staging for Emma and studio material for the people, and placed outlying values in edge bins. Read the two denominators separately.

| Lab observation | Emma | People |
|---|---:|---:|
| Visible reaction before speaking near a turn end | 59% | 94% |
| Among those turns, median onset relative to caller finishing | −400 ms | −240 ms |
| Listening nods, smiles, brow raises, head shakes per minute | 3.7 / 3.4 / 4.4 / 0.0 | 5.4 / 4.1 / 6.4 / 0.1 |
| Visual acknowledgments overlapping words | 87% | 74% |
| Looking toward partner while talking / listening | 81% / 98% | 59% / 93% |
| Glances away per minute of talking and typical duration | 14.2 and 0.5 s | 12.8 and 0.7 s |
| Gaze back by turn end after looking away | 88% | 85% |

An avatar could react early on fewer turns and still have a more negative median in that subset. A periodic idle generator might even score well on first movement. For V3, annotate cue time, physical motion onset, semantic relevance, and whether a reaction was warranted on **all** eligible turns. Report missed opportunities and false reactions alongside timing. Compare against shuffled cues and matched non-events. Test gaze return around floor transfers separately from raw time spent looking at the camera. Matching counts alone is insufficient.

### Evidence ledger by subsystem

| Subsystem | Source and observation | Boundary for inference or a local test |
|---|---|---|
| Sensing | [API flow](https://docs.nuancelabs.ai/reference/how-it-works) carries camera and microphone alongside return video and sound. | The interface allows visual conditioning. Compare a visible correction, a covered lens and a silent unchanged scene. |
| Synchronization | [JS SDK 0.44.0](https://registry.npmjs.org/@nuancelabs/js-sdk/-/js-sdk-0.44.0.tgz) includes a clock ping and reply with receipt and transmit timestamps, output readiness, receiver statistics and layer fallback. | Client timestamps alone cannot locate model inference or acoustic output. Measure both device boundaries. |
| Tokens | The [lab homepage](https://www.nuancelabs.ai/) describes autoregressive prediction of audio and visual tokens as its modeling direction. | No public assignment of token rates, quantizers, spatial grid, decoding order or layer sharing to Nora. A token can represent movement, appearance or both. |
| Memory | [API memory recipe](https://docs.nuancelabs.ai/recipes/memory) requires the application to supply previous conversation notes. | Cross-session persistence differs from a within-call cache. Evaluate forgotten corrections over ten minutes separately. |
| Language | [Emma's FAQ](https://www.nuancelabs.ai/research/meet-emma-the-first-nuplex-persona) describes interchangeable reasoning. [Delegation](https://docs.nuancelabs.ai/recipes/your-own-agent) can supply outside results. | Delay a result, then change it mid-sentence. Check whether visual acknowledgment remains timely and the eventual spoken claim follows the correction. |
| Speech | [Events](https://docs.nuancelabs.ai/reference/events) distinguishes completed, interrupted and revised output. [Conversation management](https://docs.nuancelabs.ai/guides/events) distinguishes appending information for later from revising a reply in progress. | Replay identical updates with finish and revise policies. Compare actual last word, resumed content, mouth release and head velocity. A revision API does not prove token-level editing. |
| Rendering | [Settings](https://docs.nuancelabs.ai/reference/session-settings) exposes expressiveness. The SDK recognizes green screen and alpha options. | Compare fixed lines at three expression levels and inspect hair and collar boundaries. A matte can come from downstream segmentation. These options cannot identify the renderer. |
| Training | [Emma research](https://www.nuancelabs.ai/research/meet-emma-the-first-nuplex-persona) describes recording active and listening behavior. [API data policy](https://docs.nuancelabs.ai/data) excludes customer API conversations from training. | Keep the API policy separate from original studio data and other products. Unknown losses and coverage. |
| Performer | [Nora announcement](https://www.youtube.com/watch?v=x_U7etyRWhM) credits acting. | A photograph supplies appearance at one instant. The decisive experiment varies performance evidence independently from still-image quality. |
| Post-training | [Emma article](https://www.nuancelabs.ai/research/meet-emma-the-first-nuplex-persona) discusses character behavior and post-training. | No evidence of a specific reward algorithm. Challenge inappropriate agreement and excessive smiling under bad news. |
| Serving | [API startup](https://docs.nuancelabs.ai/reference/how-it-works) permits roughly half a minute of preparation. [Capacity rules](https://docs.nuancelabs.ai/limits) allow rejection. | Measure cold preparation, warm join and steady conversation separately. A hosted capacity limit gives no device count. |
| Latency | Speech distribution and conditional reaction figures above. | Reproduce the definitions for comparison, add false starts, interruption tails and time to useful aligned output. |
| Compute | Five reported Emma deliveries at 704×640×25 imply 11.26 million pixels/s against 27.65 million for 720p30. | The ratio is 2.45× in delivered pixels only. Compare a lower-resolution moving region composited at 720p30 to native full-frame synthesis at matched face scale. Keep the final playback requirement unchanged. |

### A client-side clue with a practical consequence

The npm archive above has SHA-256 `3e95786d8c8afd2e20a22ae530fd71bae54af23f985b5220fd2065431000b864`. Inspect package/index.js as text, especially lines 864–1014, 1198–1275, 2071–2085, 2524, 3068–3079 and 3246. The LiveKit client can detect sustained full-layer rates below 12 fps over three one-second checks. Its separate audio backlog recovery is **opt-in**, defaulting to false. With recovery enabled it samples every 500 ms, compares the change in accumulated delay per emitted item with the target, and after two successive excesses above 300 ms can unsubscribe and resubscribe to audio, subject to cooldown. The later true entry in the option-name registry only marks a recognized option.

This is evidence of engineering for impaired playback. It is too slow to serve as a 200 ms interrupt mechanism and could lose words. V3 must preserve active speech and discard only invalidated epochs. Test that contract at the receiver under delayed packets and device stalls. No claim is made about which recovery settings were used for Emma or Nora.

### Competing information flows

The arrows illustrate executable hypotheses for experiments. No diagram is a recovered Nuance model. The first two differ in what the renderer can see. The third can reproduce several signatures of the first two with independent decoders. The fourth can coexist with any of them.

    A   caller A/V + outgoing history → shared recurrent predictor ↔ language
                                      → synchronized speech and visual tokens → decoders

    B   caller A/V → dialogue and voice ↔ intent, gaze, posture and articulation state
                                      → character deformation + appearance decoder
                       voice samples → presentation clock → synchronized display

    C   caller A/V → floor policy → language → streaming speech → conditional video blocks
                           └──────────── context and listening state ────────────┘

    D   whole script → phrase and expression plan → any decoder above → selected introduction

For our own versions, replay the exact same committed audio under different valid caller histories and remove the direct caller link to the renderer. Then keep the prefix identical and replace the unseen suffix, including the timing of a negation. Require identical pre-divergence causal outputs with fixed seeds, apart from declared committed outgoing acoustic context. Test one-word revisions both inside a block and at its boundary. A boundary-dependent delay can suggest chunking but could also arise in transport. Whole-script advantages that disappear with incremental input quantify the gap between a presentation and a call. These tests can reject particular implementations. Input/output behavior alone cannot uniquely recover private model weights or topology.
