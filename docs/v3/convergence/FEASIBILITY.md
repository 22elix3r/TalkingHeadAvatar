# Can the whole call fit on one RTX 4070 Ti SUPER?

29 December 2026 · Research review with reproduced calculations · [Shared brief](README.md) · [Duplex design](DUPLEX.md)

**Decision.** The current live path misses the timing target. The card has space for further experiments. Neither result establishes whether a visually convincing replacement can run an entire call. Spend the next research effort on two independent risks. Can a fast, character-specific representation survive a visual test with excellent motion? How much uninterrupted GPU work does the chosen speech model actually issue when the renderer needs a frame?

## 1. Test the baseline before projecting a replacement

[Local measurements](../../../v3/STATUS.md) and the [trial protocol](../TRIALS.md) are the reference points. The machine has 16,376 MiB of GPU memory, a 14,080 MiB operating ceiling, six physical CPU cores and about 30 GiB usable host RAM. The final test includes local language, recognition, speech, animation, a 720p30 shot, transport and browser. The current experiment includes only the producer, immediate acknowledgments and JPEG output. The technical voice is unapproved. [Nora's public artifacts](NUPLEX_EVIDENCE.md) disclose neither comparable hardware nor a latency guarantee.

### Local paired test

Use the ignored `v3/artifacts/live_bench/paired02/{live,replay}` folders at baseline f305cd8. Each row of `packets.json` gives epoch, tick index, elapsed seconds since command, valid sample count and JPEG render time. Join `stages.json` by epoch and presentation sample equal to 1,600 times the tick index. Filter on positive valid samples, never on mouth opening or inferred speaking state. Compare bytes from `audio.pcm` at offset 3,200 times packet row index, length twice the valid sample count. The 128,000 and 276,480 valid bytes match across conditions. The starting silence and motion histories differ.

| Condition | Valid frames | Delivered fps | Portrait p95 ms | Compose p95 ms | Whole tick p95 ms | Service over 33⅓ ms |
|---|---:|---:|---:|---:|---:|---:|
| Turn 1, interrupted, live | 40 | 17.75 | 51.06 | 17.61 | 67.60 | 34 |
| Turn 1, same PCM replay | 40 | 29.99 | 25.43 | 1.56 | 30.42 | 0 |
| Turn 2, complete, live | 87 | 22.76 | 50.57 | 17.58 | 67.57 | 35 |
| Turn 2, same PCM replay | 87 | 30.01 | 25.50 | 1.73 | 30.17 | 0 |

Delivery fps uses first to last valid packet, with N−1 intervals. Motion and JPEG p95 across all 127 live speech frames were 1.07 and 1.79 ms. The complete measured tick p95 was 67.57 ms. Stage percentiles are not additive. The CPU motion stage cannot explain this deficit. A service time above one frame period signals risk, not an observed browser drop.

**The complete turn hides a slow first half.** Epoch 3 ticks 6–46 ran at 17.78 fps with 35 of 41 service times over one period. Ticks 47–92 ran at 30.03 fps with zero over. This split was identified after seeing the trace. It is descriptive. The session's audio.eof event is at sample 147,840, about 1.53 s after tick 47 began. That event marks a media boundary. No worker kernel trace establishes when synthesis actually stopped. Calling ticks 47–92 a measured post-synthesis interval would overstate the evidence.

### Can a bigger buffer save this particular output?

Hold packet arrival times fixed and assume paired, ordered, complete 30 Hz playback. Let aᵢ be the arrival time of valid tick i, relative to its speak command, and jᵢ its tick index. The smallest extra start delay after the first arrival that covers every deficit is

    max_i [ (aᵢ − a₀) − (jᵢ − j₀) / 30 ]

| Turn | First valid live packet | Maximum extra lead needed | Earliest continuous start for this trace | Replay extra lead |
|---|---:|---:|---:|---:|
| Interrupted prefix | 353.9 ms | 900.2 ms at tick 41 | 1,254.1 ms | 1.2 ms |
| Complete reply | 355.3 ms | 916.3 ms at tick 46 | 1,271.6 ms | 1.1 ms |

The producer already received immediate acknowledgments. These are retrospective lower bounds for the recorded packets under the stated assumptions. They are not predictions of a different scheduling policy or a measured response p95. They exclude endpoint detection, language, decoding and the device. Both starts would exceed even the one-second warm p95 threshold on these examples. The browser's six-tick window holds just 200 ms. Increasing it alone would sacrifice responsiveness. Letting sound run while skipping video would violate the picture goal.

## 2. Where the time may be going

- **Speech buffering.** The [worker credit limit](../../../v3/live_voice/config.py) and [session PCM limit](../../../v3/live_session/contracts.py) each allow 30,720 samples, or 640 ms. Their nominal sum is 1.28 s of upstream capacity. Capacity is neither measured occupancy nor audible cancellation delay. The live log records 81 host PCM waits totaling 3.793 s. Producer waits overlap other work.
- **Misleading attribution.** [InstrumentedVoice](../../../v3/live_bench/wrappers.py) records intervals around the next iterator result. A worker can synthesize while the host is blocked, and an IPC wait can contain no GPU work. The [speech adapter](../../../v3/speech/dots.py) ends the push timer before output normalization, which can copy tensors to CPU. Distinguish launch, device completion and playable samples. See [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution).
- **Compositor.** In [the CUDA composition path](../../../v3/portrait/compose.py#L469-L493), two mask predicates, two conditional scalar reads and a final CPU frame copy can all require host-visible results. A static mask predicate could be cached. Diagnostic reductions could move off the critical path if checked against the original. The 17.6 ms tail might include waiting, copies, memory traffic or actual composition. The CPU wall trace cannot establish a hardware time slice, exact serialization percentage or savings from any one change.
- **Delivery.** In the [earlier co-load test](../COLOAD.md) the FFmpeg path could buffer frames. Measure motion input to completed encoded packet and to actual presentation separately. A hardware encoder does not make queues disappear.

## 3. Resource envelope for a challenger

**Sensitivity calculation, not measured utilization.** Model a single serialized compute resource. Reserve 10% for other activity, then target 75% occupancy of what remains for predictable work. This leaves 0.675 seconds per second for rendering and speech. If speech consumes a fraction u of that full second, the illustrative average allowance for each of 30 frames is (0.675 − u) × 1000 / 30 ms. Assume recognition, dialogue and motion stay on CPU for this calculation.

| Assumed speech share u | Average available video time per frame |
|---:|---:|
| 0.25 | 14.2 ms |
| 0.385 | 9.7 ms |
| 0.45 | 7.5 ms |
| 0.53 | 4.8 ms |

Do not substitute speech wall-time RTF for u. The [earlier tests](../COLOAD.md) include host work and waits. Device concurrency could improve the serialized estimate, while memory interference and bursty generation could worsen it. A fast average cannot rule out a visible stall. As a separate example, spending 10 ms rendering and 3 ms on other serial work leaves 12 ms until a 25 ms deadline. Test an 8 ms limit on uninterrupted speech work to leave 4 ms margin. This is a proposed scheduling experiment. [CUDA stream priorities](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html) cannot forcibly preempt running kernels. Confirm actual device submission boundaries and queued work before assuming any bound.

**Memory and storage.** Whole-device sampled peaks were 8,220 MiB live and 2,071 MiB replay. The 5,860 MiB live margin to the operating ceiling must cover as-yet untested components and sampling uncertainty. The [profile](../../../v3/eval/profile.toml) allocations of 2,000 desktop, 6,400 speech, 3,000 portrait, 512 motion, 768 encode and 1,400 transient MiB already sum to 14,080 MiB. A GPU language model needs a demonstrated reallocation. Test the CPU alternative with actual speech recognition, browser rendering and memory traffic, including warm prompt ingestion and longest context. The [previous load spike](../COLOAD.md) motivates staggered loading. Check process RSS, available RAM, page faults and swap during both startup and ten minutes of sustained use.

At review, df showed about 22 GiB free on the project filesystem and 20 GiB on /mnt/data. They are separate. Ten minutes of uncompressed 512² RGB at 25 Hz is 10.99 GiB. Thirty minutes is 32.96 GiB before masks, checkpoints or optimization state. A compressed source plus on-demand decode needs a measured fidelity and throughput check, particularly on teeth, lids and highlights. Do not start a corpus until a small held-out identity fit passes and there is a measured disk, RAM and VRAM budget for training as well as inference.

## 4. Compare complete paths

| Path | Evidence against it | What could change the verdict |
|---|---|---|
| Optimize the existing portrait and speech subprocesses | Replay already misses 25 ms. Even perfect delivery leaves the missing caller input and disputed appearance. | Retain as a control. A faster renderer with evidence of clean mouth and eye detail could change the picture result. |
| Run the video generator live | Local FlashHead Pro measured under 5 fps at 512². [Joi 1](https://arxiv.org/abs/2612.35768) reports a different hardware configuration. | A local causal challenger must pass suffix invariance, distinct-frame deadlines and full co-load. Keep offline teachers separate. |
| Large joint speech model plus a cheap renderer | Could improve behavioral coupling, but combined latency, controllability and local fit are unknown. Parameter count alone cannot rule in or out quantization. | Verify checkpoint access, realistic cache growth, streaming voice quality and interruption first. |
| Use the fastest cached reconstruction unchanged | [UIKA](../UIKA_RUN.md) measured 5.009 ms GPU p95 on an isolated 512² path. [FLEX-1 detail](../FLEX1_CALL.md) took about 23 ms through CPU RGB. The boundaries differ and neither cleared visual review. | Test anatomy and dynamic appearance at matched face scale, using held-out turns, expressions and speech contacts. |
| Specialized character renderer with measured speech scheduling | Promising only if appearance can improve while keeping the renderer inexpensive and speech divisible. | Require both visual and scheduling experiments below. Switch representation if quality fails, even if speed passes. |

The candidate to test caches one canonical face, hair and torso. A shared deformation state drives jaw, cheeks, neck and eyelids. Explicit occlusion handles upper and lower teeth and moving eyeballs. A small residual appearance model predicts pose- and strain-dependent changes. Compare against fixed color, an identical model without anatomical constraints and a credible non-Gaussian alternative. The [behavior design](DUPLEX.md) supplies the controls. Single ownership of GPU submissions is an experiment in scheduling, not evidence of new modeling capability.

## 5. Ordered tests and rejection rules

1. **Appearance before scale.** Supply reviewed ideal motion to the same identity and room. Test silent and voiced unseen poses through ±12° yaw, including speech contacts and a smile interrupted during a blink. Require the [human gates](../TRIALS.md) and test an isolated 8–10 ms rendering allocation. A visual failure under ideal motion sends the design back to representation and supervision.
2. **Locate contention.** Alternate replay and fresh speech in randomized matched blocks, with at least 300 frames per arm and a 60 s continuous speech stress pass. Profile device kernels, copies and stream waits across both workers. Change one factor at a time. Test removal of blocking diagnostics, GPU-resident conversion, completed low-delay NVENC, shared ownership and bounded speech submissions. Compare decoded color, matte, teeth and timing after each change. If scheduling fails despite short measured submission gaps, reduce model work or change the speech backend under blinded quality checks.
3. **Close the local loop.** Add listening, CPU dialogue, recognition, cancellation, echo and Chromium. Include four mid-speech interruptions, one after a long prompt. Require co-loaded p95 ≤25 ms through completed encode, p99 within 33⅓ ms, speech RTF below 0.70, p95 to 160 ms useful PCM ≤250 ms and no speech drops. Record p95 across whole observations, not a sum of stage percentiles.
4. **Ten minutes.** Test 18,000 picture deadlines, with at most 180 misses under the 99% requirement, no unexplained stall over 100 ms, no growing queues and no swapping. Two independent clocks differing by 100 ppm would diverge 60 ms over 600 s without feedback. Measure relative drift and presentation skew with actual played samples. Require p95 ≤40 ms and p99 ≤80 ms. Repeat on headset and speakers. A failed arm rejects that configuration, not every possible local approach.

The current evidence rejects unchanged production and simple buffering. No future 10-minute budget, scheduling improvement or Nora-level visual result has been verified. No new inference or implementation was performed for this analysis.
