---
name: avatar-av-sync
description: Implement or diagnose TalkingHeadAvatar audio/video clocks, 48 kHz sample accounting, EOF, drift, queue policies and interruption cancellation (V3 default; legacy V2 scoped).
---

# Avatar synchronization

Default to V3. Read [the live system contract](../../../V3_ONE_AVATAR_PLAN.md#3-the-live-system) (§3.1–3.3), [TRIALS.md](../../../docs/v3/TRIALS.md), [profile.toml](../../../v3/eval/profile.toml), [v3/STATUS.md](../../../v3/STATUS.md) and [v3/eval/README.md](../../../v3/eval/README.md).

Use one logical **48 kHz** integer presentation timeline running continuously across silence, speech and EOF: audio advances **480 samples per 10 ms** and video **1,600 samples per frame at 30 Hz**. Keep caller microphone capture on its own **16 kHz** clock (320 samples per 20 ms, 200 ms pre-roll) with explicit `ClockMapping` offset, drift and uncertainty before subtracting timestamps. Audio presentation is the master; generation completion, pipe write, container mux and packet arrival are not presentation times.

Every event carries `session`, `turn`, `epoch`, `sequence`, `clock_id`, `monotonic_ns`, `trace_kind` (`synthetic` or `measured`) and `outcome`. Media events carry half-open `[first_sample, end_sample)`, `sample_rate`, `valid_samples` and `kind` (`speech`, `synthetic_silence`, `real_silence`, `eof`, `padding`, `starvation`, `cancellation`, `discontinuity`, `video_frame`, `pose`). Every pose carries `character_revision` and `basis_revision`; reject mismatches fatally.

Preserve exact rational source-to-48 kHz mapping (`SourceRateMapper` / `StatefulResampler`) and resampler history, tracking source-to-playout intervals without secretly stretching speech. Distinguish initial silence, model padding and starvation from playable speech and EOF; queue-empty is not EOF. Flush short tails once with tagged right padding and play only valid samples.

Start an utterance only when both PCM and the first frame's pose have a valid horizon (V3 target: 160 ms PCM lead, ≤80 ms total future acoustic context including analysis/search lag). Report safe lead as `min(pcm_ready_end, motion_ready_end) - next_audio_sample` in one timebase. Bound queues upstream of cancellation (target 160–320 ms prepared, cap 640 ms) and cap irreversible sender audio at 40 ms (1,920 samples), render submission at 2 frames and video capture wait at 1 frame. Under overload drop stale video, shed optional effects/speculation, apply backpressure or explicitly fail the epoch; never silently delete words.

Keep mic capture continuous during output and distinguish reversible overlap attenuation from confirmed takeover; verify paired behavior so soft acknowledgments keep the floor while redirects or Stop yield. Hard cancellation increments `epoch` before blocking work, rejects late provider/EOF/ack callbacks, purges unsent PCM and mouth curves, does not drain cancelled TTS into playback and retires the old track pair. Sender queue clears never flush a browser decoder or jitter buffer: bind replacement tracks to session, participant, epoch and audio/video SIDs, require a fresh neutral keyframe and audio priming before opening playback, reject reordered reopens and prohibit interpolation across reset boundaries. Retain only adequately presented speech in assistant history.

Validate traces with `python3 -m v3.eval.replay` (built-in fixtures and `validate`) and convert native R1/R2 traces via `python3 -m v3.eval.probe_trace`. Two separately valid R0 files or zero-lag offline MP4 mux checks (`v3.motion.pilot`) cannot prove live presentation sync (R4/R5 live actor, LiveKit binding and external optical/acoustic calibration remain open; targets are presentation skew p95 ≤40 ms, p99 ≤80 ms, vocal stop p95 ≤200 ms, p99 ≤350 ms).

Report the faulty boundary, invariant restored, `trace_kind`, validation commands run and remaining measurement uncertainty. Keep clock logic independent of the neural model.

## Legacy V2 scope

Only when explicitly working on V2 (`v2/`), follow sections 6–9 of [V2_RESEARCH_AND_BUILD_PLAN.md](../../../V2_RESEARCH_AND_BUILD_PLAN.md), [VALIDATION_PROTOCOL.md](../../../docs/v2/VALIDATION_PROTOCOL.md) and the cancel-resume and native transport contracts in [E2E_IMPLEMENTATION_SPEC.md](../../../docs/v2/E2E_IMPLEMENTATION_SPEC.md).
