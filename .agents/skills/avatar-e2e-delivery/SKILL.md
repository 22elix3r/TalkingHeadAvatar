---
name: avatar-e2e-delivery
description: Implement or review TalkingHeadAvatar end-to-end flows across portrait, speech, motion, media, dialogue and browser playback using the V3 R0–R6 build order (legacy V2 packages scoped).
---

# Avatar end-to-end delivery

Default to V3. Start every implementation session with [v3/STATUS.md](../../../v3/STATUS.md), [v3/AGENTS.md](../../../v3/AGENTS.md), [V3_ONE_AVATAR_PLAN.md](../../../V3_ONE_AVATAR_PLAN.md) (including [Build order](../../../V3_ONE_AVATAR_PLAN.md#build-order) and [Nora revision](../../../V3_ONE_AVATAR_PLAN.md#revision-after-the-nora-comparison)) and [TRIALS.md](../../../docs/v3/TRIALS.md).

Honor the V3 product and execution boundaries:

- Build **one original fictional adult** with **one directed natural English voice** (voice selection is open) for a local, offline, real-time full-duplex webcam call on the local 16 GB RTX 4070 Ti SUPER. Keep a visible AI disclosure in the shot.
- Keep all new runtime code and isolated dependencies under `v3/`, runnable via `python3 -m v3.<package>.<module>`. Preserve V1 and V2 intact with no V2 runtime imports or schema migrations.
- **Out of scope for V3:** general user enrollment or capture pipelines, character libraries, external accounts, multi-tenant APIs/PostgreSQL lifecycle, cloud inference, admission sweeps and virtual camera work.

Follow the gated **R0 → R6** order and distinguish implemented code from open milestones (never treat planned R3–R6 paths or CLIs as existing features):

- **Implemented foundations:** `R0` replay/provenance/device telemetry (`v3/eval/`, `v3/bench/device.py`); `R1` portrait calibration/render/compose/ceiling and offline acting studies (`v3/portrait/`, `v3/character/`, `v3/bench/ceiling.py`, `v3/motion/{pilot,directed,performance}.py` — still approved, motion review open); `R2` `dots` incremental adapter, falsification probe, blind audition pilot and two-process GPU co-load benchmark (`v3/speech/`, `v3/bench/coload.py` — human voice selection, comparators, Opus parity and shared GPU budget remain open).
- **Planned/open milestones:** `R3` causal audio-to-mouth driver on held-out lines (closure F1 ≥0.90); `R4` persistent GPU owner, 48 kHz media clock, LiveKit publisher, browser playout and hard interruption; `R5` CPU streaming ASR, Smart Turn v3.2 + overlap floor policy, local CPU LLM, delivered history and acting director; `R6` Call UI, failure states, offline startup and 10-minute uncut show calls.
- Respect the V3 stop rule: prove the visual shot and recover the co-loaded GPU margin before wiring chat shells; remove privileged offline reference data before R3 held-out testing and never package reference clips, reference audio or time-indexed reference gestures into the serving runtime.

Enforce live-system and UX invariants across R3–R6:

- One persistent room, performer and session actor; start attentive listening on connect with no per-turn model, process, GPU context or participant respawn, and no disk/DB/web callbacks on the render path.
- Separate caller speech, floor ownership, visible behavior, generation and **presented** speech; only confirmed presented content enters assistant history.
- Keep the R6 Call UI restrained: character at call size, device/mic/speaker check, Join, visible AI label, mic/camera (explicit permission, on-device coarse attention cues only, discard frames by default), presentation-aligned captions, Stop speaking and Hang up. No model names, uploaders, debug dashboards or synthetic thinking loops in the main view. Handle autoplay block, mic refusal, device loss, disconnect, worker exit, OOM and second join with explicit recoverable states; never show a live indicator on stale video.

Close each milestone with code, offline CPU tests (`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest v3/tests -ra`), `ruff check v3 --exclude .local`, validated `events.jsonl` (`python3 -m v3.eval.replay validate`, converting native traces via `python3 -m v3.eval.probe_trace`), `flock v3/.gpu.lock` for GPU runs and candid updates to [v3/STATUS.md](../../../v3/STATUS.md). Never claim E2E completion from unit tests, synthetic fixtures, mocked speech or offline MP4s. Keep weights, generated media, traces and private inputs in ignored local paths (`v3/.local/`, `v3/artifacts/`); never infer consent, reuse legacy caches or commit generated media/private assets.

## Legacy V2 scope

Only when explicitly working on V2 (`v2/`), follow [IMPLEMENTATION_PHASES.md](../../../docs/v2/IMPLEMENTATION_PHASES.md) (P00–P09), [IMPLEMENTATION_STATUS.md](../../../docs/v2/IMPLEMENTATION_STATUS.md), [IMPLEMENTATION_BACKLOG.md](../../../docs/v2/IMPLEMENTATION_BACKLOG.md), [E2E_IMPLEMENTATION_SPEC.md](../../../docs/v2/E2E_IMPLEMENTATION_SPEC.md) and [V2_RESEARCH_AND_BUILD_PLAN.md](../../../V2_RESEARCH_AND_BUILD_PLAN.md) — including the Qwen3-TTS default, authenticated APIs, PostgreSQL durable state, fenced leases, enrollment/consent and revocation winning concurrent publication.
