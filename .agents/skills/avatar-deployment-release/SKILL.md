---
name: avatar-deployment-release
description: Prepare or verify TalkingHeadAvatar local offline demo provisioning, startup readiness, safety, fault recovery and release evidence (V3 default; legacy V2 hosted/revocation scoped).
---

# Avatar deployment and release

Default to V3. Use [V3_ONE_AVATAR_PLAN.md](../../../V3_ONE_AVATAR_PLAN.md#4-ship-a-call-including-the-last-ten-percent), [TRIALS.md](../../../docs/v3/TRIALS.md), [v3/STATUS.md](../../../v3/STATUS.md), [v3/AGENTS.md](../../../v3/AGENTS.md), [profile.toml](../../../v3/eval/profile.toml) and [character manifest](../../../v3/character/manifest.json).

Confirm the exact target profile before choosing checks. The V3 target is **one local offline desktop research demo** on the single RTX 4070 Ti SUPER (16 GB) and 6-core CPU, with Chromium on the same machine—no cloud inference, external accounts, multi-tenant admission, forced TURN or user enrollment/revocation service. Planned R6 scripts (`v3/ops/doctor`, `v3/ops/start`, `v3/eval/acceptance`) do not exist yet; never treat planned names as implemented CLIs.

Provisioning, provenance and safety:

- Separate explicit offline provisioning from runtime startup. Keep V3 dependencies isolated per experiment under `v3/.local/`, preserving host drivers, SELinux, global settings and V1/V2.
- Pin code revisions, model/pack SHA-256 hashes and rights records. Noncommercial models remain eligible for local research; record code, weight, dataset and asset terms separately without implying commercial redistribution rights.
- Enforce safe artifact loading (safetensors or opcode-audited `weights_only=True`, no untrusted pickle, no blind remote code) and preflight validation (`python3 -m v3.portrait.render --preflight-only`, `v3/eval/manifest.py`, `v3/speech/dots.py`). Never infer consent, reuse legacy cache assets or package local reference clips (such as `v3/artifacts/performance/`) into serving assets.
- Bind local services to loopback with ephemeral room credentials and same-origin controls. Keep visible AI disclosure on-screen, keep optional camera cues on-device (discard frames by default) and keep raw calls, face frames, voice prompts, weights, unblinded keys and traces under ignored local paths (`v3/.local/`, `v3/artifacts/`) — never in Git or routine logs.

Startup readiness, fault recovery and release evidence (R4–R6):

- Prewarm models, fixed character appearance cache, voice conditioning and rotating GPU/encoder surfaces (including partial tail blocks) before accepting calls. Target cold join to interactive character ≤5 s after model-ready and report process cold start separately.
- Verify all required fault injections in [TRIALS.md](../../../docs/v3/TRIALS.md#the-show-test): permission rejection, blocked autoplay, device loss, brief network drop, dropped IDR, TTS stall, late callbacks, GPU worker exit, OOM, second join and hang-up during every init state. Confirm bounded recovery or clean stop, zero stale playback, clean device release and clean rejoin; never show a live indicator on stale video.
- Release requires a fresh offline start (internet disconnected), three uncut 10-minute show calls (headset, speakers, new caller), a 2-hour mixed rehearsal, an 8-hour single-session reliability soak and the complete [TRIALS.md](../../../docs/v3/TRIALS.md#acceptance-card) acceptance card and frozen evidence bundle (run manifest, code/checkpoint/pack hashes, timing/device traces, optical/acoustic calibration, anonymized human ratings, failure list and exact launch/recovery steps). Retest the whole call if voice, tokenizer, character, render backend, motion index or playback buffering changes. Old V2 results cannot satisfy V3.

Report the qualified profile, evidence paths and unresolved blockers candidly. Execute external deployments, package/driver changes, large downloads or destructive actions only when explicitly authorized by the user; this procedure grants no permission on its own.

## Legacy V2 scope

Only when explicitly qualifying V2 local or hosted deployment, follow [DEPLOYMENT_AND_RELEASE.md](../../../docs/v2/DEPLOYMENT_AND_RELEASE.md), journeys J01–J10 in [IMPLEMENTATION_BACKLOG.md](../../../docs/v2/IMPLEMENTATION_BACKLOG.md) and [MODEL_QUALITY_BENCHMARKS.md](../../../docs/v2/MODEL_QUALITY_BENCHMARKS.md) — covering external-network WebRTC/forced TURN/TLS, LiveKit room-generation closure and token revocation, liveness vs readiness/admission, lease fencing, multi-session load, upgrade/drain/rollback, PostgreSQL backup restore with revocation tombstones and SBOM/runbooks.
