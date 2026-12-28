---
name: avatar-research-evidence
description: Verify avatar, speech, motion and dialogue model evidence, releases, licenses, artifact safety and benchmark boundaries before selecting or updating components (V3 default; legacy V2 scoped).
---

# Avatar research verification

Default to V3. Read [RESEARCH.md](../../../docs/v3/RESEARCH.md), [V3_ONE_AVATAR_PLAN.md](../../../V3_ONE_AVATAR_PLAN.md), [TRIALS.md](../../../docs/v3/TRIALS.md), [v3/STATUS.md](../../../v3/STATUS.md) and [profile.toml](../../../v3/eval/profile.toml).

Evaluate candidates for one original fictional adult, one natural English voice and an offline call on the local 16 GB RTX 4070 Ti SUPER with a six-core CPU. Keep voice selection open. Use the current plan for trial order and require blind sound-only, face-with-voice and Opus trials before declaring a winner. Check the [3D head decision](../../../docs/v3/GAUSSIAN_DECISION.md) for the current comparison against LivePortrait. Distinguish released inference code, a verified checkpoint, a local visual result and a complete shared-GPU call.

Noncommercial models remain eligible for local research on equal technical and quality criteria. Record code, weights, tokenizers, face trackers, datasets, reference assets and output terms separately without treating commercial clearance as a quality score. Actual research access conditions and consent still apply.

- Resolve exact model/repository identity, pinned commit or revision, paper date, actual weight release date and access date separately. Never conflate similar names (e.g., commercial LiveAvatar LITE events vs Alibaba's LiveAvatar weights; closed demo claims such as Emma/Nuplex or Nora vs verifiable public architectures; provider-voice vs controlled-voice leaderboards).
- Inspect source code and configs behind streaming or real-time claims. Separate input accumulation/text quotas, first useful speech or pixels (excluding initial silence and empty vocoder returns), steady throughput/RTF, irrevocable audio and future lookahead (V3 acoustic budget ≤80 ms vs multi-hundred-ms or chunked diffusion), and real browser presentation. Distinguish genuine incremental emission while later text is withheld from batch-then-chunked demo scripts.
- Verify artifact safety and provenance before adopting binaries: pin publisher, byte sizes and SHA-256 digests; reject untrusted pickles and blind remote model code; require safetensors or statically opcode-audited `weights_only=True` loading (as in `v3/portrait/liveportrait_model.py` and `v3/speech/dots.py`). Missing `LICENSE` stays unresolved; new upstream terms do not relicense older derivatives. Never assume consent, serving rights or training rights from legacy caches or local reference videos.
- Normalize only compatible boundaries: media duration, both dynamic crop and full output resolution, full compose/encode path, hardware (never extrapolate H100/H800/multi-GPU results to a 16 GB 4070 Ti SUPER), precision, stream mode and cache state. FPS and first-useful-output are distinct metrics.
- Label local measured observation, source inspection, independent blinded human rating, third-party reproduction, author report, practitioner issue and unresolved claims separately. Stars, downloads and marketing demos are not quality scores; keep raw scores with direction, revisions, sample/rater counts, uncertainty and access date.
- Do not promote a component without code/weight availability, local 16 GB feasibility, safety verification and the applicable V3 trial gate. Do not download large weights merely to prove a release exists. For runtime/SDK dependencies (such as LiveKit pre-encoded publishing or LAM), verify the tagged release API, transitive binary compatibility and separate weight licenses directly.

Write primary links, pinned revisions, provenance, remaining uncertainty and gate consequences into the V3 docs while preserving prior measurements and their original conditions.

## Legacy V2 scope

Only when explicitly selecting or updating V2 components, consult [RESEARCH_EVIDENCE.md](../../../docs/v2/RESEARCH_EVIDENCE.md), [MODEL_QUALITY_BENCHMARKS.md](../../../docs/v2/MODEL_QUALITY_BENCHMARKS.md#6-staged-quality-qualification-q0) (Q0), [DEPLOYMENT_RESEARCH.md](../../../docs/v2/DEPLOYMENT_RESEARCH.md) and [IMPLEMENTATION_PHASES.md](../../../docs/v2/IMPLEMENTATION_PHASES.md), where `Qwen/Qwen3-TTS-12Hz-1.7B-Base` is the user-selected default.
