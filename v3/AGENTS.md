# V3 implementation

Read [the V3 plan](../V3_ONE_AVATAR_PLAN.md), [research notes](../docs/v3/RESEARCH.md) and [trial protocol](../docs/v3/TRIALS.md). The user chose a fresh build for one fictional adult, one natural voice and a local 16 GB GPU. V2's phase order and Qwen selection apply to V2 only. Preserve older code, data and caches. Keep all new runtime code and dependencies here.

## Code map for the first experiments

| Work | Owned paths under v3/ |
| --- | --- |
| R0 measurement and replay | eval/, bench/device.py, tests/r0/, package files at the root and shared directory initializers |
| R1 portrait | portrait/, character/, bench/ceiling.py, tests/r1/ |
| R2 voice | speech/, tests/r2/ |

Run Python modules from the repository root as `python -m v3.<package>.<module>`. Keep each experiment runnable independently. Use the plan's event fields, integer 48 kHz presentation samples and half-open intervals. Use JSONL for event traces. Record source rates, revisions, units, and whether a trace is synthetic or measured.

Use separate local environments and output directories per experiment. Serialize GPU experiments with `flock v3/.gpu.lock <command>`. Keep private inputs, weights, generated media and run traces under ignored local paths. Never infer consent from an existing file. Keep credits and source hashes in versionable manifests. Treat absent evidence as an open gate.


## Validation and Git handoff

Read [STATUS.md](STATUS.md) before work. Keep experiment-level `trace.jsonl` diagnostics and export validated `events.jsonl` through `v3.eval.probe_trace`. Record what was measured, including missing inputs, in the status file. Do not mark a visual or voice gate complete on fixture evidence.

Start with `git status -sb` and check the upstream. Stage only the intended files. Run relevant tests and `git diff --cached --check`, then commit each coherent change with a short scoped message. Push completed work to the current upstream and verify the remote head unless the user specifies otherwise. Never force-push or add generated media, model caches, or private assets. For concurrent work in one checkout, one designated integrator handles Git after the workers finish. Workers report owned files and tests to avoid racing on the shared index.
