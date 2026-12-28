# V3 implementation

Read [the V3 plan](../V3_ONE_AVATAR_PLAN.md), [research notes](../docs/v3/RESEARCH.md) and [trial protocol](../docs/v3/TRIALS.md). The user chose a fresh build for one fictional adult, one natural voice and a local 16 GB GPU. V2's phase order and Qwen selection apply to V2 only. Preserve older code, data and caches. Keep all new runtime code and dependencies here.

## Concurrent ownership for the first experiments

| Work | Owned paths under v3/ |
| --- | --- |
| R0 measurement and replay | eval/, bench/device.py, tests/r0/, package files at the root and shared directory initializers |
| R1 portrait | portrait/, character/, bench/ceiling.py, tests/r1/ |
| R2 voice | speech/, tests/r2/ |

Run Python modules from the repository root as `python -m v3.<package>.<module>`. Keep each experiment runnable independently. Use the plan's event fields, integer 48 kHz presentation samples and half-open intervals. Use JSONL for event traces. Record source rates, revisions, units, and whether a trace is synthetic or measured.

Use separate local environments and output directories per experiment. Serialize GPU experiments with `flock v3/.gpu.lock <command>`. Keep private inputs, weights, generated media and run traces under ignored local paths. Never infer consent from an existing file. Keep credits and source hashes in versionable manifests. Treat absent evidence as an open gate.
