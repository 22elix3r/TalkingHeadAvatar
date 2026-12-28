# V3 R0 Evaluation, Replay, and Provenance Harness

This directory implements the R0 measurement and deterministic replay foundation for V3 (`V3_ONE_AVATAR_PLAN.md`, `docs/v3/TRIALS.md`, and `v3/AGENTS.md`). It uses pure Python standard library modules (Python ≥ 3.11) so CPU-only offline runs require no third-party runtime installs or V2 imports.

> **Evidence boundary:** R0 fixtures emit `trace_kind = "synthetic"` traces and verify timing, sample-accounting, schema, provenance, and fencing invariants. Passing R0 fixtures **does not** satisfy visual, speech, conversational, or hardware co-load acceptance gates.

## Files in `v3/eval/` and `v3/bench/`

- `v3/eval/profile.toml` — Frozen R0 hardware, shot, 48 kHz sample-clock, buffer, voice-direction, model-anchor, and acceptance target profile (`status = "proposed_profile_unmeasured"`).
- `v3/eval/held_out_lines.json` — Frozen held-out English evaluation lines kept disjoint from any motion index or voice prompt transcript.
- `v3/eval/profile.py` — Validates `profile.toml`, reads `docs/v3/scenes.json` strictly read-only, validates held-out lines, and inspects asset provenance (allowing R1's `v3/character/manifest.json` to be absent by default).
- `v3/eval/schema.py` — Canonical JSONL event schema (`schema_version = 1`), explicit `ClockMapping` with drift/uncertainty, strict non-finite JSON rejection, and stream-level invariant validator.
- `v3/eval/manifest.py` — Run manifest builder/validator with git HEAD/diff digests, SHA-256 file hashes, optional character/basis revisions, device telemetry snapshot, and explicit missing-asset ledger.
- `v3/eval/replay.py` — Deterministic 48 kHz sample-clock replay engine (`SampleClockReplayEngine`), exact rational `SourceRateMapper`, and CPU-only CLI (`python -m v3.eval.replay`).
- `v3/eval/fixtures.py` — Built-in deterministic fixtures, including the worked interruption trace and matched-seed soft-acknowledgment control from `V3_ONE_AVATAR_PLAN.md` §3.2.
- `v3/bench/device.py` — Host CPU/RAM/swap/disk + passive `nvidia-smi` GPU telemetry snapshot/sampler/summarizer and `gpu_lock()` (`v3/.gpu.lock`) context manager.

## Running from the Repository Root

All modules run from the repository root via `python3 -m v3.<package>.<module>`. Local run outputs should be written under ignored `v3/artifacts/r0/`.

### 1. List and run deterministic replay fixtures (CPU-only offline)

```sh
python3 -m v3.eval.replay fixtures list

python3 -m v3.eval.replay fixtures run --all --cpu-only \
  --output-dir v3/artifacts/r0/fixtures

python3 -m v3.eval.replay fixtures run worked_interruption_yield --seed 42 \
  --output-dir v3/artifacts/r0/worked
```

Omit `--cpu-only` to capture live host/GPU telemetry into each run manifest when `nvidia-smi` is available.

### 2. Validate any JSONL event trace

```sh
python3 -m v3.eval.replay validate v3/artifacts/r0/fixtures/cadence_480_1600.jsonl \
  --expected-character-revision char-fixture-v1 \
  --expected-basis-revision basis-fixture-v1
```

Exit codes: `0` = valid trace; `1` = schema or timeline invariant violation.

### 3. Build a run provenance manifest (with optional R1 character manifest)

```sh
# Succeeds even when R1's v3/character/manifest.json is absent (records status="absent")
python3 -m v3.eval.replay manifest \
  --run-id r0-check \
  --output v3/artifacts/r0/manifest.json

# Explicitly fail (exit code 2) if character manifest or another required asset is missing
python3 -m v3.eval.replay manifest \
  --require-character-manifest \
  --require-asset v3/artifacts/r0/nonexistent.wav
```

### 4. Inspect `docs/v3/scenes.json` (read-only)

```sh
python3 -m v3.eval.replay scenes
python3 -m v3.eval.replay scenes --group redirect
```

### 5. Capture and summarize device telemetry

```sh
# Single snapshot (uses nvidia-smi when present; pass --cpu-only to skip GPU query)
python3 -m v3.bench.device snapshot --output v3/artifacts/r0/device-snapshot.json

# Periodic telemetry sampling (JSONL + summary)
python3 -m v3.bench.device sample --duration-s 1.0 --interval-ms 250 \
  --output v3/artifacts/r0/device-trace.jsonl \
  --summary-output v3/artifacts/r0/device-summary.json

# Summarize an existing telemetry trace
python3 -m v3.bench.device summarize v3/artifacts/r0/device-trace.jsonl
```

Passive `nvidia-smi` telemetry never acquires `v3/.gpu.lock`. Active GPU experiments should serialize via `flock v3/.gpu.lock <command>` or `v3.bench.device.gpu_lock()`.

### 6. Run the R0 offline test suite

```sh
python3 -m pytest -q v3/tests/r0
```

## Canonical JSONL Event Schema (`schema_version = 1`)

Every JSONL line is a strict JSON object (no `NaN`/`Infinity`) with:

- Required core fields: `schema_version`, `run`, `session`, `turn`, `epoch` (int ≥ 0), `sequence` (strictly increasing int per session), `event`, `clock_id`, `monotonic_ns` (non-decreasing int per `(session, clock_id)`), `trace_kind` (`"synthetic"` | `"measured"`), `outcome`.
- Media interval fields (required together on `audio.*`, `tts.*`, `video.*`, `media.*` events): half-open `[first_sample, end_sample)`, `sample_rate` (Hz), `valid_samples` (`0 <= valid_samples <= end_sample - first_sample`), `kind` (`speech`, `synthetic_silence`, `real_silence`, `eof`, `padding`, `starvation`, `cancellation`, `discontinuity`, `video_frame`, `pose`).
- Source-mapping fields (required together when present): `[source_sample_start, source_sample_end)`, `source_rate_hz`, optional `source_clock_id`.
- Pose provenance fields (required on `pose.*` / `kind == "pose"`): `character_revision`, `basis_revision`. Any mismatch against expected revisions is **fatal**.
- Timing/accounting units are explicit in field names: `_ns` (nanoseconds), `_hz` (Hertz), `_sample` / `_samples` (integer samples), `_mib` (mebibytes).

## Built-in Deterministic Fixtures

| Fixture | Invariants verified | Scene refs |
|---|---|---|
| `cadence_480_1600` | Continuous 48 kHz clock across silence/speech/EOF/silence; exact 480-sample audio (10 ms) & 1,600-sample video (30 Hz) intervals; lead-in silence & safe lead tracking | S01, S02 |
| `source_mapping` | Exact rational resampling (44.1/24/16 kHz → 48 kHz) over 0/1-sample & irregular chunks with resampler delay and source-to-playout ledger | S14 |
| `eof_and_short_tails` | <480-sample utterance with tagged right padding, non-divisible 44.1 kHz EOF flush, empty 0-sample utterance, duplicate EOF ignored, starvation ≠ EOF | S16 |
| `stale_epoch_rejection` | Hard cancel increments epoch; late TTS, pose, EOF, ack, and retired-binding reopen attempts all rejected | S10, S19 |
| `discontinuity_and_drift` | +100 ppm caller capture clock mapping with uncertainty; reconnect discontinuity with no cross-boundary interpolation | S20 |
| `worked_interruption_yield` | Exact Plan §3.2 exposure trace: 96,000 presented / 97,920 sent / 111,360 prepared → 13,440 unsent purged, 1,920 receiver suppressed; `"Tuesday afternoon"` withheld; clean epoch-2 `"Thursday"` resume | S09, S12, S13 |
| `worked_interruption_keep_control` | Same seed & state with soft acknowledgment `"Right."` → keeps floor, delivers `"Tuesday afternoon"` into history; paired check fails if both cancel | S05, S07 |
| `revision_mismatch_fatal` | Negative fixture proving mismatched `basis_revision` on pose halts replay fatally | — |
