# V3 Live Session Coordinator (`v3.live_session`)

Threaded synchronous real-time session scheduler for the first V3 live slice
(`docs/v3/LIVE_SLICE.md`, commit `ed829ef`).

Pure Python 3.11+ standard library implementation with CPU-safe imports, no GPU
code, no sibling runtime imports, and no implicit test-double fallbacks.

## Public API (`v3.live_session`)

All public symbols are exported from `v3/live_session/__init__.py`.

### `Session(*, voice, motion, renderer, config=None)`

Owns injected `voice`, `motion`, and `renderer` providers and their lifecycles.
Explicitly validates required callable methods on construction and fails with
`TypeError` if any provider or method is missing.

| Method | Signature | Behavior |
| --- | --- | --- |
| `start` | `start() -> None` | Calls `voice.start()`, `renderer.start()`, captures initial `motion.snapshot()`, and spawns the dedicated voice worker and paced scheduler threads. Idempotent while running; cleans up already-started providers if startup fails. |
| `speak` | `speak(*, text: str) -> int` | Increments `epoch`, resets epoch `pts` to `0`, invalidates queued output and unsent PCM, schedules motion rewind to the last acknowledged snapshot plus `motion.interrupt()`, wakes blocked producers/pullers, cancels any running voice stream outside the state lock, and queues the new utterance on the single voice worker. Returns the new `int` epoch. |
| `interrupt` | `interrupt() -> int` | Same atomic epoch advance, queue invalidation, motion rewind, and voice cancellation as `speak()`, switching the new epoch to continuous listening (`pts = 0`). Returns the new `int` epoch. |
| `ack` | `ack(*, epoch: int, pts: int) -> None` | Records presentation of the tick spanning `[pts, pts + 1600)` in `epoch`. Advances the unacknowledged lead window, anchors motion rewind to the exact acknowledged snapshot, and prunes older snapshots. Rejects stale/regressive/future/unproduced acks safely; validates non-negative `int` types and 1,600-sample alignment. |
| `pull` | `pull(*, timeout: float) -> SessionPacket \| None` | Blocks up to `timeout` seconds (`0.0` for non-blocking poll) for the next paired tick of the active epoch, returning `None` on timeout or close. Raises `SessionError` subclasses immediately when a provider faults. |
| `close` | `close() -> None` | Idempotent, bounded shutdown (`config.shutdown_timeout_s`). Cancels active voice work, joins workers within budget (calling `voice.close()` to unblock wedged streams), closes `renderer` once the scheduler exits, and flushes/closes the trace writer. Also supported via `with Session(...) as session:`. |
| `telemetry` | `telemetry() -> SessionTelemetry` | Returns a thread-safe point-in-time snapshot (`.to_dict()` JSON-serializable) of epochs, sample/tick counts, underruns, backpressure waits, stale drops, motion/render/service latencies, and error/shutdown state. |

### Packet Contract (`pull()` return dict)

Each returned dict represents exactly one 30 Hz tick (`[pts, pts + 1600)` at 48 kHz):

| Key | Type | Semantics |
| --- | --- | --- |
| `epoch` | `int` | Active epoch (`0` initially, incremented on every `speak()` and `interrupt()`). |
| `pts` | `int` | Start sample of the tick within `epoch` (`0, 1600, 3200, ...`). |
| `pcm` | `bytes` | Exactly `3,200` bytes (`1,600` mono signed 16-bit little-endian 48 kHz samples). |
| `jpeg` | `bytes` | Complete rendered JPEG payload from `renderer.render(...)`. |
| `listening` | `bool` | `True` before speech onset, between turns, and after EOF; `False` during active speech ticks (including mid-utterance underrun silence ticks). |
| `valid_samples` | `int` | `0..1600` actual speech samples before zero right-padding (`0` for listening or underrun ticks; `1600` for full speech ticks; `1..1599` for a partial EOF tail tick). |

### Configuration (`SessionConfig`)

Key defaults matching `docs/v3/LIVE_SLICE.md` and `V3_ONE_AVATAR_PLAN.md` §3.1:

- `max_unacked_ticks = 6`: caps unacknowledged lead at 6 ticks (200 ms / 9,600 samples).
- `max_pcm_queue_samples = 30_720`: caps upstream prepared TTS buffer at 640 ms (61,440 bytes); blocks the voice producer rather than dropping words.
- `max_output_queue_samples = None`: defaults to `max_unacked_ticks * 1,600` samples.
- `startup_lead_samples = 1_600`: requires at least one complete tick (or EOF for short utterances) before switching from listening to speaking; configurable up to `max_pcm_queue_samples` (e.g., `7_680` for 160 ms lead).
- `max_motion_snapshots = None`: defaults to `max(16, max_unacked_ticks + 4)`.
- `tick_period_s = None`: exact rational 30 Hz (`(tick_index * 1_000_000_000) // 30` ns, zero cumulative drift); set a non-negative `float` only for accelerated synthetic tests.
- `shutdown_timeout_s = 5.0`: bounded `close()` wait budget.
- `trace_path = None`, `trace_kind = "measured"`, `run_id`, `session_id`, `clock_id`, `on_event`: optional canonical JSONL trace output compatible with `v3.eval.schema.validate_trace_events`. Never writes raw utterance text, PCM bytes, or JPEG bytes.
- `expected_character_revision`, `expected_basis_revision`: optional fatal pose revision verification against `ControlState`.

### Error Hierarchy

- `SessionError(RuntimeError)`
  - `SessionStateError` / `SessionClosedError`
  - `ProviderError` (`stage`, `epoch`, `pts`)
    - `VoiceProviderError` (epoch-scoped on `stream()` failure; caller can recover with a subsequent `interrupt()` or `speak()`)
    - `MotionProviderError` / `RevisionMismatchError` (fatal to the session)
    - `RendererProviderError` (fatal to the session)

## Behavioral Invariants

1. **Exclusive provider ownership:** The single scheduler thread exclusively invokes `motion.step`, `motion.snapshot`, `motion.restore`, `motion.interrupt`, and `renderer.render`. The single voice worker exclusively invokes `voice.stream` (strictly one active utterance at a time).
2. **Sample-exact TTS buffering & EOF:** Incoming PCM byte chunks (arbitrary sizes, including 0-byte and odd-byte splits) are buffered into a contiguous byte stream. Mid-utterance starvation holds partial `<1600`-sample buffers intact, emits starvation silence (`listening=False, valid_samples=0`), records `underrun_count` and `media.starvation`, and never drops speech. On normal EOF, odd trailing byte counts raise `VoiceProviderError`, short tails emit one final tick with exact `valid_samples` and zero right-padding, exact multiples emit zero extra speaking ticks, and empty 0-sample utterances transition directly to listening.
3. **Ack-based motion rewind:** Each committed tick stores its post-step motion snapshot before enqueueing the packet. On `interrupt()` or `speak()`, queued packets and unsent PCM are purged immediately, and the scheduler restores the last acknowledged snapshot (or epoch entry baseline if no tick in the cancelled epoch was acked) followed by `motion.interrupt()`.
4. **Non-blocking cancellation:** `speak()` and `interrupt()` never block on `motion.step()` or `renderer.render()`. Stale in-flight renders and late voice chunks are fenced by epoch and discarded; a cancel watchdog retries `voice.cancel()` if a stale stream misses an early cancel.

## Commands (CPU-Only)

Run from the repository root:

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m pytest v3/tests/live_session -ra

ruff check v3/live_session v3/tests/live_session
```

## Scope & Limitations

- Verified with isolated CPU unit and integration-style tests using injected test doubles only.
- Real R2 `v3.live_voice.Voice`, `v3.live_motion.Motion`, R1 `v3.live_render.Renderer`, `v3.live_browser` playout, GPU co-load latency, and physical audio/video synchronization remain outside this package and require separate real-stack verification under `v3/.gpu.lock`.
- If a broken renderer permanently hangs inside `renderer.render()` past `shutdown_timeout_s`, `close()` returns cleanly on deadline with `telemetry().shutdown_timed_out == True` and skips concurrent `renderer.close()` to avoid tearing down an active GPU context from another thread.
