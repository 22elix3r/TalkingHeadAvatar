# V3 Live Browser Playback Slice (`v3.live_browser`)

Local loopback-only HTTP + binary WebSocket server and AudioWorklet browser client implementing the browser playback layer defined in [docs/v3/LIVE_SLICE.md](../../docs/v3/LIVE_SLICE.md).

## Scope & Provider Composition

- **Loopback-only, single client:** Binds strictly to loopback hosts (`127.0.0.1`, `localhost`, `::1`). Non-loopback hosts such as `0.0.0.0` are rejected. WebSocket upgrades require an exact same-origin loopback `Origin` header (`403 Forbidden` on mismatch) and allow one active browser client at a time (`409 Conflict` when busy).
- **Lazy real-provider composition:** Importing `v3.live_browser` is CPU-safe and does not import GPU, audio, or sibling provider packages. When the browser user clicks **Start call** (user gesture), `create_real_session()` lazily imports and composes:
  - `v3.live_voice.Voice()`
  - `v3.live_motion.Motion()`
  - `v3.live_render.Renderer()`
  - `v3.live_session.Session(voice=voice, motion=motion, renderer=renderer)`
  Missing modules or runtime dependencies fail explicitly with structured errors surfaced in the UI; there is no silent fallback to synthetic test doubles.
- **No microphone capture, no external assets, no fake latency:** All HTML, CSS, JS, and AudioWorklet assets are served locally from `v3/live_browser/static/` with a strict self-only `Content-Security-Policy`. Unmeasured metrics report `—` / `null`.
- **Privacy hygiene:** Server logs and optional JSONL traces (`--trace-out`) never record raw user text, raw PCM audio, or raw JPEG bytes.

## Dependencies

- **Python 3.11+** in the R1 environment (tested on host Python 3.14.4).
- **`aiohttp`** for the local HTTP + WebSocket server and CPU integration tests (tested with `aiohttp 3.13.3` already installed in the R1 host Python environment).
- **Runtime providers (loaded lazily on Start call):** `v3.live_voice`, `v3.live_motion`, `v3.live_render`, and `v3.live_session` (plus their R1/R2 runtime environments and vetted character/voice assets).
- **Optional for JS unit tests:** Node.js 22+ (`node --test`, tested with Node `v24.14.1`).
- **Browser client:** Modern Chromium with Web Audio `AudioWorklet`, `createImageBitmap`, and WebSockets.

## Wire Protocol

### Binary Tick Frame (Server → Browser)

Every 30 Hz tick (`[pts, pts + 1600)` at 48 kHz) is sent as one little-endian binary WebSocket message (`V3TK`, version `1`, fixed 40-byte header):

| Offset | Size | Type | Field |
| --- | ---: | --- | --- |
| 0 | 4 | `4s` | Magic `b"V3TK"` |
| 4 | 1 | `uint8` | Version (`1`) |
| 5 | 1 | `uint8` | Flags (`bit 0`: `listening`) |
| 6 | 2 | `uint16` | Reserved (`0`) |
| 8 | 4 | `uint32` | `epoch` |
| 12 | 2 | `uint16` | `valid_samples` (`0..1600`) |
| 14 | 2 | `uint16` | `header_len` (`40`) |
| 16 | 8 | `uint64` | `pts` (48 kHz sample start, JS-safe integer) |
| 24 | 8 | `uint64` | `server_seq` (monotonic outbound sequence) |
| 32 | 4 | `uint32` | `pcm_len` (`3200` bytes = 1,600 mono int16 LE samples) |
| 36 | 4 | `uint32` | `jpeg_len` (`1..4194304` bytes) |
| 40 | `pcm_len` | `bytes` | Mono signed 16-bit LE 48 kHz PCM |
| `40 + pcm_len` | `jpeg_len` | `bytes` | Complete JPEG frame |

### JSON Control Messages

- **Client → Server:** `start`, `end`, `speak { text, client_seq }`, `interrupt { client_seq }`, `ack { epoch, pts, ...metrics }`, `client_event { event, ... }`, `ping { client_mono_ms }`.
- **Server → Client:** `ready`, `status`, `started`, `epoch { epoch, reason, client_seq, purged_ticks }`, `telemetry`, `ended`, `error { code, stage, message, recoverable }`, `pong`.

### Playout, Sync, and Interruption Invariants

1. **Bounded transport:** Unacknowledged lead is capped at 6 ticks (default, configurable `1..6`). Pull backpressure pauses `Session.pull()` without dropping speech.
2. **Non-blocking event loop:** `Session.start()`, `speak()`, `interrupt()`, `ack()`, `pull()`, and `close()` execute on dedicated worker threads/executors so the asyncio loop stays responsive.
3. **Audio-master 48 kHz playout:** `worklet_processor.js` primes on 2 ticks (66.7 ms), silences right-padding beyond `valid_samples` on speech ticks, holds `playedSample` stationary on underruns, and aligns decoded JPEG bitmaps to `playedSample` (bounded by reported `outputLatency`).
4. **Actual presentation acks:** `ack(epoch, pts)` is sent only after the AudioWorklet has rendered into `pts` AND the frame has been painted on the `<canvas>` inside `requestAnimationFrame`.
5. **Zero stale frames or audio on interrupt / replacement:** Clicking **Stop**, pressing `Esc`, or submitting a replacement line synchronously raises the client epoch fence, increments the decode generation (aborting and closing in-flight `createImageBitmap` results), clears queued video frames, flushes and mutes the AudioWorklet immediately, and waits for the server's new `epoch` message before resuming. The server synchronously fences outbound frames, purges queued old ticks, rejects stale `ack`s, and guarantees the JSON `epoch` message precedes any binary tick of the new epoch.

## Commands

Run from the repository root:

```sh
# 1. Start the local loopback server (real providers load lazily on Start call)
#    Serialize real GPU runs under v3/.gpu.lock per v3/AGENTS.md:
flock v3/.gpu.lock python3 -m v3.live_browser --host 127.0.0.1 --port 8765

# Optional privacy-safe JSONL trace output:
flock v3/.gpu.lock python3 -m v3.live_browser \
  --host 127.0.0.1 --port 8765 \
  --trace-out v3/artifacts/live_browser/trace.jsonl

# 2. Run independent offline CPU Python tests (including Node.js JS tests)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m pytest v3/tests/live_browser -ra

# 3. Run JS playout + AudioWorklet unit tests directly with Node.js
node --test v3/tests/live_browser/test_js_playout.mjs

# 4. Lint
ruff check v3/live_browser v3/tests/live_browser
```

## Limitations & Measurement Boundaries

- **JPEG local measurement transport only:** This slice transports per-tick JPEG frames over loopback WebSocket; it does not qualify H.264/NVENC or LiveKit WebRTC delivery.
- **Browser scheduling vs physical output:** Client diagnostics report WebAudio render-quantum progress, browser-reported `outputLatency`, and `requestAnimationFrame` paint times. Acoustic speaker audibility, true end-to-end A/V skew, and display photon latency require external optical/acoustic measurement per [docs/v3/TRIALS.md](../../docs/v3/TRIALS.md).
- **No microphone / ASR / LLM:** Typed lines and explicit Stop/replacement only; live microphone capture, turn detection, and dialogue follow in later milestones.
- **Unverified in CPU-only unit tests:** Real Chromium rendering, real `AudioWorkletNode` thread scheduling, real GPU co-load latency/VRAM, and visual/voice perceptual quality require integrated local GPU + browser testing.
