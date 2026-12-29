# `v3.live_voice` — Persistent Separate-R2 Incremental Speech Provider

Implements the `v3.live_voice.Voice` interface from [docs/v3/LIVE_SLICE.md](../../docs/v3/LIVE_SLICE.md) for the first live V3 slice.

`Voice()` runs in the R1 parent process (pure standard-library imports; CPU-safe) and hosts the pinned `v3.speech.dots` double-streaming backend (`dots-studio/dots.tts-mf-2steps-stts`) inside a **persistent separate R2 Python interpreter** (`v3/.local/r2/.venv/bin/python`). It streams contiguous mono signed 16-bit little-endian 48,000 Hz PCM bytes incrementally across bounded, zero-pickle local IPC pipes without buffering the full utterance.

## Public Interface

```python
from v3.live_voice import Voice

voice = Voice()            # defaults to real dots backend in R2 + technical synthetic prompt
voice.start()              # verifies assets/policy, launches R2 worker, loads & warms dots
try:
    for pcm_chunk in voice.stream(text="That sounds good.", epoch=1):
        ...                # contiguous mono s16le 48000 Hz PCM bytes (incremental until EOF)
finally:
    voice.close()          # stops active work and terminates worker/pipes cleanly
```

- `start()`: Validates interpreter/asset policy, spawns the persistent R2 worker (`python -u -m v3.live_voice.worker`), verifies pinned model SHA-256 digests + `latent_stats.pt` pickle safety (`weights_only=True`) + pinned `dots_tts` source tree digest inside `DotsNativeBackend`, runs a cold warmup utterance (`COLD_WARM_TEXT`), and waits for `EVT_READY`. Fails explicitly (`VoiceStartupError` / `VoiceAssetPolicyError` / `VoiceTimeoutError`) on missing dependencies or verification errors.
- `stream(*, text: str, epoch: int) -> Iterator[bytes]`: Streams contiguous mono signed 16-bit little-endian 48,000 Hz PCM bytes incrementally as patches decode, flushing the vocoder lookahead and resampler tail once on normal EOF. Enforces one active utterance at a time (`VoiceBusyError` on concurrent uncancelled stream) and monotonically fences stale/already-cancelled epochs.
- `cancel(*, epoch: int) -> None`: Safe to call from another thread. Immediately purges unread parent queue chunks and unblocks `stream()`, forwards `CMD_CANCEL` to the worker to abort `DotsIncrementalUtterance` without draining `finish_text()` (resetting KV caches and static workspaces via `DotsNativeBackend.abort_session()`), drops any in-flight stale PCM frames, and ignores stale cancels targeting epochs older than the active utterance.
- `close()`: Idempotent and thread-safe. Unblocks active iteration, sends `CMD_SHUTDOWN`, closes control pipe, waits up to `close_timeout_s` (escalating to `terminate()` / `kill()` if hung), and joins helper threads without leaking FDs or zombies.

## Dependencies & Local Provisioning

### R1 parent interpreter (caller)
- Python 3.11+ standard library only on `import v3.live_voice` (zero `torch`, `scipy`, `numpy`, or GPU imports in the R1 parent process).

### R2 worker interpreter (default `v3/.local/r2/.venv/bin/python`)
Follows [v3/speech/README.md](../speech/README.md) and [docs/v3/COLOAD.md](../../docs/v3/COLOAD.md):
- Local virtualenv under ignored `v3/.local/r2/.venv` (`--system-site-packages` with PyTorch CUDA, `transformers`, `numpy`, `scipy`, `loguru`, `langcodes[data]`, `lingua-language-detector`, `WeTextProcessing`, `nvidia-ml-py`, `torchdiffeq --no-deps`).
- Pinned upstream runtime source at commit `4cf7d6b13f42066f97784e7d7cf2a9ed5f956997` under ignored `v3/.local/r2/src/dots.tts-4cf7d6b13f42066f97784e7d7cf2a9ed5f956997/src` (verified by tree SHA-256 before import).
- Pinned model weights `dots-studio/dots.tts-mf-2steps-stts` at revision `9e7be6817ceda3fd6474af4d089ca6227918ccec` under ignored `v3/.local/r2/models/dots.tts-mf-2steps-stts` (verified by per-file SHA-256, safetensors headers, static pickle opcode allowlist, and enforced `weights_only=True`).
- Technical synthetic voice prompt `v3/.local/r2/probe_ref/dots_uncond_synthetic_ref.wav` (SHA-256 `68d6ccc02fbeffd62b461819e1ca4a815832f84712919ffd10da40c9a1c1b8ad`) with exact `COLD_WARM_TEXT` transcript.
- Always launches the worker with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` (zero network downloads).

## Voice & Asset Policy

- **No user voice is loaded by default.** `Voice()` defaults strictly to `technical_synthetic_prompt_config()` (`dots_uncond_synthetic_ref.wav`, `provenance="synthetic_technical_probe_not_approved_character_voice"`), matching `v3/bench/coload.py`. It never scans `v3/artifacts/reference_take/`, `v3/.local/voice12/`, or legacy caches.
- **Explicit authorized voice override:** Supply `voice_prompt=VoicePromptConfig.authorized_custom(audio_path=..., transcript=..., provenance=..., expected_sha256=...)`. Unauthorized configs (`authorized=False`), missing transcripts, missing provenance, or SHA-256 mismatches fail closed with `VoiceAssetPolicyError`.
- **Privacy in logs and traces:** Prompt transcripts and utterance text are sent over the private IPC control pipe (never on process `argv`), and optional JSONL traces (`trace_path=...`) record only `session`, `turn`, `epoch`, monotonic timestamps, sample ranges, and counts — never raw voice audio or text.

## Local IPC & Backpressure Design

- **Isolated dedicated pipes:** Parent creates two `os.pipe()` pairs (`ctrl_fd` parent→worker, `data_fd` worker→parent) passed via `pass_fds`. Worker `stdout`/`stderr` are drained continuously into a bounded ring buffer (64 lines × 256 chars) so third-party logs or tokenizer warnings can neither corrupt IPC framing nor deadlock the worker.
- **Zero-pickle binary framing (`v3.live_voice.protocol`):** Fixed 12-byte header (`b"V3LV"`, version `1`, `msg_type`, `payload_len`) with strict maximum frame limits (`64 KiB` control JSON, `256 KiB` binary PCM payload). Each `EVT_PCM` frame carries `(epoch, first_sample, end_sample, flags)` and raw `<i2` PCM bytes; the parent validates exact contiguity (`first_sample == expected_next_sample`) and byte alignment.
- **Credit-based backpressure:** Parent grants an initial window of `max_buffered_samples` (default `30,720` samples = 640 ms at 48 kHz, matching `V3_ONE_AVATAR_PLAN.md` §3.1) and replenishes credits as the caller consumes chunks. The worker checks available credits before each token step and PCM slice, throttling synthesis rather than buffering the whole utterance. A dedicated background control reader thread inside the worker handles `CMD_CANCEL` and `CMD_SHUTDOWN` immediately even while the main synthesis thread is blocked on credits, keeping all PyTorch/CUDA work on a single thread.

## Launch & Verification Commands

Run all commands from the repository root:

```sh
# 1. Offline CPU tests (stub worker + DotsFixtureBackend worker; zero GPU, zero downloads)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m pytest -v v3/tests/live_voice

# 2. Lint check
ruff check v3/live_voice v3/tests/live_voice

# 3. Real GPU smoke run (parent/integrator only; serialize with flock v3/.gpu.lock)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 flock v3/.gpu.lock python3 -c '
from v3.live_voice import Voice
with Voice() as v:
    v.start()
    pcm = b"".join(v.stream(text="That sounds good. Let us meet on Thursday.", epoch=1))
    print("pid:", v.worker_pid, "samples:", len(pcm) // 2, "stats:", v.stats)
'
```

## Explicit Limitations & Open Gates

- **Not an approved character voice:** The default voice prompt is a synthetic technical probe (`synthetic_technical_probe_not_approved_character_voice`). Human voice selection, blind audition, and Opus parity remain open gates in [v3/STATUS.md](../STATUS.md) and [docs/v3/TRIALS.md](../../docs/v3/TRIALS.md).
- **Separate CUDA process overhead:** Running R2 dots in a separate Python interpreter from the R1 renderer incurs separate CUDA context memory and cross-process GPU scheduling contention, as characterized in [docs/v3/COLOAD.md](../../docs/v3/COLOAD.md) (isolated BF16 eager warm 160 ms useful PCM ~317 ms; co-loaded ~509 ms, missing the 250 ms target; RTF 0.840 under co-load). Per-turn paired prompt prefill is not yet KV-cached across utterances.
- **Bounded stop granularity:** While `cancel()` unblocks the parent immediately and never drains `finish_text()`, an in-flight native `push_text_token()` GPU step on the worker finishes its single step (~50–140 ms depending on GPU co-load) before `abort_session()` resets workspaces and the worker accepts the next utterance.
- **Single-string utterance boundary:** The `LIVE_SLICE.md` contract passes `text: str` per `stream()` call (tokenized with the target dots tokenizer and pushed token-by-token incrementally). Streaming partial LLM UTF-8 text deltas into an open utterance is deferred to R5.
- **Scope boundary:** No audio playout, WebSocket/LiveKit transport, microphone capture, motion driving, or GPU benchmark claim is made by CPU tests alone. Real GPU and co-loaded browser measurements belong to the parent integration run under `v3/.gpu.lock`.
