# V3 Live Persistent Renderer (`v3/live_render/`)

Implements the `v3.live_render.Renderer()` contract in [`docs/v3/LIVE_SLICE.md`](../../docs/v3/LIVE_SLICE.md)
for the first live V3 slice.

`Renderer()` adapts the existing persistent R1 LivePortrait Human + `WholeShotCompositor`
pipeline for the vetted fictional adult character `banana01` (`banana01-gemini-v1`), producing
one complete 1280×720 RGB JPEG per 30 Hz tick (`[pts, pts + 1600)` at 48 kHz) with zero
per-frame disk I/O, zero offline prepass, continuous torso/shoulder dynamics across
epoch-local `pts` resets, and independent instrumentation of completed render and JPEG encode
times.

> **Evidence boundary:** R1 LivePortrait is a replaceable timing baseline whose motion
> appearance remains unapproved (`v3/STATUS.md`). JPEG is a local measurement transport for
> the first live slice and does **not** qualify H.264/NVENC transport or browser playout.

## Public Interface

```python
from v3.live_render import Renderer
from v3.portrait.contracts import ControlState

renderer = Renderer()
renderer.start()
try:
    jpeg_bytes: bytes = renderer.render(state=ControlState(), pts=0, epoch=0)
    timing = renderer.last_timing
    summary = renderer.stats()
finally:
    renderer.close()
```

- `start()` — validates manifest, weight/portrait SHA-256 hashes, and calibration revision,
  loads static character assets and weights once, caches canonical LivePortrait features
  `F(s)` and keypoints `M(s)` once (`extract_feature_calls == 1`), initializes the full-shot
  linear-light compositor (CUDA when running on CUDA), and warms static shapes before
  returning. Idempotent while started; raises `RendererLifecycleError` if called after `close()`.
- `render(*, state: ControlState, pts: int, epoch: int) -> bytes` — synchronous keyword-only
  per-tick render call. Returns one complete JPEG (`\xff\xd8 ... \xff\xd9`).
  - Independent continuous `ControlState` inputs with empty `character_revision` or
    `basis_revision` (such as output from `v3.live_motion.Motion.step()`) are bound to the
    loaded character/basis revisions. Non-empty mismatched revisions raise
    `LiveRevisionMismatchError` (also a `RevisionMismatchError`).
  - Unknown control keys, unsupported non-zero controls, non-finite numbers, booleans,
    negative `breath_amplitude`, or invalid `ControlState` types raise
    `UnsupportedControlError`.
  - `epoch` must be a non-negative integer and monotonic (`epoch < current_epoch` raises
    `StaleEpochError`). `pts` must be a non-negative integer multiple of `1600` (48 kHz / 30 Hz).
    Within an epoch, `pts` must strictly increase (`TimelineError` otherwise). When `epoch`
    advances, epoch-local `pts` resets (e.g., back to `0`) are accepted while persistent static
    caches and lagged torso/shoulder dynamics continue smoothly without snapping.
- `close()` — synchronizes active GPU work (when CUDA is active), releases models, caches,
  and compositor buffers, and calls `torch.cuda.empty_cache()`. Idempotent.

## Real Defaults & Asset Resolution

Calling `Renderer()` with no arguments uses the real persistent R1 LivePortrait pipeline
(no silent synthetic fallback and no offline calibration prepass):

| Setting | Default | Environment Variable |
| --- | --- | --- |
| Character manifest | `v3/character/manifest.json` (`banana01-gemini-v1`) | `V3_LIVE_RENDER_MANIFEST` |
| LivePortrait weights | `v3/.local/r1/weights/liveportrait/` (5 pinned SHA-256 `.pth` files) | pinned in manifest |
| Character pack | `v3/.local/r1/banana01/` (`master-720.png`, `plate-720.png`, `alpha.png`, SHA-256 verified) | pinned in manifest |
| Calibration pack | First existing of `character_pack.assets.calibration_pack.path` (`v3/.local/r1/banana01/calibration.json`) then `v3/artifacts/r1/rotation_final/calibration.json`; strict revision + SHA-256 digest verification | `V3_LIVE_RENDER_CALIBRATION` |
| Device | `cuda` (resolves once at `start()` from `torch.cuda.current_device()` to concrete `cuda:<index>`; explicit `cuda:<index>` and `cpu` are preserved; fails explicitly if CUDA is unavailable or an index is out of range) | `V3_LIVE_RENDER_DEVICE` |
| FP16 autocast | `True` (on CUDA) | `V3_LIVE_RENDER_FP16` |
| `torch.compile(mode="reduce-overhead")` | `True` (on CUDA, inductor cache under `v3/.local/r1/inductor_cache`) | `V3_LIVE_RENDER_COMPILE` |
| AI disclosure badge | `True` (stamps `manifest["disclosure"]["label"]`) | `V3_LIVE_RENDER_STAMP_DISCLOSURE` |
| Warmup frames | `4` neutral frames before `start()` returns | `V3_LIVE_RENDER_WARMUP_FRAMES` |
| Rotating GPU surfaces | `3` (V3 §3.1 minimum) | `LivePortraitConfig(surface_ring_size=...)` |
| JPEG quality | `85` (`OpenCVJpegEncoder`, in-memory `cv2.imencode`) | `V3_LIVE_RENDER_JPEG_QUALITY` |

If `V3_LIVE_RENDER_CALIBRATION` or `calibration_path=` is set explicitly, only that exact file
is loaded (no fallback). If a candidate calibration file exists on disk but fails revision,
digest, `evidence_class`, or pose-bound checks, startup fails explicitly with
`AssetValidationError` or `LiveRevisionMismatchError`.

If no verified calibration pack exists, generate it offline before live runs:

```sh
flock v3/.gpu.lock python3 -m v3.portrait.calibrate \
  --manifest v3/character/manifest.json \
  --out v3/.local/r1/banana01/calibration.json
```

### PyTorch 2.10+ Unindexed `cuda` Startup & Explicit-Device Workaround

In PyTorch `2.10.0+cu128` (observed on the local RTX 4070 Ti SUPER), calling
`torch.cuda.set_device(torch.device("cuda"))` without a device index raises:

```text
ValueError: Expected a torch.device with a specified index or an integer, but got:cuda
```

`LivePortraitBackend.start()` resolves unindexed `"cuda"` once at startup via
`resolve_torch_device()` using `torch.cuda.current_device()` (validated against
`torch.cuda.device_count()`) and reuses that concrete indexed `torch.device("cuda:<index>")`
across startup, scheduler/worker-thread `render()` calls, startup-failure cleanup, and `close()`.

**Workaround / explicit GPU pinning:** On unpatched revisions (such as `df6e2e6`) or whenever
you want to pin a specific visible GPU without querying `torch.cuda.current_device()`, set an
explicit indexed device via environment variable or constructor argument:

```sh
V3_LIVE_RENDER_DEVICE=cuda:0 ...
```

or pass `Renderer(device="cuda:0")` / `LivePortraitConfig(device="cuda:0")` (or `device="cpu"`
to run strictly on CPU without touching CUDA). Real GPU verification of bare `cuda` startup on
the local RTX 4070 Ti SUPER remains a separate check serialized under `flock v3/.gpu.lock`.

## Runtime Environment

Run in the R1 Python environment (repo root on `PYTHONPATH`, Python 3.11+, system `python3`
with CUDA-enabled PyTorch, `numpy`, and `opencv-python-headless` / `cv2`). Importing
`v3.live_render` and running injected CPU contract doubles does **not** import `torch` or CUDA.

Serialize all real GPU runs on the local 16 GB RTX 4070 Ti SUPER with `flock v3/.gpu.lock`.

## GPU and Thread Lifecycle

- **Single persistent GPU owner:** `LivePortraitBackend` loads weights, caches `F(s)`/`M(s)`
  and `warping_source_cache`, allocates the 3-surface rotating GPU ring, and uploads the
  linear-light 720p room plate, source portrait, and matte to CUDA once in `start()`.
  `render_frame()` performs zero model loads, zero feature re-extractions, and zero disk I/O.
- **Lock serialization:** `Renderer` serializes `start()`, `render()`, and `close()` with an
  internal `threading.RLock`. `close()` waits for any in-flight `render()` to complete before
  freeing GPU tensors.
- **CUDA-graph thread affinity:** `LivePortraitBackend` resolves any unindexed `"cuda"`
  request once in `start()` into a concrete indexed `cuda:<index>` device, and reuses that
  same concrete device in `torch.cuda.set_device(...)` across startup, scheduler/worker-thread
  `render_frame()` calls, startup-failure cleanup, and `close()`. Sequential calls from a
  worker thread different from the `start()` thread therefore execute on the same CUDA device.
  However, PyTorch `torch.compile(mode="reduce-overhead")` maintains per-thread CUDA-graph
  trees. To avoid a one-time recapture stall and extra graph VRAM, keep `start()`, `render()`,
  and `close()` on one dedicated render thread (or disable compilation via
  `compile_models=False` / `V3_LIVE_RENDER_COMPILE=0`). Pass `strict_thread_affinity=True` to
  enforce single-thread rendering at runtime.
- **Completed timing boundaries:** `LivePortraitRenderer` synchronizes its rotating CUDA
  surface event before reporting `render_model_ns`; `WholeShotCompositor` finishes its
  synchronous GPU→CPU 720p uint8 readback before reporting `compose_ns`; and `Renderer`
  measures `render_ns` (backend render + compose) and `encode_ns` (complete JPEG bytes)
  independently via `time.perf_counter_ns()`.

## Telemetry & Privacy

- `renderer.last_timing` and `renderer.recent_timings()` expose per-frame `FrameTiming`
  records in a bounded in-memory ring buffer (`history_limit=18000`, 10 minutes at 30 fps).
- `renderer.stats()` returns JSON-serializable distributions (`min`, `p50`, `p95`, `p99`,
  `max`, `mean`) for `render_model_ms`, `compose_ms`, `render_ms`, `encode_ms`, `total_ms`,
  `frame_interval_ms`, and `jpeg_bytes`, plus missed-budget counts against `25.0 ms` and
  `33.333 ms`, distinct vs identical adjacent frame counts (via SHA-256 prefix), thread stats,
  and GPU memory stats.
- `renderer.trace_events(run=..., session=...)` exports canonical V3 schema event dicts
  compatible with `v3.eval.schema.validate_trace_events()`.
- No raw image bytes, text, or voice data are stored in timings, stats, logs, or trace events.

## Replaceability

Both rendering and encoding are injected via typed protocols in `v3/live_render/contracts.py`:

- `RenderBackend` (`start() -> BackendMetadata`, `render_frame(*, state, pts, epoch) -> BackendFrame`,
  `close()`, `memory_stats_mib()`) — swap in FLEX-1, UIKA, another neural renderer, or a CPU
  test double via `Renderer(backend=...)` without changing `v3.live_session` or `v3.live_browser`.
- `FrameEncoder` (`encode(rgb_frame) -> bytes`) — swap `OpenCVJpegEncoder` (default),
  `PillowJpegEncoder`, or a test double via `Renderer(encoder=...)`.

## Offline CPU Verification

Run focused CPU contract and preflight tests plus lint from the repository root (zero GPU,
zero downloads, zero real media generation):

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m pytest -ra v3/tests/live_render
ruff check v3/live_render v3/tests/live_render
```
