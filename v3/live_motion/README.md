# `v3.live_motion` — Causal Incremental PCM-to-ControlState Driver

Pure-CPU, zero-lookahead incremental motion driver implementing the binding interface in [docs/v3/LIVE_SLICE.md](../../docs/v3/LIVE_SLICE.md) for the V3 live slice.

## Public interface

```python
from v3.live_motion import Motion

motion = Motion()
state = motion.step(pts=0, pcm=b"\x00" * 3200, listening=True)
snap = motion.snapshot()
motion.interrupt()
motion.restore(snap)
```

- `Motion()` requires no arguments and owns all state per instance (zero global mutable state, deterministic instance-local RNG).
- `step(*, pts: int, pcm: bytes, listening: bool) -> v3.portrait.contracts.ControlState` consumes exactly **1,600** mono signed 16-bit little-endian 48,000 Hz PCM samples (`3,200` bytes) per 30 Hz tick with **0 samples (0 ms) of future context**.
- `pts` starts at `0` per epoch and advances by `1600` per tick. Epoch-local resets back to `pts=0` preserve continuous physical state (head pose/velocity, ongoing blink phase, persistent binocular fixation, posture drift, and continuous breathing phase) while isolating the new epoch's audio analysis buffer.
- `listening=True` strictly gates out speech articulation (even if non-zero bytes are passed) so incoming or ambient audio never drives outgoing lip motion.
- `interrupt()` immediately clears the audio ring buffer, phonetic carryover, occlusion trackers, and speech prosody targets while preserving physical articulator inertia, ongoing blinks, persistent binocular gaze, head pose/velocity, posture drift, and breathing.
- `snapshot()` returns a deeply immutable `MotionSnapshot`; `restore(state)` rewinds every subsystem (including RNG state and kinematic governor state) to that exact tick without aliasing.

## Architecture

1. **Causal 120 Hz sub-frame acoustics (`acoustic.py`)**: maintains a 240 ms causal rolling PCM buffer and extracts four 25 ms Hann-windowed sub-frames per 33.33 ms tick (hop = 400 samples = 8.33 ms, strictly `<=` current tick end). Computes adaptive noise floor/level, band-limited FFT autocorrelation voicing and F0 semitones, F1/F2 spectral centroids, spectral tilt, high-band Wiener flatness, ZCR, and 24-band log-mel flux to separate open vowels (`/ɑ/`), front spread vowels (`/i/`), back rounded vowels (`/u, oʊ/`), sibilants (`/s, z/`), broadband fricatives (`/f, v/`), voiced nasal murmurs (`/m/`), and brief intra-speech stop occlusions (`/p, b/`).
2. **Physical oral articulation with coarticulation (`articulation.py`)**: integrates critically damped 2nd-order physical articulators (`jaw`, `seal`, `spread`, `round`, `labiodental`) at 120 Hz with asymmetric attack/release inertia, rounding/spread carryover across brief consonants, and smooth non-snapping settling on `interrupt()`.
3. **Prosody, non-periodic posture, and breathing (`behavior.py`)**: refractory-gated phrase-level emphasis (at most one focus per ~0.85–1.55 s phrase, never syllable bobbing) driving coupled `brow_raise`, `brow_furrow`, `cheek`, and subtle head beats; irregular-dwell stochastic posture waypoints + Ornstein-Uhlenbeck micro-sway + delayed eye-led head follow + monotonic OU-modulated breathing (no fixed-frequency sinusoidal idle loops).
4. **Persistent binocular gaze & natural blinks (`ocular.py`)**: maintains a persistent 3D camera-space binocular fixation point transformed into head-local left/right eye rays, version, and vergence (automatic VOR counter-tracking across head turns), C2 minimum-jerk saccades, occlusion persistence through blinks, and asymmetric physiological blinks (~200–265 ms total, irregular inter-blink intervals).
5. **Kinematic & priority governor (`governor.py`)**: enforces `PoseBounds` (`±12°` yaw, `±7°` pitch, `±5°` roll), braking `KinematicLimits`, calibrated per-control bounds, and `v3.portrait.contracts.enforce_control_priorities` (lip closure outranks jaw/cheek/spread; rounding opposes spread; blink outranks gaze; radial gaze norm `<= 0.85`).

## Explicit heuristic limitations

This baseline is intentionally labeled as a **causal acoustic/spectral heuristic driver** (`DRIVER_CAPABILITIES`, also accessible via `Motion.capabilities()`):

- **Zero future lookahead (0 ms)**: true anticipatory pre-closure before utterance-initial bilabials (`/p, b, m/`) or pre-rounding before unheard future vowels is physically impossible without lookahead or text.
- **Acoustically confusable places of articulation**: short-window causal spectral cues separate broad classes (open vs spread vs rounded vowels, sibilant vs broadband fricatives, voiced nasal murmurs, intra-speech occlusions), but cannot reliably distinguish `/m/` vs `/n/` vs `/ŋ/`, `/p, b/` vs `/t, d, k, g/`, or `/f, v/` vs `/θ, ð, h/` without a trained streaming viseme model or R3 retrieval index.
- **No semantic dialogue or caller perception**: phrase accents come from acoustic prominence/pitch only; gaze breaks, blinks, posture, and breathing are autonomous physical models without camera gaze tracking or live caller-audio responsiveness.
- **No visual or R3 gate claim**: CPU unit tests verify determinism, causality, bounds, snapshot/restore, and physical continuity only. Perceptual sync, closure F1 `>= 0.90`, and visual naturalness remain open gates requiring real rendered evaluation per [docs/v3/TRIALS.md](../../docs/v3/TRIALS.md).
- **No donor playback or offline alignment**: zero reference video motion, zero prerecorded clips, and zero future-frame smoothing.

## Focused CPU validation

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest v3/tests/live_motion -ra
ruff check v3/live_motion v3/tests/live_motion
```
