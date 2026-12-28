# V3 R1 Voiced Diagnostic Pilot & R3 Timing Foundation

**Status:** Local diagnostic ready for human visual review. **Motion approval and R2 voice selection remain OPEN.**
**Scope:** Narrow, reversible R1 voiced diagnostic built on the approved still (`banana01-gemini-v1`), current LivePortrait renderer, whole-head `WholeShotCompositor` with fixed yaw sign, calibrated basis (`basis-5931515d668a6010`), and exact 48 kHz integer sample clock. Also establishes the reusable CPU acoustic, phonetic-alignment, and coarticulation foundation under `v3/motion/` for R3.

---

## Explicit Honesty & Provenance Labels

| Property | Value |
| --- | --- |
| Alignment mode | **`offline_waveform_verified_hand_alignment`** (NOT streaming / NOT live causal retrieval) |
| Uses future audio / phonetic context | **`true`** — full-utterance offline boundaries plus explicit anticipatory coarticulation up to **`70.0 ms`** (bilabial closure `70 ms`, lip rounding `70 ms`, labiodental `60 ms`) |
| Voice provenance | **`synthetic_dots_r2_technical_probe_not_approved_character_voice`** (adult male synthetic dots voice from `v3/artifacts/r2/review_pair/audition/articulation_s14.wav`) |
| Voice selection gate (R2) | **OPEN** — voice/portrait timbre mismatch is expected in this technical diagnostic |
| Human motion approval gate (R1) | **OPEN** — requires human review of the rendered clip at call size and sound-off |
| Streaming claimed | **`false`** |
| Final R3 closure F1 claimed | **`false`** |
| Missing labels | Independent human visual closure annotations (`>=100` bilabials + `>=100` controls on held-out lines per [TRIALS.md](TRIALS.md)), approved character voice prompt/transcript, live causal PCM retrieval driver, and external camera/mic browser playback calibration |

### Known Limitations

1. **Offline alignment only:** Boundaries are waveform- and spectrogram-verified offline for one known utterance; this cannot measure live causal latency or unseen-speech generalization.
2. **Synthetic technical probe voice:** Audio is the existing R2 dots technical probe clip (`articulation_s14.wav`, adult male timbre), not an auditioned voice matched to the approved female portrait.
3. **Upstream dots EOS tail truncation preserved untouched:** In `articulation_s14.wav`, the upstream dots vocoder ends the final `/u:/` of `"two"` abruptly at `3.288 s` source time (`4.488 s` master clip time) followed by `232 ms` of digital silence. Source PCM is copied bit-identically without editing.
4. **No browser/LiveKit playout measurement:** Offline encode/mux verification checks container timestamps and decoded PCM alignment (`0` sample lag), not loudspeaker/display presentation skew.
5. **No training or teacher:** Uses only the existing calibrated LivePortrait basis from `v3/artifacts/r1/rotation_final/calibration.json` with zero model downloads or person-specific training.

---

## Source Assets & Revisions

- **Character manifest:** `v3/character/manifest.json` (`v3_original_adult_01`, `banana01-gemini-v1`, still-only human approval)
- **Calibration pack:** `v3/artifacts/r1/rotation_final/calibration.json` (`basis-5931515d668a6010`, verified against `banana01-gemini-v1`)
- **LivePortrait weights revision:** `KwaiVGI/LivePortrait@82a4fa6735ca58432b6ce39301b4b9ee066dea47`
- **Source speech WAV:** `v3/artifacts/r2/review_pair/audition/articulation_s14.wav`
  - **SHA-256:** `93af71cdbf6354f4af5f0ff55a34737678e7adb4c066c04b80cc695cb6645fff`
  - **Format:** `48,000 Hz`, mono, 16-bit PCM, `168,960` samples (`3.520000 s`)
  - **Verified exact transcript:** `"Bob packed my blue mug. Five very fine violets. We owe you two."`
    Verified against `v3/speech/probe.py::ARTICULATION_TEXT`, `v3/artifacts/r2/review_pair/audition/blind/audition_manifest.json` (`clip_001`), direct audio listening, 2.5 ms STFT spectrogram, and 20 ms LPC F1/F2 formant tracks.

---

## Owned Code Layout (`v3/motion/` & `v3/tests/motion/`)

- `v3/motion/acoustic.py` — Exact 48 kHz mono WAV I/O, untouched speech embedding onto the `lcm(1600, 1024) = 25,600`-sample mux grid (so 30 fps video frames and 1,024-sample AAC payload frames terminate on an exact shared boundary), and 25 ms / 10 ms-hop acoustic feature extraction (RMS dB, band ratios, ZCR, voicing score, smooth vocalic prominence, 24-band normalized log-mel features ready for R3).
- `v3/motion/alignment.py` — Contiguous half-open 48 kHz integer `[start_sample, end_sample)` phonetic alignment schema, JSON serialization, master-timeline shifting, waveform consistency verifier (`verify_against_waveform`), and the verified 41-segment offline alignment for `articulation_s14.wav`.
- `v3/motion/articulator.py` — Continuous 100 Hz dominance-based coarticulation model sampled onto exact 30 fps frame midpoints through `ControlGovernor` (`max_control_vel_per_s = 12.0` -> `0.40/frame`):
  - Anticipatory bilabial closures (`70 ms` lead) so every `/b p m/` achieves full lip seal (`seal >= 0.96`, `jaw == 0.0`) on its acoustic occlusion without slew-rate lag.
  - Restrained natural lip rounding (`round` `0.52–0.58`, `70 ms` anticipation), attenuated during active bilabial seals and briefly unrounded on spread `/i/` (`"We"`) and `/j/` (`"you"`).
  - Phonetic vowel-height jaw coarticulation (with diphthong trajectories for `/aI/` and `/oU/` and only `±12%` vocalic stress modulation — zero flapping on `/s/` or silence).
  - Restrained continuous listening lead-in (`0.00–1.20 s`), post-speech settle & recovery (`4.49–6.40 s`), natural clause-boundary blinks, subtle gaze counter-tracking, continuous slow breathing, and a gentle continuous yaw sweep (`-5.5° -> +7.0° -> -2.5° -> -0.4°`, peak speed `16.46 deg/s`) across speech to verify the yaw/lip-drift fix.
- `v3/motion/pilot.py` — End-to-end CLI runner that loads manifest/calibration/WAV, verifies waveform alignment, renders via `LivePortraitRenderer` + `WholeShotCompositor` (`stamp_disclosure=True`), encodes low-delay BT.709 H.264 + AAC 48 kHz MP4, verifies decoded A/V start/duration/sample count/cross-correlation lag via `ffprobe` + `ffmpeg`, generates diagnostic contact sheets and raw-vs-H.264 panels, writes `trace.jsonl`, and exports validated R0 `events.jsonl`.
- `v3/tests/motion/` — Offline CPU unit and integration tests covering 48 kHz clock padding, acoustic extraction, alignment validation/rejection, anticipatory coarticulation, no-flapping invariants, and an end-to-end CPU fixture encode + exact mux verification.

---

## Reproducible Run Instructions

Run all commands from the repository root. Serialize GPU work with `flock v3/.gpu.lock`.

### 1. Offline CPU tests & lint (no GPU, no network, no weights)

```sh
ruff check v3 --exclude .local
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m pytest v3/tests/motion -ra
```

### 2. Full V3 test suite check

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m pytest v3/tests -ra
```

### 3. Real GPU voiced pilot on the approved portrait (bounded 192 frames / 6.400 s)

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 flock v3/.gpu.lock \
  python3 -m v3.motion.pilot \
  --manifest v3/character/manifest.json \
  --calibration v3/artifacts/r1/rotation_final/calibration.json \
  --wav v3/artifacts/r2/review_pair/audition/articulation_s14.wav \
  --out-dir v3/artifacts/voiced_pilot

python3 -m v3.eval.replay validate v3/artifacts/voiced_pilot/events.jsonl
```

### 4. Offline CPU analytic fixture smoke run (non-qualifying, labeled `synthetic_fixture_analytic`)

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m v3.motion.pilot \
  --allow-synthetic-fixture --analytic-only --device cpu --no-nvenc --no-compile \
  --wav v3/artifacts/r2/review_pair/audition/articulation_s14.wav \
  --out-dir v3/artifacts/voiced_pilot_cpu_fixture
```

---

## Measured Evidence (`v3/artifacts/voiced_pilot/`)

All measurements below come from the actual bounded GPU run on the local RTX 4070 Ti SUPER (`report.json`, `run_id: r1-voiced-pilot-1798468588`):

- **Master 48 kHz timeline:** `307,200` samples (`6.400000 s`), `192` frames @ `30 fps` (`1,600` samples/frame). Untouched speech embedded at exact sample interval `[57,600, 226,560)` (`1.2000–4.7200 s`; active speech `1.2000–4.4880 s`).
- **Waveform verification:** **`41 / 41`** phonetic segments acoustically consistent; `sha256_matched = true`; `sample_count_matched = true`.
- **Post-mux A/V verification (`voiced_pilot_720p30.mp4`):**
  - Video: `h264` (`h264_nvenc`, low-delay, `-bf 0`, BT.709), `1280×720`, `30/1 fps`, `nb_frames = 192`, OpenCV decoded `192` frames, `start_time = 0.000000 s`, `duration = 6.400000 s`.
  - Audio: `aac` (`192 kbps`), `48,000 Hz`, mono, `start_time = 0.000000 s`, `duration = 6.400000 s`, decoded PCM = **`307,200` samples (`diff = 0`)**, cross-correlation lag vs lossless `voiced_pilot_audio_48k.wav` = **`0` samples (`0.000 ms`, Pearson `r = 0.99998`)**.
  - `av_start_delta_ms = 0.0`, `av_duration_delta_ms = 0.0`.
- **Canonical R0 event validation:** `python3 -m v3.eval.replay validate v3/artifacts/voiced_pilot/events.jsonl` -> `ok: true`, `192` measured `video.frame` events, `0` issues.
- **Offline GPU throughput & memory (single-session isolated render, NOT co-loaded live playback):**
  - Fixed source feature extraction: `1` call (`282.29 ms`).
  - `render_512`: p50 `25.71 ms`, p95 `26.28 ms`, p99 `27.08 ms`.
  - `compose_720p` (CUDA): p50 `1.58 ms`, p95 `1.89 ms`, p99 `2.07 ms`.
  - `render + compose + pipe`: p50 `28.76 ms`, p95 `29.32 ms`, p99 `31.90 ms`; offline throughput `31.72 fps` (`6.053 s` wall for `6.400 s` video; `5` producer gaps `> 33.33 ms`).
  - PyTorch CUDA peak allocated `800.76 MiB` (`1,090 MiB` reserved); `nvidia-smi` device used `1,214 -> 2,592 MiB`.
  - Pose bound violations: `0` (`yaw ∈ [-5.5°, +7.0°]`, `pitch ∈ [-1.8°, +0.8°]`, `roll ∈ [-0.9°, +1.5°]`).
- **H.264 compression fidelity on 4 target frames:** Full 720p PSNR `42.25–42.39 dB` (SSIM `0.9876–0.9882`); zoomed mouth crop PSNR `40.16–40.85 dB` (SSIM `0.9743–0.9796`).

---

## Visual Review Artifacts & Timestamps

Play `v3/artifacts/voiced_pilot/voiced_pilot_720p30.mp4` at normal call size with sound ON and also review `voiced_pilot_720p30_silent.mp4` with sound OFF. Inspect `target_frames_sheet.png`, `target_mouth_crops_sheet.png`, `alignment_curves.png`, and the `compare_raw_vs_h264_*.png` panels in `v3/artifacts/voiced_pilot/`.

| Timestamp (master) | Frame | 48 kHz first sample | Spoken cue / phase | Yaw | Key commanded controls | What to verify visually |
| --- | ---: | ---: | --- | ---: | --- | --- |
| `0.35 s` | `f010` | `16,000` | `<lead_in>` quiet listening | `+0.75°` | `seal=0.18, jaw=0.00, gaze_x=-0.20` | Calm presence, subtle gaze shift, zero lip quiver, visible AI badge |
| `0.54 s` | `f016` | `25,600` | Lead-in blink | `+0.82°` | `blink≈0.98` | Clean eyelid closure without smearing |
| `1.25 s` | `f037` | `59,200` | `"Bob"` `/B/` anticipatory bilabial | `-5.48°` | `seal=0.97, jaw=0.00` | Anticipatory lip contact at negative yaw; lips anchored to face |
| `1.35 s` | `f040` | `64,000` | `"Bob"` `/AA/` open vowel | `-5.31°` | `jaw=0.65, seal=0.03` | Natural open vowel + single clean upper teeth row at negative yaw |
| `1.48 s` | `f044` | `70,400` | `"Bob packed"` `/B P/` closure | `-4.83°` | `seal=0.97, jaw=0.00` | Clean geminate bilabial seal between words |
| `1.75 s` | `f052` | `83,200` | `"my"` `/M/` bilabial nasal | `-3.11°` | `seal=0.97, jaw=0.00` | Distinct lip closure during rapid speech |
| `1.85 s` | `f055` | `88,000` | `"blue"` `/B/` before round | `-2.27°` | `seal=0.97, round=0.00` | Clean bilabial seal without premature kiss-pucker |
| `1.98 s` | `f059` | `94,400` | `"blue"` `/UW/` rounded vowel | `-1.03°` | `round=0.52, jaw=0.18` | Restrained natural lip rounding releasing cleanly into `"mug"` |
| `2.08 s` | `f062` | `99,200` | `"mug"` `/M/` bilabial nasal | `-0.04°` | `seal=0.97, jaw=0.00` | Sixth bilabial closure near center yaw |
| `2.48 s` | `f074` | `118,400` | `"Five"` `/F/` labiodental | `+3.94°` | `labiodental=0.74, jaw=0.00` | Upper teeth gently meeting lower lip at positive yaw |
| `3.12 s` | `f093` | `148,800` | `"fine"` `/AY/` peak positive yaw | `+7.00°` | `jaw=0.51, spread=0.23` | **Primary yaw/lip-drift check:** no cheek seam or doubled mouth corner |
| `3.60–3.83 s` | `f108–114` | `172,800` | `"violets."` `/S/` sibilant | `+4.2° -> +2.0°` | `jaw≈0.12, spread≈0.22` | Narrow sibilant aperture — confirms no raw-amplitude jaw flapping |
| `3.88 s` | `f116` | `185,600` | `<pause_2>` rest + clause blink | `+1.42°` | `seal=0.13, jaw=0.00, blink=0.96` | Smooth inter-sentence rest transition and natural pause blink |
| `4.00 s` | `f120` | `192,000` | `"We"` `/W/ -> /IY/` contrast | `+0.3°` | `round` drops into spread `/i/` | Visible unrounding between `"We"` and `"owe"` |
| `4.15 s` | `f124` | `198,400` | `"owe"` `/OW/` yaw return | `-1.15°` | `round=0.56, jaw=0.41` | Open-rounded diphthong during smooth yaw return across center |
| `4.32 s` | `f129` | `206,400` | `"you"` `/UW/` rounded vowel | `-2.14°` | `round=0.54, jaw=0.21` | Restrained rounding continuing into `"two"` before smooth release |
| `5.34 s` | `f160` | `256,000` | Post-speech blink | `-0.71°` | `seal=0.18, jaw=0.00, blink≈0.98` | Relaxed closed lips during post-utterance listening |
| `5.75 s` | `f172` | `275,200` | `<tail_rest>` settled listening | `-0.37°` | `seal=0.18, jaw=0.00, gaze_x=+0.17` | Calm resting presence, zero drift, natural return to camera contact |
