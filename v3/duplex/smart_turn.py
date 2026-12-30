"""Smart Turn v3.2 INT8 ONNX CPU runner with exact Whisper Tiny 80-mel log-spectrogram frontend."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .contracts import (
    DEFAULT_SMART_TURN_ONNX,
    MIC_SAMPLE_RATE_HZ,
    SMART_TURN_V32_SHA256,
    SMART_TURN_WINDOW_SAMPLES,
    SmartTurnOutput,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hz_to_mel_slaney(freqs: np.ndarray) -> np.ndarray:
    f_min, f_sp = 0.0, 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    mels = (freqs - f_min) / f_sp
    mask = freqs >= min_log_hz
    mels[mask] = min_log_mel + np.log(freqs[mask] / min_log_hz) / logstep
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min, f_sp = 0.0, 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    freqs = f_min + f_sp * mels
    mask = mels >= min_log_mel
    freqs[mask] = min_log_hz * np.exp(logstep * (mels[mask] - min_log_mel))
    return freqs


def build_whisper_mel_filterbank(
    *,
    sample_rate_hz: int = MIC_SAMPLE_RATE_HZ,
    n_fft: int = 400,
    n_mels: int = 80,
) -> np.ndarray:
    """Build exact Slaney-normalized 80-mel Whisper Tiny filterbank `(80, 201)`."""
    n_freqs = n_fft // 2 + 1
    all_freqs = np.linspace(0.0, sample_rate_hz / 2.0, n_freqs, dtype=np.float64)
    m_min, m_max = _hz_to_mel_slaney(np.array([0.0, sample_rate_hz / 2.0], dtype=np.float64))
    m_pts = np.linspace(m_min, m_max, n_mels + 2)
    f_pts = _mel_to_hz_slaney(m_pts)
    f_diff = np.diff(f_pts)
    slopes = np.subtract.outer(f_pts, all_freqs)
    down = -slopes[:-2] / f_diff[:-1][:, None]
    up = slopes[2:] / f_diff[1:][:, None]
    fb = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    fb *= enorm[:, None]
    return fb.astype(np.float32)


_WHISPER_MEL_FB = build_whisper_mel_filterbank()
_WHISPER_HANN = np.hanning(400 + 1)[:-1].astype(np.float32)


def extract_whisper_8s_mel(audio_16k: np.ndarray) -> np.ndarray:
    """Extract `(1, 80, 800)` float32 Whisper Tiny log-mel features for Smart Turn v3.2.

    Right-aligns speech into an 8.0 s (`128,000`-sample) window with leading zero-padding,
    skipping FFT computation on leading exact-zero frames for fast CPU execution.
    """
    a = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    max_len = SMART_TURN_WINDOW_SAMPLES
    if a.size >= max_len:
        win = a[-max_len:]
        pad_frames = 0
    else:
        win = np.zeros(max_len, dtype=np.float32)
        if a.size > 0:
            win[max_len - a.size :] = a
        # Frames strictly inside the leading zero zone have exact power = 0
        lead_zeros = max_len - a.size
        pad_frames = max(0, (lead_zeros - 200) // 160)

    padded = np.pad(win, (200, 200), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160][:800]

    mel = np.full((80, 800), 1e-10, dtype=np.float32)
    if pad_frames < 800:
        active = frames[pad_frames:]
        spec = np.fft.rfft(active * _WHISPER_HANN[None, :], axis=1)
        power = (spec.real**2 + spec.imag**2).T
        mel[:, pad_frames:] = np.maximum(_WHISPER_MEL_FB @ power, 1e-10)

    log_spec = np.log10(mel)
    max_val = float(log_spec.max())
    log_spec = np.maximum(log_spec, max_val - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec[None, :, :].astype(np.float32)


class SmartTurnV32Runner:
    """Verified CPU ONNX Runtime runner for `pipecat-ai/smart-turn-v3` (`smart-turn-v3.2-cpu.onnx`)."""

    def __init__(
        self,
        model_path: Path = DEFAULT_SMART_TURN_ONNX,
        *,
        expected_sha256: str | None = SMART_TURN_V32_SHA256,
        intra_op_num_threads: int = 2,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Smart Turn v3.2 ONNX not found at {self.model_path}. "
                "Stage `smart-turn-v3.2-cpu.onnx` from `pipecat-ai/smart-turn-v3` first."
            )
        self.sha256 = _sha256_file(self.model_path)
        if expected_sha256 is not None and self.sha256 != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {self.model_path}: got {self.sha256}, expected {expected_sha256}"
            )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(max(1, intra_op_num_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._sess.get_inputs()[0].name
        self._output_name = self._sess.get_outputs()[0].name

        # Warmup one empty pass so first timed inference reflects steady CPU runtime
        dummy = np.zeros((1, 80, 800), dtype=np.float32)
        self._sess.run([self._output_name], {self._input_name: dummy})

    def predict(self, audio_16k: np.ndarray) -> SmartTurnOutput:
        """Run Whisper 80-mel extraction + Smart Turn v3.2 INT8 ONNX on CPU."""
        t0 = time.perf_counter()
        feats = extract_whisper_8s_mel(audio_16k)
        t1 = time.perf_counter()
        out = self._sess.run([self._output_name], {self._input_name: feats})[0]
        t2 = time.perf_counter()
        p_complete = float(np.clip(float(out.reshape(-1)[0]), 0.0, 1.0))
        return SmartTurnOutput(
            p_complete=p_complete,
            mel_ms=(t1 - t0) * 1000.0,
            onnx_ms=(t2 - t1) * 1000.0,
            total_ms=(t2 - t0) * 1000.0,
        )
