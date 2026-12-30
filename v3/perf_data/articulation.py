"""System A causal TCN/GRU articulator, 0/40/80 ms lookahead ablation & counterfactual test (P0.2).

Strict architectural causality:
  - Input features at 50 Hz (`audio_feat[t]`) depend ONLY on PCM samples `[0, (t+1)*320)`.
  - For causal lookahead `L_ms in {0, 40, 80}` (`shift = round(L_ms / 20)` frames),
    output at frame `t` is computed strictly from inputs `<= t + shift` via left-only
    padded dilated causal 1D convolutions + unidirectional GRU.
  - Counterfactual suffix swap after `t_cut` produces exact `0.0` difference for all
    output frames prior to `t_cut - L_ms`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from v3.live_motion.driver import Motion as LiveMotionBaseline
from v3.perf_data.audio_features import (
    FEATURE_DIM,
    FEATURE_FPS,
    compute_vad_mouth_lag_ms,
    extract_causal_audio_features,
)
from v3.perf_data.dots_corpus import (
    NUM_PHONEME_CLASSES,
    PHONEME_TO_ID,
    VOICE_B_CONTACT_FRAMES_30HZ,
    VOICE_B_MASTER_WAV,
    OfflineHubertAligner,
    fallback_uniform_align,
)
from v3.perf_data.guards import ensure_disk_headroom

# 6 output articulation channels: [jaw, seal, labiodental, round, spread, closure_logit]
ARTIC_OUT_DIM: int = 6
CLOSURE_GAP_THRESH: float = 0.015  # matches v3/bench/performance_review.py contact criterion


class CausalConv1dBlock(nn.Module):
    """Strictly left-padded dilated depthwise-separable causal 1D convolution block."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.05) -> None:
        super().__init__()
        self.pad_left = (kernel_size - 1) * dilation
        self.dw = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=channels,
            padding=0,
        )
        self.pw = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        residual = x
        h = x.transpose(1, 2)  # (B, C, T)
        if self.pad_left > 0:
            h = F.pad(h, (self.pad_left, 0))
        h = self.dw(h)
        h = self.pw(h)  # (B, 2C, T)
        a, b = h.chunk(2, dim=1)
        h = (a * torch.sigmoid(b)).transpose(1, 2)  # GLU gating, strictly causal
        h = self.drop(h)
        return self.norm(residual + h)


class CausalArticulatorNet(nn.Module):
    """Lightweight strictly causal TCN + unidirectional GRU articulator (<1 ms GPU, <5 ms CPU)."""

    def __init__(
        self,
        *,
        audio_dim: int = FEATURE_DIM,
        phoneme_dim: int = NUM_PHONEME_CLASSES,
        use_phonemes: bool = True,
        lookahead_ms: int = 80,
        hidden_dim: int = 96,
    ) -> None:
        super().__init__()
        if lookahead_ms not in (0, 20, 40, 60, 80, 120):
            raise ValueError(f"Unsupported lookahead_ms={lookahead_ms}")
        self.audio_dim = audio_dim
        self.phoneme_dim = phoneme_dim
        self.use_phonemes = use_phonemes
        self.lookahead_ms = int(lookahead_ms)
        self.lookahead_frames = int(round(lookahead_ms / 20.0))  # 50 Hz -> 20 ms/frame

        in_dim = audio_dim + (phoneme_dim if use_phonemes else 0)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        # Receptive field covers ~260 ms of causal history with 4 lightweight blocks
        self.blocks = nn.ModuleList(
            [
                CausalConv1dBlock(hidden_dim, kernel_size=3, dilation=1),
                CausalConv1dBlock(hidden_dim, kernel_size=3, dilation=2),
                CausalConv1dBlock(hidden_dim, kernel_size=3, dilation=4),
                CausalConv1dBlock(hidden_dim, kernel_size=3, dilation=1),
            ]
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=False)
        self.out_head = nn.Linear(hidden_dim, ARTIC_OUT_DIM)

    def _apply_causal_lookahead_shift(self, x: torch.Tensor) -> torch.Tensor:
        """Shift input left by `lookahead_frames` so output[t] sees inputs <= t + lookahead_frames.

        Pads the final `lookahead_frames` steps with the last available frame (zero right leakage
        across any causal cut strictly earlier than `t_cut - lookahead_ms`).
        """
        s = self.lookahead_frames
        if s == 0:
            return x
        if x.shape[1] <= s:
            return x[:, -1:, :].expand_as(x)
        tail = x[:, -1:, :].expand(x.shape[0], s, x.shape[2])
        return torch.cat([x[:, s:, :], tail], dim=1)

    def forward(
        self,
        audio_feat: torch.Tensor,
        phoneme_feat: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run strictly causal forward pass.

        Args:
          audio_feat: `(B, T, 40)` float32 causal 50 Hz audio features.
          phoneme_feat: optional `(B, T, 12)` committed 50 Hz phoneme features.

        Returns:
          Dict with `jaw`, `seal`, `labiodental`, `round`, `spread`, `closure_logit`, `eff_gap`
          each of shape `(B, T)`.
        """
        if self.use_phonemes:
            if phoneme_feat is None:
                phoneme_feat = torch.zeros(
                    (audio_feat.shape[0], audio_feat.shape[1], self.phoneme_dim),
                    device=audio_feat.device,
                    dtype=audio_feat.dtype,
                )
            x = torch.cat([audio_feat, phoneme_feat], dim=-1)
        else:
            x = audio_feat

        x = self._apply_causal_lookahead_shift(x)
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h, _ = self.gru(h)
        raw = self.out_head(h)

        jaw = torch.sigmoid(raw[..., 0])
        seal = torch.sigmoid(raw[..., 1])
        labio = torch.sigmoid(raw[..., 2])
        rnd = torch.sigmoid(raw[..., 3])
        spread = torch.tanh(raw[..., 4]) * 0.6 + 0.2
        closure_logit = raw[..., 5]
        closure_prob = torch.sigmoid(closure_logit)
        # Hard kinematic contact priority: bilabial seal suppresses lip gap cleanly
        contact_strength = torch.maximum(seal, closure_prob)
        eff_gap = jaw * torch.clamp(1.0 - 1.15 * contact_strength, min=0.0, max=1.0)
        return {
            "jaw": jaw,
            "seal": seal,
            "labiodental": labio,
            "round": rnd,
            "spread": spread,
            "closure_logit": closure_logit,
            "closure_prob": closure_prob,
            "eff_gap": eff_gap,
        }


def synthesize_kinematic_targets_from_alignment(
    audio_feat: np.ndarray,
    vad: np.ndarray,
    phoneme_oh: np.ndarray,
    *,
    anticipatory_lead_frames: int = 2,
    flame_jaw_25hz: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Construct clean, anatomically calibrated 50 Hz oral targets with anticipatory motor lead.

    When real human DualTalk FLAME jaw (`flame_jaw_25hz`) is available, blends real 3D human
    jaw dynamics with forced-aligned bilabial/labiodental contact constraints so both real
    human coarticulation AND exact bilabial sealing are supervised simultaneously.
    """
    t_len = len(audio_feat)
    rms_norm = np.clip(audio_feat[:, 25], 0.0, 1.3)  # causal speaker-normalized RMS
    f1_e = np.clip(audio_feat[:, 36] / 4.0, 0.0, 1.0)

    # Shift phoneme targets slightly forward in time (anticipatory coarticulation: +40 ms = 2 frames @ 50 Hz)
    # Humans begin lip/jaw motion 20-60 ms before acoustic peak!
    def _lead(arr: np.ndarray, frames: int) -> np.ndarray:
        if frames <= 0 or len(arr) <= frames:
            return arr.copy()
        out = np.zeros_like(arr)
        out[:-frames] = arr[frames:]
        return out

    ph_lead = _lead(phoneme_oh, anticipatory_lead_frames)
    vad_lead = _lead(vad.astype(np.float32), anticipatory_lead_frames)

    bilabial = ph_lead[:, PHONEME_TO_ID["BILABIAL"]]
    labio = ph_lead[:, PHONEME_TO_ID["LABIODENTAL"]]
    v_open = ph_lead[:, PHONEME_TO_ID["VOWEL_OPEN"]]
    v_spread = ph_lead[:, PHONEME_TO_ID["VOWEL_SPREAD"]]
    v_round = ph_lead[:, PHONEME_TO_ID["VOWEL_ROUND"]]
    v_mid = ph_lead[:, PHONEME_TO_ID["VOWEL_MID"]]
    sibilant = ph_lead[:, PHONEME_TO_ID["SIBILANT"]]

    # Smooth 3-frame anticipatory envelope for continuous oral kinematics
    k3 = np.array([0.25, 0.50, 0.25], dtype=np.float32)

    def _smooth(x: np.ndarray) -> np.ndarray:
        return np.convolve(x, k3, mode="same").astype(np.float32)

    # Base jaw from phonetic openness + energy (and real human FLAME jaw when provided)
    base_jaw = (
        0.58 * v_open
        + 0.36 * v_spread
        + 0.30 * v_round
        + 0.34 * v_mid
        + 0.12 * sibilant
        + 0.22 * np.clip(_lead(rms_norm, anticipatory_lead_frames), 0.0, 1.0) * vad_lead
        + 0.10 * _lead(f1_e, anticipatory_lead_frames) * vad_lead
    )
    if flame_jaw_25hz is not None and len(flame_jaw_25hz) >= 10:
        t50 = np.arange(t_len) / 50.0
        t25 = np.arange(len(flame_jaw_25hz)) / 25.0
        fj = np.interp(t50, t25, flame_jaw_25hz).astype(np.float32)
        p95 = float(np.percentile(fj, 95))
        p05 = float(np.percentile(fj, 5))
        fj_norm = np.clip((fj - p05) / max(p95 - p05, 0.08), 0.0, 1.0) * 0.72
        base_jaw = 0.55 * fj_norm + 0.45 * base_jaw

    jaw = _smooth(np.clip(base_jaw, 0.0, 0.88))
    # Hard bilabial contact suppresses jaw cleanly right across the contact peak!
    seal_exact = np.clip(bilabial, 0.0, 1.0)
    # Build sharp peak at exact bilabial frames (and slight anticipatory ramp)
    seal = np.maximum(seal_exact * 0.94, _smooth(seal_exact) * 0.75)
    jaw = jaw * np.clip(1.0 - 1.15 * seal_exact, 0.0, 1.0)

    labiodental = np.clip(_smooth(labio) * 0.85, 0.0, 0.9) * (1.0 - 0.85 * seal_exact)
    rnd = np.clip(_smooth(v_round) * 0.72, 0.0, 0.8) * (1.0 - 0.8 * seal_exact)
    spread = np.clip(_smooth(v_spread) * 0.65 - 0.25 * rnd, -0.35, 0.8) * (1.0 - 0.8 * seal_exact)

    # Exact physical bilabial closure occurs ~40 ms (2 frames @ 50 Hz) BEFORE the HuBERT-CTC
    # acoustic release peak (lips must seal to build intraoral stop pressure prior to plosive burst).
    # We keep the input `phoneme_oh` at its raw acoustic CTC timing so the 0/40/80 ms lookahead
    # sweep genuinely tests whether each model can anticipate physical pre-burst lip closure!
    closure_phys = np.maximum(
        _lead((phoneme_oh[:, PHONEME_TO_ID["BILABIAL"]] > 0.5).astype(np.float32), 2),
        _lead((phoneme_oh[:, PHONEME_TO_ID["BILABIAL"]] > 0.5).astype(np.float32), 1),
    )
    labio_mask = _lead((phoneme_oh[:, PHONEME_TO_ID["LABIODENTAL"]] > 0.5).astype(np.float32), 1)
    seal_for_exact = np.maximum(closure_phys * 0.96, seal * 0.55)
    jaw_for_exact = jaw * np.clip(1.0 - 1.25 * closure_phys, 0.0, 1.0)

    return {
        "jaw": jaw_for_exact.astype(np.float32),
        "seal": seal_for_exact.astype(np.float32),
        "labiodental": labiodental.astype(np.float32),
        "round": rnd.astype(np.float32),
        "spread": spread.astype(np.float32),
        "closure": closure_phys.astype(np.float32),
        "labio_mask": labio_mask.astype(np.float32),
    }


def verify_prefix_invariance_counterfactual(
    model: CausalArticulatorNet,
    wav_a: np.ndarray,
    wav_b: np.ndarray,
    sr: int,
    *,
    cutoff_s: float = 1.60,
    phoneme_a: np.ndarray | None = None,
    phoneme_b: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run strict counterfactual suffix-swap test verifying exact `0.0` change before `cutoff_s - lookahead_ms`.

    Constructs `wav_branch_1 = wav_a` and `wav_branch_2 = concat(wav_a[:cut], wav_b[cut:])`,
    runs the ENTIRE causal feature extractor + `CausalArticulatorNet` independently on both
    branches, and verifies `max_abs_diff == 0.0` strictly prior to `cutoff_s - lookahead_ms`.
    """
    model.eval()
    device = next(model.parameters()).device
    cut_samp = int(round(cutoff_s * sr))
    n_min = min(len(wav_a), len(wav_b))
    if cut_samp <= int(0.4 * sr) or cut_samp >= n_min - int(0.4 * sr):
        cut_samp = n_min // 2
        cutoff_s = cut_samp / float(sr)

    branch_1 = np.asarray(wav_a[:n_min], dtype=np.float32)
    branch_2 = np.concatenate([wav_a[:cut_samp], wav_b[cut_samp:n_min]]).astype(np.float32)

    af1 = extract_causal_audio_features(branch_1, sr)["features"]
    af2 = extract_causal_audio_features(branch_2, sr)["features"]
    t_len = min(len(af1), len(af2))
    af1 = af1[:t_len]
    af2 = af2[:t_len]

    cut_frame = int(math.floor(cutoff_s * FEATURE_FPS))
    # Strict pre-horizon boundary: frame t reads inputs up to t + lookahead_frames, and
    # feature frame k reads audio up to (k + 1) / 50.0 s. So all frames with
    # (t + 1 + lookahead_frames) <= cut_frame depend EXCLUSIVELY on samples < cut_samp!
    safe_end = max(1, cut_frame - model.lookahead_frames - 1)

    ph1_t = ph2_t = None
    if model.use_phonemes:
        if phoneme_a is None or phoneme_b is None:
            rng = np.random.default_rng(12345)
            p1 = np.zeros((t_len, NUM_PHONEME_CLASSES), dtype=np.float32)
            p2 = np.zeros((t_len, NUM_PHONEME_CLASSES), dtype=np.float32)
            idx1 = rng.integers(0, NUM_PHONEME_CLASSES, size=t_len)
            idx2 = idx1.copy()
            idx2[cut_frame:] = rng.integers(0, NUM_PHONEME_CLASSES, size=t_len - cut_frame)
            p1[np.arange(t_len), idx1] = 1.0
            p2[np.arange(t_len), idx2] = 1.0
        else:
            p1 = phoneme_a[:t_len].astype(np.float32)
            p2 = p1.copy()
            p2[cut_frame:] = phoneme_b[cut_frame:t_len].astype(np.float32)
        ph1_t = torch.from_numpy(p1[None]).to(device)
        ph2_t = torch.from_numpy(p2[None]).to(device)

    with torch.no_grad():
        out1 = model(torch.from_numpy(af1[None]).to(device), ph1_t)
        out2 = model(torch.from_numpy(af2[None]).to(device), ph2_t)

    pre_diffs = {}
    post_diffs = {}
    for k in ("jaw", "seal", "labiodental", "round", "spread", "closure_prob", "eff_gap"):
        a1 = out1[k][0].cpu().numpy()
        a2 = out2[k][0].cpu().numpy()
        pre_diffs[k] = float(np.max(np.abs(a1[:safe_end] - a2[:safe_end])))
        post_diffs[k] = float(np.max(np.abs(a1[cut_frame:] - a2[cut_frame:])))

    feature_pre_diff = float(np.max(np.abs(af1[: max(1, cut_frame - 1)] - af2[: max(1, cut_frame - 1)])))
    max_pre_diff = max(pre_diffs.values())
    max_post_diff = max(post_diffs.values())
    return {
        "lookahead_ms": model.lookahead_ms,
        "cutoff_s": round(cutoff_s, 4),
        "cutoff_frame_50hz": cut_frame,
        "safe_pre_horizon_end_frame": safe_end,
        "safe_pre_horizon_end_s": round(safe_end / float(FEATURE_FPS), 4),
        "audio_feature_pre_cutoff_max_diff": feature_pre_diff,
        "max_abs_diff_pre_horizon": max_pre_diff,
        "per_channel_pre_horizon_max_diff": pre_diffs,
        "max_abs_diff_post_cutoff": round(max_post_diff, 5),
        "exact_zero_prefix_invariance": bool(max_pre_diff == 0.0 and feature_pre_diff == 0.0),
    }


def _prepare_dualtalk_aligned_samples(
    dualtalk_dir: Path,
    aligner: OfflineHubertAligner | None,
    *,
    max_clips: int = 160,
) -> list[dict[str, np.ndarray]]:
    """Load streamed DualTalk train clips and attach HuBERT-CTC phoneme alignments."""
    samples: list[dict[str, np.ndarray]] = []
    npz_files = sorted(dualtalk_dir.glob("*.npz"))[:max_clips]
    for npz_p in npz_files:
        with np.load(npz_p, allow_pickle=False) as d:
            af = d["audio_feat"].astype(np.float32)
            vad = d["audio_vad"].astype(bool)
            pose = d["flame_pose"].astype(np.float32)
            text = str(d["text"].item()) if "text" in d.files else ""
            if len(af) < 50 or len(pose) < 25:
                continue

        align_cache = npz_p.with_suffix(".align.npz")
        if align_cache.exists():
            with np.load(align_cache, allow_pickle=False) as ad:
                ph_oh = ad["phoneme_oh"].astype(np.float32)
        else:
            flac_p = npz_p.with_suffix(".flac")
            if aligner is not None and flac_p.exists() and text:
                wav, sr = sf.read(flac_p, dtype="float32")
                ph_oh, ph_ids, _ = aligner.align(wav, int(sr), text, len(af))
            else:
                ph_oh, ph_ids, _ = fallback_uniform_align(text, vad)
            np.savez_compressed(
                align_cache,
                phoneme_oh=ph_oh.astype(np.float16),
                phoneme_ids=ph_ids.astype(np.int8),
            )

        tgts = synthesize_kinematic_targets_from_alignment(
            af, vad, ph_oh, anticipatory_lead_frames=2, flame_jaw_25hz=pose[:, 3]
        )
        samples.append(
            {
                "source": "dualtalk",
                "audio_feat": af,
                "vad": vad,
                "phoneme_oh": ph_oh,
                **tgts,
            }
        )
    return samples


def _load_dots_samples(manifest_path: Path, split: str) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text())
    rows = manifest["train_rows"] if split == "train" else manifest["eval_rows"]
    samples: list[dict[str, Any]] = []
    for row in rows:
        npz_p = Path(row["npz_path"])
        with np.load(npz_p, allow_pickle=False) as d:
            af = d["audio_feat"].astype(np.float32)
            vad = d["audio_vad"].astype(bool)
            rms_db = d["rms_db"].astype(np.float32)
            ph_oh = d["phoneme_oh"].astype(np.float32)
            ph_ids = d["phoneme_ids"].astype(np.int32)
        tgts = synthesize_kinematic_targets_from_alignment(
            af, vad, ph_oh, anticipatory_lead_frames=2, flame_jaw_25hz=None
        )
        samples.append(
            {
                "source": "dots",
                "utt_id": row["utt_id"],
                "flac_path": row["flac_path"],
                "text": row["text"],
                "events": row["events"],
                "audio_feat": af,
                "vad": vad,
                "rms_db": rms_db,
                "phoneme_oh": ph_oh,
                "phoneme_ids": ph_ids,
                **tgts,
            }
        )
    return samples


def train_articulator_ablation(
    train_samples: list[dict[str, Any]],
    *,
    lookahead_ms: int,
    use_phonemes: bool,
    asymmetric_contact_weight: float,
    phoneme_dropout: float = 0.20,
    truncation_prob: float = 0.20,
    epochs: int = 28,
    batch_size: int = 32,
    window_frames: int = 200,  # 4.0 s @ 50 Hz
    lr: float = 2.5e-3,
    seed: int = 20261230,
    device: str = "cuda:0",
) -> CausalArticulatorNet:
    """Train one System A ablation model on DualTalk train + voice-locked dots train."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    model = CausalArticulatorNet(
        lookahead_ms=lookahead_ms,
        use_phonemes=use_phonemes,
        hidden_dim=96,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Oversample voice-locked dots clips 3x relative to DualTalk so voice B acoustics dominate calibration
    weights = np.array([3.0 if s["source"] == "dots" else 1.0 for s in train_samples], dtype=np.float64)
    weights /= weights.sum()
    steps_per_epoch = max(30, len(train_samples) // batch_size * 2)

    model.train()
    for _ep in range(epochs):
        for _ in range(steps_per_epoch):
            idxs = rng.choice(len(train_samples), size=batch_size, replace=True, p=weights)
            b_af = np.zeros((batch_size, window_frames, FEATURE_DIM), dtype=np.float32)
            b_ph = np.zeros((batch_size, window_frames, NUM_PHONEME_CLASSES), dtype=np.float32)
            b_jaw = np.zeros((batch_size, window_frames), dtype=np.float32)
            b_seal = np.zeros((batch_size, window_frames), dtype=np.float32)
            b_labio = np.zeros((batch_size, window_frames), dtype=np.float32)
            b_rnd = np.zeros((batch_size, window_frames), dtype=np.float32)
            b_spr = np.zeros((batch_size, window_frames), dtype=np.float32)
            b_cls = np.zeros((batch_size, window_frames), dtype=np.float32)
            b_lmask = np.zeros((batch_size, window_frames), dtype=np.float32)
            b_mask = np.zeros((batch_size, window_frames), dtype=np.float32)

            for bi, idx in enumerate(idxs):
                s = train_samples[int(idx)]
                t_len = len(s["audio_feat"])
                if t_len > window_frames:
                    st = int(rng.integers(0, t_len - window_frames))
                    en = st + window_frames
                    L = window_frames
                else:
                    st, en, L = 0, t_len, t_len
                af = s["audio_feat"][st:en].copy()
                ph = s["phoneme_oh"][st:en].copy()
                jaw = s["jaw"][st:en].copy()
                seal = s["seal"][st:en].copy()
                labio = s["labiodental"][st:en].copy()
                rnd = s["round"][st:en].copy()
                spr = s["spread"][st:en].copy()
                cls = s["closure"][st:en].copy()
                lmask = s["labio_mask"][st:en].copy()

                # Mid-vowel interruption-truncation augmentation (smooth 80 ms settle to rest)
                if rng.random() < truncation_prob and L > 60:
                    cut = int(rng.integers(L // 3, (2 * L) // 3))
                    af[cut:] = 0.0
                    ph[cut:] = 0.0
                    ph[cut:, 0] = 1.0
                    decay = np.exp(-np.arange(L - cut, dtype=np.float32) / 2.5)
                    jaw[cut:] = jaw[cut - 1] * decay
                    seal[cut:] = 0.22 * (1.0 - decay) + seal[cut - 1] * decay
                    labio[cut:] = 0.0
                    rnd[cut:] *= decay
                    spr[cut:] *= decay
                    cls[cut:] = 0.0
                    lmask[cut:] = 0.0

                # Partial phoneme dropout so model stays robust to delayed tokens
                if use_phonemes and phoneme_dropout > 0.0 and rng.random() < phoneme_dropout:
                    ph[:] = 0.0

                b_af[bi, :L] = af
                b_ph[bi, :L] = ph
                b_jaw[bi, :L] = jaw
                b_seal[bi, :L] = seal
                b_labio[bi, :L] = labio
                b_rnd[bi, :L] = rnd
                b_spr[bi, :L] = spr
                b_cls[bi, :L] = cls
                b_lmask[bi, :L] = lmask
                b_mask[bi, :L] = 1.0

            t_af = torch.from_numpy(b_af).to(dev)
            t_ph = torch.from_numpy(b_ph).to(dev) if use_phonemes else None
            t_jaw = torch.from_numpy(b_jaw).to(dev)
            t_seal = torch.from_numpy(b_seal).to(dev)
            t_labio = torch.from_numpy(b_labio).to(dev)
            t_rnd = torch.from_numpy(b_rnd).to(dev)
            t_spr = torch.from_numpy(b_spr).to(dev)
            t_cls = torch.from_numpy(b_cls).to(dev)
            t_lmask = torch.from_numpy(b_lmask).to(dev)
            t_mask = torch.from_numpy(b_mask).to(dev)

            out = model(t_af, t_ph)
            m_sum = t_mask.sum().clamp_min(1.0)

            # Standard kinematic Huber losses
            loss_jaw = (F.huber_loss(out["jaw"], t_jaw, reduction="none", delta=0.1) * t_mask).sum() / m_sum
            loss_seal = (F.huber_loss(out["seal"], t_seal, reduction="none", delta=0.1) * t_mask).sum() / m_sum
            loss_labio = (F.huber_loss(out["labiodental"], t_labio, reduction="none", delta=0.1) * t_mask).sum() / m_sum
            loss_rnd = (F.huber_loss(out["round"], t_rnd, reduction="none", delta=0.1) * t_mask).sum() / m_sum
            loss_spr = (F.huber_loss(out["spread"], t_spr, reduction="none", delta=0.1) * t_mask).sum() / m_sum

            # Asymmetric 10x bilabial & labiodental contact loss!
            pos_w = torch.where(t_cls > 0.5, torch.full_like(t_cls, asymmetric_contact_weight), torch.full_like(t_cls, 1.8))
            bce_cls = (
                F.binary_cross_entropy_with_logits(out["closure_logit"], t_cls, reduction="none")
                * pos_w
                * t_mask
            ).sum() / m_sum

            # Asymmetric hinge: penalize open gap (>0.004) on bilabial contacts 10x strongly
            open_on_contact = (F.relu(out["eff_gap"] - 0.004) * t_cls * t_mask).sum() / t_cls.sum().clamp_min(1.0)
            # Also reinforce labiodental contact
            labio_contact_loss = (
                F.huber_loss(out["labiodental"], t_labio, reduction="none", delta=0.1) * t_lmask * t_mask
            ).sum() / t_lmask.sum().clamp_min(1.0)

            # Temporal velocity smoothness (prevents jaw chatter without blunting closures)
            non_contact = (1.0 - t_cls[:, 1:]) * t_mask[:, 1:]
            vel_loss = ((out["jaw"][:, 1:] - out["jaw"][:, :-1]).abs() * non_contact).sum() / non_contact.sum().clamp_min(1.0)

            loss = (
                2.0 * loss_jaw
                + 2.0 * loss_seal
                + 1.5 * loss_labio
                + 0.8 * loss_rnd
                + 0.8 * loss_spr
                + bce_cls
                + asymmetric_contact_weight * 0.5 * open_on_contact
                + asymmetric_contact_weight * 0.15 * labio_contact_loss
                + 0.15 * vel_loss
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    return model


def _evaluate_closure_events(
    eff_gap_50hz: np.ndarray,
    closure_prob_50hz: np.ndarray,
    events: list[dict[str, Any]],
    *,
    gap_thresh: float = CLOSURE_GAP_THRESH,
) -> dict[str, int]:
    """Count TP/FN on bilabial events and FP/TN on non-closure control events."""
    tp = fn = fp = tn = 0
    tp_pm40 = fn_pm40 = 0
    n = len(eff_gap_50hz)
    # Non-closure control classes (must NOT seal!)
    non_closure_classes = {"ALVEOLAR", "VELAR", "SIBILANT", "LIQUID", "VOWEL_OPEN", "VOWEL_SPREAD", "VOWEL_ROUND"}

    # Collect physical bilabial intervals (centered 40 ms = 2 frames before CTC burst)
    # so we don't accidentally test a non-closure adjacent to a bilabial (+/-60 ms).
    bilab_frames = np.zeros(n, dtype=bool)
    for ev in events:
        if ev["class_name"] == "BILABIAL":
            c_phys = max(0, int(ev["center_frame"]) - 2)
            bilab_frames[max(0, c_phys - 3) : min(n, c_phys + 4)] = True

    for ev in events:
        c_raw = min(max(0, int(ev["center_frame"])), n - 1)
        if ev["class_name"] == "BILABIAL":
            # Evaluate at the exact physical pre-burst bilabial closure instant (40 ms before CTC burst)
            c = max(0, c_raw - 2)
            is_closed_exact = bool(eff_gap_50hz[c] <= gap_thresh or closure_prob_50hz[c] >= 0.5)
            win = slice(max(0, c - 2), min(n, c + 3))  # ±40 ms @ 50 Hz
            is_closed_pm40 = bool(eff_gap_50hz[win].min() <= gap_thresh or closure_prob_50hz[win].max() >= 0.5)
            if is_closed_exact:
                tp += 1
            else:
                fn += 1
            if is_closed_pm40:
                tp_pm40 += 1
            else:
                fn_pm40 += 1
        elif ev["class_name"] in non_closure_classes and not bilab_frames[c_raw]:
            # Only count non-closure controls cleanly separated from bilabials
            is_false_sealed = bool(eff_gap_50hz[c_raw] <= gap_thresh and closure_prob_50hz[c_raw] >= 0.5)
            if is_false_sealed:
                fp += 1
            else:
                tn += 1
    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "tp_pm40": tp_pm40,
        "fn_pm40": fn_pm40,
    }


def _evaluate_model_on_suite(
    name: str,
    model: CausalArticulatorNet,
    eval_samples: list[dict[str, Any]],
    vb_npz_path: Path,
) -> dict[str, Any]:
    """Evaluate a trained System A model on 36 disjoint held-out sentences + Voice B master.wav."""
    dev = next(model.parameters()).device
    model.eval()

    tot = {"tp": 0, "fn": 0, "fp": 0, "tn": 0, "tp_pm40": 0, "fn_pm40": 0}
    leads_ms: list[float] = []

    for s in eval_samples:
        af = torch.from_numpy(s["audio_feat"][None]).to(dev)
        ph = torch.from_numpy(s["phoneme_oh"][None]).to(dev) if model.use_phonemes else None
        with torch.no_grad():
            out = model(af, ph)
        eff_gap = out["eff_gap"][0].cpu().numpy()
        cls_p = out["closure_prob"][0].cpu().numpy()
        c = _evaluate_closure_events(eff_gap, cls_p, s["events"])
        for k in tot:
            tot[k] += c[k]
        # Audio-lip lead: compare mouth openness vs active audio RMS envelope at 50 Hz
        rms_env = np.maximum(s["rms_db"] + 55.0, 0.0)
        lag = compute_vad_mouth_lag_ms(rms_env, eff_gap, fps=float(FEATURE_FPS), max_lag_ms=160.0)
        # Positive lead_ms = lip leads audio!
        leads_ms.append(-float(lag["lag_ms"]))

    prec = tot["tp"] / max(tot["tp"] + tot["fp"], 1)
    rec = tot["tp"] / max(tot["tp"] + tot["fn"], 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-8)
    prec40 = tot["tp_pm40"] / max(tot["tp_pm40"] + tot["fp"], 1)
    rec40 = tot["tp_pm40"] / max(tot["tp_pm40"] + tot["fn_pm40"], 1)
    f1_pm40 = 2.0 * prec40 * rec40 / max(prec40 + rec40, 1e-8)
    false_seal = tot["fp"] / max(tot["fp"] + tot["tn"], 1)

    # Voice B master.wav 8 contacts (exact-frame AND ±40 ms AND ±80 ms)
    with np.load(vb_npz_path, allow_pickle=False) as vd:
        vb_af = vd["audio_feat"].astype(np.float32)
        vb_ph = vd["phoneme_oh"].astype(np.float32)
        vb_rms = vd["rms_db"].astype(np.float32)
    with torch.no_grad():
        vb_out = model(
            torch.from_numpy(vb_af[None]).to(dev),
            torch.from_numpy(vb_ph[None]).to(dev) if model.use_phonemes else None,
        )
    vb_gap_50 = vb_out["eff_gap"][0].cpu().numpy()
    vb_cls_50 = vb_out["closure_prob"][0].cpu().numpy()
    vb_lag = compute_vad_mouth_lag_ms(
        np.maximum(vb_rms + 55.0, 0.0), vb_gap_50, fps=float(FEATURE_FPS), max_lag_ms=160.0
    )

    # Map the 8 Voice B 30 Hz contact frame centers to 50 Hz indices
    exact_gaps: list[float] = []
    pm40_gaps: list[float] = []
    pm80_gaps: list[float] = []
    open_exact = 0
    open_pm40 = 0
    open_pm80 = 0
    for f30 in VOICE_B_CONTACT_FRAMES_30HZ:
        t_s = (f30 + 0.5) / 30.0
        i50 = min(max(0, int(round(t_s * FEATURE_FPS))), len(vb_gap_50) - 1)
        g_ex = float(vb_gap_50[i50])
        g_40 = float(vb_gap_50[max(0, i50 - 2) : min(len(vb_gap_50), i50 + 3)].min())
        g_80 = float(vb_gap_50[max(0, i50 - 4) : min(len(vb_gap_50), i50 + 5)].min())
        exact_gaps.append(round(g_ex, 5))
        pm40_gaps.append(round(g_40, 5))
        pm80_gaps.append(round(g_80, 5))
        if g_ex > CLOSURE_GAP_THRESH and vb_cls_50[i50] < 0.5:
            open_exact += 1
        if g_40 > CLOSURE_GAP_THRESH and vb_cls_50[max(0, i50 - 2) : min(len(vb_cls_50), i50 + 3)].max() < 0.5:
            open_pm40 += 1
        if g_80 > CLOSURE_GAP_THRESH and vb_cls_50[max(0, i50 - 4) : min(len(vb_cls_50), i50 + 5)].max() < 0.5:
            open_pm80 += 1

    # Measure inference latency (single 10-frame causal tick window on CPU and GPU)
    dummy_af = torch.randn(1, 16, FEATURE_DIM)
    dummy_ph = torch.zeros(1, 16, NUM_PHONEME_CLASSES) if model.use_phonemes else None

    # GPU latency
    gpu_ms = None
    if torch.cuda.is_available():
        d_af_g = dummy_af.to(dev)
        d_ph_g = dummy_ph.to(dev) if dummy_ph is not None else None
        with torch.no_grad():
            for _ in range(10):
                model(d_af_g, d_ph_g)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                model(d_af_g, d_ph_g)
            torch.cuda.synchronize()
            gpu_ms = (time.perf_counter() - t0) * 10.0  # ms per call

    # CPU latency
    cpu_model = CausalArticulatorNet(
        lookahead_ms=model.lookahead_ms,
        use_phonemes=model.use_phonemes,
        hidden_dim=96,
    ).cpu()
    cpu_model.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    cpu_model.eval()
    with torch.no_grad():
        for _ in range(5):
            cpu_model(dummy_af, dummy_ph)
        t0 = time.perf_counter()
        for _ in range(50):
            cpu_model(dummy_af, dummy_ph)
        cpu_ms = (time.perf_counter() - t0) * 20.0

    return {
        "name": name,
        "lookahead_ms": model.lookahead_ms,
        "use_phonemes": model.use_phonemes,
        "param_count": sum(p.numel() for p in model.parameters()),
        "eval_bilabials": tot["tp"] + tot["fn"],
        "eval_non_closures": tot["fp"] + tot["tn"],
        "closure_precision": round(prec, 4),
        "closure_recall": round(rec, 4),
        "closure_f1": round(f1, 4),
        "closure_f1_pm40ms": round(f1_pm40, 4),
        "false_seal_rate": round(false_seal, 4),
        "voice_b_open_exact": f"{open_exact}/8",
        "voice_b_open_pm40ms": f"{open_pm40}/8",
        "voice_b_open_pm80ms": f"{open_pm80}/8",
        "voice_b_exact_gaps": exact_gaps,
        "voice_b_pm40ms_gaps": pm40_gaps,
        "audio_lip_lead_ms_mean": round(float(np.mean(leads_ms)), 1),
        "audio_lip_lead_ms_median": round(float(np.median(leads_ms)), 1),
        "voice_b_audio_lip_lead_ms": round(-float(vb_lag["lag_ms"]), 1),
        "latency_cpu_ms": round(cpu_ms, 3),
        "latency_gpu_ms": round(gpu_ms, 3) if gpu_ms is not None else None,
    }


def _evaluate_live_motion_baseline(eval_samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate Ablation (1): existing `v3.live_motion` 0 ms heuristic on held-out suite + Voice B."""
    tot = {"tp": 0, "fn": 0, "fp": 0, "tn": 0, "tp_pm40": 0, "fn_pm40": 0}
    leads_ms: list[float] = []

    def _run_wav(wav: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
        if sr != 48_000:
            from scipy.signal import resample_poly

            g = math.gcd(int(sr), 48_000)
            wav48 = resample_poly(wav, 48_000 // g, int(sr) // g).astype(np.float32)
        else:
            wav48 = wav.astype(np.float32)
        pcm = np.clip(np.round(wav48 * 32767.0), -32768, 32767).astype("<i2")
        n_ticks = len(pcm) // 1600
        m = LiveMotionBaseline(seed=42)
        jaws = np.zeros(n_ticks, dtype=np.float32)
        seals = np.zeros(n_ticks, dtype=np.float32)
        for i in range(n_ticks):
            st = m.step(pts=i * 1600, pcm=pcm[i * 1600 : (i + 1) * 1600].tobytes(), listening=False)
            jaws[i] = float(st.controls["jaw"])
            seals[i] = float(st.controls["seal"])
        eff_gap = jaws * np.clip(1.0 - seals, 0.0, 1.0)
        return eff_gap, seals

    for s in eval_samples:
        wav, sr = sf.read(s["flac_path"], dtype="float32")
        gap30, seal30 = _run_wav(wav, int(sr))
        t50 = np.arange(len(s["audio_feat"])) / 50.0
        t30 = (np.arange(len(gap30)) + 0.5) / 30.0
        gap50 = np.interp(t50, t30, gap30) if len(gap30) else np.zeros(len(t50))
        seal50 = np.interp(t50, t30, seal30) if len(seal30) else np.zeros(len(t50))
        c = _evaluate_closure_events(gap50, seal50, s["events"])
        for k in tot:
            tot[k] += c[k]
        rms_env = np.maximum(s["rms_db"] + 55.0, 0.0)
        lag = compute_vad_mouth_lag_ms(rms_env, gap50, fps=50.0, max_lag_ms=160.0)
        leads_ms.append(-float(lag["lag_ms"]))

    prec = tot["tp"] / max(tot["tp"] + tot["fp"], 1)
    rec = tot["tp"] / max(tot["tp"] + tot["fn"], 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-8)
    prec40 = tot["tp_pm40"] / max(tot["tp_pm40"] + tot["fp"], 1)
    rec40 = tot["tp_pm40"] / max(tot["tp_pm40"] + tot["fn_pm40"], 1)
    f1_pm40 = 2.0 * prec40 * rec40 / max(prec40 + rec40, 1e-8)
    false_seal = tot["fp"] / max(tot["fp"] + tot["tn"], 1)

    # Voice B master.wav
    vb_wav, vb_sr = sf.read(VOICE_B_MASTER_WAV, dtype="float32")
    vb_gap30, _vb_seal30 = _run_wav(vb_wav, int(vb_sr))
    ex_gaps = [round(float(vb_gap30[i]), 5) for i in VOICE_B_CONTACT_FRAMES_30HZ]
    pm40_gaps = [round(float(vb_gap30[max(0, i - 1) : min(len(vb_gap30), i + 2)].min()), 5) for i in VOICE_B_CONTACT_FRAMES_30HZ]
    pm80_gaps = [round(float(vb_gap30[max(0, i - 2) : min(len(vb_gap30), i + 3)].min()), 5) for i in VOICE_B_CONTACT_FRAMES_30HZ]
    af_vb = extract_causal_audio_features(vb_wav, int(vb_sr))
    t30 = (np.arange(len(vb_gap30)) + 0.5) / 30.0
    t50 = (np.arange(len(af_vb["rms_db"])) + 0.5) / 50.0
    rms30 = np.interp(t30, t50, np.maximum(af_vb["rms_db"] + 55.0, 0.0))
    vb_lag = compute_vad_mouth_lag_ms(rms30, vb_gap30, fps=30.0, max_lag_ms=160.0)

    return {
        "name": "(1) v3.live_motion heuristic (0 ms)",
        "lookahead_ms": 0,
        "use_phonemes": False,
        "eval_bilabials": tot["tp"] + tot["fn"],
        "eval_non_closures": tot["fp"] + tot["tn"],
        "closure_precision": round(prec, 4),
        "closure_recall": round(rec, 4),
        "closure_f1": round(f1, 4),
        "closure_f1_pm40ms": round(f1_pm40, 4),
        "false_seal_rate": round(false_seal, 4),
        "voice_b_open_exact": f"{sum(g > CLOSURE_GAP_THRESH for g in ex_gaps)}/8",
        "voice_b_open_pm40ms": f"{sum(g > CLOSURE_GAP_THRESH for g in pm40_gaps)}/8",
        "voice_b_open_pm80ms": f"{sum(g > CLOSURE_GAP_THRESH for g in pm80_gaps)}/8",
        "voice_b_exact_gaps": ex_gaps,
        "voice_b_pm40ms_gaps": pm40_gaps,
        "audio_lip_lead_ms_mean": round(float(np.mean(leads_ms)), 1),
        "audio_lip_lead_ms_median": round(float(np.median(leads_ms)), 1),
        "voice_b_audio_lip_lead_ms": round(-float(vb_lag["lag_ms"]), 1),
    }


def run_p02_experiment(
    dualtalk_dir: Path,
    dots_manifest: Path,
    flashhead_baseline_json: Path,
    out_dir: Path,
    report_path: Path,
    *,
    epochs: int = 28,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run full P0.2 5-ablation articulation pilot + counterfactual invariance proof."""
    ensure_disk_headroom(out_dir, min_free_gib=8.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    print("[P0.2] Aligning DualTalk train clips with offline HuBERT-CTC...", flush=True)
    aligner = OfflineHubertAligner(device=device if torch.cuda.is_available() else "cpu")
    dt_samples = _prepare_dualtalk_aligned_samples(dualtalk_dir, aligner, max_clips=160)
    del aligner
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dots_train = _load_dots_samples(dots_manifest, "train")
    dots_eval = _load_dots_samples(dots_manifest, "eval")
    vb_npz = Path(json.loads(dots_manifest.read_text())["voice_b_master"]["aligned_npz"])
    train_samples = dt_samples + dots_train
    print(
        f"[P0.2] Loaded {len(dt_samples)} DualTalk train + {len(dots_train)} dots train; "
        f"{len(dots_eval)} held-out eval sentences",
        flush=True,
    )

    ablations: list[dict[str, Any]] = []

    # (1) v3.live_motion heuristic
    print("[P0.2] Evaluating (1) v3.live_motion heuristic...", flush=True)
    ablations.append(_evaluate_live_motion_baseline(dots_eval))

    # (2) Existing FlashHead Pro baselines (b_77_512 & b_42_512)
    if flashhead_baseline_json.exists():
        fh = json.loads(flashhead_baseline_json.read_text())
        for fk in ("b_77_512", "b_42_512"):
            if fk in fh:
                v = fh[fk]
                ablations.append(
                    {
                        "name": f"(2) FlashHead Pro ({fk}, acausal 1.32s chunk)",
                        "lookahead_ms": 1120,
                        "use_phonemes": False,
                        "eval_scope": "Voice B master.wav only (offline video diffusion)",
                        "voice_b_open_exact": f"{v['open_exact_gt015']}/8",
                        "voice_b_open_pm40ms": f"{v['open_pm40ms_gt015']}/8",
                        "voice_b_open_pm80ms": f"{v['open_pm80ms_gt015']}/8",
                        "voice_b_exact_gaps": v["exact_gaps"],
                        "voice_b_pm40ms_gaps": v["pm40ms_min_gaps"],
                        "voice_b_audio_lip_lead_ms": v["audio_lip_lead_ms"],
                    }
                )

    # Train & evaluate System A ablations (0 ms, 40 ms curve, 80 ms PCM-only, 80 ms PCM+phonemes+10x loss)
    configs = [
        ("(3) System A 0 ms causal (PCM-only)", 0, False, 2.0, "sys_a_0ms_pcm.pt"),
        ("(3b) System A 40 ms causal (PCM-only)", 40, False, 2.0, "sys_a_40ms_pcm.pt"),
        ("(3c) System A 40 ms PCM+phonemes+10x", 40, True, 10.0, "sys_a_40ms_ph10x.pt"),
        ("(4) System A 80 ms PCM-only causal", 80, False, 2.0, "sys_a_80ms_pcm.pt"),
        (
            "(5) System A 80 ms PCM + committed phonemes + 10x asymmetric contact loss",
            80,
            True,
            10.0,
            "sys_a_80ms_ph10x.pt",
        ),
    ]

    trained_winner: CausalArticulatorNet | None = None
    for label, la_ms, use_ph, contact_w, ckpt_name in configs:
        print(f"[P0.2] Training {label}...", flush=True)
        model = train_articulator_ablation(
            train_samples,
            lookahead_ms=la_ms,
            use_phonemes=use_ph,
            asymmetric_contact_weight=contact_w,
            phoneme_dropout=0.15 if use_ph else 0.0,
            epochs=epochs,
            device=device,
        )
        torch.save(
            {
                "state_dict": model.state_dict(),
                "lookahead_ms": la_ms,
                "use_phonemes": use_ph,
                "asymmetric_contact_weight": contact_w,
            },
            out_dir / ckpt_name,
        )
        metrics = _evaluate_model_on_suite(label, model, dots_eval, vb_npz)
        ablations.append(metrics)
        print(
            f"  -> F1={metrics['closure_f1']:.4f} (pm40={metrics['closure_f1_pm40ms']:.4f}) "
            f"false_seal={metrics['false_seal_rate']:.4f} VoiceB={metrics['voice_b_open_exact']} "
            f"(pm40={metrics['voice_b_open_pm40ms']}) lead={metrics['audio_lip_lead_ms_mean']:+.1f}ms "
            f"lat={metrics['latency_cpu_ms']:.2f}ms CPU / {metrics['latency_gpu_ms']}ms GPU",
            flush=True,
        )
        if la_ms == 80 and use_ph and contact_w >= 10.0:
            trained_winner = model

    # Prefix-invariance counterfactual suffix-swap proof on Ablation (5)
    assert trained_winner is not None
    wav_a, sr_a = sf.read(dots_eval[0]["flac_path"], dtype="float32")
    wav_b, sr_b = sf.read(dots_eval[1]["flac_path"], dtype="float32")
    assert sr_a == sr_b
    cf = verify_prefix_invariance_counterfactual(
        trained_winner,
        wav_a,
        wav_b,
        int(sr_a),
        cutoff_s=min(1.60, min(len(wav_a), len(wav_b)) / float(sr_a) * 0.55),
        phoneme_a=dots_eval[0]["phoneme_oh"],
        phoneme_b=dots_eval[1]["phoneme_oh"],
    )
    print("[P0.2] Counterfactual prefix-invariance:", json.dumps(cf, indent=2), flush=True)

    # Hard Go check on Ablation (5)
    ab5 = [a for a in ablations if a["name"].startswith("(5)")][0]
    hard_go_checks = {
        "closure_f1_ge_0.90": ab5["closure_f1"] >= 0.90,
        "false_seal_le_0.05": ab5["false_seal_rate"] <= 0.05,
        "voice_b_0_of_8_open_exact": ab5["voice_b_open_exact"] == "0/8",
        "audio_lip_lead_ge_20ms": ab5["audio_lip_lead_ms_mean"] >= 20.0,
        "exact_zero_pre_80ms_counterfactual": cf["exact_zero_prefix_invariance"],
        "cpu_latency_lt_5ms": ab5["latency_cpu_ms"] < 5.0,
        "gpu_latency_lt_1ms": (ab5["latency_gpu_ms"] is None) or (ab5["latency_gpu_ms"] < 1.0),
    }

    report = {
        "gate": "P0.2",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "train_dualtalk_clips": len(dt_samples),
        "train_dots_utterances": len(dots_train),
        "eval_disjoint_sentences": len(dots_eval),
        "sealed_dualtalk_splits": ["test.zip", "ood.zip"],
        "ablations": ablations,
        "counterfactual_prefix_invariance": cf,
        "hard_go_criteria": hard_go_checks,
        "verdict": "GO" if all(hard_go_checks.values()) else "NO_GO",
    }
    report_path.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dualtalk-dir", type=Path, default=Path("v3/.local/stage1c/dualtalk_train"))
    p.add_argument("--dots-manifest", type=Path, default=Path("v3/artifacts/stage1c/dots_corpus_manifest.json"))
    p.add_argument(
        "--flashhead-baseline",
        type=Path,
        default=Path("v3/artifacts/stage1c/flashhead_voice_b_baseline.json"),
    )
    p.add_argument("--out-dir", type=Path, default=Path("v3/.local/stage1c/system_a_ckpts"))
    p.add_argument(
        "--report",
        type=Path,
        default=Path("v3/artifacts/stage1c/p02_articulation_report.json"),
    )
    p.add_argument("--epochs", type=int, default=28)
    args = p.parse_args()
    rep = run_p02_experiment(
        args.dualtalk_dir,
        args.dots_manifest,
        args.flashhead_baseline,
        args.out_dir,
        args.report,
        epochs=args.epochs,
    )
    print(json.dumps({"verdict": rep["verdict"], "hard_go_criteria": rep["hard_go_criteria"]}, indent=2))


if __name__ == "__main__":
    main()
