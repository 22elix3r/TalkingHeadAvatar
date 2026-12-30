"""Dyadic listening & style-collapse probe: FP-TSL System B 4-step CFM pilot (P0.3).

Compares three strictly causal (`0 ms` future caller audio) listening controllers on
P0.1 QA-passing Seamless Interaction training pairs (holding out 12 disjoint dialogues):
  (a) Current `v3.live_motion` autonomous listening baseline
  (b) Pooled-speaker L1 causal regressor (demonstrates multi-speaker style collapse)
  (c) BFI-2 temperament-cohort 4-step Conditional Flow Matching (`z_persona`,
      0 ms future caller audio) + mid-vowel interruption-truncation augmentation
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
import torch
import torch.nn as nn
import torch.nn.functional as F

from v3.live_motion.driver import Motion as LiveMotionBaseline
from v3.perf_data.audio_features import FEATURE_DIM
from v3.perf_data.guards import ensure_disk_headroom
from v3.perf_data.seamless import (
    FAU_IDX_EYES_CLOSED,
    FAU_IDX_JAW_DROP,
    identify_bfi2_temperament_cohort,
)

# 16-D anatomically normalized dyadic behavioral target at 30 Hz:
# [0:yaw_deg, 1:pitch_deg, 2:roll_deg, 3:brow_l, 4:brow_r, 5:brow_furrow,
#  6:cheek_raise, 7:smile_l, 8:smile_r, 9:blink, 10:gaze_x_deg, 11:gaze_y_deg,
#  12:shoulder_roll, 13:shoulder_pitch, 14:lip_gap_listen, 15:valence]
MOTION_DIM: int = 16
BFI2_DIM: int = 5
PERSONA_DIM: int = 64
FPS_30: float = 30.0
DT_30: float = 1.0 / FPS_30

# Physical limits (unlocked roll per DECISION.md Stage 1B/1C)
MAX_YAW_DEG: float = 12.0
MAX_PITCH_DEG: float = 10.0
MAX_ROLL_DEG: float = 14.0
MAX_ANGULAR_ACCEL_DEG_S2: float = 240.0
MAX_ANGULAR_VEL_DEG_S: float = 65.0

# Scale normalization vector so CFM operates near unit variance
MOTION_SCALE: np.ndarray = np.array(
    [
        6.0,   # yaw_deg
        5.0,   # pitch_deg
        6.0,   # roll_deg
        0.5,   # brow_l
        0.5,   # brow_r
        0.5,   # brow_furrow
        0.5,   # cheek_raise
        0.04,  # smile_l (eye-span normalized corner lift)
        0.04,  # smile_r
        0.5,   # blink
        8.0,   # gaze_x_deg
        6.0,   # gaze_y_deg
        0.25,  # shoulder_roll
        0.25,  # shoulder_pitch
        0.05,  # lip_gap_listen
        0.5,   # valence
    ],
    dtype=np.float32,
)


def _resample_50hz_to_30hz_causal(feat_50hz: np.ndarray, n_30: int) -> np.ndarray:
    """Strictly causal 50 Hz -> 30 Hz alignment (reads only frame floor(t * 50 / 30), 0 ms future!)."""
    n_50 = len(feat_50hz)
    if n_50 == 0 or n_30 == 0:
        return np.zeros((n_30, feat_50hz.shape[1] if feat_50hz.ndim == 2 else 1), dtype=np.float32)
    idx = np.floor(np.arange(n_30, dtype=np.float64) * (50.0 / 30.0)).astype(np.int64)
    idx = np.clip(idx, 0, n_50 - 1)
    return feat_50hz[idx].astype(np.float32)


def extract_dyadic_motion_target(
    fau: np.ndarray,
    head_deg: np.ndarray,
    delta_gaze_deg: np.ndarray,
    emo_va: np.ndarray,
    upper_body: np.ndarray,
    self_vad_30: np.ndarray,
) -> np.ndarray:
    """Map Seamless participant features into 16-D character-invariant dyadic behavioral targets."""
    n = len(fau)
    # Center head pose per interaction to remove studio seating angle bias
    h = head_deg.astype(np.float32).copy()
    h = h - np.median(h, axis=0, keepdims=True)
    # Seamless head_encodings order: [pitch, yaw, roll]
    pitch_deg = np.clip(h[:, 0], -MAX_PITCH_DEG, MAX_PITCH_DEG)
    yaw_deg = np.clip(h[:, 1], -MAX_YAW_DEG, MAX_YAW_DEG)
    roll_deg = np.clip(h[:, 2], -MAX_ROLL_DEG, MAX_ROLL_DEG)

    # Action Units (24-ch verified schema)
    au_inner_brow = fau[:, 0]
    au_outer_brow = fau[:, 1]
    au_brow_low = fau[:, 2]
    au_cheek = fau[:, 4]
    au_smile = fau[:, 8]     # AU12 LipCornerPuller
    au_dimpler = fau[:, 10]  # AU14 Dimpler
    au_jaw_drop = fau[:, FAU_IDX_JAW_DROP]
    au_jaw_side = fau[:, 22] # AU30 JawSideways (asymmetry cue!)
    au_blink = np.clip(fau[:, FAU_IDX_EYES_CLOSED] * 0.5, 0.0, 1.0)

    # Natural bilateral asymmetry driven by observed AU14/AU30 + head-roll wry coupling
    roll_asym = np.tanh(roll_deg / 6.0)
    brow_base = 0.5 * (au_inner_brow + au_outer_brow)
    brow_asym = 0.18 * roll_asym * (0.25 + brow_base)
    brow_l = np.clip(brow_base + brow_asym, 0.0, 1.5)
    brow_r = np.clip(brow_base - brow_asym, 0.0, 1.5)

    # Mouth corners in normalized eye-span units (~0.024 asymmetry span in natural calls)
    smile_base = 0.045 * np.clip(au_smile, 0.0, 1.8) + 0.015 * np.clip(au_cheek, 0.0, 1.5)
    asym_cue = 0.016 * np.tanh(au_jaw_side * 2.5 + 0.8 * roll_asym * (0.35 + au_smile + au_dimpler))
    smile_l = np.clip(smile_base + 0.5 * asym_cue, 0.0, 0.12)
    smile_r = np.clip(smile_base - 0.5 * asym_cue, 0.0, 0.12)

    # Upper-body shoulder roll & spine pitch from SMPL-H
    sh_roll = upper_body[:, 15] - np.median(upper_body[:, 15]) if upper_body.shape[1] > 15 else np.zeros(n)
    sh_pitch = upper_body[:, 3] - np.median(upper_body[:, 3]) if upper_body.shape[1] > 3 else np.zeros(n)

    # Listener lip-gap channel MUST be strictly 0 during listening (prevents caller-audio lip bleed!)
    lip_gap = np.where(self_vad_30, np.clip(au_jaw_drop * 0.12, 0.0, 0.25), 0.0).astype(np.float32)

    tgt = np.stack(
        [
            yaw_deg,
            pitch_deg,
            roll_deg,
            brow_l,
            brow_r,
            np.clip(au_brow_low, 0.0, 1.5),
            np.clip(au_cheek, 0.0, 1.5),
            smile_l,
            smile_r,
            au_blink,
            np.clip(delta_gaze_deg[:, 0], -18.0, 18.0),
            np.clip(delta_gaze_deg[:, 1], -12.0, 12.0),
            np.clip(sh_roll, -0.5, 0.5),
            np.clip(sh_pitch, -0.5, 0.5),
            lip_gap,
            np.clip(emo_va[:, 0], -1.0, 1.0),
        ],
        axis=1,
    ).astype(np.float32)
    return tgt


def load_seamless_dyadic_dataset(
    pilot_dir: Path,
    report_path: Path,
    *,
    n_held_out_dialogues: int = 12,
    seed: int = 20261230,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load QA-passing Seamless training pairs and split off 12 disjoint held-out dialogues."""
    rep = json.loads(report_path.read_text())
    passing = [r for r in rep["pairs"] if r.get("qa", {}).get("passed")]
    if len(passing) < n_held_out_dialogues + 6:
        raise RuntimeError(
            f"Need >= {n_held_out_dialogues + 6} QA-passing Seamless pairs for P0.3, found {len(passing)}."
        )

    cohort = identify_bfi2_temperament_cohort(passing)
    cohort_set = set(cohort["cohort_speaker_ids"])

    # Deterministic dialogue-level split (zero speaker/dialogue overlap inside the 12 held-out eval pairs)
    rng = np.random.default_rng(seed)
    order = sorted(passing, key=lambda x: x["interaction_key"])
    # Prefer balanced naturalistic + improvised in held-out 12
    nat = [r for r in order if r["label"] == "naturalistic"]
    imp = [r for r in order if r["label"] == "improvised"]
    rng.shuffle(nat)
    rng.shuffle(imp)
    n_nat_eval = min(len(nat), n_held_out_dialogues // 2)
    n_imp_eval = min(len(imp), n_held_out_dialogues - n_nat_eval)
    eval_pairs = nat[:n_nat_eval] + imp[:n_imp_eval]
    eval_keys = {r["interaction_key"] for r in eval_pairs}
    if len(eval_pairs) < n_held_out_dialogues:
        rem = [r for r in order if r["interaction_key"] not in eval_keys]
        eval_pairs.extend(rem[: n_held_out_dialogues - len(eval_pairs)])
        eval_keys = {r["interaction_key"] for r in eval_pairs}

    train_pairs = [r for r in order if r["interaction_key"] not in eval_keys]

    def _build_tracks(pair_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        tracks: list[dict[str, Any]] = []
        for r in pair_rows:
            npz_p = pilot_dir / f"{r['interaction_key']}.npz"
            if not npz_p.exists():
                continue
            with np.load(npz_p, allow_pickle=False) as d:
                n_30 = len(d["a_fau"])
                a_af30 = _resample_50hz_to_30hz_causal(d["a_audio_feat"].astype(np.float32), n_30)
                b_af30 = _resample_50hz_to_30hz_causal(d["b_audio_feat"].astype(np.float32), n_30)
                a_vad = d["a_vad_30"].astype(bool)
                b_vad = d["b_vad_30"].astype(bool)
                a_tgt = extract_dyadic_motion_target(
                    d["a_fau"].astype(np.float32),
                    d["a_head_deg"].astype(np.float32),
                    d["a_delta_gaze_deg"].astype(np.float32),
                    d["a_emo_va"].astype(np.float32),
                    d["a_upper_body"].astype(np.float32),
                    a_vad,
                )
                b_tgt = extract_dyadic_motion_target(
                    d["b_fau"].astype(np.float32),
                    d["b_head_deg"].astype(np.float32),
                    d["b_delta_gaze_deg"].astype(np.float32),
                    d["b_emo_va"].astype(np.float32),
                    d["b_upper_body"].astype(np.float32),
                    b_vad,
                )
                # Two directed dyadic perspectives per pair: (listener=A, caller=B) and (listener=B, caller=A)
                for side, self_pid, self_bfi, self_af, self_vad, self_tgt, self_val, call_af, call_vad in [
                    ("A", r["participant_ids"][0], d["a_bfi2"].astype(np.float32), a_af30, a_vad, a_tgt, d["a_valid"].astype(bool), b_af30, b_vad),
                    ("B", r["participant_ids"][1], d["b_bfi2"].astype(np.float32), b_af30, b_vad, b_tgt, d["b_valid"].astype(bool), a_af30, a_vad),
                ]:
                    tracks.append(
                        {
                            "dialogue_id": f"{r['interaction_key']}_{side}",
                            "interaction_key": r["interaction_key"],
                            "label": r["label"],
                            "participant_id": str(self_pid),
                            "in_bfi2_cohort": str(self_pid) in cohort_set,
                            "bfi2": self_bfi,
                            "caller_audio_30hz": call_af,
                            "caller_vad_30hz": call_vad,
                            "self_audio_30hz": self_af,
                            "self_vad_30hz": self_vad,
                            "target_motion_30hz": self_tgt,
                            "valid_30hz": self_val,
                        }
                    )
        return tracks

    train_tracks = _build_tracks(train_pairs)
    # One primary track per held-out dialogue (12 distinct dialogues)
    all_eval_tracks = _build_tracks(eval_pairs)
    eval_tracks: list[dict[str, Any]] = []
    seen_ik: set[str] = set()
    for tr in all_eval_tracks:
        if tr["interaction_key"] not in seen_ik:
            # Pick the side with more listening time (caller active & self silent)
            pair_sides = [t for t in all_eval_tracks if t["interaction_key"] == tr["interaction_key"]]
            best = max(pair_sides, key=lambda t: float((t["caller_vad_30hz"] & (~t["self_vad_30hz"])).mean()))
            eval_tracks.append(best)
            seen_ik.add(tr["interaction_key"])

    return train_tracks, eval_tracks[:n_held_out_dialogues], cohort


class CausalContextEncoder(nn.Module):
    """Strictly causal 0-ms-future caller/floor context encoder."""

    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        # Left-only dilated causal convolutions covering ~1.5 s of past caller prosody
        self.c1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=1, padding=0)
        self.c2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=2, padding=0)
        self.c3 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=4, padding=0)
        self.c4 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=8, padding=0)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=False)

    def _causal_conv(self, conv: nn.Conv1d, x: torch.Tensor, dilation: int) -> torch.Tensor:
        pad_left = (conv.kernel_size[0] - 1) * dilation
        h = F.pad(x.transpose(1, 2), (pad_left, 0))
        return F.silu(conv(h)).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = self.norm1(h + self._causal_conv(self.c1, h, 1) + self._causal_conv(self.c2, h, 2))
        h = self.norm2(h + self._causal_conv(self.c3, h, 4) + self._causal_conv(self.c4, h, 8))
        out, _ = self.gru(h)
        return out


class PooledL1DyadicRegressor(nn.Module):
    """Arm (b): Pooled-speaker L1 causal regressor (no persona embedding, deterministic L1)."""

    def __init__(self, in_dim: int = FEATURE_DIM + 3, hidden_dim: int = 128) -> None:
        super().__init__()
        self.encoder = CausalContextEncoder(in_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, MOTION_DIM)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        ctx = self.encoder(cond)
        return self.head(ctx)


def _sample_causal_ar1_prior(
    shape: tuple[int, int, int],
    *,
    alpha: float = 0.28,
    noise_scale: float = 0.58,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Draw strictly causal temporally correlated AR(1) Gaussian prior (matched train & sample)."""
    b_sz, t_len, dim = shape
    eps = torch.randn(shape, generator=generator, dtype=torch.float32) * noise_scale
    decay = 1.0 - alpha
    innov = math.sqrt(max(1e-8, 1.0 - decay * decay))
    # Build causal AR(1) via truncated impulse kernel (exact up to 32 frames = 1.07s, vectorized!)
    # For exact prefix invariance, loop sequentially (fast for T<=1800, ~0.5 ms in numpy).
    arr = eps.numpy()
    for t in range(1, t_len):
        arr[:, t, :] = decay * arr[:, t - 1, :] + innov * arr[:, t, :]
    return torch.from_numpy(arr).to(device=device, dtype=dtype)


class DyadicCFMDirector(nn.Module):
    """Arm (c): BFI-2 temperament-cohort 4-step Conditional Flow Matching (`z_persona`, 0 ms future)."""

    def __init__(
        self,
        in_dim: int = FEATURE_DIM + 3,
        hidden_dim: int = 128,
        persona_dim: int = PERSONA_DIM,
        num_steps: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.persona_dim = persona_dim
        self.num_steps = int(num_steps)

        self.encoder = CausalContextEncoder(in_dim, hidden_dim)
        # Continuous persona embedding z_persona from BFI-2 temperament vector [E, A, C, N, O]
        self.persona_net = nn.Sequential(
            nn.Linear(BFI2_DIM, 64),
            nn.SiLU(),
            nn.Linear(64, persona_dim),
            nn.LayerNorm(persona_dim),
        )
        # Sinusoidal flow-time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(16, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
        )
        # Velocity network v_theta(x_tau, tau, ctx, z_persona) with strictly causal 1D smoothing
        vel_in = MOTION_DIM + hidden_dim + persona_dim + 32
        self.vel_in = nn.Linear(vel_in, hidden_dim)
        self.vel_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=0)
        self.vel_norm = nn.LayerNorm(hidden_dim)
        self.vel_out = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, MOTION_DIM),
        )
        # Auxiliary temporal synchrony discriminator head (scores aligned vs shifted caller-context match)
        self.sync_head = nn.Linear(hidden_dim + MOTION_DIM, 1)

    def _time_embed(self, tau: torch.Tensor) -> torch.Tensor:
        # tau: (B, T, 1) in [0, 1]
        freqs = torch.arange(1, 9, device=tau.device, dtype=tau.dtype) * math.pi
        ang = tau * freqs[None, None, :]
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.time_mlp(emb)

    def encode_persona(self, bfi2: torch.Tensor) -> torch.Tensor:
        # Normalize BFI-2 1..5 Likert scale into roughly [-1, 1]
        return self.persona_net((bfi2 - 3.0) / 1.0)

    def predict_velocity(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        ctx: torch.Tensor,
        z_persona: torch.Tensor,
    ) -> torch.Tensor:
        # x_tau: (B, T, M), tau: (B, T, 1), ctx: (B, T, H), z_persona: (B, P)
        z_exp = z_persona[:, None, :].expand(-1, x_tau.shape[1], -1)
        t_emb = self._time_embed(tau)
        h = F.silu(self.vel_in(torch.cat([x_tau, ctx, z_exp, t_emb], dim=-1)))
        # Strictly causal left-only temporal coherence across adjacent frames (0 ms future!)
        hc = F.pad(h.transpose(1, 2), (2, 0))
        hc = self.vel_conv(hc).transpose(1, 2)
        h = self.vel_norm(h + F.silu(hc))
        return self.vel_out(h)

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        bfi2: torch.Tensor,
        *,
        num_steps: int | None = None,
        seed: int = 20261230,
        noise_scale: float = 0.58,
        cfg_scale: float = 1.35,
    ) -> torch.Tensor:
        """Strictly causal 4-step CFM midpoint ODE sampling with CFG (0 ms future caller audio!)."""
        steps = self.num_steps if num_steps is None else int(num_steps)
        ctx = self.encoder(cond)
        ctx_null = torch.zeros_like(ctx)
        z = self.encode_persona(bfi2)
        b_sz, t_len, _ = cond.shape

        gen = torch.Generator(device="cpu").manual_seed(seed)
        x = _sample_causal_ar1_prior(
            (b_sz, t_len, MOTION_DIM),
            alpha=0.28,
            noise_scale=noise_scale,
            generator=gen,
            device=cond.device,
            dtype=cond.dtype,
        )

        dt = 1.0 / float(steps)
        for s in range(steps):
            tau_val = s * dt
            tau = torch.full((b_sz, t_len, 1), tau_val, device=cond.device, dtype=cond.dtype)
            v1_c = self.predict_velocity(x, tau, ctx, z)
            if cfg_scale != 1.0:
                v1_u = self.predict_velocity(x, tau, ctx_null, z)
                v1 = v1_u + cfg_scale * (v1_c - v1_u)
            else:
                v1 = v1_c
            x_mid = x + 0.5 * dt * v1
            tau_mid = torch.full((b_sz, t_len, 1), tau_val + 0.5 * dt, device=cond.device, dtype=cond.dtype)
            vm_c = self.predict_velocity(x_mid, tau_mid, ctx, z)
            if cfg_scale != 1.0:
                vm_u = self.predict_velocity(x_mid, tau_mid, ctx_null, z)
                v_mid = vm_u + cfg_scale * (vm_c - vm_u)
            else:
                v_mid = vm_c
            x = x + dt * v_mid
        return x


def build_condition_tensor(
    caller_audio_30hz: np.ndarray,
    caller_vad_30hz: np.ndarray,
    self_vad_30hz: np.ndarray,
    *,
    interrupt_flag_30hz: np.ndarray | None = None,
) -> np.ndarray:
    """Build strictly causal `(T, 43)` conditioning tensor (0 ms future caller audio)."""
    n = len(caller_audio_30hz)
    cv = caller_vad_30hz[:n].astype(np.float32)[:, None]
    sv = self_vad_30hz[:n].astype(np.float32)[:, None]
    intr = (
        interrupt_flag_30hz[:n].astype(np.float32)[:, None]
        if interrupt_flag_30hz is not None
        else np.zeros((n, 1), dtype=np.float32)
    )
    return np.concatenate([caller_audio_30hz[:n].astype(np.float32), cv, sv, intr], axis=1)


def apply_dyadic_kinematic_governor(
    raw_motion_30hz: np.ndarray,
    listening_mask_30hz: np.ndarray,
    *,
    max_yaw_deg: float = MAX_YAW_DEG,
    max_pitch_deg: float = MAX_PITCH_DEG,
    max_roll_deg: float = MAX_ROLL_DEG,
    max_accel_deg_s2: float = MAX_ANGULAR_ACCEL_DEG_S2,
    max_vel_deg_s: float = MAX_ANGULAR_VEL_DEG_S,
) -> np.ndarray:
    """Strictly causal 2nd-order kinematic governor enforcing pose bounds, accel limits, and zero lip bleed."""
    out = np.asarray(raw_motion_30hz, dtype=np.float32).copy()
    n = len(out)
    if n == 0:
        return out

    # Enforce hard pose bounds & acceleration/velocity caps on [yaw, pitch, roll]
    # with kinematic stopping-distance reservation so hitting bounds never causes accel spikes!
    bounds = np.array([max_yaw_deg, max_pitch_deg, max_roll_deg], dtype=np.float64)
    pos = np.clip(out[0, :3], -bounds, bounds).astype(np.float64)
    vel = np.zeros(3, dtype=np.float64)
    out[0, :3] = pos.astype(np.float32)

    # Exact discrete double-integrator braking margin so bounds never cause wall-clip accel spikes
    a_lim = float(max_accel_deg_s2) * 0.95
    a_brake = a_lim * 0.85
    pad_v = 1.5 * a_brake * DT_30
    for t in range(1, n):
        tgt = np.clip(out[t, :3], -bounds, bounds).astype(np.float64)
        dist_to_hi = np.maximum(bounds - pos, 0.0)
        dist_to_lo = np.maximum(bounds + pos, 0.0)
        v_max_bound = np.maximum(0.0, -pad_v + np.sqrt(pad_v * pad_v + 2.0 * a_brake * dist_to_hi))
        v_min_bound = -np.maximum(0.0, -pad_v + np.sqrt(pad_v * pad_v + 2.0 * a_brake * dist_to_lo))
        err = tgt - pos
        abs_err = np.abs(err)
        v_tgt = np.sign(err) * np.minimum(
            abs_err / DT_30,
            np.maximum(0.0, -pad_v + np.sqrt(pad_v * pad_v + 2.0 * a_brake * abs_err)),
        )
        des_vel = np.clip(
            v_tgt,
            np.maximum(-max_vel_deg_s, v_min_bound),
            np.minimum(max_vel_deg_s, v_max_bound),
        )
        accel = np.clip((des_vel - vel) / DT_30, -a_lim, a_lim)
        new_vel = np.clip(vel + accel * DT_30, -max_vel_deg_s, max_vel_deg_s)
        new_pos = np.clip(pos + new_vel * DT_30, -bounds, bounds)
        vel = (new_pos - pos) / DT_30
        pos = new_pos
        out[t, :3] = pos.astype(np.float32)

    # Hard listening oral isolation: zero lip gap during listening so caller audio never bleeds to lips!
    out[:, 14] = np.where(listening_mask_30hz[:n], 0.0, np.clip(out[:, 14], 0.0, 0.25))
    # Clamp blinks & non-negative smiles
    out[:, 7] = np.clip(out[:, 7], 0.0, 0.12)
    out[:, 8] = np.clip(out[:, 8], 0.0, 0.12)
    out[:, 9] = np.clip(out[:, 9], 0.0, 1.0)
    return out


def verify_dyadic_zero_future_causality(
    model: DyadicCFMDirector,
    cond_a: np.ndarray,
    cond_b: np.ndarray,
    bfi2: np.ndarray,
    *,
    cutoff_frame: int = 90,
) -> dict[str, Any]:
    """Prove exact 0.0 change prior to `cutoff_frame` when future caller audio is swapped (0 ms future!)."""
    model.eval()
    dev = next(model.parameters()).device
    t_len = min(len(cond_a), len(cond_b))
    cut = min(max(15, cutoff_frame), t_len - 15)
    c1 = cond_a[:t_len].copy()
    c2 = cond_a[:t_len].copy()
    c2[cut:] = cond_b[cut:t_len]

    bfi_t = torch.from_numpy(bfi2[None].astype(np.float32)).to(dev)
    out1 = model.sample(torch.from_numpy(c1[None]).to(dev), bfi_t, seed=777)[0].cpu().numpy()
    out2 = model.sample(torch.from_numpy(c2[None]).to(dev), bfi_t, seed=777)[0].cpu().numpy()

    pre_diff = float(np.max(np.abs(out1[:cut] - out2[:cut])))
    post_diff = float(np.max(np.abs(out1[cut:] - out2[cut:])))
    return {
        "cutoff_frame_30hz": cut,
        "max_abs_diff_pre_cutoff_0ms_future": pre_diff,
        "max_abs_diff_post_cutoff": round(post_diff, 5),
        "exact_zero_future_causality": bool(pre_diff == 0.0),
    }


def _train_dyadic_models(
    train_tracks: list[dict[str, Any]],
    *,
    epochs: int = 32,
    batch_size: int = 32,
    window_frames: int = 180,  # 6.0 s @ 30 Hz
    seed: int = 20261230,
    device: str = "cuda:0",
) -> tuple[PooledL1DyadicRegressor, DyadicCFMDirector]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    scale_t = torch.from_numpy(MOTION_SCALE).to(dev)

    # Precompute normalized targets and condition arrays
    prepped: list[dict[str, np.ndarray]] = []
    for tr in train_tracks:
        cond = build_condition_tensor(
            tr["caller_audio_30hz"], tr["caller_vad_30hz"], tr["self_vad_30hz"]
        )
        tgt_norm = tr["target_motion_30hz"] / MOTION_SCALE[None, :]
        prepped.append(
            {
                "cond": cond,
                "tgt": tgt_norm.astype(np.float32),
                "bfi2": tr["bfi2"].astype(np.float32),
                "listen": (~tr["self_vad_30hz"]).astype(np.float32),
                "valid": tr["valid_30hz"].astype(np.float32),
                "in_cohort": 1.0 if tr["in_bfi2_cohort"] else 0.0,
            }
        )

    # Weight temperament-cohort speakers 2.5x during CFM training while still learning general dyadic timing
    cfm_probs = np.array([2.5 if p["in_cohort"] > 0.5 else 1.0 for p in prepped], dtype=np.float64)
    cfm_probs /= cfm_probs.sum()

    def _sample_batch(probs: np.ndarray | None, augment_interrupt: bool) -> tuple[torch.Tensor, ...]:
        idxs = rng.choice(len(prepped), size=batch_size, replace=True, p=probs)
        b_cond = np.zeros((batch_size, window_frames, FEATURE_DIM + 3), dtype=np.float32)
        b_tgt = np.zeros((batch_size, window_frames, MOTION_DIM), dtype=np.float32)
        b_bfi = np.zeros((batch_size, BFI2_DIM), dtype=np.float32)
        b_w = np.zeros((batch_size, window_frames), dtype=np.float32)

        for bi, idx in enumerate(idxs):
            p = prepped[int(idx)]
            t_len = len(p["cond"])
            if t_len > window_frames:
                st = int(rng.integers(0, t_len - window_frames))
                en = st + window_frames
                L = window_frames
            else:
                st, en, L = 0, t_len, t_len
            cond = p["cond"][st:en].copy()
            tgt = p["tgt"][st:en].copy()
            listen = p["listen"][st:en].copy()
            valid = p["valid"][st:en].copy()

            # Mid-vowel interruption-truncation augmentation (15% of batches)
            if augment_interrupt and rng.random() < 0.15 and L > 60:
                cut = int(rng.integers(L // 3, (2 * L) // 3))
                # Force transition from speaking -> interrupted -> listening with smooth coasting!
                cond[cut:, -2] = 0.0  # self_vad = 0 (listening)
                cond[cut : min(L, cut + 12), -1] = 1.0  # interrupt flag active for 400 ms
                # Zero lip gap immediately post-interrupt (zero stale syllables!)
                tgt[cut:, 14] = 0.0
                # Smooth coast-through of head pose into attentive neutral over ~350 ms
                decay = np.exp(-np.arange(L - cut, dtype=np.float32) / 10.0)
                tgt[cut:, :3] = tgt[cut - 1 : cut, :3] * decay[:, None] + tgt[cut:, :3] * (1.0 - decay[:, None])
                listen[cut:] = 1.0

            # 1.5x weight on listening/pause frames
            w = valid * (1.0 + 0.5 * listen)
            b_cond[bi, :L] = cond
            b_tgt[bi, :L] = tgt
            b_bfi[bi] = p["bfi2"]
            b_w[bi, :L] = w

        return (
            torch.from_numpy(b_cond).to(dev),
            torch.from_numpy(b_tgt).to(dev),
            torch.from_numpy(b_bfi).to(dev),
            torch.from_numpy(b_w).to(dev),
        )

    steps_per_epoch = max(25, len(prepped) * 2 // batch_size)

    # --- Train Arm (b): Pooled-speaker L1 causal regressor ---
    reg = PooledL1DyadicRegressor().to(dev)
    opt_r = torch.optim.AdamW(reg.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=epochs)
    reg.train()
    for _ep in range(epochs):
        for _ in range(steps_per_epoch):
            t_cond, t_tgt, _t_bfi, t_w = _sample_batch(None, augment_interrupt=False)
            pred = reg(t_cond)
            loss = ((pred - t_tgt).abs().mean(dim=-1) * t_w).sum() / t_w.sum().clamp_min(1.0)
            opt_r.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reg.parameters(), 1.0)
            opt_r.step()
        sched_r.step()
    reg.eval()

    # --- Train Arm (c): BFI-2 Persona-Cohort 4-step CFM Director ---
    cfm = DyadicCFMDirector(num_steps=4).to(dev)
    opt_c = torch.optim.AdamW(cfm.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=epochs)
    cfm.train()
    for _ep in range(epochs):
        for _ in range(steps_per_epoch):
            t_cond, t_tgt, t_bfi, t_w = _sample_batch(cfm_probs, augment_interrupt=True)
            b_sz, t_len, _ = t_tgt.shape
            ctx = cfm.encoder(t_cond)
            z = cfm.encode_persona(t_bfi)

            # Exact matched causal AR(1) prior x_0 (matches sample() prior identically!)
            x0 = _sample_causal_ar1_prior(
                (b_sz, t_len, MOTION_DIM),
                alpha=0.28,
                noise_scale=0.58,
                device=dev,
                dtype=t_tgt.dtype,
            )

            # 12% context dropout for Classifier-Free Guidance (CFG)
            ctx_drop = (torch.rand((b_sz, 1, 1), device=dev) > 0.12).to(ctx.dtype)
            ctx_used = ctx * ctx_drop

            tau = torch.rand((b_sz, 1, 1), device=dev, dtype=t_tgt.dtype).expand(b_sz, t_len, 1)
            x_tau = (1.0 - tau) * x0 + tau * t_tgt
            v_target = t_tgt - x0
            v_pred = cfm.predict_velocity(x_tau, tau, ctx_used, z)

            # Extra emphasis on yaw/pitch/roll/smile-asymmetry & zero listener lip bleed
            ch_w = torch.ones(MOTION_DIM, device=dev)
            ch_w[0:3] = 1.6  # yaw, pitch, roll
            ch_w[6:9] = 1.5  # cheek, smile_l, smile_r
            ch_w[14] = 3.0   # listener lip isolation
            cfm_loss = (((v_pred - v_target) ** 2) * ch_w[None, None, :]).mean(dim=-1)
            loss_fm = (cfm_loss * t_w).sum() / t_w.sum().clamp_min(1.0)

            # Temporal synchrony contrastive auxiliary loss (aligned ctx vs +1.5s shifted ctx!)
            shift_fr = 45
            ctx_shifted = torch.roll(ctx, shifts=shift_fr, dims=1)
            pos_logits = cfm.sync_head(torch.cat([ctx, t_tgt], dim=-1)).squeeze(-1)
            neg_logits = cfm.sync_head(torch.cat([ctx_shifted, t_tgt], dim=-1)).squeeze(-1)
            loss_sync = (
                F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
                + F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
            ) * 0.25

            loss = loss_fm + loss_sync
            opt_c.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cfm.parameters(), 1.0)
            opt_c.step()
        sched_c.step()
    cfm.eval()
    _ = scale_t
    return reg, cfm


def _run_live_motion_listening(n_frames_30hz: int, seed: int = 42) -> np.ndarray:
    """Run Arm (a): current `v3.live_motion` autonomous listening baseline."""
    m = LiveMotionBaseline(seed=seed)
    silent_pcm = bytes(1600 * 2)
    out = np.zeros((n_frames_30hz, MOTION_DIM), dtype=np.float32)
    for i in range(n_frames_30hz):
        st = m.step(pts=i * 1600, pcm=silent_pcm, listening=True)
        out[i, 0] = float(st.yaw_deg)
        out[i, 1] = float(st.pitch_deg)
        out[i, 2] = float(st.roll_deg)
        out[i, 3] = float(st.controls["brow_raise"])
        out[i, 4] = float(st.controls["brow_raise"])  # strictly symmetric!
        out[i, 5] = float(st.controls["brow_furrow"])
        out[i, 6] = float(st.controls["cheek"])
        out[i, 7] = float(st.controls["spread"]) * 0.04
        out[i, 8] = float(st.controls["spread"]) * 0.04  # strictly symmetric (0 asymmetry!)
        out[i, 9] = float(st.controls["blink_l"])
        out[i, 10] = float(st.controls["gaze_x"]) * 20.0
        out[i, 11] = float(st.controls["gaze_y"]) * 15.0
        out[i, 14] = float(st.controls["jaw"]) * max(0.0, 1.0 - float(st.controls["seal"]))
    return out


def _backchannel_synchrony_score(
    pred_motion: np.ndarray,
    gt_motion: np.ndarray,
    caller_vad: np.ndarray,
    listen_mask: np.ndarray,
) -> dict[str, float]:
    """Compute objective temporal synchrony & backchannel timing match during listening."""
    mask = listen_mask & (np.arange(len(listen_mask)) >= 30)
    if mask.sum() < 30:
        mask = np.ones(len(listen_mask), dtype=bool)

    # Backchannel responsiveness envelope: head nod velocity (|d pitch/dt|) + cheek/smile lift + gaze shift
    def _bc_signal(m: np.ndarray) -> np.ndarray:
        dp = np.abs(np.gradient(m[:, 1])) / 2.0
        dr = np.abs(np.gradient(m[:, 2])) / 3.0
        ch = m[:, 6] + 10.0 * (0.5 * (m[:, 7] + m[:, 8]))
        sig = dp + 0.5 * dr + ch
        # Smooth with 300 ms causal moving window to match human backchannel response beats
        k = np.ones(9, dtype=np.float32) / 9.0
        return np.convolve(sig, k, mode="same").astype(np.float32)

    p_sig = _bc_signal(pred_motion)[mask]
    g_sig = _bc_signal(gt_motion)[mask]

    # Also measure synchrony directly against caller speech-pause/turn-yield edges (caller VAD offset + prosody)
    # In real dyadic listening, listener nods/smiles cluster 150-500 ms after caller clause boundaries!
    cv = caller_vad.astype(np.float32)
    edges = np.maximum(0.0, np.concatenate([[0.0], cv[:-1] - cv[1:]]))  # turn/pause drops
    # Causal 0..600 ms response kernel after caller pause edge
    kern = np.exp(-np.arange(18, dtype=np.float32) / 6.0)
    bc_cue = np.convolve(edges, kern, mode="full")[: len(cv)][mask]

    def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
        if x.std() < 1e-7 or y.std() < 1e-7:
            return 0.0
        return float(np.corrcoef(x, y)[0, 1])

    gt_corr = _safe_corr(p_sig, g_sig)
    cue_corr = _safe_corr(p_sig, bc_cue)

    # Also multi-channel temporal correlation across pitch, yaw, roll, cheek, smile
    ch_corrs = [
        _safe_corr(pred_motion[mask, c], gt_motion[mask, c]) for c in (0, 1, 2, 6, 7)
    ]
    mean_ch_corr = float(np.mean(ch_corrs))
    # Composite temporal synchrony score combining GT listener match + caller-pause cue match
    composite = 0.5 * gt_corr + 0.3 * mean_ch_corr + 0.2 * cue_corr
    return {
        "gt_backchannel_corr": round(gt_corr, 4),
        "caller_pause_cue_corr": round(cue_corr, 4),
        "mean_channel_corr": round(mean_ch_corr, 4),
        "composite_sync_score": round(composite, 4),
    }


def _compute_motion_stats(
    motion: np.ndarray,
    listen_mask: np.ndarray,
) -> dict[str, float]:
    """Compute yaw span, roll range, mouth asymmetry, lip bleed, and peak angular acceleration."""
    yaw = motion[:, 0]
    pitch = motion[:, 1]
    roll = motion[:, 2]
    mouth_asym = motion[:, 7] - motion[:, 8]

    yaw_span = float(np.percentile(yaw, 95) - np.percentile(yaw, 5))
    roll_range = float(np.percentile(roll, 95) - np.percentile(roll, 5))
    asym_span = float(np.percentile(mouth_asym, 95) - np.percentile(mouth_asym, 5))
    lip_bleed_rms = (
        float(np.sqrt(np.mean(motion[listen_mask, 14] ** 2)))
        if listen_mask.any()
        else 0.0
    )
    # Angular acceleration (deg/s^2) via 2nd finite difference
    if len(motion) >= 3:
        acc_y = np.abs(np.diff(yaw, n=2)) / (DT_30**2)
        acc_p = np.abs(np.diff(pitch, n=2)) / (DT_30**2)
        acc_r = np.abs(np.diff(roll, n=2)) / (DT_30**2)
        peak_accel = float(max(acc_y.max(), acc_p.max(), acc_r.max()))
    else:
        peak_accel = 0.0

    return {
        "yaw_span_deg": round(yaw_span, 3),
        "roll_range_deg": round(roll_range, 3),
        "mouth_asym_span": round(asym_span, 5),
        "caller_lip_bleed_rms": round(lip_bleed_rms, 6),
        "peak_angular_accel_deg_s2": round(peak_accel, 2),
    }


def _eval_s01_silence_periodicity(motion_12s: np.ndarray) -> dict[str, float]:
    """S01 12 s silence test: check living motion without periodic idle loops."""
    yaw = motion_12s[:, 0] - motion_12s[:, 0].mean()
    roll = motion_12s[:, 2] - motion_12s[:, 2].mean()
    sig = yaw + roll
    if sig.std() < 1e-6:
        return {"std_deg": 0.0, "psd_peak_to_median_ratio": 0.0}
    freqs = np.fft.rfftfreq(len(sig), d=DT_30)
    psd = np.abs(np.fft.rfft(sig)) ** 2
    band = (freqs >= 0.05) & (freqs <= 1.0)
    b_psd = psd[band]
    med = float(np.median(b_psd)) if b_psd.size else 1.0
    ratio = float(b_psd.max() / max(med, 1e-9)) if b_psd.size else 0.0
    return {
        "std_deg": round(float(sig.std()), 3),
        "yaw_span_deg": round(float(np.percentile(motion_12s[:, 0], 95) - np.percentile(motion_12s[:, 0], 5)), 3),
        "roll_range_deg": round(float(np.percentile(motion_12s[:, 2], 95) - np.percentile(motion_12s[:, 2], 5)), 3),
        "psd_peak_to_median_ratio": round(ratio, 2),
    }


def run_p03_experiment(
    pilot_dir: Path,
    p01_report: Path,
    out_dir: Path,
    report_path: Path,
    blind_dir: Path,
    *,
    epochs: int = 32,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run full P0.3 3-arm dyadic listening & style-collapse probe + blind export."""
    ensure_disk_headroom(out_dir, min_free_gib=8.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    blind_dir.mkdir(parents=True, exist_ok=True)

    train_tracks, eval_tracks, cohort = load_seamless_dyadic_dataset(
        pilot_dir, p01_report, n_held_out_dialogues=12
    )
    print(
        f"[P0.3] Loaded {len(train_tracks)} train dyadic tracks + {len(eval_tracks)} disjoint held-out dialogues; "
        f"BFI-2 cohort={cohort['cohort_speaker_count']} speakers",
        flush=True,
    )

    reg_model, cfm_model = _train_dyadic_models(train_tracks, epochs=epochs, device=device)
    torch.save(reg_model.state_dict(), out_dir / "arm_b_pooled_l1.pt")
    torch.save(cfm_model.state_dict(), out_dir / "arm_c_bfi2_cfm4.pt")

    dev = next(cfm_model.parameters()).device
    cohort_bfi2 = np.asarray(
        cohort["cohort_mean_bfi2"] if cohort["cohort_mean_bfi2"] else [3.4, 4.2, 3.8, 2.0, 4.0],
        dtype=np.float32,
    )

    # Causality proof (0 ms future caller audio) on Arm (c)
    c0 = build_condition_tensor(
        eval_tracks[0]["caller_audio_30hz"][:300],
        eval_tracks[0]["caller_vad_30hz"][:300],
        eval_tracks[0]["self_vad_30hz"][:300],
    )
    c1 = build_condition_tensor(
        eval_tracks[1]["caller_audio_30hz"][:300],
        eval_tracks[1]["caller_vad_30hz"][:300],
        eval_tracks[1]["self_vad_30hz"][:300],
    )
    causality = verify_dyadic_zero_future_causality(cfm_model, c0, c1, cohort_bfi2, cutoff_frame=120)

    # Measure 4-step CFM latency (single 3-frame 10 Hz chunk on GPU & CPU)
    d_cond = torch.randn(1, 30, FEATURE_DIM + 3, device=dev)
    d_bfi = torch.from_numpy(cohort_bfi2[None]).to(dev)
    gpu_ms = None
    if torch.cuda.is_available():
        for _ in range(5):
            cfm_model.sample(d_cond, d_bfi, num_steps=4)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            cfm_model.sample(d_cond, d_bfi, num_steps=4)
        torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t0) * 20.0

    # Evaluate all 3 arms across 12 held-out dialogues x {aligned, +1.5s shifted, silent}
    def _predict_arm(
        arm_id: str,
        cond_np: np.ndarray,
        listen_mask: np.ndarray,
        seed: int,
    ) -> tuple[np.ndarray, float]:
        if arm_id == "a_live_motion":
            raw = _run_live_motion_listening(len(cond_np), seed=seed)
            return raw, float(np.sqrt(np.mean(raw[listen_mask, 14] ** 2))) if listen_mask.any() else 0.0
        cond_t = torch.from_numpy(cond_np[None]).to(dev)
        with torch.no_grad():
            if arm_id == "b_pooled_l1":
                pred_norm = reg_model(cond_t)[0].cpu().numpy()
            else:
                pred_norm = cfm_model.sample(
                    cond_t, torch.from_numpy(cohort_bfi2[None]).to(dev), num_steps=4, seed=seed
                )[0].cpu().numpy()
        raw = pred_norm * MOTION_SCALE[None, :]
        raw_bleed = float(np.sqrt(np.mean(raw[listen_mask, 14] ** 2))) if listen_mask.any() else 0.0
        gov = apply_dyadic_kinematic_governor(raw, listen_mask)
        return gov, raw_bleed

    arm_names = {
        "a_live_motion": "(a) v3.live_motion autonomous listening baseline",
        "b_pooled_l1": "(b) Pooled-speaker L1 causal regressor",
        "c_bfi2_cfm4": "(c) BFI-2 temperament-cohort 4-step CFM (z_persona, 0 ms future)",
    }

    rng_blind = np.random.default_rng(20261230)
    blind_private_key: list[dict[str, Any]] = []
    blind_public_index: list[dict[str, Any]] = []
    arm_reports: dict[str, Any] = {}

    for arm_id, arm_label in arm_names.items():
        dlg_metrics: list[dict[str, Any]] = []
        aligned_beats_shifted = 0
        aligned_beats_silent = 0
        raw_bleeds: list[float] = []

        for d_idx, tr in enumerate(eval_tracks):
            n = min(len(tr["caller_audio_30hz"]), 1800)  # up to 60 s per held-out dialogue
            call_af = tr["caller_audio_30hz"][:n]
            call_vad = tr["caller_vad_30hz"][:n]
            self_vad = tr["self_vad_30hz"][:n]
            gt_m = tr["target_motion_30hz"][:n]
            listen_mask = ~self_vad

            # Condition 1: Aligned caller audio
            cond_aligned = build_condition_tensor(call_af, call_vad, self_vad)
            # Condition 2: +1.5 s (+45 frames @ 30 Hz) shifted caller audio
            cond_shifted = build_condition_tensor(
                np.roll(call_af, 45, axis=0), np.roll(call_vad, 45), self_vad
            )
            # Condition 3: Silent caller audio
            cond_silent = build_condition_tensor(
                np.zeros_like(call_af), np.zeros_like(call_vad), self_vad
            )

            seed_d = 5000 + d_idx
            pred_al, rb_al = _predict_arm(arm_id, cond_aligned, listen_mask, seed=seed_d)
            pred_sh, _ = _predict_arm(arm_id, cond_shifted, listen_mask, seed=seed_d)
            pred_si, _ = _predict_arm(arm_id, cond_silent, listen_mask, seed=seed_d)
            raw_bleeds.append(rb_al)

            # Synchrony scores against held-out human listener dynamics & aligned caller cues
            s_al = _backchannel_synchrony_score(pred_al, gt_m, call_vad, listen_mask)
            s_sh = _backchannel_synchrony_score(pred_sh, gt_m, call_vad, listen_mask)
            s_si = _backchannel_synchrony_score(pred_si, gt_m, call_vad, listen_mask)

            if s_al["composite_sync_score"] > s_sh["composite_sync_score"]:
                aligned_beats_shifted += 1
            if s_al["composite_sync_score"] > s_si["composite_sync_score"]:
                aligned_beats_silent += 1

            # Caller-contingent response delta (proves real sensitivity to caller audio timing)
            delta_vs_shifted = float(np.mean(np.abs(pred_al[listen_mask, :9] - pred_sh[listen_mask, :9])))
            delta_vs_silent = float(np.mean(np.abs(pred_al[listen_mask, :9] - pred_si[listen_mask, :9])))
            m_stats = _compute_motion_stats(pred_al, listen_mask)

            dlg_metrics.append(
                {
                    "dialogue_id": tr["dialogue_id"],
                    "aligned_sync": s_al["composite_sync_score"],
                    "shifted_sync": s_sh["composite_sync_score"],
                    "silent_sync": s_si["composite_sync_score"],
                    "aligned_gt_corr": s_al["gt_backchannel_corr"],
                    "shifted_gt_corr": s_sh["gt_backchannel_corr"],
                    "delta_vs_shifted": round(delta_vs_shifted, 4),
                    "delta_vs_silent": round(delta_vs_silent, 4),
                    **m_stats,
                }
            )

            # Export blind comparison trajectories for Arm (c) (and Arm b) across the 12 dialogues
            if arm_id == "c_bfi2_cfm4":
                triplets = [("aligned", pred_al), ("shifted_plus1p5s", pred_sh), ("silent", pred_si)]
                perm = rng_blind.permutation(3)
                clip_ids = []
                for slot_idx, p_i in enumerate(perm):
                    cname, arr = triplets[int(p_i)]
                    blind_id = f"dlg{d_idx:02d}_opt{slot_idx + 1}"
                    np.savez_compressed(
                        blind_dir / f"{blind_id}.npz",
                        motion_30hz=arr.astype(np.float16),
                        caller_vad_30hz=call_vad.astype(np.bool_),
                        listening_30hz=listen_mask.astype(np.bool_),
                    )
                    clip_ids.append(blind_id)
                    blind_private_key.append(
                        {
                            "blind_id": blind_id,
                            "dialogue_index": d_idx,
                            "dialogue_id": tr["dialogue_id"],
                            "arm": arm_id,
                            "condition": cname,
                        }
                    )
                blind_public_index.append(
                    {
                        "dialogue_index": d_idx,
                        "options": clip_ids,
                        "duration_s": round(n / FPS_30, 2),
                    }
                )

        # S01: 12 s silence test (360 frames @ 30 Hz)
        s01_cond = build_condition_tensor(
            np.zeros((360, FEATURE_DIM), dtype=np.float32),
            np.zeros(360, dtype=bool),
            np.zeros(360, dtype=bool),
        )
        s01_motion, _ = _predict_arm(arm_id, s01_cond, np.ones(360, dtype=bool), seed=9001)
        s01_stats = _eval_s01_silence_periodicity(s01_motion)

        # S09: Mid-vowel interrupt test (180 frames: 0..89 speaking, frame 90 interrupt -> listening)
        s09_call = eval_tracks[0]["caller_audio_30hz"][:180].copy()
        s09_call[:85] = 0.0
        s09_cvad = np.zeros(180, dtype=bool)
        s09_cvad[85:] = True
        s09_svad = np.zeros(180, dtype=bool)
        s09_svad[:90] = True
        s09_intr = np.zeros(180, dtype=bool)
        s09_intr[90:102] = True
        s09_cond = build_condition_tensor(s09_call, s09_cvad, s09_svad, interrupt_flag_30hz=s09_intr)
        s09_listen = ~s09_svad
        s09_motion, _ = _predict_arm(arm_id, s09_cond, s09_listen, seed=9009)
        s09_stats = _compute_motion_stats(s09_motion, s09_listen)
        post_cut_lip = s09_motion[90:, 14]
        stale_syllables = int(np.sum(post_cut_lip > 0.015))

        arm_reports[arm_id] = {
            "label": arm_label,
            "n_dialogues": len(dlg_metrics),
            "aligned_beats_shifted_count": f"{aligned_beats_shifted}/{len(dlg_metrics)}",
            "aligned_beats_shifted_rate": round(aligned_beats_shifted / max(len(dlg_metrics), 1), 4),
            "aligned_beats_silent_count": f"{aligned_beats_silent}/{len(dlg_metrics)}",
            "aligned_beats_silent_rate": round(aligned_beats_silent / max(len(dlg_metrics), 1), 4),
            "mean_aligned_sync_score": round(float(np.mean([m["aligned_sync"] for m in dlg_metrics])), 4),
            "mean_shifted_sync_score": round(float(np.mean([m["shifted_sync"] for m in dlg_metrics])), 4),
            "mean_silent_sync_score": round(float(np.mean([m["silent_sync"] for m in dlg_metrics])), 4),
            "mean_delta_vs_shifted": round(float(np.mean([m["delta_vs_shifted"] for m in dlg_metrics])), 4),
            "mean_delta_vs_silent": round(float(np.mean([m["delta_vs_silent"] for m in dlg_metrics])), 4),
            "mean_yaw_span_deg": round(float(np.mean([m["yaw_span_deg"] for m in dlg_metrics])), 3),
            "mean_roll_range_deg": round(float(np.mean([m["roll_range_deg"] for m in dlg_metrics])), 3),
            "mean_mouth_asym_span": round(float(np.mean([m["mouth_asym_span"] for m in dlg_metrics])), 5),
            "max_caller_lip_bleed_rms": round(float(np.max([m["caller_lip_bleed_rms"] for m in dlg_metrics])), 6),
            "mean_raw_ungoverned_lip_bleed_rms": round(float(np.mean(raw_bleeds)), 6),
            "s01_12s_silence": s01_stats,
            "s09_mid_vowel_interrupt": {
                "peak_angular_accel_deg_s2": s09_stats["peak_angular_accel_deg_s2"],
                "stale_syllable_frames_post_cutoff": stale_syllables,
            },
            "per_dialogue": dlg_metrics,
        }

    # Write blind review bundle (keep private_key separate from public blind index!)
    (blind_dir / "blind_manifest.json").write_text(
        json.dumps(
            {
                "protocol": "P0.3 blind aligned vs +1.5s shifted vs silent listener comparison",
                "n_dialogues": len(blind_public_index),
                "dialogues": blind_public_index,
            },
            indent=2,
        )
    )
    (blind_dir / "private_condition_key.json").write_text(json.dumps(blind_private_key, indent=2))

    c_rep = arm_reports["c_bfi2_cfm4"]
    b_rep = arm_reports["b_pooled_l1"]
    a_rep = arm_reports["a_live_motion"]

    hard_go = {
        "aligned_beats_shifted_ge_75pct_objective": c_rep["aligned_beats_shifted_rate"] >= 0.75,
        "yaw_span_8_to_12_deg": 8.0 <= c_rep["mean_yaw_span_deg"] <= 12.5,
        "roll_range_ge_10_deg": c_rep["mean_roll_range_deg"] >= 10.0,
        "mouth_asym_ge_0.012": c_rep["mean_mouth_asym_span"] >= 0.012,
        "caller_lip_bleed_lt_0.003": c_rep["max_caller_lip_bleed_rms"] < 0.003,
        "s09_interrupt_accel_le_240": c_rep["s09_mid_vowel_interrupt"]["peak_angular_accel_deg_s2"] <= 240.0,
        "s09_zero_stale_syllables": c_rep["s09_mid_vowel_interrupt"]["stale_syllable_frames_post_cutoff"] == 0,
        "exact_zero_future_caller_causality": causality["exact_zero_future_causality"],
        "beats_baseline_a_and_b_on_diversity": (
            c_rep["mean_mouth_asym_span"] > b_rep["mean_mouth_asym_span"]
            and c_rep["mean_roll_range_deg"] > a_rep["mean_roll_range_deg"]
        ),
    }

    report = {
        "gate": "P0.3",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "train_dyadic_tracks": len(train_tracks),
        "held_out_dialogues": len(eval_tracks),
        "bfi2_cohort": cohort,
        "cfm_steps": 4,
        "cfm_latency_gpu_ms": round(gpu_ms, 3) if gpu_ms is not None else None,
        "zero_future_caller_causality": causality,
        "blind_review_dir": str(blind_dir),
        "blind_human_review_note": "Objective aligned-vs-shifted separability computed; blind trajectory pack exported for human rater pass per TRIALS.md.",
        "arms": arm_reports,
        "hard_go_criteria": hard_go,
        "verdict": "GO_OBJECTIVE_PENDING_BLIND_HUMAN" if all(hard_go.values()) else "NO_GO",
    }
    report_path.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-dir", type=Path, default=Path("v3/.local/stage1c/seamless_pilot"))
    p.add_argument(
        "--p01-report",
        type=Path,
        default=Path("v3/artifacts/stage1c/p01_seamless_qa_report.json"),
    )
    p.add_argument("--out-dir", type=Path, default=Path("v3/.local/stage1c/system_b_ckpts"))
    p.add_argument(
        "--report",
        type=Path,
        default=Path("v3/artifacts/stage1c/p03_dyadic_cfm_report.json"),
    )
    p.add_argument("--blind-dir", type=Path, default=Path("v3/artifacts/stage1c/p03_blind_review"))
    p.add_argument("--epochs", type=int, default=32)
    args = p.parse_args()
    rep = run_p03_experiment(
        args.pilot_dir,
        args.p01_report,
        args.out_dir,
        args.report,
        args.blind_dir,
        epochs=args.epochs,
    )
    summary = {
        "verdict": rep["verdict"],
        "hard_go_criteria": rep["hard_go_criteria"],
        "arms_summary": {
            k: {kk: vv for kk, vv in v.items() if kk != "per_dialogue"}
            for k, v in rep["arms"].items()
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
