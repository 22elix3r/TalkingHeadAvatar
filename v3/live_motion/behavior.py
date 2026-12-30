"""Causal prosodic brow/cheek accents, non-periodic head posture, and continuous breathing.

Design properties:
- Phrase-level prosody: refractory-gated emphasis (at most one focus per phrase,
  never syllable bobbing) driving coupled brows, cheeks, and subtle head beats.
- Non-periodic posture: irregular-dwell stochastic posture waypoints plus
  Ornstein-Uhlenbeck continuous micro-sway, eye-led head follow, and subtle
  respiratory pitch coupling. Zero fixed-frequency sinusoidal idle loops.
- Continuous 2nd-order neck inertia and monotonic respiratory phase preserved
  across `interrupt()` and epoch-local `pts` resets.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .articulation import step_critically_damped
from .contracts import AcousticEvidence, AffectState, MotionConfig, TICK_DT_S


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x <= lo else (hi if x >= hi else x)


def _soft_limit(x: float, limit: float) -> float:
    if limit <= 1e-6:
        return 0.0
    return limit * math.tanh(x / limit)


def _step_ou(val: float, mean: float, tau_s: float, sigma: float, dt_s: float, rng: np.random.Generator) -> float:
    decay = math.exp(-dt_s / max(tau_s, 1e-3))
    noise_std = sigma * math.sqrt(max(0.0, 1.0 - decay * decay))
    return float(mean + (val - mean) * decay + noise_std * float(rng.standard_normal()))


@dataclass(frozen=True)
class BehaviorStepOutput:
    """Per-tick upper-face prosody, persistent Channel B affect, smooth head pose, and breathing."""

    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    brow_raise: float
    brow_furrow: float
    cheek: float
    spread_affect: float
    breath_phase_rad: float
    breath_amplitude: float
    phrase_pause: bool


class ProsodyAndPostureEngine:
    """Stateful causal prosody, non-periodic posture, head-neck physics, and breathing engine."""

    def __init__(self, config: MotionConfig, rng: np.random.Generator) -> None:
        self._cfg = config

        # Continuous head physical state (deg, deg/s) — preserved across interrupt()!
        self._yaw: float = 0.0
        self._yaw_vel: float = 0.0
        self._pitch: float = -0.2
        self._pitch_vel: float = 0.0
        self._roll: float = 0.0
        self._roll_vel: float = 0.0

        # Non-periodic posture anchor + OU micro-sway — preserved across interrupt()!
        self._anchor_yaw: float = float(rng.uniform(-1.2, 1.2))
        self._anchor_pitch: float = float(rng.uniform(-0.6, 0.5))
        self._anchor_roll: float = float(rng.uniform(-0.6, 0.6))
        self._anchor_dwell_s: float = float(rng.uniform(2.2, 4.8))
        self._ou_yaw: float = 0.0
        self._ou_pitch: float = 0.0
        self._ou_roll: float = 0.0

        # Continuous breathing state — preserved across interrupt() and pts resets!
        self._breath_phase_rad: float = float(rng.uniform(0.0, 2.0 * math.pi))
        self._breath_hz: float = float(config.breath_rate_hz_mean)
        self._breath_amp: float = 1.0
        self._breath_amp_ou: float = 1.0

        # Upper-face & Channel B persistent affect states — preserved across interrupt()!
        self._brow_raise: float = 0.0
        self._brow_raise_vel: float = 0.0
        self._brow_furrow: float = 0.0
        self._brow_furrow_vel: float = 0.0
        self._cheek: float = 0.03
        self._cheek_vel: float = 0.0
        self._spread_affect: float = float(config.rest_spread_level)
        self._spread_affect_vel: float = 0.0

        # Optional externally supplied conversational affect envelope (e.g. from duplex state S_t).
        self._ext_cheek_target: float | None = None
        self._ext_spread_affect_target: float | None = None
        self._ext_brow_raise_target: float | None = None
        self._affect_decay_remaining_s: float = 0.0

        # Ambient idle warmth (irregular, restrained, never periodic).
        self._idle_warmth_active: bool = False
        self._idle_warmth_level: float = 0.0
        self._idle_warmth_timer_s: float = float(rng.uniform(3.5, 8.0))
        self._ou_brow: float = 0.0

        # Speech phrase & prosodic accent state — cleared on interrupt()!
        self._in_phrase: bool = False
        self._quiet_elapsed_s: float = 1.0
        self._speech_elapsed_s: float = 0.0
        self._prom_baseline: float = 0.25
        self._accent_cooldown_s: float = 0.0
        self._accent_remaining_s: float = 0.0
        self._accent_brow_raise: float = 0.0
        self._accent_brow_furrow: float = 0.0
        self._accent_cheek: float = 0.0
        self._accent_yaw_deg: float = 0.0
        self._accent_pitch_deg: float = 0.0
        self._accent_roll_deg: float = 0.0

        # Brief attentive orienting cue after interrupt().
        self._orient_remaining_s: float = 0.0
        self._orient_brow_lift: float = 0.0

    @property
    def head_pose_deg(self) -> tuple[float, float, float]:
        return (self._yaw, self._pitch, self._roll)

    def set_affect(self, affect: AffectState | None) -> None:
        """Set or clear persistent Channel B affect targets (cheek, spread_affect, brow_raise)."""
        if affect is None:
            self._ext_cheek_target = None
            self._ext_spread_affect_target = None
            self._ext_brow_raise_target = None
            return
        self._ext_cheek_target = (
            None
            if affect.cheek is None
            else _clamp(float(affect.cheek), 0.0, self._cfg.max_affect_cheek)
        )
        self._ext_spread_affect_target = (
            None
            if affect.spread_affect is None
            else _clamp(float(affect.spread_affect), -0.35, self._cfg.max_affect_spread)
        )
        self._ext_brow_raise_target = (
            None
            if affect.brow_raise is None
            else _clamp(float(affect.brow_raise), -0.25, self._cfg.max_brow_raise)
        )
        self._affect_decay_remaining_s = 0.0

    def on_interrupt(self, rng: np.random.Generator) -> None:
        """Clear speech-coupled prosodic emphasis while preserving physical pose, smile inertia, and breath."""
        self._in_phrase = False
        self._quiet_elapsed_s = 1.0
        self._speech_elapsed_s = 0.0
        self._accent_cooldown_s = 0.35
        self._accent_remaining_s = 0.0
        self._accent_brow_raise = 0.0
        self._accent_brow_furrow = 0.0
        self._accent_cheek = 0.0
        self._accent_yaw_deg = 0.0
        self._accent_pitch_deg = 0.0
        self._accent_roll_deg = 0.0

        # Release any active speaking affect target cleanly so Channel B cheek and
        # spread_affect decay naturally over 280–450 ms instead of snapping blank.
        self._ext_cheek_target = None
        self._ext_spread_affect_target = None
        self._ext_brow_raise_target = None
        self._affect_decay_remaining_s = 0.70

        # Smoothly re-orient postural anchor toward attentive listening without jumping current pose.
        self._anchor_yaw = float(rng.uniform(-1.1, 1.1))
        self._anchor_pitch = float(rng.uniform(-0.8, 0.3))
        self._anchor_roll = float(rng.uniform(-0.7, 0.7))
        self._anchor_dwell_s = float(rng.uniform(2.0, 4.2))
        self._orient_remaining_s = 0.42
        self._orient_brow_lift = 0.16

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "yaw": self._yaw,
            "yaw_vel": self._yaw_vel,
            "pitch": self._pitch,
            "pitch_vel": self._pitch_vel,
            "roll": self._roll,
            "roll_vel": self._roll_vel,
            "anchor_yaw": self._anchor_yaw,
            "anchor_pitch": self._anchor_pitch,
            "anchor_roll": self._anchor_roll,
            "anchor_dwell_s": self._anchor_dwell_s,
            "ou_yaw": self._ou_yaw,
            "ou_pitch": self._ou_pitch,
            "ou_roll": self._ou_roll,
            "breath_phase_rad": self._breath_phase_rad,
            "breath_hz": self._breath_hz,
            "breath_amp": self._breath_amp,
            "breath_amp_ou": self._breath_amp_ou,
            "brow_raise": self._brow_raise,
            "brow_raise_vel": self._brow_raise_vel,
            "brow_furrow": self._brow_furrow,
            "brow_furrow_vel": self._brow_furrow_vel,
            "cheek": self._cheek,
            "cheek_vel": self._cheek_vel,
            "spread_affect": self._spread_affect,
            "spread_affect_vel": self._spread_affect_vel,
            "ext_cheek_target": self._ext_cheek_target,
            "ext_spread_affect_target": self._ext_spread_affect_target,
            "ext_brow_raise_target": self._ext_brow_raise_target,
            "affect_decay_remaining_s": self._affect_decay_remaining_s,
            "idle_warmth_active": self._idle_warmth_active,
            "idle_warmth_level": self._idle_warmth_level,
            "idle_warmth_timer_s": self._idle_warmth_timer_s,
            "ou_brow": self._ou_brow,
            "in_phrase": self._in_phrase,
            "quiet_elapsed_s": self._quiet_elapsed_s,
            "speech_elapsed_s": self._speech_elapsed_s,
            "prom_baseline": self._prom_baseline,
            "accent_cooldown_s": self._accent_cooldown_s,
            "accent_remaining_s": self._accent_remaining_s,
            "accent_brow_raise": self._accent_brow_raise,
            "accent_brow_furrow": self._accent_brow_furrow,
            "accent_cheek": self._accent_cheek,
            "accent_yaw_deg": self._accent_yaw_deg,
            "accent_pitch_deg": self._accent_pitch_deg,
            "accent_roll_deg": self._accent_roll_deg,
            "orient_remaining_s": self._orient_remaining_s,
            "orient_brow_lift": self._orient_brow_lift,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self._yaw = float(state["yaw"])
        self._yaw_vel = float(state["yaw_vel"])
        self._pitch = float(state["pitch"])
        self._pitch_vel = float(state["pitch_vel"])
        self._roll = float(state["roll"])
        self._roll_vel = float(state["roll_vel"])
        self._anchor_yaw = float(state["anchor_yaw"])
        self._anchor_pitch = float(state["anchor_pitch"])
        self._anchor_roll = float(state["anchor_roll"])
        self._anchor_dwell_s = float(state["anchor_dwell_s"])
        self._ou_yaw = float(state["ou_yaw"])
        self._ou_pitch = float(state["ou_pitch"])
        self._ou_roll = float(state["ou_roll"])
        self._breath_phase_rad = float(state["breath_phase_rad"])
        self._breath_hz = float(state["breath_hz"])
        self._breath_amp = float(state["breath_amp"])
        self._breath_amp_ou = float(state["breath_amp_ou"])
        self._brow_raise = float(state["brow_raise"])
        self._brow_raise_vel = float(state["brow_raise_vel"])
        self._brow_furrow = float(state["brow_furrow"])
        self._brow_furrow_vel = float(state["brow_furrow_vel"])
        self._cheek = float(state["cheek"])
        self._cheek_vel = float(state["cheek_vel"])
        self._spread_affect = float(state["spread_affect"])
        self._spread_affect_vel = float(state["spread_affect_vel"])
        ec = state["ext_cheek_target"]
        es = state["ext_spread_affect_target"]
        eb = state["ext_brow_raise_target"]
        self._ext_cheek_target = None if ec is None else float(ec)
        self._ext_spread_affect_target = None if es is None else float(es)
        self._ext_brow_raise_target = None if eb is None else float(eb)
        self._affect_decay_remaining_s = float(state["affect_decay_remaining_s"])
        self._idle_warmth_active = bool(state["idle_warmth_active"])
        self._idle_warmth_level = float(state["idle_warmth_level"])
        self._idle_warmth_timer_s = float(state["idle_warmth_timer_s"])
        self._ou_brow = float(state["ou_brow"])
        self._in_phrase = bool(state["in_phrase"])
        self._quiet_elapsed_s = float(state["quiet_elapsed_s"])
        self._speech_elapsed_s = float(state["speech_elapsed_s"])
        self._prom_baseline = float(state["prom_baseline"])
        self._accent_cooldown_s = float(state["accent_cooldown_s"])
        self._accent_remaining_s = float(state["accent_remaining_s"])
        self._accent_brow_raise = float(state["accent_brow_raise"])
        self._accent_brow_furrow = float(state["accent_brow_furrow"])
        self._accent_cheek = float(state["accent_cheek"])
        self._accent_yaw_deg = float(state["accent_yaw_deg"])
        self._accent_pitch_deg = float(state["accent_pitch_deg"])
        self._accent_roll_deg = float(state["accent_roll_deg"])
        self._orient_remaining_s = float(state["orient_remaining_s"])
        self._orient_brow_lift = float(state["orient_brow_lift"])

    def step(
        self,
        *,
        acoustic: AcousticEvidence,
        listening: bool,
        eye_lead_yaw_deg: float,
        eye_lead_pitch_deg: float,
        seal_level: float,
        rng: np.random.Generator,
    ) -> BehaviorStepOutput:
        """Advance prosody, posture, head-neck physics, and breathing by one 30 Hz tick."""
        cfg = self._cfg
        dt = TICK_DT_S

        # ---- 1. Continuous non-periodic breathing ----
        self._breath_hz = _clamp(
            _step_ou(self._breath_hz, cfg.breath_rate_hz_mean, tau_s=8.5, sigma=0.022, dt_s=dt, rng=rng),
            cfg.breath_rate_hz_min,
            cfg.breath_rate_hz_max,
        )
        self._breath_amp_ou = _clamp(
            _step_ou(self._breath_amp_ou, 1.0, tau_s=6.5, sigma=0.08, dt_s=dt, rng=rng),
            0.84,
            1.14,
        )
        speaking_breath_boost = 0.14 if (not listening and acoustic.speech_active) else 0.0
        tgt_breath_amp = _clamp(self._breath_amp_ou + speaking_breath_boost, 0.80, 1.32)
        self._breath_amp += (1.0 - math.exp(-dt / 0.45)) * (tgt_breath_amp - self._breath_amp)
        self._breath_phase_rad += 2.0 * math.pi * self._breath_hz * dt

        # ---- 2. Phrase tracking & refractory-gated prosodic accents ----
        self._accent_cooldown_s = max(0.0, self._accent_cooldown_s - dt)
        self._accent_remaining_s = max(0.0, self._accent_remaining_s - dt)
        self._orient_remaining_s = max(0.0, self._orient_remaining_s - dt)
        if self._accent_remaining_s <= 0.0:
            self._accent_brow_raise = 0.0
            self._accent_brow_furrow = 0.0
            self._accent_cheek = 0.0
            self._accent_yaw_deg = 0.0
            self._accent_pitch_deg = 0.0
            self._accent_roll_deg = 0.0

        phrase_pause = False
        if listening or not acoustic.speech_active:
            was_in_phrase = self._in_phrase
            self._quiet_elapsed_s = min(10.0, self._quiet_elapsed_s + dt)
            self._speech_elapsed_s = 0.0
            if self._quiet_elapsed_s >= 0.16:
                self._in_phrase = False
            if (not listening) and was_in_phrase and 0.14 <= self._quiet_elapsed_s <= 0.24:
                phrase_pause = True
        else:
            prev_quiet = self._quiet_elapsed_s
            self._quiet_elapsed_s = 0.0
            self._speech_elapsed_s += dt
            self._prom_baseline += 0.04 * (acoustic.vocalic_prominence - self._prom_baseline)

            phrase_onset = (not self._in_phrase) and prev_quiet >= 0.20
            self._in_phrase = True

            prom_excess = acoustic.vocalic_prominence - max(0.20, self._prom_baseline)
            pitch_rise = max(0.0, acoustic.f0_semitones)
            pitch_drop = max(0.0, -acoustic.f0_semitones)
            stress_score = _clamp(1.6 * max(0.0, prom_excess) + 0.16 * pitch_rise, 0.0, 1.0)

            if self._accent_cooldown_s <= 0.0 and (
                phrase_onset or stress_score >= 0.36 or (pitch_rise >= 1.8 and acoustic.vocalic_prominence >= 0.28)
            ):
                strength = 0.48 if phrase_onset else _clamp(0.45 + 0.55 * stress_score, 0.40, 1.0)
                self._accent_remaining_s = float(rng.uniform(0.32, 0.52))
                self._accent_cooldown_s = float(
                    rng.uniform(cfg.accent_refractory_min_s, cfg.accent_refractory_max_s)
                )
                # Rising pitch or phrase onset lifts brows; falling low focus adds mild knit.
                if pitch_drop >= 1.6 and not phrase_onset:
                    self._accent_brow_raise = 0.04 * strength
                    self._accent_brow_furrow = _clamp(0.14 * strength, 0.0, cfg.max_brow_furrow)
                else:
                    self._accent_brow_raise = _clamp(
                        (0.16 + 0.18 * strength + 0.03 * min(3.0, pitch_rise)),
                        0.0,
                        cfg.max_brow_raise,
                    )
                    self._accent_brow_furrow = 0.0
                self._accent_cheek = _clamp(0.10 + 0.14 * strength, 0.0, cfg.max_cheek)
                # Subtle single-focus phrase head accent (never repetitive syllable bobbing).
                self._accent_pitch_deg = float(rng.uniform(-1.1, 1.6) * strength)
                self._accent_yaw_deg = float(rng.uniform(-1.6, 1.6) * strength)
                self._accent_roll_deg = float(rng.uniform(-1.1, 1.1) * strength)

        # ---- 3. Non-periodic ambient upper-face life ----
        self._ou_brow = _clamp(_step_ou(self._ou_brow, 0.0, tau_s=4.5, sigma=0.025, dt_s=dt, rng=rng), -0.05, 0.07)
        self._idle_warmth_timer_s -= dt
        if self._idle_warmth_timer_s <= 0.0:
            if self._idle_warmth_active:
                self._idle_warmth_active = False
                self._idle_warmth_level = 0.0
                self._idle_warmth_timer_s = float(rng.uniform(5.5, 12.5))
            else:
                self._idle_warmth_active = True
                self._idle_warmth_level = float(rng.uniform(0.05, cfg.rest_cheek_max))
                self._idle_warmth_timer_s = float(rng.uniform(1.6, 3.2))

        orient_brow = self._orient_brow_lift if self._orient_remaining_s > 0.0 else 0.0
        ext_brow = 0.0 if self._ext_brow_raise_target is None else self._ext_brow_raise_target
        tgt_brow_raise = _clamp(
            self._ou_brow + self._accent_brow_raise + orient_brow + ext_brow,
            -0.25,
            cfg.max_brow_raise,
        )
        tgt_brow_furrow = _clamp(self._accent_brow_furrow, 0.0, cfg.max_brow_furrow)

        # Channel B persistent affect (cheek warmth & spread_affect):
        # - Autonomous prosody stays within restrained defaults (max_cheek=0.30, spread_affect=rest).
        # - Explicit conversational affect envelopes (e.g. broad smile cheek=0.65, spread_affect=0.50)
        #   drive smoothly up to max_affect_cheek / max_affect_spread and decay gracefully over
        #   280–450 ms (`affect_smile_decay_tau_s`) after interrupt() without snapping blank.
        self._affect_decay_remaining_s = max(0.0, self._affect_decay_remaining_s - dt)
        base_cheek = (0.025 + self._idle_warmth_level) if listening else 0.05
        seal_damp = 1.0 - 0.65 * _clamp((seal_level - 0.25) / 0.65, 0.0, 1.0)
        auto_cheek = _clamp((base_cheek + self._accent_cheek) * seal_damp, 0.0, cfg.max_cheek)
        if self._ext_cheek_target is not None:
            tgt_cheek = _clamp(max(auto_cheek, self._ext_cheek_target * seal_damp), 0.0, cfg.max_affect_cheek)
        else:
            tgt_cheek = auto_cheek

        if self._ext_spread_affect_target is not None:
            tgt_spread_affect = _clamp(self._ext_spread_affect_target, -0.35, cfg.max_affect_spread)
        else:
            tgt_spread_affect = float(cfg.rest_spread_level)

        tau_affect_cheek = (
            cfg.affect_smile_decay_tau_s
            if (self._affect_decay_remaining_s > 0.0 and tgt_cheek < self._cheek)
            else (cfg.affect_attack_tau_s if self._ext_cheek_target is not None else 0.20)
        )
        tau_affect_spread = (
            cfg.affect_smile_decay_tau_s
            if (self._affect_decay_remaining_s > 0.0 or tgt_spread_affect < self._spread_affect)
            else cfg.affect_attack_tau_s
        )

        self._brow_raise, self._brow_raise_vel = step_critically_damped(
            self._brow_raise, self._brow_raise_vel, tgt_brow_raise, 0.16, dt
        )
        self._brow_furrow, self._brow_furrow_vel = step_critically_damped(
            self._brow_furrow, self._brow_furrow_vel, tgt_brow_furrow, 0.18, dt
        )
        self._cheek, self._cheek_vel = step_critically_damped(
            self._cheek, self._cheek_vel, tgt_cheek, tau_affect_cheek, dt
        )
        self._spread_affect, self._spread_affect_vel = step_critically_damped(
            self._spread_affect, self._spread_affect_vel, tgt_spread_affect, tau_affect_spread, dt
        )
        self._cheek = _clamp(self._cheek, 0.0, cfg.max_affect_cheek)
        self._spread_affect = _clamp(self._spread_affect, -0.35, cfg.max_affect_spread)

        # ---- 4. Non-periodic posture drift + eye-led head + smooth neck physics ----
        self._anchor_dwell_s -= dt
        if self._anchor_dwell_s <= 0.0:
            if listening:
                y_span, p_span, r_span = cfg.idle_yaw_span_deg, cfg.idle_pitch_span_deg, cfg.idle_roll_span_deg
                self._anchor_dwell_s = float(rng.uniform(2.6, 6.2))
            else:
                y_span, p_span, r_span = cfg.speech_yaw_span_deg, cfg.speech_pitch_span_deg, cfg.speech_roll_span_deg
                self._anchor_dwell_s = float(rng.uniform(1.8, 4.4))
            # Sample a fresh non-repeating postural waypoint with gentle correlation to current pose.
            self._anchor_yaw = _clamp(0.30 * self._anchor_yaw + float(rng.uniform(-y_span, y_span)), -y_span, y_span)
            self._anchor_pitch = _clamp(
                0.25 * self._anchor_pitch + float(rng.uniform(-p_span, p_span)), -p_span, p_span
            )
            self._anchor_roll = _clamp(0.25 * self._anchor_roll + float(rng.uniform(-r_span, r_span)), -r_span, r_span)

        # Continuous-time OU postural micro-sway (broadband low-pass, never periodic sine wave).
        sway_scale = 0.65 if listening else 1.0
        self._ou_yaw = _clamp(
            _step_ou(self._ou_yaw, 0.0, tau_s=2.4, sigma=0.55 * sway_scale, dt_s=dt, rng=rng), -1.8, 1.8
        )
        self._ou_pitch = _clamp(
            _step_ou(self._ou_pitch, 0.0, tau_s=2.1, sigma=0.38 * sway_scale, dt_s=dt, rng=rng), -1.2, 1.2
        )
        self._ou_roll = _clamp(
            _step_ou(self._ou_roll, 0.0, tau_s=2.8, sigma=0.36 * sway_scale, dt_s=dt, rng=rng), -1.2, 1.2
        )

        # Subtle respiratory head-pitch coupling so head breathes naturally with the torso.
        breath_pitch_deg = -0.16 * self._breath_amp * math.cos(self._breath_phase_rad)

        pb = cfg.pose_bounds
        raw_yaw = self._anchor_yaw + self._ou_yaw + eye_lead_yaw_deg + self._accent_yaw_deg
        raw_pitch = self._anchor_pitch + self._ou_pitch + eye_lead_pitch_deg + self._accent_pitch_deg + breath_pitch_deg
        raw_roll = self._anchor_roll + self._ou_roll + 0.14 * eye_lead_yaw_deg + self._accent_roll_deg

        # Soft tanh headroom inside PoseBounds so head never clips harshly against a hard wall.
        yaw_lim = 0.88 * min(abs(pb.yaw_min), abs(pb.yaw_max))
        pitch_lim = 0.88 * min(abs(pb.pitch_min), abs(pb.pitch_max))
        roll_lim = 0.88 * min(abs(pb.roll_min), abs(pb.roll_max))
        tgt_yaw = _soft_limit(raw_yaw, yaw_lim)
        tgt_pitch = _soft_limit(raw_pitch, pitch_lim)
        tgt_roll = _soft_limit(raw_roll, roll_lim)

        # Critically damped neck spring preserves exact position & velocity continuity.
        self._yaw, self._yaw_vel = step_critically_damped(self._yaw, self._yaw_vel, tgt_yaw, 0.42, dt)
        self._pitch, self._pitch_vel = step_critically_damped(self._pitch, self._pitch_vel, tgt_pitch, 0.36, dt)
        self._roll, self._roll_vel = step_critically_damped(self._roll, self._roll_vel, tgt_roll, 0.46, dt)

        return BehaviorStepOutput(
            yaw_deg=float(self._yaw),
            pitch_deg=float(self._pitch),
            roll_deg=float(self._roll),
            brow_raise=float(self._brow_raise),
            brow_furrow=float(self._brow_furrow),
            cheek=float(self._cheek),
            spread_affect=float(self._spread_affect),
            breath_phase_rad=float(self._breath_phase_rad),
            breath_amplitude=float(self._breath_amp),
            phrase_pause=phrase_pause,
        )
