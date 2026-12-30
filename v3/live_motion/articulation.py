"""Causal 120 Hz physical oral articulator with carryover coarticulation and smooth interrupt settling."""

from __future__ import annotations

import math
from typing import Any, Sequence

from .acoustic import SubframeFeatures
from .contracts import MotionConfig, SUBFRAME_DT_S


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x <= lo else (hi if x >= hi else x)


def step_critically_damped(
    pos: float,
    vel: float,
    target: float,
    tau_s: float,
    dt_s: float,
) -> tuple[float, float]:
    """Advance a 2nd-order critically damped spring analytically (C1 smooth, unconditionally stable)."""
    omega = 2.0 / max(tau_s, 1e-3)
    e = math.exp(-omega * dt_s)
    dx = pos - target
    c1 = dx
    c2 = vel + omega * dx
    new_pos = target + (c1 + c2 * dt_s) * e
    new_vel = (c2 - omega * (c1 + c2 * dt_s)) * e
    return float(new_pos), float(new_vel)


class CausalArticulator:
    """Stateful physical oral articulator driven strictly by causal sub-frame acoustic evidence.

    Maintains separate mechanical inertia `(pos, vel)` for jaw, bilabial seal, lip spread,
    lip rounding, and labiodental contact. Preserves physical inertia across `interrupt()`
    while immediately clearing phonetic carryover and speech targets.
    """

    def __init__(self, config: MotionConfig) -> None:
        self._cfg = config

        # Physical articulator states (position, velocity) — preserved across interrupt()!
        # Channel A (120 Hz): phonetic articulation (`spread_pos` is `spread_phonetic` only;
        # affective smile width lives in Channel B `ProsodyAndPostureEngine`).
        self._jaw_pos: float = 0.0
        self._jaw_vel: float = 0.0
        self._seal_pos: float = float(config.rest_seal_level)
        self._seal_vel: float = 0.0
        self._spread_pos: float = 0.0
        self._spread_vel: float = 0.0
        self._round_pos: float = 0.0
        self._round_vel: float = 0.0
        self._labio_pos: float = 0.0
        self._labio_vel: float = 0.0

        # Phonetic & coarticulation state — cleared immediately on interrupt()!
        self._carry_round: float = 0.0
        self._carry_spread: float = 0.0
        self._silence_elapsed_s: float = 1.0
        self._interrupt_settling: bool = False

    def clear_phonetics(self) -> None:
        """Immediately clear phonetic memory & coarticulation carryover while preserving physical inertia."""
        self._carry_round = 0.0
        self._carry_spread = 0.0
        self._silence_elapsed_s = 1.0
        self._interrupt_settling = True

    @property
    def interrupt_settling(self) -> bool:
        return self._interrupt_settling

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "jaw_pos": self._jaw_pos,
            "jaw_vel": self._jaw_vel,
            "seal_pos": self._seal_pos,
            "seal_vel": self._seal_vel,
            "spread_pos": self._spread_pos,
            "spread_vel": self._spread_vel,
            "round_pos": self._round_pos,
            "round_vel": self._round_vel,
            "labio_pos": self._labio_pos,
            "labio_vel": self._labio_vel,
            "carry_round": self._carry_round,
            "carry_spread": self._carry_spread,
            "silence_elapsed_s": self._silence_elapsed_s,
            "interrupt_settling": self._interrupt_settling,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self._jaw_pos = float(state["jaw_pos"])
        self._jaw_vel = float(state["jaw_vel"])
        self._seal_pos = float(state["seal_pos"])
        self._seal_vel = float(state["seal_vel"])
        self._spread_pos = float(state["spread_pos"])
        self._spread_vel = float(state["spread_vel"])
        self._round_pos = float(state["round_pos"])
        self._round_vel = float(state["round_vel"])
        self._labio_pos = float(state["labio_pos"])
        self._labio_vel = float(state["labio_vel"])
        self._carry_round = float(state["carry_round"])
        self._carry_spread = float(state["carry_spread"])
        self._silence_elapsed_s = float(state["silence_elapsed_s"])
        self._interrupt_settling = bool(state["interrupt_settling"])

    def step_subframes(
        self,
        subframes: Sequence[SubframeFeatures],
        *,
        listening: bool,
    ) -> dict[str, float]:
        """Integrate physical oral articulators across 4 causal 8.33 ms sub-frames."""
        cfg = self._cfg
        dt = SUBFRAME_DT_S

        for sf in subframes:
            has_speech_cue = (not listening) and (
                sf.speech_active
                or sf.stop_occlusion > 0.15
                or sf.nasal_bilabial > 0.15
                or sf.labiodental_fric > 0.15
                or sf.sibilant_fric > 0.15
            )

            if listening or not has_speech_cue:
                self._silence_elapsed_s = min(5.0, self._silence_elapsed_s + dt)
                # Decay carryover coarticulation smoothly during pauses/listening.
                decay_r = math.exp(-dt / 0.055)
                decay_s = math.exp(-dt / 0.045)
                self._carry_round *= decay_r
                self._carry_spread *= decay_s
                if listening or self._interrupt_settling:
                    self._carry_round = 0.0
                    self._carry_spread = 0.0
            else:
                self._silence_elapsed_s = 0.0
                if self._interrupt_settling:
                    # Active new-epoch speech overrides interrupt settling cleanly.
                    self._interrupt_settling = False

                # Causal carryover coarticulation:
                # - Lip rounding persists softly across brief neutral consonants until
                #   actively unrounded by a spread vowel (/i/) or strong closure.
                round_decay = math.exp(-dt / 0.105)
                unround_factor = 1.0 - 0.65 * sf.vowel_spread - 0.40 * max(sf.nasal_bilabial, sf.stop_occlusion)
                self._carry_round = max(
                    sf.vowel_round,
                    self._carry_round * round_decay * max(0.0, unround_factor),
                )
                spread_decay = math.exp(-dt / 0.065)
                unspread_factor = 1.0 - 0.65 * sf.vowel_round - 0.55 * max(sf.nasal_bilabial, sf.stop_occlusion)
                self._carry_spread = max(
                    sf.vowel_spread,
                    self._carry_spread * spread_decay * max(0.0, unspread_factor),
                )

            if listening:
                # Strictly silent phonetic oral targets during listening (zero lip chatter).
                # Channel A cancels phonetic spread -> 0.0 while Channel B owns persistent smile width.
                # Rest lip seal engages gently as the jaw finishes closing so mid-vowel
                # interrupts never produce a sudden tick-0 jaw compression pop.
                tgt_jaw = 0.0
                tgt_round = 0.0
                tgt_labio = 0.0
                tgt_spread = 0.0
                jaw_open_gate = _clamp(self._jaw_pos / 0.25, 0.0, 1.0)
                tgt_seal = cfg.rest_seal_level * (1.0 - jaw_open_gate)
                tau_jaw = cfg.interrupt_settle_tau_s if self._interrupt_settling else cfg.jaw_release_tau_s
                tau_seal = 0.065
                tau_round = cfg.interrupt_settle_tau_s if self._interrupt_settling else cfg.round_release_tau_s
                tau_spread = cfg.interrupt_settle_tau_s if self._interrupt_settling else cfg.spread_release_tau_s
                tau_labio = cfg.interrupt_settle_tau_s if self._interrupt_settling else cfg.labio_release_tau_s
            else:
                # Smooth transition toward resting posture when speech pauses > 150 ms.
                rest_blend = _clamp((self._silence_elapsed_s - 0.12) / 0.16, 0.0, 1.0)

                # Bilabial / occlusion seal target (active contact vs calm resting closure).
                active_seal = max(sf.nasal_bilabial, sf.stop_occlusion) * cfg.max_seal_target
                rest_seal = cfg.rest_seal_level * rest_blend
                tgt_seal = max(active_seal, rest_seal)

                # Labiodental contact (/f, v/), suppressed by bilabial closure.
                tgt_labio = (
                    sf.labiodental_fric
                    * cfg.max_labiodental_target
                    * (1.0 - 0.85 * max(sf.nasal_bilabial, sf.stop_occlusion))
                    * (1.0 - rest_blend)
                )

                # Coarticulated rounding target (suppressed during strong seal or labiodental).
                closure_gate = _clamp(max(active_seal, 0.90 * tgt_labio), 0.0, 1.0)
                tgt_round = (
                    max(sf.vowel_round, 0.82 * self._carry_round)
                    * cfg.max_round_target
                    * (1.0 - 0.72 * closure_gate)
                    * (1.0 - 0.85 * sf.vowel_spread)
                    * (1.0 - rest_blend)
                )

                # Coarticulated phonetic spread target (Channel A): high for /i, e, ae/,
                # gentle narrow spread on /s/, subtle narrowing during strong rounding (/u/).
                raw_spread = (
                    max(sf.vowel_spread, 0.75 * self._carry_spread) * cfg.max_spread_target
                    + 0.22 * sf.sibilant_fric * (1.0 - sf.vowel_spread)
                )
                tgt_spread = (
                    raw_spread * (1.0 - 0.85 * closure_gate) * (1.0 - 0.90 * (tgt_round / max(0.1, cfg.max_round_target)))
                    - 0.12 * (tgt_round / max(0.1, cfg.max_round_target))
                ) * (1.0 - rest_blend)

                # Jaw opening target: driven by spectral vowel openness (F1), with narrow
                # articulation on sibilants (/s/ <= 0.13) and labiodentals (/f/ <= 0.10),
                # and strictly suppressed by active bilabial seal.
                sib_jaw = 0.11 * sf.sibilant_fric
                labio_jaw = 0.08 * sf.labiodental_fric
                vowel_jaw = sf.vowel_openness * cfg.max_jaw_target
                raw_jaw = max(vowel_jaw, sib_jaw, labio_jaw)
                # Ensure rounded high vowels (/u/) do not over-open the jaw.
                raw_jaw *= 1.0 - 0.22 * sf.vowel_round * (1.0 - sf.vowel_openness)
                tgt_jaw = raw_jaw * (1.0 - _clamp(active_seal * 1.10, 0.0, 1.0)) * (1.0 - rest_blend)

                tau_jaw = cfg.jaw_attack_tau_s if tgt_jaw > self._jaw_pos else cfg.jaw_release_tau_s
                tau_seal = cfg.seal_attack_tau_s if tgt_seal > self._seal_pos else cfg.seal_release_tau_s
                tau_spread = cfg.spread_attack_tau_s if tgt_spread > self._spread_pos else cfg.spread_release_tau_s
                tau_round = cfg.round_attack_tau_s if tgt_round > self._round_pos else cfg.round_release_tau_s
                tau_labio = cfg.labio_attack_tau_s if tgt_labio > self._labio_pos else cfg.labio_release_tau_s

            prev_jaw = self._jaw_pos
            self._jaw_pos, self._jaw_vel = step_critically_damped(
                self._jaw_pos, self._jaw_vel, tgt_jaw, tau_jaw, dt
            )
            if self._interrupt_settling and listening:
                # Cap mid-vowel interrupt jaw coast rate so per-frame |Δjaw| <= 0.12
                # while still settling monotonically within ~160–200 ms.
                max_drop = cfg.interrupt_jaw_max_vel_per_s * dt
                if prev_jaw - self._jaw_pos > max_drop:
                    self._jaw_pos = prev_jaw - max_drop
                    self._jaw_vel = -cfg.interrupt_jaw_max_vel_per_s
                elif self._jaw_pos > prev_jaw:
                    self._jaw_pos = prev_jaw
                    self._jaw_vel = min(0.0, self._jaw_vel)
            self._seal_pos, self._seal_vel = step_critically_damped(
                self._seal_pos, self._seal_vel, tgt_seal, tau_seal, dt
            )
            self._spread_pos, self._spread_vel = step_critically_damped(
                self._spread_pos, self._spread_vel, tgt_spread, tau_spread, dt
            )
            self._round_pos, self._round_vel = step_critically_damped(
                self._round_pos, self._round_vel, tgt_round, tau_round, dt
            )
            self._labio_pos, self._labio_vel = step_critically_damped(
                self._labio_pos, self._labio_vel, tgt_labio, tau_labio, dt
            )

            # Clamp physical positions to valid anatomical ranges (zeroing outward velocity at walls).
            self._jaw_pos = _clamp(self._jaw_pos, 0.0, 1.0)
            self._seal_pos = _clamp(self._seal_pos, 0.0, 1.0)
            self._spread_pos = _clamp(self._spread_pos, -0.6, 1.0)
            self._round_pos = _clamp(self._round_pos, 0.0, 1.0)
            self._labio_pos = _clamp(self._labio_pos, 0.0, 1.0)

            # Zero tiny residual floating-point tails during quiet listening/settled rest.
            if listening or self._silence_elapsed_s > 0.30:
                if self._jaw_pos < 2e-3 and abs(self._jaw_vel) < 0.05:
                    self._jaw_pos = 0.0
                    self._jaw_vel = 0.0
                if self._round_pos < 2e-3 and abs(self._round_vel) < 0.05:
                    self._round_pos = 0.0
                    self._round_vel = 0.0
                if self._labio_pos < 2e-3 and abs(self._labio_vel) < 0.05:
                    self._labio_pos = 0.0
                    self._labio_vel = 0.0
                if abs(self._spread_pos) < 2e-3 and abs(self._spread_vel) < 0.05:
                    self._spread_pos = 0.0
                    self._spread_vel = 0.0

            if (
                self._interrupt_settling
                and self._jaw_pos < 0.015
                and self._round_pos < 0.015
                and self._labio_pos < 0.015
            ):
                self._interrupt_settling = False

        return {
            "jaw": float(self._jaw_pos),
            "seal": float(self._seal_pos),
            "spread": float(self._spread_pos),
            "spread_phonetic": float(self._spread_pos),
            "round": float(self._round_pos),
            "labiodental": float(self._labio_pos),
        }
