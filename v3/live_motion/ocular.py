"""Persistent binocular gaze and physiological eyelid/blink engine for v3.live_motion.

Design properties:
- Maintains a persistent 3D camera-space binocular fixation target and transforms it
  into head-local left/right eye rays, version, and vergence (VOR counter-tracking).
- Uses C2 minimum-jerk main-sequence saccades (no low-pass smearing across saccades).
- Preserves the underlying 3D fixation target cleanly across blink occlusion.
- Models natural asymmetric physiological blinks (fast close, brief closed dwell,
  softer reopen) with irregular non-periodic inter-blink intervals.
- Preserves full physical lid phase, lid velocity, gaze fixation, vergence, and active
  saccades across `interrupt()` and epoch-local `pts` resets.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .contracts import MotionConfig, TICK_DT_S

_MAX_GAZE_YAW_RAD: float = math.radians(26.0)
_MAX_GAZE_PITCH_RAD: float = math.radians(20.0)


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x <= lo else (hi if x >= hi else x)


def _minimum_jerk(u: float) -> tuple[float, float]:
    t = _clamp(u, 0.0, 1.0)
    t2 = t * t
    t3 = t2 * t
    s = 10.0 * t3 - 15.0 * t3 * t + 6.0 * t3 * t2
    ds = 30.0 * t2 * (1.0 - t) * (1.0 - t)
    return s, ds


def _ease_cosine(u: float) -> float:
    t = _clamp(u, 0.0, 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * t)


def _rotate_camera_to_head(
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
) -> tuple[float, float, float]:
    """Transform camera-space 3D fixation vector into V3 head-local coordinates.

    V3 sign convention (v3/character/manifest.json & v3/ocular/contracts.py):
      +X: subject's anatomical left / camera-right
      +Y: upward
      +Z: forward toward camera
      yaw_deg > 0: head turns toward +X (camera-right)
      pitch_deg > 0: chin pitches down (rotates +Z toward -Y)
      roll_deg > 0: clockwise tilt in image (+Y tilts toward +X)
    """
    # Inverse yaw (-yaw around +Y)
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    x1 = cy * x - sy * z
    y1 = y
    z1 = sy * x + cy * z

    # Inverse pitch (-pitch around +X; +pitch tilts +Z down to -Y)
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    x2 = x1
    y2 = cp * y1 + sp * z1
    z2 = -sp * y1 + cp * z1

    # Inverse roll (-roll around +Z)
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    x3 = cr * x2 - sr * y2
    y3 = sr * x2 + cr * y2
    z3 = z2
    return x3, y3, max(0.15, z3)


@dataclass(frozen=True)
class OcularStepOutput:
    """Per-tick ocular control output + delayed eye-led head suggestion + diagnostics."""

    blink_l: float
    blink_r: float
    squint: float
    gaze_x: float
    gaze_y: float
    eye_lead_yaw_deg: float
    eye_lead_pitch_deg: float
    lid_phase: str
    blink_phase: float
    gaze_phase: str
    fixation_camera_m: tuple[float, float, float]
    version_yaw_rad: float
    version_pitch_rad: float
    vergence_rad: float
    left_gaze_yaw_rad: float
    right_gaze_yaw_rad: float


class BinocularOcularEngine:
    """Stateful binocular gaze & natural blink controller with full snapshot/restore."""

    def __init__(self, config: MotionConfig, rng: np.random.Generator) -> None:
        self._cfg = config

        # Eyelid physical state machine: "open", "closing", "closed", "reopening".
        self._lid_phase: str = "open"
        self._lid_phase_elapsed_s: float = 0.0
        self._blink_l: float = 0.0
        self._blink_r: float = 0.0
        self._blink_l_vel: float = 0.0
        self._blink_r_vel: float = 0.0
        self._blink_start_l: float = 0.0
        self._blink_start_r: float = 0.0
        self._blink_peak: float = 0.96
        self._blink_asym: float = 0.0
        self._blink_close_s: float = float(config.blink_close_s)
        self._blink_dwell_s: float = float(config.blink_closed_dwell_s)
        self._blink_reopen_s: float = float(config.blink_reopen_s)
        self._time_since_blink_s: float = 0.0
        self._next_blink_in_s: float = self._sample_ibi(rng, initial=True)

        # Persistent camera-space 3D binocular fixation state (meters).
        dist = float(config.fixation_distance_m)
        self._fix_cam_x: float = 0.0
        self._fix_cam_y: float = 0.0
        self._fix_cam_z: float = dist
        self._gaze_phase: str = "fixation"
        self._looking_away: bool = False
        self._fix_dwell_remaining_s: float = float(rng.uniform(1.4, 2.8))
        self._aversion_cooldown_s: float = float(rng.uniform(3.0, 5.5))
        self._pending_return_to_caller_s: float | None = None

        # Active C2 minimum-jerk saccade state in camera space.
        self._saccade_active: bool = False
        self._sacc_start_x: float = 0.0
        self._sacc_start_y: float = 0.0
        self._sacc_start_z: float = dist
        self._sacc_target_x: float = 0.0
        self._sacc_target_y: float = 0.0
        self._sacc_target_z: float = dist
        self._sacc_elapsed_s: float = 0.0
        self._sacc_duration_s: float = 0.055

        # Causal eye-leads-head FIFO delay queue (4 ticks = 133 ms eye lead).
        self._eye_lead_queue: deque[tuple[float, float]] = deque([(0.0, 0.0)] * 4, maxlen=4)

        # Last computed binocular geometry for read-only inspection.
        self._last_output: OcularStepOutput | None = None

    def _sample_ibi(self, rng: np.random.Generator, *, initial: bool = False) -> float:
        cfg = self._cfg
        if initial:
            return float(rng.uniform(1.6, 3.4))
        # ~9% chance of a natural secondary blink shortly after the primary blink.
        if float(rng.random()) < 0.09:
            return float(rng.uniform(0.75, 1.25))
        mu = math.log(cfg.blink_ibi_mean_s)
        raw = float(math.exp(mu + 0.36 * float(rng.standard_normal())))
        return _clamp(raw, cfg.blink_ibi_min_s, cfg.blink_ibi_max_s)

    def _start_blink(self, rng: np.random.Generator) -> None:
        cfg = self._cfg
        self._lid_phase = "closing"
        self._lid_phase_elapsed_s = 0.0
        self._blink_start_l = self._blink_l
        self._blink_start_r = self._blink_r
        self._blink_peak = float(rng.uniform(0.94, 0.99))
        self._blink_asym = float(rng.uniform(-0.012, 0.012))
        self._blink_close_s = float(cfg.blink_close_s * rng.uniform(0.88, 1.15))
        self._blink_dwell_s = float(cfg.blink_closed_dwell_s * rng.uniform(0.70, 1.25))
        self._blink_reopen_s = float(cfg.blink_reopen_s * rng.uniform(0.88, 1.18))
        self._time_since_blink_s = 0.0

    def force_blink_phase(self, phase: float) -> None:
        """Deterministically place an active blink at normalized cycle phase in (0, 1).

        Used for reproducible mid-blink interruption verification (`DUPLEX E3`, e.g., `phase=0.35`).
        `phase in (0, 0.5]` sits on the closing stroke / peak; `(0.5, 1.0)` on reopening.
        """
        p = _clamp(float(phase), 0.05, 0.95)
        cfg = self._cfg
        self._blink_close_s = float(cfg.blink_close_s)
        self._blink_dwell_s = float(cfg.blink_closed_dwell_s)
        self._blink_reopen_s = float(cfg.blink_reopen_s)
        self._blink_peak = 0.97
        self._blink_asym = 0.0
        self._blink_start_l = 0.0
        self._blink_start_r = 0.0
        self._time_since_blink_s = 0.0
        if p <= 0.45:
            u = p / 0.45
            self._lid_phase = "closing"
            self._lid_phase_elapsed_s = u * self._blink_close_s
            w = _ease_cosine(u)
            self._blink_l = w * self._blink_peak
            self._blink_r = w * self._blink_peak
        elif p <= 0.55:
            u = (p - 0.45) / 0.10
            self._lid_phase = "closed"
            self._lid_phase_elapsed_s = u * self._blink_dwell_s
            self._blink_l = self._blink_peak
            self._blink_r = self._blink_peak
        else:
            u = (p - 0.55) / 0.45
            self._lid_phase = "reopening"
            self._lid_phase_elapsed_s = u * self._blink_reopen_s
            self._blink_start_l = self._blink_peak
            self._blink_start_r = self._blink_peak
            w = _ease_cosine(u)
            self._blink_l = self._blink_peak * (1.0 - w)
            self._blink_r = self._blink_peak * (1.0 - w)

    def current_blink_phase(self) -> float:
        """Normalized blink progress in [0.0, 1.0]: 0.0 open/idle, 0.45 peak close, 1.0 completed."""
        if self._lid_phase == "open":
            return 1.0 if self._time_since_blink_s <= 0.5 else 0.0
        if self._lid_phase == "closing":
            u = _clamp(self._lid_phase_elapsed_s / max(1e-3, self._blink_close_s), 0.0, 1.0)
            return float(0.45 * u)
        if self._lid_phase == "closed":
            u = _clamp(self._lid_phase_elapsed_s / max(1e-3, self._blink_dwell_s), 0.0, 1.0)
            return float(0.45 + 0.10 * u)
        u = _clamp(self._lid_phase_elapsed_s / max(1e-3, self._blink_reopen_s), 0.0, 1.0)
        return float(0.55 + 0.45 * u)

    def _start_saccade(self, tx: float, ty: float, tz: float) -> None:
        dist = max(0.35, tz)
        amp_rad = math.hypot(
            math.atan2(tx - self._fix_cam_x, dist),
            math.atan2(ty - self._fix_cam_y, dist),
        )
        # Main-sequence duration: 38 ms minimum + 140 ms/rad, capped at 88 ms.
        dur = _clamp(0.038 + 0.140 * amp_rad, 0.038, 0.088)
        self._saccade_active = True
        self._sacc_start_x = self._fix_cam_x
        self._sacc_start_y = self._fix_cam_y
        self._sacc_start_z = self._fix_cam_z
        self._sacc_target_x = tx
        self._sacc_target_y = ty
        self._sacc_target_z = dist
        self._sacc_elapsed_s = 0.0
        self._sacc_duration_s = dur
        self._gaze_phase = "saccade"

    def on_interrupt(self, rng: np.random.Generator) -> None:
        """Preserve physical blink, lid velocity, binocular gaze, and active saccades on interrupt.

        Never snaps eyes or aborts an ongoing blink. Only schedules a gentle return
        toward caller eye contact if currently gazing noticeably off-axis.
        """
        dist = max(0.35, self._fix_cam_z)
        off_angle = math.hypot(math.atan2(self._fix_cam_x, dist), math.atan2(self._fix_cam_y, dist))
        if self._looking_away or off_angle > math.radians(4.5):
            # Return smoothly after a brief natural reaction interval rather than teleporting.
            self._pending_return_to_caller_s = float(rng.uniform(0.10, 0.22))

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "lid_phase": self._lid_phase,
            "lid_phase_elapsed_s": self._lid_phase_elapsed_s,
            "blink_l": self._blink_l,
            "blink_r": self._blink_r,
            "blink_l_vel": self._blink_l_vel,
            "blink_r_vel": self._blink_r_vel,
            "blink_start_l": self._blink_start_l,
            "blink_start_r": self._blink_start_r,
            "blink_peak": self._blink_peak,
            "blink_asym": self._blink_asym,
            "blink_close_s": self._blink_close_s,
            "blink_dwell_s": self._blink_dwell_s,
            "blink_reopen_s": self._blink_reopen_s,
            "time_since_blink_s": self._time_since_blink_s,
            "next_blink_in_s": self._next_blink_in_s,
            "fix_cam_x": self._fix_cam_x,
            "fix_cam_y": self._fix_cam_y,
            "fix_cam_z": self._fix_cam_z,
            "gaze_phase": self._gaze_phase,
            "looking_away": self._looking_away,
            "fix_dwell_remaining_s": self._fix_dwell_remaining_s,
            "aversion_cooldown_s": self._aversion_cooldown_s,
            "pending_return_to_caller_s": self._pending_return_to_caller_s,
            "saccade_active": self._saccade_active,
            "sacc_start_x": self._sacc_start_x,
            "sacc_start_y": self._sacc_start_y,
            "sacc_start_z": self._sacc_start_z,
            "sacc_target_x": self._sacc_target_x,
            "sacc_target_y": self._sacc_target_y,
            "sacc_target_z": self._sacc_target_z,
            "sacc_elapsed_s": self._sacc_elapsed_s,
            "sacc_duration_s": self._sacc_duration_s,
            "eye_lead_queue": tuple(self._eye_lead_queue),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self._lid_phase = str(state["lid_phase"])
        self._lid_phase_elapsed_s = float(state["lid_phase_elapsed_s"])
        self._blink_l = float(state["blink_l"])
        self._blink_r = float(state["blink_r"])
        self._blink_l_vel = float(state["blink_l_vel"])
        self._blink_r_vel = float(state["blink_r_vel"])
        self._blink_start_l = float(state["blink_start_l"])
        self._blink_start_r = float(state["blink_start_r"])
        self._blink_peak = float(state["blink_peak"])
        self._blink_asym = float(state["blink_asym"])
        self._blink_close_s = float(state["blink_close_s"])
        self._blink_dwell_s = float(state["blink_dwell_s"])
        self._blink_reopen_s = float(state["blink_reopen_s"])
        self._time_since_blink_s = float(state["time_since_blink_s"])
        self._next_blink_in_s = float(state["next_blink_in_s"])
        self._fix_cam_x = float(state["fix_cam_x"])
        self._fix_cam_y = float(state["fix_cam_y"])
        self._fix_cam_z = float(state["fix_cam_z"])
        self._gaze_phase = str(state["gaze_phase"])
        self._looking_away = bool(state["looking_away"])
        self._fix_dwell_remaining_s = float(state["fix_dwell_remaining_s"])
        self._aversion_cooldown_s = float(state["aversion_cooldown_s"])
        ret = state["pending_return_to_caller_s"]
        self._pending_return_to_caller_s = None if ret is None else float(ret)
        self._saccade_active = bool(state["saccade_active"])
        self._sacc_start_x = float(state["sacc_start_x"])
        self._sacc_start_y = float(state["sacc_start_y"])
        self._sacc_start_z = float(state["sacc_start_z"])
        self._sacc_target_x = float(state["sacc_target_x"])
        self._sacc_target_y = float(state["sacc_target_y"])
        self._sacc_target_z = float(state["sacc_target_z"])
        self._sacc_elapsed_s = float(state["sacc_elapsed_s"])
        self._sacc_duration_s = float(state["sacc_duration_s"])
        self._eye_lead_queue = deque(
            [(float(a), float(b)) for a, b in state["eye_lead_queue"]],
            maxlen=4,
        )
        self._last_output = None

    @property
    def last_output(self) -> OcularStepOutput | None:
        return self._last_output

    def peek_eye_lead_deg(self) -> tuple[float, float]:
        """Return the causal delayed eye-led head follow offset (yaw_deg, pitch_deg)."""
        return self._eye_lead_queue[0]

    def step(
        self,
        *,
        head_yaw_deg: float,
        head_pitch_deg: float,
        head_roll_deg: float,
        listening: bool,
        phrase_pause: bool,
        cheek_warmth: float,
        rng: np.random.Generator,
    ) -> OcularStepOutput:
        """Advance physical blink and binocular gaze state by one 30 Hz tick."""
        cfg = self._cfg
        dt = TICK_DT_S
        dist = float(cfg.fixation_distance_m)

        # ---- 1. Binocular gaze & fixation scheduler ----
        # Hold gaze target unchanged while eyelids occlude the pupils.
        lids_occluding = 0.5 * (self._blink_l + self._blink_r) > 0.35
        large_saccade_started = False

        if self._saccade_active:
            self._sacc_elapsed_s += dt
            u = _clamp(self._sacc_elapsed_s / max(1e-3, self._sacc_duration_s), 0.0, 1.0)
            s, _ = _minimum_jerk(u)
            self._fix_cam_x = self._sacc_start_x + s * (self._sacc_target_x - self._sacc_start_x)
            self._fix_cam_y = self._sacc_start_y + s * (self._sacc_target_y - self._sacc_start_y)
            self._fix_cam_z = self._sacc_start_z + s * (self._sacc_target_z - self._sacc_start_z)
            if u >= 1.0:
                self._saccade_active = False
                self._fix_cam_x = self._sacc_target_x
                self._fix_cam_y = self._sacc_target_y
                self._fix_cam_z = self._sacc_target_z
                self._gaze_phase = "occluded_hold" if lids_occluding else "fixation"
        else:
            self._gaze_phase = "occluded_hold" if lids_occluding else "fixation"

        # Countdown pending post-interrupt return to caller eye contact.
        if self._pending_return_to_caller_s is not None:
            self._pending_return_to_caller_s -= dt
            if self._pending_return_to_caller_s <= 0.0 and not lids_occluding and not self._saccade_active:
                self._pending_return_to_caller_s = None
                self._looking_away = False
                tx = float(rng.uniform(-0.018, 0.018))
                ty = float(rng.uniform(-0.012, 0.012))
                self._start_saccade(tx, ty, dist)
                self._fix_dwell_remaining_s = float(rng.uniform(1.8, 3.6))

        if not lids_occluding and not self._saccade_active:
            self._fix_dwell_remaining_s -= dt
            self._aversion_cooldown_s = max(0.0, self._aversion_cooldown_s - dt)
            if self._fix_dwell_remaining_s <= 0.0:
                if self._looking_away:
                    # Return cleanly to caller eye contact.
                    self._looking_away = False
                    tx = float(rng.uniform(-0.022, 0.022))
                    ty = float(rng.uniform(-0.014, 0.014))
                    self._start_saccade(tx, ty, dist)
                    self._fix_dwell_remaining_s = float(rng.uniform(2.0, 4.4))
                    self._aversion_cooldown_s = float(rng.uniform(3.2, 7.5))
                    large_saccade_started = True
                elif self._aversion_cooldown_s <= 0.0 and (
                    (listening and float(rng.random()) < 0.42)
                    or (not listening and phrase_pause and float(rng.random()) < 0.38)
                    or float(rng.random()) < 0.18
                ):
                    # Natural brief conversational gaze break (looking slightly off-axis).
                    self._looking_away = True
                    side = -1.0 if float(rng.random()) < 0.5 else 1.0
                    yaw_off_rad = side * math.radians(float(rng.uniform(5.5, 11.5)))
                    pitch_off_rad = math.radians(float(rng.uniform(-4.0, 3.2)))
                    tx = dist * math.tan(yaw_off_rad)
                    ty = -dist * math.tan(pitch_off_rad)
                    tz = float(dist * rng.uniform(0.95, 1.25))
                    self._start_saccade(tx, ty, tz)
                    self._fix_dwell_remaining_s = float(rng.uniform(0.55, 1.35))
                    large_saccade_started = True
                else:
                    # Subtle fixation micro-saccade around caller's eyes (prevents staring freeze).
                    tx = float(rng.uniform(-0.032, 0.032))
                    ty = float(rng.uniform(-0.018, 0.018))
                    self._start_saccade(tx, ty, dist)
                    self._fix_dwell_remaining_s = float(rng.uniform(1.1, 3.1))

        # ---- 2. Compute binocular head-local eye geometry (VOR + vergence) ----
        hx, hy, hz = _rotate_camera_to_head(
            self._fix_cam_x,
            self._fix_cam_y,
            self._fix_cam_z,
            head_yaw_deg,
            head_pitch_deg,
            head_roll_deg,
        )
        half_ipd = 0.5 * float(cfg.ipd_m)
        dx_l = hx - half_ipd
        dx_r = hx + half_ipd
        left_yaw = math.atan2(dx_l, hz)
        right_yaw = math.atan2(dx_r, hz)
        left_pitch = math.atan2(-hy, math.hypot(dx_l, hz))
        right_pitch = math.atan2(-hy, math.hypot(dx_r, hz))

        version_yaw = _clamp(0.5 * (left_yaw + right_yaw), -_MAX_GAZE_YAW_RAD, _MAX_GAZE_YAW_RAD)
        version_pitch = _clamp(0.5 * (left_pitch + right_pitch), -_MAX_GAZE_PITCH_RAD, _MAX_GAZE_PITCH_RAD)
        vergence = _clamp(right_yaw - left_yaw, 0.008, 0.140)

        gaze_x = _clamp((version_yaw / _MAX_GAZE_YAW_RAD) * 0.85, -0.85, 0.85)
        gaze_y = _clamp((version_pitch / _MAX_GAZE_PITCH_RAD) * 0.85, -0.85, 0.85)
        gaze_mag = math.hypot(gaze_x, gaze_y)
        max_gaze = float(cfg.kinematic_limits.max_gaze_travel_norm)
        if gaze_mag > max_gaze and gaze_mag > 1e-8:
            scale = max_gaze / gaze_mag
            gaze_x *= scale
            gaze_y *= scale

        # Queue camera-space gaze offset so head follow lags eye saccades by ~133 ms.
        cam_gaze_yaw_deg = math.degrees(math.atan2(self._fix_cam_x, max(0.35, self._fix_cam_z)))
        cam_gaze_pitch_deg = math.degrees(math.atan2(-self._fix_cam_y, max(0.35, self._fix_cam_z)))
        lead_yaw_deg, lead_pitch_deg = self._eye_lead_queue[0]
        self._eye_lead_queue.append((0.36 * cam_gaze_yaw_deg, 0.28 * cam_gaze_pitch_deg))

        # ---- 3. Physiological eyelid / blink state machine ----
        self._time_since_blink_s += dt
        open_base = _clamp(0.055 * max(0.0, gaze_y), 0.0, 0.06)

        if self._lid_phase == "open":
            self._next_blink_in_s -= dt
            # Subtle physiological coupling: prefer blinking at phrase pauses or large saccades
            # when due soon, while keeping strictly bounded refractory and max dry-eye interval.
            early_cue = (
                self._time_since_blink_s >= 1.5
                and self._next_blink_in_s <= 0.65
                and (phrase_pause or large_saccade_started)
            )
            if self._next_blink_in_s <= 0.0 or early_cue or self._time_since_blink_s >= cfg.blink_ibi_max_s:
                self._start_blink(rng)

        prev_l, prev_r = self._blink_l, self._blink_r
        if self._lid_phase == "open":
            alpha = 1.0 - math.exp(-dt / 0.065)
            self._blink_l += alpha * (open_base - self._blink_l)
            self._blink_r += alpha * (open_base - self._blink_r)
        elif self._lid_phase == "closing":
            self._lid_phase_elapsed_s += dt
            u = _clamp(self._lid_phase_elapsed_s / max(1e-3, self._blink_close_s), 0.0, 1.0)
            w = _ease_cosine(u)
            pk_l = _clamp(self._blink_peak + 0.5 * self._blink_asym, 0.90, 1.0)
            pk_r = _clamp(self._blink_peak - 0.5 * self._blink_asym, 0.90, 1.0)
            self._blink_l = self._blink_start_l + w * (pk_l - self._blink_start_l)
            self._blink_r = self._blink_start_r + w * (pk_r - self._blink_start_r)
            if u >= 1.0:
                self._lid_phase = "closed"
                self._lid_phase_elapsed_s = 0.0
        elif self._lid_phase == "closed":
            self._lid_phase_elapsed_s += dt
            self._blink_l = _clamp(self._blink_peak + 0.5 * self._blink_asym, 0.90, 1.0)
            self._blink_r = _clamp(self._blink_peak - 0.5 * self._blink_asym, 0.90, 1.0)
            if self._lid_phase_elapsed_s >= self._blink_dwell_s:
                self._lid_phase = "reopening"
                self._lid_phase_elapsed_s = 0.0
                self._blink_start_l = self._blink_l
                self._blink_start_r = self._blink_r
        elif self._lid_phase == "reopening":
            self._lid_phase_elapsed_s += dt
            u = _clamp(self._lid_phase_elapsed_s / max(1e-3, self._blink_reopen_s), 0.0, 1.0)
            w = _ease_cosine(u)
            self._blink_l = self._blink_start_l + w * (open_base - self._blink_start_l)
            self._blink_r = self._blink_start_r + w * (open_base - self._blink_start_r)
            if u >= 1.0:
                self._lid_phase = "open"
                self._lid_phase_elapsed_s = 0.0
                self._blink_l = open_base
                self._blink_r = open_base
                self._next_blink_in_s = self._sample_ibi(rng)

        self._blink_l = _clamp(self._blink_l, 0.0, 1.0)
        self._blink_r = _clamp(self._blink_r, 0.0, 1.0)
        self._blink_l_vel = (self._blink_l - prev_l) / dt
        self._blink_r_vel = (self._blink_r - prev_r) / dt

        # Soft orbicularis squint coupled gently with cheek warmth, always attenuated by blink.
        mean_blink = 0.5 * (self._blink_l + self._blink_r)
        base_squint = 0.025 if listening else 0.04
        squint = _clamp((base_squint + 0.45 * max(0.0, cheek_warmth)) * (1.0 - mean_blink), 0.0, 0.45)

        out = OcularStepOutput(
            blink_l=float(self._blink_l),
            blink_r=float(self._blink_r),
            squint=float(squint),
            gaze_x=float(gaze_x),
            gaze_y=float(gaze_y),
            eye_lead_yaw_deg=float(lead_yaw_deg),
            eye_lead_pitch_deg=float(lead_pitch_deg),
            lid_phase=self._lid_phase,
            blink_phase=self.current_blink_phase(),
            gaze_phase=self._gaze_phase,
            fixation_camera_m=(float(self._fix_cam_x), float(self._fix_cam_y), float(self._fix_cam_z)),
            version_yaw_rad=float(version_yaw),
            version_pitch_rad=float(version_pitch),
            vergence_rad=float(vergence),
            left_gaze_yaw_rad=float(left_yaw),
            right_gaze_yaw_rad=float(right_yaw),
        )
        self._last_output = out
        return out
