"""Snapshot-safe kinematic governor enforcing V3 portrait bounds, velocities, and priorities."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from v3.portrait.contracts import (
    ALL_CONTROL_NAMES,
    ControlState,
    KinematicLimits,
    PoseBounds,
    VIDEO_FPS,
    enforce_control_priorities,
)


class LiveKinematicGovernor:
    """Enforces PoseBounds, braking KinematicLimits, control bounds, and V3 acting priorities.

    Matches `v3.portrait.contracts.ControlGovernor` semantics while providing explicit,
    mutation-safe `snapshot_state()` and `restore_state()` methods.
    """

    def __init__(
        self,
        pose_bounds: PoseBounds,
        limits: KinematicLimits,
        control_bounds: Mapping[str, tuple[float, float]],
        dt: float = 1.0 / float(VIDEO_FPS),
    ) -> None:
        self.pose_bounds = pose_bounds
        self.limits = limits
        self.control_bounds = dict(control_bounds)
        self.dt = float(dt)
        self._prev_pose: np.ndarray | None = None
        self._prev_vel: np.ndarray = np.zeros(3, dtype=np.float64)
        self._prev_controls: dict[str, float] | None = None
        self._prev_spread_phonetic: float | None = None
        self._prev_spread_affect: float | None = None

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "prev_pose": None if self._prev_pose is None else tuple(float(v) for v in self._prev_pose),
            "prev_vel": tuple(float(v) for v in self._prev_vel),
            "prev_controls": (
                None if self._prev_controls is None else tuple((k, float(self._prev_controls[k])) for k in ALL_CONTROL_NAMES)
            ),
            "prev_spread_phonetic": self._prev_spread_phonetic,
            "prev_spread_affect": self._prev_spread_affect,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        pp = state["prev_pose"]
        self._prev_pose = None if pp is None else np.array(pp, dtype=np.float64)
        self._prev_vel = np.array(state["prev_vel"], dtype=np.float64)
        pc = state["prev_controls"]
        self._prev_controls = None if pc is None else {k: float(v) for k, v in pc}
        psp = state.get("prev_spread_phonetic")
        psa = state.get("prev_spread_affect")
        self._prev_spread_phonetic = None if psp is None else float(psp)
        self._prev_spread_affect = None if psa is None else float(psa)

    def step(self, target: ControlState) -> ControlState:
        ty, tp, tr = self.pose_bounds.clamp(target.yaw_deg, target.pitch_deg, target.roll_deg)
        desired_pose = np.array([ty, tp, tr], dtype=np.float64)

        if self._prev_pose is None:
            new_pose = desired_pose
            self._prev_vel = np.zeros(3, dtype=np.float64)
        else:
            raw_vel = (desired_pose - self._prev_pose) / self.dt
            max_vel = np.array(
                [
                    self.limits.max_yaw_vel_deg_s,
                    self.limits.max_pitch_vel_deg_s,
                    self.limits.max_roll_vel_deg_s,
                ],
                dtype=np.float64,
            )
            max_dv = self.limits.max_angular_accel_deg_s2 * self.dt
            if max_dv > 0.0:
                distance = np.abs(raw_vel)
                n = np.maximum(1.0, np.ceil((np.sqrt(1.0 + 8.0 * distance / max_dv) - 1.0) / 2.0))
                braking_speed = distance / n + max_dv * (n - 1.0) / 2.0
                max_vel = np.minimum(max_vel, braking_speed)
            clamped_vel = np.clip(raw_vel, -max_vel, max_vel)
            dv = np.clip(clamped_vel - self._prev_vel, -max_dv, max_dv)
            new_vel = self._prev_vel + dv
            new_pose = self._prev_pose + new_vel * self.dt
            new_pose = np.array(
                self.pose_bounds.clamp(float(new_pose[0]), float(new_pose[1]), float(new_pose[2])),
                dtype=np.float64,
            )
            self._prev_vel = (new_pose - self._prev_pose) / self.dt
        self._prev_pose = new_pose

        use_split = target.spread_phonetic is not None and target.spread_affect is not None
        sp_cur: float | None = float(target.spread_phonetic) if use_split else None
        sa_cur: float | None = float(target.spread_affect) if use_split else None

        prioritized = enforce_control_priorities(
            target.controls,
            control_bounds=self.control_bounds,
            max_gaze_travel=self.limits.max_gaze_travel_norm,
            spread_phonetic=sp_cur,
            spread_affect=sa_cur,
        )
        if self._prev_controls is not None:
            for k in ALL_CONTROL_NAMES:
                max_rate = (
                    self.limits.max_gaze_vel_norm_s
                    if k in ("gaze_x", "gaze_y")
                    else self.limits.max_control_vel_per_s
                )
                max_step = max_rate * self.dt
                delta = prioritized[k] - self._prev_controls[k]
                prioritized[k] = float(self._prev_controls[k] + np.clip(delta, -max_step, max_step))
            if use_split and sp_cur is not None and sa_cur is not None:
                max_step = self.limits.max_control_vel_per_s * self.dt
                if self._prev_spread_phonetic is not None:
                    sp_cur = float(
                        self._prev_spread_phonetic
                        + np.clip(sp_cur - self._prev_spread_phonetic, -max_step, max_step)
                    )
                if self._prev_spread_affect is not None:
                    sa_cur = float(
                        self._prev_spread_affect
                        + np.clip(sa_cur - self._prev_spread_affect, -max_step, max_step)
                    )
            prioritized = enforce_control_priorities(
                prioritized,
                control_bounds=self.control_bounds,
                max_gaze_travel=self.limits.max_gaze_travel_norm,
                spread_phonetic=sp_cur,
                spread_affect=sa_cur,
            )

        # Store independent copy and return independent copy so caller mutation cannot alias state.
        self._prev_controls = {k: float(prioritized[k]) for k in ALL_CONTROL_NAMES}
        self._prev_spread_phonetic = sp_cur
        self._prev_spread_affect = sa_cur
        out_controls = {k: float(prioritized[k]) for k in ALL_CONTROL_NAMES}

        return ControlState(
            yaw_deg=float(new_pose[0]),
            pitch_deg=float(new_pose[1]),
            roll_deg=float(new_pose[2]),
            controls=out_controls,
            breath_phase_rad=float(target.breath_phase_rad),
            breath_amplitude=float(target.breath_amplitude),
            character_revision=target.character_revision,
            basis_revision=target.basis_revision,
            epoch=target.epoch,
            turn=target.turn,
            frame_id=target.frame_id,
            label=target.label,
            spread_phonetic=sp_cur,
            spread_affect=sa_cur,
        )
