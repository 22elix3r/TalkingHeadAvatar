"""Typed contracts, manifest preflight, 48 kHz clock math, and kinematic controls for V3 R1."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SAMPLE_RATE_HZ = 48_000
VIDEO_FPS = 30
SAMPLES_PER_FRAME = SAMPLE_RATE_HZ // VIDEO_FPS  # 1600 exact integer samples per 30 Hz frame
MOVING_REGION_SIZE = 512
OUTPUT_WIDTH = 1280
OUTPUT_HEIGHT = 720

# Canonical ordered semantic controls for R1 portrait calibration and direction.
# Note: "spread" is the composed effective lateral mouth-corner spread output
# formed from Channel A (120 Hz cancellable phonetic `spread_phonetic`) and
# Channel B (30 Hz persistent affect `spread_affect`) under seal-over-jaw
# closed-lip smile arbitration.
ORAL_CONTROL_NAMES: tuple[str, ...] = (
    "jaw",          # vertical mandibular opening (/a/)
    "seal",         # active bilabial closure (/m/, /p/, /b/)
    "spread",       # composed effective lateral mouth corner stretch (/i/ + smile width)
    "round",        # lip protrusion and horizontal narrowing (/u/, "oo")
    "labiodental",  # lower-lip to upper-teeth contact (/f/, /v/)
    "cheek",        # subtle zygomatic cheek lift / suppressed smile
)

# Split-coupled spread sub-channels (Channel A phonetic vs Channel B affect).
SPLIT_SPREAD_CHANNELS: tuple[str, str] = (
    "spread_phonetic",  # Channel A (120 Hz): cancellable phonetic /i, e, s/ spread
    "spread_affect",    # Channel B (30 Hz): persistent smile/affect width across interrupts
)

UPPER_FACE_CONTROL_NAMES: tuple[str, ...] = (
    "blink_l",      # left eyelid closure [0, 1]
    "blink_r",      # right eyelid closure [0, 1]
    "squint",       # lower-eyelid / orbicularis squint
    "brow_raise",   # inner+outer brow elevation
    "brow_furrow",  # brow lowering / medial knitting
    "gaze_x",       # horizontal gaze [-1, +1] (+right)
    "gaze_y",       # vertical gaze [-1, +1] (+down)
)

ALL_CONTROL_NAMES: tuple[str, ...] = ORAL_CONTROL_NAMES + UPPER_FACE_CONTROL_NAMES

OBSERVATION_CHANNELS: tuple[str, ...] = (
    "left_eye_aperture",
    "right_eye_aperture",
    "left_pupil_x",
    "left_pupil_y",
    "right_pupil_x",
    "right_pupil_y",
    "left_brow_y",
    "right_brow_y",
    "brow_inner_x",
    "mouth_inner_gap",
    "mouth_corner_spread",
    "mouth_corner_lift",
    "mouth_roundness",
    "lower_lip_retract",
    "chin_drop",
    "cheek_lift",
)

ORAL_OBS_INDICES: tuple[int, ...] = (9, 10, 11, 12, 13, 14, 15)
UPPER_OBS_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8)

EVIDENCE_CANDIDATE = "unapproved_fictional_candidate"
EVIDENCE_VETTED_REAL = "vetted_character_real_model"
EVIDENCE_FIXTURE_REAL_WEIGHTS = "synthetic_fixture_with_real_weights"
EVIDENCE_FIXTURE_ANALYTIC = "synthetic_fixture_analytic"


class PortraitError(RuntimeError):
    """Base error for V3 portrait subsystem."""


class RevisionMismatchError(PortraitError):
    """Fatal error when pose, calibration basis, or character revisions disagree."""


class PreflightError(PortraitError):
    """Actionable error when required vetted portrait or verified weights are absent."""


class UnsafeCheckpointError(PortraitError):
    """Fatal security error when a checkpoint fails SHA-256, pickle opcode, or tensor audit."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def frame_sample_interval(frame_id: int, start_sample: int = 0) -> tuple[int, int]:
    """Return half-open [first_sample, end_sample) at 48 kHz for a 30 fps frame."""
    if frame_id < 0:
        raise ValueError(f"frame_id must be >= 0, got {frame_id}")
    first = start_sample + frame_id * SAMPLES_PER_FRAME
    end = first + SAMPLES_PER_FRAME
    return first, end


@dataclass(frozen=True)
class PoseBounds:
    yaw_min: float = -12.0
    yaw_max: float = 12.0
    pitch_min: float = -7.0
    pitch_max: float = 7.0
    roll_min: float = -14.0
    roll_max: float = 14.0

    def clamp(self, yaw: float, pitch: float, roll: float) -> tuple[float, float, float]:
        return (
            float(np.clip(yaw, self.yaw_min, self.yaw_max)),
            float(np.clip(pitch, self.pitch_min, self.pitch_max)),
            float(np.clip(roll, self.roll_min, self.roll_max)),
        )

    def contains(self, yaw: float, pitch: float, roll: float, tol: float = 1e-6) -> bool:
        return (
            self.yaw_min - tol <= yaw <= self.yaw_max + tol
            and self.pitch_min - tol <= pitch <= self.pitch_max + tol
            and self.roll_min - tol <= roll <= self.roll_max + tol
        )


@dataclass(frozen=True)
class KinematicLimits:
    max_yaw_vel_deg_s: float = 45.0
    max_pitch_vel_deg_s: float = 30.0
    max_roll_vel_deg_s: float = 25.0
    max_angular_accel_deg_s2: float = 240.0
    max_gaze_travel_norm: float = 0.85
    max_gaze_vel_norm_s: float = 5.0
    max_control_vel_per_s: float = 12.0


@dataclass(frozen=True)
class ControlState:
    """Single-frame pose + semantic expression + torso/breath command."""

    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    controls: dict[str, float] = field(default_factory=lambda: {k: 0.0 for k in ALL_CONTROL_NAMES})
    breath_phase_rad: float = 0.0
    breath_amplitude: float = 1.0
    character_revision: str = ""
    basis_revision: str = ""
    epoch: int = 1
    turn: int = 0
    frame_id: int = 0
    label: str = ""
    spread_phonetic: float | None = None
    spread_affect: float | None = None

    def control_array(self) -> np.ndarray:
        return np.array([float(self.controls.get(k, 0.0)) for k in ALL_CONTROL_NAMES], dtype=np.float32)

    def with_revisions(self, character_revision: str, basis_revision: str) -> "ControlState":
        return ControlState(
            yaw_deg=self.yaw_deg,
            pitch_deg=self.pitch_deg,
            roll_deg=self.roll_deg,
            controls=dict(self.controls),
            breath_phase_rad=self.breath_phase_rad,
            breath_amplitude=self.breath_amplitude,
            character_revision=character_revision,
            basis_revision=basis_revision,
            epoch=self.epoch,
            turn=self.turn,
            frame_id=self.frame_id,
            label=self.label,
            spread_phonetic=self.spread_phonetic,
            spread_affect=self.spread_affect,
        )


def arbitrate_split_oral_controls(
    *,
    jaw_phonetic: float,
    seal: float,
    round_phonetic: float,
    labiodental: float,
    spread_phonetic: float,
    spread_affect: float,
    cheek: float,
    rest_seal_level: float = 0.22,
    spread_bounds: tuple[float, float] = (-0.6, 1.0),
) -> tuple[float, float, float]:
    """Compose split phonetic (Ch. A) and affective (Ch. B) oral channels with seal-over-jaw arbitration.

    Returns `(jaw_eff, spread_eff, cheek_eff)`:
    - `seal` dominates `jaw`: `jaw_eff = jaw_phonetic * (1 - closure_strength)`.
    - Closed-lip smile survives interruption: `spread_phonetic` is suppressed by active
      lip closure (`1 - 0.70 * closure_strength`), whereas `spread_affect` retains warm
      corner width across resting closed lips (`1 - 0.45 * closure_strength`) and `cheek`
      is only attenuated by active bilabial compression above `rest_seal_level`.
    - Rounded lips (`/u/`) oppose lateral spread (`-0.55 * round_phonetic`).
    """
    seal_c = float(np.clip(seal, 0.0, 1.0))
    labio_c = float(np.clip(labiodental, 0.0, 1.0))
    closure_strength = float(np.clip(max(seal_c, 0.85 * labio_c), 0.0, 1.0))
    jaw_eff = float(jaw_phonetic) * (1.0 - closure_strength)

    # Resting closed lips (seal <= rest_seal_level) preserve closed-lip smile cheek lift;
    # active bilabial compression (seal -> 1.0) suppresses cheek leakage.
    excess_denom = max(1e-6, 1.0 - float(np.clip(rest_seal_level, 0.0, 0.9)))
    active_closure = float(np.clip((closure_strength - rest_seal_level) / excess_denom, 0.0, 1.0))
    cheek_eff = float(cheek) * (1.0 - 0.85 * active_closure)

    rnd = max(0.0, float(round_phonetic))
    raw_spread = (
        float(spread_phonetic) * (1.0 - 0.70 * closure_strength)
        + float(spread_affect) * (1.0 - 0.45 * closure_strength)
        - 0.55 * rnd
    )
    spread_eff = float(np.clip(raw_spread, float(spread_bounds[0]), float(spread_bounds[1])))
    return jaw_eff, spread_eff, cheek_eff


def enforce_control_priorities(
    controls: Mapping[str, float],
    control_bounds: Mapping[str, tuple[float, float]] | None = None,
    max_gaze_travel: float = 0.85,
    *,
    spread_phonetic: float | None = None,
    spread_affect: float | None = None,
    rest_seal_level: float = 0.22,
) -> dict[str, float]:
    """Enforce V3 acting priorities and per-control bounds.

    Invariants from V3_ONE_AVATAR_PLAN.md §2.3 & SPIS-Duplex v2:
    - Lip closure and oral geometry outrank jaw opening.
    - When `spread_phonetic` (Ch. A) and `spread_affect` (Ch. B) are provided,
      explicit seal-over-jaw closed-lip smile arbitration preserves affective smiles
      across interruptions while cancelling phonetic spread cleanly.
    - When called in legacy single-`spread` mode, maintains strict R1 damping.
    - Blink outranks gaze (as eyelids close, eye gaze attenuates cleanly).
    - Gaze magnitude is radially bounded.
    - All controls respect calibrated safe ranges.
    """
    out = {k: float(controls.get(k, 0.0)) for k in ALL_CONTROL_NAMES}

    # First clamp to calibrated safe bounds if provided.
    if control_bounds is not None:
        for k in ALL_CONTROL_NAMES:
            lo, hi = control_bounds.get(k, (-1.0, 1.0))
            out[k] = float(np.clip(out[k], lo, hi))

    # Priority 1: Lip closure (seal) and labiodental contact suppress jaw opening.
    if spread_phonetic is not None and spread_affect is not None:
        spread_bounds = (
            control_bounds.get("spread", (-0.6, 1.0))
            if control_bounds is not None
            else (-0.6, 1.0)
        )
        jaw_eff, spread_eff, cheek_eff = arbitrate_split_oral_controls(
            jaw_phonetic=out["jaw"],
            seal=out["seal"],
            round_phonetic=out["round"],
            labiodental=out["labiodental"],
            spread_phonetic=float(spread_phonetic),
            spread_affect=float(spread_affect),
            cheek=out["cheek"],
            rest_seal_level=rest_seal_level,
            spread_bounds=spread_bounds,
        )
        out["jaw"] = jaw_eff
        out["spread"] = spread_eff
        out["cheek"] = cheek_eff
    else:
        seal = max(0.0, out["seal"])
        labio = max(0.0, out["labiodental"])
        closure_strength = float(np.clip(max(seal, 0.85 * labio), 0.0, 1.0))
        if closure_strength > 0.0:
            out["jaw"] *= (1.0 - closure_strength)
            # Keep oral seal dominant over cheek/spread smile offsets.
            smile_damp = 1.0 - 0.85 * closure_strength
            out["cheek"] *= smile_damp
            if out["spread"] > 0.0:
                out["spread"] *= smile_damp

        # Rounded lips (/u/) also oppose wide lateral spread.
        rnd = max(0.0, out["round"])
        if rnd > 0.0 and out["spread"] > 0.0:
            out["spread"] *= max(0.0, 1.0 - 0.9 * rnd)

    # Priority 2: Blink outranks gaze.
    blink_max = float(np.clip(max(out["blink_l"], out["blink_r"]), 0.0, 1.0))
    gaze_attenuation = 1.0 - 0.85 * blink_max
    gx = out["gaze_x"] * gaze_attenuation
    gy = out["gaze_y"] * gaze_attenuation
    gaze_mag = math.hypot(gx, gy)
    if gaze_mag > max_gaze_travel and gaze_mag > 1e-8:
        scale = max_gaze_travel / gaze_mag
        gx *= scale
        gy *= scale
    out["gaze_x"] = float(gx)
    out["gaze_y"] = float(gy)

    # Final safety clamp after interactions.
    if control_bounds is not None:
        for k in ALL_CONTROL_NAMES:
            lo, hi = control_bounds.get(k, (-1.0, 1.0))
            out[k] = float(np.clip(out[k], lo, hi))
    return out


class ControlGovernor:
    """Stateful kinematic limiter enforcing pose bounds, velocity, and acceleration caps."""

    def __init__(
        self,
        pose_bounds: PoseBounds,
        limits: KinematicLimits,
        control_bounds: Mapping[str, tuple[float, float]] | None = None,
        dt: float = 1.0 / VIDEO_FPS,
    ) -> None:
        self.pose_bounds = pose_bounds
        self.limits = limits
        self.control_bounds = dict(control_bounds) if control_bounds is not None else None
        self.dt = float(dt)
        self._prev_pose: np.ndarray | None = None
        self._prev_vel: np.ndarray = np.zeros(3, dtype=np.float64)
        self._prev_controls: dict[str, float] | None = None

    def reset(self) -> None:
        self._prev_pose = None
        self._prev_vel = np.zeros(3, dtype=np.float64)
        self._prev_controls = None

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
            # Reserve enough distance to brake to a stationary target. Over n
            # frames at maximum deceleration, the displacement in units of dt
            # is n*v - max_dv*n*(n-1)/2. Invert it for the first safe speed.
            if max_dv > 0:
                distance = np.abs(raw_vel)
                n = np.maximum(1, np.ceil((np.sqrt(1 + 8 * distance / max_dv) - 1) / 2))
                braking_speed = distance / n + max_dv * (n - 1) / 2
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

        prioritized = enforce_control_priorities(
            target.controls,
            control_bounds=self.control_bounds,
            max_gaze_travel=self.limits.max_gaze_travel_norm,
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
            # Re-enforce priority after rate limiting so seal/blink stay authoritative.
            prioritized = enforce_control_priorities(
                prioritized,
                control_bounds=self.control_bounds,
                max_gaze_travel=self.limits.max_gaze_travel_norm,
            )
        self._prev_controls = dict(prioritized)

        return ControlState(
            yaw_deg=float(new_pose[0]),
            pitch_deg=float(new_pose[1]),
            roll_deg=float(new_pose[2]),
            controls=prioritized,
            breath_phase_rad=target.breath_phase_rad,
            breath_amplitude=target.breath_amplitude,
            character_revision=target.character_revision,
            basis_revision=target.basis_revision,
            epoch=target.epoch,
            turn=target.turn,
            frame_id=target.frame_id,
            label=target.label,
        )


@dataclass
class CalibrationPack:
    """Per-character calibrated control basis, finite-difference Jacobian, and bounds."""

    schema_version: int
    character_id: str
    character_revision: str
    basis_revision: str
    evidence_class: str
    observer_kind: str
    control_names: list[str]
    observation_names: list[str]
    latent_dim: int
    probe_eps: float
    lambda_leak: float
    lambda_reg: float
    # Shape: (len(observation_names), latent_dim)
    jacobian: list[list[float]]
    # Shape: (len(control_names), latent_dim) -> maps semantic control to 63-dim LivePortrait delta_exp
    control_basis: list[list[float]]
    # Measured response matrix J @ control_basis.T, shape (len(observation_names), len(control_names))
    control_response: list[list[float]]
    # Safe per-control [min, max] bounds
    control_bounds: dict[str, list[float]]
    pose_bounds_deg: dict[str, list[float]]
    leakage_summary: dict[str, float]
    phoneme_pose_checks: dict[str, Any]

    def basis_matrix(self) -> np.ndarray:
        arr = np.asarray(self.control_basis, dtype=np.float32)
        expected = (len(self.control_names), self.latent_dim)
        if arr.shape != expected:
            raise RevisionMismatchError(
                f"Calibration basis shape {arr.shape} != expected {expected}; silent padding/truncation forbidden."
            )
        return arr

    def bounds_map(self) -> dict[str, tuple[float, float]]:
        return {k: (float(v[0]), float(v[1])) for k, v in self.control_bounds.items()}

    def pose_bounds(self) -> PoseBounds:
        return PoseBounds(
            yaw_min=float(self.pose_bounds_deg["yaw"][0]),
            yaw_max=float(self.pose_bounds_deg["yaw"][1]),
            pitch_min=float(self.pose_bounds_deg["pitch"][0]),
            pitch_max=float(self.pose_bounds_deg["pitch"][1]),
            roll_min=float(self.pose_bounds_deg["roll"][0]),
            roll_max=float(self.pose_bounds_deg["roll"][1]),
        )

    def to_delta_exp(self, controls: Mapping[str, float]) -> np.ndarray:
        """Map semantic controls to (21, 3) LivePortrait expression delta without padding."""
        if self.latent_dim != 63:
            raise RevisionMismatchError(
                f"Expected 63-dim (21x3) expression latent space, got {self.latent_dim}"
            )
        bounds = self.bounds_map()
        prioritized = enforce_control_priorities(controls, control_bounds=bounds)
        vec = np.array([prioritized[k] for k in self.control_names], dtype=np.float32)
        basis = self.basis_matrix()  # (C, 63)
        delta_flat = vec @ basis  # (63,)
        return delta_flat.reshape(21, 3)

    def verify_revision(self, expected_character_revision: str, expected_basis_revision: str | None = None) -> None:
        if self.character_revision != expected_character_revision:
            raise RevisionMismatchError(
                f"Calibration character_revision {self.character_revision!r} != {expected_character_revision!r}"
            )
        computed = compute_basis_revision(
            character_revision=self.character_revision,
            control_names=self.control_names,
            control_basis=self.control_basis,
            control_bounds=self.control_bounds,
            pose_bounds_deg=self.pose_bounds_deg,
        )
        if self.basis_revision != computed:
            raise RevisionMismatchError(
                f"Calibration basis_revision digest tampered/stale: stored={self.basis_revision} != computed={computed}"
            )
        if expected_basis_revision is not None and self.basis_revision != expected_basis_revision:
            raise RevisionMismatchError(
                f"Pose basis_revision {expected_basis_revision!r} != loaded calibration {self.basis_revision!r}"
            )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CalibrationPack":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(**raw)


def compute_basis_revision(
    *,
    character_revision: str,
    control_names: Sequence[str],
    control_basis: Sequence[Sequence[float]],
    control_bounds: Mapping[str, Sequence[float]],
    pose_bounds_deg: Mapping[str, Sequence[float]],
) -> str:
    """Deterministic SHA-256 revision over calibration basis & bounds."""
    rounded_basis = [[round(float(x), 7) for x in row] for row in control_basis]
    rounded_bounds = {k: [round(float(v[0]), 6), round(float(v[1]), 6)] for k, v in sorted(control_bounds.items())}
    rounded_pose = {k: [round(float(v[0]), 6), round(float(v[1]), 6)] for k, v in sorted(pose_bounds_deg.items())}
    payload = {
        "character_revision": character_revision,
        "control_names": list(control_names),
        "control_basis": rounded_basis,
        "control_bounds": rounded_bounds,
        "pose_bounds_deg": rounded_pose,
    }
    return "basis-" + sha256_json(payload)[:16]


@dataclass
class PreflightResult:
    ok_for_qualifying_run: bool
    weights_verified: bool
    portrait_vetted: bool
    candidate_ready: bool
    weight_issues: list[str]
    portrait_issues: list[str]
    resolved_weight_paths: dict[str, str]
    resolved_portrait_paths: dict[str, str]
    evidence_class_if_run: str
    remediation: list[str]

    def format_failure(self) -> str:
        lines = ["V3 R1 preflight failed for a qualifying visual ceiling run:"]
        if self.weight_issues:
            lines.append("  Verified LivePortrait weights issues:")
            lines.extend(f"    - {msg}" for msg in self.weight_issues)
        if self.portrait_issues:
            lines.append("  Vetted fictional character portrait issues:")
            lines.extend(f"    - {msg}" for msg in self.portrait_issues)
        if self.remediation:
            lines.append("  Actionable remediation:")
            lines.extend(f"    {step}" for step in self.remediation)
        lines.append(
            "  For offline/pipeline engineering verification ONLY (labeled synthetic_fixture, NOT a visual quality pass), "
            "pass --allow-synthetic-fixture."
        )
        return "\n".join(lines)


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise PreflightError(f"Character manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise PreflightError(f"Unsupported manifest schema_version: {data.get('schema_version')!r}")
    return data


def pose_bounds_from_manifest(manifest: Mapping[str, Any]) -> PoseBounds:
    pb = manifest["shot_contract"]["pose_bounds_deg"]
    return PoseBounds(
        yaw_min=float(pb["yaw"][0]),
        yaw_max=float(pb["yaw"][1]),
        pitch_min=float(pb["pitch"][0]),
        pitch_max=float(pb["pitch"][1]),
        roll_min=float(pb["roll"][0]),
        roll_max=float(pb["roll"][1]),
    )


def kinematic_limits_from_manifest(manifest: Mapping[str, Any]) -> KinematicLimits:
    kl = manifest["shot_contract"]["kinematic_limits"]
    return KinematicLimits(
        max_yaw_vel_deg_s=float(kl["max_yaw_vel_deg_s"]),
        max_pitch_vel_deg_s=float(kl["max_pitch_vel_deg_s"]),
        max_roll_vel_deg_s=float(kl["max_roll_vel_deg_s"]),
        max_angular_accel_deg_s2=float(kl["max_angular_accel_deg_s2"]),
        max_gaze_travel_norm=float(kl["max_gaze_travel_norm"]),
        max_gaze_vel_norm_s=float(kl["max_gaze_vel_norm_s"]),
        max_control_vel_per_s=float(kl["max_control_vel_per_s"]),
    )


@dataclass(frozen=True)
class ROIAnchors:
    """Anatomical anchor points in 512x512 moving-region pixel coordinates."""

    left_eye: tuple[float, float] = (196.0, 212.0)
    right_eye: tuple[float, float] = (316.0, 212.0)
    left_brow: tuple[float, float] = (196.0, 174.0)
    right_brow: tuple[float, float] = (316.0, 174.0)
    nose_tip: tuple[float, float] = (256.0, 272.0)
    mouth_center: tuple[float, float] = (256.0, 342.0)
    mouth_left: tuple[float, float] = (212.0, 342.0)
    mouth_right: tuple[float, float] = (300.0, 342.0)
    chin: tuple[float, float] = (256.0, 412.0)
    left_cheek: tuple[float, float] = (176.0, 294.0)
    right_cheek: tuple[float, float] = (336.0, 294.0)
    hairline_top: tuple[float, float] = (256.0, 96.0)
    left_ear: tuple[float, float] = (118.0, 248.0)
    right_ear: tuple[float, float] = (394.0, 248.0)


def _character_geometry_issues(assets: Mapping[str, Any]) -> list[str]:
    issues = []
    crop = assets.get("face_crop_transform", {})
    try:
        x, y = crop["center_xy_px"]
        size = crop["crop_size_px"]
        if not (size == MOVING_REGION_SIZE and crop.get("rotation_deg", 0) == 0
                and size / 2 <= x <= OUTPUT_WIDTH - size / 2
                and size / 2 <= y <= OUTPUT_HEIGHT - size / 2):
            issues.append("Use an unrotated 512 px crop wholly inside the 720p frame.")
        if not 320 <= crop.get("face_height_px") <= 400:
            issues.append("Face height must be 320–400 pixels at 720p.")
    except (KeyError, TypeError, ValueError):
        issues.append("Supply a valid crop and measured face_height_px at 720p.")
    marks = assets.get("roi_anchors_512")
    if not isinstance(marks, dict) or set(marks) != set(ROIAnchors.__annotations__):
        issues.append("Mark every ROIAnchors point in roi_anchors_512 for this portrait.")
    else:
        for name, point in marks.items():
            if not (isinstance(point, list) and len(point) == 2 and
                    all(type(n) in (int, float) and 0 <= n < MOVING_REGION_SIZE for n in point)):
                issues.append(f"Invalid 512 px crop coordinates for {name}.")
    return issues


def run_preflight(
    manifest: Mapping[str, Any],
    repo_root: Path,
    *,
    verify_weight_hashes: bool = True,
) -> PreflightResult:
    """Check whether both verified LivePortrait weights and a vetted fictional portrait exist."""
    weight_issues: list[str] = []
    portrait_issues: list[str] = []
    resolved_weights: dict[str, str] = {}
    resolved_portraits: dict[str, str] = {}

    wsrc = manifest["portrait_model"]["weights_source"]
    wroot = Path(wsrc["local_root"])
    if not wroot.is_absolute():
        wroot = repo_root / wroot

    for key, spec in wsrc["files"].items():
        fpath = wroot / spec["relative_path"]
        if not fpath.is_file():
            weight_issues.append(f"Missing {key}: expected at {fpath}")
            continue
        actual_size = fpath.stat().st_size
        if actual_size != int(spec["size_bytes"]):
            weight_issues.append(
                f"Size mismatch for {key} at {fpath}: got {actual_size}, expected {spec['size_bytes']}"
            )
            continue
        if verify_weight_hashes:
            digest = sha256_file(fpath)
            if digest != spec["sha256"]:
                weight_issues.append(
                    f"SHA-256 mismatch for {key} at {fpath}: got {digest}, expected {spec['sha256']}"
                )
                continue
        resolved_weights[key] = str(fpath)

    if not verify_weight_hashes:
        weight_issues.append("Hash verification skipped.")
        portrait_issues.append("Hash verification skipped.")
    cpack = manifest["character_pack"]
    croot = Path(cpack["local_root"])
    if not croot.is_absolute():
        croot = repo_root / croot
    assets = cpack["assets"]
    portrait_issues.extend(_character_geometry_issues(assets))
    candidate = (manifest.get("character_status") == "fictional_candidate"
                 and manifest.get("vetted_by_human") is False)
    if candidate or manifest.get("vetted_by_human") is True:
        if not manifest.get("character_revision") or manifest["character_revision"].startswith("unfrozen"):
            portrait_issues.append("Assign a frozen character revision.")
        for field in ("provenance", "license_or_rights"):
            if not assets.get("source_portrait", {}).get(field):
                portrait_issues.append(f"Missing source portrait {field}.")
    for req_key in ("source_portrait", "clean_backdrop", "subject_matte"):
        entry = assets.get(req_key, {})
        rel = entry.get("path")
        expected_sha = entry.get("sha256")
        if not rel or not expected_sha:
            portrait_issues.append(
                f"Missing vetted {req_key} in manifest (status={entry.get('status')!r}, path={rel!r}, sha256={expected_sha!r})."
            )
            continue
        apath = Path(rel)
        if not apath.is_absolute():
            apath = croot / apath
        if not apath.is_file():
            portrait_issues.append(f"Vetted {req_key} file not found at {apath}")
            continue
        if verify_weight_hashes:
            digest = sha256_file(apath)
            if digest != expected_sha:
                portrait_issues.append(
                    f"SHA-256 mismatch for {req_key} at {apath}: got {digest}, expected {expected_sha}"
                )
                continue
        resolved_portraits[req_key] = str(apath)

    weights_ok = len(weight_issues) == 0
    candidate_ready = candidate and weights_ok and not portrait_issues
    if manifest.get("vetted_by_human") is not True:
        portrait_issues.append("Missing human review of the fictional portrait.")
    portrait_ok = len(portrait_issues) == 0
    ok_qualifying = weights_ok and portrait_ok
    if ok_qualifying:
        evidence = EVIDENCE_VETTED_REAL
    elif weights_ok:
        evidence = EVIDENCE_FIXTURE_REAL_WEIGHTS
    else:
        evidence = EVIDENCE_FIXTURE_ANALYTIC

    return PreflightResult(
        ok_for_qualifying_run=ok_qualifying,
        weights_verified=weights_ok,
        portrait_vetted=portrait_ok,
        candidate_ready=candidate_ready,
        weight_issues=weight_issues,
        portrait_issues=portrait_issues,
        resolved_weight_paths=resolved_weights,
        resolved_portrait_paths=resolved_portraits,
        evidence_class_if_run=evidence,
        remediation=list(manifest.get("remediation_instructions", [])),
    )


@dataclass
class TraceEvent:
    """V3 JSONL trace schema matching docs/v3/TRIALS.md."""

    run: str
    session: str
    turn: int
    epoch: int
    seq: int
    event: str
    clock_id: str
    monotonic_ns: int
    capture_sample: int
    source_sample_start: int
    source_sample_end: int
    rate_hz: int
    media_pts: int
    frame_id: int
    queue_age_ns: int
    service_ns: int
    uncertainty_ns: int
    outcome: str
    # Explicit provenance fields required by v3/AGENTS.md
    synthetic_or_measured: str = "measured"
    evidence_class: str = EVIDENCE_FIXTURE_ANALYTIC
    character_revision: str = ""
    basis_revision: str = ""
    units: str = "samples@48000Hz,time@ns"
    details: dict[str, Any] = field(default_factory=dict)

    def to_json_line(self) -> str:
        return json.dumps(asdict(self), sort_keys=False)
