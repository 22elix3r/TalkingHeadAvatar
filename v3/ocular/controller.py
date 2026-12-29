"""Causal CPU streaming binocular eye-dynamics controller.

Separates eyelid phase/confidence, sustained expressive closures vs. false generator stalls,
explicit directed sustained closures, head-local binocular fixation + small vergence,
main-sequence saccades, smooth pursuit, occlusion hold, reopening, tracking loss, group
continuity, and epoch-fenced speech cancellation.

Design invariants:
  - Strictly causal: never peeks at future frames; safe for live streaming and offline export.
  - Zero hard-coded frame indices or take-specific rules.
  - No low-pass smearing across blinks or saccades.
  - Never ingests iris estimates from occluded pupils or smeared/disconjugate eyes.
  - Carries physical lid & gaze state across Pro group boundaries and speech cancellation
    without resetting an ongoing blink or leaking stale-epoch speech directives/observations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .contracts import (
    ClosureClassification,
    ControllerConfig,
    CorrectedOcularControls,
    DEFAULT_CHARACTER_REVISION,
    GazePhase,
    LidPhase,
    OCULAR_BASIS_REVISION,
    OCULAR_SCHEMA_VERSION,
    OcularConfidence,
    OcularContractError,
    OcularDirective,
    OcularObservation,
    OcularSample,
    PRESENTATION_RATE_HZ,
    RawOcularState,
)
from .geometry import (
    clamp,
    distance_to_vergence_rad,
    solve_binocular_from_fixation_point,
    solve_binocular_from_version_vergence,
)


def _minimum_jerk(u: float) -> tuple[float, float]:
    """Return (s(u), ds/du) for C2 minimum-jerk profile on u in [0, 1]."""
    t = clamp(u, 0.0, 1.0)
    t2 = t * t
    t3 = t2 * t
    s = 10.0 * t3 - 15.0 * t3 * t + 6.0 * t3 * t2
    ds = 30.0 * t2 * (1.0 - t) * (1.0 - t)
    return s, ds


def _step_rate_limited(
    pos: float,
    vel: float,
    target: float,
    *,
    max_vel: float,
    max_accel: float,
    dt_s: float,
    lo: float = 0.0,
    hi: float = 1.0,
) -> tuple[float, float]:
    """Advance scalar position toward target with velocity + acceleration limits (no overshoot)."""
    err = target - pos
    if abs(err) <= 1e-6:
        return clamp(target, lo, hi), 0.0
    # Braking velocity bound: v^2 <= 2 * a * |err| prevents ringing or overshoot on arrival
    brake_vel = math.sqrt(max(0.0, 2.0 * max_accel * abs(err)))
    desired_speed = min(max_vel, brake_vel, abs(err) / max(dt_s, 1e-4))
    desired_vel = math.copysign(desired_speed, err)
    dv = clamp(desired_vel - vel, -max_accel * dt_s, max_accel * dt_s)
    next_vel = clamp(vel + dv, -max_vel, max_vel)
    next_pos = pos + next_vel * dt_s
    # Prevent crossing past target within one discrete step
    if (err > 0.0 and next_pos > target) or (err < 0.0 and next_pos < target):
        next_pos = target
        next_vel = (next_pos - pos) / max(dt_s, 1e-4)
    clamped_pos = clamp(next_pos, lo, hi)
    if clamped_pos != next_pos:
        next_vel = 0.0
    return clamped_pos, next_vel


@dataclass(frozen=True)
class ControllerStateSnapshot:
    """Read-only snapshot of carried physical ocular state (for inspection and epoch handoff)."""

    active_epoch: int
    sequence: int
    last_sample_48k: int | None
    left_lid_closure: float
    right_lid_closure: float
    left_lid_closure_vel_s: float
    right_lid_closure_vel_s: float
    lid_phase: LidPhase
    closure_classification: ClosureClassification
    closed_dwell_ms: float
    stall_suppressed: bool
    version_yaw_rad: float
    version_pitch_rad: float
    vergence_rad: float
    version_yaw_vel_rad_s: float
    version_pitch_vel_rad_s: float
    vergence_vel_rad_s: float
    fixation_yaw_rad: float
    fixation_pitch_rad: float
    fixation_vergence_rad: float
    gaze_phase: GazePhase
    saccade_active: bool


class OcularController:
    """Causal streaming binocular controller carrying continuous physical state across ticks."""

    def __init__(
        self,
        *,
        config: ControllerConfig | None = None,
        run: str = "ocular-stream",
        session: str = "ocular-session",
        character_revision: str = DEFAULT_CHARACTER_REVISION,
        source_basis_revision: str = "unknown-source",
        trace_kind: str = "synthetic",
        cadence_hz: int = 25,
    ) -> None:
        if not character_revision.strip():
            raise OcularContractError("character_revision must be non-empty")
        if trace_kind not in ("synthetic", "measured"):
            raise OcularContractError(f"trace_kind must be 'synthetic' or 'measured', got {trace_kind!r}")
        if cadence_hz <= 0 or PRESENTATION_RATE_HZ % cadence_hz != 0:
            raise OcularContractError(f"cadence_hz must evenly divide 48000, got {cadence_hz}")

        self.config = config or ControllerConfig()
        self.run = run
        self.session = session
        self.character_revision = character_revision
        self.basis_revision = OCULAR_BASIS_REVISION
        self.source_basis_revision = source_basis_revision
        self.trace_kind = trace_kind
        self.cadence_hz = cadence_hz

        # Epoch, timeline, and directive state
        self._active_epoch: int = 0
        self._sequence: int = 0
        self._last_end_sample_48k: int | None = None
        self._last_center_sample_48k: int | None = None
        self._last_monotonic_ns: int = 0
        self._pending_epoch_transition: bool = False
        self._directives: list[OcularDirective] = []
        self._fired_blink_directive_ids: set[str] = set()

        # Eyelid physical state
        self._lid_initialized: bool = False
        self._left_closure: float = 0.0
        self._right_closure: float = 0.0
        self._left_closure_vel: float = 0.0
        self._right_closure_vel: float = 0.0
        self._lid_phase: LidPhase = LidPhase.OPEN
        self._closure_class: ClosureClassification = ClosureClassification.NONE
        self._lid_phase_elapsed_ms: float = 0.0
        self._closed_dwell_ms: float = 0.0
        self._expressive_fade_ms: float = 0.0
        self._expressive_streak: int = 0
        self._blink_peak_target: float = 0.96
        self._stall_suppressed: bool = False
        self._stall_refractory_ms: float = 0.0
        self._prev_raw_closure_mean: float | None = None
        self._prev_directed_closure_active: bool = False

        # Binocular gaze & fixation physical state
        default_vg = distance_to_vergence_rad(
            self.config.geometry.default_fixation_distance_m, self.config.geometry
        )
        self._gaze_initialized: bool = False
        self._version_yaw: float = 0.0
        self._version_pitch: float = 0.0
        self._vergence: float = default_vg
        self._version_yaw_vel: float = 0.0
        self._version_pitch_vel: float = 0.0
        self._vergence_vel: float = 0.0
        self._fixation_yaw: float = 0.0
        self._fixation_pitch: float = 0.0
        self._fixation_vergence: float = default_vg
        self._gaze_phase: GazePhase = GazePhase.FIXATION
        self._saccade_active: bool = False
        self._saccade_start_yaw: float = 0.0
        self._saccade_start_pitch: float = 0.0
        self._saccade_target_yaw: float = 0.0
        self._saccade_target_pitch: float = 0.0
        self._saccade_elapsed_ms: float = 0.0
        self._saccade_duration_ms: float = self.config.saccade_min_duration_ms
        self._reopen_confirm_count: int = self.config.reopen_confirm_frames
        self._pending_saccade: tuple[float, float] | None = None
        self._prev_obs_gaze: tuple[float, float] | None = None
        self._pursuit_streak: int = 0
        self._tracking_loss_ms: float = 0.0
        self._gaze_unobserved_ms: float = 0.0
        self._last_gaze_obs_conf: float = 0.0
        self._gaze_occluded_by_lid: bool = False
        self._last_lid_ctrl_conf: float = 0.0
        self._last_gaze_ctrl_conf: float = 0.0

    @property
    def active_epoch(self) -> int:
        return self._active_epoch

    def snapshot(self) -> ControllerStateSnapshot:
        """Return an immutable snapshot of the current carried physical state."""
        return ControllerStateSnapshot(
            active_epoch=self._active_epoch,
            sequence=self._sequence,
            last_sample_48k=self._last_end_sample_48k,
            left_lid_closure=self._left_closure,
            right_lid_closure=self._right_closure,
            left_lid_closure_vel_s=self._left_closure_vel,
            right_lid_closure_vel_s=self._right_closure_vel,
            lid_phase=self._lid_phase,
            closure_classification=self._closure_class,
            closed_dwell_ms=self._closed_dwell_ms,
            stall_suppressed=self._stall_suppressed,
            version_yaw_rad=self._version_yaw,
            version_pitch_rad=self._version_pitch,
            vergence_rad=self._vergence,
            version_yaw_vel_rad_s=self._version_yaw_vel,
            version_pitch_vel_rad_s=self._version_pitch_vel,
            vergence_vel_rad_s=self._vergence_vel,
            fixation_yaw_rad=self._fixation_yaw,
            fixation_pitch_rad=self._fixation_pitch,
            fixation_vergence_rad=self._fixation_vergence,
            gaze_phase=self._gaze_phase,
            saccade_active=self._saccade_active,
        )

    def add_directive(self, directive: OcularDirective) -> bool:
        """Register a directive; stale speech-coupled directives from older epochs are rejected."""
        if directive.speech_coupled and directive.epoch < self._active_epoch:
            return False
        self._directives = [
            d for d in self._directives if d.directive_id != directive.directive_id
        ]
        self._directives.append(directive)
        return True

    def clear_directive(self, directive_id: str) -> None:
        self._directives = [d for d in self._directives if d.directive_id != directive_id]

    def cancel_speech(
        self,
        new_epoch: int,
        *,
        cutoff_sample_48k: int | None = None,
    ) -> ControllerStateSnapshot:
        """Advance epoch on speech cancellation without resetting physical lid/gaze state.

        Immediately drops:
          - all ``speech_coupled=True`` directives (preventing old speech leakage)
          - any unconfirmed speculative saccade candidate from the cancelled epoch
        Preserves:
          - all physical eyelid position, velocity, active blink phase, and dwell
          - all physical binocular gaze position, velocity, fixation target, vergence, and
            already-committed saccade arcs
          - all non-speech-coupled (``speech_coupled=False``) listener/expressive directives
        """
        if not isinstance(new_epoch, int) or isinstance(new_epoch, bool):
            raise OcularContractError(f"new_epoch must be an exact int, got {new_epoch!r}")
        if new_epoch <= self._active_epoch:
            raise OcularContractError(
                f"cancel_speech requires strictly increasing epoch: {new_epoch} <= {self._active_epoch}"
            )
        if cutoff_sample_48k is not None and (
            not isinstance(cutoff_sample_48k, int)
            or isinstance(cutoff_sample_48k, bool)
            or cutoff_sample_48k < 0
        ):
            raise OcularContractError(
                f"cutoff_sample_48k must be a non-negative exact int, got {cutoff_sample_48k!r}"
            )

        self._active_epoch = new_epoch
        self._pending_epoch_transition = True
        self._pending_saccade = None
        # Purge all speech-coupled directives while preserving listener/acting directives
        self._directives = [d for d in self._directives if not d.speech_coupled]
        return self.snapshot()

    def _active_directives_at(
        self, sample_48k: int
    ) -> tuple[OcularDirective | None, OcularDirective | None, OcularDirective | None]:
        closure_dir: OcularDirective | None = None
        blink_dir: OcularDirective | None = None
        fix_dir: OcularDirective | None = None
        for d in self._directives:
            if d.speech_coupled and d.epoch < self._active_epoch:
                continue
            if not d.is_active_at(sample_48k):
                continue
            if d.sustained_closure:
                closure_dir = d
            if d.trigger_blink and d.directive_id not in self._fired_blink_directive_ids:
                blink_dir = d
            if d.fixation_point_head_m is not None:
                fix_dir = d
        return closure_dir, blink_dir, fix_dir

    def _build_raw_state(self, obs: OcularObservation) -> RawOcularState:
        le, re = obs.left_eye, obs.right_eye
        mean_cl = (
            None
            if (le.lid_closure_raw is None or re.lid_closure_raw is None)
            else 0.5 * (le.lid_closure_raw + re.lid_closure_raw)
        )
        mean_ap = (
            None
            if (le.aperture_norm is None or re.aperture_norm is None)
            else 0.5 * (le.aperture_norm + re.aperture_norm)
        )
        raw_vy: float | None = None
        raw_vp: float | None = None
        raw_vg: float | None = None
        if (
            not le.iris_occluded
            and not re.iris_occluded
            and le.gaze_yaw_rad is not None
            and re.gaze_yaw_rad is not None
            and le.gaze_pitch_rad is not None
            and re.gaze_pitch_rad is not None
        ):
            raw_vy = 0.5 * (le.gaze_yaw_rad + re.gaze_yaw_rad)
            raw_vp = 0.5 * (le.gaze_pitch_rad + re.gaze_pitch_rad)
            raw_vg = re.gaze_yaw_rad - le.gaze_yaw_rad

        return RawOcularState(
            left_lid_closure=le.lid_closure_raw,
            right_lid_closure=re.lid_closure_raw,
            mean_lid_closure=mean_cl,
            left_aperture_norm=le.aperture_norm,
            right_aperture_norm=re.aperture_norm,
            mean_aperture_norm=mean_ap,
            left_pupil_visible_fraction=le.pupil_visible_fraction,
            right_pupil_visible_fraction=re.pupil_visible_fraction,
            left_iris_occluded=le.iris_occluded,
            right_iris_occluded=re.iris_occluded,
            left_iris_smeared=le.iris_smeared,
            right_iris_smeared=re.iris_smeared,
            observed_lid_phase=obs.observed_lid_phase,
            expressive_closure_score=obs.expressive_closure_score,
            left_gaze_yaw_rad=le.gaze_yaw_rad,
            left_gaze_pitch_rad=le.gaze_pitch_rad,
            right_gaze_yaw_rad=re.gaze_yaw_rad,
            right_gaze_pitch_rad=re.gaze_pitch_rad,
            version_yaw_rad=raw_vy,
            version_pitch_rad=raw_vp,
            vergence_rad=raw_vg,
        )

    def _build_corrected_controls(
        self,
        *,
        stall_corrected: bool,
        gaze_held_through_occlusion: bool,
    ) -> CorrectedOcularControls:
        cfg = self.config
        sol = solve_binocular_from_version_vergence(
            self._version_yaw,
            self._version_pitch,
            self._vergence,
            cfg.geometry,
        )
        pitch_norm = clamp(
            sol.version_pitch_rad / cfg.geometry.max_gaze_pitch_rad, -1.0, 1.0
        )
        gaze_lid_off = cfg.upper_lid_gaze_pitch_gain * max(0.0, pitch_norm) - (
            0.5 * cfg.upper_lid_gaze_pitch_gain * max(0.0, -pitch_norm)
        )
        l_coupled = clamp(
            self._left_closure + (1.0 - self._left_closure) * gaze_lid_off, 0.0, 1.0
        )
        r_coupled = clamp(
            self._right_closure + (1.0 - self._right_closure) * gaze_lid_off, 0.0, 1.0
        )
        return CorrectedOcularControls(
            left_lid_closure=self._left_closure,
            right_lid_closure=self._right_closure,
            left_lid_closure_vel_s=self._left_closure_vel,
            right_lid_closure_vel_s=self._right_closure_vel,
            left_upper_lid_gaze_coupled=l_coupled,
            right_upper_lid_gaze_coupled=r_coupled,
            lid_phase=self._lid_phase,
            closure_classification=self._closure_class,
            closed_dwell_ms=self._closed_dwell_ms,
            stall_corrected=stall_corrected,
            version_yaw_rad=sol.version_yaw_rad,
            version_pitch_rad=sol.version_pitch_rad,
            vergence_rad=sol.vergence_rad,
            version_yaw_vel_rad_s=self._version_yaw_vel,
            version_pitch_vel_rad_s=self._version_pitch_vel,
            vergence_vel_rad_s=self._vergence_vel,
            left_gaze_yaw_rad=sol.left_yaw_rad,
            left_gaze_pitch_rad=sol.left_pitch_rad,
            right_gaze_yaw_rad=sol.right_yaw_rad,
            right_gaze_pitch_rad=sol.right_pitch_rad,
            left_gaze_vec_head=sol.left_gaze_vec,
            right_gaze_vec_head=sol.right_gaze_vec,
            fixation_point_head_m=sol.fixation_point_head_m,
            fixation_distance_m=sol.fixation_distance_m,
            left_eye_rot_6d=sol.left_eye_rot_6d,
            right_eye_rot_6d=sol.right_eye_rot_6d,
            gaze_phase=self._gaze_phase,
            saccade_active=self._saccade_active,
            gaze_held_through_occlusion=gaze_held_through_occlusion,
        )

    def _start_saccade(self, target_yaw: float, target_pitch: float) -> None:
        cfg = self.config
        ty = clamp(target_yaw, -cfg.geometry.max_gaze_yaw_rad, cfg.geometry.max_gaze_yaw_rad)
        tp = clamp(target_pitch, -cfg.geometry.max_gaze_pitch_rad, cfg.geometry.max_gaze_pitch_rad)
        amp = math.hypot(ty - self._version_yaw, tp - self._version_pitch)
        dur_ms = clamp(
            cfg.saccade_min_duration_ms + cfg.saccade_main_seq_slope_ms_per_rad * amp,
            cfg.saccade_min_duration_ms,
            cfg.saccade_max_duration_ms,
        )
        self._saccade_active = True
        self._saccade_start_yaw = self._version_yaw
        self._saccade_start_pitch = self._version_pitch
        self._saccade_target_yaw = ty
        self._saccade_target_pitch = tp
        self._saccade_elapsed_ms = 0.0
        self._saccade_duration_ms = dur_ms
        self._fixation_yaw = ty
        self._fixation_pitch = tp
        self._gaze_phase = GazePhase.SACCADE
        self._pending_saccade = None
        self._pursuit_streak = 0

    def _advance_saccade(self, dt_ms: float) -> None:
        self._saccade_elapsed_ms += dt_ms
        dur_ms = max(1e-3, self._saccade_duration_ms)
        u = clamp(self._saccade_elapsed_ms / dur_ms, 0.0, 1.0)
        s, ds_du = _minimum_jerk(u)
        dy = self._saccade_target_yaw - self._saccade_start_yaw
        dp = self._saccade_target_pitch - self._saccade_start_pitch
        self._version_yaw = self._saccade_start_yaw + s * dy
        self._version_pitch = self._saccade_start_pitch + s * dp
        dur_s = dur_ms / 1000.0
        self._version_yaw_vel = (ds_du / dur_s) * dy
        self._version_pitch_vel = (ds_du / dur_s) * dp
        if u >= 1.0:
            self._saccade_active = False
            self._version_yaw = self._saccade_target_yaw
            self._version_pitch = self._saccade_target_pitch
            self._version_yaw_vel = 0.0
            self._version_pitch_vel = 0.0
            self._fixation_yaw = self._saccade_target_yaw
            self._fixation_pitch = self._saccade_target_pitch
            self._gaze_phase = GazePhase.FIXATION

    def step(self, obs: OcularObservation) -> OcularSample:
        """Process one incoming observation causally and emit typed raw + corrected controls."""
        seq = self._sequence
        self._sequence += 1
        mono_ns = max(self._last_monotonic_ns, obs.monotonic_ns)
        self._last_monotonic_ns = mono_ns

        # Strict epoch fencing: reject stale-epoch observations without mutating physical state
        if obs.epoch < self._active_epoch:
            raw_state = self._build_raw_state(obs)
            conf = OcularConfidence(
                tracking_confidence=obs.tracking_confidence,
                left_lid_edge_confidence=obs.left_eye.lid_edge_confidence,
                right_lid_edge_confidence=obs.right_eye.lid_edge_confidence,
                lid_edge_confidence=0.5
                * (obs.left_eye.lid_edge_confidence + obs.right_eye.lid_edge_confidence),
                left_open_iris_confidence=obs.left_eye.open_iris_confidence,
                right_open_iris_confidence=obs.right_eye.open_iris_confidence,
                open_iris_confidence=0.5
                * (obs.left_eye.open_iris_confidence + obs.right_eye.open_iris_confidence),
                left_occluded_iris_confidence=obs.left_eye.occluded_iris_confidence,
                right_occluded_iris_confidence=obs.right_eye.occluded_iris_confidence,
                occluded_iris_confidence=0.5
                * (
                    obs.left_eye.occluded_iris_confidence
                    + obs.right_eye.occluded_iris_confidence
                ),
                iris_texture_flicker=max(
                    obs.left_eye.iris_texture_flicker, obs.right_eye.iris_texture_flicker
                ),
                binocular_disconjugacy_rad=obs.binocular_disconjugacy_rad,
                gaze_observation_accepted=False,
                lid_control_confidence=self._last_lid_ctrl_conf,
                gaze_control_confidence=self._last_gaze_ctrl_conf,
            )
            corrected = self._build_corrected_controls(
                stall_corrected=False,
                gaze_held_through_occlusion=(
                    self._gaze_initialized and self._gaze_phase == GazePhase.OCCLUDED_HOLD
                ),
            )
            return OcularSample(
                schema_version=OCULAR_SCHEMA_VERSION,
                run=self.run,
                session=self.session,
                turn=obs.turn,
                epoch=obs.epoch,
                sequence=seq,
                frame_index=obs.frame_index,
                cadence_hz=self.cadence_hz,
                sample_rate_hz=PRESENTATION_RATE_HZ,
                first_sample_48k=obs.first_sample_48k,
                end_sample_48k=obs.end_sample_48k,
                center_sample_48k=obs.center_sample_48k,
                valid_samples_48k=obs.valid_samples_48k or (obs.end_sample_48k - obs.first_sample_48k),
                group_index=obs.group_index,
                group_frame_offset=obs.group_frame_offset,
                is_group_boundary=obs.is_group_boundary,
                character_revision=self.character_revision,
                basis_revision=self.basis_revision,
                source_basis_revision=self.source_basis_revision,
                trace_kind=self.trace_kind,
                outcome="rejected_stale_epoch",
                discontinuity=obs.discontinuity,
                monotonic_ns=mono_ns,
                head_pose_v3=obs.head_pose_v3,
                confidence=conf,
                raw=raw_state,
                corrected=corrected,
                active_directive_id=None,
                directed_sustained_closure=False,
                epoch_transition=False,
            )

        if obs.epoch > self._active_epoch:
            self.cancel_speech(obs.epoch, cutoff_sample_48k=obs.first_sample_48k)

        epoch_transition = self._pending_epoch_transition
        self._pending_epoch_transition = False

        # Compute exact step duration on the integer 48 kHz clock
        if self._last_center_sample_48k is None or obs.discontinuity:
            dt_samples = obs.end_sample_48k - obs.first_sample_48k
            if obs.discontinuity:
                # Hard timeline discontinuity (reconnect/seek): re-anchor segment cleanly
                self._prev_raw_closure_mean = None
                self._prev_obs_gaze = None
                self._pending_saccade = None
                self._saccade_active = False
                self._gaze_initialized = False
                self._gaze_unobserved_ms = 0.0
                self._last_gaze_obs_conf = 0.0
                self._last_gaze_ctrl_conf = 0.0
                self._expressive_streak = 0
                self._pursuit_streak = 0
        else:
            dt_samples = max(1, obs.center_sample_48k - self._last_center_sample_48k)
        dt_s = dt_samples / float(PRESENTATION_RATE_HZ)
        dt_ms = dt_s * 1000.0
        self._last_end_sample_48k = obs.end_sample_48k
        self._last_center_sample_48k = obs.center_sample_48k

        cfg = self.config
        closure_dir, blink_dir, fix_dir = self._active_directives_at(obs.center_sample_48k)

        # ---- 1. Eyelid state update ----
        tracking_ok = obs.detected and obs.tracking_confidence >= cfg.min_tracking_confidence
        le, re = obs.left_eye, obs.right_eye
        lid_edge_conf = 0.5 * (le.lid_edge_confidence + re.lid_edge_confidence)
        lid_valid = (
            tracking_ok
            and lid_edge_conf >= cfg.min_lid_edge_confidence
            and le.lid_closure_raw is not None
            and re.lid_closure_raw is not None
        )
        raw_l = le.lid_closure_raw if lid_valid else None
        raw_r = re.lid_closure_raw if lid_valid else None
        raw_mean = (0.5 * (raw_l + raw_r)) if (raw_l is not None and raw_r is not None) else None
        raw_vel = 0.0
        if raw_mean is not None:
            if self._prev_raw_closure_mean is not None:
                raw_vel = (raw_mean - self._prev_raw_closure_mean) / dt_s
            self._prev_raw_closure_mean = raw_mean
        else:
            self._prev_raw_closure_mean = None

        stall_corrected = self._update_eyelids(
            obs=obs,
            dt_s=dt_s,
            dt_ms=dt_ms,
            lid_valid=lid_valid,
            raw_l=raw_l,
            raw_r=raw_r,
            raw_mean=raw_mean,
            raw_vel=raw_vel,
            closure_dir=closure_dir,
            blink_dir=blink_dir,
        )

        # ---- 2. Binocular gaze & shared fixation update ----
        gaze_accepted, gaze_held = self._update_gaze(
            obs=obs,
            dt_s=dt_s,
            dt_ms=dt_ms,
            tracking_ok=tracking_ok,
            lid_valid=lid_valid,
            raw_mean=raw_mean,
            raw_vel=raw_vel,
            fix_dir=fix_dir,
        )

        # ---- 3. Separate conservative confidence accounting ----
        if lid_valid or closure_dir is not None:
            self._lid_initialized = True
        open_iris_conf = 0.5 * (le.open_iris_confidence + re.open_iris_confidence)
        occ_iris_conf = 0.5 * (le.occluded_iris_confidence + re.occluded_iris_confidence)

        if closure_dir is not None:
            lid_ctrl_conf = 1.0
        elif lid_valid:
            lid_ctrl_conf = clamp(0.85 * lid_edge_conf + 0.15 * obs.tracking_confidence, 0.0, 1.0)
        elif not self._lid_initialized:
            lid_ctrl_conf = 0.0
        else:
            lid_ctrl_conf = clamp(
                self._last_lid_ctrl_conf
                * math.exp(-cfg.prolonged_unobserved_conf_decay_rate_s * dt_s),
                0.0,
                1.0,
            )

        if fix_dir is not None:
            gaze_ctrl_conf = 1.0
            self._gaze_unobserved_ms = 0.0
        elif not self._gaze_initialized:
            # Ungrounded default prior before any gaze observation has ever been accepted
            gaze_ctrl_conf = 0.0
            self._gaze_unobserved_ms += dt_ms
        elif gaze_accepted and not gaze_held:
            self._gaze_unobserved_ms = 0.0
            gaze_ctrl_conf = clamp(self._last_gaze_obs_conf, 0.0, 1.0)
        elif gaze_accepted and gaze_held:
            # Reopening confirmation frame: combine conservative hold decay with new observation
            decayed = self._last_gaze_ctrl_conf * math.exp(-cfg.occlusion_conf_decay_rate_s * dt_s)
            gaze_ctrl_conf = clamp(
                min(decayed, self._last_gaze_obs_conf)
                if self._last_gaze_obs_conf > 0.0
                else decayed,
                0.0,
                1.0,
            )
        else:
            self._gaze_unobserved_ms += dt_ms
            if (
                gaze_held
                and self._gaze_occluded_by_lid
                and self._gaze_unobserved_ms <= cfg.short_occlusion_conf_hold_ms
            ):
                # Short physiological blink occlusion carries known fixation with gentle decay
                gaze_ctrl_conf = clamp(
                    self._last_gaze_ctrl_conf * math.exp(-cfg.occlusion_conf_decay_rate_s * dt_s),
                    0.0,
                    1.0,
                )
            else:
                # Prolonged occlusion, persistent open-eye smear/rejection, or tracking loss
                # decays steadily toward 0.0 with no artificial floor.
                gaze_ctrl_conf = clamp(
                    self._last_gaze_ctrl_conf
                    * math.exp(-cfg.prolonged_unobserved_conf_decay_rate_s * dt_s),
                    0.0,
                    1.0,
                )

        self._last_lid_ctrl_conf = lid_ctrl_conf
        self._last_gaze_ctrl_conf = gaze_ctrl_conf

        conf = OcularConfidence(
            tracking_confidence=obs.tracking_confidence,
            left_lid_edge_confidence=le.lid_edge_confidence,
            right_lid_edge_confidence=re.lid_edge_confidence,
            lid_edge_confidence=lid_edge_conf,
            left_open_iris_confidence=le.open_iris_confidence,
            right_open_iris_confidence=re.open_iris_confidence,
            open_iris_confidence=open_iris_conf,
            left_occluded_iris_confidence=le.occluded_iris_confidence,
            right_occluded_iris_confidence=re.occluded_iris_confidence,
            occluded_iris_confidence=occ_iris_conf,
            iris_texture_flicker=max(le.iris_texture_flicker, re.iris_texture_flicker),
            binocular_disconjugacy_rad=obs.binocular_disconjugacy_rad,
            gaze_observation_accepted=gaze_accepted,
            lid_control_confidence=lid_ctrl_conf,
            gaze_control_confidence=gaze_ctrl_conf,
        )

        active_dir_id = (
            closure_dir.directive_id
            if closure_dir is not None
            else (
                fix_dir.directive_id
                if fix_dir is not None
                else (blink_dir.directive_id if blink_dir is not None else None)
            )
        )

        return OcularSample(
            schema_version=OCULAR_SCHEMA_VERSION,
            run=self.run,
            session=self.session,
            turn=obs.turn,
            epoch=obs.epoch,
            sequence=seq,
            frame_index=obs.frame_index,
            cadence_hz=self.cadence_hz,
            sample_rate_hz=PRESENTATION_RATE_HZ,
            first_sample_48k=obs.first_sample_48k,
            end_sample_48k=obs.end_sample_48k,
            center_sample_48k=obs.center_sample_48k,
            valid_samples_48k=obs.valid_samples_48k or (obs.end_sample_48k - obs.first_sample_48k),
            group_index=obs.group_index,
            group_frame_offset=obs.group_frame_offset,
            is_group_boundary=obs.is_group_boundary,
            character_revision=self.character_revision,
            basis_revision=self.basis_revision,
            source_basis_revision=self.source_basis_revision,
            trace_kind=self.trace_kind,
            outcome="ok",
            discontinuity=obs.discontinuity,
            monotonic_ns=mono_ns,
            head_pose_v3=obs.head_pose_v3,
            confidence=conf,
            raw=self._build_raw_state(obs),
            corrected=self._build_corrected_controls(
                stall_corrected=stall_corrected,
                gaze_held_through_occlusion=gaze_held,
            ),
            active_directive_id=active_dir_id,
            directed_sustained_closure=(closure_dir is not None),
            epoch_transition=epoch_transition,
        )

    def _set_lid_phase(
        self,
        new_phase: LidPhase,
        *,
        classification: ClosureClassification | None = None,
    ) -> None:
        if new_phase != self._lid_phase:
            self._lid_phase = new_phase
            self._lid_phase_elapsed_ms = 0.0
        if classification is not None:
            self._closure_class = classification

    def _update_eyelids(
        self,
        *,
        obs: OcularObservation,
        dt_s: float,
        dt_ms: float,
        lid_valid: bool,
        raw_l: float | None,
        raw_r: float | None,
        raw_mean: float | None,
        raw_vel: float,
        closure_dir: OcularDirective | None,
        blink_dir: OcularDirective | None,
    ) -> bool:
        cfg = self.config
        self._lid_phase_elapsed_ms += dt_ms
        self._stall_refractory_ms = max(0.0, self._stall_refractory_ms - dt_ms)
        mean_cur = 0.5 * (self._left_closure + self._right_closure)

        # Case A: Explicit directed sustained closure always takes priority and never false-stalls
        if closure_dir is not None:
            self._prev_directed_closure_active = True
            self._stall_suppressed = False
            self._set_lid_phase(
                LidPhase.SUSTAINED_EXPRESSIVE,
                classification=ClosureClassification.DIRECTED_SUSTAINED,
            )
            tgt = closure_dir.target_closure
            rate = cfg.blink_downstroke_vel_s if tgt >= mean_cur else cfg.blink_reopen_vel_s
            self._left_closure, self._left_closure_vel = _step_rate_limited(
                self._left_closure,
                self._left_closure_vel,
                tgt,
                max_vel=rate,
                max_accel=cfg.lid_max_accel_s2,
                dt_s=dt_s,
            )
            self._right_closure, self._right_closure_vel = _step_rate_limited(
                self._right_closure,
                self._right_closure_vel,
                tgt,
                max_vel=rate,
                max_accel=cfg.lid_max_accel_s2,
                dt_s=dt_s,
            )
            if 0.5 * (self._left_closure + self._right_closure) >= cfg.near_closed_closure:
                self._closed_dwell_ms += dt_ms
            return False

        # If a directed sustained closure just ended, transition cleanly to active reopening
        if self._prev_directed_closure_active:
            self._prev_directed_closure_active = False
            if mean_cur >= 0.25:
                self._set_lid_phase(
                    LidPhase.REOPENING,
                    classification=ClosureClassification.DIRECTED_SUSTAINED,
                )

        # Case B: Tracking loss -> finish any in-flight blink cleanly; never freeze mid-blink
        if not lid_valid or raw_mean is None or raw_l is None or raw_r is None:
            if self._lid_phase == LidPhase.CLOSING:
                tgt = self._blink_peak_target
                self._left_closure, self._left_closure_vel = _step_rate_limited(
                    self._left_closure,
                    self._left_closure_vel,
                    tgt,
                    max_vel=cfg.blink_downstroke_vel_s,
                    max_accel=cfg.lid_max_accel_s2,
                    dt_s=dt_s,
                )
                self._right_closure, self._right_closure_vel = _step_rate_limited(
                    self._right_closure,
                    self._right_closure_vel,
                    tgt,
                    max_vel=cfg.blink_downstroke_vel_s,
                    max_accel=cfg.lid_max_accel_s2,
                    dt_s=dt_s,
                )
                if 0.5 * (self._left_closure + self._right_closure) >= tgt - 0.04:
                    self._set_lid_phase(LidPhase.CLOSED)
                return False

            if self._lid_phase == LidPhase.CLOSED:
                self._closed_dwell_ms += dt_ms
                if self._closed_dwell_ms >= min(80.0, cfg.max_spontaneous_closed_dwell_ms):
                    self._set_lid_phase(LidPhase.REOPENING)
                return False

            if self._lid_phase in (LidPhase.REOPENING, LidPhase.STALL_RECOVERY):
                self._left_closure, self._left_closure_vel = _step_rate_limited(
                    self._left_closure,
                    self._left_closure_vel,
                    0.0,
                    max_vel=cfg.blink_reopen_vel_s,
                    max_accel=cfg.lid_max_accel_s2,
                    dt_s=dt_s,
                )
                self._right_closure, self._right_closure_vel = _step_rate_limited(
                    self._right_closure,
                    self._right_closure_vel,
                    0.0,
                    max_vel=cfg.blink_reopen_vel_s,
                    max_accel=cfg.lid_max_accel_s2,
                    dt_s=dt_s,
                )
                if 0.5 * (self._left_closure + self._right_closure) <= 0.05:
                    self._closed_dwell_ms = 0.0
                    self._set_lid_phase(
                        LidPhase.TRACKING_LOSS_HOLD,
                        classification=ClosureClassification.NONE,
                    )
                return self._lid_phase == LidPhase.STALL_RECOVERY

            # Open or observed sustained -> gentle hold/relax during tracking loss
            self._set_lid_phase(
                LidPhase.TRACKING_LOSS_HOLD,
                classification=ClosureClassification.NONE,
            )
            self._closed_dwell_ms = 0.0
            self._left_closure, self._left_closure_vel = _step_rate_limited(
                self._left_closure,
                self._left_closure_vel,
                0.0,
                max_vel=2.5,
                max_accel=30.0,
                dt_s=dt_s,
            )
            self._right_closure, self._right_closure_vel = _step_rate_limited(
                self._right_closure,
                self._right_closure_vel,
                0.0,
                max_vel=2.5,
                max_accel=30.0,
                dt_s=dt_s,
            )
            return False

        # Case C: Valid observed lids
        is_expressive = obs.expressive_closure_score >= cfg.expressive_closure_threshold
        if is_expressive:
            self._expressive_streak += 1
        else:
            self._expressive_streak = 0
        sustained_expressive = self._expressive_streak >= max(1, cfg.stall_expressive_release_frames)
        asym = clamp(raw_l - raw_r, -0.10, 0.10)

        # Release stall suppression once the raw stream genuinely recovers to open or shows
        # sustained expressive periocular co-activation (preventing 1-frame noise re-closures).
        if self._stall_suppressed:
            if raw_mean <= cfg.stall_release_closure:
                self._stall_suppressed = False
            elif sustained_expressive and raw_mean >= cfg.near_closed_closure:
                self._stall_suppressed = False
            elif (
                self._stall_refractory_ms <= 0.0
                and raw_vel >= cfg.blink_onset_vel_s * 1.2
                and raw_mean >= cfg.blink_onset_closure
            ):
                self._stall_suppressed = False

        # One-shot voluntary blink directive
        if blink_dir is not None and self._lid_phase in (
            LidPhase.OPEN,
            LidPhase.TRACKING_LOSS_HOLD,
        ):
            self._fired_blink_directive_ids.add(blink_dir.directive_id)
            self._stall_suppressed = False
            self._blink_peak_target = max(0.94, blink_dir.target_closure)
            self._closed_dwell_ms = 0.0
            self._set_lid_phase(
                LidPhase.CLOSING,
                classification=ClosureClassification.SPONTANEOUS_BLINK,
            )

        if self._lid_phase == LidPhase.TRACKING_LOSS_HOLD:
            self._set_lid_phase(LidPhase.OPEN, classification=ClosureClassification.NONE)

        # Phase-specific transitions & continuous dynamics
        if self._lid_phase == LidPhase.OPEN:
            self._closed_dwell_ms = 0.0
            if self._stall_suppressed:
                # Generator is still stalled near-closed: hold clean open posture without oscillating
                self._closure_class = ClosureClassification.FALSE_STALL
                self._left_closure, self._left_closure_vel = _step_rate_limited(
                    self._left_closure,
                    self._left_closure_vel,
                    0.0,
                    max_vel=cfg.blink_reopen_vel_s,
                    max_accel=cfg.lid_max_accel_s2,
                    dt_s=dt_s,
                )
                self._right_closure, self._right_closure_vel = _step_rate_limited(
                    self._right_closure,
                    self._right_closure_vel,
                    0.0,
                    max_vel=cfg.blink_reopen_vel_s,
                    max_accel=cfg.lid_max_accel_s2,
                    dt_s=dt_s,
                )
                return True

            blink_trigger = (
                (raw_vel >= cfg.blink_onset_vel_s and raw_mean >= cfg.blink_onset_closure)
                or raw_mean >= cfg.near_closed_closure
            )
            if blink_trigger:
                if is_expressive:
                    self._expressive_fade_ms = 0.0
                    self._set_lid_phase(
                        LidPhase.SUSTAINED_EXPRESSIVE,
                        classification=ClosureClassification.OBSERVED_EXPRESSIVE,
                    )
                else:
                    self._blink_peak_target = clamp(max(0.92, raw_mean), 0.90, 1.0)
                    self._set_lid_phase(
                        LidPhase.CLOSING,
                        classification=ClosureClassification.SPONTANEOUS_BLINK,
                    )
            else:
                # Clean open posture (follow gentle tonic squint below blink threshold)
                self._closure_class = ClosureClassification.NONE
                tgt_l = clamp(raw_l, 0.0, cfg.near_closed_closure * 0.7)
                tgt_r = clamp(raw_r, 0.0, cfg.near_closed_closure * 0.7)
                self._left_closure, self._left_closure_vel = _step_rate_limited(
                    self._left_closure,
                    self._left_closure_vel,
                    tgt_l,
                    max_vel=cfg.blink_reopen_vel_s,
                    max_accel=cfg.lid_max_accel_s2,
                    dt_s=dt_s,
                )
                self._right_closure, self._right_closure_vel = _step_rate_limited(
                    self._right_closure,
                    self._right_closure_vel,
                    tgt_r,
                    max_vel=cfg.blink_reopen_vel_s,
                    max_accel=cfg.lid_max_accel_s2,
                    dt_s=dt_s,
                )
                return False

        if self._lid_phase == LidPhase.CLOSING:
            tgt = clamp(max(self._blink_peak_target, raw_mean), 0.90, 1.0)
            self._left_closure, self._left_closure_vel = _step_rate_limited(
                self._left_closure,
                self._left_closure_vel,
                clamp(tgt + 0.5 * asym, 0.0, 1.0),
                max_vel=cfg.blink_downstroke_vel_s,
                max_accel=cfg.lid_max_accel_s2,
                dt_s=dt_s,
            )
            self._right_closure, self._right_closure_vel = _step_rate_limited(
                self._right_closure,
                self._right_closure_vel,
                clamp(tgt - 0.5 * asym, 0.0, 1.0),
                max_vel=cfg.blink_downstroke_vel_s,
                max_accel=cfg.lid_max_accel_s2,
                dt_s=dt_s,
            )
            mean_after = 0.5 * (self._left_closure + self._right_closure)
            if mean_after >= cfg.near_closed_closure:
                self._closed_dwell_ms += dt_ms
            if mean_after >= tgt - 0.05 or (
                raw_mean >= cfg.near_closed_closure and mean_after >= cfg.near_closed_closure
            ):
                if is_expressive:
                    self._expressive_fade_ms = 0.0
                    self._set_lid_phase(
                        LidPhase.SUSTAINED_EXPRESSIVE,
                        classification=ClosureClassification.OBSERVED_EXPRESSIVE,
                    )
                else:
                    self._set_lid_phase(
                        LidPhase.CLOSED,
                        classification=ClosureClassification.SPONTANEOUS_BLINK,
                    )
            elif raw_mean < cfg.blink_onset_closure * 0.8 and raw_vel < -2.0 and self._lid_phase_elapsed_ms >= 50.0:
                self._set_lid_phase(LidPhase.REOPENING)
            return False

        if self._lid_phase == LidPhase.CLOSED:
            self._closed_dwell_ms += dt_ms
            raw_reopening = (
                raw_mean < cfg.near_closed_closure - 0.10
                or (raw_mean < cfg.near_closed_closure and raw_vel < -1.5)
                or (raw_vel <= -2.5 and raw_mean < 0.88)
            )
            if sustained_expressive and not raw_reopening:
                self._expressive_fade_ms = 0.0
                self._set_lid_phase(
                    LidPhase.SUSTAINED_EXPRESSIVE,
                    classification=ClosureClassification.OBSERVED_EXPRESSIVE,
                )
            elif raw_reopening:
                # Check natural active reopening BEFORE false-stall timeout so normal ~160 ms
                # spontaneous blinks already opening on the final tick are never branded stalls.
                self._set_lid_phase(
                    LidPhase.REOPENING,
                    classification=ClosureClassification.SPONTANEOUS_BLINK,
                )
            elif self._closed_dwell_ms > cfg.max_spontaneous_closed_dwell_ms:
                # Non-expressive prolonged near-closure -> false stall recovery
                self._stall_suppressed = True
                self._stall_refractory_ms = cfg.stall_refractory_ms
                self._set_lid_phase(
                    LidPhase.STALL_RECOVERY,
                    classification=ClosureClassification.FALSE_STALL,
                )
            else:
                tgt = clamp(max(0.92, raw_mean), 0.90, 1.0)
                self._left_closure, self._left_closure_vel = _step_rate_limited(
                    self._left_closure,
                    self._left_closure_vel,
                    clamp(tgt + 0.5 * asym, 0.0, 1.0),
                    max_vel=cfg.blink_downstroke_vel_s,
                    max_accel=cfg.lid_max_accel_s2,
                    dt_s=dt_s,
                )
                self._right_closure, self._right_closure_vel = _step_rate_limited(
                    self._right_closure,
                    self._right_closure_vel,
                    clamp(tgt - 0.5 * asym, 0.0, 1.0),
                    max_vel=cfg.blink_downstroke_vel_s,
                    max_accel=cfg.lid_max_accel_s2,
                    dt_s=dt_s,
                )
                return False

        if self._lid_phase == LidPhase.SUSTAINED_EXPRESSIVE:
            self._closed_dwell_ms += dt_ms
            if is_expressive:
                self._expressive_fade_ms = 0.0
            else:
                self._expressive_fade_ms += dt_ms

            if raw_mean < cfg.near_closed_closure - 0.15:
                self._set_lid_phase(
                    LidPhase.REOPENING,
                    classification=ClosureClassification.OBSERVED_EXPRESSIVE,
                )
            elif self._closed_dwell_ms > cfg.max_observed_expressive_ms or (
                self._expressive_fade_ms >= 140.0
                and obs.expressive_closure_score < cfg.expressive_closure_threshold * 0.55
            ):
                self._stall_suppressed = True
                self._stall_refractory_ms = cfg.stall_refractory_ms
                self._set_lid_phase(
                    LidPhase.STALL_RECOVERY,
                    classification=ClosureClassification.FALSE_STALL,
                )
            else:
                tgt_l = clamp(max(raw_l, 0.65), 0.0, 1.0)
                tgt_r = clamp(max(raw_r, 0.65), 0.0, 1.0)
                rate = cfg.blink_downstroke_vel_s if raw_mean >= mean_cur else cfg.blink_reopen_vel_s
                self._left_closure, self._left_closure_vel = _step_rate_limited(
                    self._left_closure,
                    self._left_closure_vel,
                    tgt_l,
                    max_vel=rate,
                    max_accel=cfg.lid_max_accel_s2,
                    dt_s=dt_s,
                )
                self._right_closure, self._right_closure_vel = _step_rate_limited(
                    self._right_closure,
                    self._right_closure_vel,
                    tgt_r,
                    max_vel=rate,
                    max_accel=cfg.lid_max_accel_s2,
                    dt_s=dt_s,
                )
                return False

        if self._lid_phase in (LidPhase.REOPENING, LidPhase.STALL_RECOVERY):
            is_stall = self._lid_phase == LidPhase.STALL_RECOVERY
            if is_stall:
                tgt_l, tgt_r = 0.0, 0.0
            else:
                tgt_l = clamp(min(raw_l, 0.18), 0.0, 0.25)
                tgt_r = clamp(min(raw_r, 0.18), 0.0, 0.25)
            self._left_closure, self._left_closure_vel = _step_rate_limited(
                self._left_closure,
                self._left_closure_vel,
                tgt_l,
                max_vel=cfg.blink_reopen_vel_s,
                max_accel=cfg.lid_max_accel_s2,
                dt_s=dt_s,
            )
            self._right_closure, self._right_closure_vel = _step_rate_limited(
                self._right_closure,
                self._right_closure_vel,
                tgt_r,
                max_vel=cfg.blink_reopen_vel_s,
                max_accel=cfg.lid_max_accel_s2,
                dt_s=dt_s,
            )
            mean_after = 0.5 * (self._left_closure + self._right_closure)
            if mean_after <= max(tgt_l, tgt_r) + 0.04 and abs(self._left_closure_vel) <= 1.2:
                self._closed_dwell_ms = 0.0
                self._set_lid_phase(
                    LidPhase.OPEN,
                    classification=(
                        ClosureClassification.FALSE_STALL
                        if self._stall_suppressed
                        else ClosureClassification.NONE
                    ),
                )
            return is_stall

        return False

    def _update_gaze(
        self,
        *,
        obs: OcularObservation,
        dt_s: float,
        dt_ms: float,
        tracking_ok: bool,
        lid_valid: bool,
        raw_mean: float | None,
        raw_vel: float,
        fix_dir: OcularDirective | None,
    ) -> tuple[bool, bool]:
        """Update binocular version + vergence + shared fixation.

        Returns ``(gaze_observation_accepted, gaze_held_through_occlusion)``.
        """
        cfg = self.config
        g = cfg.geometry

        # Explicit directed 3D fixation override
        if fix_dir is not None and fix_dir.fixation_point_head_m is not None:
            sol = solve_binocular_from_fixation_point(fix_dir.fixation_point_head_m, g)
            self._gaze_initialized = True
            self._tracking_loss_ms = 0.0
            amp = math.hypot(
                sol.version_yaw_rad - self._version_yaw,
                sol.version_pitch_rad - self._version_pitch,
            )
            if not self._saccade_active and amp >= cfg.saccade_trigger_amp_rad:
                self._start_saccade(sol.version_yaw_rad, sol.version_pitch_rad)
            if self._saccade_active:
                self._advance_saccade(dt_ms)
            else:
                self._fixation_yaw = sol.version_yaw_rad
                self._fixation_pitch = sol.version_pitch_rad
                self._version_yaw, self._version_yaw_vel = _step_rate_limited(
                    self._version_yaw,
                    self._version_yaw_vel,
                    sol.version_yaw_rad,
                    max_vel=cfg.smooth_pursuit_max_vel_rad_s,
                    max_accel=8.0,
                    dt_s=dt_s,
                    lo=-g.max_gaze_yaw_rad,
                    hi=g.max_gaze_yaw_rad,
                )
                self._version_pitch, self._version_pitch_vel = _step_rate_limited(
                    self._version_pitch,
                    self._version_pitch_vel,
                    sol.version_pitch_rad,
                    max_vel=cfg.smooth_pursuit_max_vel_rad_s,
                    max_accel=8.0,
                    dt_s=dt_s,
                    lo=-g.max_gaze_pitch_rad,
                    hi=g.max_gaze_pitch_rad,
                )
                self._gaze_phase = GazePhase.FIXATION
            self._fixation_vergence = sol.vergence_rad
            self._vergence, self._vergence_vel = _step_rate_limited(
                self._vergence,
                self._vergence_vel,
                sol.vergence_rad,
                max_vel=cfg.max_vergence_vel_rad_s,
                max_accel=4.0,
                dt_s=dt_s,
                lo=g.min_vergence_rad,
                hi=g.max_vergence_rad,
            )
            return False, False

        # Tracking loss: preserve fixation & finish any active saccade, relax only after delay
        if not tracking_ok:
            self._tracking_loss_ms += dt_ms
            self._reopen_confirm_count = 0
            self._pending_saccade = None
            self._prev_obs_gaze = None
            self._pursuit_streak = 0
            self._gaze_occluded_by_lid = False
            self._last_gaze_obs_conf = 0.0
            if self._saccade_active:
                self._advance_saccade(dt_ms)
            else:
                decay = math.exp(-cfg.occlusion_vel_damping_s * dt_s)
                self._version_yaw_vel *= decay
                self._version_pitch_vel *= decay
                self._vergence_vel *= decay
                if self._tracking_loss_ms > cfg.tracking_loss_relax_delay_ms:
                    alpha = 1.0 - math.exp(-cfg.tracking_loss_relax_rate_s * dt_s)
                    default_vg = distance_to_vergence_rad(g.default_fixation_distance_m, g)
                    self._fixation_yaw *= 1.0 - alpha
                    self._fixation_pitch *= 1.0 - alpha
                    self._fixation_vergence += (default_vg - self._fixation_vergence) * alpha
                    self._version_yaw = self._fixation_yaw
                    self._version_pitch = self._fixation_pitch
                    self._vergence = self._fixation_vergence
            self._gaze_phase = GazePhase.TRACKING_LOSS
            return False, self._gaze_initialized

        self._tracking_loss_ms = 0.0

        # Evaluate strict pupil occlusion, pre-blink closure, and iris smear gating
        mean_corr_closure = 0.5 * (self._left_closure + self._right_closure)
        lid_occluding = (
            self._lid_phase
            in (
                LidPhase.CLOSING,
                LidPhase.CLOSED,
                LidPhase.SUSTAINED_EXPRESSIVE,
                LidPhase.STALL_RECOVERY,
            )
            or mean_corr_closure >= cfg.pre_blink_closure_guard
        )
        # Pre-blink guard prevents smeared/drooping iris 1-2 frames before lid closure
        raw_pre_blink = (
            lid_valid
            and raw_mean is not None
            and (
                (not self._stall_suppressed and raw_mean >= cfg.pre_blink_closure_guard)
                or (
                    not self._stall_suppressed
                    and raw_vel >= cfg.pre_blink_vel_guard_s
                    and raw_mean >= 0.20
                )
            )
        )

        le, re = obs.left_eye, obs.right_eye
        l_ok = (
            not le.iris_occluded
            and not le.iris_smeared
            and le.open_iris_confidence >= cfg.min_gaze_iris_confidence
            and le.gaze_yaw_rad is not None
            and le.gaze_pitch_rad is not None
        )
        r_ok = (
            not re.iris_occluded
            and not re.iris_smeared
            and re.open_iris_confidence >= cfg.min_gaze_iris_confidence
            and re.gaze_yaw_rad is not None
            and re.gaze_pitch_rad is not None
        )

        if lid_occluding or raw_pre_blink or (not l_ok and not r_ok):
            # OCCLUDED HOLD / UNOBSERVED REJECTION: NEVER ingest iris estimates from occluded/smeared pupils!
            self._reopen_confirm_count = 0
            self._pending_saccade = None
            self._prev_obs_gaze = None
            self._pursuit_streak = 0
            self._last_gaze_obs_conf = 0.0
            self._gaze_occluded_by_lid = bool(
                lid_occluding or raw_pre_blink or le.iris_occluded or re.iris_occluded
            )
            if not self._gaze_initialized:
                # Prior has never been anchored to an accepted observation yet
                self._version_yaw_vel = 0.0
                self._version_pitch_vel = 0.0
                self._vergence_vel = 0.0
                self._gaze_phase = (
                    GazePhase.OCCLUDED_HOLD
                    if self._gaze_occluded_by_lid
                    else GazePhase.TRACKING_LOSS
                )
                return False, False
            if self._saccade_active:
                self._advance_saccade(dt_ms)
            else:
                decay = math.exp(-cfg.occlusion_vel_damping_s * dt_s)
                self._version_yaw_vel *= decay
                self._version_pitch_vel *= decay
                self._vergence_vel *= decay
                # Hold exact shared fixation point through occlusion
                self._version_yaw = self._fixation_yaw
                self._version_pitch = self._fixation_pitch
                self._vergence = self._fixation_vergence
            self._gaze_phase = GazePhase.OCCLUDED_HOLD
            return False, True

        # Clean, unoccluded, un-smeared open-iris observation
        self._gaze_occluded_by_lid = False
        both_ok = l_ok and r_ok
        if both_ok:
            assert le.gaze_yaw_rad is not None and re.gaze_yaw_rad is not None
            assert le.gaze_pitch_rad is not None and re.gaze_pitch_rad is not None
            wl = le.open_iris_confidence
            wr = re.open_iris_confidence
            obs_vy = 0.5 * (le.gaze_yaw_rad + re.gaze_yaw_rad)
            obs_vp = (wl * le.gaze_pitch_rad + wr * re.gaze_pitch_rad) / max(wl + wr, 1e-6)
            obs_vg = clamp(re.gaze_yaw_rad - le.gaze_yaw_rad, g.min_vergence_rad, g.max_vergence_rad)
            obs_conf = min(wl, wr)
        elif l_ok:
            assert le.gaze_yaw_rad is not None and le.gaze_pitch_rad is not None
            obs_vy = le.gaze_yaw_rad + 0.5 * self._vergence
            obs_vp = le.gaze_pitch_rad
            obs_vg = self._vergence
            obs_conf = 0.65 * le.open_iris_confidence
        else:
            assert re.gaze_yaw_rad is not None and re.gaze_pitch_rad is not None
            obs_vy = re.gaze_yaw_rad - 0.5 * self._vergence
            obs_vp = re.gaze_pitch_rad
            obs_vg = self._vergence
            obs_conf = 0.65 * re.open_iris_confidence
        self._last_gaze_obs_conf = obs_conf

        obs_vy = clamp(obs_vy, -g.max_gaze_yaw_rad, g.max_gaze_yaw_rad)
        obs_vp = clamp(obs_vp, -g.max_gaze_pitch_rad, g.max_gaze_pitch_rad)

        # First clean open-iris frame initializes physical gaze directly (zero warm-up lag)
        if not self._gaze_initialized:
            self._gaze_initialized = True
            self._version_yaw = obs_vy
            self._version_pitch = obs_vp
            self._vergence = obs_vg
            self._fixation_yaw = obs_vy
            self._fixation_pitch = obs_vp
            self._fixation_vergence = obs_vg
            self._version_yaw_vel = 0.0
            self._version_pitch_vel = 0.0
            self._vergence_vel = 0.0
            self._prev_obs_gaze = (obs_vy, obs_vp)
            self._reopen_confirm_count = cfg.reopen_confirm_frames
            self._gaze_phase = GazePhase.FIXATION
            return True, False

        # Reopening reacquisition: require clean confirmed open frames before moving fixation
        if self._gaze_phase in (
            GazePhase.OCCLUDED_HOLD,
            GazePhase.REOPEN_REACQUIRE,
            GazePhase.TRACKING_LOSS,
        ):
            self._reopen_confirm_count += 1
            self._prev_obs_gaze = (obs_vy, obs_vp)
            if self._reopen_confirm_count < cfg.reopen_confirm_frames:
                self._gaze_phase = GazePhase.REOPEN_REACQUIRE
                return True, True
            err = math.hypot(obs_vy - self._fixation_yaw, obs_vp - self._fixation_pitch)
            if err >= cfg.saccade_trigger_amp_rad:
                self._start_saccade(obs_vy, obs_vp)
                self._advance_saccade(dt_ms)
            else:
                self._gaze_phase = GazePhase.FIXATION
                self._fixation_yaw = obs_vy
                self._fixation_pitch = obs_vp
                self._version_yaw = obs_vy
                self._version_pitch = obs_vp
                self._version_yaw_vel = 0.0
                self._version_pitch_vel = 0.0
            if both_ok:
                self._update_vergence(obs_vg, dt_s)
            return True, False

        # In-flight ballistic saccade
        if self._saccade_active:
            if self._saccade_elapsed_ms < 0.5 * self._saccade_duration_ms and obs_conf >= cfg.high_gaze_iris_confidence:
                # Allow minor target refinement early in saccade if target stabilized nearby
                if math.hypot(obs_vy - self._saccade_target_yaw, obs_vp - self._saccade_target_pitch) <= math.radians(3.0):
                    self._saccade_target_yaw = obs_vy
                    self._saccade_target_pitch = obs_vp
                    self._fixation_yaw = obs_vy
                    self._fixation_pitch = obs_vp
            self._advance_saccade(dt_ms)
            if both_ok:
                self._update_vergence(obs_vg, dt_s)
            self._prev_obs_gaze = (obs_vy, obs_vp)
            return True, False

        # Compute instantaneous displacement and angular velocity
        dy = obs_vy - self._version_yaw
        dp = obs_vp - self._version_pitch
        amp = math.hypot(dy, dp)
        if self._prev_obs_gaze is not None:
            obs_vy_vel = (obs_vy - self._prev_obs_gaze[0]) / dt_s
            obs_vp_vel = (obs_vp - self._prev_obs_gaze[1]) / dt_s
            obs_speed = math.hypot(obs_vy_vel, obs_vp_vel)
        else:
            obs_vy_vel, obs_vp_vel, obs_speed = 0.0, 0.0, 0.0
        self._prev_obs_gaze = (obs_vy, obs_vp)

        # Check pending boundary/marginal-confidence saccade confirmation
        if self._pending_saccade is not None:
            py, pp = self._pending_saccade
            agree_tol = max(math.radians(3.0), 0.45 * math.hypot(py - self._version_yaw, pp - self._version_pitch))
            if math.hypot(obs_vy - py, obs_vp - pp) <= agree_tol and amp >= cfg.saccade_trigger_amp_rad * 0.7:
                self._start_saccade(obs_vy, obs_vp)
                self._advance_saccade(dt_ms)
                if both_ok:
                    self._update_vergence(obs_vg, dt_s)
                return True, False
            # Did not confirm (transient 1-frame spike) -> discard cleanly
            self._pending_saccade = None

        # Saccade onset check (preserves crisp fast gaze shifts without low-pass smearing)
        if amp >= cfg.saccade_trigger_amp_rad or obs_speed >= cfg.saccade_trigger_vel_rad_s:
            needs_confirm = (
                (obs.is_group_boundary and amp >= cfg.boundary_confirm_amp_rad)
                or obs_conf < cfg.high_gaze_iris_confidence
            )
            if needs_confirm:
                self._pending_saccade = (obs_vy, obs_vp)
                # Hold steady for one frame to distinguish real saccade from boundary glitch
                self._version_yaw_vel *= 0.3
                self._version_pitch_vel *= 0.3
                return True, False
            self._start_saccade(obs_vy, obs_vp)
            self._advance_saccade(dt_ms)
            if both_ok:
                self._update_vergence(obs_vg, dt_s)
            return True, False

        # Smooth pursuit check (continuous moderate-velocity tracking with carried velocity)
        if cfg.smooth_pursuit_min_vel_rad_s <= obs_speed <= cfg.smooth_pursuit_max_vel_rad_s:
            self._pursuit_streak += 1
        else:
            self._pursuit_streak = 0

        if self._pursuit_streak >= 2 or (
            self._gaze_phase == GazePhase.SMOOTH_PURSUIT
            and obs_speed >= cfg.smooth_pursuit_min_vel_rad_s * 0.6
        ):
            self._gaze_phase = GazePhase.SMOOTH_PURSUIT
            # Alpha-beta velocity-carrying pursuit tracker (avoids low-pass lag on moving targets)
            pred_y = self._version_yaw + self._version_yaw_vel * dt_s
            pred_p = self._version_pitch + self._version_pitch_vel * dt_s
            alpha = cfg.smooth_pursuit_gain
            beta = 0.45
            res_y = obs_vy - pred_y
            res_p = obs_vp - pred_p
            self._version_yaw = clamp(pred_y + alpha * res_y, -g.max_gaze_yaw_rad, g.max_gaze_yaw_rad)
            self._version_pitch = clamp(pred_p + alpha * res_p, -g.max_gaze_pitch_rad, g.max_gaze_pitch_rad)
            self._version_yaw_vel = clamp(
                self._version_yaw_vel + (beta / dt_s) * res_y,
                -cfg.smooth_pursuit_max_vel_rad_s,
                cfg.smooth_pursuit_max_vel_rad_s,
            )
            self._version_pitch_vel = clamp(
                self._version_pitch_vel + (beta / dt_s) * res_p,
                -cfg.smooth_pursuit_max_vel_rad_s,
                cfg.smooth_pursuit_max_vel_rad_s,
            )
            self._fixation_yaw = self._version_yaw
            self._fixation_pitch = self._version_pitch
            if both_ok:
                self._update_vergence(obs_vg, dt_s)
            return True, False

        # Steady fixation with micro-jitter deadband
        self._gaze_phase = GazePhase.FIXATION
        if amp <= cfg.fixation_deadband_rad:
            self._version_yaw_vel = 0.0
            self._version_pitch_vel = 0.0
        else:
            blend = 1.0 - math.exp(-cfg.fixation_micro_track_rate_s * dt_s)
            next_y = clamp(self._version_yaw + blend * dy, -g.max_gaze_yaw_rad, g.max_gaze_yaw_rad)
            next_p = clamp(self._version_pitch + blend * dp, -g.max_gaze_pitch_rad, g.max_gaze_pitch_rad)
            self._version_yaw_vel = (next_y - self._version_yaw) / dt_s
            self._version_pitch_vel = (next_p - self._version_pitch) / dt_s
            self._version_yaw = next_y
            self._version_pitch = next_p
            self._fixation_yaw = next_y
            self._fixation_pitch = next_p

        if both_ok:
            self._update_vergence(obs_vg, dt_s)
        return True, False

    def _update_vergence(self, target_vergence_rad: float, dt_s: float) -> None:
        cfg = self.config
        g = cfg.geometry
        tgt = clamp(target_vergence_rad, g.min_vergence_rad, g.max_vergence_rad)
        self._fixation_vergence = tgt
        blend = 1.0 - math.exp(-cfg.vergence_track_rate_s * dt_s)
        step = clamp((tgt - self._vergence) * blend, -cfg.max_vergence_vel_rad_s * dt_s, cfg.max_vergence_vel_rad_s * dt_s)
        next_vg = clamp(self._vergence + step, g.min_vergence_rad, g.max_vergence_rad)
        self._vergence_vel = (next_vg - self._vergence) / dt_s
        self._vergence = next_vg

    def sample_state_at(self, sample_48k: int) -> CorrectedOcularControls:
        """Zero-lookahead continuous evaluation at an arbitrary 48 kHz timestamp >= last sample.

        Extrapolates active ballistic blinks/saccades smoothly across sub-frame intervals
        without mutating the controller state (useful for 30 Hz live render ticks).
        """
        if not isinstance(sample_48k, int) or isinstance(sample_48k, bool) or sample_48k < 0:
            raise OcularContractError(f"sample_48k must be a non-negative exact int, got {sample_48k!r}")
        if self._last_center_sample_48k is None or sample_48k <= self._last_center_sample_48k:
            return self._build_corrected_controls(
                stall_corrected=self._stall_suppressed,
                gaze_held_through_occlusion=(self._gaze_phase == GazePhase.OCCLUDED_HOLD),
            )
        dt_s = min(0.10, (sample_48k - self._last_center_sample_48k) / float(PRESENTATION_RATE_HZ))
        dt_ms = dt_s * 1000.0
        g = self.config.geometry

        # Evaluate lid forward cleanly with clamped [0, 1]
        l_cl = clamp(self._left_closure + self._left_closure_vel * dt_s, 0.0, 1.0)
        r_cl = clamp(self._right_closure + self._right_closure_vel * dt_s, 0.0, 1.0)

        # Evaluate gaze forward cleanly
        if self._saccade_active:
            dur_ms = max(1e-3, self._saccade_duration_ms)
            u = clamp((self._saccade_elapsed_ms + dt_ms) / dur_ms, 0.0, 1.0)
            s, ds_du = _minimum_jerk(u)
            dy = self._saccade_target_yaw - self._saccade_start_yaw
            dp = self._saccade_target_pitch - self._saccade_start_pitch
            vy = self._saccade_start_yaw + s * dy
            vp = self._saccade_start_pitch + s * dp
            vy_v = (ds_du / (dur_ms / 1000.0)) * dy if u < 1.0 else 0.0
            vp_v = (ds_du / (dur_ms / 1000.0)) * dp if u < 1.0 else 0.0
        else:
            vy = clamp(self._version_yaw + self._version_yaw_vel * dt_s, -g.max_gaze_yaw_rad, g.max_gaze_yaw_rad)
            vp = clamp(self._version_pitch + self._version_pitch_vel * dt_s, -g.max_gaze_pitch_rad, g.max_gaze_pitch_rad)
            vy_v = self._version_yaw_vel
            vp_v = self._version_pitch_vel

        vg = clamp(self._vergence + self._vergence_vel * dt_s, g.min_vergence_rad, g.max_vergence_rad)
        sol = solve_binocular_from_version_vergence(vy, vp, vg, g)
        pitch_norm = clamp(sol.version_pitch_rad / g.max_gaze_pitch_rad, -1.0, 1.0)
        gaze_lid_off = self.config.upper_lid_gaze_pitch_gain * max(0.0, pitch_norm) - (
            0.5 * self.config.upper_lid_gaze_pitch_gain * max(0.0, -pitch_norm)
        )
        return CorrectedOcularControls(
            left_lid_closure=l_cl,
            right_lid_closure=r_cl,
            left_lid_closure_vel_s=self._left_closure_vel,
            right_lid_closure_vel_s=self._right_closure_vel,
            left_upper_lid_gaze_coupled=clamp(l_cl + (1.0 - l_cl) * gaze_lid_off, 0.0, 1.0),
            right_upper_lid_gaze_coupled=clamp(r_cl + (1.0 - r_cl) * gaze_lid_off, 0.0, 1.0),
            lid_phase=self._lid_phase,
            closure_classification=self._closure_class,
            closed_dwell_ms=self._closed_dwell_ms,
            stall_corrected=self._stall_suppressed,
            version_yaw_rad=sol.version_yaw_rad,
            version_pitch_rad=sol.version_pitch_rad,
            vergence_rad=sol.vergence_rad,
            version_yaw_vel_rad_s=vy_v,
            version_pitch_vel_rad_s=vp_v,
            vergence_vel_rad_s=self._vergence_vel,
            left_gaze_yaw_rad=sol.left_yaw_rad,
            left_gaze_pitch_rad=sol.left_pitch_rad,
            right_gaze_yaw_rad=sol.right_yaw_rad,
            right_gaze_pitch_rad=sol.right_pitch_rad,
            left_gaze_vec_head=sol.left_gaze_vec,
            right_gaze_vec_head=sol.right_gaze_vec,
            fixation_point_head_m=sol.fixation_point_head_m,
            fixation_distance_m=sol.fixation_distance_m,
            left_eye_rot_6d=sol.left_eye_rot_6d,
            right_eye_rot_6d=sol.right_eye_rot_6d,
            gaze_phase=self._gaze_phase,
            saccade_active=self._saccade_active,
            gaze_held_through_occlusion=(
                self._gaze_initialized and self._gaze_phase == GazePhase.OCCLUDED_HOLD
            ),
        )

    def process_sequence(
        self,
        observations: Sequence[OcularObservation],
        *,
        directives: Sequence[OcularDirective] = (),
        cancellations: Sequence[tuple[int, int]] = (),
    ) -> list[OcularSample]:
        """Convenience streaming driver for an ordered sequence of observations.

        Args:
            observations: Chronological native-rate observations.
            directives: Optional directives registered up-front (evaluated at their sample spans).
            cancellations: Optional ``(cutoff_sample_48k, new_epoch)`` events triggered as the
                timeline reaches ``cutoff_sample_48k``.
        """
        for d in directives:
            self.add_directive(d)
        pending_cancels = sorted(cancellations, key=lambda pair: pair[0])
        cancel_idx = 0
        out: list[OcularSample] = []
        for obs in observations:
            while (
                cancel_idx < len(pending_cancels)
                and obs.first_sample_48k >= pending_cancels[cancel_idx][0]
            ):
                cutoff_s, new_ep = pending_cancels[cancel_idx]
                if new_ep > self._active_epoch:
                    self.cancel_speech(new_ep, cutoff_sample_48k=cutoff_s)
                cancel_idx += 1
            out.append(self.step(obs))
        return out
