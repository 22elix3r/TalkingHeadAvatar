"""Stateful incremental causal PCM-to-ControlState motion driver (`v3.live_motion.Motion`).

Implements the binding interface in `docs/v3/LIVE_SLICE.md`:
  - `Motion()` with zero required arguments and zero global mutable state.
  - `step(*, pts: int, pcm: bytes, listening: bool) -> v3.portrait.contracts.ControlState`
    processing exact 1,600-sample (33.33 ms) 48 kHz mono int16 LE ticks with 0 ms lookahead.
  - `interrupt()` clearing phonetics/acoustic buffers while preserving physical inertia,
    ongoing blinks, binocular gaze, head pose/velocity, posture, and continuous breathing.
  - `snapshot()` returning independent immutable state and `restore(state)` rewinding cleanly.

Heuristic baseline notice:
  This driver uses causal acoustic/spectral evidence (F1/F2 band structure, spectral tilt,
  fricative spectral flatness, voicing/F0 autocorrelation, nasal murmur, and intra-speech
  occlusion cues) combined with physical articulator inertia, prosodic emphasis, binocular
  gaze, natural blinks, posture drift, and breathing. It does NOT perform offline alignment,
  donor playback, or trained viseme prediction. See `DRIVER_CAPABILITIES.limitations`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from v3.portrait.contracts import (
    ALL_CONTROL_NAMES,
    ControlState,
    KinematicLimits,
    PoseBounds,
)

from .acoustic import CausalAcousticAnalyzer
from .articulation import CausalArticulator
from .behavior import ProsodyAndPostureEngine
from .contracts import (
    DRIVER_CAPABILITIES,
    SNAPSHOT_SCHEMA_VERSION,
    TICK_BYTES,
    TICK_DT_S,
    TICK_SAMPLES,
    AcousticEvidence,
    AffectState,
    DriverCapabilities,
    LiveMotionError,
    MotionConfig,
    MotionSnapshot,
    validate_control_bounds,
)
from .governor import LiveKinematicGovernor
from .ocular import BinocularOcularEngine

_TAG_DICT = "__dict__"
_TAG_TUPLE = "__tuple__"


def _freeze_value(value: Any) -> Any:
    """Recursively convert nested containers into deeply immutable tagged tuples."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, dict):
        return (_TAG_DICT, tuple((str(k), _freeze_value(v)) for k, v in sorted(value.items())))
    if isinstance(value, (list, tuple)):
        return (_TAG_TUPLE, tuple(_freeze_value(v) for v in value))
    raise LiveMotionError(f"Unsupported value type in snapshot serialization: {type(value).__name__}")


def _thaw_value(value: Any) -> Any:
    """Reconstruct fresh Python containers from tagged immutable snapshot values."""
    if isinstance(value, tuple) and len(value) == 2:
        tag, body = value
        if tag == _TAG_DICT:
            return {str(k): _thaw_value(v) for k, v in body}
        if tag == _TAG_TUPLE:
            return tuple(_thaw_value(v) for v in body)
    return value


class Motion:
    """Real stateful causal PCM-to-ControlState live motion driver (0 ms future context)."""

    def __init__(
        self,
        *,
        config: MotionConfig | None = None,
        pose_bounds: PoseBounds | None = None,
        kinematic_limits: KinematicLimits | None = None,
        control_bounds: Mapping[str, tuple[float, float]] | None = None,
        character_revision: str | None = None,
        basis_revision: str | None = None,
        seed: int | None = None,
    ) -> None:
        base = config or MotionConfig()
        resolved_cfg = MotionConfig(
            seed=base.seed if seed is None else seed,
            character_revision=base.character_revision if character_revision is None else character_revision,
            basis_revision=base.basis_revision if basis_revision is None else basis_revision,
            pose_bounds=base.pose_bounds if pose_bounds is None else pose_bounds,
            kinematic_limits=base.kinematic_limits if kinematic_limits is None else kinematic_limits,
            control_bounds=base.control_bounds if control_bounds is None else validate_control_bounds(control_bounds),
            noise_floor_init_db=base.noise_floor_init_db,
            speech_peak_init_db=base.speech_peak_init_db,
            speech_vad_on_snr_db=base.speech_vad_on_snr_db,
            speech_vad_off_snr_db=base.speech_vad_off_snr_db,
            min_speech_abs_db=base.min_speech_abs_db,
            max_jaw_target=base.max_jaw_target,
            max_seal_target=base.max_seal_target,
            max_spread_target=base.max_spread_target,
            max_round_target=base.max_round_target,
            max_labiodental_target=base.max_labiodental_target,
            rest_seal_level=base.rest_seal_level,
            rest_spread_level=base.rest_spread_level,
            jaw_attack_tau_s=base.jaw_attack_tau_s,
            jaw_release_tau_s=base.jaw_release_tau_s,
            seal_attack_tau_s=base.seal_attack_tau_s,
            seal_release_tau_s=base.seal_release_tau_s,
            spread_attack_tau_s=base.spread_attack_tau_s,
            spread_release_tau_s=base.spread_release_tau_s,
            round_attack_tau_s=base.round_attack_tau_s,
            round_release_tau_s=base.round_release_tau_s,
            labio_attack_tau_s=base.labio_attack_tau_s,
            labio_release_tau_s=base.labio_release_tau_s,
            interrupt_settle_tau_s=base.interrupt_settle_tau_s,
            interrupt_jaw_max_vel_per_s=base.interrupt_jaw_max_vel_per_s,
            max_brow_raise=base.max_brow_raise,
            max_brow_furrow=base.max_brow_furrow,
            max_cheek=base.max_cheek,
            rest_cheek_max=base.rest_cheek_max,
            max_affect_cheek=base.max_affect_cheek,
            max_affect_spread=base.max_affect_spread,
            affect_attack_tau_s=base.affect_attack_tau_s,
            affect_smile_decay_tau_s=base.affect_smile_decay_tau_s,
            accent_refractory_min_s=base.accent_refractory_min_s,
            accent_refractory_max_s=base.accent_refractory_max_s,
            ipd_m=base.ipd_m,
            fixation_distance_m=base.fixation_distance_m,
            blink_close_s=base.blink_close_s,
            blink_closed_dwell_s=base.blink_closed_dwell_s,
            blink_reopen_s=base.blink_reopen_s,
            blink_ibi_min_s=base.blink_ibi_min_s,
            blink_ibi_max_s=base.blink_ibi_max_s,
            blink_ibi_mean_s=base.blink_ibi_mean_s,
            max_gaze_x_target=base.max_gaze_x_target,
            max_gaze_y_target=base.max_gaze_y_target,
            idle_yaw_span_deg=base.idle_yaw_span_deg,
            idle_pitch_span_deg=base.idle_pitch_span_deg,
            idle_roll_span_deg=base.idle_roll_span_deg,
            speech_yaw_span_deg=base.speech_yaw_span_deg,
            speech_pitch_span_deg=base.speech_pitch_span_deg,
            speech_roll_span_deg=base.speech_roll_span_deg,
            breath_rate_hz_mean=base.breath_rate_hz_mean,
            breath_rate_hz_min=base.breath_rate_hz_min,
            breath_rate_hz_max=base.breath_rate_hz_max,
        )
        self._config = resolved_cfg

        # Strictly instance-owned RNG (zero global mutable state).
        self._rng = np.random.Generator(np.random.PCG64(resolved_cfg.seed))

        # Subsystem instances (all instance-owned).
        self._acoustic = CausalAcousticAnalyzer(resolved_cfg)
        self._articulator = CausalArticulator(resolved_cfg)
        self._behavior = ProsodyAndPostureEngine(resolved_cfg, self._rng)
        self._ocular = BinocularOcularEngine(resolved_cfg, self._rng)
        self._governor = LiveKinematicGovernor(
            pose_bounds=resolved_cfg.pose_bounds,
            limits=resolved_cfg.kinematic_limits,
            control_bounds=resolved_cfg.control_bounds,
            dt=TICK_DT_S,
        )

        # Continuous monotonic timeline & epoch-local clock tracking.
        self._continuous_tick: int = 0
        self._epoch: int = 0
        self._turn: int = 0
        self._last_pts: int | None = None
        self._was_listening: bool = True
        self._pending_interrupt_epoch: bool = False
        self._last_acoustic: AcousticEvidence | None = None

    @property
    def config(self) -> MotionConfig:
        return self._config

    @property
    def continuous_tick(self) -> int:
        return self._continuous_tick

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def last_acoustic_evidence(self) -> AcousticEvidence | None:
        return self._last_acoustic

    @property
    def last_ocular_state(self) -> dict[str, Any] | None:
        out = self._ocular.last_output
        if out is None:
            return None
        return {
            "lid_phase": out.lid_phase,
            "blink_phase": out.blink_phase,
            "gaze_phase": out.gaze_phase,
            "fixation_camera_m": out.fixation_camera_m,
            "version_yaw_rad": out.version_yaw_rad,
            "version_pitch_rad": out.version_pitch_rad,
            "vergence_rad": out.vergence_rad,
            "left_gaze_yaw_rad": out.left_gaze_yaw_rad,
            "right_gaze_yaw_rad": out.right_gaze_yaw_rad,
        }

    def set_affect(self, affect: AffectState | None) -> None:
        """Set or clear persistent Channel B affect targets (survives phonetic interrupts)."""
        self._behavior.set_affect(affect)

    def force_blink_phase(self, phase: float) -> None:
        """Deterministically place an active blink at cycle phase in (0, 1) (e.g. 0.35)."""
        self._ocular.force_blink_phase(phase)

    @staticmethod
    def capabilities() -> DriverCapabilities:
        """Return explicit provenance, lookahead, and heuristic-limitation metadata."""
        return DRIVER_CAPABILITIES

    def interrupt(self) -> None:
        """Clear phonetic/speech buffers while preserving physical inertia, blinks, gaze, and posture."""
        self._acoustic.reset_for_interrupt()
        self._articulator.clear_phonetics()
        self._behavior.on_interrupt(self._rng)
        self._ocular.on_interrupt(self._rng)
        self._epoch += 1
        self._was_listening = True
        self._pending_interrupt_epoch = True

    def snapshot(self) -> MotionSnapshot:
        """Capture an independent, deeply immutable snapshot of complete driver state."""
        raw_payload = {
            "continuous_tick": self._continuous_tick,
            "epoch": self._epoch,
            "turn": self._turn,
            "last_pts": self._last_pts,
            "was_listening": self._was_listening,
            "pending_interrupt_epoch": self._pending_interrupt_epoch,
            "rng_state": self._rng.bit_generator.state,
            "acoustic": self._acoustic.snapshot_state(),
            "articulator": self._articulator.snapshot_state(),
            "behavior": self._behavior.snapshot_state(),
            "ocular": self._ocular.snapshot_state(),
            "governor": self._governor.snapshot_state(),
        }
        frozen_pairs = tuple((k, _freeze_value(v)) for k, v in sorted(raw_payload.items()))
        return MotionSnapshot(
            schema_version=SNAPSHOT_SCHEMA_VERSION,
            driver_id=DRIVER_CAPABILITIES.driver_id,
            continuous_tick=self._continuous_tick,
            epoch=self._epoch,
            turn=self._turn,
            last_pts=self._last_pts,
            payload=frozen_pairs,
        )

    def restore(self, state: MotionSnapshot) -> None:
        """Rewind complete driver state to a previously captured MotionSnapshot."""
        if not isinstance(state, MotionSnapshot):
            raise LiveMotionError(f"Expected MotionSnapshot, got {type(state).__name__}")
        if state.schema_version != SNAPSHOT_SCHEMA_VERSION:
            raise LiveMotionError(
                f"Incompatible snapshot schema_version {state.schema_version} != {SNAPSHOT_SCHEMA_VERSION}"
            )
        if state.driver_id != DRIVER_CAPABILITIES.driver_id:
            raise LiveMotionError(
                f"Incompatible snapshot driver_id {state.driver_id!r} != {DRIVER_CAPABILITIES.driver_id!r}"
            )

        data = {str(k): _thaw_value(v) for k, v in state.payload}
        self._continuous_tick = int(data["continuous_tick"])
        self._epoch = int(data["epoch"])
        self._turn = int(data["turn"])
        lp = data["last_pts"]
        self._last_pts = None if lp is None else int(lp)
        self._was_listening = bool(data["was_listening"])
        self._pending_interrupt_epoch = bool(data["pending_interrupt_epoch"])

        rng_state = data["rng_state"]
        self._rng = np.random.Generator(np.random.PCG64())
        self._rng.bit_generator.state = rng_state

        self._acoustic.restore_state(data["acoustic"])
        self._articulator.restore_state(data["articulator"])
        self._behavior.restore_state(data["behavior"])
        self._ocular.restore_state(data["ocular"])
        self._governor.restore_state(data["governor"])
        self._last_acoustic = None

    def _validate_and_advance_clock(self, pts: int) -> int:
        if not isinstance(pts, (int, np.integer)) or isinstance(pts, bool):
            raise LiveMotionError(f"pts must be an exact int, got {type(pts).__name__}")
        pts_i = int(pts)
        if pts_i < 0:
            raise LiveMotionError(f"pts must be >= 0, got {pts_i}")
        if pts_i % TICK_SAMPLES != 0:
            raise LiveMotionError(
                f"pts must be a multiple of {TICK_SAMPLES} (48 kHz @ 30 Hz), got {pts_i}"
            )

        if self._last_pts is None:
            # First tick of the session.
            self._pending_interrupt_epoch = False
            self._last_pts = pts_i
        elif pts_i == 0:
            # Epoch-local pts=0 reset: preserve ALL physical state!
            if self._pending_interrupt_epoch:
                self._pending_interrupt_epoch = False
            else:
                self._epoch += 1
                self._acoustic.reset_epoch_audio_buffer()
            self._last_pts = 0
        elif pts_i == self._last_pts + TICK_SAMPLES:
            # Normal contiguous tick (also valid if caller continues global pts after interrupt()).
            self._pending_interrupt_epoch = False
            self._last_pts = pts_i
        else:
            raise LiveMotionError(
                f"Non-contiguous pts={pts_i} after last_pts={self._last_pts}; "
                f"expected {self._last_pts + TICK_SAMPLES} or epoch-local reset pts=0."
            )
        return pts_i

    def step(
        self,
        *,
        pts: int,
        pcm: bytes,
        listening: bool,
        affect: AffectState | None = None,
    ) -> ControlState:
        """Advance causal motion state by one 1,600-sample (33.33 ms) tick and return ControlState."""
        if affect is not None:
            self._behavior.set_affect(affect)
        if not isinstance(listening, bool):
            raise LiveMotionError(f"listening must be a bool, got {type(listening).__name__}")
        if not isinstance(pcm, (bytes, bytearray, memoryview)):
            raise LiveMotionError(f"pcm must be bytes-like, got {type(pcm).__name__}")
        raw_bytes = bytes(pcm)
        if len(raw_bytes) != TICK_BYTES:
            raise LiveMotionError(
                f"Expected exactly {TICK_BYTES} bytes ({TICK_SAMPLES} mono int16 LE samples), "
                f"got {len(raw_bytes)} bytes."
            )

        pts_i = self._validate_and_advance_clock(pts)

        if self._was_listening and not listening:
            self._turn += 1
        self._was_listening = listening

        # Convert mono signed 16-bit little-endian PCM to float32 in [-1, 1].
        pcm_i16 = np.frombuffer(raw_bytes, dtype="<i2")
        pcm_f32 = pcm_i16.astype(np.float32) / 32768.0

        # 1. Causal 120 Hz sub-frame acoustic & spectral evidence extraction (0 ms lookahead).
        subframes, acoustic_ev = self._acoustic.analyze_tick(pcm_f32, listening=listening)
        self._last_acoustic = acoustic_ev

        # 2. Causal 120 Hz physical oral articulation with carryover coarticulation.
        oral = self._articulator.step_subframes(subframes, listening=listening)

        # 3. Causal prosody, non-periodic posture, smooth neck physics, and continuous breathing.
        eye_lead_yaw, eye_lead_pitch = self._ocular.peek_eye_lead_deg()
        beh = self._behavior.step(
            acoustic=acoustic_ev,
            listening=listening,
            eye_lead_yaw_deg=eye_lead_yaw,
            eye_lead_pitch_deg=eye_lead_pitch,
            seal_level=oral["seal"],
            rng=self._rng,
        )

        # 4. Persistent binocular gaze (exact VOR against this frame's head pose) & natural blinks.
        oc = self._ocular.step(
            head_yaw_deg=beh.yaw_deg,
            head_pitch_deg=beh.pitch_deg,
            head_roll_deg=beh.roll_deg,
            listening=listening,
            phrase_pause=beh.phrase_pause,
            cheek_warmth=beh.cheek,
            rng=self._rng,
        )

        # 5. Assemble full 13-channel control vector with split phonetic/affect spread
        #    and enforce V3 bounds, seal-over-jaw closed-lip smile arbitration & limits.
        raw_controls: dict[str, float] = {
            "jaw": oral["jaw"],
            "seal": oral["seal"],
            "spread": oral["spread_phonetic"] + beh.spread_affect,
            "round": oral["round"],
            "labiodental": oral["labiodental"],
            "cheek": beh.cheek,
            "blink_l": oc.blink_l,
            "blink_r": oc.blink_r,
            "squint": oc.squint,
            "brow_raise": beh.brow_raise,
            "brow_furrow": beh.brow_furrow,
            "gaze_x": oc.gaze_x,
            "gaze_y": oc.gaze_y,
        }

        if listening and self._articulator.interrupt_settling:
            label = "interrupt_settling"
        elif listening:
            label = "listening"
        elif acoustic_ev.speech_active:
            label = "speaking"
        else:
            label = "speaking_pause"

        candidate = ControlState(
            yaw_deg=beh.yaw_deg,
            pitch_deg=beh.pitch_deg,
            roll_deg=beh.roll_deg,
            controls=raw_controls,
            breath_phase_rad=beh.breath_phase_rad,
            breath_amplitude=beh.breath_amplitude,
            character_revision=self._config.character_revision,
            basis_revision=self._config.basis_revision,
            epoch=self._epoch,
            turn=self._turn,
            frame_id=pts_i // TICK_SAMPLES,
            label=label,
            spread_phonetic=oral["spread_phonetic"],
            spread_affect=beh.spread_affect,
        )
        governed = self._governor.step(candidate)
        self._continuous_tick += 1

        # Sanity guarantee: finite values on all 13 controls and pose angles.
        if not (
            math.isfinite(governed.yaw_deg)
            and math.isfinite(governed.pitch_deg)
            and math.isfinite(governed.roll_deg)
            and math.isfinite(governed.breath_phase_rad)
            and math.isfinite(governed.breath_amplitude)
            and all(math.isfinite(governed.controls[k]) for k in ALL_CONTROL_NAMES)
        ):
            raise LiveMotionError("Non-finite ControlState emitted by v3.live_motion.")
        return governed
