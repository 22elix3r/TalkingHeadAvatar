"""Exact integer 48 kHz trajectory resampler from native 25 Hz (1,920) to 30 Hz (1,600).

Evaluates continuous binocular lid and gaze trajectories at 1,600-sample intervals on the
48 kHz presentation clock without frame duplication, cross-discontinuity interpolation, or
Hermite overshoot across blinks and saccades.
"""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import math
from typing import Sequence

from .contracts import (
    CorrectedOcularControls,
    HeadPoseV3,
    NATIVE_FPS_25,
    OCULAR_SCHEMA_VERSION,
    OcularConfidence,
    OcularContractError,
    OcularGeometryConfig,
    OcularSample,
    PRESENTATION_RATE_HZ,
    RENDER_FPS_30,
    RENDER_TICK_48K,
    RawOcularState,
    ResampleProvenance,
)
from .geometry import clamp, solve_binocular_from_version_vergence


def _bounded_hermite_eval(
    x0: float,
    v0: float,
    x1: float,
    v1: float,
    dt_s: float,
    u: float,
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> tuple[float, float]:
    """Evaluate C1 cubic Hermite with Fritsch-Carlson monotonicity guard (zero overshoot)."""
    if dt_s <= 0.0:
        return x0, v0
    t = clamp(u, 0.0, 1.0)
    delta = (x1 - x0) / dt_s
    if abs(delta) <= 1e-9:
        m0 = 0.0
        m1 = 0.0
    else:
        # Zero tangents opposing the secant direction and cap at 3*|delta| (Fritsch-Carlson)
        m0 = 0.0 if (v0 * delta < 0.0) else math.copysign(min(abs(v0), 3.0 * abs(delta)), delta)
        m1 = 0.0 if (v1 * delta < 0.0) else math.copysign(min(abs(v1), 3.0 * abs(delta)), delta)

    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2

    dh00 = 6.0 * t2 - 6.0 * t
    dh10 = 3.0 * t2 - 4.0 * t + 1.0
    dh01 = -6.0 * t2 + 6.0 * t
    dh11 = 3.0 * t2 - 2.0 * t

    pos = h00 * x0 + h10 * dt_s * m0 + h01 * x1 + h11 * dt_s * m1
    vel = (dh00 * x0 + dh01 * x1) / dt_s + dh10 * m0 + dh11 * m1

    seg_lo = min(x0, x1)
    seg_hi = max(x0, x1)
    if lo is not None:
        seg_lo = max(seg_lo, lo)
    if hi is not None:
        seg_hi = min(seg_hi, hi)
    pos = clamp(pos, seg_lo, seg_hi)
    return pos, vel


def _lerp_opt(a: float | None, b: float | None, u: float) -> float | None:
    if a is None or b is None:
        return None
    return a + (b - a) * u


def _interp_head_pose(
    p0: HeadPoseV3 | None, p1: HeadPoseV3 | None, u: float
) -> HeadPoseV3 | None:
    if p0 is None or p1 is None:
        return None
    return HeadPoseV3(
        yaw_deg=p0.yaw_deg + (p1.yaw_deg - p0.yaw_deg) * u,
        pitch_deg=p0.pitch_deg + (p1.pitch_deg - p0.pitch_deg) * u,
        roll_deg=p0.roll_deg + (p1.roll_deg - p0.roll_deg) * u,
    )


def _interpolate_pair(
    s0: OcularSample,
    s1: OcularSample,
    *,
    frame_index_30: int,
    sequence_30: int,
    first_sample_48k: int,
    end_sample_48k: int,
    valid_samples_48k: int,
    geometry: OcularGeometryConfig,
    upper_lid_gaze_pitch_gain: float,
    epoch_transition: bool,
) -> OcularSample:
    center_s = (first_sample_48k + end_sample_48k) // 2

    # Never interpolate across an explicit hard discontinuity boundary
    if s0.frame_index == s1.frame_index or s1.discontinuity:
        if s1.discontinuity and center_s >= s1.first_sample_48k:
            ref = s1
            alpha = 1.0
            method = "hold_discontinuity_boundary"
        else:
            ref = s0
            alpha = 0.0
            method = "hold_endpoint" if s0.frame_index == s1.frame_index else "hold_discontinuity_boundary"
        prov = ResampleProvenance(
            source_frame_left=s0.frame_index,
            source_frame_right=s1.frame_index,
            source_sample_start_48k=ref.first_sample_48k,
            source_sample_end_48k=ref.end_sample_48k,
            source_rate_hz=s0.cadence_hz,
            interpolation_alpha=alpha,
            interpolation_method=method,
        )
        return OcularSample(
            schema_version=OCULAR_SCHEMA_VERSION,
            run=ref.run,
            session=ref.session,
            turn=ref.turn,
            epoch=ref.epoch,
            sequence=sequence_30,
            frame_index=frame_index_30,
            cadence_hz=RENDER_FPS_30,
            sample_rate_hz=PRESENTATION_RATE_HZ,
            first_sample_48k=first_sample_48k,
            end_sample_48k=end_sample_48k,
            center_sample_48k=center_s,
            valid_samples_48k=valid_samples_48k,
            group_index=ref.group_index,
            group_frame_offset=ref.group_frame_offset,
            is_group_boundary=ref.is_group_boundary and (center_s >= s1.first_sample_48k),
            character_revision=ref.character_revision,
            basis_revision=ref.basis_revision,
            source_basis_revision=ref.source_basis_revision,
            trace_kind=ref.trace_kind,
            outcome=ref.outcome,
            discontinuity=(s1.discontinuity and ref is s1),
            monotonic_ns=ref.monotonic_ns,
            head_pose_v3=ref.head_pose_v3,
            confidence=ref.confidence,
            raw=ref.raw,
            corrected=ref.corrected,
            active_directive_id=ref.active_directive_id,
            directed_sustained_closure=ref.directed_sustained_closure,
            epoch_transition=epoch_transition,
            resample=prov,
        )

    t0 = s0.center_sample_48k
    t1 = s1.center_sample_48k
    span = max(1, t1 - t0)
    alpha_frac = Fraction(max(0, min(span, center_s - t0)), span)
    u = float(alpha_frac)
    dt_s = span / float(PRESENTATION_RATE_HZ)

    c0, c1 = s0.corrected, s1.corrected
    l_cl, l_cl_v = _bounded_hermite_eval(
        c0.left_lid_closure,
        c0.left_lid_closure_vel_s,
        c1.left_lid_closure,
        c1.left_lid_closure_vel_s,
        dt_s,
        u,
        lo=0.0,
        hi=1.0,
    )
    r_cl, r_cl_v = _bounded_hermite_eval(
        c0.right_lid_closure,
        c0.right_lid_closure_vel_s,
        c1.right_lid_closure,
        c1.right_lid_closure_vel_s,
        dt_s,
        u,
        lo=0.0,
        hi=1.0,
    )
    vy, vy_v = _bounded_hermite_eval(
        c0.version_yaw_rad,
        c0.version_yaw_vel_rad_s,
        c1.version_yaw_rad,
        c1.version_yaw_vel_rad_s,
        dt_s,
        u,
        lo=-geometry.max_gaze_yaw_rad,
        hi=geometry.max_gaze_yaw_rad,
    )
    vp, vp_v = _bounded_hermite_eval(
        c0.version_pitch_rad,
        c0.version_pitch_vel_rad_s,
        c1.version_pitch_rad,
        c1.version_pitch_vel_rad_s,
        dt_s,
        u,
        lo=-geometry.max_gaze_pitch_rad,
        hi=geometry.max_gaze_pitch_rad,
    )
    vg, vg_v = _bounded_hermite_eval(
        c0.vergence_rad,
        c0.vergence_vel_rad_s,
        c1.vergence_rad,
        c1.vergence_vel_rad_s,
        dt_s,
        u,
        lo=geometry.min_vergence_rad,
        hi=geometry.max_vergence_rad,
    )

    # Recompute exact 3D binocular fixation, per-eye rays, and 6D rotations at 30 Hz
    sol = solve_binocular_from_version_vergence(vy, vp, vg, geometry)
    pitch_norm = clamp(sol.version_pitch_rad / geometry.max_gaze_pitch_rad, -1.0, 1.0)
    gaze_lid_off = upper_lid_gaze_pitch_gain * max(0.0, pitch_norm) - (
        0.5 * upper_lid_gaze_pitch_gain * max(0.0, -pitch_norm)
    )
    l_coupled = clamp(l_cl + (1.0 - l_cl) * gaze_lid_off, 0.0, 1.0)
    r_coupled = clamp(r_cl + (1.0 - r_cl) * gaze_lid_off, 0.0, 1.0)

    # Sample metadata & discrete phase owner based on which native interval contains center_s
    ref = s0 if center_s < s1.first_sample_48k else s1
    dwell_ms = c0.closed_dwell_ms + (c1.closed_dwell_ms - c0.closed_dwell_ms) * u

    corrected = CorrectedOcularControls(
        left_lid_closure=l_cl,
        right_lid_closure=r_cl,
        left_lid_closure_vel_s=l_cl_v,
        right_lid_closure_vel_s=r_cl_v,
        left_upper_lid_gaze_coupled=l_coupled,
        right_upper_lid_gaze_coupled=r_coupled,
        lid_phase=ref.corrected.lid_phase,
        closure_classification=ref.corrected.closure_classification,
        closed_dwell_ms=max(0.0, dwell_ms),
        stall_corrected=(c0.stall_corrected or c1.stall_corrected),
        version_yaw_rad=sol.version_yaw_rad,
        version_pitch_rad=sol.version_pitch_rad,
        vergence_rad=sol.vergence_rad,
        version_yaw_vel_rad_s=vy_v,
        version_pitch_vel_rad_s=vp_v,
        vergence_vel_rad_s=vg_v,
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
        gaze_phase=ref.corrected.gaze_phase,
        saccade_active=(c0.saccade_active or c1.saccade_active),
        gaze_held_through_occlusion=(
            c0.gaze_held_through_occlusion or c1.gaze_held_through_occlusion
        ),
    )

    # Raw signals: never fabricate gaze when either bracketing native sample had occluded iris
    r0, r1 = s0.raw, s1.raw
    l_occ = r0.left_iris_occluded or r1.left_iris_occluded
    r_occ = r0.right_iris_occluded or r1.right_iris_occluded
    raw_state = RawOcularState(
        left_lid_closure=_lerp_opt(r0.left_lid_closure, r1.left_lid_closure, u),
        right_lid_closure=_lerp_opt(r0.right_lid_closure, r1.right_lid_closure, u),
        mean_lid_closure=_lerp_opt(r0.mean_lid_closure, r1.mean_lid_closure, u),
        left_aperture_norm=_lerp_opt(r0.left_aperture_norm, r1.left_aperture_norm, u),
        right_aperture_norm=_lerp_opt(r0.right_aperture_norm, r1.right_aperture_norm, u),
        mean_aperture_norm=_lerp_opt(r0.mean_aperture_norm, r1.mean_aperture_norm, u),
        left_pupil_visible_fraction=min(
            r0.left_pupil_visible_fraction, r1.left_pupil_visible_fraction
        ),
        right_pupil_visible_fraction=min(
            r0.right_pupil_visible_fraction, r1.right_pupil_visible_fraction
        ),
        left_iris_occluded=l_occ,
        right_iris_occluded=r_occ,
        left_iris_smeared=(r0.left_iris_smeared or r1.left_iris_smeared),
        right_iris_smeared=(r0.right_iris_smeared or r1.right_iris_smeared),
        observed_lid_phase=ref.raw.observed_lid_phase,
        expressive_closure_score=r0.expressive_closure_score
        + (r1.expressive_closure_score - r0.expressive_closure_score) * u,
        left_gaze_yaw_rad=None if l_occ else _lerp_opt(r0.left_gaze_yaw_rad, r1.left_gaze_yaw_rad, u),
        left_gaze_pitch_rad=None if l_occ else _lerp_opt(r0.left_gaze_pitch_rad, r1.left_gaze_pitch_rad, u),
        right_gaze_yaw_rad=None if r_occ else _lerp_opt(r0.right_gaze_yaw_rad, r1.right_gaze_yaw_rad, u),
        right_gaze_pitch_rad=None if r_occ else _lerp_opt(r0.right_gaze_pitch_rad, r1.right_gaze_pitch_rad, u),
        version_yaw_rad=(
            None if (l_occ or r_occ) else _lerp_opt(r0.version_yaw_rad, r1.version_yaw_rad, u)
        ),
        version_pitch_rad=(
            None if (l_occ or r_occ) else _lerp_opt(r0.version_pitch_rad, r1.version_pitch_rad, u)
        ),
        vergence_rad=None if (l_occ or r_occ) else _lerp_opt(r0.vergence_rad, r1.vergence_rad, u),
    )

    # Conservative confidence combination (never understate uncertainty across a bracket)
    cf0, cf1 = s0.confidence, s1.confidence
    confidence = OcularConfidence(
        tracking_confidence=min(cf0.tracking_confidence, cf1.tracking_confidence),
        left_lid_edge_confidence=min(cf0.left_lid_edge_confidence, cf1.left_lid_edge_confidence),
        right_lid_edge_confidence=min(cf0.right_lid_edge_confidence, cf1.right_lid_edge_confidence),
        lid_edge_confidence=min(cf0.lid_edge_confidence, cf1.lid_edge_confidence),
        left_open_iris_confidence=min(cf0.left_open_iris_confidence, cf1.left_open_iris_confidence),
        right_open_iris_confidence=min(cf0.right_open_iris_confidence, cf1.right_open_iris_confidence),
        open_iris_confidence=min(cf0.open_iris_confidence, cf1.open_iris_confidence),
        left_occluded_iris_confidence=max(
            cf0.left_occluded_iris_confidence, cf1.left_occluded_iris_confidence
        ),
        right_occluded_iris_confidence=max(
            cf0.right_occluded_iris_confidence, cf1.right_occluded_iris_confidence
        ),
        occluded_iris_confidence=max(cf0.occluded_iris_confidence, cf1.occluded_iris_confidence),
        iris_texture_flicker=max(cf0.iris_texture_flicker, cf1.iris_texture_flicker),
        binocular_disconjugacy_rad=max(
            cf0.binocular_disconjugacy_rad, cf1.binocular_disconjugacy_rad
        ),
        gaze_observation_accepted=(
            cf0.gaze_observation_accepted and cf1.gaze_observation_accepted
        ),
        lid_control_confidence=min(cf0.lid_control_confidence, cf1.lid_control_confidence),
        gaze_control_confidence=min(cf0.gaze_control_confidence, cf1.gaze_control_confidence),
    )

    mono_ns = s0.monotonic_ns + int(round((s1.monotonic_ns - s0.monotonic_ns) * u))
    mono_ns = max(s0.monotonic_ns, mono_ns)

    prov = ResampleProvenance(
        source_frame_left=s0.frame_index,
        source_frame_right=s1.frame_index,
        source_sample_start_48k=s0.first_sample_48k,
        source_sample_end_48k=s1.end_sample_48k,
        source_rate_hz=s0.cadence_hz,
        interpolation_alpha=u,
        interpolation_method="bounded_hermite_c1",
    )

    return OcularSample(
        schema_version=OCULAR_SCHEMA_VERSION,
        run=ref.run,
        session=ref.session,
        turn=ref.turn,
        epoch=ref.epoch,
        sequence=sequence_30,
        frame_index=frame_index_30,
        cadence_hz=RENDER_FPS_30,
        sample_rate_hz=PRESENTATION_RATE_HZ,
        first_sample_48k=first_sample_48k,
        end_sample_48k=end_sample_48k,
        center_sample_48k=center_s,
        valid_samples_48k=valid_samples_48k,
        group_index=ref.group_index,
        group_frame_offset=ref.group_frame_offset,
        is_group_boundary=(s1.is_group_boundary and ref is s1 and center_s - s1.first_sample_48k < RENDER_TICK_48K),
        character_revision=ref.character_revision,
        basis_revision=ref.basis_revision,
        source_basis_revision=ref.source_basis_revision,
        trace_kind=ref.trace_kind,
        outcome="ok",
        discontinuity=False,
        monotonic_ns=mono_ns,
        head_pose_v3=_interp_head_pose(s0.head_pose_v3, s1.head_pose_v3, u),
        confidence=confidence,
        raw=raw_state,
        corrected=corrected,
        active_directive_id=ref.active_directive_id,
        directed_sustained_closure=ref.directed_sustained_closure,
        epoch_transition=epoch_transition,
        resample=prov,
    )


def resample_track_25_to_30(
    samples_25hz: Sequence[OcularSample],
    *,
    geometry: OcularGeometryConfig | None = None,
    upper_lid_gaze_pitch_gain: float = 0.22,
    total_valid_samples_48k: int | None = None,
) -> list[OcularSample]:
    """Resample an accepted native 25 Hz track onto exact 30 Hz (1,600-sample) 48 kHz ticks."""
    accepted = [s for s in samples_25hz if s.outcome == "ok"]
    if not accepted:
        return []
    for i, s in enumerate(accepted):
        if s.cadence_hz != NATIVE_FPS_25:
            raise OcularContractError(
                f"Expected native {NATIVE_FPS_25} Hz input sample at index {i}, got {s.cadence_hz} Hz"
            )
        if i > 0 and s.center_sample_48k <= accepted[i - 1].center_sample_48k:
            raise OcularContractError("Input 25 Hz samples must have strictly increasing timestamps")

    geom = geometry or OcularGeometryConfig()
    start_48k = accepted[0].first_sample_48k
    last = accepted[-1]
    inferred_valid_end = last.first_sample_48k + last.valid_samples_48k
    valid_end_48k = (
        start_48k + total_valid_samples_48k
        if total_valid_samples_48k is not None
        else inferred_valid_end
    )
    if valid_end_48k <= start_48k:
        return []

    n_30 = math.ceil((valid_end_48k - start_48k) / RENDER_TICK_48K)
    out: list[OcularSample] = []
    bracket = 0
    prev_epoch = accepted[0].epoch
    prev_mono = accepted[0].monotonic_ns

    for m in range(n_30):
        first_s = start_48k + m * RENDER_TICK_48K
        end_s = first_s + RENDER_TICK_48K
        center_s = first_s + RENDER_TICK_48K // 2
        valid_s = min(RENDER_TICK_48K, max(0, valid_end_48k - first_s))

        while (
            bracket + 1 < len(accepted)
            and accepted[bracket + 1].center_sample_48k <= center_s
        ):
            bracket += 1

        if center_s <= accepted[0].center_sample_48k:
            s0 = accepted[0]
            s1 = accepted[0]
        elif bracket + 1 >= len(accepted):
            s0 = accepted[-1]
            s1 = accepted[-1]
        else:
            s0 = accepted[bracket]
            s1 = accepted[bracket + 1]

        ref_epoch = s0.epoch if center_s < s1.first_sample_48k else s1.epoch
        ep_trans = m > 0 and ref_epoch > prev_epoch
        prev_epoch = max(prev_epoch, ref_epoch)

        sample_30 = _interpolate_pair(
            s0,
            s1,
            frame_index_30=m,
            sequence_30=m,
            first_sample_48k=first_s,
            end_sample_48k=end_s,
            valid_samples_48k=valid_s,
            geometry=geom,
            upper_lid_gaze_pitch_gain=upper_lid_gaze_pitch_gain,
            epoch_transition=ep_trans,
        )
        if sample_30.monotonic_ns < prev_mono:
            sample_30 = replace(sample_30, monotonic_ns=prev_mono)
        prev_mono = sample_30.monotonic_ns
        out.append(sample_30)

    return out


class StreamingResampler25To30:
    """Streaming 1-frame-lookahead (40 ms) bounded Hermite resampler from 25 Hz to 30 Hz."""

    def __init__(
        self,
        *,
        geometry: OcularGeometryConfig | None = None,
        upper_lid_gaze_pitch_gain: float = 0.22,
    ) -> None:
        self.geometry = geometry or OcularGeometryConfig()
        self.upper_lid_gaze_pitch_gain = upper_lid_gaze_pitch_gain
        self._prev: OcularSample | None = None
        self._next_frame_index_30: int = 0
        self._next_first_48k: int | None = None
        self._prev_epoch: int = 0
        self._prev_mono: int = 0

    def push(self, sample_25: OcularSample) -> list[OcularSample]:
        """Push one native 25 Hz sample and return all 30 Hz samples now ready."""
        if sample_25.outcome != "ok":
            return []
        if sample_25.cadence_hz != NATIVE_FPS_25:
            raise OcularContractError(
                f"StreamingResampler25To30 expects 25 Hz input, got {sample_25.cadence_hz} Hz"
            )
        emitted: list[OcularSample] = []
        if self._prev is None:
            self._prev = sample_25
            self._next_first_48k = sample_25.first_sample_48k
            self._prev_epoch = sample_25.epoch
            self._prev_mono = sample_25.monotonic_ns
            # Emit leading 30 Hz frame whose center precedes or equals the first 25 Hz center
            assert self._next_first_48k is not None
            while self._next_first_48k + RENDER_TICK_48K // 2 <= sample_25.center_sample_48k:
                emitted.append(self._emit_one(sample_25, sample_25, RENDER_TICK_48K))
            return emitted

        if sample_25.center_sample_48k <= self._prev.center_sample_48k:
            raise OcularContractError("StreamingResampler25To30 requires increasing timestamps")

        assert self._next_first_48k is not None
        while self._next_first_48k + RENDER_TICK_48K // 2 <= sample_25.center_sample_48k:
            emitted.append(self._emit_one(self._prev, sample_25, RENDER_TICK_48K))

        self._prev = sample_25
        return emitted

    def flush(self) -> list[OcularSample]:
        """Flush any trailing 30 Hz tick(s) covering the final native 25 Hz sample's valid span."""
        if self._prev is None or self._next_first_48k is None:
            return []
        valid_end = self._prev.first_sample_48k + self._prev.valid_samples_48k
        emitted: list[OcularSample] = []
        while self._next_first_48k < valid_end:
            valid_s = min(RENDER_TICK_48K, valid_end - self._next_first_48k)
            emitted.append(self._emit_one(self._prev, self._prev, valid_s))
        return emitted

    def _emit_one(
        self, s0: OcularSample, s1: OcularSample, valid_s: int
    ) -> OcularSample:
        assert self._next_first_48k is not None
        first_s = self._next_first_48k
        end_s = first_s + RENDER_TICK_48K
        center_s = first_s + RENDER_TICK_48K // 2
        ref_epoch = s0.epoch if center_s < s1.first_sample_48k else s1.epoch
        ep_trans = self._next_frame_index_30 > 0 and ref_epoch > self._prev_epoch
        self._prev_epoch = max(self._prev_epoch, ref_epoch)
        item = _interpolate_pair(
            s0,
            s1,
            frame_index_30=self._next_frame_index_30,
            sequence_30=self._next_frame_index_30,
            first_sample_48k=first_s,
            end_sample_48k=end_s,
            valid_samples_48k=valid_s,
            geometry=self.geometry,
            upper_lid_gaze_pitch_gain=self.upper_lid_gaze_pitch_gain,
            epoch_transition=ep_trans,
        )
        if item.monotonic_ns < self._prev_mono:
            item = replace(item, monotonic_ns=self._prev_mono)
        self._prev_mono = item.monotonic_ns
        self._next_frame_index_30 += 1
        self._next_first_48k += RENDER_TICK_48K
        return item
