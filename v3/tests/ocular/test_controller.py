"""Synthetic CPU unit tests for OcularController: blinks, stalls, expressive/directed holds, saccades, occlusion, tracking loss, groups, and speech cancellation."""

from __future__ import annotations

import math

import pytest

from v3.ocular.contracts import (
    ClosureClassification,
    ControllerConfig,
    EyeObservation,
    GazePhase,
    HeadPoseV3,
    LidPhase,
    NATIVE_TICK_48K,
    OcularContractError,
    OcularDirective,
    OcularObservation,
)
from v3.ocular.controller import OcularController


def make_obs(
    frame_index: int,
    *,
    closure: float = 0.0,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    vergence_deg: float = 4.2,
    open_iris_conf: float = 0.92,
    lid_edge_conf: float = 0.95,
    tracking_conf: float = 0.98,
    detected: bool = True,
    expressive_score: float = 0.0,
    iris_smeared: bool = False,
    epoch: int = 0,
    group_frames: int = 28,
    discontinuity: bool = False,
    tick_48k: int = NATIVE_TICK_48K,
) -> OcularObservation:
    """Build a synthetic native-cadence OcularObservation without real media."""
    first_s = frame_index * tick_48k
    end_s = (frame_index + 1) * tick_48k
    mono_ns = (first_s * 1_000_000_000) // 48000
    if not detected:
        return OcularObservation(
            frame_index=frame_index,
            first_sample_48k=first_s,
            end_sample_48k=end_s,
            epoch=epoch,
            group_index=frame_index // group_frames,
            group_frame_offset=frame_index % group_frames,
            is_group_boundary=(frame_index > 0 and frame_index % group_frames == 0),
            discontinuity=discontinuity,
            detected=False,
            tracking_confidence=0.0,
            failure_reason="synthetic_loss",
            head_pose_v3=None,
            left_eye=EyeObservation.lost(),
            right_eye=EyeObservation.lost(),
            observed_lid_phase=LidPhase.TRACKING_LOSS_HOLD,
            monotonic_ns=mono_ns,
        )

    ap_norm = 0.105 * (1.0 - closure) + 0.016 * closure
    occluded = closure >= 0.52 or ap_norm < 0.048
    pupil_vis = max(0.0, min(1.0, 1.0 - closure * 1.35))
    occ_conf = min(1.0, max(0.0, (closure - 0.25) / 0.55))
    eff_open_conf = 0.0 if occluded else (0.15 if iris_smeared else open_iris_conf)

    vy = math.radians(yaw_deg)
    vp = math.radians(pitch_deg)
    vg = math.radians(vergence_deg)
    l_yaw = None if occluded else (vy - 0.5 * vg)
    r_yaw = None if occluded else (vy + 0.5 * vg)
    l_pitch = None if occluded else vp
    r_pitch = None if occluded else vp

    eye_l = EyeObservation(
        aperture_norm=ap_norm,
        eye_aspect_ratio=ap_norm * 3.1,
        lid_closure_raw=closure,
        lid_edge_confidence=lid_edge_conf,
        pupil_visible_fraction=pupil_vis,
        iris_visible_fraction=pupil_vis,
        open_iris_confidence=eff_open_conf,
        occluded_iris_confidence=occ_conf,
        iris_occluded=occluded,
        iris_smeared=iris_smeared,
        gaze_yaw_rad=l_yaw,
        gaze_pitch_rad=l_pitch,
        iris_texture_flicker=3.5 if iris_smeared else 0.2,
    )
    eye_r = EyeObservation(
        aperture_norm=ap_norm,
        eye_aspect_ratio=ap_norm * 3.1,
        lid_closure_raw=closure,
        lid_edge_confidence=lid_edge_conf,
        pupil_visible_fraction=pupil_vis,
        iris_visible_fraction=pupil_vis,
        open_iris_confidence=eff_open_conf,
        occluded_iris_confidence=occ_conf,
        iris_occluded=occluded,
        iris_smeared=iris_smeared,
        gaze_yaw_rad=r_yaw,
        gaze_pitch_rad=r_pitch,
        iris_texture_flicker=3.5 if iris_smeared else 0.2,
    )
    obs_phase = LidPhase.CLOSED if closure >= 0.65 else LidPhase.OPEN
    return OcularObservation(
        frame_index=frame_index,
        first_sample_48k=first_s,
        end_sample_48k=end_s,
        epoch=epoch,
        group_index=frame_index // group_frames,
        group_frame_offset=frame_index % group_frames,
        is_group_boundary=(frame_index > 0 and frame_index % group_frames == 0),
        discontinuity=discontinuity,
        detected=True,
        tracking_confidence=tracking_conf,
        head_pose_v3=HeadPoseV3(yaw_deg=2.0, pitch_deg=-1.0, roll_deg=0.5),
        left_eye=eye_l,
        right_eye=eye_r,
        expressive_closure_score=expressive_score,
        observed_lid_phase=obs_phase,
        monotonic_ns=mono_ns,
    )


def test_normal_spontaneous_blink_is_crisp_and_gaze_survives_occlusion() -> None:
    ctrl = OcularController()
    # Fixate at (+7 deg yaw, -3 deg pitch), perform a normal 200 ms blink (5 frames at 25 Hz)
    blink_closures = [0.0] * 6 + [0.45, 0.96, 0.98, 0.60, 0.15] + [0.0] * 8
    obs = [
        make_obs(i, closure=cl, yaw_deg=7.0, pitch_deg=-3.0)
        for i, cl in enumerate(blink_closures)
    ]
    out = ctrl.process_sequence(obs)

    # Blink reaches crisp full closure (not low-pass smeared down to ~0.5!) and never false-stalls
    peak_closure = max(s.corrected.left_lid_closure for s in out)
    assert peak_closure >= 0.90
    assert not any(s.corrected.stall_corrected for s in out)
    assert out[-1].corrected.lid_phase == LidPhase.OPEN
    assert out[-1].corrected.left_lid_closure < 0.05

    # Gaze survives occlusion with zero deflection
    for s in out:
        assert math.degrees(s.corrected.version_yaw_rad) == pytest.approx(7.0, abs=0.15)
        assert math.degrees(s.corrected.version_pitch_rad) == pytest.approx(-3.0, abs=0.15)
    assert any(s.corrected.gaze_held_through_occlusion for s in out)
    # No occluded frame accepted as a gaze observation
    for s in out:
        if s.raw.left_iris_occluded:
            assert s.confidence.gaze_observation_accepted is False


def test_680ms_false_stall_reopens_smoothly_without_oscillation() -> None:
    ctrl = OcularController(config=ControllerConfig(max_spontaneous_closed_dwell_ms=160.0))
    # 10 open frames + 17 frames (680 ms) flat near-closure (closure=0.82, expressive=0.05) + 10 open
    seq = [0.0] * 10 + [0.82] * 17 + [0.0] * 10
    obs = [make_obs(i, closure=cl, expressive_score=0.05) for i, cl in enumerate(seq)]
    out = ctrl.process_sequence(obs)

    # False stall triggered and corrected
    assert any(s.corrected.lid_phase == LidPhase.STALL_RECOVERY for s in out)
    assert any(s.corrected.stall_corrected for s in out)

    # Longest corrected near-closed run must be physiological (<= 240 ms), far below raw 680 ms!
    corr_closed_run = 0
    best_run = 0
    for s in out:
        if s.corrected.left_lid_closure >= 0.65:
            corr_closed_run += 1
            best_run = max(best_run, corr_closed_run)
        else:
            corr_closed_run = 0
    assert best_run * 40.0 <= 240.0

    # No oscillation during the remainder of the 680 ms stall (stays cleanly OPEN after recovery)
    reopened_idx = next(
        i for i in range(14, 27) if out[i].corrected.lid_phase == LidPhase.OPEN
    )
    for i in range(reopened_idx, 27):
        assert out[i].corrected.left_lid_closure < 0.15
        assert out[i].corrected.stall_corrected is True

    # Smooth recovery when raw eventually reopens (stall_corrected clears cleanly)
    assert out[-1].corrected.lid_phase == LidPhase.OPEN
    assert out[-1].corrected.stall_corrected is False


def test_time_shift_invariance_proves_zero_hardcoded_frame_fixes() -> None:
    """Running identical stall + smeared-iris events at different frame offsets yields identical corrections."""

    def build_scenario(stall_start: int, smear_start: int, total: int) -> list[OcularObservation]:
        items: list[OcularObservation] = []
        for i in range(total):
            cl = 0.0
            smeared = False
            yaw = 5.0
            if stall_start <= i < stall_start + 17:
                cl = 0.82
            elif smear_start <= i < smear_start + 2:
                smeared = True
                yaw = -18.0  # wild smeared iris deflection right before blink
            elif smear_start + 2 <= i < smear_start + 6:
                cl = 0.95
            items.append(make_obs(i, closure=cl, yaw_deg=yaw, iris_smeared=smeared))
        return items

    # Placement A mirrors b_77_512 timing (59..75 and 252..253); Placement B shifts both far away!
    out_a = OcularController().process_sequence(build_scenario(59, 252, 280))
    out_b = OcularController().process_sequence(build_scenario(15, 110, 140))

    # Compare the entire 25-frame window around the stall
    for k in range(25):
        sa = out_a[57 + k].corrected
        sb = out_b[13 + k].corrected
        assert sa.left_lid_closure == pytest.approx(sb.left_lid_closure, abs=1e-6)
        assert sa.lid_phase == sb.lid_phase
        assert sa.stall_corrected == sb.stall_corrected

    # Compare the entire 12-frame window around the pre-blink smeared iris + blink
    for k in range(12):
        sa = out_a[250 + k].corrected
        sb = out_b[108 + k].corrected
        assert sa.version_yaw_rad == pytest.approx(sb.version_yaw_rad, abs=1e-6)
        assert sa.left_lid_closure == pytest.approx(sb.left_lid_closure, abs=1e-6)
        # In BOTH placements, smeared iris NEVER pulled fixation away from 5.0 deg!
        assert math.degrees(sa.version_yaw_rad) == pytest.approx(5.0, abs=0.1)


def test_sustained_expressive_closure_and_explicit_directed_sustained_closure_preserved() -> None:
    # 1. Observed expressive sustained closure (680 ms smile-squint / wince with high expressive cue)
    ctrl_expr = OcularController()
    seq_expr = [
        make_obs(i, closure=(0.88 if 5 <= i < 22 else 0.0), expressive_score=(0.82 if 5 <= i < 22 else 0.05))
        for i in range(32)
    ]
    out_expr = ctrl_expr.process_sequence(seq_expr)
    # Must stay closed in SUSTAINED_EXPRESSIVE across the full expressive interval (no false stall!)
    assert not any(s.corrected.stall_corrected for s in out_expr)
    closed_frames = sum(1 for s in out_expr[6:22] if s.corrected.left_lid_closure >= 0.70)
    assert closed_frames >= 15
    assert out_expr[15].corrected.lid_phase == LidPhase.SUSTAINED_EXPRESSIVE
    assert out_expr[15].corrected.closure_classification == ClosureClassification.OBSERVED_EXPRESSIVE
    # Smoothly reopens after expression finishes
    assert out_expr[-1].corrected.lid_phase == LidPhase.OPEN
    assert out_expr[-1].corrected.left_lid_closure < 0.05

    # 2. Explicit directed sustained closure over open neutral raw observations (800 ms = 20 frames)
    ctrl_dir = OcularController()
    directive = OcularDirective(
        directive_id="pensive_hold",
        epoch=0,
        speech_coupled=False,
        sustained_closure=True,
        target_closure=0.95,
        start_sample_48k=5 * NATIVE_TICK_48K,
        end_sample_48k=25 * NATIVE_TICK_48K,
        reason="directed_pensive",
    )
    seq_open = [make_obs(i, closure=0.0, expressive_score=0.0) for i in range(36)]
    out_dir = ctrl_dir.process_sequence(seq_open, directives=[directive])

    # Closed throughout directed span, never flagged as false stall, cleanly reopens afterward
    assert all(out_dir[i].directed_sustained_closure for i in range(5, 25))
    assert all(out_dir[i].corrected.left_lid_closure >= 0.85 for i in range(7, 25))
    assert out_dir[18].corrected.lid_phase == LidPhase.SUSTAINED_EXPRESSIVE
    assert out_dir[18].corrected.closure_classification == ClosureClassification.DIRECTED_SUSTAINED
    assert not any(s.corrected.stall_corrected for s in out_dir)
    assert out_dir[25].corrected.lid_phase == LidPhase.REOPENING
    assert out_dir[-1].corrected.lid_phase == LidPhase.OPEN
    assert out_dir[-1].corrected.left_lid_closure < 0.05


def test_saccade_preserves_ballistic_speed_without_low_pass_smearing() -> None:
    ctrl = OcularController()
    # Steady fixation at -6 deg for 6 frames, then clean conjugate saccade to +6 deg (12 deg jump)
    obs = [
        make_obs(i, yaw_deg=(-6.0 if i < 6 else +6.0), pitch_deg=0.0, open_iris_conf=0.95)
        for i in range(16)
    ]
    out = ctrl.process_sequence(obs)

    assert any(s.corrected.saccade_active for s in out[6:10])
    # Must arrive cleanly within <= 3 native 25 Hz frames (120 ms) with physiological peak speed (> 110 deg/s)
    peak_vel_deg_s = max(abs(math.degrees(s.corrected.version_yaw_vel_rad_s)) for s in out[6:10])
    assert peak_vel_deg_s > 110.0
    assert math.degrees(out[8].corrected.version_yaw_rad) == pytest.approx(6.0, abs=0.25)
    # Zero overshoot past +6.0 deg
    assert max(math.degrees(s.corrected.version_yaw_rad) for s in out) <= 6.05
    assert out[-1].corrected.gaze_phase == GazePhase.FIXATION


def test_smooth_pursuit_carries_velocity_and_group_boundary_blocks_single_frame_glitch() -> None:
    ctrl = OcularController()
    # 1. Smooth pursuit sweep at 15 deg/s (0.6 deg/frame at 25 Hz) across a 28-frame group boundary
    obs = []
    for i in range(36):
        yaw = -6.0 + 0.6 * i if i < 20 else 6.0
        # Inject a 1-frame transient gaze glitch right on the group boundary (frame 28)
        if i == 28:
            yaw = -12.0
        obs.append(make_obs(i, yaw_deg=yaw, pitch_deg=1.0, group_frames=28))

    out = ctrl.process_sequence(obs)
    assert any(s.corrected.gaze_phase == GazePhase.SMOOTH_PURSUIT for s in out[4:20])
    # Group boundary 1-frame glitch at frame 28 must NOT pull fixation to -12 deg!
    assert out[28].is_group_boundary is True
    assert math.degrees(out[28].corrected.version_yaw_rad) == pytest.approx(6.0, abs=0.35)
    assert math.degrees(out[29].corrected.version_yaw_rad) == pytest.approx(6.0, abs=0.35)

    # 2. A REAL sustained saccade starting ON a group boundary still executes crisply!
    ctrl2 = OcularController()
    obs2 = [
        make_obs(i, yaw_deg=(0.0 if i < 28 else 9.0), group_frames=28)
        for i in range(36)
    ]
    out2 = ctrl2.process_sequence(obs2)
    assert math.degrees(out2[32].corrected.version_yaw_rad) == pytest.approx(9.0, abs=0.2)


def test_speech_cancellation_carries_blink_drops_old_speech_and_fences_stale_epoch() -> None:
    ctrl = OcularController()

    # Speech-coupled gaze shift scheduled for epoch 0 + non-speech listener sustained closure
    speech_dir = OcularDirective(
        directive_id="speech_emphasis_gaze",
        epoch=0,
        speech_coupled=True,
        fixation_point_head_m=(0.25, 0.0, 0.85),
        start_sample_48k=12 * NATIVE_TICK_48K,
        end_sample_48k=24 * NATIVE_TICK_48K,
    )
    ctrl.add_directive(speech_dir)

    # Frames 0..5 open at 0 deg; frame 6 starts a blink (CLOSING)
    for i in range(6):
        ctrl.step(make_obs(i, closure=0.0, yaw_deg=0.0, epoch=0))
    s_closing = ctrl.step(make_obs(6, closure=0.55, yaw_deg=0.0, epoch=0))
    assert s_closing.corrected.lid_phase == LidPhase.CLOSING
    pre_cancel_closure = s_closing.corrected.left_lid_closure
    assert pre_cancel_closure > 0.25

    # Speech cancellation occurs MID-BLINK!
    snap = ctrl.cancel_speech(new_epoch=1, cutoff_sample_48k=7 * NATIVE_TICK_48K)
    assert snap.active_epoch == 1
    assert snap.lid_phase == LidPhase.CLOSING
    assert snap.left_lid_closure == pytest.approx(pre_cancel_closure)

    # Late stale observation from epoch 0 is rejected WITHOUT mutating physical state!
    stale_obs = make_obs(7, closure=0.0, yaw_deg=-20.0, epoch=0)
    s_stale = ctrl.step(stale_obs)
    assert s_stale.outcome == "rejected_stale_epoch"
    assert ctrl.snapshot().lid_phase == LidPhase.CLOSING
    assert ctrl.snapshot().left_lid_closure == pytest.approx(pre_cancel_closure)

    # Stale speech-coupled directive from epoch 0 cannot be re-added
    assert ctrl.add_directive(speech_dir) is False

    # Epoch 1 continues: active blink finishes smoothly (CLOSED -> REOPENING -> OPEN),
    # and the cancelled epoch-0 speech_emphasis_gaze NEVER fires at frames 12..24!
    ep1_out = []
    for i in range(7, 20):
        cl = 0.96 if i in (7, 8) else (0.45 if i == 9 else 0.0)
        ep1_out.append(ctrl.step(make_obs(i, closure=cl, yaw_deg=0.0, epoch=1)))

    assert ep1_out[0].epoch_transition is True
    assert max(s.corrected.left_lid_closure for s in ep1_out[:3]) >= 0.90
    assert ep1_out[-1].corrected.lid_phase == LidPhase.OPEN
    # Cancelled speech-coupled gaze target (+0.25 m -> ~16 deg) NEVER leaked into epoch 1
    for s in ep1_out:
        assert abs(math.degrees(s.corrected.version_yaw_rad)) < 1.0

    # Non-increasing epoch on cancel_speech is rejected
    with pytest.raises(OcularContractError):
        ctrl.cancel_speech(new_epoch=1)


def test_tracking_loss_finishes_active_blink_and_reacquires_cleanly() -> None:
    ctrl = OcularController()
    for i in range(5):
        ctrl.step(make_obs(i, closure=0.0, yaw_deg=6.0))
    # Start blink on frame 5, then lose tracking for 10 frames!
    ctrl.step(make_obs(5, closure=0.55, yaw_deg=6.0))
    lost_out = [ctrl.step(make_obs(i, detected=False)) for i in range(6, 16)]

    # Blink MUST finish its arc (hit closed peak then reopen) rather than freezing at 0.55!
    assert max(s.corrected.left_lid_closure for s in lost_out[:3]) >= 0.85
    assert lost_out[-1].corrected.left_lid_closure < 0.08
    assert lost_out[-1].corrected.lid_phase == LidPhase.TRACKING_LOSS_HOLD
    assert lost_out[-1].corrected.gaze_phase == GazePhase.TRACKING_LOSS
    # Short tracking loss (400 ms < relax delay) keeps carried fixation intact
    assert math.degrees(lost_out[-1].corrected.version_yaw_rad) == pytest.approx(6.0, abs=0.2)

    # Reacquire cleanly when face returns
    rec = [ctrl.step(make_obs(i, closure=0.0, yaw_deg=6.0)) for i in range(16, 20)]
    assert rec[-1].corrected.lid_phase == LidPhase.OPEN
    assert rec[-1].corrected.gaze_phase == GazePhase.FIXATION


def test_sample_state_at_provides_zero_lookahead_intermediate_evaluation() -> None:
    ctrl = OcularController()
    ctrl.step(make_obs(0, yaw_deg=0.0))
    s1 = ctrl.step(make_obs(1, yaw_deg=10.0))  # launches ballistic saccade
    assert s1.corrected.saccade_active
    mid_sample = s1.center_sample_48k + 800  # +16.67 ms ahead
    snap_before = ctrl.snapshot()
    interp = ctrl.sample_state_at(mid_sample)
    # Must not mutate controller state
    assert ctrl.snapshot() == snap_before
    # Must advance smoothly toward target (+10 deg)
    assert interp.version_yaw_rad >= s1.corrected.version_yaw_rad
    assert interp.version_yaw_rad <= math.radians(10.01)


def test_gaze_shift_during_blink_reacquires_with_clean_saccade_and_bounded_vergence() -> None:
    ctrl = OcularController()
    # Fixate at -5 deg (near vergence 6 deg) -> 5-frame blink -> reopen at +9 deg (far vergence 2 deg)
    obs = []
    for i in range(24):
        if i < 6:
            obs.append(make_obs(i, closure=0.0, yaw_deg=-5.0, vergence_deg=6.0))
        elif i < 11:
            cl = 0.55 if i in (6, 10) else 0.96
            obs.append(make_obs(i, closure=cl, yaw_deg=15.0, vergence_deg=2.0))
        else:
            obs.append(make_obs(i, closure=0.0, yaw_deg=+9.0, vergence_deg=2.2))

    out = ctrl.process_sequence(obs)
    # Throughout occlusion, fixation stayed locked at -5 deg (ignoring occluded frames)
    for s in out[6:11]:
        assert math.degrees(s.corrected.version_yaw_rad) == pytest.approx(-5.0, abs=0.2)
    # After reopening confirmation, a ballistic saccade cleanly acquires +9 deg
    assert any(s.corrected.gaze_phase == GazePhase.REOPEN_REACQUIRE for s in out[11:18])
    assert any(s.corrected.saccade_active for s in out[12:20])
    assert math.degrees(out[-1].corrected.version_yaw_rad) == pytest.approx(9.0, abs=0.2)
    # Small vergence smoothly converged from ~6 deg toward ~2.2 deg within physiological bounds
    assert math.degrees(out[5].corrected.vergence_rad) > 5.0
    assert math.degrees(out[-1].corrected.vergence_rad) < 3.0
    assert all(
        ctrl.config.geometry.min_vergence_rad * 0.95
        <= s.corrected.vergence_rad
        <= ctrl.config.geometry.max_vergence_rad * 1.05
        for s in out
    )


def test_non_speech_directed_sustained_closure_survives_speech_cancellation() -> None:
    ctrl = OcularController()
    listener_closure = OcularDirective(
        directive_id="listener_pensive_closure",
        epoch=0,
        speech_coupled=False,
        sustained_closure=True,
        target_closure=0.95,
        start_sample_48k=2 * NATIVE_TICK_48K,
        end_sample_48k=14 * NATIVE_TICK_48K,
    )
    speech_gaze = OcularDirective(
        directive_id="old_speech_gaze",
        epoch=0,
        speech_coupled=True,
        fixation_point_head_m=(-0.22, 0.0, 0.85),
        start_sample_48k=8 * NATIVE_TICK_48K,
        end_sample_48k=16 * NATIVE_TICK_48K,
    )
    ctrl.add_directive(listener_closure)
    ctrl.add_directive(speech_gaze)

    out = []
    for i in range(18):
        if i == 7:
            ctrl.cancel_speech(new_epoch=1, cutoff_sample_48k=i * NATIVE_TICK_48K)
        ep = 0 if i < 7 else 1
        out.append(ctrl.step(make_obs(i, closure=0.0, yaw_deg=0.0, epoch=ep)))

    # Listener sustained closure survived speech cancellation uninterrupted through frame 13
    assert all(out[i].directed_sustained_closure for i in range(2, 14))
    assert all(out[i].corrected.left_lid_closure >= 0.88 for i in range(4, 14))
    # Cancelled speech-coupled gaze directive NEVER fired
    assert all(abs(math.degrees(s.corrected.version_yaw_rad)) < 0.5 for s in out)
    # Cleanly reopened after directive ended
    assert out[-1].corrected.lid_phase == LidPhase.OPEN
    assert out[-1].corrected.left_lid_closure < 0.05


def test_unobserved_gaze_and_lid_report_zero_confidence_and_prolonged_hold_decays_to_zero() -> None:
    # 1. All-rejected gaze from frame 0 (e.g., uncalibrated/smeared/occluded) -> 0.0 confidence!
    ctrl_unobs = OcularController()
    rejected_seq = [
        make_obs(i, closure=(0.95 if i % 4 == 0 else 0.0), iris_smeared=True, open_iris_conf=0.0)
        for i in range(20)
    ]
    out_unobs = ctrl_unobs.process_sequence(rejected_seq)
    for s in out_unobs:
        assert s.confidence.gaze_observation_accepted is False
        assert s.confidence.gaze_control_confidence == 0.0
        assert s.corrected.gaze_held_through_occlusion is False

    # 2. Tracking loss from frame 0 -> lid_control_confidence == 0.0 as well!
    ctrl_lost = OcularController()
    s_lost0 = ctrl_lost.step(make_obs(0, detected=False))
    assert s_lost0.confidence.lid_control_confidence == 0.0
    assert s_lost0.confidence.gaze_control_confidence == 0.0

    # 3. After valid acquisition: conservative binocular min, gentle short-blink hold, steady decay to ~0!
    ctrl = OcularController()
    # Asymmetric eye confidence: left=0.88, right=0.52 -> accepted gaze_ctrl_conf must be min (0.52), not max (0.88)
    o0 = make_obs(0, yaw_deg=4.0, open_iris_conf=0.88)
    o0 = OcularObservation(
        **{
            **o0.__dict__,
            "right_eye": EyeObservation(**{**o0.right_eye.__dict__, "open_iris_confidence": 0.52}),
        }
    )
    s0 = ctrl.step(o0)
    assert s0.confidence.gaze_observation_accepted is True
    assert s0.confidence.gaze_control_confidence == pytest.approx(0.52, abs=1e-6)

    # Clean high-confidence binocular anchor at frame 1
    s1 = ctrl.step(make_obs(1, yaw_deg=4.0, open_iris_conf=0.85))
    assert s1.confidence.gaze_control_confidence == pytest.approx(0.85, abs=1e-6)

    # Short 160 ms blink (4 occluded frames): retains reasonable hold confidence (> 0.65)
    short_blink = [ctrl.step(make_obs(2 + k, closure=0.95)) for k in range(4)]
    assert all(s.corrected.gaze_held_through_occlusion for s in short_blink)
    assert short_blink[-1].confidence.gaze_control_confidence > 0.65

    # Prolonged 3-second unobserved open-eye smear (75 frames): decays strictly below 0.10 (no 0.30 floor!)
    prolonged = [ctrl.step(make_obs(6 + k, closure=0.0, iris_smeared=True)) for k in range(75)]
    assert prolonged[-1].confidence.gaze_control_confidence < 0.10
    assert prolonged[-1].confidence.gaze_control_confidence < prolonged[10].confidence.gaze_control_confidence


def test_normal_160ms_blink_reopening_never_false_stalls_and_1frame_expr_spike_blocked() -> None:
    # 1. Normal 160 ms blink actively reopening on frame 5 must NOT trigger FALSE_STALL
    ctrl = OcularController(config=ControllerConfig(max_spontaneous_closed_dwell_ms=160.0))
    closures = [0.0, 0.0, 0.0, 0.98, 1.0, 1.0, 0.82, 0.35, 0.05, 0.0, 0.0]
    out = ctrl.process_sequence([make_obs(i, closure=cl) for i, cl in enumerate(closures)])
    assert not any(s.corrected.stall_corrected for s in out)
    assert not any(s.corrected.lid_phase == LidPhase.STALL_RECOVERY for s in out)
    assert max(s.corrected.left_lid_closure for s in out) >= 0.92
    assert out[-1].corrected.lid_phase == LidPhase.OPEN

    # 2. A 1-frame expressive score glitch during active stall suppression must NOT cause re-closure
    ctrl2 = OcularController(config=ControllerConfig(max_spontaneous_closed_dwell_ms=160.0))
    obs2 = []
    for i in range(30):
        cl = 0.90 if 4 <= i < 24 else 0.0
        # Inject a single-frame spurious expressive score spike at frame 16 (mid-stall recovery)
        expr = 0.85 if i == 16 else 0.05
        obs2.append(make_obs(i, closure=cl, expressive_score=expr))
    out2 = ctrl2.process_sequence(obs2)
    assert any(s.corrected.lid_phase == LidPhase.STALL_RECOVERY for s in out2)
    # Once reopened by stall recovery, lids must stay open across the 1-frame spike at frame 16
    assert out2[15].corrected.left_lid_closure < 0.15
    assert out2[16].corrected.left_lid_closure < 0.15
    assert out2[17].corrected.left_lid_closure < 0.15
