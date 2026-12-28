"""V3 R1 Visual Ceiling Experiment: 5x5 grid, 45s 30fps directed performance, H.264 comparison & traces."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

from v3.eval.probe_trace import export_events
from v3.portrait.calibrate import (
    AnalyticFixtureObserver,
    DenseFlowRegionObserver,
    calibrate_portrait,
)
from v3.portrait.compose import (
    OralInteriorAtlas,
    WholeShotCompositor,
    build_raw_vs_compressed_panel,
    extract_diagnostic_crops,
)
from v3.portrait.contracts import (
    ALL_CONTROL_NAMES,
    CalibrationPack,
    ControlGovernor,
    ControlState,
    EVIDENCE_FIXTURE_ANALYTIC,
    EVIDENCE_FIXTURE_REAL_WEIGHTS,
    EVIDENCE_VETTED_REAL,
    KinematicLimits,
    MOVING_REGION_SIZE,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PoseBounds,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
    TraceEvent,
    VIDEO_FPS,
    frame_sample_interval,
    kinematic_limits_from_manifest,
    load_manifest,
    pose_bounds_from_manifest,
    run_preflight,
)
from v3.portrait.liveportrait_model import load_liveportrait_human_bundle
from v3.portrait.render import (
    AnalyticFixtureRenderer,
    LivePortraitRenderer,
    build_synthetic_fixture_pack,
    load_vetted_character_pack,
    load_character_pack,
)

GRID_YAWS_DEG: tuple[float, ...] = (-12.0, -6.0, 0.0, 6.0, 12.0)
GRID_EXPRESSIONS: tuple[tuple[str, dict[str, float]], ...] = (
    ("neutral", {}),
    ("blink", {"blink_l": 1.0, "blink_r": 1.0}),
    ("seal (/m/)", {"seal": 1.0}),
    ("open (/a/)", {"jaw": 0.90}),
    ("rounded (/u/)", {"round": 0.95, "jaw": 0.25}),
)

CEILING_DURATION_S = 45
CEILING_TOTAL_FRAMES = CEILING_DURATION_S * VIDEO_FPS  # 1350
INTERRUPTION_FRAME_ID = int(30.5 * VIDEO_FPS)  # frame 915, sample 1,464,000


def _ease(u: float) -> float:
    """One-way cosine transition with zero velocity at both ends."""
    return 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, u)))


def _smooth_bump(t: float, t0: float, t1: float) -> float:
    """C1 raised-cosine pulse in [0, 1] supported on [t0, t1]."""
    if t <= t0 or t >= t1:
        return 0.0
    u = (t - t0) / (t1 - t0)
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * u))


def _trapezoid(t: float, t0: float, t1: float, ramp: float = 0.12) -> float:
    """Smooth cosine-ramped trapezoid plateau in [0, 1] on [t0, t1]."""
    if t <= t0 or t >= t1:
        return 0.0
    r = min(ramp, 0.45 * (t1 - t0))
    if t < t0 + r:
        u = (t - t0) / max(1e-6, r)
        return 0.5 * (1.0 - math.cos(math.pi * u))
    if t > t1 - r:
        u = (t1 - t) / max(1e-6, r)
        return 0.5 * (1.0 - math.cos(math.pi * u))
    return 1.0


def _blink_curve(t: float, centers: Sequence[float], duration: float = 0.22) -> float:
    val = 0.0
    half = duration * 0.5
    for c in centers:
        if c - half < t < c + half:
            # Asymmetric human blink: faster close (~40%), slightly softer reopen (~60%)
            u = (t - (c - half)) / duration
            if u < 0.4:
                b = 0.5 * (1.0 - math.cos(math.pi * u / 0.4))
            else:
                b = 0.5 * (1.0 + math.cos(math.pi * (u - 0.4) / 0.6))
            val = max(val, b)
    return float(np.clip(val, 0.0, 1.0))


@dataclass(frozen=True)
class DirectedBeat:
    name: str
    t_start: float
    t_end: float
    controls: dict[str, float]


def _articulation_beats() -> list[DirectedBeat]:
    """Timed speech beats for 10-30.5 s covering open vowels, 'Bob packed my blue mug',
    'Five very fine violets', 'We owe you two', short laugh, rapid speech, and pre-interrupt syllable.
    """
    return [
        # 12.2 - 14.8s: Turn onset & open vowels ("Ah - oh - ee")
        DirectedBeat("onset_ah", 12.20, 13.00, {"jaw": 0.85, "spread": 0.10}),
        DirectedBeat("onset_oh", 13.05, 13.85, {"jaw": 0.48, "round": 0.78}),
        DirectedBeat("onset_ee", 13.90, 14.65, {"jaw": 0.30, "spread": 0.75}),
        DirectedBeat("onset_settle", 14.65, 14.95, {"seal": 0.85}),
        # 15.0 - 18.4s: "Bob packed my blue mug" (explicit bilabial seals + rounded /u/)
        DirectedBeat("bob_B1", 15.05, 15.23, {"seal": 1.0}),
        DirectedBeat("bob_AA", 15.22, 15.52, {"jaw": 0.88}),
        DirectedBeat("bob_B2", 15.51, 15.70, {"seal": 1.0}),
        DirectedBeat("packed_P", 15.74, 15.92, {"seal": 1.0}),
        DirectedBeat("packed_AE", 15.91, 16.22, {"jaw": 0.68, "spread": 0.48}),
        DirectedBeat("my_M", 16.32, 16.54, {"seal": 1.0}),
        DirectedBeat("my_AY", 16.53, 16.82, {"jaw": 0.72, "spread": 0.35}),
        DirectedBeat("blue_B", 16.86, 17.05, {"seal": 1.0}),
        DirectedBeat("blue_UW", 17.04, 17.50, {"round": 0.96, "jaw": 0.28}),
        DirectedBeat("mug_M", 17.52, 17.74, {"seal": 1.0}),
        DirectedBeat("mug_AH", 17.73, 18.08, {"jaw": 0.62}),
        DirectedBeat("mug_end", 18.12, 18.35, {"seal": 0.80}),
        # 18.5 - 21.7s: "Five very fine violets" (labiodental /f v/ contacts at high yaw)
        DirectedBeat("five_F", 18.55, 18.82, {"labiodental": 0.95}),
        DirectedBeat("five_AY", 18.80, 19.12, {"jaw": 0.76, "spread": 0.30}),
        DirectedBeat("five_V", 19.10, 19.34, {"labiodental": 0.90}),
        DirectedBeat("very_V", 19.40, 19.62, {"labiodental": 0.92}),
        DirectedBeat("very_EH", 19.60, 19.95, {"jaw": 0.52, "spread": 0.52}),
        DirectedBeat("fine_F", 20.02, 20.28, {"labiodental": 0.95}),
        DirectedBeat("fine_AY", 20.26, 20.58, {"jaw": 0.72, "spread": 0.25}),
        DirectedBeat("violets_V", 20.66, 20.92, {"labiodental": 0.92}),
        DirectedBeat("violets_AY", 20.90, 21.30, {"jaw": 0.64, "round": 0.22}),
        DirectedBeat("violets_end", 21.35, 21.62, {"seal": 0.70}),
        # 21.8 - 24.4s: "We owe you two" (rounded vowel transitions across yaw)
        DirectedBeat("we_W", 21.82, 22.08, {"round": 0.92, "jaw": 0.16}),
        DirectedBeat("we_IY", 22.06, 22.38, {"spread": 0.78, "jaw": 0.24}),
        DirectedBeat("owe_OW", 22.42, 22.92, {"round": 0.94, "jaw": 0.42}),
        DirectedBeat("you_UW", 22.98, 23.48, {"round": 0.98, "jaw": 0.26}),
        DirectedBeat("two_UW", 23.56, 24.16, {"round": 0.96, "jaw": 0.28}),
        DirectedBeat("two_end", 24.18, 24.40, {"seal": 0.75}),
        # 24.5 - 26.7s: Short natural laugh (cheek + squint + rhythmic breath pulses)
        DirectedBeat("laugh_1", 24.60, 25.00, {"jaw": 0.52, "spread": 0.60, "cheek": 0.85, "squint": 0.55}),
        DirectedBeat("laugh_2", 25.05, 25.42, {"jaw": 0.44, "spread": 0.58, "cheek": 0.82, "squint": 0.50}),
        DirectedBeat("laugh_3", 25.48, 25.85, {"jaw": 0.34, "spread": 0.52, "cheek": 0.70, "squint": 0.40}),
        DirectedBeat("laugh_settle", 25.95, 26.55, {"seal": 0.55, "cheek": 0.32, "spread": 0.22}),
        # 26.8 - 30.0s: Rapid speech cadence (alternating closures, opens, rounds, labiodentals)
        DirectedBeat("rapid_1_p", 26.85, 27.00, {"seal": 1.0}),
        DirectedBeat("rapid_1_a", 26.99, 27.18, {"jaw": 0.80}),
        DirectedBeat("rapid_2_f", 27.18, 27.34, {"labiodental": 0.90}),
        DirectedBeat("rapid_2_u", 27.33, 27.54, {"round": 0.92, "jaw": 0.26}),
        DirectedBeat("rapid_3_b", 27.54, 27.70, {"seal": 1.0}),
        DirectedBeat("rapid_3_i", 27.69, 27.90, {"spread": 0.76, "jaw": 0.32}),
        DirectedBeat("rapid_4_m", 27.90, 28.08, {"seal": 1.0}),
        DirectedBeat("rapid_4_a", 28.07, 28.28, {"jaw": 0.84}),
        DirectedBeat("rapid_5_v", 28.28, 28.45, {"labiodental": 0.92}),
        DirectedBeat("rapid_5_u", 28.44, 28.66, {"round": 0.94, "jaw": 0.28}),
        DirectedBeat("rapid_6_p", 28.66, 28.82, {"seal": 1.0}),
        DirectedBeat("rapid_6_a", 28.81, 29.06, {"jaw": 0.78, "spread": 0.30}),
        DirectedBeat("rapid_7_m", 29.06, 29.24, {"seal": 1.0}),
        DirectedBeat("rapid_7_u", 29.23, 29.52, {"round": 0.90, "jaw": 0.30}),
        DirectedBeat("rapid_8_a", 29.54, 29.88, {"jaw": 0.74, "spread": 0.20}),
        # 30.0 - 30.5s: Active mid-word syllable right before abrupt interruption at frame 915 (30.500s)
        DirectedBeat("pre_interrupt_syllable", 30.00, 30.50, {"jaw": 0.82, "round": 0.35}),
    ]


def build_45s_performance_timeline(
    *,
    character_revision: str,
    basis_revision: str,
    pose_bounds: PoseBounds,
    kinematic_limits: KinematicLimits,
    control_bounds: dict[str, tuple[float, float]] | None = None,
    total_frames: int = CEILING_TOTAL_FRAMES,
) -> list[ControlState]:
    """Generate the continuous 45s (1350 frames @ 30 fps) directed ceiling performance.

    Segments per docs/v3/TRIALS.md & V3_ONE_AVATAR_PLAN.md §1.2.5:
      0-10s  : Quiet listening (breathing, blinks, gaze return, suppressed smile, zero lip chatter)
      10-15s : Turn prep, question brow lift & open vowel onset
      15-30s : Fast/slow articulation ('Bob packed my blue mug', 'Five very fine violets',
               'We owe you two', short laugh, rapid speech) across yaw bounds
      30-35s : Abrupt interruption at t=30.5s (epoch 1 -> 2), immediate oral stop & smooth posture continuation
      35-45s : Recovery, attentive listening, calm breathing, non-looping presence
    """
    beats = _articulation_beats()
    blinks = (2.4, 5.8, 8.9, 11.4, 14.8, 18.4, 21.7, 26.3, 29.9, 32.8, 36.9, 41.8)
    gov = ControlGovernor(
        pose_bounds=pose_bounds,
        limits=kinematic_limits,
        control_bounds=control_bounds,
        dt=1.0 / float(VIDEO_FPS),
    )

    states: list[ControlState] = []
    breath_phase = 0.0

    for frame_id in range(total_frames):
        t = frame_id / float(VIDEO_FPS)
        # Non-periodic slow breathing frequency (~0.23 Hz + gentle modulation so it never loops)
        breath_hz = 0.22 + 0.025 * math.sin(0.07 * t) + 0.015 * math.cos(0.11 * t)
        if 10.2 <= t <= 11.8:
            breath_amp = 1.35  # pre-speech inhale
        elif 24.5 <= t <= 26.0:
            breath_amp = 1.25  # laugh breath
        else:
            breath_amp = 1.0
        breath_phase += 2.0 * math.pi * breath_hz / float(VIDEO_FPS)

        controls: dict[str, float] = {k: 0.0 for k in ALL_CONTROL_NAMES}

        # Natural blinks throughout all segments
        b = _blink_curve(t, blinks)
        controls["blink_l"] = b
        controls["blink_r"] = b

        # Continuous head pose & gaze choreography (distinct non-looping trajectory across 45s)
        if t < 10.0:
            # 0-10s Quiet listening: calm presence, gaze break & return at 3.5-4.7s, suppressed smile at 6.2-7.8s
            turn, epoch, label = 0, 1, "listening"
            yaw = 2.6 * math.sin(0.31 * t) - 1.8 * _trapezoid(t, 3.6, 4.9, 0.35) + 2.2 * _trapezoid(t, 6.2, 8.2, 0.4)
            pitch = -1.2 * math.sin(0.24 * t + 0.4) + 1.4 * _smooth_bump(t, 7.0, 8.1)
            roll = 1.4 * math.sin(0.19 * t + 0.8)
            # Gaze leads head on gaze break & returns before head
            controls["gaze_x"] = -0.52 * _trapezoid(t, 3.35, 4.55, 0.20) + 0.12 * math.sin(0.45 * t)
            controls["gaze_y"] = 0.20 * _trapezoid(t, 3.35, 4.55, 0.20)
            # Suppressed smile (closed lips, subtle cheek/corner lift)
            smile = _trapezoid(t, 6.2, 7.9, 0.45)
            controls["cheek"] = 0.32 * smile
            controls["spread"] = 0.16 * smile
            controls["seal"] = 0.25 + 0.15 * smile  # quiet resting closure, zero lip chatter
        elif t < 15.0:
            # 10-15s Turn prep, question lift, speech onset
            turn, epoch, label = 1, 1, "turn_prep_and_onset"
            yaw = 3.8 * _trapezoid(t, 10.6, 14.5, 0.6) + 1.4 * math.sin(0.5 * t)
            pitch = -2.4 * _trapezoid(t, 10.5, 12.1, 0.4) + 0.8 * math.sin(0.7 * t)
            roll = 1.8 * math.sin(0.35 * (t - 10.0))
            # Join listening continuously, then turn into the first speech
            # pose before the beat instead of stepping nine degrees at 15 s.
            join = _ease((t - 10.0) / 0.55)
            yaw = (1 - join) * 2.6 * math.sin(0.31 * t) + join * yaw
            pitch = (1 - join) * -1.2 * math.sin(0.24 * t + 0.4) + join * pitch
            roll = (1 - join) * 1.4 * math.sin(0.19 * t + 0.8) + join * roll
            turn_in = _ease(t - 14.0)
            yaw = (1 - turn_in) * yaw - 8.0 * turn_in
            pitch *= 1 - turn_in
            roll *= 1 - turn_in
            controls["brow_raise"] = 0.48 * _trapezoid(t, 10.6, 12.3, 0.35)
            controls["gaze_x"] = (1 - turn_in) * 0.15 * math.sin(0.4 * (t - 10.0)) - turn_in * 0.032 * yaw
            controls["gaze_y"] = -0.10 * _trapezoid(t, 10.6, 12.0, 0.3)
        elif t < 30.0:
            # 15-30s Articulation showcase across yaw limits (-11.5 to +11.5 deg)
            turn, epoch, label = 1, 1, "articulation_showcase"
            if t < 18.5:
                # "Bob packed my blue mug": sweep -8 -> +8 deg
                u = (t - 15.0) / 3.5
                yaw = -8.0 + 16.0 * u
                pitch = 1.5 * math.sin(math.pi * u)
                roll = 2.0 * math.sin(2.0 * math.pi * u)
                label = "bob_packed_my_blue_mug"
            elif t < 21.8:
                # "Five very fine violets": hold near +11 deg yaw limit
                u = (t - 18.5) / 3.3
                yaw = 8.0 + 3.5 * math.sin(math.pi * u)
                pitch = math.sin(math.pi * u)
                roll = -2.2 * math.sin(math.pi * u)
                label = "five_very_fine_violets"
            elif t < 24.5:
                # "We owe you two": sweep +8 -> -11.5 deg yaw limit
                u = (t - 21.8) / 2.7
                yaw = 8.0 - 19.5 * (0.5 - 0.5 * math.cos(math.pi * u))
                pitch = 1.2 * math.sin(math.pi * u)
                roll = -1.5 * math.sin(math.pi * u)
                label = "we_owe_you_two"
            elif t < 26.8:
                # Short laugh: return toward center with lively slight pitch bob
                u = (t - 24.5) / 2.3
                yaw = -11.5 * (1.0 - u) + 2.5 * math.sin(math.pi * u)
                pitch = -2.5 * math.sin(2.0 * math.pi * u)
                roll = 2.6 * math.sin(math.pi * u) - 1.8 * _ease(u)
                label = "short_laugh"
            else:
                # 26.8-30.0s Rapid speech
                u = (t - 26.8) / 3.2
                yaw = 5.5 * math.sin(1.5 * math.pi * u)
                pitch = 1.8 * math.sin(2.0 * math.pi * u)
                roll = -1.8 * math.cos(math.pi * u)
                label = "rapid_speech"
            # Subtle eye counter-tracking to hold camera contact during yaw turns
            controls["gaze_x"] = float(np.clip(-0.032 * yaw, -0.45, 0.45))
            controls["gaze_y"] = float(np.clip(-0.03 * pitch, -0.25, 0.25))
            controls["brow_raise"] = 0.28 * _smooth_bump(t, 15.8, 17.6) + 0.25 * _smooth_bump(t, 22.3, 23.6)
        elif frame_id < INTERRUPTION_FRAME_ID:
            # 30.0 - 30.5s: Pre-interrupt speech frame (epoch 1)
            turn, epoch, label = 1, 1, "pre_interrupt_speech"
            u = _ease((t - 30.0) / 0.5)
            yaw = -5.5 + 11.0 * u
            pitch = u
            roll = 1.8 - 0.6 * u
            controls["gaze_x"] = -0.032 * yaw
        elif t < 35.0:
            # 30.5 - 35.0s: ABRUPT INTERRUPTION (epoch 2!)
            # Oral speech cancels immediately; posture & gaze smoothly orient back to caller from current pose.
            turn, epoch, label = 2, 2, "interruption_cutoff" if t < 31.2 else "interruption_listening"
            dt_int = t - (INTERRUPTION_FRAME_ID / float(VIDEO_FPS))
            # Start the return with zero target velocity at the interruption.
            decay = (1 + dt_int / 0.24) * math.exp(-dt_int / 0.24)
            yaw = 5.5 * decay - 1.5 * _smooth_bump(t, 32.0, 34.8)
            pitch = 1.0 * decay - 2.4 * _smooth_bump(t, 33.1, 34.4)
            roll = 1.2 * decay - 0.9 * _smooth_bump(t, 32.2, 34.6)
            controls["gaze_x"] = -0.18 * decay
            controls["brow_raise"] = 0.26 * _trapezoid(t, 30.55, 32.4, 0.25)
            # Crisp oral settle to closed neutral over 120ms (no ghost syllables!)
            settle = float(np.clip(dt_int / 0.12, 0.0, 1.0))
            controls["seal"] = 0.35 + 0.55 * (1.0 - math.exp(-dt_int / 0.08)) * (1.0 - 0.55 * settle)
            controls["jaw"] = 0.82 * max(0.0, 1.0 - dt_int / 0.10)
            controls["round"] = 0.35 * max(0.0, 1.0 - dt_int / 0.10)
        else:
            # 35-45s: Recovery & calm attentive presence (no drift, no periodic loop)
            turn, epoch, label = 2, 2, "recovery_presence"
            dt_rec = t - 35.0
            yaw = -2.2 * math.sin(0.27 * dt_rec) * (1.0 - 0.4 * (dt_rec / 10.0))
            pitch = 1.4 * _smooth_bump(t, 39.8, 41.0) - 0.7 * math.sin(0.21 * dt_rec)
            roll = -1.1 * math.sin(0.17 * dt_rec + 0.5) * _ease(dt_rec / 0.6)
            controls["gaze_x"] = 0.34 * _trapezoid(t, 37.3, 38.6, 0.22)
            controls["gaze_y"] = -0.12 * _trapezoid(t, 37.3, 38.6, 0.22)
            controls["cheek"] = 0.18 * _trapezoid(t, 40.0, 42.2, 0.5)
            controls["seal"] = 0.25  # calm neutral closure

        # Apply active speech beats ONLY during epoch 1 (strictly gated off after interruption frame 915!)
        if frame_id < INTERRUPTION_FRAME_ID:
            for beat in beats:
                w = _trapezoid(t, beat.t_start, beat.t_end, ramp=0.055)
                if w > 0.0:
                    for cname, cval in beat.controls.items():
                        controls[cname] = max(controls[cname], float(cval) * w) if cval >= 0 else min(controls[cname], float(cval) * w)

        raw_state = ControlState(
            yaw_deg=float(yaw),
            pitch_deg=float(pitch),
            roll_deg=float(roll),
            controls=controls,
            breath_phase_rad=float(breath_phase),
            breath_amplitude=float(breath_amp),
            character_revision=character_revision,
            basis_revision=basis_revision,
            epoch=epoch,
            turn=turn,
            frame_id=frame_id,
            label=label,
        )
        states.append(gov.step(raw_state))

    return states


def generate_synthetic_audio_cue_wav(states: Sequence[ControlState], out_wav: Path) -> dict[str, Any]:
    """Generate a deterministic 48 kHz mono 16-bit synthetic cue audio track (NOT a human voice).

    Sample count matches `len(states) * 1600` identically.
    - Silent during listening/recovery and during bilabial seals (`seal >= 0.75`).
    - Modulated harmonic cue tone during speech beats so voiced sync & cutoff are testable.
    - Crisp 20 ms 1,200 Hz marker tone at exact interruption boundary (frame 915).
    """
    total_samples = len(states) * SAMPLES_PER_FRAME
    pcm = np.zeros(total_samples, dtype=np.float32)

    for st in states:
        s0, s1 = frame_sample_interval(st.frame_id)
        t_arr = (np.arange(s0, s1, dtype=np.float32) / float(SAMPLE_RATE_HZ))
        jaw = float(st.controls.get("jaw", 0.0))
        rnd = float(st.controls.get("round", 0.0))
        labio = float(st.controls.get("labiodental", 0.0))
        seal = float(st.controls.get("seal", 0.0))

        # Voiced synthetic cue strictly during epoch 1 speech frames when lips are not sealed
        if st.epoch == 1 and st.frame_id >= int(12.1 * VIDEO_FPS) and seal < 0.70:
            env = float(np.clip(0.85 * jaw + 0.45 * rnd + 0.35 * labio, 0.0, 1.0))
            if env > 0.05:
                f0 = 165.0 + 28.0 * math.sin(0.9 * st.frame_id / float(VIDEO_FPS))
                # Soft formant-like blend; darker tone for rounded /u/, brighter hiss for /f v/
                sig = (
                    0.55 * np.sin(2.0 * np.pi * f0 * t_arr)
                    + (0.30 - 0.15 * rnd) * np.sin(2.0 * np.pi * (2.0 * f0) * t_arr)
                    + (0.15 * (1.0 - 0.6 * rnd)) * np.sin(2.0 * np.pi * (3.0 * f0) * t_arr)
                )
                if labio > 0.35:
                    # Deterministic high-frequency fricative cue (no RNG drift)
                    sig = sig * 0.4 + 0.35 * labio * np.sin(2.0 * np.pi * 2850.0 * t_arr)
                pcm[s0:s1] = 0.24 * env * sig

        # Exact interruption epoch transition cue (short 20ms marker at frame 915 start)
        if st.frame_id == INTERRUPTION_FRAME_ID:
            marker_n = min(SAMPLES_PER_FRAME, int(0.020 * SAMPLE_RATE_HZ))
            tm = np.arange(marker_n, dtype=np.float32) / float(SAMPLE_RATE_HZ)
            win = np.hanning(marker_n).astype(np.float32)
            pcm[s0 : s0 + marker_n] = 0.40 * win * np.sin(2.0 * np.pi * 1200.0 * tm)

    # Gentle anti-click 4ms smoothing across frame boundaries
    kernel = np.ones(15, dtype=np.float32) / 15.0
    pcm = np.convolve(pcm, kernel, mode="same")
    pcm_i16 = np.clip(np.round(pcm * 32767.0), -32768, 32767).astype(np.int16)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE_HZ)
        wf.writeframes(pcm_i16.tobytes())

    return {
        "wav_path": str(out_wav),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "total_samples": total_samples,
        "duration_s": total_samples / float(SAMPLE_RATE_HZ),
        "audio_kind": "synthetic_audio_cue_track_not_human_voice",
    }


def _query_nvidia_smi_used_mib() -> float | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


def _pick_h264_encoder(prefer_nvenc: bool = True) -> tuple[str, list[str]]:
    if prefer_nvenc and shutil.which("ffmpeg"):
        try:
            enc_list = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True, timeout=5)
            if "h264_nvenc" in enc_list:
                # Quick 1-frame sanity probe since NVENC requires working CUDA/NVENC runtime
                probe = subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "color=c=black:s=256x256:d=0.05:r=30",
                        "-c:v",
                        "h264_nvenc",
                        "-bf",
                        "0",
                        "-f",
                        "null",
                        "-",
                    ],
                    capture_output=True,
                    timeout=8,
                )
                if probe.returncode == 0:
                    return (
                        "h264_nvenc",
                        [
                            "-c:v",
                            "h264_nvenc",
                            "-preset",
                            "p4",
                            "-tune",
                            "ll",
                            "-bf",
                            "0",
                            "-g",
                            str(VIDEO_FPS),
                            "-rc",
                            "vbr",
                            "-b:v",
                            "5000k",
                            "-maxrate",
                            "6500k",
                            "-bufsize",
                            "2500k",
                        ],
                    )
        except Exception:
            pass
    return (
        "libx264",
        [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-tune",
            "zerolatency",
            "-bf",
            "0",
            "-g",
            str(VIDEO_FPS),
            "-crf",
            "19",
        ],
    )


def render_pose_expression_grid(
    renderer: LivePortraitRenderer | AnalyticFixtureRenderer,
    compositor: WholeShotCompositor,
    calibration: CalibrationPack,
    out_dir: Path,
) -> dict[str, Any]:
    """Render the 5x5 yaw x expression grid (plus /f/ & pitch/roll bounds diagnostic sheet)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h = 320, 180
    crop_cell = 224

    full_rows: list[np.ndarray] = []
    crop_rows: list[np.ndarray] = []
    cell_metrics: list[dict[str, Any]] = []

    for exp_name, ctrl in GRID_EXPRESSIONS:
        row_full = []
        row_crop = []
        for yaw in GRID_YAWS_DEG:
            compositor.reset_dynamics()
            st = ControlState(
                yaw_deg=yaw,
                pitch_deg=0.0,
                roll_deg=0.0,
                controls=ctrl,
                breath_phase_rad=0.0,
                character_revision=calibration.character_revision,
                basis_revision=calibration.basis_revision,
                label=f"{exp_name} yaw={yaw:+.0f}",
            )
            reg = renderer.render_state(st, calibration, use_stitching=True)
            shot_720p, diag = compositor.compose(reg.rgb_512, st, stamp_disclosure=False)
            cell_metrics.append(
                {
                    "expression": exp_name,
                    "yaw_deg": yaw,
                    "render_ms": round(reg.render_ns / 1e6, 3),
                    "compose_ms": round(diag.compose_ns / 1e6, 3),
                    "seam_l1_linear": round(diag.boundary_seam_l1_linear, 5),
                    "bg_restore_l1_u8": round(diag.background_restoration_l1_u8, 5),
                }
            )
            tile_full = cv2.resize(shot_720p, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
            tile_crop = cv2.resize(reg.rgb_512, (crop_cell, crop_cell), interpolation=cv2.INTER_AREA)
            tag = f"{exp_name} | yaw {yaw:+.0f}d"
            cv2.putText(tile_full, tag, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(tile_full, tag, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (16, 16, 16), 1, cv2.LINE_AA)
            cv2.putText(tile_crop, tag, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(tile_crop, tag, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (16, 16, 16), 1, cv2.LINE_AA)
            row_full.append(tile_full)
            row_crop.append(tile_crop)
        full_rows.append(np.hstack(row_full))
        crop_rows.append(np.hstack(row_crop))

    hdr_full = np.full((38, cell_w * len(GRID_YAWS_DEG), 3), 24, dtype=np.uint8)
    hdr_txt = (
        f"5x5 Yaw x Expression Grid (1280x720 composed, 512x512 dynamic region) | "
        f"evidence={renderer.evidence_class} | basis={calibration.basis_revision}"
    )
    cv2.putText(hdr_full, hdr_txt, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (242, 244, 248), 1, cv2.LINE_AA)
    grid_full = np.vstack([hdr_full, *full_rows])

    hdr_crop = np.full((34, crop_cell * len(GRID_YAWS_DEG), 3), 24, dtype=np.uint8)
    cv2.putText(
        hdr_crop,
        f"5x5 Moving Region (512x512 crops) | evidence={renderer.evidence_class}",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (242, 244, 248),
        1,
        cv2.LINE_AA,
    )
    grid_crop = np.vstack([hdr_crop, *crop_rows])

    # Extra row: /f/ labiodental across all 5 yaws + 4 pitch/roll corners
    extra_tiles_f = []
    for yaw in GRID_YAWS_DEG:
        compositor.reset_dynamics()
        st = ControlState(
            yaw_deg=yaw,
            controls={"labiodental": 0.95},
            character_revision=calibration.character_revision,
            basis_revision=calibration.basis_revision,
        )
        reg = renderer.render_state(st, calibration, use_stitching=True)
        tile = cv2.resize(reg.rgb_512, (crop_cell, crop_cell), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"labiodental /f/ | yaw {yaw:+.0f}d", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(tile, f"labiodental /f/ | yaw {yaw:+.0f}d", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (18, 18, 18), 1, cv2.LINE_AA)
        extra_tiles_f.append(tile)

    pb = calibration.pose_bounds()
    corner_specs = [
        ("pitch+", 0.0, pb.pitch_max, 0.0),
        ("pitch-", 0.0, pb.pitch_min, 0.0),
        ("roll+", 0.0, 0.0, pb.roll_max),
        ("roll-", 0.0, 0.0, pb.roll_min),
        ("corner", pb.yaw_max, pb.pitch_min, pb.roll_max),
    ]
    extra_tiles_bounds = []
    for lbl, yw, pt, rl in corner_specs:
        compositor.reset_dynamics()
        st = ControlState(
            yaw_deg=yw,
            pitch_deg=pt,
            roll_deg=rl,
            controls={"jaw": 0.35},
            character_revision=calibration.character_revision,
            basis_revision=calibration.basis_revision,
        )
        reg = renderer.render_state(st, calibration, use_stitching=True)
        shot, _ = compositor.compose(reg.rgb_512, st, stamp_disclosure=False, face_gpu_512=reg.rgb_512_gpu)
        # Center-crop 720x720 from 1280x720 so aspect ratio is preserved in square diagnostic tiles.
        sq_x0 = (OUTPUT_WIDTH - OUTPUT_HEIGHT) // 2
        shot_sq = shot[:, sq_x0 : sq_x0 + OUTPUT_HEIGHT]
        tile = cv2.resize(shot_sq, (crop_cell, crop_cell), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"{lbl} ({yw:+.0f},{pt:+.0f},{rl:+.0f})", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(tile, f"{lbl} ({yw:+.0f},{pt:+.0f},{rl:+.0f})", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (18, 18, 18), 1, cv2.LINE_AA)
        extra_tiles_bounds.append(tile)

    extra_hdr = np.full((34, crop_cell * 5, 3), 24, dtype=np.uint8)
    cv2.putText(
        extra_hdr,
        f"Labiodental /f/ & Pose-Bound Extremes | evidence={renderer.evidence_class}",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (242, 244, 248),
        1,
        cv2.LINE_AA,
    )
    extra_sheet = np.vstack([extra_hdr, np.hstack(extra_tiles_f), np.hstack(extra_tiles_bounds)])

    p_full = out_dir / "grid_5x5_full720p.png"
    p_crop = out_dir / "grid_5x5_crops.png"
    p_extra = out_dir / "grid_bounds_and_f.png"
    cv2.imwrite(str(p_full), cv2.cvtColor(grid_full, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(p_crop), cv2.cvtColor(grid_crop, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(p_extra), cv2.cvtColor(extra_sheet, cv2.COLOR_RGB2BGR))

    return {
        "grid_5x5_full720p": str(p_full),
        "grid_5x5_crops": str(p_crop),
        "grid_bounds_and_f": str(p_extra),
        "num_cells": len(cell_metrics),
        "cells": cell_metrics,
    }


def _decode_video_frames(mp4_path: Path, frame_indices: Sequence[int]) -> dict[int, np.ndarray]:
    """Decode specific 0-based frame indices from an H.264 MP4 file as RGB uint8."""
    want = set(int(i) for i in frame_indices)
    out: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open encoded video for verification: {mp4_path}")
    idx = 0
    max_idx = max(want) if want else -1
    try:
        while idx <= max_idx:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx in want:
                out[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()
    return out


def _percentiles_ms(values_ns: Sequence[int]) -> dict[str, float]:
    if not values_ns:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}
    arr = np.asarray(values_ns, dtype=np.float64) / 1e6
    return {
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
    }


def run_ceiling_experiment(
    *,
    manifest_path: Path,
    repo_root: Path,
    out_dir: Path,
    allow_synthetic_fixture: bool = False,
    preview_candidate: bool = False,
    analytic_only: bool = False,
    device: str = "cuda",
    total_frames: int = CEILING_TOTAL_FRAMES,
    prefer_nvenc: bool = True,
    compile_models: bool = True,
    skip_video_encode: bool = False,
    run_oral_ablation: bool = True,
) -> dict[str, Any]:
    """Execute the full V3 R1 visual ceiling experiment and emit traces, videos, and diagnostics."""
    manifest = load_manifest(manifest_path)
    pf = run_preflight(manifest, repo_root, verify_weight_hashes=True)
    if analytic_only and not allow_synthetic_fixture:
        raise RuntimeError("V3 R1 preflight failed: --analytic-only requires --allow-synthetic-fixture")
    if preview_candidate and (allow_synthetic_fixture or analytic_only or not pf.candidate_ready):
        raise RuntimeError("Expected a complete fictional candidate with verified weights. " + pf.format_failure())
    if not pf.ok_for_qualifying_run and not allow_synthetic_fixture and not preview_candidate:
        raise RuntimeError(pf.format_failure())

    out_dir.mkdir(parents=True, exist_ok=True)
    pose_bounds = pose_bounds_from_manifest(manifest)
    kin_limits = kinematic_limits_from_manifest(manifest)

    use_real_weights = bool(pf.weights_verified and not analytic_only)
    if preview_candidate:
        src_pack = load_character_pack(manifest, repo_root, preview=True)
        run_oral_ablation = False
    elif pf.portrait_vetted and not analytic_only:
        src_pack = load_vetted_character_pack(manifest, repo_root)
    else:
        ev = EVIDENCE_FIXTURE_REAL_WEIGHTS if use_real_weights else EVIDENCE_FIXTURE_ANALYTIC
        src_pack = build_synthetic_fixture_pack(evidence_class=ev)

    gpu_used_before = _query_nvidia_smi_used_mib()
    if use_real_weights:
        use_dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        if use_dev.startswith("cuda"):
            os.environ.setdefault(
                "TORCHINDUCTOR_CACHE_DIR",
                str((repo_root / "v3/.local/r1/inductor_cache").resolve()),
            )
            torch.cuda.reset_peak_memory_stats()
        bundle = load_liveportrait_human_bundle(manifest, repo_root, device=use_dev)
        renderer: LivePortraitRenderer | AnalyticFixtureRenderer = LivePortraitRenderer(
            bundle,
            pose_bounds=pose_bounds,
            use_fp16=(use_dev.startswith("cuda")),
            compile_models=(compile_models and use_dev.startswith("cuda")),
            evidence_class=src_pack.evidence_class,
        )
        observer = DenseFlowRegionObserver(src_pack.roi_anchors)
        max_latent_norm = 0.085
    else:
        renderer = AnalyticFixtureRenderer(pose_bounds=pose_bounds)
        observer = AnalyticFixtureObserver(renderer)
        max_latent_norm = 1.5

    # 1. Fixed source feature caching (executed ONCE) + Calibration bench
    cache = renderer.prepare_source(src_pack.source_crop_512, src_pack.character_revision)
    t_cal0 = time.perf_counter()
    calibration = calibrate_portrait(
        renderer,
        src_pack,
        observer=observer,
        pose_bounds=pose_bounds,
        probe_eps=0.025,
        lambda_leak=8.0,
        lambda_reg=1e-2,
        max_latent_norm=max_latent_norm,
        directed_basis=manifest.get("directed_basis") if use_real_weights and (preview_candidate or pf.portrait_vetted) else None,
    )
    cal_elapsed_s = time.perf_counter() - t_cal0
    cal_path = out_dir / "calibration.json"
    calibration.save(cal_path)

    # 2. Whole-shot linear-light compositor (GPU-accelerated when LivePortrait runs on CUDA)
    disclosure_label = str(manifest["disclosure"]["label"])
    comp_device = use_dev if use_real_weights else "cpu"
    compositor = WholeShotCompositor(
        src_pack,
        fps=VIDEO_FPS,
        oral_atlas=None,
        enable_oral_interior=False,
        disclosure_label=disclosure_label,
        device=comp_device,
    )

    # 3. Render 5x5 yaw x expression grid + /f/ & pose extremes
    grid_report = render_pose_expression_grid(renderer, compositor, calibration, out_dir)

    # 4. Optional oral-interior ablation comparison (off vs on at open /a/ and seal /m/)
    ablation_report: dict[str, Any] = {"ran": False}
    if run_oral_ablation:
        atlas = OralInteriorAtlas.synthetic_fixture_atlas()
        comp_on = WholeShotCompositor(
            src_pack,
            fps=VIDEO_FPS,
            oral_atlas=atlas,
            enable_oral_interior=True,
            disclosure_label=disclosure_label,
        )
        ab_rows = []
        ab_stats: dict[str, Any] = {}
        for tag, ctrl in (("open_a", {"jaw": 0.9}), ("seal_m", {"seal": 1.0})):
            st = ControlState(
                yaw_deg=0.0,
                controls=ctrl,
                character_revision=calibration.character_revision,
                basis_revision=calibration.basis_revision,
            )
            reg = renderer.render_state(st, calibration, use_stitching=True)
            compositor.reset_dynamics()
            comp_on.reset_dynamics()
            f_off, d_off = compositor.compose(reg.rgb_512, st, stamp_disclosure=False)
            f_on, d_on = comp_on.compose(reg.rgb_512, st, stamp_disclosure=False)
            c_off = extract_diagnostic_crops(f_off, src_pack.crop_transform, src_pack.roi_anchors)["mouth"]
            c_on = extract_diagnostic_crops(f_on, src_pack.crop_transform, src_pack.roi_anchors)["mouth"]
            ab_stats[tag] = {
                "oral_off_alpha": d_off.oral_interior_max_alpha,
                "oral_on_alpha": round(d_on.oral_interior_max_alpha, 4),
                "mouth_diff_mae_u8": round(float(np.mean(np.abs(c_off.astype(np.float32) - c_on.astype(np.float32)))), 4),
            }
            z_off = cv2.resize(c_off, (360, 240), interpolation=cv2.INTER_NEAREST)
            z_on = cv2.resize(c_on, (360, 240), interpolation=cv2.INTER_NEAREST)
            cv2.putText(z_off, f"{tag} | oral_atlas=OFF", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(
                z_on,
                f"{tag} | oral_atlas=ON (a={d_on.oral_interior_max_alpha:.2f})",
                (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                2,
            )
            ab_rows.append(np.hstack([z_off, z_on]))
        ab_img = np.vstack(ab_rows)
        ab_path = out_dir / "ablation_oral_interior.png"
        cv2.imwrite(str(ab_path), cv2.cvtColor(ab_img, cv2.COLOR_RGB2BGR))
        ablation_report = {"ran": True, "path": str(ab_path), "stats": ab_stats}

    # 5. Build continuous 45s (1350-frame) directed timeline
    timeline = build_45s_performance_timeline(
        character_revision=calibration.character_revision,
        basis_revision=calibration.basis_revision,
        pose_bounds=pose_bounds,
        kinematic_limits=kin_limits,
        control_bounds=calibration.bounds_map(),
        total_frames=total_frames,
    )

    # Generate matched 48 kHz synthetic audio cue track
    wav_path = out_dir / "ceiling_45s_synthetic_cue.wav"
    audio_info = generate_synthetic_audio_cue_wav(timeline, wav_path)

    # Diagnostic raw frames to retain in memory for side-by-side raw vs H.264 comparison
    # Only label frames that reached the requested control after rate limiting.
    candidate_keyframes = {"listening_neutral": min(60, total_frames - 1)}
    for label, control, start, end in (
        ("blink", "blink_l", 2.2, 2.6),
        ("seal_m", "seal", 16.32, 16.54),
        ("open_a_yaw", "jaw", 15.22, 15.52),
        ("round_u", "round", 17.04, 17.50),
    ):
        window = [st for st in timeline if start <= st.frame_id / VIDEO_FPS < end]
        if window:
            peak = max(window, key=lambda st: st.controls[control])
            if peak.controls[control] > 0:
                candidate_keyframes[label] = peak.frame_id
    if total_frames > INTERRUPTION_FRAME_ID + 3:
        candidate_keyframes["interrupt_cutoff"] = INTERRUPTION_FRAME_ID + 3
    raw_keyframes: dict[int, np.ndarray] = {}
    keyframe_by_idx: dict[int, str] = {}
    for kname, fidx in candidate_keyframes.items():
        if fidx not in keyframe_by_idx:
            keyframe_by_idx[fidx] = kname

    # Setup streaming H.264 ffmpeg writer
    silent_mp4 = out_dir / "ceiling_45s_silent.mp4"
    voiced_mp4 = out_dir / "ceiling_45s_voiced_cue.mp4"
    encoder_name = "skipped"
    ffmpeg_proc: subprocess.Popen[bytes] | None = None
    if not skip_video_encode and shutil.which("ffmpeg") is not None:
        encoder_name, enc_args = _pick_h264_encoder(prefer_nvenc=prefer_nvenc and use_real_weights)
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}",
            "-r",
            str(VIDEO_FPS),
            "-i",
            "-",
            *enc_args,
            "-pix_fmt",
            "yuv420p",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-movflags",
            "+faststart",
            str(silent_mp4),
        ]
        ffmpeg_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # Warmup 5 frames on GPU so cuDNN autotuner settles before steady-state streaming
    compositor.reset_dynamics()
    for _ in range(5):
        reg_w = renderer.render_state(timeline[0], calibration, use_stitching=True, return_cpu_rgb=not compositor.use_cuda)
        compositor.compose(reg_w.rgb_512, timeline[0], stamp_disclosure=True, face_gpu_512=reg_w.rgb_512_gpu)

    # Reset compositor and stream all frames, logging V3 JSONL trace events
    compositor.reset_dynamics()
    run_id = f"r1-ceiling-{int(time.time())}"
    session_id = "r1-single-avatar-ceiling"
    trace_path = out_dir / "trace.jsonl"

    render_ns_list: list[int] = []
    compose_ns_list: list[int] = []
    pipe_ns_list: list[int] = []
    frame_times: list[int] = []
    seam_list: list[float] = []
    bg_restore_list: list[float] = []
    pose_violations = 0
    prev_frame_u8: np.ndarray | None = None
    temporal_diffs: list[float] = []
    seq = 0

    t_stream0 = time.perf_counter()
    with trace_path.open("w", encoding="utf-8") as tf:
        for st in timeline:
            s_start, s_end = frame_sample_interval(st.frame_id)
            if not pose_bounds.contains(st.yaw_deg, st.pitch_deg, st.roll_deg):
                pose_violations += 1

            t_f0 = time.perf_counter_ns()
            reg = renderer.render_state(st, calibration, use_stitching=True, return_cpu_rgb=not compositor.use_cuda)
            frame_720p, diag = compositor.compose(
                reg.rgb_512,
                st,
                stamp_disclosure=True,
                evidence_class=renderer.evidence_class,
                face_gpu_512=reg.rgb_512_gpu,
            )
            if ffmpeg_proc is not None and ffmpeg_proc.stdin is not None:
                ffmpeg_proc.stdin.write(frame_720p.tobytes())
            total_ns = time.perf_counter_ns() - t_f0

            render_ns_list.append(reg.render_ns)
            compose_ns_list.append(diag.compose_ns)
            pipe_ns_list.append(total_ns)
            seam_list.append(diag.boundary_seam_l1_linear)
            bg_restore_list.append(diag.background_restoration_l1_u8)

            if prev_frame_u8 is not None:
                temporal_diffs.append(
                    float(np.mean(np.abs(frame_720p.astype(np.float32) - prev_frame_u8.astype(np.float32))))
                )
            prev_frame_u8 = frame_720p

            if st.frame_id in keyframe_by_idx:
                raw_keyframes[st.frame_id] = frame_720p.copy()

            if st.frame_id == INTERRUPTION_FRAME_ID:
                ev_int = TraceEvent(
                    run=run_id,
                    session=session_id,
                    turn=st.turn,
                    epoch=st.epoch,
                    seq=seq,
                    event="interruption_cancel",
                    clock_id="master_48khz_monotonic",
                    monotonic_ns=time.monotonic_ns(),
                    capture_sample=s_start,
                    source_sample_start=s_start,
                    source_sample_end=s_end,
                    rate_hz=SAMPLE_RATE_HZ,
                    media_pts=s_start,
                    frame_id=st.frame_id,
                    queue_age_ns=0,
                    service_ns=0,
                    uncertainty_ns=0,
                    outcome="epoch_incremented_speech_cancelled",
                    synthetic_or_measured="measured" if use_real_weights else "synthetic",
                    evidence_class=renderer.evidence_class,
                    character_revision=calibration.character_revision,
                    basis_revision=calibration.basis_revision,
                    details={"prev_epoch": 1, "new_epoch": st.epoch},
                )
                tf.write(ev_int.to_json_line() + "\n")
                seq += 1

            ev = TraceEvent(
                run=run_id,
                session=session_id,
                turn=st.turn,
                epoch=st.epoch,
                seq=seq,
                event="frame_composed",
                clock_id="master_48khz_monotonic",
                monotonic_ns=time.monotonic_ns(),
                capture_sample=s_start,
                source_sample_start=s_start,
                source_sample_end=s_end,
                rate_hz=SAMPLE_RATE_HZ,
                media_pts=s_start,
                frame_id=st.frame_id,
                queue_age_ns=0,
                service_ns=total_ns,
                uncertainty_ns=0,
                outcome="ok",
                synthetic_or_measured="measured" if use_real_weights else "synthetic",
                evidence_class=renderer.evidence_class,
                character_revision=calibration.character_revision,
                basis_revision=calibration.basis_revision,
                details={
                    "label": st.label,
                    "render_ns": reg.render_ns,
                    "compose_ns": diag.compose_ns,
                    "surface_idx": reg.surface_idx,
                    "yaw_deg": round(st.yaw_deg, 3),
                    "pitch_deg": round(st.pitch_deg, 3),
                    "roll_deg": round(st.roll_deg, 3),
                    "seam_l1_linear": round(diag.boundary_seam_l1_linear, 5),
                },
            )
            frame_times.append(ev.monotonic_ns)
            tf.write(ev.to_json_line() + "\n")
            seq += 1

    stream_elapsed_s = time.perf_counter() - t_stream0
    if ffmpeg_proc is not None:
        assert ffmpeg_proc.stdin is not None
        ffmpeg_proc.stdin.close()
        rc = ffmpeg_proc.wait(timeout=60)
        if rc != 0:
            raise RuntimeError(f"ffmpeg H.264 encode failed with exit code {rc}")

    # Mux voiced cue MP4 (copy video bitstream so video quality is bit-identical to silent MP4!)
    if not skip_video_encode and silent_mp4.is_file() and shutil.which("ffmpeg") is not None:
        mux_cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(silent_mp4),
            "-i",
            str(wav_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            str(voiced_mp4),
        ]
        subprocess.run(mux_cmd, check=True, timeout=60)

    # 6. Raw vs H.264 compressed comparison on actual decoded frames
    compression_report: dict[str, Any] = {"encoder": encoder_name, "keyframes": {}}
    if not skip_video_encode and silent_mp4.is_file() and raw_keyframes:
        decoded = _decode_video_frames(silent_mp4, sorted(raw_keyframes.keys()))
        for fidx, raw_f in sorted(raw_keyframes.items()):
            tag = keyframe_by_idx[fidx]
            raw_p = out_dir / f"raw_keyframe_{fidx:04d}_{tag}.png"
            cv2.imwrite(str(raw_p), cv2.cvtColor(raw_f, cv2.COLOR_RGB2BGR))
            if fidx in decoded:
                panel, metrics = build_raw_vs_compressed_panel(
                    raw_f,
                    decoded[fidx],
                    src_pack.crop_transform,
                    src_pack.roi_anchors,
                    title=f"Frame {fidx} ({tag}) | {encoder_name} | {renderer.evidence_class}",
                )
                cmp_p = out_dir / f"compare_raw_vs_h264_{fidx:04d}_{tag}.png"
                cv2.imwrite(str(cmp_p), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
                compression_report["keyframes"][tag] = {
                    "frame_id": fidx,
                    "raw_png": str(raw_p),
                    "comparison_panel_png": str(cmp_p),
                    "metrics": metrics,
                }

    # Verify interruption continuity (frame 914 -> 915 head pose jump must stay inside kinematic velocity cap)
    int_continuity: dict[str, Any] = {"tested": False}
    if total_frames > INTERRUPTION_FRAME_ID:
        s_pre = timeline[INTERRUPTION_FRAME_ID - 1]
        s_post = timeline[INTERRUPTION_FRAME_ID]
        s_after = timeline[min(total_frames - 1, INTERRUPTION_FRAME_ID + 6)]
        int_continuity = {
            "tested": True,
            "interruption_frame_id": INTERRUPTION_FRAME_ID,
            "interruption_sample": INTERRUPTION_FRAME_ID * SAMPLES_PER_FRAME,
            "epoch_before": s_pre.epoch,
            "epoch_at_interrupt": s_post.epoch,
            "yaw_step_deg": round(abs(s_post.yaw_deg - s_pre.yaw_deg), 4),
            "pitch_step_deg": round(abs(s_post.pitch_deg - s_pre.pitch_deg), 4),
            "jaw_before": round(s_pre.controls["jaw"], 4),
            "jaw_200ms_after": round(s_after.controls["jaw"], 4),
            "seal_200ms_after": round(s_after.controls["seal"], 4),
        }

    # Offline producer gaps include diagnostics. Neither boundary measures playout.
    period_ns = 1_000_000_000 / float(VIDEO_FPS)
    frame_gaps = [b - a for a, b in zip(frame_times, frame_times[1:])]
    gpu_used_after = _query_nvidia_smi_used_mib()

    report: dict[str, Any] = {
        "schema_version": 1,
        "role": "r1",
        "run_id": run_id,
        "evidence_class": renderer.evidence_class,
        "synthetic_or_measured": "measured_unapproved_candidate" if preview_candidate else "measured_gpu_pipeline_on_synthetic_fixture"
        if renderer.evidence_class == EVIDENCE_FIXTURE_REAL_WEIGHTS
        else ("measured_vetted_character" if renderer.evidence_class == EVIDENCE_VETTED_REAL else "synthetic_fixture_cpu"),
        "qualifying_visual_pass": False,  # Always requires human visual inspection + vetted portrait!
        "preflight": {
            "ok_for_qualifying_run": pf.ok_for_qualifying_run,
            "weights_verified": pf.weights_verified,
            "portrait_vetted": pf.portrait_vetted,
            "portrait_issues": pf.portrait_issues,
            "weight_issues": pf.weight_issues,
        },
        "revisions": {
            "character_id": src_pack.character_id,
            "character_revision": calibration.character_revision,
            "basis_revision": calibration.basis_revision,
            "liveportrait_weights_revision": manifest["portrait_model"]["weights_source"]["revision"],
            "liveportrait_code_commit": manifest["portrait_model"]["code_reference"]["commit"],
        },
        "shot_resolutions": {
            "output_resolution": [OUTPUT_WIDTH, OUTPUT_HEIGHT],
            "moving_region_resolution": [MOVING_REGION_SIZE, MOVING_REGION_SIZE],
            "face_height_px": src_pack.face_height_px,
            "fps": VIDEO_FPS,
            "total_frames": total_frames,
            "duration_s": round(total_frames / float(VIDEO_FPS), 3),
            "master_audio_sample_rate_hz": SAMPLE_RATE_HZ,
            "samples_per_frame": SAMPLES_PER_FRAME,
            "total_audio_samples": total_frames * SAMPLES_PER_FRAME,
        },
        "source_feature_cache": {
            "extract_feature_calls": cache.extract_feature_calls,
            "extract_ms": round(cache.extract_ns / 1e6, 3),
        },
        "calibration": {
            "path": str(cal_path),
            "elapsed_s": round(cal_elapsed_s, 3),
            "observer_kind": calibration.observer_kind,
            "leakage_summary": calibration.leakage_summary,
            "all_yaws_distinct": calibration.phoneme_pose_checks.get("all_yaws_distinct"),
        },
        "timing_ms": {
            "render_512": _percentiles_ms(render_ns_list),
            "compose_720p": _percentiles_ms(compose_ns_list),
            "render_plus_compose_plus_pipe": _percentiles_ms(pipe_ns_list),
            "stream_wall_s": round(stream_elapsed_s, 3),
            "effective_fps": round(total_frames / max(1e-6, stream_elapsed_s), 2),
            "producer_gap": _percentiles_ms(frame_gaps) if frame_gaps else None,
            "producer_gap_count": len(frame_gaps),
            "producer_gaps_over_period": sum(gap > period_ns for gap in frame_gaps),
            "service_over_period": sum(ns > period_ns for ns in pipe_ns_list),
            "presentation_deadlines_measured": False,
        },
        "memory_mib": {
            "torch_cuda": renderer.memory_stats_mib(),
            "nvidia_smi_used_before_mib": gpu_used_before,
            "nvidia_smi_used_after_mib": gpu_used_after,
            "portrait_budget_ceiling_mib": 3000.0,
        },
        "geometry_and_stability": {
            "pose_bound_violations": pose_violations,
            "seam_l1_linear_mean": round(float(np.mean(seam_list)), 5),
            "seam_l1_linear_max": round(float(np.max(seam_list)), 5),
            "bg_restoration_l1_u8_max": round(float(np.max(bg_restore_list)), 5),
            "temporal_frame_diff_mean_u8": round(float(np.mean(temporal_diffs)) if temporal_diffs else 0.0, 4),
            "interruption_continuity": int_continuity,
        },
        "artifacts": {
            "trace_jsonl": str(trace_path),
            "events_jsonl": str(export_events(trace_path)),
            "silent_mp4": str(silent_mp4) if silent_mp4.is_file() else None,
            "voiced_cue_mp4": str(voiced_mp4) if voiced_mp4.is_file() else None,
            "audio_cue": audio_info,
            "grid": grid_report,
            "oral_interior_ablation": ablation_report,
            "compression_comparison": compression_report,
        },
        "gates": {
            "weights_sha256_and_safe_load": "PASS" if use_real_weights else "OPEN",
            "fixed_source_feature_cached_once": "PASS" if cache.extract_feature_calls == 1 else "FAIL",
            "pose_bounds_enforced": "PASS" if pose_violations == 0 else "FAIL",
            "vetted_fictional_portrait_present": "PASS" if pf.portrait_vetted else "OPEN_MISSING_VETTED_PORTRAIT",
            "human_visual_ceiling_review": "OPEN_REQUIRES_VETTED_PORTRAIT_AND_HUMAN_REVIEW",
        },
    }

    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run V3 R1 Visual Ceiling Experiment (5x5 grid + 45s 30fps).")
    parser.add_argument("--manifest", type=Path, default=Path("v3/character/manifest.json"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("v3/artifacts/r1/ceiling"))
    parser.add_argument("--preview-candidate", action="store_true")
    parser.add_argument("--allow-synthetic-fixture", action="store_true")
    parser.add_argument("--analytic-only", action="store_true", help="Force offline CPU AnalyticFixtureRenderer.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--frames", type=int, default=CEILING_TOTAL_FRAMES)
    parser.add_argument("--no-nvenc", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--skip-video-encode", action="store_true")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    manifest_path = args.manifest if args.manifest.is_absolute() else repo_root / args.manifest
    out_dir = args.out_dir if args.out_dir.is_absolute() else repo_root / args.out_dir

    try:
        report = run_ceiling_experiment(
            manifest_path=manifest_path,
            repo_root=repo_root,
            out_dir=out_dir,
            preview_candidate=args.preview_candidate,
            allow_synthetic_fixture=args.allow_synthetic_fixture,
            analytic_only=args.analytic_only,
            device=args.device,
            total_frames=args.frames,
            prefer_nvenc=not args.no_nvenc,
            compile_models=not args.no_compile,
            skip_video_encode=args.skip_video_encode,
        )
    except RuntimeError as exc:
        print(str(exc))
        return 2

    print(
        json.dumps(
            {
                "report": str(out_dir / "report.json"),
                "evidence_class": report["evidence_class"],
                "shot_resolutions": report["shot_resolutions"],
                "timing_ms": report["timing_ms"],
                "memory_mib": report["memory_mib"],
                "geometry_and_stability": report["geometry_and_stability"],
                "gates": report["gates"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
