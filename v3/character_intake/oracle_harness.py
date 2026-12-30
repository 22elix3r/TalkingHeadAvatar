"""Oracle-Motion Renderer Isolation Harness (C0/C1/C2) & Blinded Stage-2 Comparison Pack.

Generates the deterministic held-out 15-second (450-frame @ 30 Hz, 720,000 samples @ 48 kHz)
76-D Oracle Motion Sequence, evaluates Stage-2 G1–G4 visual gates, and builds strictly
anonymized blinded contact-sheet & matched-bitrate H.264 comparison packs with automated
zero-metadata privacy auditing.

CLI:
    python3 -m v3.character_intake.oracle_harness generate --out-dir <dir> --character-revision <rev>
    python3 -m v3.character_intake.oracle_harness evaluate --source-still <png> [--room-plate <png>]
        --candidate name=path [--candidate name2=path2 ...] --out-dir <dir>
    python3 -m v3.character_intake.oracle_harness pack --candidate name=path [--candidate name2=path2 ...]
        --out-dir <dir> [--seed 20261229] [--bitrate-kbps 2500]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .contracts import (
    DEFAULT_BASIS_REVISION,
    EXP_IDX_BILABIAL_PRESS,
    EXP_IDX_BROW_FURROW_RIGHT,
    EXP_IDX_BROW_INNER_UP,
    EXP_IDX_BROW_OUTER_UP_LEFT,
    EXP_IDX_CHEEK_SQUINT_LEFT,
    EXP_IDX_CHEEK_SQUINT_RIGHT,
    EXP_IDX_CHIN_MENTALIS,
    EXP_IDX_JAW_DROP_AUX,
    EXP_IDX_LABIODENTAL_FV,
    EXP_IDX_LIP_FUNNEL,
    EXP_IDX_LIP_ROUND_U,
    EXP_IDX_LIP_SPREAD_PHONETIC,
    EXP_IDX_LOWER_LIP_DEPRESS,
    EXP_IDX_MOUTH_CORNER_ASYM,
    EXP_IDX_SMILE_LEFT,
    EXP_IDX_SMILE_RIGHT,
    EXP_IDX_UPPER_LIP_RAISE,
    SAMPLES_PER_FRAME,
    VIDEO_FPS,
    ControlFrame76D,
    ControlSequence76D,
    adapt_76d_to_flex1,
    adapt_76d_to_liveportrait,
    adapt_76d_to_uika,
)
from .landmarker import (
    DEFAULT_LANDMARKER_PATH,
    DISALLOWED_PNG_METADATA_CHUNKS,
    composite_rgba_linear,
    inspect_png_chunks,
    read_image_rgb,
    sha256_file,
    write_clean_png,
)
from .visual_gates import (
    VisualGateReport,
    evaluate_grid_visual_gates,
    evaluate_video_visual_gates,
    render_visual_gates_markdown,
)

ORACLE_FRAMES = 450  # 15.0 seconds @ 30 Hz = 720,000 exact samples @ 48 kHz
ORACLE_INTERRUPT_FRAME = 390  # Hard mid-vowel epoch bump (epoch 1 -> 2) at t = 13.00 s

# Forbidden tokens that must NEVER appear inside blind/ filenames, text, PNG chunks, or MP4 tags
FORBIDDEN_BLIND_TOKENS: tuple[str, ...] = (
    "mssr",
    "ms-uv3dgs",
    "uv3dgs",
    "dyadic",
    "flex1",
    "flex-1",
    "flex_1",
    "flexavatar",
    "uika",
    "liveportrait",
    "flashhead",
    "gaussian",
    "nora",
    "banana01",
    "condition_key",
    "unblinded",
    "private",
    "/home/",
    "/users/",
    "v3/artifacts",
    "v3/.local",
)


@dataclass(frozen=True)
class BeatSpec:
    name: str
    section: str  # "C0" | "C1" | "C2"
    start_frame: int
    end_frame: int  # exclusive
    description: str


ORACLE_BEAT_SCHEDULE: tuple[BeatSpec, ...] = (
    BeatSpec("c0_neutral_stillness", "C0", 0, 30, "Neutral stillness + gentle breathing (G1/G4 baseline)"),
    BeatSpec("c0_slow_yaw_sweep", "C0", 30, 75, "Slow ±12° yaw sweep + VOR gaze + shoulder lag (G2/G4)"),
    BeatSpec("c0_slow_roll_sweep", "C0", 75, 120, "Slow ±10° roll sweep (unlocked ±14° roll envelope)"),
    BeatSpec("c1_duchenne_smile_teeth", "C1", 120, 155, "Warm Duchenne smile with visible upper teeth (G3)"),
    BeatSpec("c1_bilabial_seal_pbm", "C1", 155, 180, "Tight /p b m/ bilabial seal plateau (gap <= 0.005)"),
    BeatSpec("c1_labiodental_fv", "C1", 180, 205, "Labiodental /f v/ lower-lip tuck under upper incisors"),
    BeatSpec("c1_dental_fricative_theta", "C1", 205, 225, "Dental fricative /θ/ tongue-tip elevation & protrusion"),
    BeatSpec("c1_rounded_vowel_u", "C1", 225, 245, "Rounded vowel /u/ lip protrusion & narrowing"),
    BeatSpec("c1_wide_vowel_a", "C1", 245, 270, "Wide vowel /ɑ/ mandibular opening & oral vault"),
    BeatSpec("c1_rapid_blinks_mid_turn", "C1", 270, 295, "Rapid physiological blinks including mid-turn blink"),
    BeatSpec("c1_asymmetric_brow_listen", "C1", 295, 315, "Asymmetric brow raise + wry listening tilt + gaze break"),
    BeatSpec("c2_combined_speak_turn_blink", "C2", 315, 390, "Combined co-articulated speech + turn + blink + affect"),
    BeatSpec("c2_interrupt_smile_coast", "C2", 390, 450, "Mid-vowel interrupt (epoch 1->2): phonetic decay + persistent closed-lip smile"),
)


def _bump(t: float, t0: float, t1: float, ramp: float = 0.18) -> float:
    """Smooth C1 raised-cosine plateau envelope in [0, 1] over [t0, t1]."""
    if t <= t0 or t >= t1:
        return 0.0
    span = t1 - t0
    r = min(ramp, 0.45 * span)
    if t < t0 + r:
        u = (t - t0) / max(r, 1e-6)
        return 0.5 * (1.0 - math.cos(math.pi * u))
    if t > t1 - r:
        u = (t1 - t) / max(r, 1e-6)
        return 0.5 * (1.0 - math.cos(math.pi * u))
    return 1.0


def _pulse(frame: int, center: float, half_width: float) -> float:
    d = abs(float(frame) - center) / max(half_width, 1e-6)
    if d >= 1.0:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * d))


def _beat_for_frame(frame_id: int) -> BeatSpec:
    for b in ORACLE_BEAT_SCHEDULE:
        if b.start_frame <= frame_id < b.end_frame:
            return b
    return ORACLE_BEAT_SCHEDULE[-1]


def generate_oracle_15s_sequence(
    *,
    character_revision: str = "pending-stage2-character",
    basis_revision: str = DEFAULT_BASIS_REVISION,
    session_id: str = "stage2-oracle-c0c1c2",
) -> ControlSequence76D:
    """Generate the deterministic held-out 15-second (450-frame @ 30 Hz) 76-D Oracle Sequence."""
    frames: list[ControlFrame76D] = []

    # Pre-build smooth head yaw/pitch/roll tracks across all 450 frames so velocity/accel stay physical
    yaw_arr = np.zeros(ORACLE_FRAMES, dtype=np.float64)
    pitch_arr = np.zeros(ORACLE_FRAMES, dtype=np.float64)
    roll_arr = np.zeros(ORACLE_FRAMES, dtype=np.float64)

    for i in range(ORACLE_FRAMES):
        t = i / float(VIDEO_FPS)
        # C0 slow yaw sweep [30..75): 0 -> +12 -> -12 -> 0
        if 30 <= i < 75:
            u = (i - 30) / 45.0
            yaw_arr[i] = 12.0 * math.sin(2.0 * math.pi * u)
            pitch_arr[i] = 1.5 * math.sin(math.pi * u)
        # C0 slow roll sweep [75..120): 0 -> +10 -> -10 -> 0 (unlocked ±14° roll!)
        elif 75 <= i < 120:
            u = (i - 75) / 45.0
            roll_arr[i] = 10.0 * math.sin(2.0 * math.pi * u)
            yaw_arr[i] = 2.0 * math.sin(math.pi * u)
        # C1 mild natural micro-pose during isolated expressions
        elif 270 <= i < 295:
            # Mid-turn blink at frame 284 while yaw = +9°, roll = +4°
            u = (i - 270) / 25.0
            env = math.sin(math.pi * u)
            yaw_arr[i] = 9.0 * env
            roll_arr[i] = 4.0 * env
        elif 295 <= i < 315:
            # Asymmetric wry listening tilt
            u = (i - 295) / 20.0
            env = math.sin(math.pi * u)
            roll_arr[i] = -7.5 * env
            yaw_arr[i] = -4.0 * env
            pitch_arr[i] = -2.0 * env
        # C2 combined speaking + turn + blink + smooth coast through frame 390 interrupt
        elif 315 <= i < 450:
            if i < ORACLE_INTERRUPT_FRAME:
                onset = (
                    0.5 * (1.0 - math.cos(math.pi * (i - 315) / 12.0))
                    if i < 327
                    else 1.0
                )
                yaw_arr[i] = onset * 11.0 * math.sin(2.0 * math.pi * (i - 315) / 75.0)
                roll_arr[i] = onset * 9.0 * math.sin(2.0 * math.pi * (i - 315) / 90.0 + 0.4)
                pitch_arr[i] = onset * 3.5 * math.sin(2.0 * math.pi * (i - 315) / 60.0)
            else:
                # Coast smoothly with physical inertia (zero snap on interrupt!) into attentive listening
                dt_cut = (i - ORACLE_INTERRUPT_FRAME) / float(VIDEO_FPS)
                decay = math.exp(-dt_cut / 0.42)
                # Anchor continuous value at frame 389
                y0 = 11.0 * math.sin(2.0 * math.pi * (389 - 315) / 75.0)
                r0 = 9.0 * math.sin(2.0 * math.pi * (389 - 315) / 90.0 + 0.4)
                p0 = 3.5 * math.sin(2.0 * math.pi * (389 - 315) / 60.0)
                # Gentle attentive listening settle with mild nod
                nod = 2.5 * _pulse(i, 422.0, 9.0)
                yaw_arr[i] = y0 * decay + (-2.0) * (1.0 - decay)
                roll_arr[i] = r0 * decay + 3.0 * (1.0 - decay)
                pitch_arr[i] = p0 * decay + nod
        # Subtle breathing head float
        pitch_arr[i] += 0.35 * math.sin(2.0 * math.pi * t / 4.2)

    for i in range(ORACLE_FRAMES):
        t = i / float(VIDEO_FPS)
        beat = _beat_for_frame(i)
        epoch = 1 if i < ORACLE_INTERRUPT_FRAME else 2
        turn_id = 0 if i < 315 else (1 if i < ORACLE_INTERRUPT_FRAME else 2)
        interrupt_cut = i == ORACLE_INTERRUPT_FRAME

        fe = np.zeros(50, dtype=np.float32)
        jaw_open = 0.0
        jaw_lat = 0.0
        jaw_protrude = 0.0
        tongue_elev = 0.0
        tongue_protrude = 0.0
        seal = 0.0
        spread_affect = 0.0
        expr_gain = 1.0
        speaking = False

        # Eyelids: physiological blinks + mid-turn + mid-speech blinks
        blink = 0.0
        blink = max(blink, _pulse(i, 275.0, 2.5))  # Rapid blink #1 (167 ms)
        blink = max(blink, _pulse(i, 285.0, 2.2))  # Rapid mid-turn blink #2 (147 ms)
        blink = max(blink, _pulse(i, 353.0, 2.5))  # Mid-speech blink inside C2
        blink = max(blink, _pulse(i, 412.0, 2.5))  # Calm post-interrupt listening blink
        lid_l = float(np.clip(blink, 0.0, 1.0))
        lid_r = float(np.clip(blink, 0.0, 1.0))

        # C1 isolated facial expression beats
        if beat.name == "c1_duchenne_smile_teeth":
            w = _bump(t, 4.00, 5.17, ramp=0.22)
            spread_affect = 0.80 * w
            fe[EXP_IDX_SMILE_LEFT] = 0.82 * w
            fe[EXP_IDX_SMILE_RIGHT] = 0.78 * w
            fe[EXP_IDX_CHEEK_SQUINT_LEFT] = 0.65 * w
            fe[EXP_IDX_CHEEK_SQUINT_RIGHT] = 0.62 * w
            fe[EXP_IDX_UPPER_LIP_RAISE] = 0.55 * w
            jaw_open = 0.16 * w
            fe[EXP_IDX_JAW_DROP_AUX] = 0.30 * w
        elif beat.name == "c1_bilabial_seal_pbm":
            w = _bump(t, 5.17, 6.00, ramp=0.14)
            seal = 1.0 if w > 0.7 else w
            fe[EXP_IDX_BILABIAL_PRESS] = 0.90 * w
            fe[EXP_IDX_CHIN_MENTALIS] = 0.35 * w
            jaw_open = 0.0
        elif beat.name == "c1_labiodental_fv":
            w = _bump(t, 6.00, 6.83, ramp=0.16)
            fe[EXP_IDX_LABIODENTAL_FV] = 0.90 * w
            fe[EXP_IDX_UPPER_LIP_RAISE] = 0.25 * w
            jaw_open = 0.05 * w
            jaw_protrude = -0.20 * w
        elif beat.name == "c1_dental_fricative_theta":
            w = _bump(t, 6.83, 7.50, ramp=0.14)
            jaw_open = 0.10 * w
            tongue_elev = 0.75 * w
            tongue_protrude = 0.85 * w
            fe[EXP_IDX_UPPER_LIP_RAISE] = 0.20 * w
        elif beat.name == "c1_rounded_vowel_u":
            w = _bump(t, 7.50, 8.17, ramp=0.14)
            fe[EXP_IDX_LIP_ROUND_U] = 0.92 * w
            fe[EXP_IDX_LIP_FUNNEL] = 0.75 * w
            fe[EXP_IDX_CHIN_MENTALIS] = 0.30 * w
            jaw_open = 0.12 * w
            jaw_protrude = 0.25 * w
        elif beat.name == "c1_wide_vowel_a":
            w = _bump(t, 8.17, 9.00, ramp=0.18)
            jaw_open = 0.42 * w
            fe[EXP_IDX_JAW_DROP_AUX] = 0.88 * w
            fe[EXP_IDX_LOWER_LIP_DEPRESS] = 0.60 * w
            fe[EXP_IDX_UPPER_LIP_RAISE] = 0.35 * w
        elif beat.name == "c1_asymmetric_brow_listen":
            w = _bump(t, 9.83, 10.50, ramp=0.14)
            fe[EXP_IDX_BROW_OUTER_UP_LEFT] = 0.78 * w
            fe[EXP_IDX_BROW_INNER_UP] = 0.35 * w
            fe[EXP_IDX_BROW_FURROW_RIGHT] = 0.28 * w
            fe[EXP_IDX_MOUTH_CORNER_ASYM] = 0.55 * w
            fe[EXP_IDX_SMILE_LEFT] = 0.38 * w
            spread_affect = 0.28 * w
        elif beat.name == "c2_combined_speak_turn_blink":
            speaking = True
            # Persistent warm affect (Channel B) stays steady across speaking beats
            w_aff = _bump(t, 10.50, 13.50, ramp=0.25)
            spread_affect = 0.65 * w_aff
            fe[EXP_IDX_SMILE_LEFT] = 0.55 * w_aff
            fe[EXP_IDX_SMILE_RIGHT] = 0.50 * w_aff
            fe[EXP_IDX_CHEEK_SQUINT_LEFT] = 0.40 * w_aff
            fe[EXP_IDX_CHEEK_SQUINT_RIGHT] = 0.38 * w_aff
            fe[EXP_IDX_BROW_INNER_UP] = 0.30 * _bump(t, 10.7, 12.6, ramp=0.2)

            # Cancellable phonetic syllables (Channel A): /p/ -> /a/ -> /f/ -> /u/ -> /b/ -> /i/ -> mid-/a/ at f389!
            p1 = _pulse(i, 322.0, 3.0)  # /p/ seal
            a1 = _pulse(i, 333.0, 7.0)  # /a/ open
            fv = _pulse(i, 345.0, 4.5)  # /f/ labiodental
            u1 = _pulse(i, 357.0, 6.0)  # /u/ rounded
            b1 = _pulse(i, 369.0, 3.0)  # /b/ seal
            i1 = _pulse(i, 378.0, 5.0)  # /i/ phonetic spread
            a2 = _bump(t, 12.65, 13.30, ramp=0.10)  # Mid-vowel /a/ cut right at frame 390!

            seal = float(np.clip(max(p1, b1), 0.0, 1.0))
            fe[EXP_IDX_BILABIAL_PRESS] = 0.85 * seal
            fe[EXP_IDX_LABIODENTAL_FV] = 0.80 * fv
            fe[EXP_IDX_LIP_ROUND_U] = 0.80 * u1
            fe[EXP_IDX_LIP_SPREAD_PHONETIC] = 0.72 * i1
            raw_jaw = 0.36 * a1 + 0.10 * u1 + 0.12 * i1 + 0.38 * a2
            jaw_open = float(raw_jaw * (1.0 - seal))
            fe[EXP_IDX_JAW_DROP_AUX] = float(np.clip(jaw_open / 0.42, 0.0, 1.0))
            fe[EXP_IDX_UPPER_LIP_RAISE] = float(0.40 * max(a1, a2))
            tongue_elev = float(0.35 * i1)
        elif beat.name == "c2_interrupt_smile_coast":
            # HARD INTERRUPT at frame 390:
            # - Channel A (phonetic jaw/open-vowel) decays smoothly to 0 in ~100 ms (3 frames)!
            # - Channel B (persistent spread_affect) decays gently over ~360 ms, keeping a warm
            #   closed-lip smile through the interruption (DECISION.md §1.3 & §4 Stage 1B)!
            dt_cut = (i - ORACLE_INTERRUPT_FRAME) / float(VIDEO_FPS)
            phonetic_decay = math.exp(-dt_cut / 0.045) if dt_cut < 0.14 else 0.0
            jaw_open = float(0.36 * phonetic_decay)
            fe[EXP_IDX_JAW_DROP_AUX] = float(np.clip(jaw_open / 0.42, 0.0, 1.0))
            fe[EXP_IDX_LIP_SPREAD_PHONETIC] = 0.0
            # Gentle bilabial rest seal once jaw closes after ~100 ms
            seal = 0.45 if (0.10 <= dt_cut <= 0.35) else 0.0

            # Persistent affect decays 0.65 -> 0.40 over ~360 ms, holding closed-lip listening smile
            affect_env = 0.40 + 0.25 * math.exp(-dt_cut / 0.28)
            if dt_cut > 1.2:
                # Settle smoothly toward relaxed warm listening at end of 15 s clip
                affect_env *= math.exp(-(dt_cut - 1.2) / 0.85)
            spread_affect = float(affect_env)
            fe[EXP_IDX_SMILE_LEFT] = float(0.85 * spread_affect)
            fe[EXP_IDX_SMILE_RIGHT] = float(0.80 * spread_affect)
            fe[EXP_IDX_CHEEK_SQUINT_LEFT] = float(0.55 * spread_affect)
            fe[EXP_IDX_CHEEK_SQUINT_RIGHT] = float(0.52 * spread_affect)

        # Head + neck + lagged shoulder/collar coupling + breathing
        hy = float(yaw_arr[i])
        hp = float(pitch_arr[i])
        hr = float(roll_arr[i])
        ny, np_, nr = 0.38 * hy, 0.35 * hp, 0.40 * hr

        # 3-frame (100 ms) causal shoulder follow-through lag
        lag_i = max(0, i - 3)
        sh_yaw = 0.25 * float(yaw_arr[lag_i])
        sh_roll = 0.45 * float(roll_arr[lag_i])
        lean_x = 0.08 * math.sin(math.radians(hr))
        lean_z = 0.03 * math.sin(2.0 * math.pi * t / 4.2)
        breath = (t / 4.2) % 1.0
        collar_lift = 0.25 * math.sin(2.0 * math.pi * breath)

        # Binocular gaze: vestibulo-ocular reflex (VOR) counter-rotation keeps eye contact on turns,
        # plus intentional gaze break during asymmetric listening & subtle micro-saccade in stillness.
        vor_yaw = -0.72 * hy
        vor_pitch = -0.65 * hp
        if beat.name == "c1_asymmetric_brow_listen":
            vor_yaw += 8.0 * _bump(t, 9.83, 10.50, ramp=0.12)
            vor_pitch -= 3.0 * _bump(t, 9.83, 10.50, ramp=0.12)
        elif beat.name == "c0_neutral_stillness":
            vor_yaw += 1.2 * math.sin(2.0 * math.pi * t / 1.0)
        # Mild binocular vergence offset (~0.6 deg inward for webcam ~0.7 m distance)
        gaze_l_yaw = float(np.clip(vor_yaw + 0.6, -24.0, 24.0))
        gaze_r_yaw = float(np.clip(vor_yaw - 0.6, -24.0, 24.0))
        gaze_pitch = float(np.clip(vor_pitch, -17.0, 17.0))

        frames.append(
            ControlFrame76D(
                frame_id=i,
                pts_48k=i * SAMPLES_PER_FRAME,
                character_revision=character_revision,
                basis_revision=basis_revision,
                session_id=session_id,
                turn_id=turn_id,
                epoch=epoch,
                beat_tag=beat.name,
                speaking_active=speaking,
                interrupt_cut=interrupt_cut,
                flame_exp=fe,
                jaw_pose=np.array([jaw_open, jaw_lat, jaw_protrude], dtype=np.float32),
                head_neck_pose=np.array([hy, hp, hr, ny, np_, nr], dtype=np.float32),
                shoulder_collar=np.array(
                    [sh_yaw, sh_roll, lean_x, lean_z, collar_lift, breath], dtype=np.float32
                ),
                binocular_gaze=np.array(
                    [gaze_l_yaw, gaze_pitch, gaze_r_yaw, gaze_pitch], dtype=np.float32
                ),
                eyelids=np.array([lid_l, lid_r], dtype=np.float32),
                oral_interior=np.array([tongue_elev, tongue_protrude, seal], dtype=np.float32),
                affect_expressiveness=np.array([spread_affect, expr_gain], dtype=np.float32),
            )
        )

    return ControlSequence76D(frames=tuple(frames))


def export_oracle_bundle(
    out_dir: Path,
    *,
    character_revision: str = "pending-stage2-character",
    basis_revision: str = DEFAULT_BASIS_REVISION,
    export_legacy_adapters: bool = True,
) -> dict[str, Any]:
    """Generate and save oracle_15s_30hz.jsonl, oracle_manifest.json, and optional legacy adapters."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seq = generate_oracle_15s_sequence(
        character_revision=character_revision,
        basis_revision=basis_revision,
    )
    jsonl_path = out / "oracle_15s_30hz.jsonl"
    digest = seq.save_jsonl(jsonl_path)

    mat = seq.to_matrix()
    vel = seq.compute_causal_velocities()

    legacy_paths: dict[str, str] = {}
    if export_legacy_adapters:
        leg_dir = out / "legacy_adapters"
        leg_dir.mkdir(parents=True, exist_ok=True)

        flex1_list = [adapt_76d_to_flex1(f) for f in seq.frames]
        flex1_npz = leg_dir / "flex1_oracle_135d.npz"
        np.savez(
            flex1_npz,
            vector_135=np.stack([c.vector_135 for c in flex1_list], axis=0),
            camera_ypr_deg=np.array(
                [[c.camera_yaw_deg, c.camera_pitch_deg, c.camera_roll_deg] for c in flex1_list],
                dtype=np.float32,
            ),
            pts_48k=np.array([c.pts_48k for c in flex1_list], dtype=np.int64),
        )
        legacy_paths["flex1_135d_npz"] = str(flex1_npz)

        uika_list = [adapt_76d_to_uika(f) for f in seq.frames]
        uika_npz = leg_dir / "uika_oracle_flame.npz"
        np.savez(
            uika_npz,
            expr=np.stack([c.expr for c in uika_list], axis=0),
            jaw_pose=np.stack([c.jaw_pose for c in uika_list], axis=0),
            neck_pose=np.stack([c.neck_pose for c in uika_list], axis=0),
            eyes_pose=np.stack([c.eyes_pose for c in uika_list], axis=0),
            global_pose=np.stack([c.global_pose for c in uika_list], axis=0),
            eyelids=np.stack([c.eyelids for c in uika_list], axis=0),
            pts_48k=np.array([c.pts_48k for c in uika_list], dtype=np.int64),
        )
        legacy_paths["uika_flame_npz"] = str(uika_npz)

        lp_rows = [adapt_76d_to_liveportrait(f) for f in seq.frames]
        lp_json = leg_dir / "liveportrait_oracle_controls.jsonl"
        lp_json.write_text(
            "\n".join(json.dumps(r, separators=(",", ":")) for r in lp_rows) + "\n",
            encoding="utf-8",
        )
        legacy_paths["liveportrait_controls_jsonl"] = str(lp_json)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "oracle_jsonl": str(jsonl_path),
        "oracle_sha256": digest,
        "character_revision": character_revision,
        "basis_revision": basis_revision,
        "frames": len(seq.frames),
        "fps": VIDEO_FPS,
        "duration_s": seq.duration_seconds,
        "total_samples_48k": seq.total_samples_48k,
        "samples_per_frame": SAMPLES_PER_FRAME,
        "control_dim": 76,
        "interrupt_frame": ORACLE_INTERRUPT_FRAME,
        "kinematic_extrema": {
            "head_yaw_deg_min_max": [round(float(mat[:, 53].min()), 2), round(float(mat[:, 53].max()), 2)],
            "head_pitch_deg_min_max": [round(float(mat[:, 54].min()), 2), round(float(mat[:, 54].max()), 2)],
            "head_roll_deg_min_max": [round(float(mat[:, 55].min()), 2), round(float(mat[:, 55].max()), 2)],
            "max_yaw_vel_deg_s": round(float(np.abs(vel[:, 53]).max()), 2),
            "max_roll_vel_deg_s": round(float(np.abs(vel[:, 55]).max()), 2),
            "jaw_open_rad_max": round(float(mat[:, 50].max()), 4),
            "spread_affect_at_interrupt": round(float(mat[ORACLE_INTERRUPT_FRAME, 74]), 4),
            "spread_affect_100ms_post_interrupt": round(float(mat[ORACLE_INTERRUPT_FRAME + 3, 74]), 4),
            "jaw_100ms_post_interrupt": round(float(mat[ORACLE_INTERRUPT_FRAME + 3, 50]), 4),
        },
        "beat_schedule": [
            {
                "name": b.name,
                "section": b.section,
                "start_frame": b.start_frame,
                "end_frame": b.end_frame,
                "pts_start_48k": b.start_frame * SAMPLES_PER_FRAME,
                "pts_end_48k": b.end_frame * SAMPLES_PER_FRAME,
                "description": b.description,
            }
            for b in ORACLE_BEAT_SCHEDULE
        ],
        "legacy_adapters": legacy_paths,
    }
    manifest_path = out / "oracle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Blinded Contact-Sheet & Matched-Bitrate H.264 Pack Generator + Privacy Audit
# ---------------------------------------------------------------------------


def _draw_neutral_tile(img_rgb: np.ndarray, size: int = 384, header: str = "") -> np.ndarray:
    h, w = img_rgb.shape[:2]
    scale = size / float(max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    pad_top = 28 if header else 0
    canvas = np.full((size + pad_top, size, 3), 24, dtype=np.uint8)
    y0 = pad_top + (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    if header:
        cv2.putText(
            canvas,
            header,
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _extract_candidate_keyframes(
    path: Path,
    plate_crop: np.ndarray | None = None,
) -> list[tuple[str, np.ndarray]]:
    """Extract 5 standardized visual tiles (neutral, yaw+12, open, seal, blink) from grid or MP4."""
    p = Path(path)
    if p.is_dir():
        gdir = p / "grid" if (p / "grid").is_dir() else p
        specs = (
            ("neutral_0", gdir / "neutral" / "yaw_+00.png"),
            ("yaw_p12", gdir / "neutral" / "yaw_+12.png"),
            ("open", gdir / "open" / "yaw_+00.png"),
            ("seal", gdir / "seal" / "yaw_+00.png"),
            ("blink", gdir / "blink" / "yaw_+00.png"),
        )
        tiles: list[tuple[str, np.ndarray]] = []
        for label, cell in specs:
            if not cell.is_file():
                continue
            raw = cv2.imread(str(cell), cv2.IMREAD_UNCHANGED)
            if raw is None:
                continue
            if raw.ndim == 3 and raw.shape[2] == 4:
                rgba = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)
                bg = (
                    plate_crop
                    if plate_crop is not None
                    else np.full((rgba.shape[0], rgba.shape[1], 3), 136, dtype=np.uint8)
                )
                rgb = composite_rgba_linear(rgba, bg)
            else:
                rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
            tiles.append((label, rgb))
        return tiles

    # Video clip: sample 5 evenly spaced keyframes
    cap = cv2.VideoCapture(str(p))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    indices = (
        [int(round(x)) for x in np.linspace(0, max(0, total - 1), 5)]
        if total >= 5
        else list(range(max(1, total)))
    )
    tiles = []
    try:
        for k, idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if ok:
                tiles.append((f"frame_{k + 1}", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
    return tiles


def _encode_matched_bitrate_h264(
    src_video: Path,
    dest_video: Path,
    *,
    bitrate_kbps: int = 2500,
) -> None:
    """Re-encode video to strictly matched bitrate H.264 with all container metadata stripped."""
    dest_video.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(src_video),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-b:v",
        f"{bitrate_kbps}k",
        "-maxrate",
        f"{bitrate_kbps}k",
        "-bufsize",
        f"{bitrate_kbps * 2}k",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-movflags",
        "+faststart",
        str(dest_video),
    ]
    subprocess.run(cmd, check=True)


def _encode_side_by_side_blind_h264(
    cond_videos: Sequence[tuple[str, Path]],
    dest_video: Path,
    *,
    bitrate_kbps: int = 4000,
) -> None:
    """Build a side-by-side matched-bitrate blinded comparison MP4 with anonymous A/B/... labels."""
    if len(cond_videos) < 2:
        return
    dest_video.parent.mkdir(parents=True, exist_ok=True)
    inputs: list[str] = []
    filters: list[str] = []
    labels: list[str] = []
    for i, (anon_label, vpath) in enumerate(cond_videos):
        inputs.extend(["-i", str(vpath)])
        filters.append(
            f"[{i}:v]scale=640:360:force_original_aspect_ratio=decrease,"
            f"pad=640:392:(ow-iw)/2:32:color=black,"
            f"drawtext=text='Condition {anon_label}':x=16:y=8:fontsize=18:fontcolor=white[p{i}]"
        )
        labels.append(f"[p{i}]")
    graph = ";".join(filters) + f";{''.join(labels)}hstack=inputs={len(cond_videos)}[v]"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        *inputs,
        "-filter_complex",
        graph,
        "-map",
        "[v]",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-b:v",
        f"{bitrate_kbps}k",
        "-maxrate",
        f"{bitrate_kbps}k",
        "-bufsize",
        f"{bitrate_kbps * 2}k",
        "-pix_fmt",
        "yuv420p",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-movflags",
        "+faststart",
        str(dest_video),
    ]
    subprocess.run(cmd, check=True)


def audit_blind_directory(
    blind_dir: Path,
    *,
    forbidden_tokens: Sequence[str] = FORBIDDEN_BLIND_TOKENS,
    extra_forbidden: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify zero condition/provider metadata leakage anywhere inside blind/."""
    bdir = Path(blind_dir)
    tokens = tuple(t.lower() for t in (*forbidden_tokens, *extra_forbidden) if t)
    violations: list[str] = []
    files_checked = 0

    for p in sorted(bdir.rglob("*")):
        if not p.is_file():
            continue
        files_checked += 1
        rel = str(p.relative_to(bdir)).lower()
        for tok in tokens:
            if tok in rel:
                violations.append(f"filename_leak:{rel}:token={tok}")

        suf = p.suffix.lower()
        if suf == ".png":
            chunks = inspect_png_chunks(p)
            for ctype, payload in chunks:
                if ctype in DISALLOWED_PNG_METADATA_CHUNKS:
                    violations.append(f"png_chunk_leak:{rel}:chunk={ctype}")
                low_p = payload.decode("latin-1", errors="ignore").lower()
                for tok in tokens:
                    if tok in low_p:
                        violations.append(f"png_payload_leak:{rel}:token={tok}")
        elif suf in (".json", ".md", ".txt", ".csv", ".jsonl"):
            txt = p.read_text(encoding="utf-8", errors="replace").lower()
            for tok in tokens:
                if tok in txt:
                    violations.append(f"text_leak:{rel}:token={tok}")
        elif suf == ".mp4":
            try:
                probe = subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "format_tags:stream_tags",
                        "-of",
                        "json",
                        str(p),
                    ],
                    text=True,
                ).lower()
                for tok in tokens:
                    if tok in probe:
                        violations.append(f"mp4_metadata_leak:{rel}:token={tok}")
            except Exception as exc:
                violations.append(f"mp4_probe_error:{rel}:{exc}")

    return {
        "passed": len(violations) == 0,
        "blind_dir": str(bdir),
        "files_checked": files_checked,
        "violations": violations,
    }


def build_blinded_comparison_pack(
    candidates: Sequence[tuple[str, Path]],
    out_dir: Path,
    *,
    seed: int = 20261229,
    room_plate_path: Path | None = None,
    bitrate_kbps: int = 2500,
    encode_h264: bool = True,
) -> dict[str, Any]:
    """Build strictly anonymized blind/ contact-sheet & matched-bitrate H.264 pack + private/ key."""
    if len(candidates) < 2:
        raise ValueError("Need at least 2 candidates to build a side-by-side blinded comparison pack.")

    out = Path(out_dir)
    blind_dir = out / "blind"
    private_dir = out / "private"
    blind_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)

    plate_crop: np.ndarray | None = None
    if room_plate_path is not None and room_plate_path.is_file():
        p_rgb, _ = read_image_rgb(room_plate_path)
        if p_rgb.shape[:2] == (720, 1280):
            plate_crop = p_rgb[37:549, 384:896]
        else:
            plate_crop = cv2.resize(p_rgb, (512, 512), interpolation=cv2.INTER_AREA)

    rng = random.Random(seed)
    ordered = list(candidates)
    rng.shuffle(ordered)

    anon_letters = [chr(ord("A") + i) for i in range(len(ordered))]
    key_mapping: list[dict[str, Any]] = []
    blind_entries: list[dict[str, Any]] = []
    sheet_rows: list[np.ndarray] = []
    matched_mp4s: list[tuple[str, Path]] = []

    for letter, (real_name, cand_path) in zip(anon_letters, ordered, strict=True):
        anon_id = f"condition_{letter.lower()}"
        tiles = _extract_candidate_keyframes(cand_path, plate_crop=plate_crop)
        if not tiles:
            raise ValueError(f"Could not extract keyframes from candidate {real_name}: {cand_path}")

        rendered_tiles = [
            _draw_neutral_tile(img, size=320, header=f"{letter} | {slot}")
            for slot, img in tiles
        ]
        row_img = np.concatenate(rendered_tiles, axis=1)
        sheet_rows.append(row_img)

        indiv_png = blind_dir / f"{anon_id}_strip.png"
        png_info = write_clean_png(indiv_png, row_img)

        mp4_rel: str | None = None
        if encode_h264 and cand_path.is_file() and cand_path.suffix.lower() == ".mp4":
            mp4_path = blind_dir / f"{anon_id}_matched.mp4"
            _encode_matched_bitrate_h264(cand_path, mp4_path, bitrate_kbps=bitrate_kbps)
            matched_mp4s.append((letter, mp4_path))
            mp4_rel = mp4_path.name

        blind_entries.append(
            {
                "condition_label": letter,
                "strip_png": indiv_png.name,
                "strip_sha256": png_info["sha256"],
                "matched_h264_mp4": mp4_rel,
            }
        )
        key_mapping.append(
            {
                "condition_label": letter,
                "candidate_name": real_name,
                "source_path": str(cand_path),
            }
        )

    # Combine all rows into one side-by-side / stacked blinded contact sheet
    min_w = min(r.shape[1] for r in sheet_rows)
    aligned_rows = [
        r[:, :min_w] if r.shape[1] != min_w else r for r in sheet_rows
    ]
    contact_sheet = np.concatenate(aligned_rows, axis=0)
    contact_path = blind_dir / "contact_sheet.png"
    contact_info = write_clean_png(contact_path, contact_sheet)

    sbs_mp4_name: str | None = None
    if encode_h264 and len(matched_mp4s) >= 2:
        sbs_path = blind_dir / "side_by_side_matched.mp4"
        _encode_side_by_side_blind_h264(
            matched_mp4s, sbs_path, bitrate_kbps=max(bitrate_kbps, 3500)
        )
        sbs_mp4_name = sbs_path.name

    # Strictly clean blind manifest (zero provider names, zero repo paths!)
    blind_manifest = {
        "schema_version": 1,
        "pack_type": "blinded_stage2_comparison",
        "matched_bitrate_kbps": bitrate_kbps if matched_mp4s else None,
        "contact_sheet_png": contact_path.name,
        "contact_sheet_sha256": contact_info["sha256"],
        "side_by_side_mp4": sbs_mp4_name,
        "conditions": blind_entries,
    }
    (blind_dir / "manifest.json").write_text(
        json.dumps(blind_manifest, indent=2) + "\n", encoding="utf-8"
    )

    # Unblinded key stored ONLY in private/
    private_key = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "mapping": key_mapping,
    }
    key_path = private_dir / "condition_key.json"
    key_path.write_text(json.dumps(private_key, indent=2) + "\n", encoding="utf-8")

    # Automated privacy verification over blind/
    real_names = [name for name, _ in candidates]
    privacy_audit = audit_blind_directory(blind_dir, extra_forbidden=real_names)
    if not privacy_audit["passed"]:
        raise RuntimeError(
            f"Blind pack privacy audit FAILED: {privacy_audit['violations']}"
        )

    audit_path = private_dir / "privacy_audit.json"
    audit_path.write_text(json.dumps(privacy_audit, indent=2) + "\n", encoding="utf-8")

    return {
        "blind_dir": str(blind_dir),
        "private_key": str(key_path),
        "contact_sheet_png": str(contact_path),
        "contact_sheet_sha256": sha256_file(contact_path),
        "side_by_side_mp4": str(blind_dir / sbs_mp4_name) if sbs_mp4_name else None,
        "privacy_audit": privacy_audit,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _parse_candidate_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        p = Path(spec)
        return p.stem, p
    name, raw_path = spec.split("=", 1)
    return name.strip(), Path(raw_path.strip())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="V3.5 Stage 1D Oracle-Motion Isolation Harness (C0/C1/C2, G1–G4, Blind Pack)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate deterministic 15s (450-frame @ 30 Hz) 76-D oracle sequence.")
    p_gen.add_argument("--out-dir", type=Path, required=True)
    p_gen.add_argument("--character-revision", default="pending-stage2-character")
    p_gen.add_argument("--basis-revision", default=DEFAULT_BASIS_REVISION)
    p_gen.add_argument("--no-legacy", action="store_true", help="Skip exporting FLEX-1/UIKA/LivePortrait adapter files.")

    p_eval = sub.add_parser("evaluate", help="Evaluate Stage-2 G1–G4 visual gates on candidate grid(s) or video(s).")
    p_eval.add_argument("--source-still", type=Path, required=True)
    p_eval.add_argument("--room-plate", type=Path, default=None)
    p_eval.add_argument("--oracle-jsonl", type=Path, default=None)
    p_eval.add_argument("--candidate", action="append", required=True, help="name=/path/to/grid_or_mp4")
    p_eval.add_argument("--out-dir", type=Path, required=True)
    p_eval.add_argument("--video-stride", type=int, default=2, help="Frame stride for MP4 video evaluation.")
    p_eval.add_argument("--landmarker", type=Path, default=DEFAULT_LANDMARKER_PATH)

    p_pack = sub.add_parser("pack", help="Build blinded contact-sheet & matched-bitrate H.264 comparison pack.")
    p_pack.add_argument("--candidate", action="append", required=True, help="name=/path/to/grid_or_mp4")
    p_pack.add_argument("--out-dir", type=Path, required=True)
    p_pack.add_argument("--room-plate", type=Path, default=None)
    p_pack.add_argument("--seed", type=int, default=20261229)
    p_pack.add_argument("--bitrate-kbps", type=int, default=2500)
    p_pack.add_argument("--no-h264", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "generate":
        manifest = export_oracle_bundle(
            args.out_dir,
            character_revision=args.character_revision,
            basis_revision=args.basis_revision,
            export_legacy_adapters=not args.no_legacy,
        )
        print(
            f"[oracle_harness] generated {manifest['frames']} frames ({manifest['duration_s']:.1f}s, "
            f"{manifest['total_samples_48k']} samples @ 48kHz) sha256={manifest['oracle_sha256']} "
            f"out={manifest['oracle_jsonl']}"
        )
        return 0

    if args.command == "evaluate":
        oracle_seq = (
            ControlSequence76D.load_jsonl(args.oracle_jsonl)
            if args.oracle_jsonl is not None
            else None
        )
        reports: list[VisualGateReport] = []
        for raw_spec in args.candidate:
            name, path = _parse_candidate_spec(raw_spec)
            if path.is_dir():
                rep = evaluate_grid_visual_gates(
                    path,
                    source_still_path=args.source_still,
                    room_plate_path=args.room_plate,
                    candidate_name=name,
                    landmarker_path=args.landmarker,
                )
            else:
                rep = evaluate_video_visual_gates(
                    path,
                    source_still_path=args.source_still,
                    room_plate_path=args.room_plate,
                    oracle_sequence=oracle_seq,
                    candidate_name=name,
                    sample_stride=args.video_stride,
                    landmarker_path=args.landmarker,
                )
            reports.append(rep)

        args.out_dir.mkdir(parents=True, exist_ok=True)
        json_path = args.out_dir / "visual_gates_report.json"
        md_path = args.out_dir / "VISUAL_GATES_REPORT.md"
        json_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "candidates": [r.to_dict() for r in reports],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        md_path.write_text(render_visual_gates_markdown(reports), encoding="utf-8")
        for r in reports:
            print(
                f"[oracle_harness] {r.candidate_name}: overall={r.overall_g1_g4_passed} | "
                f"G1={r.g1_micro_texture.passed} ({r.g1_micro_texture.cheek_retention_pct:.1f}%/{r.g1_micro_texture.eye_retention_pct:.1f}%) | "
                f"G2={r.g2_catchlight_mobility.passed} (R2={r.g2_catchlight_mobility.mean_r2:.3f}, static={r.g2_catchlight_mobility.static_sh0_glint_detected}) | "
                f"G3={r.g3_oral_eyelid.passed} | G4={r.g4_background_collar.passed}"
            )
        return 0

    if args.command == "pack":
        cands = [_parse_candidate_spec(s) for s in args.candidate]
        res = build_blinded_comparison_pack(
            cands,
            args.out_dir,
            seed=args.seed,
            room_plate_path=args.room_plate,
            bitrate_kbps=args.bitrate_kbps,
            encode_h264=not args.no_h264,
        )
        print(
            f"[oracle_harness] blinded pack ready: blind={res['blind_dir']} "
            f"privacy_passed={res['privacy_audit']['passed']} "
            f"files_checked={res['privacy_audit']['files_checked']}"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
