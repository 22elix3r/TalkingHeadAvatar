"""Offline, audio-specific acting study. Times are relative to each unedited WAV."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import wave
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from v3.portrait.contracts import (
    CalibrationPack,
    ControlState,
    VIDEO_FPS,
    SAMPLES_PER_FRAME,
)

# Hand directed from the waveform and local HuBERT CTC letter peaks.
# Vowels carry a continuous jaw trajectory. Contact is a brief local constraint.
ASIDE = {
    "jaw": [
        (-0.12, 0),
        (0.14, 0.28),
        (0.32, 0.16),
        (0.5, 0.21),
        (0.69, 0.34),
        (0.8, 0.1),
        (0.89, 0.36),
        (1.04, 0.22),
        (1.18, 0.18),
        (1.31, 0.23),
        (1.43, 0.44),
        (1.54, 0.15),
        (1.67, 0.22),
        (1.77, 0.16),
        (1.85, 0.28),
        (1.96, 0.14),
        (2.09, 0.45),
        (2.22, 0.13),
        (2.33, 0.2),
        (2.41, 0.1),
        (2.49, 0.27),
        (2.59, 0.12),
        (2.76, 0.38),
        (2.89, 0.19),
        (3.04, 0.04),
        (3.17, 0.28),
        (3.3, 0.17),
        (3.43, 0.32),
        (3.55, 0.12),
        (3.67, 0.42),
        (3.8, 0.19),
        (3.95, 0.33),
        (4.09, 0.14),
        (4.19, 0.28),
        (4.38, 0),
    ],
    "contacts": [0.277, 1.952, 2.614, 3.505],
    "round": [
        (0.415, 0.23),
        (1.015, 0.19),
        (1.555, 0.16),
        (1.76, 0.11),
        (3.18, 0.28),
        (4.1, 0.22),
    ],
    "spread": [
        (0.52, 0.21),
        (1.4, 0.15),
        (1.85, 0.2),
        (2.8, 0.23),
        (3.44, 0.17),
        (4.2, 0.22),
    ],
    "labiodental": [(2.391, 0.42)],
}
CORRECTION = {
    "jaw": [
        (-0.1, 0),
        (0.12, 0.2),
        (0.25, 0.27),
        (0.36, 0.14),
        (0.45, 0.23),
        (0.54, 0.14),
        (0.63, 0.25),
        (0.76, 0.15),
        (0.91, 0.35),
        (1, 0.13),
        (1.09, 0.37),
        (1.21, 0.14),
        (1.32, 0.24),
        (1.47, 0.12),
        (1.63, 0),
        (1.75, 0),
        (1.9, 0.46),
        (2, 0.16),
        (2.08, 0.25),
        (2.19, 0.18),
        (2.33, 0.04),
        (2.49, 0.35),
        (2.59, 0.19),
        (2.68, 0.06),
        (2.77, 0.32),
        (2.88, 0.11),
        (2.97, 0.2),
        (3.1, 0.15),
        (3.22, 0.32),
        (3.31, 0.18),
        (3.42, 0.4),
        (3.54, 0.15),
        (3.68, 0.34),
        (3.8, 0.12),
        (3.97, 0.42),
        (4.06, 0.15),
        (4.16, 0.25),
        (4.29, 0.17),
        (4.38, 0.23),
        (4.49, 0.11),
        (4.596, 0.31),
        (4.7, 0.13),
        (4.85, 0.43),
        (4.96, 0.16),
        (5.04, 0.24),
        (5.1, 0.15),
        (5.21, 0.29),
        (5.39, 0),
    ],
    "contacts": [0.353, 3.521, 4.037, 4.515],
    "round": [
        (0.075, 0.28),
        (0.246, 0.18),
        (0.88, 0.19),
        (2.53, 0.37),
        (2.95, 0.28),
        (3.21, 0.22),
        (4.735, 0.26),
    ],
    "spread": [
        (0.155, 0.21),
        (0.45, 0.24),
        (0.62, 0.19),
        (1.1, 0.16),
        (2.19, 0.18),
        (2.76, 0.2),
        (4.25, 0.22),
        (5.19, 0.14),
    ],
}
# One continuous take. Separate attention shifts from stress and lip timing.
POSE = [
    # time, yaw, pitch, roll
    (0, 0.2, -0.15, 0.15),
    (0.6, -0.35, -0.48, -0.25),
    (1.44, -1.56, 0.28, -0.9),
    (1.97, -1.34, -0.68, -1.02),
    (2.61, -0.68, 0.49, -0.45),
    (3.24, 0.21, 0.12, 0.1),
    (3.65, 0.55, -0.52, 0.27),
    (4.25, 0.31, 0.19, 0.74),
    (5.13, -0.39, -0.06, 0.35),
    (5.85, -0.21, -0.42, 0.13),
    (6.78, 0.82, 0.38, -0.44),
    (7.18, 1.34, 0.21, -0.56),
    (7.75, 2.32, -0.76, -0.23),
    (8.24, 0.15, -0.44, 0.49),
    (8.55, -1.17, 0.09, 0.68),
    (8.93, 0.29, -0.19, 0.55),
    (9.49, 0.51, 0.39, -0.08),
    (10.32, -0.48, -0.42, -0.55),
    (10.88, -0.19, 0.48, -0.29),
    (11.52, 0.3, -0.22, 0.12),
    (12.27, 0.05, 0.04, 0.28),
]
B_LINES = [
    (
        0.6,
        "01_quiet_aside.wav",
        "f8af5f5024497bccdce8e0004125635b41c951cf1d60bc96a3a2426d0a2400b1",
        ASIDE,
    ),
    (
        5.8,
        "02_correction.wav",
        "752ef39d270df21cd7d4d3a6146e6c08c5e06dc8cb31103ee0ee289b80db59d2",
        CORRECTION,
    ),
]
FRAMES = 368  # 23 groups of 16 video frames align exactly with AAC blocks.


def pulse(t, center, width):
    return np.exp(-0.5 * ((t - center) / width) ** 2)


def oral_track(t, score):
    times, jaw = np.array(score["jaw"]).T
    opening = PchipInterpolator(times, jaw)(np.clip(t, times[0], times[-1]))
    jaw_curve = gaussian_filter1d(opening, 0.032 * VIDEO_FPS)
    contact = np.maximum.reduce([pulse(t, c, 0.038) for c in score["contacts"]])
    # Reach contact before the consonant release without holding the chin shut.
    jaw_curve *= np.clip(1 - 1.24 * contact, 0, 1)
    curves = {"jaw": jaw_curve, "seal": 0.32 * contact}
    for name, width in (("round", 0.055), ("spread", 0.068), ("labiodental", 0.043)):
        curves[name] = sum(
            (a * pulse(t, c, width) for c, a in score.get(name, [])), np.zeros_like(t)
        )
    return curves


def direct_expression(
    t: np.ndarray, angles: np.ndarray, curves: dict[str, np.ndarray]
) -> None:
    """Direct the two B lines independently of their fixed phone timing."""

    def arc(*beats):
        return sum(
            strength * pulse(t, center, width) for center, width, strength in beats
        )

    # Open stressed vowels further than unstressed ones. Ease into each
    # movement while retaining the original closure frame and silence.
    jaw = curves["jaw"]
    emphasis = arc(
        (2.04, 0.17, 0.18),
        (2.68, 0.16, 0.14),
        (3.35, 0.16, 0.15),
        (7.69, 0.21, 0.24),
        (9.22, 0.19, 0.19),
        (10.65, 0.22, 0.21),
    )
    opening = jaw * (1.32 + 0.65 * jaw + emphasis)
    smoothed = gaussian_filter1d(opening, 0.022 * VIDEO_FPS)
    curves["jaw"] = np.minimum(smoothed, 2 * jaw)
    curves["spread"] *= 1.24
    curves["round"] *= 1.19

    # Conspiratorial aside -> disbelief at "actually read" -> amused release.
    # Then a suggestion, reconsideration at "actually, no", and reassurance.
    curves["brow_raise"] = arc(
        (0.83, 0.31, 0.46),
        (2.02, 0.26, 0.76),
        (3.28, 0.21, 0.32),
        (4.33, 0.32, 0.42),
        (6.13, 0.33, 0.45),
        (7.61, 0.20, 0.74),
        (8.94, 0.32, 0.48),
        (10.62, 0.24, 0.4),
    )
    curves["brow_furrow"] = arc(
        (1.56, 0.18, 0.24), (2.91, 0.23, 0.19), (7.25, 0.21, 0.32), (8.31, 0.22, 0.4)
    )
    smile = arc(
        (1.04, 0.39, 0.27),
        (3.8, 0.31, 0.2),
        (4.77, 0.51, 0.64),
        (6.32, 0.45, 0.18),
        (9.52, 0.41, 0.23),
        (11.18, 0.56, 0.49),
    )
    # The cheek direction also parts the lips on this identity.
    curves["cheek"] = (
        smile * (0.48 + 0.52 * np.clip(jaw / 0.16, 0, 1)) * (1 - curves["seal"] / 0.32)
    )
    curves["squint"] = (smile * 0.69 + arc((1.59, 0.24, 0.22), (8.32, 0.2, 0.23))) * (
        1 - curves["blink_l"]
    )
    curves["gaze_x"] += arc(
        (0.49, 0.12, -0.14), (3.86, 0.14, 0.18), (7.61, 0.18, 0.19), (8.36, 0.13, -0.1)
    )
    curves["gaze_y"] += arc((3.84, 0.19, 0.12), (7.55, 0.21, -0.21))
    angles[:, 0] += arc(
        (1.25, 0.47, -0.79), (4.11, 0.38, 0.94), (7.67, 0.3, 1.22), (8.48, 0.19, -0.9)
    )
    angles[:, 1] += arc(
        (2.01, 0.2, -0.71),
        (2.48, 0.2, 0.78),
        (4.45, 0.17, 0.68),
        (7.62, 0.19, -0.95),
        (8.34, 0.16, 0.67),
        (10.71, 0.23, 0.8),
    )
    angles[:, 2] += arc(
        (1.46, 0.46, -0.79), (4.77, 0.5, 0.9), (7.68, 0.38, -1.26), (10.95, 0.58, 0.84)
    )


def build_take(*, expressive: bool = False) -> list[ControlState]:
    t = (np.arange(FRAMES) + 0.5) / VIDEO_FPS
    pose = np.array(POSE)
    angles = PchipInterpolator(pose[:, 0], pose[:, 1:])(t)
    tracks = [oral_track(t - offset, score) for offset, _, _, score in B_LINES]
    curves = {k: sum(track[k] for track in tracks) for k in tracks[0]}
    # Let the eyes lead the reconsideration at "actually, no".
    gaze = (
        -0.035 * angles[:, 0]
        + 0.22 * (np.tanh((t - 7.29) / 0.06) - np.tanh((t - 7.86) / 0.07)) / 2
    )
    blink = np.zeros_like(t)
    for center in (3.645, 7.995, 11.631):
        blink += 0.965 * pulse(t, center, np.where(t < center, 0.049, 0.067))
    curves.update(
        blink_l=blink,
        blink_r=blink,
        gaze_x=gaze,
        gaze_y=0.09 * pulse(t, 7.62, 0.21),
        brow_raise=0.105 * pulse(t, 2.0, 0.235) + 0.13 * pulse(t, 7.68, 0.25),
        cheek=0.12 * pulse(t, 4.84, 0.46) + 0.075 * pulse(t, 11.45, 0.35),
    )
    if expressive:
        direct_expression(t, angles, curves)
    return [
        ControlState(
            yaw_deg=float(y),
            pitch_deg=float(p),
            roll_deg=float(r),
            controls={k: float(v[i]) for k, v in curves.items()},
            breath_phase_rad=float(1.35 * t[i]),
            frame_id=i,
            label="expressive_b" if expressive else "directed_b",
        )
        for i, (y, p, r) in enumerate(angles)
    ]


def assemble_wav(folder: Path, dest: Path):
    pcm = bytearray(FRAMES * SAMPLES_PER_FRAME * 2)
    for offset, name, digest, _ in B_LINES:
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Recording changed, realign {name}")
        with wave.open(str(path)) as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (48000, 1, 2):
                raise ValueError(name)
            data = f.readframes(f.getnframes())
        start = round(offset * 48000) * 2
        pcm[start : start + len(data)] = data
    with wave.open(str(dest), "wb") as f:
        f.setparams((1, 2, 48000, 0, "NONE", "NONE"))
        f.writeframes(pcm)


def pilot_retake() -> list[ControlState]:
    """Same 192 frames and technical PCM as the first pilot, new performance."""
    t = (np.arange(192) + 0.5) / VIDEO_FPS
    # Original offline alignment, including the very short /m ay b/ in "my blue".
    curves = oral_track(
        t,
        {
            "jaw": [
                (1.14, 0),
                (1.24, 0.1),
                (1.324, 0.445),
                (1.45, 0.09),
                (1.566, 0.395),
                (1.704, 0.13),
                (1.779, 0.315),
                (1.86, 0.125),
                (1.975, 0.235),
                (2.048, 0.13),
                (2.157, 0.39),
                (2.285, 0.145),
                (2.402, 0.025),
                (2.49, 0.13),
                (2.581, 0.41),
                (2.728, 0.115),
                (2.821, 0.296),
                (2.94, 0.16),
                (2.99, 0.125),
                (3.077, 0.443),
                (3.202, 0.12),
                (3.302, 0.368),
                (3.405, 0.22),
                (3.486, 0.248),
                (3.56, 0.12),
                (3.76, 0.11),
                (3.885, 0.02),
                (3.978, 0.15),
                (4.059, 0.19),
                (4.129, 0.33),
                (4.244, 0.182),
                (4.305, 0.225),
                (4.38, 0.11),
                (4.447, 0.196),
                (4.61, 0),
            ],
            "contacts": [1.214, 1.43, 1.703, 1.843, 2.038],
            "round": [
                (1.982, 0.34),
                (3.968, 0.27),
                (4.15, 0.31),
                (4.302, 0.32),
                (4.448, 0.34),
            ],
            "spread": [
                (1.58, 0.23),
                (2.66, 0.17),
                (2.91, 0.23),
                (3.15, 0.14),
                (3.71, 0.16),
                (4.055, 0.2),
            ],
            "labiodental": [(2.471, 0.41), (2.734, 0.38), (2.978, 0.43), (3.207, 0.37)],
        },
    )
    blink = 0.95 * pulse(t, 0.726, 0.052) + 0.97 * pulse(t, 3.867, 0.055)
    poses = np.array(
        [
            (0, 0.25, -0.18, 0.1),
            (0.8, -0.28, -0.34, -0.15),
            (1.25, -0.94, -0.63, -0.57),
            (1.69, -0.81, 0.38, -0.48),
            (2.37, 0.1, -0.1, 0.14),
            (2.92, 0.97, -0.45, 0.47),
            (3.28, 1.17, 0.41, 0.62),
            (3.92, 0.28, -0.36, 0.24),
            (4.48, -0.42, 0.53, -0.23),
            (5.17, -0.34, -0.21, -0.28),
            (6.4, 0.17, 0.01, 0.04),
        ]
    )
    angles = PchipInterpolator(poses[:, 0], poses[:, 1:])(t)
    curves.update(
        blink_l=blink,
        blink_r=blink,
        gaze_x=-0.035 * angles[:, 0] - 0.12 * pulse(t, 0.46, 0.145),
        cheek=0.084 * pulse(t, 4.8, 0.42),
        brow_raise=0.14 * pulse(t, 2.57, 0.21),
    )
    return [
        ControlState(
            yaw_deg=float(y),
            pitch_deg=float(p),
            roll_deg=float(r),
            controls={k: float(v[i]) for k, v in curves.items()},
            breath_phase_rad=float(1.35 * t[i]),
            frame_id=i,
            label="pilot_retake",
        )
        for i, (y, p, r) in enumerate(angles)
    ]


def main():
    from v3.portrait.compose import WholeShotCompositor
    from v3.portrait.contracts import load_manifest, pose_bounds_from_manifest
    from v3.portrait.render import (
        LivePortraitRenderer,
        load_liveportrait_human_bundle,
        load_vetted_character_pack,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--expressive", action="store_true", help="Render the expressive B alternative"
    )
    mode.add_argument(
        "--retake", action="store_true", help="Use the original technical pilot WAV"
    )
    args = parser.parse_args()
    root = Path("v3/artifacts")
    out = root / (
        "pilot_retake"
        if args.retake
        else "expressive_b"
        if args.expressive
        else "directed_b"
    )
    out.mkdir(exist_ok=True)
    if args.retake:
        audio = root / "voiced_pilot/voiced_pilot_audio_48k.wav"
        if (
            hashlib.sha256(audio.read_bytes()).hexdigest()
            != "429ab8594a171dfce711f7d444fac66187ce67a26857a75c1826041b14cd06f7"
        ):
            raise ValueError("Original pilot WAV changed")
        track = pilot_retake()
    else:
        audio = out / "master.wav"
        assemble_wav(root / "voice_audition/pilot_v1/blind/part1_voices/voice_b", audio)
        track = build_take(expressive=args.expressive)
    manifest = load_manifest(Path("v3/character/manifest.json"))
    pack = load_vetted_character_pack(manifest, Path.cwd())
    cal = CalibrationPack.load(root / "r1/rotation_final/calibration.json")
    renderer = LivePortraitRenderer(
        load_liveportrait_human_bundle(manifest, Path.cwd(), device="cuda"),
        pose_bounds=pose_bounds_from_manifest(manifest),
        use_fp16=True,
        evidence_class=pack.evidence_class,
    )
    renderer.prepare_source(pack.source_crop_512, pack.character_revision)
    comp = WholeShotCompositor(pack, device="cuda")
    states = [
        s.with_revisions(pack.character_revision, cal.basis_revision) for s in track
    ]
    (out / "timeline.json").write_text(json.dumps([asdict(s) for s in states]))
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        "1280x720",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(VIDEO_FPS),
        "-i",
        "-",
        "-i",
        str(audio),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movie_timescale",
        "48000",
        "-movflags",
        "+faststart",
        str(out / ("retake.mp4" if args.retake else "voice_b.mp4")),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for state in states:
            reg = renderer.render_state(state, cal, return_cpu_rgb=False)
            frame, _ = comp.compose(
                reg.rgb_512, state, face_gpu_512=reg.rgb_512_gpu, stamp_disclosure=True
            )
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Failed to encode the directed take")


if __name__ == "__main__":
    main()
