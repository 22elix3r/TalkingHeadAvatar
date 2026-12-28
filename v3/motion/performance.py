"""Offline R1 reference-performance transfer for the single approved portrait.

The 25 fps input is a user-supplied demonstration. This experiment uses its
motion as privileged information. No reference pixels enter the appearance model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
import torch

from v3.eval.probe_trace import export_events
from v3.portrait.compose import WholeShotCompositor
from v3.portrait.contracts import (
    ControlState,
    load_manifest,
    pose_bounds_from_manifest,
    kinematic_limits_from_manifest,
    VIDEO_FPS,
    SAMPLES_PER_FRAME,
)
from v3.portrait.placement import SubjectPlacement
from v3.portrait.render import (
    LivePortraitRenderer,
    headpose_pred_to_degree,
    load_liveportrait_human_bundle,
    load_vetted_character_pack,
)

ROOT = Path("v3/artifacts/performance")
REFERENCE_SHA = "dd7a3eb3b5eaa9d54bae29c1ab8f9bd8a0c3e2174a652649207b7bd840cb4f29"
LANDMARKER = Path("v3/.local/r1/portrait-tools/face_landmarker.task")
SOURCE_FPS = 25
SOURCE_FRAMES = 915


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(path, bundle):
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions

    if (
        digest(LANDMARKER)
        != "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
    ):
        raise ValueError("Unexpected landmarker")
    video = cv2.VideoCapture(str(path))
    frames = []
    landmarks = []
    try:
        if video.get(cv2.CAP_PROP_FPS) != SOURCE_FPS:
            raise ValueError("Expected 25 fps constant-rate reference")
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(LANDMARKER))
        )
        with vision.FaceLandmarker.create_from_options(options) as model:
            while True:
                ok, bgr = video.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                result = model.detect(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                )
                if len(result.face_landmarks) != 1:
                    raise ValueError(f"Missing reference face at {len(frames)}")
                landmarks.append(
                    [
                        (v.x * rgb.shape[1], v.y * rgb.shape[0])
                        for v in result.face_landmarks[0]
                    ]
                )
                frames.append(rgb)
    finally:
        video.release()
    if len(frames) != SOURCE_FRAMES:
        raise ValueError("Incomplete reference")
    lm = np.asarray(landmarks)
    center = gaussian_filter1d(lm[:, [33, 263, 234, 454]].mean(1), 2, axis=0)
    side = round(np.median(np.linalg.norm(lm[:, 33] - lm[:, 263], axis=1)) * 2.99)
    crops = []
    for frame, c in zip(frames, center, strict=True):
        roi = cv2.getRectSubPix(frame, (side, side), tuple(c.astype(np.float32)))
        crops.append(cv2.resize(roi, (256, 256), interpolation=cv2.INTER_AREA))
    result = {}
    with torch.no_grad():
        for batch in torch.from_numpy(np.stack(crops)).split(32):
            pred = bundle.motion_extractor(
                batch.to(bundle.device).float().permute(0, 3, 1, 2) / 255
            )
            for k in ("yaw", "pitch", "roll", "scale", "exp"):
                v = pred[k]
                if k in ("pitch", "yaw", "roll"):
                    v = headpose_pred_to_degree(v)
                result.setdefault(k, []).append(v.cpu().numpy())
    return dict(lm=lm, **{k: np.concatenate(v) for k, v in result.items()})


def motion_tracks(data):
    """Estimate neutral at closed-mouth, open-eye frames, preserving source identity."""
    p = data["lm"]

    def distance(i, j):
        return np.linalg.norm(p[:, i] - p[:, j], axis=1)

    w = distance(33, 263)
    gap = distance(13, 14) / w
    width = distance(61, 291) / w
    eyes = (distance(159, 145) + distance(386, 374)) / (2 * w)
    neutral = (gap < 0.04) & (eyes > 0.085) & (width < 0.62)
    if neutral.sum() < 10:
        raise ValueError("No reliable neutral reference")
    exp = data["exp"].reshape(len(p), 63)
    delta = exp - np.median(exp[neutral], axis=0)
    # Preserve rapid closures and saccades. Smooth slower components separately.
    delta = gaussian_filter1d(delta, 0.47, axis=0)
    delta[:, 58] += 0.006 * np.clip((gap - 0.04) / 0.20, 0, 1)
    delta[:, 43] += 0.005  # relaxed target lips are wider than the reference
    delta[:, 58] -= 0.004 * np.clip((0.055 - gap) / 0.045, 0, 1)
    raw = np.column_stack([-data["yaw"], data["pitch"], data["roll"]])
    centered = gaussian_filter1d(raw - np.median(raw, axis=0), 1.04, axis=0)
    # Soft limits for the approved crop. Avoid flat holds at the extremes.
    limit = np.array([12.0, 7.0, 5.0])
    angles = limit * np.tanh(centered / limit)
    # Temple midpoint measures translation with much less rotational leakage
    # than the nose. Remove part of the motion already present in the decoder.
    pos = p[:, [234, 454]].mean(1)
    pos = gaussian_filter1d(pos - np.median(pos, axis=0), 1.45, axis=0)
    xy = pos * (180 / np.median(w)) - angles[:, :2] * [0.42, 1.7]
    span = np.array([70.0, 29.0])
    xy = span * np.tanh(xy / span)
    scale = gaussian_filter1d(data["scale"].ravel(), 2.35)
    scale = 1 + 0.048 * np.tanh((scale / np.median(scale) - 1) / 0.048)
    lag = gaussian_filter1d(angles[:, 2], 3)
    shoulder = 0.48 * np.interp(np.arange(len(lag)) - 3, np.arange(len(lag)), lag)
    return delta, angles, np.column_stack((xy, scale, shoulder))


def resample(values, seconds):
    """Shape-preserving interpolation of motion only, never re-time PCM."""
    grid = np.arange(len(values)) / SOURCE_FPS
    return PchipInterpolator(grid, values, axis=0)(np.clip(seconds, 0, grid[-1]))


def bound_pose(pose, limits):
    """Offline projection onto per-axis velocity and acceleration limits.

    Correct each offending pair/triple symmetrically so isolated fast turns
    do not add lag to the rest of the performance. No mouth retiming.
    """
    speed = (
        np.array(
            [
                limits.max_yaw_vel_deg_s,
                limits.max_pitch_vel_deg_s,
                limits.max_roll_vel_deg_s,
            ]
        )
        / VIDEO_FPS
    )
    accel = limits.max_angular_accel_deg_s2 / VIDEO_FPS**2
    result = np.asarray(pose, dtype=np.float64).copy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite head pose")
    for _ in range(12000):
        v = np.diff(result, axis=0)
        a = np.diff(v, axis=0)
        if (np.abs(v) <= speed).all() and (np.abs(a) <= accel).all():
            return result
        dv = (v - np.clip(v, -0.98 * speed, 0.98 * speed)) * 0.24
        result[:-1] += dv
        result[1:] -= dv
        a = np.diff(result, n=2, axis=0)
        da = (a - np.clip(a, -0.94 * accel, 0.94 * accel)) * 0.06
        result[:-2] -= da
        result[1:-1] += 2 * da
        result[2:] -= da
    raise ValueError("Pose projection did not converge")


def speech_support(pcm):
    """Vowel-band support per frame. Offline symmetric smoothing uses future PCM."""
    frames = pcm.reshape(-1, SAMPLES_PER_FRAME)
    # 48 kHz / 1600 = 30 Hz per bin. Avoid opening wide on frication alone.
    spectrum = np.fft.rfft(frames * np.hanning(SAMPLES_PER_FRAME), axis=1)
    energy = np.linalg.norm(spectrum[:, 3:41], axis=1)
    level = np.sqrt(energy / max(1e-6, np.percentile(energy, 90)))
    return gaussian_filter1d(np.clip(level, 0, 1), 0.82)


def render(out, audio, pack, renderer, tracks, mode, limits):
    tracks = (tracks[0], bound_pose(tracks[1], limits), tracks[2])
    out.mkdir(exist_ok=True, parents=True)
    comp = WholeShotCompositor(pack, device="cuda")
    count = len(tracks[0])
    duration = count / VIDEO_FPS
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
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-t",
        str(duration),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-b:a",
        "192k",
        "-movie_timescale",
        "48000",
        "-movflags",
        "+faststart",
        str(out / "take.mp4"),
    ]
    trace = out / "trace.jsonl"
    run = f"r1-{mode}-{time.time_ns()}"
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    basis = f"lp-performance-{revision[:16]}"
    np.savez(
        out / "timeline.npz", expression=tracks[0], pose=tracks[1], placement=tracks[2]
    )
    with (
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder,
        trace.open("w") as events,
    ):
        for i, (delta, pose, place) in enumerate(zip(*tracks, strict=True)):
            start = time.monotonic_ns()
            yaw, pitch, roll = map(float, pose)
            state = ControlState(
                yaw_deg=yaw,
                pitch_deg=pitch,
                roll_deg=roll,
                frame_id=i,
                character_revision=pack.character_revision,
                basis_revision=basis,
                breath_phase_rad=i * 1.43 / VIDEO_FPS,
            )
            region = renderer.render_delta_exp(
                delta.reshape(21, 3),
                yaw_deg=yaw,
                pitch_deg=pitch,
                roll_deg=roll,
                basis_revision=basis,
                return_cpu_rgb=False,
            )
            frame, diag = comp.compose(
                region.rgb_512,
                state,
                face_gpu_512=region.rgb_512_gpu,
                stamp_disclosure=True,
                placement=SubjectPlacement(*map(float, place)),
            )
            encoder.stdin.write(frame.tobytes())
            end = time.monotonic_ns()
            first = i * SAMPLES_PER_FRAME
            events.write(
                json.dumps(
                    dict(
                        run=run,
                        session="r1-performance",
                        turn=0,
                        epoch=1,
                        seq=i,
                        event="frame_composed",
                        clock_id="master_48khz_monotonic",
                        monotonic_ns=end,
                        frame_id=i,
                        source_sample_start=first,
                        source_sample_end=first + SAMPLES_PER_FRAME,
                        media_pts=first,
                        rate_hz=48000,
                        service_ns=end - start,
                        outcome="ok",
                        synthetic_or_measured="measured",
                        evidence_class=pack.evidence_class,
                        character_revision=pack.character_revision,
                        basis_revision=basis,
                        details=dict(
                            mode=mode,
                            offline=True,
                            render_ns=region.render_ns,
                            compose_ns=diag.compose_ns,
                        ),
                    )
                )
                + "\n"
            )
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Encoder failed")
    export_events(trace)
    (out / "run.json").write_text(
        json.dumps(
            dict(
                mode=mode,
                offline=True,
                source_fps=SOURCE_FPS,
                source_sha256=REFERENCE_SHA,
                source="User-provided Nuance Labs Nora demo",
                audio_input_sha256=digest(audio),
                character=pack.character_revision,
                code_sha256=revision,
                frames=count,
                fps=VIDEO_FPS,
                motion_sha256=digest(out / "timeline.npz"),
            ),
            indent=2,
        )
    )


def hybrid_tracks(data, source, pcm):
    """Offline ablation. Score B's words separately from upper-face performance."""
    from v3.motion.directed import build_take

    states = build_take(expressive=True)
    t = (np.arange(len(states)) + 0.5) / VIDEO_FPS
    # Direct two beats. Borrow an amused aside, then a reconsideration with
    # eyes leading the head turn. Blend in the quiet space between B's lines.
    first = np.interp(
        t, [0.0, 0.6, 1.98, 3.65, 4.8, 5.8], [0.0, 0.53, 1.67, 3.42, 4.39, 5.62]
    )
    second = np.interp(
        t,
        [4.9, 5.8, 7.21, 7.72, 8.26, 8.62, 10.55, 12.27],
        [14.72, 15.57, 17.19, 17.96, 18.48, 19.03, 20.5, 21.38],
    )
    mix = np.clip((t - 4.99) / 0.84, 0, 1)[:, None]
    mix = mix**2 * (3 - 2 * mix)
    delta, angles, placement = [
        (1 - mix) * resample(track, first) + mix * resample(track, second)
        for track in source
    ]
    from_pose = np.array([[s.yaw_deg, s.pitch_deg, s.roll_deg] for s in states])
    angles = gaussian_filter1d(0.8 * angles + 0.2 * from_pose, 0.94, axis=0)
    placement[:, :2] *= 0.88

    # Target descriptors from the fixed audio score, independent of the
    # reference syllables. Reconstruct a correlated oral expression vector.
    def control(k):
        return np.array([s.controls[k] for s in states])

    jaw, seal, spread, rounding, cheek, labio = map(
        control, ("jaw", "seal", "spread", "round", "cheek", "labiodental")
    )
    support = speech_support(pcm)
    if len(support) != len(states):
        raise ValueError("Audio and authored gestures must share a timeline")
    active = np.clip(jaw / 0.19, 0, 1)
    strength = active * np.clip(1 - seal / 0.32, 0, 1)
    aperture = (0.006 + 0.357 * jaw) * (0.62 + 0.43 * support) * strength
    span = 0.547 + 0.27 * spread + 0.126 * cheek - 0.25 * rounding
    p = data["lm"]

    def distance(i, j):
        return np.linalg.norm(p[:, i] - p[:, j], axis=1)

    w = distance(33, 263)
    gap = distance(13, 14) / w
    width = distance(61, 291) / w
    # Smooth local interpolation, no single-frame nearest-neighbour switches.
    cost = ((aperture[:, None] - gap) / 0.028) ** 2 + (
        (span[:, None] - width) / 0.035
    ) ** 2
    cost += (source[1][:, 0] / 8) ** 2
    weights = np.exp(-0.5 * (cost - cost.min(1, keepdims=True)))
    weights /= weights.sum(1, keepdims=True)
    oral = np.r_[42:45, 51:54, 57:63]
    fitted = weights @ source[0][:, oral]
    fitted[:, 1] += 0.016 * rounding - 0.009 * spread
    fitted[:, 5] += 0.006 * labio - 0.009 * rounding
    fitted[:, 7] += 0.005 * strength - 0.005 * (1 - support)
    fitted[:, 11] -= 0.010 * labio
    # Preserve bilabial compression at the authored sample times. Remove
    # any residual mouth activity during the rest between recordings.
    fitted = gaussian_filter1d(fitted, 0.56, axis=0)
    fitted *= strength[:, None]
    fitted[:, 7] -= 0.017 * seal
    delta[:, oral] = fitted
    delta[:, 7] -= 0.003 * control("brow_raise")
    delta[:, 3] += 0.006 * control("brow_furrow")
    return delta, angles, placement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)

    args = parser.parse_args()
    if digest(args.reference) != REFERENCE_SHA:
        raise ValueError("This diagnostic is specific to the reviewed Nora clip")
    ROOT.mkdir(exist_ok=True, parents=True)
    m = load_manifest(Path("v3/character/manifest.json"))
    pack = load_vetted_character_pack(m, Path.cwd())
    bundle = load_liveportrait_human_bundle(m, Path.cwd(), device="cuda")
    cache = ROOT / "ref.npz"
    limits = kinematic_limits_from_manifest(m)
    np.savez(cache, **extract(args.reference, bundle))
    from v3.motion.acoustic import load_wav_48k_mono

    audio = Path("v3/artifacts/expressive_b/master.wav")
    pcm, meta = load_wav_48k_mono(audio)
    if (
        meta.sha256
        != "00d8b28e5d7bcc79a20c4e2cdbd2f1c98a3433e785f9d0ed4db5fc79bc3c8c88"
    ):
        raise ValueError("Expected the reviewed B master")
    with np.load(cache, allow_pickle=False) as data:
        source = motion_tracks(data)
        tracks = hybrid_tracks(data, source, pcm)
    renderer = LivePortraitRenderer(
        bundle,
        pose_bounds=pose_bounds_from_manifest(m),
        evidence_class=pack.evidence_class,
    )
    renderer.prepare_source(pack.source_crop_512, pack.character_revision)
    render(ROOT / "voice_b", audio, pack, renderer, tracks, "voice_b", limits)
    times = np.arange(SOURCE_FRAMES * VIDEO_FPS // SOURCE_FPS) / VIDEO_FPS
    tracks = tuple(resample(track, times) for track in source)
    render(
        ROOT / "reference", args.reference, pack, renderer, tracks, "reference", limits
    )


if __name__ == "__main__":
    main()
