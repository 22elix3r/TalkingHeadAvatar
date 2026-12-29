"""Rebuild local comparison reels and measure the encoded R1 performances."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import correlate

from v3.motion.performance import ROOT, REFERENCE_SHA, LANDMARKER, digest


def compare(left: Path, right: Path, reference: bool):
    # Preserve the complete reference. Keep titles clear of the crown and
    # replace the lower disclosure area lost in the central comparison crop.
    shot = "crop=726:660:278:0"

    def panel(source, transform, label, out):
        return (
            f"[{source}:v]{transform},pad=726:702:0:42:black,"
            f"drawtext=text='{label}':x=22:y=13:fontsize=16:fontcolor=white[{out}]"
        )

    left_filter = "fps=30,scale=726:660" if reference else shot
    a = (
        "NUANCE LABS   /   NORA   +   ORIGINAL AUDIO"
        if reference
        else "PREVIOUS   /   VOICE B   /   AI CHARACTER"
    )
    b = (
        "V3   /   AI CHARACTER   /   OFFLINE MOTION TRANSFER"
        if reference
        else "REVISED   /   VOICE B   /   AI CHARACTER"
    )
    graph = ";".join(
        [panel(0, left_filter, a, "l"), panel(1, shot, b, "r"), "[l][r]hstack[v]"]
    )
    dest = ROOT / ("compare_reference.mp4" if reference else "compare_b.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(left),
            "-i",
            str(right),
            "-filter_complex",
            graph,
            "-map",
            "[v]",
            "-map",
            "1:a",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "15",
            "-movie_timescale",
            "48000",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        check=True,
    )


def decode_audio(path):
    pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-f",
            "f32le",
            "-",
        ]
    )
    return np.frombuffer(pcm, np.float32)


def measure(path, model, *, square=False):
    import mediapipe as mp

    video = cv2.VideoCapture(str(path))
    rows = []
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if square:
                if frame.shape[0] != frame.shape[1]:
                    raise ValueError("Expected a square input")
                frame = cv2.resize(frame, (480, 480), interpolation=cv2.INTER_AREA)
                frame = cv2.copyMakeBorder(frame, 0, 0, 24, 24, cv2.BORDER_REPLICATE)
            if frame.shape[:2] == (720, 1280):
                frame = cv2.resize(
                    frame[:, 244:1036], (528, 480), interpolation=cv2.INTER_AREA
                )
            if frame.shape[:2] != (480, 528):
                raise ValueError("Unexpected shot dimensions")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if len(face.face_landmarks) != 1:
                raise ValueError(f"No face at {len(rows)} in {path.name}")
            p = np.array([(v.x * 528, v.y * 480) for v in face.face_landmarks[0]])

            def dist(a, b):
                return np.linalg.norm(p[a] - p[b])

            span = dist(33, 263)
            angles = Rotation.from_matrix(
                face.facial_transformation_matrixes[0][:3, :3]
            ).as_euler("xyz", degrees=True)
            rows.append(
                [
                    *angles,
                    *p[[33, 263]].mean(0),
                    span,
                    dist(13, 14) / span,
                    dist(61, 291) / span,
                    (dist(105, 33) + dist(334, 263)) / (2 * span),
                    (dist(159, 145) + dist(386, 374)) / (2 * span),
                ]
            )
    finally:
        video.release()
    data = np.array(rows)
    data[:, 3:6] /= np.median(data[:, 5])
    fields = [
        "pitch",
        "yaw",
        "roll",
        "x",
        "y",
        "eye_span",
        "gap",
        "mouth_width",
        "brow_eye",
        "lid",
    ]
    lo, hi = np.percentile(data, [5, 95], axis=0)
    report = dict(
        frames=len(rows),
        span_p95_minus_p05=dict(zip(fields, hi - lo, strict=True)),
        gap_p95=hi[6],
    )
    if square and len(rows) == 307:
        # B contacts at the nearest 25 Hz frame center to each original 30 Hz center.
        indices = np.array([26, 76, 96, 123, 184, 279, 295, 309])
        report["contact_gaps"] = data[((2 * indices + 1) * 25) // 60, 6].tolist()
    if len(rows) == 368 and not square:
        report["contact_gaps"] = data[[26, 76, 96, 123, 184, 279, 295, 309], 6].tolist()
    return report


def main():
    from mediapipe.tasks.python import vision, BaseOptions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    reference = parser.parse_args().reference
    if digest(reference) != REFERENCE_SHA:
        raise ValueError("Unexpected reference")
    previous = Path("v3/artifacts/expressive_b/voice_b.mp4")
    b = ROOT / "voice_b/take.mp4"
    transfer = ROOT / "reference/take.mp4"
    compare(previous, b, False)
    compare(reference, transfer, True)
    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(LANDMARKER)),
        output_facial_transformation_matrixes=True,
    )
    with vision.FaceLandmarker.create_from_options(opts) as model:
        report = {}
        for name, path, count in [
            ("reference", reference, 915),
            ("transfer", transfer, 1098),
            ("previous", previous, 368),
            ("voice_b", b, 368),
        ]:
            result = measure(path, model)
            if result["frames"] != count:
                raise ValueError(f"Incomplete {name}")
            report[name] = result
    for name, clip, master in [
        ("transfer", transfer, reference),
        ("voice_b", b, previous.with_name("master.wav")),
    ]:
        source = decode_audio(master)
        lag = correlate(decode_audio(clip), source).argmax() - len(source) + 1
        report[name]["audio_lag_samples_48k"] = int(lag)
    (ROOT / "review.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
