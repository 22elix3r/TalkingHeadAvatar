"""Offline comparison with an equal center crop, unchanged audio and no retiming."""

import argparse
import json
import subprocess

import numpy as np
from scipy.signal import correlate

from v3.bench.performance_review import LANDMARKER, decode_audio, measure
from v3.flashhead.probe import ART, SOURCES


def comparison(path, size):
    baseline = ART / "gaussian/call_probe/detail/take.mp4"
    left = f"[0:v]crop=720:720:280:0,scale={size}:{size}:flags=lanczos,fps=25"

    def title(source, label, out):
        return f"{source},pad=iw:ih+48:0:48:0x15191e,drawtext=text='{label}':fontsize=17:fontcolor=white:x=18:y=15[{out}]"

    graph = ";".join(
        [
            title(left, "FLEX-1   /   Directed   /   AI character", "l"),
            title(
                "[1:v]null", "FlashHead Pro   /   Audio driven   /   AI character", "r"
            ),
            "[l][r]hstack[out]",
        ]
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(baseline),
            "-i",
            str(path),
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-map",
            "1:a",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path.parent / "compare.mp4"),
        ],
        check=True,
    )


def main():
    from mediapipe.tasks.python import BaseOptions, vision

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(LANDMARKER)),
        output_facial_transformation_matrixes=True,
    )
    with vision.FaceLandmarker.create_from_options(opts) as observer:
        for name in args.names:
            folder = ART / "flashhead" / name
            info = json.loads((folder / "run.json").read_text())
            clip = folder / "take.mp4"
            master = decode_audio(ART / SOURCES[info["voice"]][0])
            row = measure(clip, observer, square=True)
            if row["frames"] != info["frames"]:
                raise ValueError("Unexpected frame count")
            row["audio_offset_samples"] = int(
                correlate(decode_audio(clip), master).argmax() - len(master) + 1
            )
            times = np.array([c["service_ms"] for c in info["chunks"]])
            row["generated_frames_per_second"] = row["frames"] * 1000 / times.sum()
            row["first_group_ms"] = float(times[0])
            row["max_sampled_used_mib"] = max(c["used_mib"] for c in info["chunks"])
            (folder / "review.json").write_text(json.dumps(row, indent=2) + "\n")
            if info["voice"] == "b":
                comparison(clip, info["raster_size"])


if __name__ == "__main__":
    main()
