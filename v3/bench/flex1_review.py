"""Compare three fixed 720p FLEX-1 motion probes against the same B master."""

import json
import subprocess

import numpy as np
from scipy.signal import correlate

from v3.bench.performance_review import LANDMARKER, decode_audio, measure
from v3.flex1.call_probe import AUDIO, OUT


def main():
    from mediapipe.tasks.python import BaseOptions, vision

    master = decode_audio(AUDIO)
    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(LANDMARKER)),
        output_facial_transformation_matrixes=True,
    )
    report = {}
    with vision.FaceLandmarker.create_from_options(opts) as observer:
        for mode in ("baseline", "directed", "detail"):
            path = OUT / mode / "take.mp4"
            row = measure(path, observer)
            traces = [
                json.loads(line)
                for line in (path.parent / "trace.jsonl").read_text().splitlines()
            ]
            if row["frames"] != 368 or len(traces) != 368:
                raise ValueError(f"Incomplete {mode} take")
            row["compose_ms_p95"] = float(
                np.percentile([x["service_ns"] for x in traces], 95) / 1e6
            )
            row["audio_offset_samples"] = int(
                correlate(decode_audio(path), master).argmax() - len(master) + 1
            )
            report[mode] = row
    (OUT / "review.json").write_text(json.dumps(report, indent=2))

    panels = [
        f"[{i}:v]crop=640:664:320:0,pad=640:720:0:56:0x15191e,drawtext=text='{label}':x=25:y=18:fontsize=19:fontcolor=white[v{i}]"
        for i, label in enumerate(
            (
                "FLEX-1    /    Original direction    /    AI character",
                "FLEX-1    /    Revised direction + detail    /    AI character",
            )
        )
    ]
    graph = ";".join([*panels, "[v0][v1]hstack[out]"])
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(OUT / "baseline/take.mp4"),
            "-i",
            str(OUT / "detail/take.mp4"),
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-map",
            "0:a",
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
            str(OUT / "compare.mp4"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
