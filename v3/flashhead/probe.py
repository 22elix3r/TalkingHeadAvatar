"""Local offline Pro trial. Retain native 25 Hz chunks and the original speech clock."""

import argparse
import hashlib
import json
import math
import subprocess
import time

import numpy as np
import torch
from scipy.signal import resample_poly

from v3.eval.probe_trace import export_events
from v3.motion.acoustic import load_wav_48k_mono

from .assets import CACHE, PINS, ROOT, check_models, pipeline_class

ART = ROOT / "artifacts"
PORTRAIT = ROOT / ".local/r1/banana01/master-720.png"
SOURCES = {
    "warm": (
        "reference_take/warm_77.wav",
        "5e433927519dc672d225d898ea21b9d5e7178a61ac109a37f7389a5150dabce0",
    ),
    "b": (
        "expressive_b/master.wav",
        "00d8b28e5d7bcc79a20c4e2cdbd2f1c98a3433e785f9d0ed4db5fc79bc3c8c88",
    ),
    "audition": (
        "reference_take/audition.wav",
        "62604d51a2a721b690db8b0385aa9b1a12db2a9ddd5640c57e58e9d6bfd7373f",
    ),
}
FPS = 25
TICK = 48000 // FPS
HISTORY = 8 * 16000
WINDOW = 33
OVERLAP = 5
FRESH = WINDOW - OVERLAP
STEP = FRESH * 16000 // FPS
BUDGET = 14080


def audio_windows(pcm):
    """One offline resample, eight seconds of history, only pad after EOF."""
    if pcm.ndim != 1 or not pcm.size or not np.isfinite(pcm).all():
        raise ValueError("Expect finite mono speech")
    audio = resample_poly(pcm.astype(np.float32), 1, 3)
    audio = np.pad(audio, (HISTORY - STEP, (-len(audio)) % STEP))
    count = math.ceil(len(pcm) / TICK)
    for i in range(0, count, FRESH):
        start = i * 640
        yield i, min(FRESH, count - i), audio[start : start + HISTORY]


def embed(pipe, audio):
    hidden = pipe.preprocess_audio(audio, sr=16000, fps=FPS)
    if hidden.shape != (200, 12, 768):
        raise ValueError(f"Unexpected wav2vec features {hidden.shape}")
    centers = torch.arange(200 - WINDOW, 200, device=hidden.device)[:, None]
    taps = torch.arange(-2, 3, device=hidden.device)
    return hidden[(centers + taps).clamp(0, 199)][None].contiguous()


def encoder_args(path, audio, count, size):
    return [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{size}x{size}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(audio),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-vf",
        "drawtext=text='AI Character (Local Research Demo)':fontsize=12:x=12:y=h-24:fontcolor=white:borderw=2:bordercolor=black@0.6,scale=out_color_matrix=bt709",
        "-colorspace",
        "bt709",
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        "-af",
        "apad",
        "-t",
        str(count / FPS),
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
        str(path),
    ]


def used_mib():
    free, total = torch.cuda.mem_get_info()
    return math.ceil((total - free) / 2**20)


def render(pipe, name, seed, size):
    rel, digest = SOURCES[name]
    audio = ART / rel
    if hashlib.sha256(audio.read_bytes()).hexdigest() != digest:
        raise ValueError("Wrong voice fixture")
    pcm, _ = load_wav_48k_mono(audio)
    count = math.ceil(len(pcm) / TICK)
    out = ART / "flashhead" / f"{name}_{seed}_{size}"
    out.mkdir(exist_ok=True, parents=True)
    run = f"pro-{time.time_ns()}"
    trace = out / "trace.jsonl"
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic_ns()
    pipe.prepare_params(
        str(PORTRAIT),
        (size, size),
        WINDOW,
        OVERLAP,
        4,
        seed=seed,
        shift=5,
        color_correction_strength=1.0,
        use_face_crop=False,
    )
    torch.cuda.synchronize()
    prepared = time.monotonic_ns()
    chunks = []
    with (
        subprocess.Popen(
            encoder_args(out / "take.mp4", audio, count, size), stdin=subprocess.PIPE
        ) as writer,
        trace.open("w") as events,
    ):
        for first, n, window in audio_windows(pcm):
            t0 = time.monotonic_ns()
            output = pipe.generate(embed(pipe, window))
            if (
                output.shape != (3, WINDOW, size, size)
                or not torch.isfinite(output).all()
            ):
                raise ValueError("Unexpected Pro output")
            frames = (
                ((output[:, OVERLAP : OVERLAP + n].permute(1, 2, 3, 0) + 1) * 127.5)
                .clamp(0, 255)
                .round()
                .byte()
                .contiguous()
                .cpu()
                .numpy()
            )
            end = time.monotonic_ns()
            del output
            details = dict(
                first=first, frames=n, service_ms=(end - t0) / 1e6, used_mib=used_mib()
            )
            if details["used_mib"] > BUDGET:
                raise RuntimeError("Exceeded total memory budget")
            chunks.append(details)
            print(name, seed, details, flush=True)
            writer.stdin.write(frames.tobytes())
            for i in range(first, first + n):
                # One synchronized completion for a group. Do not count a chunk's latency per frame.
                events.write(
                    json.dumps(
                        dict(
                            run=run,
                            session="flashhead-pro",
                            turn=0,
                            epoch=0,
                            seq=i,
                            event="frame_composed",
                            clock_id="host_monotonic",
                            monotonic_ns=end,
                            frame_id=i,
                            source_sample_start=i * TICK,
                            source_sample_end=(i + 1) * TICK,
                            media_pts=i * TICK,
                            rate_hz=48000,
                            service_ns=end - t0 if i == first else None,
                            outcome="ok",
                            synthetic_or_measured="measured",
                            evidence_class="offline_25hz_grouped_video",
                            character_revision="banana01-gemini-v1",
                            basis_revision="flashhead-pro-"
                            + PINS["models"]["pro"]["revision"][:12],
                            details=dict(
                                offline=True,
                                chunk_first=first,
                                chunk_frames=n,
                                voice=name,
                                seed=seed,
                            ),
                        )
                    )
                    + "\n"
                )
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("Encoder failed")
    export_events(trace, video_fps=FPS)
    report = dict(
        run=run,
        model="SoulX-FlashHead Pro",
        src=PINS["revision"],
        seed=seed,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        voice=name,
        audio_sha256=digest,
        frames=count,
        fps=FPS,
        raster_size=size,
        padded_samples=count * TICK - len(pcm),
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        prepare_ms=(prepared - start) / 1e6,
        render_and_mux_s=(time.monotonic_ns() - start) / 1e9,
        chunk_boundary="audio features through CPU RGB, excluding encode",
        chunks=chunks,
    )
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", nargs="+", choices=list(SOURCES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--size", type=int, choices=(512, 640, 720), default=512)
    args = parser.parse_args()
    if (
        hashlib.sha256(PORTRAIT.read_bytes()).hexdigest()
        != "f8439a5ad4d1db38f0e5a1363b2ee350152cf57dfda0202aba628ba3f8ced25c"
    ):
        raise ValueError("Unrecognized portrait")
    check_models()
    pipeline = pipeline_class()
    if torch.distributed.is_initialized():
        raise RuntimeError("Run in a single process")
    total = torch.cuda.get_device_properties(0).total_memory
    available = (BUDGET - used_mib() - 512) * 2**20
    if available <= 0:
        raise RuntimeError("Insufficient GPU headroom")
    torch.cuda.set_per_process_memory_fraction(min(1.0, available / total))
    pipe = pipeline(str(CACHE / "pro"), "pro", str(CACHE / "wav"), device="cuda")
    for name in args.take:
        for seed in args.seeds:
            render(pipe, name, seed, args.size)


if __name__ == "__main__":
    main()
