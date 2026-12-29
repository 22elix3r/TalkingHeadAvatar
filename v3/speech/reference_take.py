"""Offline paired-voice audition. Reference and output stay in ignored storage."""

import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf

from v3.speech.audition import (
    _cosine_similarity,
    _extract_speaker_embedding,
    _seed_native_rng,
)
from v3.speech.dots import (
    DOTS_DEFAULT_LOCAL_MODEL,
    DOTS_DEFAULT_LOCAL_SOURCE,
    DotsNativeBackend,
)

LINES = {
    "warm": "Hey, there you are. It's really good to see you.",
    "amused": "Wait, you actually wore that to the interview? Oh, I wish I'd seen his face!",
    "hesitant": "I thought I was ready, but... I don't know. Maybe I need another day.",
    "concerned": "Oh, hey. You sound a little off. Are you okay?",
    "excited": "You got it? You got the job! Oh, I'm so happy for you!",
}


# Listening selections for this audition. Keep the unmodified files for comparison.
SELECTION = {"warm": 77, "amused": 42, "hesitant": 121, "concerned": 77, "excited": 121}


def assemble(root: Path) -> None:
    """Join at 48 kHz with one gain per line and no pitch or tempo edits."""
    chunks = []
    for name, seed in SELECTION.items():
        pcm, rate = sf.read(root / f"{name}_{seed}.wav")
        if rate != 48000 or pcm.ndim != 1 or not np.isfinite(pcm).all():
            raise ValueError(f"Invalid take for {name}")
        active = np.flatnonzero(np.abs(pcm) > 0.01)
        if not active.size:
            raise ValueError(f"Silent take for {name}")
        pcm = pcm[max(0, active[0] - 5760) : active[-1] + 9600]
        gain = min(0.095 / np.sqrt(np.mean(pcm**2)), 0.94 / np.max(np.abs(pcm)))
        if chunks:
            chunks.append(np.zeros(21600))
        chunks.append(pcm * gain)
    sf.write(root / "audition.wav", np.concatenate(chunks), 48000, subtype="PCM_16")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("transcript", type=Path)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--end", type=float)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 77, 121])
    p.add_argument("--run", required=True, help="New local audition folder name")
    args = p.parse_args()
    if not args.run.isidentifier():
        p.error("Use a simple run identifier")
    root = Path("v3/artifacts/reference_take") / args.run
    root.mkdir(parents=True, exist_ok=False)
    prompt = root / "prompt.wav"
    src, sr = sf.read(args.reference, dtype="float32")
    end = len(src) if args.end is None else round(args.end * sr)
    start = round(args.start * sr)
    if src.ndim != 1 or not 0 <= start < end <= len(src) or not np.isfinite(src).all():
        p.error("Expected a finite mono reference and valid trim interval")
    text = args.transcript.read_text().strip()
    if not text:
        p.error("Empty transcript")
    sf.write(prompt, src[start:end], sr)
    backend = DotsNativeBackend(
        DOTS_DEFAULT_LOCAL_MODEL, dots_src_dir=DOTS_DEFAULT_LOCAL_SOURCE
    )
    emb = _extract_speaker_embedding(backend, prompt)
    metrics = {}
    for seed in args.seeds:
        for name, line in LINES.items():
            _seed_native_rng(seed)
            out = backend.runtime.generate(
                text=line,
                prompt_audio_path=str(prompt),
                prompt_text=text,
                template_name="tts",
                speaker_scale=1.5,
            )
            x = out["audio"].detach().float().cpu().squeeze().numpy()
            rate = int(out["sample_rate"])
            if x.ndim != 1 or not np.isfinite(x).all() or not x.size:
                raise ValueError(name)
            file = root / f"{name}_{seed}.wav"
            sf.write(file, x / max(1, float(np.max(np.abs(x))) / 0.97), rate)
            metrics[file.name] = dict(
                seconds=len(x) / rate,
                cosine=_cosine_similarity(
                    emb, _extract_speaker_embedding(backend, file)
                ),
            )
            print(file.name, metrics[file.name], flush=True)
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if set(SELECTION.values()).issubset(args.seeds):
        assemble(root)


if __name__ == "__main__":
    main()
