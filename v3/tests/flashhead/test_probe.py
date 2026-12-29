import hashlib
import json

import numpy as np
import pytest
import torch

from v3.eval.probe_trace import export_events
from v3.flashhead.assets import verify
from v3.flashhead.probe import FRESH, HISTORY, STEP, TICK, audio_windows, embed


def test_current_frame_clock_is_still_default(tmp_path):
    path = tmp_path / "trace.jsonl"

    def row(i):
        return dict(
            run="test",
            session="test",
            turn=0,
            epoch=0,
            seq=i,
            event="frame_composed",
            clock_id="host_monotonic",
            monotonic_ns=1000,
            frame_id=i,
            source_sample_start=i * TICK,
            source_sample_end=(i + 1) * TICK,
            media_pts=i * TICK,
            rate_hz=48000,
            service_ns=25 if i == 0 else None,
            outcome="ok",
            synthetic_or_measured="synthetic",
            evidence_class="fixture",
            character_revision="test",
            basis_revision="test",
            details={},
        )

    path.write_text("".join(json.dumps(row(i)) + "\n" for i in range(2)))
    with pytest.raises(ValueError):
        export_events(path)
    out = export_events(path, video_fps=25)
    assert [json.loads(line)["media_pts"] for line in out.read_text().splitlines()] == [
        0,
        1920,
    ]
    with pytest.raises(ValueError):
        export_events(path, video_fps=24)


@pytest.mark.parametrize(
    ("samples", "counts"),
    [
        (1, [1]),
        (FRESH * TICK, [28]),
        (FRESH * TICK + 1, [28, 1]),
        (588800, [28] * 10 + [27]),
    ],
)
def test_source_windows_have_no_missing_tail_or_repeated_pictures(samples, counts):
    windows = list(audio_windows(np.ones(samples, dtype=np.float32)))
    assert [n for _, n, _ in windows] == counts
    for i, (frame, _, audio) in enumerate(windows):
        assert frame == i * FRESH
        assert audio.shape == (HISTORY,)
        if i == 0:
            assert not audio[:-STEP].any()
        else:
            np.testing.assert_array_equal(windows[i - 1][2][STEP:], audio[:-STEP])


def test_native_context_alignment():
    class Fixture:
        def preprocess_audio(self, audio, sr, fps):
            return torch.arange(200)[:, None, None].expand(200, 12, 768)

    result = embed(Fixture(), None)
    assert result.shape == (1, 33, 5, 12, 768)
    assert result[0, 5, :, 0, 0].tolist() == [170, 171, 172, 173, 174]
    assert result[0, -1, :, 0, 0].tolist() == [197, 198, 199, 199, 199]


def test_hashes_reject_incomplete_and_substituted_inputs(tmp_path):
    p = tmp_path / "fixture"
    pin = {"size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
    p.write_bytes(b"abc")
    verify(p, pin)
    for data in [b"aa", b"aba"]:
        p.write_bytes(data)
        with pytest.raises(ValueError):
            verify(p, pin)
