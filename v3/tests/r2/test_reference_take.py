import numpy as np
import pytest
import soundfile as sf

from v3.speech.reference_take import SELECTION, assemble


def test_reference_reel(tmp_path):
    for name, seed in SELECTION.items():
        sf.write(tmp_path / f"{name}_{seed}.wav", np.full(4800, 0.05), 48000)
    assemble(tmp_path)
    x, rate = sf.read(tmp_path / "audition.wav")
    assert rate == 48000
    assert len(x) == 4800 * 5 + 21600 * 4
    assert not x[4800:26400].any()
    assert 0 < x.max() < 1


@pytest.mark.parametrize("level,rate", [(0.0, 48000), (0.1, 24000)])
def test_invalid_take(tmp_path, level, rate):
    name, seed = next(iter(SELECTION.items()))
    sf.write(tmp_path / f"{name}_{seed}.wav", np.full(4800, level), rate)
    with pytest.raises(ValueError):
        assemble(tmp_path)
    assert not (tmp_path / "audition.wav").exists()
