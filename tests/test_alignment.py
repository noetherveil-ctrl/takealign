import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from takealign import AlignmentError, align_audio, estimate, read_wav
from takealign.align import _fit
from takealign.cli import main

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from make_demo import pair


@pytest.mark.parametrize(
    "offset,ppm,rate,other_rate",
    [
        (1.375, 420, 16000, 22050),
        (-2.345, -275, 44100, 48000),
        (0, 0, 8000, 8000),
        (0.235, 1100, 11025, 16000),
        (-0.1234, 83, 16000, 16000),
    ],
)
def test_known_clocks(offset, ppm, rate, other_rate):
    a, b = pair(32, offset, ppm, rate, other_rate)
    fit = estimate(a, rate, -b, other_rate)
    assert fit.offset_s == pytest.approx(offset, abs=0.0004)
    assert fit.drift_ppm == pytest.approx(ppm, abs=18)
    assert fit.rms_ms < 0.6
    assert fit.lag_at(30) == pytest.approx(offset + 30e-6 * ppm, abs=0.0004)


def test_render_and_preserve_channels():
    a, b = pair(23, interruption=False)
    stereo = np.column_stack([b, -b])
    fit = estimate(a, 16000, stereo, 22050)
    out = align_audio(
        stereo, 22050, 16000, len(a), offset_s=fit.offset_s, drift_ppm=fit.drift_ppm
    )
    assert out.shape == (len(a), 2)
    assert np.allclose(out[:, 0], -out[:, 1])
    assert (out[-16000:] == 0).all()
    for s in [1, 10, 20]:
        piece = slice(16000 * s, 16000 * (s + 1))
        assert np.corrcoef(a[piece], out[piece, 0])[0, 1] > 0.9


def test_silent_short_and_unrelated():
    rng = np.random.default_rng(335)
    noise = rng.normal(size=100000)
    for b in (noise[:500], np.zeros_like(noise), rng.normal(size=len(noise))):
        with pytest.raises(AlignmentError):
            estimate(noise, 8000, b, 8000)
    with pytest.raises(ValueError):
        estimate(noise, 8000, noise, 8000, search_s=-1)


def test_repeating_identical_blocks_are_ambiguous():
    block = np.random.default_rng(8).normal(size=8000)
    signal = np.tile(block, 16)
    with pytest.raises(AlignmentError):
        estimate(signal, 8000, signal, 8000)


def test_reject_jump_between_takes():
    a, b = pair(40, interruption=False)
    b[len(b) // 2 :] = np.roll(b[len(b) // 2 :], 6000)
    with pytest.raises(AlignmentError):
        estimate(a, 16000, b, 22050)


def test_robust_fit_discards_a_spurious_match():
    x = np.arange(1, 20, dtype=float)
    lag = 0.04 - x * 0.000123
    lag[3] += 0.4
    fit = _fit(np.column_stack([x, lag, np.ones_like(x)]), 20, 20, 20)
    assert fit.drift_ppm == pytest.approx(-123.0)
    assert not fit.anchors[3].inlier
    assert sum(a.inlier for a in fit.anchors) == 18


def test_wav_cli_json_and_exclusive_output(tmp_path, capsys):
    a, b = pair(16)
    ref, mov, out = [tmp_path / f"{name}.wav" for name in ("a", "b", "out")]
    wavfile.write(ref, 16000, (a * 30000).astype(np.int16))
    wavfile.write(mov, 22050, b.astype(np.float32))
    args = [str(ref), str(mov), "--json", "--write", str(out)]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["offset_s"] == pytest.approx(1.375, abs=0.001)
    rate, data = read_wav(out)
    assert rate == 16000 and len(data) == len(a)
    original = out.read_bytes()
    assert main(args) == 2
    assert out.read_bytes() == original
    assert "overwrite" in capsys.readouterr().err


def test_uint8_and_invalid_float(tmp_path):
    path = tmp_path / "mono.wav"
    wavfile.write(path, 8000, np.array([0, 128, 255], dtype=np.uint8))
    assert read_wav(path)[1].tolist() == [-1, 0, 127 / 128]
    wavfile.write(path, 8000, np.array([np.nan]))
    with pytest.raises(ValueError):
        read_wav(path)
