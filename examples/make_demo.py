"""Create two synthetic recordings with a known time mapping. No media downloads."""

from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt


def pair(
    duration=45,
    offset=1.375,
    drift=420.0,
    rate=16000,
    other_rate=22050,
    seed=51,
    interruption=True,
):
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * rate)) / rate
    # Irregular short bursts with a sharp attack, like objects hitting a workbench.
    source = np.zeros_like(t)
    for _ in range(int(duration * 4)):
        begin = rng.integers(0, len(t))
        shape = t[: min(rate // 2, len(t) - begin)]
        envelope = np.exp(-shape / rng.uniform(0.025, 0.12))
        burst = rng.normal(size=len(shape)) * envelope
        source[begin : begin + len(shape)] += rng.uniform(0.1, 0.9) * burst
    source = sosfilt(butter(3, 2050, fs=rate, output="sos"), source)
    source *= 0.8 / np.max(np.abs(source))
    ref = source + rng.normal(0, 0.002, size=len(t))
    clock = np.arange(int(duration * other_rate)) / other_rate
    true_time = (clock - offset) / (1 + drift * 1e-6)
    moving = np.interp(true_time, t, source, left=0, right=0)
    moving = 0.72 * moving + 0.12 * np.roll(moving, round(0.028 * other_rate))
    moving += rng.normal(0, 0.004, size=len(clock))
    if interruption:
        # A different sound masks part of the second microphone's signal.
        covered = (clock >= 18) & (clock < 23)
        moving[covered] = rng.normal(0, 0.08, size=int(covered.sum()))
    return ref, moving


if __name__ == "__main__":
    base = Path("out")
    base.mkdir(exist_ok=True)
    a, b = pair()
    for name, rate, samples in [("desk", 16000, a), ("phone", 22050, b)]:
        path = base / f"{name}.wav"
        with path.open("xb") as f:
            wavfile.write(f, rate, samples.astype(np.float32))
        print(path)
