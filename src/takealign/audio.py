"""WAV I/O and rendering. All internal samples are floats, time is in seconds."""

from math import gcd
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.io import wavfile
from scipy.ndimage import map_coordinates, spline_filter1d
from scipy.signal import resample_poly

Samples = NDArray[np.float64]


def validate(data: Samples, rate: int) -> None:
    if not isinstance(rate, (int, np.integer)) or not 4000 <= rate <= 384000:
        raise ValueError("sample rate must be between 4000 and 384000 Hz")
    if data.ndim not in (1, 2) or not data.size or not np.isfinite(data).all():
        raise ValueError("expected nonempty finite mono or multichannel audio")


def read_wav(path: str | Path) -> tuple[int, Samples]:
    rate, raw = wavfile.read(path)
    data = raw.astype(np.float64)
    if raw.dtype == np.uint8:
        data = (data - 128) / 128
    elif raw.dtype.kind == "i":
        data /= float(1 << (8 * raw.dtype.itemsize - 1))
    elif raw.dtype.kind != "f":
        raise ValueError(f"unsupported WAV encoding: {raw.dtype}")
    validate(data, rate)
    return rate, data


def convert_rate(data: Samples, source: int, target: int) -> Samples:
    if source == target:
        return data
    factor = gcd(source, target)
    return resample_poly(data, target // factor, source // factor, axis=0)


def align_audio(
    moving: Samples,
    moving_rate: int,
    ref_rate: int,
    ref_length: int,
    *,
    offset_s: float,
    drift_ppm: float,
) -> Samples:
    """Sample the moving recording on the reference clock, zeroing missing audio."""
    validate(moving, moving_rate)
    if not isinstance(ref_rate, (int, np.integer)) or not 4000 <= ref_rate <= 384000:
        raise ValueError("invalid reference sample rate")
    if ref_length <= 0 or not np.isfinite(offset_s) or not abs(drift_ppm) <= 2000:
        raise ValueError("invalid time mapping")
    data = convert_rate(moving, moving_rate, ref_rate)
    mono = data.ndim == 1
    channels = data[:, None] if mono else data
    out = np.empty((ref_length, channels.shape[1]), dtype=np.float64)
    for ch in range(channels.shape[1]):
        coeff = spline_filter1d(channels[:, ch], order=3, mode="mirror")
        for start in range(0, ref_length, 262144):
            stop = min(start + 262144, ref_length)
            pos = np.arange(start, stop) * (1 + drift_ppm * 1e-6) + offset_s * ref_rate
            out[start:stop, ch] = map_coordinates(
                coeff, [pos], order=3, mode="constant", cval=0.0, prefilter=False
            )
    return out[:, 0] if mono else out
