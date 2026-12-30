"""Match energy envelopes, refine on short waveform windows, then fit a clock."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.signal import butter, correlate, sosfilt

from .audio import Samples, convert_rate, validate

HZ = 8000
BLOCK = 80  # 10 ms per envelope sample
WINDOW = 200
MAX_DRIFT = 0.002
TOLERANCE = 0.0025


class AlignmentError(ValueError):
    """The recordings don't support a single reliable time mapping."""


@dataclass(frozen=True)
class Anchor:
    time_s: float
    lag_s: float
    correlation: float
    inlier: bool


@dataclass(frozen=True)
class Alignment:
    """moving_time = offset_s + reference_time * (1 + drift_ppm / 1e6)."""

    offset_s: float
    drift_ppm: float
    rms_ms: float
    windows: int
    anchors: tuple[Anchor, ...]

    def lag_at(self, t: float) -> float:
        return self.offset_s + t * self.drift_ppm * 1e-6


def _prepare(samples: Samples, rate: int) -> tuple[Samples, Samples]:
    validate(samples, rate)
    if len(samples) < 8 * rate:
        raise AlignmentError("use at least eight seconds per recording")
    if samples.ndim == 2:
        # Choosing one channel avoids cancellation on opposite-polarity stereo.
        samples = samples[:, np.argmax(np.std(samples, axis=0))]
    mono = convert_rate(samples.astype(np.float64, copy=False), rate, HZ)
    wave = sosfilt(butter(3, [95, 3200], btype="bandpass", fs=HZ, output="sos"), mono)
    rms = float(np.sqrt(np.mean(wave**2)))
    if rms < 1e-9:
        raise AlignmentError("silent recording")
    wave /= rms
    blocks = wave[: len(wave) // BLOCK * BLOCK].reshape(-1, BLOCK)
    energy = np.sqrt(np.mean(blocks**2, axis=1))
    return wave, np.log1p(20 * energy)


def _scores(needle: Samples, region: Samples) -> Samples:
    """Pearson correlation at every full overlap, using rolling sums for scale."""
    n = len(needle)
    x = needle - np.mean(needle)
    norm = np.linalg.norm(x)
    if norm < 1e-8:
        return np.zeros(len(region) - n + 1)
    sums = np.concatenate(([0.0], np.cumsum(region)))
    squares = np.concatenate(([0.0], np.cumsum(region * region)))
    variance = squares[n:] - squares[:-n] - (sums[n:] - sums[:-n]) ** 2 / n
    denom = np.sqrt(np.maximum(variance, 0.0)) * norm
    numerator = correlate(region, x, mode="valid")
    scores = np.divide(numerator, denom, out=np.zeros_like(denom), where=denom > 1e-7)
    return np.clip(scores, -1, 1)


def _refine(
    a: Samples, b: Samples, start: int, guess: int
) -> tuple[float, float, float] | None:
    # A two-second match can smear by 32 samples at 2000 ppm. Pick the
    # clearest short window inside it, keeping its own timestamp.
    pad, width = int(0.065 * HZ), int(0.25 * HZ)
    best = None
    for shift in (0.25, 0.875, 1.5):
        left = start + int(shift * HZ)
        lo = max(0, left + guess - pad)
        hi = min(len(b), left + guess + width + pad)
        if hi - lo < width:
            continue
        scores = np.abs(_scores(a[left : left + width], b[lo:hi]))
        k = int(np.argmax(scores))
        if scores[k] < 0.28:
            continue
        delta = 0.0
        if 0 < k < len(scores) - 1:
            lval, peak, rval = scores[k - 1 : k + 2]
            curvature = 2 * peak - lval - rval
            if curvature > 1e-9:
                delta = 0.5 * (rval - lval) / curvature
        anchor = ((left + width / 2) / HZ, (lo + k + delta - left) / HZ, float(scores[k]))
        if best is None or anchor[2] > best[2]:
            best = anchor
    return best


def _fit(points: Samples, count: int, duration: float, other: float) -> Alignment:
    if len(points) < 4:
        raise AlignmentError("too few unambiguous matches; check overlap and search range")
    x, y, correlation = points.T
    # Try widely separated pairs. Sampling at most 48 endpoints bounds the
    # work on long takes and keeps the result deterministic.
    ends = np.unique(np.linspace(0, len(x) - 1, min(len(x), 48)).astype(int))
    best_count = 0
    mask = np.zeros(len(x), dtype=bool)
    for i in ends:
        for j in ends:
            if x[j] - x[i] < 2:
                continue
            slope = (y[j] - y[i]) / (x[j] - x[i])
            if abs(slope) > MAX_DRIFT * 1.1:
                continue
            good = np.abs((y - y[i]) - slope * (x - x[i])) <= TOLERANCE
            n = int(good.sum())
            if n > best_count:
                best_count, mask = n, good
    for _ in range(4):
        if mask.sum() < max(4, ceil(0.65 * len(x))):
            raise AlignmentError("inconsistent delays; check for cuts or clock changes")
        matrix = np.column_stack((np.ones(mask.sum()), x[mask]))
        offset, slope = np.linalg.lstsq(matrix, y[mask], rcond=None)[0]
        errors = y - offset - slope * x
        updated = np.abs(errors) <= TOLERANCE
        if np.array_equal(updated, mask):
            break
        mask = updated
    else:
        raise AlignmentError("unstable fit")
    overlap = min(duration, (other - offset) / (1 + slope)) - max(0, -offset / (1 + slope))
    if abs(slope) > MAX_DRIFT:
        raise AlignmentError("clock drift exceeds 2000 ppm")
    if np.ptp(x[mask]) < max(3, overlap * 0.48):
        raise AlignmentError("matches cover too little of the overlap")
    rms_ms = float(np.sqrt(np.mean(errors[mask] ** 2)) * 1000)
    anchors = tuple(
        Anchor(float(t), float(lag), float(rho), bool(keep))
        for t, lag, rho, keep in zip(x, y, correlation, mask, strict=True)
    )
    return Alignment(float(offset), float(slope * 1e6), rms_ms, count, anchors)


def estimate(
    reference: Samples,
    ref_rate: int,
    moving: Samples,
    moving_rate: int,
    *,
    search_s: float = 15.0,
) -> Alignment:
    """Estimate relative timing from shared audio. Positive lag means later in moving."""
    if not 0 < search_s <= 3600:
        raise ValueError("search_s must be in (0, 3600]")
    a, ea = _prepare(reference, ref_rate)
    b, eb = _prepare(moving, moving_rate)
    starts = np.linspace(0, len(ea) - WINDOW, min(240, 1 + (len(ea) - WINDOW) // 100))
    points = []
    for start in starts.astype(int):
        radius = ceil(search_s * HZ / BLOCK + (start + WINDOW) * MAX_DRIFT)
        lo, hi = max(0, start - radius), min(len(eb), start + WINDOW + radius)
        if hi - lo < WINDOW:
            continue
        scores = _scores(ea[start : start + WINDOW], eb[lo:hi])
        peak = int(np.argmax(scores))
        # Repeated patterns can have several equally plausible matches.
        second = scores[np.abs(np.arange(len(scores)) - peak) > 20]
        if scores[peak] < 0.47 or scores[peak] - second.max(initial=-1) < 0.055:
            continue
        point = _refine(a, b, start * BLOCK, (lo + peak - start) * BLOCK)
        if point is not None:
            points.append(point)
    result = _fit(np.array(points), len(starts), len(a) / HZ, len(b) / HZ)
    if abs(result.offset_s) > search_s + 1 / HZ:
        raise AlignmentError("offset outside the search range")
    return result
