"""How often is it better to decline a match? Print one CSV row per trial."""

import argparse
import csv
from pathlib import Path

import numpy as np
from make_demo import pair

from takealign import AlignmentError, estimate

DURATION = 24
REF_RATE = 16_000
MOVING_RATE = 22_050
LEVELS = range(-24, 13, 2)
SOURCES = ("white", "impacts")
N_PAIRS = 24


def rms(x):
    return np.sqrt(np.mean(x**2))


def trials():
    for seed in range(100, 100 + N_PAIRS):
        rng = np.random.default_rng(30_000 + seed)
        offset = round(rng.uniform(-3, 3), 5)
        drift = round(rng.uniform(-750, 750), 2)
        a, b = pair(
            DURATION,
            offset,
            drift,
            REF_RATE,
            MOVING_RATE,
            seed=seed,
            interruption=False,
        )
        # Mix a separate sequence of impacts into the second microphone only.
        interference, _ = pair(DURATION, rate=MOVING_RATE, seed=seed + 9000, interruption=False)
        scale = 1 + drift * 1e-6
        start = max(0.0, -offset / scale)
        end = min(DURATION, (DURATION - offset) / scale)
        for name, noise in zip(
            SOURCES, (rng.standard_normal(len(b)), interference), strict=True
        ):
            # Reuse the same noise across levels. Match RMS over the full take
            # before filtering, including the echo and background in b.
            noise *= rms(b) / rms(noise)
            for db in LEVELS:
                row = (seed, offset, drift, name, db)
                try:
                    fit = estimate(a, REF_RATE, b + 10 ** (-db / 20) * noise, MOVING_RATE)
                except AlignmentError as exc:
                    yield (*row, "", "", "", str(exc))
                    continue
                # The difference between two affine mappings is affine. The largest
                # absolute error on the shared time range is at one of the endpoints.
                error = max(
                    abs(fit.lag_at(t) - (offset + t * drift * 1e-6)) for t in (start, end)
                )
                yield (
                    *row,
                    f"{fit.offset_s:.8f}",
                    f"{fit.drift_ppm:.3f}",
                    f"{1000 * error:.5f}",
                    "",
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="a new CSV file")
    output = parser.parse_args().output
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "seed",
                "offset_s",
                "drift_ppm",
                "source",
                "snr_db",
                "fit_s",
                "fit_ppm",
                "max_error_ms",
                "refusal",
            )
        )
        counts = {(name, db): [0, 0, 0] for name in SOURCES for db in LEVELS}
        for row in trials():
            writer.writerow(row)
            bucket = 2 if row[-1] else int(float(row[-2]) > 1)
            counts[row[3:5]][bucket] += 1
    print("Noise       SNR       <=1 ms      >1 ms   declined")
    for (name, db), (within, outside, skipped) in counts.items():
        print(f"{name:9} {db:+3} dB {within:9} {outside:10} {skipped:10}")


if __name__ == "__main__":
    main()
