import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from . import align_audio, estimate, read_wav


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Match the clocks of two WAV recordings.")
    parser.add_argument("reference", type=Path)
    parser.add_argument("moving", type=Path)
    parser.add_argument("--search", type=float, default=15, help="maximum initial offset in s")
    parser.add_argument(
        "--write", type=Path, metavar="ALIGNED.wav", help="render aligned audio"
    )
    parser.add_argument("--json", action="store_true", help="print fit and anchors as JSON")
    args = parser.parse_args(argv)
    try:
        if args.write and args.write.exists():
            raise ValueError(f"won't overwrite {args.write}")
        ra, a = read_wav(args.reference)
        rb, b = read_wav(args.moving)
        fit = estimate(a, ra, b, rb, search_s=args.search)
        if args.write:
            aligned = align_audio(
                b, rb, ra, len(a), offset_s=fit.offset_s, drift_ppm=fit.drift_ppm
            )
            with args.write.open("xb") as output:
                wavfile.write(output, ra, aligned.astype(np.float32))
        if args.json:
            print(json.dumps(asdict(fit), indent=2, allow_nan=False))
        else:
            print(f"Offset at start    {fit.offset_s:+.6f} s")
            print(f"Clock drift        {fit.drift_ppm:+.2f} ppm")
            print(f"Offset at end      {fit.lag_at(len(a) / ra):+.6f} s")
            used = sum(p.inlier for p in fit.anchors)
            print(f"Matched windows    {len(fit.anchors)}/{fit.windows} ({used} used)")
            print(f"Timing residual    {fit.rms_ms:.3f} ms RMS")
    except (ValueError, OSError, EOFError) as error:
        print(f"takealign: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
