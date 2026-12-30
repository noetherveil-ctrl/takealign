"""Run after make_demo.py to reproduce the README figure."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from takealign import estimate, read_wav

ra, a = read_wav("out/desk.wav")
rb, b = read_wav("out/phone.wav")
fit = estimate(a, ra, b, rb)
times = np.array([p.time_s for p in fit.anchors if p.inlier])
lags = np.array([p.lag_s for p in fit.anchors if p.inlier]) * 1000
paper, ink, muted, teal, coral = "#fcf8ee", "#122b36", "#485d64", "#00796f", "#c6442b"

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "axes.labelcolor": ink})
fig = plt.figure(figsize=(11, 5.2), facecolor=paper)
ax = fig.add_axes([0.105, 0.18, 0.84, 0.55], facecolor=paper)
fig.text(0.065, 0.89, "Two clocks, one workbench", weight="bold", size=23)
fig.text(
    0.067,
    0.805,
    "Measured delay between the microphones  /  milliseconds",
    size=12,
    color=muted,
)
fig.text(
    0.945, 0.89, f"{fit.drift_ppm:+.1f} ppm", ha="right", color=teal, size=19, weight="bold"
)
fig.text(0.945, 0.805, f"{len(times)} matches", ha="right", color=muted, size=12)
xx = np.linspace(0, len(a) / ra, 100)
ax.set_axisbelow(True)
ax.grid(axis="y", lw=0.7, color="#d8d8cb")
ax.axvspan(18 - fit.offset_s, 23 - fit.offset_s, color="#eee5d5")
ax.text(19 - fit.offset_s + 1.5, 1393.2, "Noise", color=muted, ha="center", va="top", size=10)
ax.plot(xx, fit.lag_at(xx) * 1000, lw=2.4, color=teal)
ax.scatter(times, lags, color=paper, edgecolor=teal, linewidth=1.8, zorder=3, s=42)
ax.hlines(fit.offset_s * 1000, 0, 45, color=coral, linestyle=(0, (5, 3)), lw=1.8)
ax.text(43.8, 1376.0, "One fixed shift", ha="right", color=coral, fontsize=11)
ax.text(0.7, 1392.4, "Offset + drift", color=teal, size=12, weight="bold")
ax.set_xlim(0, 45)
ax.set_ylim(1373, 1395)
ax.set_yticks([1375, 1380, 1385, 1390, 1395])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g} s"))
ax.tick_params(colors=muted, length=0, pad=8, labelsize=10)
ax.spines[:].set_visible(False)
fig.text(
    0.066,
    0.046,
    "Synthetic audio   /   desk mic 16 kHz   +   phone 22.05 kHz",
    color=muted,
    size=10,
)
fig.text(0.945, 0.046, "TAKEALIGN", color=ink, weight="bold", ha="right", size=11)
fig.savefig(Path("examples") / "drift.png", dpi=155, facecolor=paper)
