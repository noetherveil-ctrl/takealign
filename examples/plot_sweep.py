"""Plot the number of returned fits at each noise level in noise_sweep.csv."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from noise_sweep import LEVELS, N_PAIRS, SOURCES

base = Path(__file__).parent
with (base / "noise_sweep.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

paper, ink, muted, teal, coral = "#fcf8ee", "#122b36", "#485d64", "#00796f", "#c6442b"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink})
fig = plt.figure(figsize=(11, 5.2), facecolor=paper)
ax = fig.add_axes([0.09, 0.195, 0.86, 0.535], facecolor=paper)
fig.text(0.062, 0.89, "When the match disappears", weight="bold", size=22)
fig.text(
    0.064,
    0.807,
    f"Clock estimates returned out of {N_PAIRS} recording pairs",
    size=12,
    color=muted,
)
fig.text(0.945, 0.89, f"{len(rows)} trials", ha="right", color=teal, size=18, weight="bold")
fig.text(0.945, 0.807, "24 s per track", ha="right", color=muted, size=12)
ax.set_axisbelow(True)
ax.grid(axis="y", lw=0.8, color="#d8d8cb")
ax.axvline(0, color="#b6b5a9", linestyle=(0, (3, 4)), linewidth=1.3)
for source, name, color, marker, size in zip(
    SOURCES, ("White noise", "Other impacts"), (teal, coral), ("o", "s"), (8, 4), strict=True
):
    counts = []
    for db in LEVELS:
        group = [r for r in rows if r["source"] == source and int(r["snr_db"]) == db]
        if len(group) != N_PAIRS or len({r["seed"] for r in group}) != N_PAIRS:
            raise ValueError(f"Incomplete group: {source}, {db} dB")
        counts.append(sum(bool(r["fit_s"]) for r in group))
    ax.plot(
        LEVELS,
        counts,
        label=name,
        color=color,
        marker=marker,
        markersize=size,
        markeredgewidth=1.6,
        markerfacecolor=paper if source == "white" else color,
        linewidth=2,
    )
ax.set_xlim(min(LEVELS) - 1, max(LEVELS) + 1)
ax.set_ylim(-1.5, N_PAIRS + 1.5)
ax.set_xticks(range(min(LEVELS), max(LEVELS) + 1, 4))
ax.set_yticks(range(0, N_PAIRS + 1, 6))
ax.tick_params(colors=muted, length=0, pad=8, labelsize=10)
ax.spines[:].set_visible(False)
ax.legend(
    frameon=True,
    facecolor=paper,
    edgecolor="none",
    framealpha=1,
    loc="lower right",
    fontsize=11,
    labelcolor=ink,
    bbox_to_anchor=(1.0, 0.12),
)
fig.text(
    0.065,
    0.044,
    "Second track / added noise, dB     ·     Both tracks are synthetic",
    color=muted,
    size=10,
)
fig.text(0.945, 0.044, "TAKEALIGN", color=ink, weight="bold", ha="right", size=11)
fig.savefig(base / "noise_sweep.png", dpi=155, facecolor=paper)
