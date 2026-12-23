"""Two diagnostics built only from audited Test B scores."""

import csv
import gzip
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .campaign import HERE

INK = "#1f3448"
OLD = "#b45824"
NEW = "#006d70"
GRAY = "#576c7e"


def draw():
    with gzip.open(HERE / "diagnostics.csv.gz", "rt") as f:
        data = list(csv.DictReader(f))
    rows = [q for q in data if q["case"] == "interacting" and q["mode"] == "change"]
    depths = [0, 1, 2, 4, 8, 16]
    x = np.arange(len(depths))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 4.7))
    fig.subplots_adjust(left=0.076, right=0.975, bottom=0.20, top=0.72, wspace=0.26)
    fig.text(
        0.025,
        0.895,
        "Wider context recovers nine-site interacting probes",
        fontsize=17,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.025,
        0.831,
        "Test B   •   V = 3, change mode   •   Nine seeded sequences, with nested depths",
        fontsize=10.4,
        color=GRAY,
    )
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#bbcad4")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e6ecef")
        ax.tick_params(colors=INK)
        ax.set_xticks(x, depths)
        ax.set_xlabel("Scrambling depth", color=INK)
    a.set_title(
        "A   Residual against the fitted target", loc="left", color=INK, weight="bold", fontsize=12, pad=11
    )
    b.set_title(
        "B   Signed action error before compression",
        loc="left",
        color=INK,
        weight="bold",
        fontsize=12,
        pad=11,
    )
    for axis, field in [(a, "training"), (b, "true_pre")]:
        for arm, label, c in [("joint", "Previous", OLD), ("sweep", "New", NEW)]:
            groups = [
                [float(q[field]) for q in rows if q["arm"] == arm and int(q["depth"]) == d]
                for d in depths
            ]
            assert all(len(g) == 9 for g in groups)
            axis.fill_between(
                x, list(map(min, groups)), list(map(max, groups)), alpha=0.13, color=c, linewidth=0
            )
            axis.plot(
                x, list(map(median, groups)), marker="o", lw=1.9, ms=4.8, color=c, label=label
            )
        axis.set_ylim(0, 0.0133)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        axis.axhline(0.01, color=GRAY, linestyle=(0, (4, 3)), lw=1)
    a.legend(loc="lower center", ncol=2, frameon=False, fontsize=9.2)
    fig.text(
        0.025,
        0.035,
        "Lines give medians, bands span the observed ranges. The dashed line marks 1%. Grades include cuts, guards and time limits.",
        fontsize=9.8,
        color=GRAY,
    )
    fig.savefig(HERE / "context.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw()
