"""Recreate the drift panels from the per-factor records and mesh summaries."""

import csv, gzip, json
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from .mesh import HERE, path

INK = "#162e44"
ORANGE = "#b65121"
TEAL = "#007568"
BLUE = "#485493"
GREY = "#667f92"
PALETTE = {"adaptive": ORANGE, "predict": BLUE, "joint": TEAL, "drift": GREY}
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bfd0d9",
        "font.size": 10,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    }
)


def draw():
    with (HERE / "mesh.csv").open() as f:
        summary = {(int(r["i"]), r["geometry"], r["arm"]): r for r in csv.DictReader(f)}
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.85))
    fig.subplots_adjust(left=0.083, right=0.972, bottom=0.094, top=0.834, hspace=0.55, wspace=0.25)
    fig.text(
        0.028, 0.941, "How signed errors build up along a trajectory", fontsize=19, weight="bold"
    )
    fig.text(
        0.028,
        0.896,
        "A–C   Seven sites, V = 4, T = 2.    D   Six unseen trajectories, matched 6/6.    All errors retain the sign of the root.",
        fontsize=11,
    )
    a, b, c, d = axs.flat
    for ax in axs.flat:
        ax.grid(axis="y", alpha=0.21)
        ax.set_axisbelow(True)
    a.set_title("A   Uncut replay and individual increments")
    b.set_title("B   Signed cross term in squared error")
    c.set_title("C   Refinement at fixed physical time")
    d.set_title("D   Accumulation relative to predictor alone")
    for arm, label in [
        ("adaptive", "Published"),
        ("predict", "Predictor only"),
        ("joint", "Joint"),
    ]:
        col = PALETTE[arm]
        seq = json.load(gzip.open(path(3, arm, "auto")))["sequence"]
        times = [r["time"] for r in seq]
        rss = np.sqrt(np.cumsum([r["inc"] ** 2 for r in seq]))
        uncut = [r["uncut"] for r in seq]
        cross = np.cumsum([r["cross"] for r in seq])
        a.plot(times, uncut, color=col, label=label, lw=2)
        a.plot(times, rss, color=col, ls="--", lw=1.25)
        b.plot(times, cross * 1000, color=col, lw=2, label=label)
        c.plot(
            range(3),
            [float(summary[i, "auto", arm]["continuous"]) for i in range(1, 4)],
            "o-",
            lw=2,
            color=col,
            label=label,
        )
    for ax in (a, b):
        ax.set_xlabel("Physical time")
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.text(
        0.015,
        0.94,
        "Solid    Uncut error\nDashed    Root-sum-square",
        transform=a.transAxes,
        va="top",
        fontsize=9,
    )
    b.set_ylabel(r"$10^3\,C(t)$")
    b.legend(frameon=False, loc="upper left", fontsize=9)
    c.plot(
        range(3),
        [float(summary[i, "auto", "joint"]["splitting"]) for i in range(1, 4)],
        "D--",
        color=GREY,
        label="Splitting",
    )
    c.axhline(0.01, color=INK, lw=1, ls=":")
    c.set_xticks(range(3), [".05", ".025", ".0125"])
    c.set_xlabel("Step ceiling")
    c.set_ylabel("Endpoint error vs continuous root")
    c.set_ylim(0, 0.073)
    c.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    c.legend(frameon=False, loc="center", fontsize=8.5, ncol=2)
    ids = range(10, 16)
    p = np.arange(6)
    for offset, (k, col, lab) in enumerate(
        [
            ("rss_inc", GREY, "Root-sum-square"),
            ("uncut", BLUE, "Uncut error"),
            ("split", TEAL, "After cuts"),
        ]
    ):
        vals = [
            float(summary[i, "fixed", "joint"][k]) / float(summary[i, "fixed", "predict"][k])
            for i in ids
        ]
        d.scatter(
            p + (offset - 1) * 0.17, vals, c=col, label=lab, s=42, marker=("o", "s", "D")[offset]
        )
    d.axhline(1, color=INK, ls=":", lw=1)
    d.set_xticks(p, [summary[i, "fixed", "joint"]["V"] for i in ids])
    d.set_ylim(0.61, 1.18)
    d.set_ylabel("Joint / predictor only")
    d.set_xlabel("Interaction V, with T varying by case")
    d.legend(
        loc="lower center", frameon=False, ncol=3, fontsize=8, columnspacing=1.1, handletextpad=0.3
    )
    fig.savefig(HERE / "drift.png", dpi=156)
    plt.close(fig)


if __name__ == "__main__":
    draw()
