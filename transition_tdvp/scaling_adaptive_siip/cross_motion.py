"""Active coordinates and iterations along the interacting product trajectory."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

from ..adaptive_spatial_siip.crossing_audit import read, TIMES, TC
from .cross import ROOT, folder

DARK = "#172F42"
BLUE = "#215FAD"
GREY = "#73859A"
ORANGE = "#A74C0B"
TEAL = "#007F78"


def rows(path):
    calls = read(path, "calls.csv.gz")
    a = [r for r in read(path, "steps.csv.gz") if r["phase"] == "A"]
    b = [[r for r in calls if r["phase_id"] == "B" and r["time_id"] == t] for t in TIMES]
    return a, b


def series(base, candidate):
    aa, ab = rows(base)
    ca, cb = rows(candidate)
    q = read(candidate, "forces.csv.gz")
    stages = [r for r in q if r["k"] < 0]
    start = 0
    ax, ay = [], []
    for r in ca[1:]:
        end = int(r["forces"])
        group = stages[start:end]
        if group:
            ax.append(r["t"])
            ay.append([s["active"] for s in group])
            start = end
    assert start == len(stages)
    by = [[s["active"] for s in q if s["clock"] == t and s["k"] >= 0] for t in TIMES]
    return (np.array(ax), ay), by, [(aa, ab, GREY, "Baseline"), (ca, cb, BLUE, "Candidate")]


def plot(base, candidate, target):
    (x, y), groups, both = series(base, candidate)
    idx = np.arange(12)
    with plt.rc_context(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.labelcolor": DARK,
            "text.color": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
        }
    ):
        fig, ax = plt.subplots(2, 2, figsize=(11.25, 6.65), sharex="col")
        fig.subplots_adjust(left=0.09, right=0.98, top=0.81, bottom=0.21, wspace=0.21, hspace=0.26)
        fig.text(
            0.09,
            0.933,
            "Projected solves through the interacting crossing",
            weight="bold",
            fontsize=17,
        )
        fig.text(
            0.09,
            0.885,
            "Nine spins  ·  V = 0.5  ·  One continuous spin trajectory and 12 independent bath reconstructions",
            fontsize=11,
        )
        ax[0, 0].set_title("A    Spin evolution", loc="left", weight="bold")
        ax[0, 1].set_title("B    Fresh bath layers", loc="left", weight="bold")
        f = FuncFormatter(lambda v, pos: "0" if not v else f"{v / 1000:g}k")
        for row in ax:
            for a in row:
                a.set_axisbelow(True)
                a.grid(axis="y", color="#DFE5EB")
                a.tick_params(length=0, pad=4, labelsize=9)
            row[0].axvline(TC, color=ORANGE, lw=0.8, ls="--")
            row[1].axvline(6, color=ORANGE, lw=0.8, ls="--")
        for a, xx, yy in ((ax[0, 0], x, y), (ax[0, 1], idx, groups)):
            guard = np.array([[min(v), np.median(v), max(v)] for v in yy])
            a.fill_between(xx, guard[:, 0], guard[:, 2], color=TEAL, alpha=0.14, label="Range")
            a.plot(xx, guard[:, 1], marker=".", color=TEAL, label="Median")
            a.set_ylim(0, max(100000, guard[:, 2].max() * 1.1))
            a.yaxis.set_major_locator(MultipleLocator(25000))
            a.yaxis.set_major_formatter(f)
        ax[0, 0].set_ylabel("Active coordinates")
        ax[0, 1].legend(frameon=False, loc="upper left", fontsize=9)
        for j, (a, b, color, name) in enumerate(both):
            ax[1, 0].plot(
                [v["t"] for v in a],
                [v["iterations"] or 0 for v in a],
                color=color,
                lw=2.3 if not j else 1.5,
                label=name,
                ls="-" if not j else "--",
            )
            ax[1, 1].bar(
                idx - 0.18 + j * 0.36,
                [sum(v["iterations"] for v in group) for group in b],
                width=0.36,
                color=color,
                label=name,
            )
        ax[1, 0].set_ylim(bottom=0)
        ax[1, 1].set_ylim(0, ax[1, 1].get_ylim()[1] * 1.2)
        ax[1, 0].set_ylabel("Cumulative iterations")
        ax[1, 1].set_ylabel("Iterations per layer")
        ax[1, 0].set_xlim(0, 1.2)
        ax[1, 0].set_xlabel("Physical time")
        ax[1, 0].legend(frameon=False, fontsize=9, loc="upper left")
        ax[1, 1].set_xticks(
            idx,
            [
                ".001",
                ".01",
                ".2",
                "c−.1",
                "c−.01",
                "c−.001",
                "c",
                "c+.001",
                "c+.01",
                "c+.1",
                "1",
                "1.2",
            ],
            rotation=38,
        )
        ax[1, 1].set_xlim(-0.6, 11.6)
        ax[1, 1].legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
        fig.text(
            0.09,
            0.075,
            "Top panels show candidate frame sizes across all coupled corrections, grouped by accepted step (A) or clock (B).",
            fontsize=9,
        )
        fig.text(
            0.09,
            0.044,
            "The dashed vertical lines mark c = ln 2. B clocks use equal spacing. Iterations include rejected stages.",
            fontsize=9,
        )
        fig.savefig(target, dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--extended", action="store_true", default=(ROOT / "cross_base" / "extended").is_dir()
    )
    extra = "extended" if p.parse_args().extended else ""
    paths = [
        folder(ROOT / name / extra, "primary_9_0.5") for name in ("cross_base", "cross_candidate")
    ]
    plot(*paths, ROOT / "cross_motion.png")
