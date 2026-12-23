"""Plot accepted trajectories and the first failing stage, using saved jobs only."""

from collections import Counter
import csv
import gzip
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from .audit import DATA, read

TEAL = "#007568"
ORANGE = "#b65121"
BLUE = "#485493"
GREY = "#7f929d"
INK = "#162e44"


def draw(folder=DATA):
    plt.rcParams.update(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b4c3ca",
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 11,
        }
    )
    with (folder.parent / "totals.csv").open() as f:
        totals = list(csv.DictReader(f))
    with gzip.open(folder.parent / "scores.csv.gz", "rt") as f:
        scores = list(csv.DictReader(f))
    fig, axs = plt.subplots(2, 2, figsize=(12.2, 8.4))
    fig.subplots_adjust(left=0.079, right=0.962, bottom=0.118, top=0.829, wspace=0.32, hspace=0.6)
    fig.text(
        0.026,
        0.94,
        "Connected Test A    /    Spin histories and full branches",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.026,
        0.899,
        "The two lifts share the refined time grid in A–C. Ranked S-II-P evolves in continuous time.",
        fontsize=11,
    )
    for ax in axs.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.21)
    for ax, i, label in zip(axs[0], (2, 5), ("A", "B")):
        for arm, name, col in (
            ("joint_refined", "Previous", ORANGE),
            ("sweep_refined", "Sweep", TEAL),
            ("ranked", "Ranked", BLUE),
        ):
            job = read(folder, i, arm)
            r = [s for s in job["A"] if s["op"] == "A"]
            ax.plot(
                [s["t"] for s in r],
                [s["error"] for s in r],
                color=col,
                label=name,
                lw=2.0,
                zorder=3,
            )
            if arm == "sweep_refined":
                gates = [s for s in job["A"] if s["op"] != "A"]
                ax.plot(
                    [s["t"] for s in gates],
                    [s["error"] for s in gates],
                    color=TEAL,
                    alpha=0.46,
                    lw=1,
                    label="Split prefixes",
                )
        ax.axhline(0.01, ls="--", lw=1.2, c=INK)
        ax.text(1.98, 0.0103, "1%", ha="right", size=9)
        ax.set_title(f"{label}   Signed spin error,  N = {job['n']},  V = 4")
        ax.set_xlim(0, 2)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Physical time")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=8)
    c, d = axs[1]
    c.set_title("C   Squared error contributions,  N = 7,  V = 4")
    labels = ["Mixes", "Coherent", "Sum"]
    values = {}
    for arm in ("joint_refined", "sweep_refined"):
        job = next(r for r in totals if int(r["n"]) == 7 and float(r["V"]) == 4 and r["arm"] == arm)
        values[arm] = [
            np.array([float(job[k + "_" + name]) for name in ("action_sq", "cross", "cut")])
            for k in ("mix", "coherent")
        ]
    vals = values["sweep_refined"]
    act, cross, cut = 1000 * np.array([*vals, vals[0] + vals[1]]).T
    x = np.arange(3)
    c.bar(x - 0.25, act, width=0.24, color=BLUE, label="Action squared")
    c.bar(x, cross, width=0.24, color=TEAL, label="Cross term")
    c.bar(x + 0.25, act + cross + cut, width=0.24, color=ORANGE, label="Net incl. cut")
    c.axhline(0, c=INK, lw=0.7)
    c.set_xticks(x, labels)
    c.set_ylabel("Sweep,  × 10⁻³")
    c.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
    d.set_title("D   First failure among 184 branches")
    series = [
        ("joint", "Prev. .05"),
        ("sweep", "Sweep .05"),
        ("joint_refined", "Prev. refined"),
        ("sweep_refined", "Sweep refined"),
        ("ranked", "Ranked"),
    ]
    y = np.arange(len(series))
    offset = np.zeros_like(y)
    events = [Counter(r["first"] or "pass" for r in scores if r["arm"] == a) for a, _ in series]
    for kind, text, col in (
        ("pass", "Pass", TEAL),
        ("A", "Spin", ORANGE),
        ("B", "Bath", BLUE),
        ("P", "Probe", GREY),
    ):
        size = np.array([a[kind] for a in events])
        d.barh(y, size, left=offset, color=col, height=0.68, label=text)
        if kind == "pass":
            for x0, y0 in zip(size, y):
                d.text(
                    x0 - 4,
                    y0,
                    str(x0),
                    ha="right",
                    va="center",
                    color="white",
                    weight="bold",
                    fontsize=9,
                )
        offset += size
    d.set_yticks(y, [s for _, s in series])
    d.invert_yaxis()
    d.set_xlim(0, 184)
    d.set_xticks([0, 40, 80, 120, 160, 184])
    d.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
    fig.savefig(folder.parent / "connected.png", dpi=158)
    plt.close(fig)


if __name__ == "__main__":
    draw()
