"""Plot observed global root errors and tested widths from the local pump runs."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, PercentFormatter

OUT = Path(__file__).parent / "results" / "local_pump"


def main():
    with (OUT / "summary.csv").open() as stream:
        angles = [
            row for row in csv.DictReader(stream)
            if row["method"] == "angle" and row["substeps"] == "1"
            and row["padding"] == "2" and row["dt"] == "0.25"
        ]
    with (OUT / "widths.csv").open() as stream:
        widths = [
            row for row in csv.DictReader(stream)
            if row["passed"] == "True" and row["target"] == "0.01"
        ]
    ink = "#152f43"
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#b8c3cc", "text.color": ink, "axes.labelcolor": ink,
        "xtick.color": ink, "ytick.color": ink, "axes.titleweight": "bold",
    })
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6))
    fig.subplots_adjust(left=0.067, right=0.98, wspace=0.29, top=0.73, bottom=0.18)
    fig.text(0.022, 0.905, "Local unitary lifts of the fermion pump", weight="bold", size=17)
    fig.text(0.022, 0.835, "Vacuum preparation   /   Open chain   /   Global signed-root distance at 38 times through t = 8", size=10)
    a, b, c = axes
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8eb", linewidth=0.8)
        ax.tick_params(length=0, pad=6)
    for ax in (a, b):
        ax.set_yscale("log")
        ax.set_ylim(0.0008, 2)
        ax.yaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.1, 1]))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.axhline(0.01, color="#576571", ls=(0, (3, 3)), lw=1.25)
    a.set_ylabel("Peak error")
    a.set_xlabel("Rotation range r")
    a.set_xticks(range(1, 10))
    a.set_title("Time evolution at 64 sites", loc="left", pad=13)
    for ax in (b, c):
        ax.set_xscale("log", base=2)
        ax.set_xticks([32, 64, 128, 256], ["32", "64", "128", "256"])
        ax.set_xlim(26, 309)
        ax.set_xlabel("Sites")
    b.set_title("Time evolution at r = 6", loc="left", pad=13)
    c.set_title("Preparation width for 1%", loc="left", pad=13)
    c.set_ylim(-4, 190)
    c.set_yticks([0, 40, 80, 120, 160])
    handles = []
    for gamma, color, mark, name in (
        ("0.0", "#bc512a", "s", "Original  γ = 0"),
        ("1.0", "#006f76", "o", "Onsite gain  γ = 1"),
    ):
        style = dict(color=color, marker=mark, lw=2.2, ms=5.3)
        handles.append(Line2D([], [], label=name, **style))
        for ax, data, x, y, key, value in (
            (a, angles, "width", "peak", "n", "64"),
            (b, angles, "n", "peak", "width", "6"),
            (c, widths, "n", "width", "gamma", gamma),
        ):
            points = sorted((int(r[x]), float(r[y])) for r in data
                            if r["gamma"] == gamma and r[key] == value)
            ax.plot(*zip(*points), **style)
            if ax is c:
                for n, width in points:
                    ax.annotate(f"{width:.0f}", (n, width), xytext=(0, 8),
                                textcoords="offset points", ha="center", color=color, weight="bold")
    handles.append(Line2D([], [], color="#576571", lw=1.25, ls="--", label="1% target"))
    fig.legend(handles=handles, frameon=False, loc="upper right", ncol=3,
               bbox_to_anchor=(0.989, 0.975), columnspacing=1.5)
    fig.savefig(OUT / "pump.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
