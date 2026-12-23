"""Render the paired context choice from the independently reconstructed scores."""

import csv
import gzip
from collections import defaultdict
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from .campaign import HERE

INK = "#19374b"
TEAL = "#047868"
ORANGE = "#c05e29"
DIM = "#899eac"


def draw():
    rows = defaultdict(dict)
    with gzip.open(HERE / "scores.csv.gz", "rt") as f:
        for s in csv.DictReader(f):
            if s["kind"] == "main" and s["n"] == "9":
                rows[s["i"]][s["arm"]] = s
    p = [
        (x["previous"], x["sweep"])
        for x in rows.values()
        if x["previous"]["width"] == x["previous"]["chosen_r"] == "6"
    ]
    assert all(abs(float(u["six_mass_risk"]) - float(v["six_mass_risk"])) < 1e-12 for u, v in p)
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.65), sharey=True)
    fig.subplots_adjust(left=0.088, right=0.979, top=0.77, bottom=0.175, wspace=0.17)
    fig.text(
        0.038,
        0.922,
        "When should a six-site fit look farther?",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.038,
        0.85,
        f"Test A   |   {len(p)} nine-site probes where the previous lift stopped at six sites. The dotted line marks the 0.3% trigger.",
        color=INK,
        fontsize=10.5,
    )
    lim = 1.12 * max(float(x["peak"]) for a, b in p for x in (a, b))
    xlim = 1.06 * max(float(a["six_mass_risk"]) for a, b in p)
    ytick = PercentFormatter(1, decimals=1)
    for i, (ax, title) in enumerate(
        zip(axs, ("A   Previous context choice", "B   New context choice"))
    ):
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=11)
        ax.set_yticks([k / 200 for k in range(5)])
        ax.set_ylim(-0.00045, lim)
        ax.set_xlim(-0.00032, xlim)
        ax.set_axisbelow(True)
        ax.set_xlabel("Six-site mass diagnostic", fontsize=10.5, color=INK)
        ax.axhline(0.01, c=INK, ls=(0, (4, 3)), lw=1)
        ax.axvline(0.003, c=DIM, ls=(0, (2, 2)), lw=1)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bbcad2")
        ax.tick_params(colors=INK, labelsize=9)
        ax.yaxis.set_major_formatter(ytick)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.grid(axis="y", color="#e8eef1")
        for u, v in p:
            x = float(u["six_mass_risk"])
            y = float((v if i else u)["peak"])
            if i and v["chosen_r"] == "8":
                ax.plot([x, x], [float(u["peak"]), y], lw=1, color="#d6e5e2", zorder=1)
            color = DIM if v["chosen_r"] == "6" else ORANGE if not i else TEAL
            ax.scatter(
                x,
                y,
                marker="o" if v["chosen_r"] == "6" else "D",
                s=28,
                c=color,
                edgecolor="white",
                linewidth=0.5,
                zorder=2,
            )
        ax.text(
            0.035,
            0.925,
            f"{sum(x[i]['status'] == 'pass' for x in p)}/{len(p)} passed",
            fontsize=10,
            weight="bold",
            color=INK,
            transform=ax.transAxes,
        )
        ax.text(0.0001, 0.0104, "1% limit", fontsize=9, color=INK)
    axs[0].set_ylabel("Guarded signed-root error", fontsize=10.5, color=INK)
    fig.text(
        0.038,
        0.037,
        "Diamonds show probes widened to eight sites of context. Vertical segments show the error change.",
        fontsize=9,
        color=INK,
    )
    fig.savefig(HERE / "context.png", dpi=158, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
