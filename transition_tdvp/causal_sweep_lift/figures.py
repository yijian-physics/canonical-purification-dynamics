"""Draw the long-time comparisons using the archived measurements only."""

import csv, gzip, json
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter
from .mesh import HERE, path

teal, rust, ink, gray = "#00796b", "#bd532b", "#172f47", "#657788"


def draw():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelcolor": ink,
            "text.color": ink,
            "xtick.color": gray,
            "ytick.color": gray,
            "axes.edgecolor": "#c9d3d9",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
        }
    )
    with (HERE / "mesh.csv").open() as inp:
        rows = {(int(r["i"]), r["arm"]): r for r in csv.DictReader(inp)}
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.4))
    fig.subplots_adjust(left=0.082, right=0.97, top=0.83, bottom=0.089, wspace=0.27, hspace=0.47)
    fig.text(
        0.045, 0.944, "Signed error on long interacting spin trajectories", size=19, weight="bold"
    )
    fig.text(
        0.045,
        0.898,
        "All panels use the 0.025 step ceiling. The two upper panels show the same six new seven-site histories.",
        size=11,
        color=gray,
    )
    a, b, c, d = axes.ravel()
    for ax, title in zip(
        [a, b, c, d],
        [
            "A   Peak error over every checkpoint",
            "B   Cross term in the squared replay error",
            "C   Uncut replay through T = 3, V = 2.15",
            "D   Removing corrections at V = 4, T = 2",
        ],
    ):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e7ec", lw=0.8)
        ax.tick_params(length=0, pad=5)
    for ax in [a, d]:
        ax.set_yscale("log")
        ax.set_ylim(0.095, 21)
        ax.yaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10]))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylabel("Guarded peak (%)")
        ax.axhline(1, ls="--", color=ink, lw=1.1)
    ids = range(18, 24)
    x = np.arange(6)
    for ax in [a, b]:
        ax.set_xticks(x, [f"{float(rows[i, 'sweep']['V']):g}" for i in ids])
        ax.set_xlabel("Interaction V")
        ax.axvspan(3.5, 5.5, color="#edf3f6", zorder=-1)
        ax.set_xlim(-0.5, 5.5)
        for i, s in [(0.34, "T = 2"), (0.83, "T = 3")]:
            ax.text(
                i, 0.94, s, transform=ax.transAxes, ha="center", va="center", size=9, color=gray
            )
    for j, (arm, label, color, m) in enumerate(
        [("previous", "Previous", rust, "o"), ("sweep", "Sweep", teal, "D")]
    ):
        pts = [rows[i, arm] for i in ids]
        a.scatter(
            x, [100 * float(z["peak"]) for z in pts], s=44, color=color, marker=m, label=label
        )
        b.bar(
            x + (j - 0.5) * 0.35,
            [1000 * float(z["cross"]) for z in pts],
            width=0.34,
            color=color,
            label=label,
        )
        with gzip.open(path(22, arm)) as stream:
            s = json.load(stream)["seq"]
        time = np.array([z["time"] for z in s])
        c.plot(time, [z["uncut"] * 100 for z in s], color=color, lw=2, label=label)
        c.plot(
            time,
            100 * np.sqrt(np.cumsum([z["inc"] ** 2 for z in s])),
            ls="--",
            lw=1.4,
            color=color,
            label=label + " RSS",
        )
    b.axhline(0, lw=0.9, color=ink)
    b.set_ylim(-0.9, 7.2)
    b.set_ylabel(r"Signed cross term  ($\times\,10^{-3}$)")
    b.legend(loc="center left", bbox_to_anchor=(0.005, 0.77), fontsize=9)
    a.legend(loc="center left", bbox_to_anchor=(0.005, 0.63), ncol=2, fontsize=9)
    c.set(xlabel="Time", ylabel="Distance (%)", xlim=(0, 3), ylim=(-0.25, 8.5))
    c.legend(loc="upper left", fontsize=9)
    arms = ["nocarry", "nosteer", "short", "plain", "tiers", "sweep"]
    for i, offset, color, marker, n in [(24, -0.095, "#5855a2", "o", 5), (2, 0.095, teal, "D", 7)]:
        d.scatter(
            x + offset,
            [float(rows[i, k]["peak"]) * 100 for k in arms],
            s=43,
            color=color,
            marker=marker,
            label=f"N = {n}",
        )
    d.set_xticks(
        x,
        [
            "No\ncarry",
            "No\nsteering",
            "Age\nlimit 3",
            "No\nmoments",
            "Old cut\ntiers",
            "Full\nsweep",
        ],
    )
    d.legend(loc="upper right", fontsize=9)
    fig.savefig(HERE / "drift.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw()
