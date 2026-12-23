"""Derive the comparison figure from the audited, signed trajectories."""

import csv
import gzip
import json
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
INK = "#172C45"
GREEN = "#008478"
GREY = "#647590"
ORANGE = "#C55323"
BLUE = "#385EB4"
COLORS = {"SWSSB": GREEN, "S120": BLUE, "pump": ORANGE, "V = 0": "#7354A6", "V = 0.5": INK}
LABELS = {
    "SWSSB": "SWSSB",
    "S120": "S120",
    "pump": "Pump",
    "V = 0": "Crossing, V = 0",
    "V = 0.5": "Crossing, V = 0.5",
}


def load(p):
    with (HERE / p).open() as f:
        return list(csv.DictReader(f))


def data():
    for x in load("transfer_data/comparison.csv"):
        if x["method"] == "candidate" and x["passed"] == "True":
            yield x["family"], int(x["n"]), float(x["total_s"]), 100 * float(x["peak_upper"])
    for x in load("cross_candidate/summary.csv"):
        if x["mode"] in ("large", "primary") and x["passed"] == "True":
            yield (
                ("V = 0" if not float(x["V"]) else "V = 0.5"),
                int(float(x["n"])),
                float(x["total_s"]),
                100 * float(x["upper"]),
            )


def plot():
    rows = list(data())
    assert len(rows) == 26
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": "#CFD6DA",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#E2E9ED", linewidth=0.8)
        ax.set_axisbelow(True)
    ax, b = axes[0]
    for name, color in COLORS.items():
        subset = [x for x in rows if x[0] == name]
        ax.scatter(
            [x[2] for x in subset],
            [x[3] for x in subset],
            s=55,
            label=LABELS[name],
            color=color,
            edgecolor="white",
            linewidth=0.75,
            zorder=4,
        )
    ax.axhline(1.0, ls="--", color=ORANGE, lw=1)
    ax.set(
        yscale="log",
        xscale="log",
        ylim=(0.002, 1.8),
        xlim=(0.08, 4000),
        xlabel="Integration including preparation (s)",
        ylabel="Guarded peak error (%)",
    )
    ax.set_yticks([0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="lower right", columnspacing=0.7)
    ax.set_title("A   Completed candidate runs", loc="left", fontweight="bold")
    b.set_title("B   Largest verified system", loc="left", fontweight="bold")
    b.grid(False)
    for i, (name, color) in enumerate(COLORS.items()):
        n = max(x[1] for x in rows if x[0] == name)
        b.barh(i, n, 0.50, color=color)
        b.text(n + 1.2, i, str(n), va="center", fontweight="bold")
    b.set(
        yticks=range(5),
        yticklabels=list(LABELS.values()),
        xlabel="Sites through the full required clock",
        xlim=(0, 72),
    )
    b.invert_yaxis()
    b.grid(axis="x", color="#E2E9ED", linewidth=0.8)
    ax, b = axes[1]
    timings = load("trials_data/pairs.csv")
    for k, label, color, o in [
        ("base", "Baseline", GREY, -0.12),
        ("candidate", "Candidate", GREEN, 0.12),
    ]:
        group = [r for r in timings if r["metric"] == "total_s"]
        mid = np.array([float(r[k]) for r in group])
        lo, hi = (
            np.array([float(r[("base_" if k == "base" else "") + key]) for r in group])
            for key in ("low", "high")
        )
        ax.errorbar(
            mid,
            np.arange(len(group)) + o,
            xerr=[mid - lo, hi - mid],
            color=color,
            capsize=4,
            fmt="o",
            lw=2,
            label=label,
        )
    ax.set(
        yticks=[0, 1],
        yticklabels=["Ring pair, 16", "Crossing, 7"],
        ylim=(-0.4, 1.58),
        xlabel="Median and range over three runs (s)",
        xlim=(0, None),
    )
    ax.grid(False)
    ax.grid(axis="x", color="#E2E9ED", linewidth=0.8)
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper left")
    ax.set_title("C   Alternating pairs at the same cap", loc="left", fontweight="bold")
    info = json.loads(
        gzip.decompress((HERE / "transfer_data/candidate/scale_00.json.gz").read_bytes())
    )["info"]
    rows = info["details"]
    x = np.arange(1, len(rows) + 1)
    full = np.array([r["full"] for r in rows]) / 1000
    active = np.array([r["active"] for r in rows]) / 1000
    b.plot(x, full, label="Full tangent", color=GREY, lw=2)
    b.plot(x, active, label="Active solve", color=GREEN, lw=2)
    b.fill_between(x, active, full, color="#DAE5EB", alpha=0.7)
    b.set(
        xlim=(1, len(rows)),
        ylim=(0, None),
        xlabel="Projected force, including retried stages",
        ylabel="Coordinates (thousands)",
    )
    b.set_title("D   Seeded 16-site ring", loc="left", fontweight="bold")
    b.legend(frameon=False, loc="upper left", fontsize=9)
    fig.savefig(HERE / "performance.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot()
