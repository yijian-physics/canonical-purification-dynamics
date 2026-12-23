"""Geometry and timing of independent, orthogonal-branch probes."""

from pathlib import Path
import csv
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .run import DATA, HERE, load_rows


def plot(data, output):
    rows = load_rows(data / "grid.csv.gz")
    with (data / "contrasts.csv").open() as f:
        pairs = list(csv.DictReader(f))
    blue, green, red = "#204f83", "#07786e", "#b34444"
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2), layout="constrained")
    a, b, c = axes
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.20)
        ax.set_axisbelow(True)

    def get(seq, k):
        return np.array([float(r[k]) for r in seq])

    a.set_title("Can a six-site gate work?", loc="left", fontweight="bold")
    usable = [r for r in rows if r["arm"] == "6-8-32"]
    a.axhline(1, color=red, ls="--", lw=1)
    for key, name, col, mark in [
        ("upper", "6 / 8 after cut", green, "o"),
        ("opt6", "Optimum", blue, "x"),
    ]:
        a.scatter(
            get(usable, "loss6"),
            100 * get(usable, key),
            s=19,
            alpha=0.77,
            label=name,
            c=col,
            marker=mark,
        )
    limited = [r for r in rows if r["arm"] == "6-6-32"]
    a.scatter(
        get(limited, "loss6"),
        100 * get(limited, "upper"),
        s=36,
        label="6 / 6 after cut",
        edgecolor=red,
        facecolors="none",
    )
    a.set(xscale="log", yscale="log", xlabel="Loss at width six (nats)", ylabel="Signed error (%)")
    a.legend(frameon=False, fontsize=8, loc="lower right")
    b.set_title("Interaction and fit error", loc="left", fontweight="bold")
    seq = [r for r in usable if r["n"] == "5" and r["p"] == "0" and r["t"] == "0.2"]
    b.axhline(1, color=red, ls="--", lw=1)
    for key, name, col, mark in [
        ("upper", "6 / 8 after cut", green, "o"),
        ("opt6", "Optimum", blue, "x"),
    ]:
        b.plot(get(seq, "V"), 100 * get(seq, key), marker=mark, color=col, label=name)
    b.set(
        yscale="log",
        ylim=(0.08, 8),
        xlabel="Interaction V",
        ylabel="Signed error (%)",
        xticks=[0, 0.5, 1, 2, 3, 4],
    )
    b.text(0.03, 0.96, "5 + 5 sites, t = 0.2, p = 0", va="top", transform=b.transAxes, fontsize=9)
    b.legend(frameon=False, fontsize=8, loc="center right")
    c.set_title("Ranked orbit at fixed motion", loc="left", fontweight="bold")
    c.axvline(1, color="#596877", ls="--", lw=1)
    c.grid(axis="y", visible=False)
    for i, r in enumerate(pairs):
        xs = [float(r["ratio" + str(j)]) for j in range(3)]
        same = bool(int(r["profile_equal"]))
        y = len(pairs) - 1 - i
        col = green if same else "#a9690e"
        c.plot([min(xs), max(xs)], [y, y], lw=1.4, c=col)
        c.scatter(
            float(r["middle"]),
            y,
            s=28,
            c=col,
            label=("All bonds match" if same else "Bonds differ") if i in [0, 1] else "",
        )
    c.set(
        yticks=range(len(pairs)),
        yticklabels=[f"{r['n']}, {r['V']}" for r in pairs[::-1]],
        ylabel="N per half, V",
        xlabel="Time ratio, p = 0.5 over p = 0",
        ylim=(-2.2, 9.5),
    )
    c.legend(frameon=False, fontsize=8, ncol=2, loc="lower left", columnspacing=0.4, handlelength=1)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
    plot(data, HERE / "joins.png" if data == DATA else data / "joins.png")
