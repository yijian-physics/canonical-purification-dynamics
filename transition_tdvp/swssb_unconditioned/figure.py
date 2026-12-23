"""Draw the information and trajectory comparison from saved observations."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from .study import OUT


def read(dest, name):
    with (dest / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def figure(dest=OUT):
    ink, grey, grid = "#132b41", "#456076", "#dce4eb"
    blue, rust, gold, green = "#1261a0", "#b43d31", "#986612", "#007661"
    plt.rcParams.update({"font.size": 10, "axes.labelcolor": ink, "text.color": ink,
                         "xtick.color": grey, "ytick.color": grey, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": grid})
    fig = plt.figure(figsize=(11, 7.7))
    fig.subplots_adjust(left=0.095, right=0.97, top=0.86, bottom=0.06, wspace=0.27, hspace=0.56)
    spec = fig.add_gridspec(2, 2, height_ratios=[1.35, 1])
    a, b, c = fig.add_subplot(spec[0, 0]), fig.add_subplot(spec[0, 1]), fig.add_subplot(spec[1, :])
    fig.text(0.06, 0.951, "SWSSB    /    What the local clock preserves", size=18, weight="bold")
    fig.text(0.06, 0.914, r"Ordinary full-exterior CMI and signed root error     •     $\alpha=0.44$"
                          "     •     No symmetry labels in the simulation", size=11, color=grey)
    info = read(dest, "locality") + read(dest, "seeded_locality")
    data = {p: [item for item in info if item["n"] == "16" and item["prep"] == p
                and float(item["alpha"]) == 0.44 and float(item["t"]) == 1]
            for p in ("iid", "edges", "seeded")}
    for ax, title in [(a, "A    Information across the buffer"), (b, "B    Error of one local clock")]:
        ax.set_title(title, loc="left", pad=10, size=12, weight="bold")
        ax.set_xticks(range(7))
        ax.set_xlabel("Buffer radius on each side  ·  16 sites, t = 1")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_yscale("log")
    for p, color, label, marker in [("seeded", rust, "Single seed", "o"),
                                     ("edges", gold, "Biased seed", "s"),
                                     ("iid", blue, "Fair product", "D")]:
        a.plot([int(r["radius"]) for r in data[p]], [float(r["triple_cmi"]) for r in data[p]],
               lw=2, marker=marker, ms=5, color=color, label=label)
    a.set_ylim(3e-10, 3)
    a.set_yticks(10.**np.arange(-9, 1, 2))
    a.set_ylabel(r"$I(S:E\,|\,B)$   (nats)")
    a.legend(loc="lower left", frameon=False, fontsize=9)
    for p, method, color, label, marker, style in (
        ("seeded", "plane", rust, "Plane, single seed", "o", "-"),
        ("iid", "plane", blue, "Plane, fair product", "D", "-"),
        ("seeded", "polar", green, "Polar, single seed", "x", "--"),
    ):
        b.plot([int(r["radius"]) for r in data[p]], [float(r[method]) for r in data[p]],
               lw=2, ls=style, marker=marker, ms=6, color=color, label=label)
    b.set_ylim(1e-16, 0.2)
    b.set_yticks(10.**np.arange(-15, 0, 3))
    b.set_ylabel("Signed distance  ·  exposure 0.125")
    b.legend(loc="lower left", frameon=False, fontsize=9)
    c.set_title("C    First balanced width meeting 1% through t = 1", loc="left",
                pad=8, size=12, weight="bold")
    c.axis("off")
    c.set_xlim(-2.65, 10.45)
    c.set_ylim(-0.15, 5.9)
    widths = read(dest, "widths") + read(dest, "pair_widths")
    for i, (prep, label) in enumerate([("iid", "Fair product"), ("edges", "Biased seed"),
                                       ("seeded", "Single seed"), ("pair", "Distant pair")]):
        c.text(-2.63, 3.5-i, label, va="center", size=10)
        for j, method in enumerate(["plane", "polar"]):
            start = 5.35 * j
            if i == 0:
                c.text(start+2.5, 5.35, method.capitalize() + " gate", ha="center",
                       weight="bold", size=11)
            for k, n in enumerate([8, 10, 12, 14, 16]):
                w = min(int(d["width"]) for d in widths if d.get("prep", "pair") == prep
                        and d["method"] == method and float(d["alpha"]) == 0.44
                        and int(d["n"]) == n and int(d["passed"]))
                if i == 0:
                    c.text(start+k+0.5, 4.46, f"N = {n}", ha="center", color=grey, size=9)
                c.add_patch(Rectangle((start+k+0.02, 3-i+0.04), 0.96, 0.92,
                                      facecolor="#f8dfd7" if w == n else "#d8efeb"))
                c.text(start+k+0.5, 3.5-i, str(w), va="center", ha="center", size=11,
                       weight="bold", color=rust if w == n else green)
    fig.text(0.095, 0.022, "Green cells use part of the ring. Red cells require the entire ring in this scan."
             "  Width includes the three clock sites.", color=grey, size=9)
    fig.savefig(dest / "comparison.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    figure(parser.parse_args().out)
