"""Draw the measured trajectory comparisons from committed data only."""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
DATA = HERE/"results"


def read(name):
    with (DATA/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def peak(rows, key, **want):
    return max(float(r[key]) for r in rows if all(r[k] == str(v) for k,v in want.items()))


def draw():
    results = read("extended")
    gauss, spins = read("gaussian_lifts"), read("spin_lifts")
    ring = read("ring_small")+read("ring_pair")
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), sharey=True)
    ink, blue, orange = "#152C41", "#006B71", "#C35319"
    fig.subplots_adjust(left=.135, right=.982, top=.74, bottom=.24, wspace=.145)
    fig.text(.035, .91, "Peak error in the signed canonical root", weight="bold",
             fontsize=17, color=ink)
    handles = [Line2D([], [], color=c, marker=m, markersize=8, linestyle="",
                      label=title) for c,m,title in
               [(orange, "o", "Local unitary lift"), (blue, "D", "S-II-P")]]
    fig.legend(handles=handles, frameon=False, loc="upper right", bbox_to_anchor=(.985,.987),
               ncol=2, labelcolor=ink, columnspacing=.8, handletextpad=.25)
    for panel, ax in enumerate(axes):
        p, s, g = ("pair",)*3 if panel else ("seeded", "biased", "thermal")
        t = 0. if panel else 4.
        unitary = [peak(ring, "dense_lift_peak", prep=p),
                   peak(spins, "error", n=10, prep=s, width=6),
                   peak(gauss, "peak", n=64, prep=g, t0=t)]
        projected = [peak(results, "peak", model=m, n=n, prep=prep, start=start)
                     for m,n,prep,start in [("SWSSB",16,p,0.), ("S120",10,s,0.),
                                            ("pump",64,g,t)]]
        y = np.array([2.,1.,0.])
        ax.set_xscale("log")
        ax.set_xlim(1.e-5, 1.)
        ax.set_ylim(-.52, 2.57)
        ax.axvspan(1.e-5, .01, color="#EDF7F5", lw=0)
        ax.axvline(.01, color="#597375", lw=1, ls="--")
        ax.text(.01, 2.305, "1% target", fontsize=9, ha="center", color="#375B5F",
                backgroundcolor="#FFFFFF")
        ax.hlines(y, unitary, projected, color="#9CAFB8", lw=1.6, zorder=1)
        ax.scatter(unitary,y, color=orange, s=70, edgecolors="white", zorder=2)
        ax.scatter(projected,y, color=blue, s=65, marker="D", edgecolors="white", zorder=2)
        ax.set_title(["Small loss along the lift path","Large loss on the first channel"][panel],
                     fontsize=12, weight="bold", color=ink, loc="left", pad=10)
        ax.xaxis.set_major_locator(FixedLocator(np.logspace(-5, 0, 6)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.5f}".rstrip("0").rstrip(".")))
        ax.minorticks_off()
        ax.tick_params(length=0, pad=8, colors=ink)
        ax.set_yticks(y, ["SWSSB\n16 sites", "S120\n10 sites", "Pump\n64 sites"])
        ax.spines[:].set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color("#A2B7BF")
    fig.text(.035, .072, "The left panel uses a seeded ring, biased dimers and a late pump. The right panel uses distant pairs.",
             fontsize=10.5, color=ink)
    fig.text(.035, .024, "Signed Frobenius distance on a logarithmic scale. Lower is better. Gate widths are 9, 6 and 24 sites.",
             fontsize=9.5, color="#465E73")
    fig.savefig(DATA/"comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw()
