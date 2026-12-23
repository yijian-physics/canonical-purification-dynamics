"""Regenerate the overview figure from the checked numerical tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).with_name("results")
BLUE = "#255d9e"
RED = "#bb4a26"
TEAL = "#007468"
INK = "#172d45"
GRAY = "#5d6874"


def records(name, **criteria):
    def num(x):
        try:
            return float(x)
        except ValueError:
            return x
    with (OUT / (name+".csv")).open() as f:
        data = [{k: num(v) for k, v in row.items()} for row in csv.DictReader(f)]
    return [d for d in data if all(d[k] == v for k, v in criteria.items())]


def line(ax, data, x, y, color, label, marker="o", style="-", scale=1.):
    data = sorted(data, key=lambda r: r[x])
    ax.plot([r[x] for r in data], [scale*r[y] for r in data], lw=1.9,
            color=color, ls=style, label=label, marker=marker, ms=4.3,
            markeredgecolor="white", markeredgewidth=.55)


def title(ax, text, subtitle):
    ax.text(0, 1.22, text, transform=ax.transAxes, weight="bold", fontsize=12, color=INK)
    ax.text(0, 1.075, subtitle, transform=ax.transAxes, fontsize=10, color=GRAY)


def main():
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": GRAY,
                         "ytick.color": GRAY, "font.size": 10, "axes.edgecolor": "#b0bdca",
                         "legend.fontsize": 9.1, "legend.handlelength": 1.65})
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.55))
    fig.subplots_adjust(left=.068, bottom=.105, right=.982, top=.834, hspace=.87, wspace=.31)
    for ax in axes.flat:
        ax.spines[['right', 'top']].set_visible(False)
        ax.grid(axis="y", color="#e2e9ed", lw=.85)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
        ax.set_yscale("log")
    a, b, c = axes[0]
    d, e, f = axes[1]
    sw = records("swssb", n=16, alpha=.8, prep="seeded", dt=.25, horizon=1)
    title(a, "A    SWSSB  ·  Single seed", r"$N=16,\ \alpha=0.8$   /   128 updates to $T=1$")
    line(a, sw, "width", "cmi_min", BLUE, "Min. incoming CMI")
    line(a, sw, "width", "max_loss", RED, "Max. loss", "s")
    a.set(xticks=[3, 5, 7, 9, 11], xlabel="Gate width  W", ylabel="Information (nats)",
          ylim=(1e-8, 3))
    title(d, "D    Two lifts on the same path", "SWSSB   /   Peak through T = 1")
    line(d, sw, "width", "peak_plane_ct", GRAY, "Plane rotation", "s")
    line(d, sw, "width", "peak_polar_ct", TEAL, "Polar lift")
    d.set(xticks=[3, 5, 7, 9, 11], xlabel="Gate width  W", ylabel="Signed root error",
          ylim=(.00075, 1.8))
    pump = [r for r in records("pump_loss", n=2048, t=1, exposure=.125) if r['radius'] >= 2]
    edge, center = [[r for r in pump if r['position'] == kind] for kind in ('edge', 'bulk')]
    title(b, "B    Fermion pump  ·  One bond", r"$N=2048,\ t=1,\ h=0.125$   /   No onsite gain")
    line(b, center, "radius", "cmi", BLUE, "CMI, center")
    line(b, center, "radius", "loss", RED, "Loss, center", "s")
    line(b, edge, "radius", "loss", RED, "Loss, edge", "^", "--")
    b.set(xscale="log", xlabel="Buffer per available side  b", ylim=(5e-14, .4))
    title(e, "E    Continuing the pump", r"$N=64,\ W=24$   /   Four sweeps over 0.5")
    runs = [r for r in records("gaussian_runs", n=64, width=24) if r["case"] < 12]
    for r in runs:
        r["index"] = [0, .125, 1, 4].index(r["t0"])
    line(e, runs, "index", "peak_baseline_ct", GRAY, "Frame rotation", "s")
    line(e, runs, "index", "peak_fit_ct", TEAL, "Determinant fit")
    e.set(xticks=range(4), xticklabels=["0","0.125","1","4"],
          xlabel=r"Start time  $t_0$", ylim=(.003, .065), yticks=[.004, .01, .02, .04])
    e.set_yticklabels(["0.004","0.01","0.02","0.04"])
    opening = [r for r in records("opening_tangent") if r["n"] == 6*r["b"]+2]
    title(c, "C    S120  ·  Polarized input", r"$N=6b+2,\ h=t$   /   Initial slopes in nats")
    line(c, opening, "b", "cmi", BLUE, r"CMI / $t$ at $0^+$")
    line(c, opening, "b", "loss", RED, r"Loss / $t$ at $0^+$", "s")
    c.set(xscale="log", xlabel="Buffer on each side  b", ylim=(5e-8, .5))
    title(f, "F    S120  ·  Changed input", r"$N=10$   /   Biased dimers, original jumps")
    for method, w, color, label, marker in [
            ("procrustes", 4, GRAY, "Procrustes, W = 4", "s"),
            ("polar", 4, TEAL, "Polar, W = 4", "o"), ("polar", 6, TEAL, "Polar, W = 6", "^")]:
        data = records("s120_trajectories", n=10, prep="biased", cap=16,
                       width=w, method=method, dt=.125)
        line(f, [r for r in data if r['t'] > 0], "t", "error", color, label, marker,
             "--" if w == 6 else "-")
    f.set(xlabel="Time after preparation", xticks=[.125, .25, .5, .75, 1.], ylim=(.00012, .15))
    f.set_xticklabels(["0.125", "0.25", "0.5", "0.75", "1"])
    for ax in (b, c):
        ticks = [2, 8, 32, 128] if ax is b else [1, 4, 16, 64]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
    for ax in d, e, f:
        ax.axhline(.01, color="#998051", ls=":", lw=1.4, zorder=1)
    for ax, loc in zip(axes.flat, ["center right", "lower left", "lower left",
                                    "upper right", "upper right", "lower right"]):
        ax.legend(loc=loc, framealpha=.91, facecolor="white", edgecolor="none",
                  borderpad=.32, labelspacing=.3)
    fig.text(.068, .963, "Information lost by one channel and accuracy of repeated local lifts",
             fontsize=16, weight="bold")
    fig.text(.068, .019, "Dotted lines mark 0.01 signed error.  D and E use continuous-time references.  "
             "E starts each interval at its exact root.  C gives slopes, while F uses a different preparation.",
             color=GRAY, fontsize=9.5)
    fig.savefig(OUT / "loss_and_lifts.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
