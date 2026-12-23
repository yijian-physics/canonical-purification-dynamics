"""Figures for isolated bounds and signed end-to-end errors. No update imports these."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .audit import read
from .geometry import DATA
from ...dynamical_markov.model import TC

NAVY, ORANGE, TEAL, RED, PURPLE = "#28527e", "#b55b19", "#007a70", "#ab2d4a", "#895197"
HERE = Path(__file__).resolve().parent


def field(rows, key):
    return np.asarray([r[key] for r in rows])


def target(ax):
    ax.axhline(1, color=RED, lw=1.0, ls="--", zorder=0)
    ax.grid(axis="y", alpha=0.15)
    ax.set_yscale("log")


def halo(geom, data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.1), layout="constrained")
    rows = [r for r in geom if r["n"] == 5 and r["t"] == 0.001 and r["w"] < 10]
    for w, c in [(4, NAVY), (6, TEAL), (8, PURPLE)]:
        subset = [r for r in rows if r["w"] == w]
        a.plot(
            field(subset, "r"),
            100 * field(subset, "error"),
            "o-",
            color=c,
            ms=5,
            label=f"Active {w}",
        )
        a.hlines(100 * subset[0]["optimum"], w - 0.28, 8.35, lw=1.2, color=c, ls=":")
    a.set_title("5 + 5 sites at t = 0.001", loc="left")
    a.set(
        xticks=[4, 6, 8],
        ylabel="Exact-input gate error (%)",
        xlabel="Fitting width (sites)",
        ylim=(0.003, 4),
    )
    a.plot([], [], ":", color="#334455", label="Optimum")
    a.legend(frameon=False, ncol=2, fontsize=9, loc="center left")
    for id, label, c, marker in [("halo6", "6 / 6", ORANGE, "o"), ("halo8", "6 / 8", TEAL, "s")]:
        rows = sorted([r for r in data if r["variant"] == id and r["n"] == 7], key=lambda r: r["t"])
        b.plot(field(rows, "t"), 100 * field(rows, "upper"), marker + "-", color=c, label=label)
    b.set_title("7 + 7 sites from adaptive halves", loc="left")
    b.set(
        xscale="log",
        xlabel="Physical time",
        ylabel="Guarded end-to-end error (%)",
        xticks=[0.001, 0.01, 0.2, TC],
        xticklabels=["0.001", "0.01", "0.2", "ln 2"],
        ylim=(0.08, 150),
    )
    b.legend(frameon=False, loc="upper left", fontsize=9, title="Active / fit")
    for ax in (a, b):
        target(ax)
    fig.savefig(HERE / "halo.png", dpi=155)
    plt.close(fig)


def comparison(geom, data):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.3))
    a, b, c, d = axes.ravel()
    for arm, label, color, symbol in [
        ("legacy", "Fixed 4 / 6", NAVY, "o"),
        ("adaptive", "Adaptive", ORANGE, "s"),
        ("ranked", "Ranked S-II-P", TEAL, "^"),
    ]:
        rows = sorted(
            [
                r
                for r in data
                if r["variant"] == "main" and r["n"] == 7 and r["mode"] == "own" and r["arm"] == arm
            ],
            key=lambda r: r["t"],
        )
        assert len(rows) == 12
        errors = 100 * field(rows, "upper")
        t = field(rows, "t") - TC
        common = field(rows, "common")
        a.plot(t, errors, symbol + "-", ms=4, lw=1.4, color=color, label=label)
        c.plot(t, field(rows, "total_s"), symbol + "-", ms=4, lw=1.4, color=color)
        b.scatter(common, errors, marker=symbol, s=22, color=color)
        d.scatter(common, field(rows, "total_s"), marker=symbol, s=22, color=color)
        for ax, vals in [(b, errors), (d, field(rows, "total_s"))]:
            if arm == "adaptive":
                ax.scatter(
                    field(rows, "loss"),
                    vals,
                    marker="s",
                    s=44,
                    facecolors="none",
                    edgecolors=color,
                    lw=1.2,
                )
    rows = sorted(
        [r for r in geom if r["n"] == 7 and r["w"] == 4 and r["r"] == 6], key=lambda r: r["t"]
    )
    for name, style, label, cx in [
        ("optimum", "--", "Best width 4", "#233341"),
        ("error", ":", "Fresh fit 4 / 6", PURPLE),
    ]:
        a.plot(field(rows, "t") - TC, 100 * field(rows, name), style, color=cx, label=label, lw=1.5)
        b.scatter(field(rows, "common"), 100 * field(rows, name), color=cx, marker="x", s=22)
    a.set_title("7 + 7 sites through the transition", loc="left")
    b.set_title("Same clocks by channel loss", loc="left")
    for ax in [a, c]:
        ax.axvline(0, ls=":", color="#555666", lw=1)
        ax.set(xscale="symlog")
        ax.set_xscale("symlog", linthresh=0.001)
        ax.set_xticks([-0.5, -0.1, -0.01, -0.001, 0, 0.001, 0.01, 0.1, 0.5])
        ax.set_xticklabels(
            ["−.5", "−.1", "−.01", "−.001", "0", ".001", ".01", ".1", ".5"], fontsize=8
        )
    for ax in [b, d]:
        ax.set_xscale("log")
    for ax in [c, d]:
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.15)
    for ax in [a, b]:
        target(ax)
        ax.set_ylim(0.001, 170)
    b.scatter(
        [],
        [],
        s=44,
        facecolors="none",
        edgecolors=ORANGE,
        marker="s",
        label="Adaptive loss at chosen width",
    )
    b.legend(loc="lower right", fontsize=8, frameon=False)
    a.set_ylabel("Signed-root error (%)")
    c.set_ylabel("Both preparations + join (s)")
    c.set_xlabel("Signed time from ln 2")
    d.set_xlabel("CMI loss at width 4 (nats)")
    fig.legend(
        *a.get_legend_handles_labels(), frameon=False, ncol=5, loc="lower center", fontsize=9
    )
    fig.subplots_adjust(bottom=0.158, top=0.935, left=0.08, right=0.985, hspace=0.23, wspace=0.17)
    fig.savefig(HERE / "crossing.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#b4bcca",
            "text.color": "#203845",
        }
    )
    measurements = read(DATA / "comparisons.csv")
    geometry = read(DATA / "geometry.csv")
    halo(geometry, measurements)
    comparison(geometry, measurements)
