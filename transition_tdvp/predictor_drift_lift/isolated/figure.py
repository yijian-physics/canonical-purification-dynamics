"""Isolated pre-cut diagnostics and charged time curves from the verified scores."""

import csv, gzip
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from .baseline import HERE

INK = "#172e45"
ORANGE = "#b04b1e"
TEAL = "#007568"
BLUE = "#495593"
GRAY = "#7290a7"


def draw():
    with gzip.open(HERE / "scores.csv.gz", "rt") as f:
        a = list(csv.DictReader(f))
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b7c9d4",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 10,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.75))
    fig.subplots_adjust(left=0.086, right=0.972, top=0.839, bottom=0.093, hspace=0.56, wspace=0.27)
    fig.text(
        0.036,
        0.941,
        "Can a better local target predict the signed action?",
        weight="bold",
        fontsize=19,
    )
    fig.text(
        0.036,
        0.895,
        "A–C   72 new interacting inputs, six-site gate and six-site context.   D   All 576 published main probes.",
        fontsize=11,
    )
    for ax in axes.flat:
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
    x, y, z, d = axes.flat
    fixed = [r for r in a if r["stage"] == "fixed" and r["kind"] == "holdout"]

    def points(arm):
        p = sorted((r for r in fixed if r["arm"] == arm), key=lambda r: int(r["i"]))
        assert len(p) == 72
        return {
            k: np.array([float(r[k]) for r in p])
            for k in ("pre", "training", "target", "selected_opt", "i")
        }

    u, v = points("adaptive"), points("joint")
    assert np.array_equal(u["i"], v["i"])
    for ax, key, title, label in [
        (
            x,
            "training",
            "A   Fit residual versus target error",
            "Residual against the local prediction",
        ),
        (
            y,
            "selected_opt",
            "B   Feasibility versus target error",
            "Optimal exact-input six-site action error",
        ),
    ]:
        ax.set_title(title)
        for group, name, color, symbol in ((u, "Published", ORANGE, "o"), (v, "Joint", TEAL, "^")):
            ax.scatter(
                group[key],
                group["target"],
                s=26,
                alpha=0.73,
                color=color,
                label=name,
                marker=symbol,
                linewidths=0.25,
                edgecolors="white",
            )
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(label)
        ax.set_ylabel("Signed target error")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.legend(frameon=False, fontsize=9)
    y.axvline(0.01, color=GRAY, lw=1, ls="--")
    z.set_title("C   Transfer at matched support and rank limits")
    limit = max(max(u["pre"]), max(v["pre"])) * 1.06
    z.plot([0, limit], [0, limit], color=GRAY, ls="--", lw=1.2)
    eligible = u["selected_opt"] + 2e-6 < 0.01
    for ix, col, label in ((eligible, TEAL, "Feasible"), (~eligible, BLUE, "Other")):
        z.scatter(
            u["pre"][ix],
            v["pre"][ix],
            color=col,
            s=25,
            label=label,
            alpha=0.79,
            edgecolors="white",
            linewidths=0.3,
        )
    z.axhline(0.01, color=GRAY, lw=0.8, ls=":")
    z.axvline(0.01, color=GRAY, lw=0.8, ls=":")
    z.set_ylim(0, limit)
    z.set_xlim(0, limit)
    z.set_xlabel("Published pre-cut error")
    z.set_ylabel("Joint pre-cut error")
    z.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    z.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    z.legend(loc="upper left", frameon=False, fontsize=9)
    d.set_title("D   Success within the observed solver time")
    for arm, name, color, ls in (
        ("ranked", "Ranked S-II-P", BLUE, ":"),
        ("adaptive", "Published", ORANGE, "--"),
        ("joint", "Joint", TEAL, "-"),
    ):
        vals = sorted(
            float(r["seconds"])
            for r in a
            if r["stage"] == "auto"
            and r["kind"] == "main"
            and r["arm"] == arm
            and r["status"] == "pass"
        )
        d.step(
            [1e-4, *vals, 8],
            [0, *range(1, len(vals) + 1), len(vals)],
            where="post",
            color=color,
            lw=2,
            ls=ls,
            label=f"{name}  {len(vals)}",
        )
    d.set_xscale("log")
    d.set_xlim(1e-4, 8)
    d.set_ylim(0, 576)
    d.set_ylabel("Guarded passes")
    d.set_xlabel("Seconds per call under concurrent load")
    d.legend(frameon=False, loc="upper left", fontsize=9)
    fig.savefig(HERE / "isolated.png", dpi=164)
    plt.close(fig)


if __name__ == "__main__":
    draw()
