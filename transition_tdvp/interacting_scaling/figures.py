"""Rebuild the shared schedule comparison from the measured paths."""

import csv
import gzip
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
C = ("#006665", "#954608", "#775591")
NAMES = ("Local lift", "Ranked S-II-P", "Frozen sweep")
SIZES = [5, 7, 9, 13, 17, 25, 33, 65]


def read(file):
    with open(HERE / file) as f:
        return list(csv.DictReader(f))


def arc(path):
    with gzip.open(HERE / path) as f:
        return json.load(f)


def draw():
    lift = {r["name"]: r for r in read("lift.csv")}
    ranked = {r["path"]: r for r in read("ranked/scores.csv") + read("long.csv")}
    l = [
        lift[i]
        for i in ["final5", "mid7v0.5", "mid9", "mid13", "cert17", "mid25", "mid33", "mid65"]
    ]
    r = [
        ranked[f"logs/tuned-s{n}v0.5.json.gz" if n <= 17 else f"../long/n{n}.json.gz"]
        for n in SIZES
    ]
    assert all(int(a["n"]) == int(b["n"]) == n for a, b, n in zip(l, r, SIZES))
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": "#142837",
            "axes.labelcolor": "#142837",
            "axes.edgecolor": "#b1bfc4",
        }
    )
    fig, grid = plt.subplots(3, 2, figsize=(11, 10.8))
    fig.subplots_adjust(top=0.87, bottom=0.085, hspace=0.55, wspace=0.26, left=0.09, right=0.965)
    fig.text(0.055, 0.96, "Screened interacting chain", weight="bold", fontsize=20)
    fig.text(
        0.055,
        0.93,
        "V = 0.5     /     T = 2     /     1% signed-root criterion     /     one BLAS thread per worker",
        fontsize=11,
    )
    for ax in grid.flat:
        ax.grid(axis="y", color="#e4e8eb", lw=0.8, zorder=-2)
    ax = grid[0, 0]
    a = arc("cert/main.json.gz")["seq"]
    b = arc("ranked/signed.json.gz")["logs"]
    for k, (s, tk, fun) in enumerate(
        [
            (a, "t", lambda q: max(q["split"], q.get("continuous", 0))),
            (b, "time", lambda q: q.get("upper", q["raw"]) + 2e-6),
        ]
    ):
        times = [q[tk] for q in s]
        peak = np.maximum.accumulate([100 * fun(q) for q in s])
        assert abs(peak[-1] - 100 * float([l, r][k][4]["peak"])) < 1.0e-8
        ax.step(times, peak, where="post", color=C[k], lw=2)
    ax.axhline(1, color="#465564", ls="--", lw=1)
    ax.set(
        title="17 sites  ·  Running peak upper bound",
        xlabel="Physical time",
        ylabel="Guarded distance (%)",
        ylim=(0, 1.12),
        xlim=(0, 2),
    )
    ax = grid[0, 1]
    for algo, values in enumerate([lift.values(), ranked.values()]):
        for q in values:
            if (
                q["status"] != "complete"
                or q["n"] != "7"
                or q["study"] != "screen"
                or float(q["V"]) != 0.5
            ):
                continue
            if float(q.get("last", 0)) != 2 and algo == 0:
                continue
            k = 2 if q["arm"] in ("base", "quick") and not algo else algo
            ax.scatter(
                float(q["peak"]) * 100, float(q["wall"]), color=C[k], s=30, alpha=0.79, zorder=3
            )
    ax.set(
        xscale="log",
        yscale="log",
        title="7 sites  ·  All passing settings and repeats",
        xlabel="Peak guarded distance (%)",
        ylabel="Solver seconds",
    )
    for ax, title, unit, fields in zip(
        grid.flat[2:],
        [
            "Solver time",
            "Peak process memory",
            "Retained and working bonds",
            "Lift support and access",
        ],
        ["Seconds", "MiB", "Bond dimension", "Sites"],
        [
            [("wall",), ("wall",)],
            [("rss",), ("rss",)],
            [("bond", "work"), ("retained", "work")],
            [("support", "with_gauge")],
        ],
    ):
        for k, cols in enumerate(fields):
            for j, key in enumerate(cols):
                for i, q in enumerate([l, r][k]):
                    done = q["status"] == "complete"
                    mark = "x" if q["status"] in ("time", "budget") else "o" if j == 0 else "s"
                    color = C[k] if j == 0 else ["#58a4a2", "#d98848"][k]
                    ax.plot(
                        i + (k - 0.5) * 0.16 if len(fields) > 1 else i,
                        float(q[key]),
                        marker=mark,
                        ms=6,
                        mew=1.45,
                        color=color,
                        mfc=color if done else "white",
                        zorder=3,
                    )
        ax.set(xticks=range(8), xticklabels=SIZES, title=title, xlabel="Chain length", ylabel=unit)
        if unit in ("Seconds", "Bond dimension"):
            ax.set_yscale("log")
    items = [Line2D([], [], color=c, label=n, lw=3) for c, n in zip(C, NAMES)]
    for m, f, t in [
        ("o", "#495463", "Verified"),
        ("o", "white", "Ungraded"),
        ("x", "white", "Stopped"),
    ]:
        items.append(Line2D([], [], color="#495463", mfc=f, marker=m, ls="", label=t))
    fig.legend(
        handles=items, loc="upper left", bbox_to_anchor=(0.047, 0.923), ncol=6, frameon=False
    )
    fig.text(
        0.055,
        0.022,
        "Bottom panels use squares for work rank and access including center moves. RSS includes any in-process grading.\n"
        "Open markers lack a complete signed grade. Crosses show prefixes at the 180 s stop. Size spacing is categorical.",
        fontsize=9,
    )
    fig.savefig(HERE / "results.png", dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    draw()
