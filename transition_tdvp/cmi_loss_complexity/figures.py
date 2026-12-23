"""Regenerate the main paper figures from audited summaries."""

import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from .analysis import load, table
from .interior import HERE, VSET

mpl.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": "#9fadb9",
        "axes.labelcolor": "#162d40",
        "text.color": "#162d40",
    }
)
colors = ["#3265a5", "#527aca", "#11958a", "#50534a", "#d07a14", "#b13150"]
teal, red, gold = colors[2], colors[5], colors[4]


def val(data, k):
    return np.array([float(r[k]) for r in data])


def setup(ax, title, xlabel, ylabel):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)


def loss_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(4e-10, 0.21)
    ax.set_xticks([1e-9, 1e-6, 1e-4, 0.01, 0.1])
    ax.axvspan(4e-10, 1e-4, color=teal, alpha=0.055)
    ax.axvline(1e-4, color=teal, lw=1, ls=":")
    ax.axvline(0.1, color=red, lw=1, ls=":")


def local(data):
    f, axes = plt.subplots(1, 3, figsize=(12.4, 3.96), layout="constrained")
    for a, title, key in zip(
        axes,
        ["A   Best four-site gate", "B   Fresh local fit", "C   V2 after compression"],
        ["opt", "refit", "lift"],
    ):
        setup(a, title, "CMI loss at width four (nats)", "Signed root distance (%)")
        loss_axis(a)
        a.set(yscale="log", ylim=(0.00008, 61))
        a.axhline(1, color="#333744", ls="--", lw=1)
        for v, c in zip(VSET, colors):
            sel = [r for r in data if r["v"] == v]
            a.scatter(
                np.maximum(val(sel, "loss"), 1e-9),
                np.maximum(0.00012, 100 * val(sel, key)),
                c=c,
                s=14,
                alpha=0.73,
                lw=0,
                label=f"{v:g}",
            )
        if key == "opt":
            x = np.logspace(-9, -0.9, 140)
            a.plot(x, 100 * np.sqrt(-2 * np.expm1(-x / 2)), c="#4a5569", lw=1.3)
            a.text(1e-7, 0.17, "CMI bound", fontsize=8, rotation=31)
    axes[1].legend(title="Interaction V", loc="lower center", frameon=False, ncol=2)
    f.savefig(HERE / "lift.png", dpi=165)
    plt.close(f)


def ranked(data):
    f, axes = plt.subplots(2, 2, figsize=(10.8, 7.0), layout="constrained")
    a, b, c, d = axes.flat
    setup(a, "A   Time at the fixed probe", "CMI loss at width four (nats)", "Solver seconds")
    loss_axis(a)
    for n, col in zip([5, 7, 9], [colors[0], teal, gold]):
        q = [r for r in data if r["n"] == n and r["ranked_status"] == "pass"]
        a.scatter(
            np.maximum(1e-9, val(q, "loss")),
            val(q, "ranked_s"),
            s=11,
            color=col,
            alpha=0.7,
            label=f"N = {n}",
        )
    for status, m, col in [("loss", "x", red), ("time", "|", "#2f3541")]:
        q = [r for r in data if r["ranked_status"] == status]
        a.scatter(
            np.maximum(1e-9, val(q, "loss")),
            val(q, "ranked_s"),
            s=27,
            color=col,
            marker=m,
            label={"loss": "Miss", "time": "Stop"}[status],
        )
    a.set(yscale="log", ylim=(0.004, 19))
    a.legend(loc="upper left", bbox_to_anchor=(0.12, 1), ncol=1, fontsize=8, framealpha=0.90)
    setup(
        b,
        "B   Nine-site accuracy and rank",
        "Output bond lower bound at 1%",
        "Guarded distance (%)",
    )
    b.axvline(80, ls=":", c="#393f4a")
    b.axhline(1, ls="--", c="#393f4a")
    for status, col in [("pass", teal), ("loss", red)]:
        q = [r for r in data if r["n"] == 9 and r["ranked_status"] == status]
        b.scatter(
            val(q, "output"),
            100 * val(q, "ranked"),
            s=16,
            color=col,
            alpha=0.8,
            label="Pass" if status == "pass" else "Miss",
        )
    q = [r for r in data if r["n"] == 9 and r["ranked_status"] == "time"]
    b.scatter(
        val(q, "output"),
        np.full(len(q), 8),
        c="#393f4a",
        marker="|",
        s=39,
        label="Stop (top strip)",
    )
    b.set(yscale="log", ylim=(0.00009, 15))
    b.legend(frameon=False, loc="lower right", fontsize=8)
    setup(
        c, "C   Coverage by four-site loss", "Loss bin, all 576 primary inputs", "Physical probes"
    )
    groups = [
        lambda x: x <= 1e-4,
        lambda x: 1e-4 < x <= 0.001,
        lambda x: 0.001 < x <= 0.01,
        lambda x: x > 0.01,
    ]
    base = np.zeros(4)
    for status, col in [("pass", teal), ("loss", red), ("time", "#66758a")]:
        sizes = np.array(
            [sum(test(r["loss"]) and r["ranked_status"] == status for r in data) for test in groups]
        )
        bars = c.bar(
            range(4),
            sizes,
            bottom=base,
            color=col,
            width=0.64,
            label={"pass": "Pass", "loss": "Miss", "time": "Stop"}[status],
        )
        base += sizes
    c.set_xticks(range(4), ["≤.0001", "to .001", "to .01", "above .01"])
    c.legend(loc="upper left", frameon=False, fontsize=8)
    setup(
        d, "D   Matched size, motion and ranks", "Higher loss / lower loss", "Time ratio, same pair"
    )
    q = table("matched.csv")
    for n, col in zip([5, 7, 9], [colors[0], teal, gold]):
        z = [r for r in q if float(r["n"]) == n]
        d.scatter(
            val(z, "loss1") / np.maximum(val(z, "loss0"), 1e-10),
            val(z, "ratio"),
            c=col,
            s=28,
            label=f"N = {n}",
        )
    d.set(xscale="log", yscale="log", ylim=(0.1, 10))
    d.axhline(1, c="#393f4a", lw=1, ls="--")
    d.legend(loc="lower right", frameon=False, fontsize=8)
    f.savefig(HERE / "ranked.png", dpi=165)
    plt.close(f)


if __name__ == "__main__":
    rows = [x for x in load() if x["kind"] == "main" and x["n"] <= 9]
    local(rows)
    ranked(rows)
