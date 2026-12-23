"""Regenerate the descriptive figure from the audited call archive."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from .audit import assess, load, HERE

INK, ORANGE, TEAL, BLUE, GOLD = "#173042", "#bb521c", "#00796f", "#405d9f", "#d49322"
LIME, GRAY, VIOLET = "#8eb671", "#97aac0", "#784782"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bccad2",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
    }
)


def summarize(rows):
    for r in rows:
        if r["row"][-1] != "main" or r["row"][0] < 7:
            continue
        by_arm = {a: assess(r, a, m) for a, m in {**r["calls"], **r["methods"]}.items()}
        if "68" not in by_arm:
            by_arm["68"] = by_arm["66"]
        yield by_arm


def draw(rows=None, out=HERE / "isolated.png"):
    records = list(summarize(load() if rows is None else rows))
    fig, axes = plt.subplots(2, 2, figsize=(12.3, 8.4))
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.109, top=0.825, hspace=0.64, wspace=0.24)
    a, b, c, d = axes.ravel()
    fig.text(0.023, 0.94, "Isolated probes at seven and nine sites", fontsize=19, weight="bold")
    fig.text(
        0.023,
        0.899,
        "Each of the 384 inputs is prepared independently. The same guarded 1% threshold applies to every arm.",
        fontsize=11,
    )
    for ax in axes.ravel():
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    a.set_title("A   Passes within a call-time limit")
    for arm, label, color, ls in (
        ("current", "Current", ORANGE, "-"),
        ("trigger", "Trigger", GOLD, "-"),
        ("wide", "Wide 128", BLUE, "--"),
        ("ranked", "Ranked", INK, ":"),
        ("joint", "Joint", TEAL, "-"),
    ):
        times = sorted(r[arm]["seconds"] for r in records if r[arm]["status"] == "pass")
        a.step(
            [0.0001, *times, 8.0],
            np.r_[0, np.arange(1, len(times) + 1), len(times)],
            where="post",
            label=label,
            color=color,
            ls=ls,
            lw=2 if arm == "joint" else 1.6,
        )
    a.set_xscale("log")
    a.set(
        xlabel="Charged seconds per input (concurrent runs)",
        ylabel="Passing inputs",
        xlim=(0.001, 9),
        ylim=(0, 390),
        yticks=[0, 96, 192, 288, 384],
    )
    a.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    b.set_title("B   Can the 4/6 residual flag a failed fit?")
    for group, label, color in ((0, "Below threshold", TEAL), (1, "Above threshold", ORANGE)):
        points = [
            (r["current"]["training"], r["current"]["numerical"] + r["current"]["margin"])
            for r in records
        ]
        x, y = zip(*[(x, y) for x, y in points if int(y >= 0.01) == group])
        b.scatter(
            np.maximum(x, 1.0e-6),
            np.maximum(y, 1.0e-6),
            s=14,
            color=color,
            alpha=0.7,
            label=label,
            lw=0,
        )
    for line in (b.axvline, b.axhline):
        line(0.01, color=INK, ls="--", lw=1)
    b.set(
        xscale="log",
        yscale="log",
        xlabel="Training residual (floor at 10⁻⁶)",
        ylabel="Guarded pre-cut error",
    )
    misses = [
        r["current"]
        for r in records
        if r["current"]["status"] != "pass"
        and r["68"]["status"] == "pass"
        and r["trigger"]["width"] == 4
    ]
    b.scatter(
        [m["training"] for m in misses],
        [m["numerical"] + m["margin"] for m in misses],
        s=65,
        edgecolor=INK,
        facecolor="none",
        linewidth=1.2,
        label=f"Missed rescues ({len(misses)})",
        zorder=5,
    )
    b.legend(loc="upper left", fontsize=9, frameon=False)
    c.set_title("C   Gate and fitting widths after retries")
    d.set_title("D   Largest newly retained bond per probe")
    xs = [(n, t) for n in (7, 9) for t in (0.2, 0.5, 1.0, 2.0)]
    bins = [
        [r["joint"] for r in records if (r["joint"]["n"], r["joint"]["t"]) == key] for key in xs
    ]
    for ax, labels, colors, classify in [
        (
            c,
            ["4/4", "4/6", "6/6", "6/8"],
            [GRAY, GOLD, TEAL, BLUE],
            lambda m: f"{m['width']}/{m['chosen_r']}",
        ),
        (
            d,
            ["≤16", "17–32", "33–64", "65–128"],
            [GRAY, TEAL, BLUE, ORANGE],
            lambda m: (
                "≤16"
                if m["split"] <= 16
                else "17–32"
                if m["split"] <= 32
                else "33–64"
                if m["split"] <= 64
                else "65–128"
            ),
        ),
    ]:
        pos = np.arange(len(xs))
        base = np.zeros(len(xs))
        for lab, color in zip(labels, colors):
            counts = np.array([sum(classify(m) == lab for m in cell) for cell in bins])
            ax.bar(pos, counts, bottom=base, width=0.72, label=lab, color=color)
            base += counts
        if ax == c:
            ax.scatter(
                pos,
                [sum(m["attempts"] > 1 for m in cell) for cell in bins],
                marker="D",
                color=INK,
                edgecolor="white",
                s=35,
                label="Retried",
                zorder=3,
            )
        ax.set(
            xticks=pos,
            xticklabels=[f"{t:g}" for n, t in xs],
            ylim=(0, 50),
            yticks=[0, 12, 24, 36, 48],
            ylabel="Inputs",
        )
        ax.axvline(3.5, color=INK, alpha=0.25, lw=1.0)
        for x, n in ((0.24, 7), (0.76, 9)):
            ax.text(x, -0.205, f"Preparation time, N = {n}", ha="center", transform=ax.transAxes)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            frameon=False,
            ncol=len(labels) + 1,
            fontsize=8.5,
            handlelength=1.5,
            columnspacing=1.2,
        )
    for ax in (c, d):
        ax.set_title(ax.get_title(loc="left"), y=1.105)
    fig.savefig(out, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    draw()
