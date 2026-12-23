"""Regenerate physical observer plots from the archived records."""

import matplotlib.pyplot as plt
import numpy as np
from .audit import load, stats, HERE


def draw():
    ink = "#173047"
    green = "#067b6f"
    orange = "#c25325"
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#c7d1db",
            "font.size": 10,
            "axes.labelcolor": ink,
            "text.color": ink,
            "ytick.color": "#506275",
            "xtick.color": "#506275",
            "legend.frameon": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.3))
    fig.subplots_adjust(left=0.092, right=0.97, top=0.84, bottom=0.095, hspace=0.52, wspace=0.29)
    fig.text(0.05, 0.943, "Physical loss and the best supported action", fontsize=19, weight="bold")
    fig.text(
        0.05,
        0.903,
        "Solid lines show the screened protocol. Dashed lines show the original spin dynamics. The primary window has six sites.",
        fontsize=10.8,
    )
    a, b, c, d = axes.ravel()
    for ax, title in zip(
        [a, b, c, d],
        [
            "A    Running maximum on nine sites",
            "B    Six-site loss through T = 2, screened",
            "C    Central XX exposure 1/8 on nine sites",
            "D    Best exact-input action at exposure 1/8",
        ],
    ):
        ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=11)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e7ed", linewidth=0.8)
        ax.tick_params(length=0, pad=5)
        ax.set_yscale("log")
        if ax != d:
            ax.axhline(1e-4, c=ink, ls=":", lw=1.3)
            ax.set_ylabel("Peak CMI loss (nats)")
        else:
            ax.axhline(1, c=ink, ls=":", lw=1.3)
            ax.set_ylabel("Peak optimal error (%)")
    for v, color, offset in [(0.5, green, -0.17), (1.4, orange, 0.17)]:
        for case, ls in [("screen", "-"), ("bare", "--")]:
            r = load(f"{case}-9-{v:g}")
            levels = {}
            for row in r["seq"]:
                levels[row["time"]] = max(levels.get(row["time"], 0), row["L"]["6"])
            a.plot(
                list(levels),
                np.maximum.accumulate(list(levels.values())),
                color=color,
                ls=ls,
                lw=2,
                label=f"V = {v}" if case == "screen" else None,
            )
            for ax, key, scale in [(c, "L", 1), (d, "opt", 100)]:
                ax.plot(
                    [4, 6, 8],
                    [scale * max(q[key][w] for q in r["finite"]) for w in "468"],
                    c=color,
                    ls=ls,
                    lw=2,
                    marker="o",
                    ms=5,
                )
                ax.set(xticks=[4, 6, 8], xlim=(3.68, 8.32), xlabel="Window width")
        for n in [7, 9, 13, 17]:
            if n <= 9:
                g = load(f"screen-{n}-{v:g}")
                val = max(row["L"]["6"] for row in g["seq"] if row["time"] <= 2)
                b.scatter(n + offset, val, color=color, s=38)
            else:
                rank = 112 if v == 0.5 else 80
                g = stats(load(f"TT-{n}-{v:g}-{rank}-8"))["6"]
                x = n + offset
                b.vlines(x, g["max_lower"], g["max_upper"], color=color, lw=2)
                b.scatter([x, x], [g["max_lower"], g["max_upper"]], marker="_", s=83, color=color)
    a.set(xlabel="Layer end time", xlim=(0, 2.05), ylim=(1e-8, 1e-2))
    a.legend(loc="lower right")
    b.set(xlabel="Number of spins", xlim=(6, 18), xticks=[7, 9, 13, 17], ylim=(2e-6, 2e-3))
    b.text(
        0.02,
        0.93,
        "Dots are direct values. Bars are bounds.",
        fontsize=9,
        transform=b.transAxes,
        va="top",
    )
    c.set_ylim(2e-8, 0.3)
    d.set_ylim(3e-5, 100)
    fig.savefig(HERE / "loss.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw()
