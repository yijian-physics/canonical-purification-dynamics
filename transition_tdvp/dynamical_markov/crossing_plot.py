"""Rebuild the spatial accuracy and runtime comparison from audited tables."""

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

from .crossing_audit import SIZES, audit, read
from .model import TC
from .spatial_crossing import OUT

colors = ["#5369af", "#008075", "#b64a29"]


def plot():
    rows = audit()
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#95a3b0",
            "text.color": "#1c3249",
            "axes.labelcolor": "#1c3249",
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "xtick.color": "#344b5b",
            "ytick.color": "#344b5b",
        }
    )
    fig, (a, b, c) = plt.subplots(
        1,
        3,
        figsize=(12.4, 3.8),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.18, 1, 1.0]},
    )
    for ax in (a, b, c):
        ax.grid(axis="y", color="#dce3e7", lw=0.75)
        ax.set_axisbelow(True)
    for ax in (a, b):
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([0.0001, 0.001, 0.01, 0.1, 1]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}%"))
        ax.axhline(1, color="#222d3d", ls="--", lw=1)
    a.set_ylim(0.00012, 2.3)
    b.set_ylim(0.001, 2.3)
    a.axvline(TC, color="#6b7c8c", lw=1, ls=":")
    a.text(TC - 0.027, 0.48, r"$t_c$", fontsize=11, ha="right")
    for n, col, style in zip(SIZES, colors, ["o", "s", "^"]):
        ts = read(f"standard_{n}_times.csv")
        a.plot(
            [r["t"] for r in ts],
            [100 * r["b_final"] for r in ts],
            marker=style,
            color=col,
            ms=4,
            lw=1.5,
            label=f"{n} spins",
        )
    a.legend(loc="lower right", frameon=False, fontsize=8.7)
    a.set(
        xlabel="Physical time", ylabel="Signed root error", xticks=[0, 0.2, 0.4, 0.6, 0.8, 1, 1.2]
    )
    a.set_title("a   Reconstructed endpoints", loc="left", pad=10)
    for style, mode, col in zip(["^", "o", "s"], ["fast", "standard", "refined"], colors[::-1]):
        sub = [r for r in rows if r["mode"] == mode]
        for ax, key in [(b, "peak"), (c, "median_s")]:
            y = [r[key] * (100 if key == "peak" else 1) for r in sub]
            ax.plot(SIZES, y, color=col, lw=1.5, marker=style, ms=5, label=mode.capitalize())
            if key == "median_s":
                ax.vlines(
                    SIZES, [r["lo_s"] for r in sub], [r["hi_s"] for r in sub], color=col, lw=2
                )
            ax.set(xlabel="Physical spins", xticks=SIZES, xlim=(13, 69))
    b.set_title("b   Peak over all steps", loc="left", pad=10)
    b.set_ylabel("Signed root error")
    c.set_title("c   Full schedule cost", loc="left", pad=10)
    c.set(ylabel="Solver time (s)", ylim=(0, 27))
    c.legend(frameon=False, loc="upper left")
    fig.savefig(OUT / "spatial_crossing.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot()
