"""Plot fresh paired legacy runs, keeping old failed controls separate."""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

if __package__:
    from .audit import HERE, compare
else:
    from audit import HERE, compare


def plot(out=HERE):
    rows = compare(out)
    groups = ["SWSSB TT", "S120 MPO", "pump Gaussian", "pump MPO"]
    runs = [r for g in groups for r in rows if r["backend"] == g and r["suite"] != "historical"]
    with plt.rc_context(
        {
            "font.size": 10,
            "text.color": "#1b283b",
            "axes.edgecolor": "#91a3b5",
            "axes.labelcolor": "#1b283b",
            "xtick.color": "#344b60",
            "ytick.color": "#344b60",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, axes = plt.subplots(2, 1, figsize=(10.6, 6.4), sharex=True)
        fig.subplots_adjust(left=0.102, right=0.974, bottom=0.15, top=0.79, hspace=0.19)
        fig.text(0.056, 0.945, "Legacy replays at fixed global accuracy", weight="bold", size=17)
        fig.text(0.057, 0.895, "39 paths with unchanged solver backends", size=11)
        fig.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    ls="",
                    marker="o",
                    mfc="none",
                    mec="#ba4a10",
                    ms=8,
                    mew=1.6,
                    label="Baseline",
                ),
                Line2D([], [], ls="", marker="o", color="#006886", ms=4, label="Candidate"),
                Line2D([], [], ls="", marker="s", color="#006886", ms=4, label="Through T = 8"),
            ],
            loc="upper right",
            bbox_to_anchor=(0.98, 0.93),
            frameon=False,
            ncol=3,
            columnspacing=1.0,
        )
        for ax in axes:
            ax.set_axisbelow(True)
            ax.set_xlim(0.25, len(runs) + 0.75)
            ax.set_yscale("log")
            ax.grid(axis="y", color="#d7e0e7", linewidth=0.7)
            ax.tick_params(which="both", length=0, pad=7)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ax.minorticks_off()
        axes[0].set_ylim(0.0017, 1.95)
        axes[0].set_ylabel("Peak signed error (%)", labelpad=13)
        axes[0].yaxis.set_major_locator(FixedLocator([0.003, 0.01, 0.03, 0.1, 0.3, 1]))
        axes[0].axhline(1.0, color="#995e28", lw=1, ls="--")
        axes[1].set_ylim(0.014, 950)
        axes[1].set_ylabel("Evolution time (s)", labelpad=12)
        axes[1].yaxis.set_major_locator(FixedLocator([0.03, 0.1, 1, 10, 100, 500]))
        axes[1].set_xticks(range(1, len(runs) + 1))
        axes[1].tick_params(axis="x", labelsize=8)
        for i, g in enumerate(groups):
            positions = [j for j, r in enumerate(runs, 1) if r["backend"] == g]
            axes[0].text(
                np.mean(positions),
                1.07,
                g,
                transform=axes[0].get_xaxis_transform(),
                ha="center",
                weight="bold",
            )
            if i % 2 == 0:
                for ax in axes:
                    ax.axvspan(
                        min(positions) - 0.5, max(positions) + 0.5, color="#eff4f7", zorder=-10
                    )
        for j, r in enumerate(runs, 1):
            marker = "s" if r["suite"] == "long" else "o"
            for ax, old, new, scale in [
                (axes[0], "peak_base", "peak_candidate", 100.0),
                (axes[1], "base_seconds", "candidate_seconds", 1.0),
            ]:
                ax.plot(j, float(r[old]) * scale, marker, mfc="white", mec="#ba4a10", mew=1.4, ms=8)
                ax.plot(j, float(r[new]) * scale, marker, color="#006886", ms=3.4)
        fig.text(
            0.102,
            0.056,
            "Case number by backend and run order. Pump MPO points include reference uncertainty.",
            size=9.5,
        )
        fig.savefig(Path(out) / "regressions.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    plot(parser.parse_args().out)
