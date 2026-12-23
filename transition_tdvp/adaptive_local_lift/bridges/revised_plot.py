"""Independent preparation through the second freeze, with all first-freeze failures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ...dynamical_markov.model import TC, TIMES
from .audit import read
from .geometry import DATA, HERE
from .revised import ARM, OUT


def plot():
    v1 = [r for r in read(DATA / "comparisons.csv") if r["variant"] == "main"]
    v2 = read(OUT / "comparisons.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.2))
    styles = (
        ("legacy", "Fixed 4 / 6", "#38516e", "o"),
        ("adaptive", "Adaptive V1", "#945e95", "^"),
        (ARM, "Adaptive V2", "#b85519", "s"),
        ("ranked", "Ranked S-II-P", "#00786e", "D"),
    )
    for arm, label, color, marker in styles:
        rows = sorted(
            [r for r in [*v1, *v2] if r["arm"] == arm and r["mode"] == "own" and r["n"] == 7],
            key=lambda r: r["t"],
        )
        assert [r["t"] for r in rows] == TIMES
        for axis, key, factor in [(a, "upper", 100), (b, "total_s", 1)]:
            axis.plot(
                range(12),
                [factor * r[key] for r in rows],
                marker + "-",
                color=color,
                ms=4.5,
                lw=1.5,
                label=label,
                markerfacecolor="none" if arm == "legacy" else color,
            )
    for axis in [a, b]:
        axis.set_yscale("log")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.axvline(TIMES.index(TC), color="#576570", ls=":", zorder=0)
        axis.set_xticks(np.arange(12))
        axis.set_xticklabels(
            [
                ".001",
                ".01",
                ".2",
                "−.1",
                "−.01",
                "−.001",
                "ln 2",
                "+.001",
                "+.01",
                "+.1",
                "1",
                "1.2",
            ],
            rotation=40,
            ha="right",
            fontsize=9,
        )
        axis.set_xlabel("Clock or signed offset from ln 2")
        axis.grid(axis="y", alpha=0.18)
    a.axhline(1, color="#b12d4a", ls="--", lw=1.1, zorder=0)
    a.set_ylabel("Guarded end-to-end error (%)")
    b.set_ylabel("Two preparations + join (s)")
    a.set_title("7 + 7 sites at all 12 clocks", loc="left", fontweight="bold")
    b.set_title("Cost including failed runs", loc="left", fontweight="bold")
    fig.legend(*a.get_legend_handles_labels(), frameon=False, ncol=4, loc="lower center")
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.31, top=0.89, wspace=0.22)
    fig.savefig(HERE / "revised.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
