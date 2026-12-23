"""Reconstruct per-channel profile for the matched 120-second calibration series."""

from matplotlib import pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
from scipy.stats import spearmanr

from . import pilot
from .layer import DATA, ROOT, protocol, ref


def read(mode, root=DATA):
    path = root / f"pilot_{mode}_120"
    calls = ref.read(path / "calls.csv")
    states = ref.read(path / "steps.csv.gz")
    assert all(c["status"] == "complete" for c in calls) and len(calls) == 32
    for c in calls:
        k = int(c["k"])
        endpoint = [s for s in states if int(s["k"]) == k][-1]
        yield dict(
            mode=mode,
            channel=k + 1,
            backend=c["backend"],
            rank=int(c["max_rank"]),
            raw=float(endpoint["error"]),
            upper=float(endpoint["upper"]),
            loss=float(c["compression"]),
            rel=float(c["max_res"]),
            sec=float(c["dt"]),
            retry=int(c.get("strict_retries") or 0),
            actions=int(c["matvecs"]),
            action_s=float(c["action_s"]),
        )


def plot():
    inks = ["#AA4426", "#19745E", "#3A599D"]
    names = ["Relaxed", "Strict", "Retry on growth"]
    fig, axes = plt.subplots(1, 3, figsize=(11.3, 3.55))
    fig.subplots_adjust(left=0.055, right=0.988, bottom=0.18, top=0.72, wspace=0.27)
    labels = ["Largest retained bond", "Guarded endpoint error (%)", "Cumulative solver time (s)"]
    for ax, label in zip(axes, labels):
        ax.set_title(label, fontsize=10.5, loc="left", fontweight="bold", pad=10)
        ax.set_axisbelow(True)
        ax.set_xticks([1, 8, 16, 24, 32])
        ax.set_xlim(1, 32)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.grid(axis="y", color="#d8dfe5")
        ax.set_xlabel("Completed bath channels", labelpad=6, fontsize=9)
    axes[0].set_yticks([4, 8, 12, 16, 20])
    axes[1].set_yscale("log")
    axes[1].set_yticks([0.001, 0.003, 0.01, 0.03])
    axes[1].yaxis.set_major_formatter(ScalarFormatter())
    axes[1].minorticks_off()
    axes[2].set_ylim(bottom=0, top=100)
    for mode, label, ink, style in zip(pilot.MODES, names, inks, ["-", "-", "--"]):
        rows = list(read(mode))
        x = [r["channel"] for r in rows]
        series = [
            [r["rank"] for r in rows],
            [100 * r["upper"] for r in rows],
            np.cumsum([r["sec"] for r in rows]),
        ]
        for ax, y in zip(axes, series):
            ax.plot(x, y, color=ink, lw=2.3 if style == "-" else 1.6, ls=style, label=label)
        sub = [r for r in rows if r["backend"] == "midpoint"]
        for name in ("loss", "rel"):
            print(
                mode,
                len(sub),
                name,
                spearmanr([r[name] for r in sub], [r["raw"] for r in sub]).statistic,
            )
    fig.text(0.055, 0.9, "65 interacting spins at t = 0.001", fontweight="bold", fontsize=14)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.99, 0.98),
        fontsize=10,
    )
    fig.savefig(ROOT / "downstream.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
