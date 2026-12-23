"""Display exact finite-ring support, signed drift and finite-size accuracy."""

from functools import lru_cache
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .ledger import packed


@lru_cache(None)
def journals():
    return {j["profile"]: j for j in packed()}


def get(backend, prep, n, a, b, dt=0.25, T=8, c=0, layout="natural"):
    key = f"trajectory_{backend}_{prep}_n{n}_a{a:g}_b{b}-{b}_c{c}_dt{dt:g}_t{T:g}"
    if backend == "tensor":
        key += "_" + layout
    return journals()[key + ".json.gz"]


def plot():
    colors = ["#186c74", "#007bb5", "#64833b", "#be682d", "#854aa3"]
    rates = (0.05, 0.15, 0.30, 0.44, 0.80)
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.4), constrained_layout=True)
    ax = axes[0, 0]
    for a, color in zip(rates, colors):
        ax.semilogy(
            range(3, 7),
            [
                get("dense", "uniform", 16, a, b, 0.125)["summary"]["peak"]
                for b in range(3, 7)
            ],
            "o-",
            color=color,
            label=f"{a:.2f}",
            ms=4,
            lw=1.6,
        )
    ax.set_xticks(range(3, 7))
    ax.set_xlabel("Buffer sites per side")
    ax.set_ylabel("Peak signed-root error")
    ax.set_title("A   Uniform odd, 16 sites", loc="left")
    ax.legend(title="α", ncol=2, fontsize=8)
    ax = axes[0, 1]
    for prep, color in zip(("uniform", "pairs"), colors):
        for b, sty in [(3, "--"), (4, "-")]:
            z = get("dense", prep, 12, 0.05, b)["scores"]
            ax.semilogy(
                [r["t"] for r in z[1:]],
                [r["signed"] for r in z[1:]],
                sty,
                color=color,
                label=f"{prep}, r={b}",
            )
    ax.set_xlabel("Physical time")
    ax.set_ylabel("Signed-root error")
    ax.set_title("B   Absorbing α = 0.05, 12 sites", loc="left")
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    z = get("dense", "uniform", 8, 0.05, 1, 0.125, 32)["scores"][1:]
    for k, label, col, sty in [
        ("signed", "Signed root", colors[0], "-"),
        ("unsigned", "Amplitude magnitude", colors[3], "--"),
        ("gauge_distance", "Distance to own positive root", colors[4], ":"),
    ]:
        ax.semilogy(
            [r["t"] for r in z],
            np.maximum(1e-12, [r[k] for r in z]),
            sty,
            label=label,
            color=col,
        )
    ax.set_ylim(1e-5, 3)
    ax.set_xlabel("Physical time")
    ax.set_ylabel("Global Frobenius distance")
    ax.set_title("C   Relaxation at α = 0.05, 8 sites, r = 1", loc="left")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for (a, prep), color in zip(
        [(0.05, "uniform"), (0.15, "uniform"), (0.8, "uniform"), (0.05, "pairs")],
        colors,
    ):
        data = [
            j["summary"]
            for j in journals().values()
            if j["summary"].get("method") == "adaptive"
            and j["summary"]["backend"] == "dense"
            and j["summary"]["metric"] == "loss"
            and j["summary"].get("policy", "gate") == "gate"
            and j["summary"]["n"] == 12
            and j["summary"]["prep"] == prep
            and j["summary"]["alpha"] == a
        ]
        data.sort(key=lambda s: s["mean_radius"])
        ax.semilogy(
            [s["mean_radius"] for s in data],
            [s["peak"] for s in data],
            "o-",
            color=color,
            label=f"{prep}, α={a:.2f}",
        )
    ax.set_xlabel("Mean selected buffer sites per side")
    ax.set_ylabel("Peak signed-root error")
    ax.set_title("D   Local CMI-loss buffer choice, 12 sites", loc="left")
    ax.legend(fontsize=8)
    for a in axes.flat:
        a.axhline(1e-2, color=".35", lw=0.8, alpha=0.8, ls="--")
        a.axhline(1e-3, color=".55", lw=0.8, alpha=0.7, ls=":")
        a.grid(axis="y", alpha=0.16)
    fig.savefig(Path(__file__).with_name("trajectories.png"), dpi=160)


if __name__ == "__main__":
    plot()
