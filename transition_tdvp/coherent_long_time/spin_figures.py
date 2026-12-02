"""Plot the best tested Gram certificates and analytically proved stationary tails."""

from pathlib import Path
import csv
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).parent


def main():
    rows = [
        json.loads(p.read_text())
        for p in (BASE / "results" / "spin_gram").glob("*.json")
    ]
    stationary = list(csv.DictReader((BASE / "results" / "spin_stationary.csv").open()))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    colors = ["#933c43", "#176f81", "#3b4d8d", "#398751"]
    for t, color in zip((0.5, 1.0, 2.0, 4.0), colors):
        data = [r for r in rows if r["t"] == t]
        ns = sorted({r["n"] for r in data})
        best = [
            min((r for r in data if r["n"] == n), key=lambda r: r["cp_bound"])
            for n in ns
        ]
        axes[0].loglog(
            ns, [r["cp_bound"] for r in best], "o-", c=color, label=f"t={t:g}"
        )
    axes[0].axhline(0.0001, c=".45", ls=":", label="target 0.0001")
    axes[0].set(
        xlabel="physical sites",
        ylabel="signed-root upper bound",
        title="Positive Gram root, best tested bound",
    )
    for t, color in zip((4.0, 8.0, 16.0, 32.0), colors):
        data = sorted(
            [r for r in stationary if float(r["t"]) == t], key=lambda r: int(r["n"])
        )
        axes[1].loglog(
            [int(r["n"]) for r in data],
            [float(r["outward_signed_bound"]) for r in data],
            "s-",
            c=color,
            label=f"t={t:g}",
        )
    axes[1].axhline(0.0001, c=".45", ls=":")
    axes[1].set(
        xlabel="physical sites",
        ylabel="outward signed-root upper bound",
        title="Late-time dyadic identity",
    )
    for ax in axes:
        ax.grid(alpha=0.22)
        ax.legend(fontsize=8)
    dest = BASE / "figures"
    dest.mkdir(exist_ok=True)
    fig.savefig(dest / "spin_roots.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
