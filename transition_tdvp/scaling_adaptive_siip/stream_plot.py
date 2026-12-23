"""Plot actual materialized source allocations separately from scheduler estimates."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .stream_bench import HERE, audit


def plot(folder):
    audit(folder)
    labels = {
        "pump24": "Pump 16",
        "ring": "Ring 16",
        "pump32": "Pump 32",
        "pump40": "Pump 64",
        "polarized": "S120 10",
    }
    rows = [json.loads((folder / f"{name}.json").read_text()) for name in labels]
    ranks = [max(r["old"]["ranks"]) for r in rows]
    x = np.arange(len(rows))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    old = np.array([r["old"]["traced_bytes"] / 2**20 for r in rows])
    new = np.array([r["stream"]["traced_bytes"] / 2**20 for r in rows])
    keep = np.array([k != "pump40" for k in labels])
    a = left.bar(x[keep] - 0.2, old[keep], 0.4, color="#5b6385", label="Original")
    b = left.bar(x + 0.2, new, 0.4, color="#008375", label="Streamed")
    for bars in (a, b):
        left.bar_label(bars, fmt="%.0f", fontsize=9, padding=3)
    left.text(2.9, 65, "*", ha="center", va="center", fontsize=18, color="#5b6385")
    left.set_title("Traced peak during full source projection", loc="left", fontsize=12)
    left.set_ylabel("Live allocations (MiB)")
    left.set_ylim(0, 770)
    left.legend(loc="upper left", frameon=False)
    peak = [r["stream"]["stream_peak"] / 1e6 for r in rows]
    cache = [r["stream"]["stream_cache"] / 1e6 for r in rows]
    right.axhline(6, ls="--", lw=1.35, color="#b55b26", label="Budget")
    right.scatter(x, peak, s=70, color="#008375", label="Total workspace", zorder=5)
    right.scatter(x, cache, s=55, color="#5b6385", marker="D", label="Suffix cache", zorder=5)
    right.set_ylim(0, 7.6)
    right.legend(loc="upper center", frameon=False, ncol=3, fontsize=9)
    right.set_ylabel("Million complex128 elements")
    right.set_title("Scheduled peak and cache maximum", loc="left", fontsize=12)
    for ax in (left, right):
        ax.set_xticks(x, [f"{d}\n{name}" for d, name in zip(ranks, labels.values())], fontsize=9)
        ax.set_xlabel("Peak input bond and system size")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linewidth=0.6, color="#d9dde5")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.set_xlim(-0.6, len(x) - 0.4)
    fig.savefig(folder.parent / "stream.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "stream_data")
    plot(p.parse_args().out)
