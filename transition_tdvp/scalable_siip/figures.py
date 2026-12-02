"""Publication figures from the archived matched-rank comparisons and timing receipts."""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

OUT = Path(__file__).parent / "results"
DEST = Path(__file__).parent / "figures"
COLORS = {"ring": "#24605a", "pump": "#a95323", "spin": "#355d94"}
NAMES = {"ring": "SWSSB ring", "pump": "Fermion pump", "spin": "S120"}


def finish(fig, name):
    DEST.mkdir(exist_ok=True)
    fig.savefig(DEST / name, dpi=155, bbox_inches="tight")
    plt.close(fig)


def representation():
    with (OUT / "representation_vs_evolution.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    choices = (
        ("ring", "path_12_0.44_0.16", 12, 12),
        ("pump", "eight_diffusion", 8, 4),
        ("spin", "refined_8_c8_1.0", 8, 8),
    )
    for ax, (model, case, n, cap) in zip(axes, choices):
        rs = sorted(
            (
                r
                for r in rows
                if r["case"] == case
                and r["model"] == model
                and float(r["t"]) > 0
                and int(r["bond"]) == cap
            ),
            key=lambda r: float(r["t"]),
        )
        if not rs:
            raise ValueError(case)
        t = [float(r["t"]) for r in rs]
        val = lambda name: np.maximum([float(r[name]) for r in rs], 1e-15)
        ax.fill_between(
            t,
            val("rank_floor"),
            val("achievable"),
            color="#b2b2aa",
            alpha=0.32,
            label="Spatial optimum interval",
        )
        ax.plot(
            t,
            val("achievable"),
            "s--",
            color="#65675c",
            ms=3,
            lw=1.2,
            label="Achievable approximation",
        )
        ax.fill_between(
            t, val("signed_lower"), val("signed_upper"), color=COLORS[model], alpha=0.3
        )
        ax.plot(
            t,
            val("signed_upper"),
            "o-",
            color=COLORS[model],
            ms=3,
            lw=1.8,
            label="Evolved signed error",
        )
        ax.set(
            xscale="log",
            yscale="log",
            title=f"{NAMES[model]}   N={n}, bond {cap}",
            xlabel="Physical time",
        )
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Global Frobenius error")
    axes[0].legend(fontsize=7)
    finish(fig, "representation.png")


def scaling():
    rows = json.loads((OUT / "stage_scaling.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.4), constrained_layout=True)
    for model, marker in zip(COLORS, ("o", "s", "^")):
        rs = sorted((r for r in rows if r["model"] == model), key=lambda r: r["n"])
        for i, (key, ylabel) in enumerate(
            (
                ("root_bytes", "Stored root (KiB)"),
                ("coordinates", "Real Galerkin coordinates"),
                ("median_warm_seconds", "Time for one force (s)"),
            )
        ):
            ax = axes[i]
            vals = [r[key] / (1024 if i == 0 else 1) for r in rs]
            ax.plot(
                [r["n"] for r in rs],
                vals,
                marker=marker,
                markerfacecolor="none",
                color=COLORS[model],
                ls=("--" if model == "pump" else "-"),
                label=NAMES[model],
            )
            if i == 2:
                ax.vlines(
                    [r["n"] for r in rs],
                    [min(r["seconds"][1:]) for r in rs],
                    [max(r["seconds"][1:]) for r in rs],
                    color=COLORS[model],
                    alpha=0.7,
                )
            ax.set(
                xlabel="Physical sites",
                ylabel=ylabel,
                yscale="log",
                xticks=[8, 16, 32, 64],
            )
            ax.grid(alpha=0.2)
    axes[2].legend(fontsize=8)
    finish(fig, "fixed_bond.png")


if __name__ == "__main__":
    representation()
    scaling()
