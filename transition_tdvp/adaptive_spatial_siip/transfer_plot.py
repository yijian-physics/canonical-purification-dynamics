"""Direct signed accuracy and cost on a common six-site physical input."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .transfer_audit import audit
from .transfer_runs import OUT


def plot(folder):
    rows = audit(folder)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.7), layout="constrained", sharey=True)
    labels = [
        "SWSSB · seeded",
        "SWSSB · pair",
        "S120 · biased",
        "S120 · pair",
        "Pump · vacuum",
        "Pump · thermal",
    ]
    x = np.arange(len(labels))
    styles = [
        ("legacy", "Prior backend", "#60748b", "s", -0.19),
        ("full-core", "Full core", "#bc682c", "^", 0.0),
        ("spatial", "Adaptive MPO", "#007f75", "o", 0.19),
    ]
    for solver, label, color, marker, offset in styles:
        cohort = [r for r in rows if r["group"] == "direct" and r["solver"] == solver]
        times = np.array([r["sec"] for r in cohort])
        low = np.array([r["lo"] for r in cohort])
        high = np.array([r["hi"] for r in cohort])
        errors = np.array([r["peak_upper"] for r in cohort])
        ok = np.array([bool(r["passed"]) for r in cohort])
        left.scatter(
            errors[ok], (x + offset)[ok], s=35, marker=marker, c=color, label=label, zorder=3
        )
        if not np.all(ok):
            left.scatter(errors[~ok], (x + offset)[~ok], s=35, marker="x", c=color, zorder=3)
        right.errorbar(
            times[ok],
            (x + offset)[ok],
            xerr=(times[ok] - low[ok], high[ok] - times[ok]),
            fmt=marker,
            ms=5,
            c=color,
            capsize=3,
            lw=1.1,
            zorder=3,
        )
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_xscale("log")
        ax.grid(axis="x", color="#dcdfe9", lw=0.8)
        for j in [0, 2, 4]:
            ax.axhspan(j - 0.49, j + 0.49, color="#f2f5fb", zorder=0)
    left.set_yticks(x, labels)
    left.set_ylim(5.6, -1.55)
    left.axvline(0.01, ls="--", color="black", lw=1)
    left.text(0.01, -0.52, " 1%", ha="left", color="black", fontsize=9)
    left.set_xlabel("Peak signed distance + numerical margin")
    right.set_xlabel("Setup and integration time, seconds")
    left.set_title("a   Six-site global accuracy", loc="left", fontweight="bold")
    right.set_title("b   Cost of passing runs", loc="left", fontweight="bold")
    left.legend(
        loc="upper left", frameon=False, ncol=3, fontsize=8.5, handletextpad=0.25, columnspacing=0.9
    )
    right.text(
        0.02,
        0.96,
        "Median and range of three runs",
        ha="left",
        va="top",
        transform=right.transAxes,
        fontsize=9,
    )
    fig.savefig(folder / "direct.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    plot(parser.parse_args().out)
