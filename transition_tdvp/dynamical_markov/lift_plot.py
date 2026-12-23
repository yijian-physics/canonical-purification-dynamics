"""Rebuild the local lift diagnostics from compact CSVs."""

import csv

import matplotlib.pyplot as plt
import numpy as np

from .lift_run import OUT, TC

COLORS = ["#BD532A", "#007986", "#504190"]
INK = "#213440"


def records(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def values(rows, key):
    return np.array([float(x[key]) for x in rows])


def decorate(ax, title):
    ax.set_title(title, loc="left", fontsize=12, pad=10, color=INK, weight="bold")
    ax.grid(axis="y", alpha=0.35, linewidth=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#A0ABB1")
    ax.tick_params(colors=INK, labelsize=9)


def main():
    endpoints = records("primary_endpoints") + records("refine_endpoints")
    prefixes = records("prefix_optimum")
    costs = [x for x in records("summary") if x["phase"] == "both" and x["n"] == "7"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    fig.subplots_adjust(left=0.08, bottom=0.105, right=0.985, top=0.838, wspace=0.22, hspace=0.51)
    fig.text(
        0.08, 0.949, "How fitted lifts accumulate error", fontsize=18, weight="bold", color=INK
    )
    fig.text(
        0.08,
        0.911,
        "Seven physical spins   /   Interacting chain, V = 0.5   /   Signed global root distance",
        color=INK,
    )
    for phase, ax, title in zip(
        ("A", "B"), axes[0], ["A   Continuous evolution", "B   Fixed-time reconstruction"]
    ):
        decorate(ax, title)
        for (w, r, cap), color in zip([(4, 6, 32), (6, 7, 32), (7, 7, 64)], COLORS):
            selected = [
                x
                for x in endpoints
                if x["n"] == "7"
                and float(x["V"]) == 0.5
                and x["phase"] == phase
                and int(x["cap"]) == cap
                and int(x["w"]) == w
            ]
            ax.semilogy(
                values(selected, "t")[1:],
                values(selected, "error")[1:],
                "o-",
                ms=3,
                color=color,
                label=f"Gate {w}  /  fit {r}  /  cap {cap}",
            )
        ax.axhline(0.01, color=INK, ls="--", lw=0.85)
        ax.axvline(TC, color=INK, ls=":", lw=0.9)
        ax.text(TC + 0.021, 1.0e-5, r"$t_c$", va="center", fontsize=9)
        ax.set(
            xlim=(-0.03, 1.23), ylim=(1.0e-9, 1.55), ylabel="Endpoint error", xlabel="Physical time"
        )
    axes[0, 0].legend(
        fontsize=8.8, loc="lower center", frameon=True, framealpha=1, edgecolor="none"
    )
    ax = axes[1, 0]
    decorate(ax, "C   Width-four gates on exact prefixes")
    for phase, marker in zip(("A", "B"), ("o", "^")):
        sub = [x for x in prefixes if float(x["V"]) == 0.5 and x["phase"] == phase]
        loss = np.maximum(values(sub, "loss"), 1.0e-9)
        for key, c in [("best", COLORS[1]), ("implemented", COLORS[0])]:
            ax.scatter(
                loss,
                np.maximum(values(sub, key), 1.0e-8),
                s=14,
                alpha=0.68,
                marker=marker,
                label=phase + ("  optimum" if key == "best" else "  fitted"),
                c=c,
                linewidths=0,
            )
    ax.set(xscale="log", yscale="log", xlabel="CMI loss per channel (nats)", ylabel="Gate error")
    ax.legend(
        loc="upper left", frameon=False, fontsize=8, ncol=2, columnspacing=0.4, handletextpad=0.15
    )
    ax = axes[1, 1]
    decorate(ax, "D   Pricing A and all B endpoints")
    for j, label in enumerate(["Local fit", "Full fit, narrower gate", "Full gate"]):
        sub = [
            x
            for x in costs
            if float(x["V"]) == 0.5 and (int(x["r"]) == 7) + (int(x["w"]) == 7) == j
        ]
        t = values(sub, "med_s")
        ax.errorbar(
            t,
            values(sub, "peak"),
            xerr=(t - values(sub, "lo_s"), values(sub, "hi_s") - t),
            fmt=("o", "^", "s")[j],
            ms=5,
            alpha=0.88,
            label=label,
            color=COLORS[j],
            lw=1,
        )
    ax.axhline(0.01, color=INK, ls="--", lw=0.85)
    ax.text(0.41, 0.012, "1% target", fontsize=9, color=INK)
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Solver wall time (s)",
        ylabel="Peak error including prefixes",
        ylim=(0.0014, 1.25),
    )
    ax.legend(frameon=False, fontsize=8.7, loc="lower left", bbox_to_anchor=(0, -0.01))
    for ext in ("pdf", "png"):
        fig.savefig(
            OUT / ("lift." + ext),
            dpi=170,
            metadata={"CreationDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
