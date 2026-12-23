"""Endpoint CMI, individual finite channel losses and support diagnostics."""

import matplotlib.pyplot as plt
import numpy as np
from .observe import HERE, model, load, file

ink, teal, clay, blue = "#20364a", "#007769", "#bf562a", "#565bb2"
colors = [teal, clay, blue]


def draw():
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#aabaca",
            "axes.labelcolor": ink,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "legend.frameon": False,
            "font.size": 10,
        }
    )
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=0.081, right=0.97, top=0.84, bottom=0.09, hspace=0.48, wspace=0.27)
    fig.text(0.055, 0.94, "How far does a finite channel reach?", size=19, weight="bold")
    fig.text(
        0.055,
        0.897,
        "Physical observations for V = 0.5. Each bridge joins two identical five-site preparations. Errors are single-gate optima.",
        size=10.5,
    )
    a, b, c, d = axs.flat
    for ax, title in zip(
        axs.flat,
        [
            "A    Endpoint CMI after the bath",
            "B    Loss by bath channel at the crossing",
            "C    Loss by support width",
            "D    Best exact-input lift error",
        ],
    ):
        ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=11)
        ax.grid(axis="y", color="#dfe8ed")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=4)
    cases = [load(file(f"bath-{n}-0.5"))["rows"] for n in (5, 7, 9)]
    for t, color, label in zip(
        [0.2, model.TC, 1.2], colors, ["t = 0.2", r"$t_c=\log 2$", "t = 1.2"]
    ):
        a.plot(
            [4, 6, 8],
            [next(r["cmi"] for r in data if r["t"] == t) for data in cases],
            "-o",
            color=color,
            label=label,
            lw=2,
        )
    a.set(
        xlabel="Endpoint separation (sites)", xticks=[4, 6, 8], ylabel="CMI (nats)", ylim=(0, 0.9)
    )
    a.legend(loc="upper left", ncol=3, fontsize=9)
    bc = next(r for r in cases[-1] if r["t"] == model.TC)["rows"]
    for i, color in enumerate(colors):
        b.bar(
            np.arange(4) + (i - 1) * 0.246,
            [z["geom"][i]["loss"] for z in bc],
            width=0.235,
            color=color,
            label=f"W = {4 + 2 * i}",
        )
    b.set(
        xticks=np.arange(4),
        xticklabels=["0", "2", "4", "6"],
        xlabel="Channel start j (9 sites, zero-based)",
        ylabel="Loss (nats)",
        ylim=(0, 0.35),
    )
    b.legend(ncol=3, loc="upper left", fontsize=9)
    for ax in (b, c):
        ax.axhline(0.1, ls=":", color=ink, lw=1)
    for i, label in enumerate(
        ["Bath at crossing, j = 2", "Bridge at crossing", "Bridge at t = 0.2"]
    ):
        seq = [bc[1]["geom"], load(file("join-5-2"))["geom"], load(file("join-5-0"))["geom"]][i]
        for ax, k, scale in [(c, "loss", 1), (d, "opt", 100)]:
            ax.plot(
                [4, 6, 8], [z[k] * scale for z in seq], "-o", color=colors[i], label=label, lw=2
            )
            ax.set(xticks=[4, 6, 8], xlabel="Centered support width (sites)")
    c.set(ylabel="Loss (nats)", ylim=(-0.018, 0.46))
    d.set(ylabel="Optimal signed error (%)", ylim=(-1.5, 44))
    d.axhline(2, ls=":", color=ink, lw=1)
    for ax in (c, d):
        ax.legend(ncol=2, loc="upper left", fontsize=8.7)
    fig.savefig(HERE / "crossing.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw()
