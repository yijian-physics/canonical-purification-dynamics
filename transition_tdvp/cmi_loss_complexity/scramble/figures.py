"""Paired seed ranges and cut-resolved diagnostics for fixed-loss probes."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .audit import audit, HERE, DEPTHS

NAVY = "#245591"
GREEN = "#008475"
RED = "#C24B38"
GOLD = "#AD7417"
GREY = "#7F869E"


def line(ax, x, a, label, color, band=True, stat=np.median, style="-"):
    v = stat(a, axis=0)
    ax.plot(x, v, lw=1.9, c=color, label=label, ls=style, marker="o", ms=4)
    if band:
        ax.fill_between(x, a.min(axis=0), a.max(axis=0), color=color, alpha=0.13, linewidth=0)


def grid(rows, case, mode="change", arm="ranked"):
    q = [r for r in rows if r["case"] == case and r["mode"] == mode and r["arm"] == arm]

    def get(k):
        return np.array([float(r[k]) for r in q]).reshape(5, 6)

    return get


def finish(fig, name):
    fig.tight_layout(pad=1.55)
    fig.savefig(HERE / (name + ".png"), dpi=145)
    plt.close(fig)


def main():
    rows, detail = audit()
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#a9b6c4",
            "axes.labelcolor": "#20374a",
            "text.color": "#20374a",
            "font.size": 9,
        }
    )
    fig, axs = plt.subplots(2, 3, figsize=(13.2, 7.1))
    a, b, c, e, f, g = axs.flat
    x = np.arange(len(DEPTHS))
    for ax in axs.flat:
        ax.set_xticks(x, DEPTHS)
        ax.set_xlabel("Circuit depth")
        ax.grid(axis="y", alpha=0.16)
    a.set_title("Largest drift across probes", loc="left")
    a.set_ylabel("Absolute change from depth zero")
    for k, t, col in [
        ("loss", "CMI loss", GREEN),
        ("optimum", "Optimum", NAVY),
        ("motion", "Displacement", GOLD),
    ]:
        y = np.array([float(r[k]) for r in rows if r["arm"] == "ranked"]).reshape(-1, len(DEPTHS))
        line(a, x, np.maximum(abs(y - y[:, 0:1]), 1.0e-16), t, col, False, np.max)
    a.set_yscale("log")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    a.set_ylim(4e-17, 3e-5)
    b.set_title("Changing the fit at zero loss", loc="left")
    b.set_ylabel("Guarded error (%)")
    for case, mode, arm, t, col in [
        ("extended", "preserve", "v2", "V2, preserve (11)", RED),
        ("uncoupled", "change", "v2", "V2, change (7)", NAVY),
        ("uncoupled", "change", "ranked", "Ranked, change (7)", GREEN),
    ]:
        line(b, x, 100 * grid(rows, case, mode, arm)("upper"), t, col)
    b.set_yscale("log")
    b.axhline(1, lw=1, ls="--", color=GREY)
    b.legend(frameon=False, fontsize=8, loc="center right")
    c.set_title("Changing the fit at fixed support", loc="left")
    c.set_ylabel("Guarded error (%)")
    c.set_yscale("log")
    for case, arm, t, col in [
        ("bridge_high", "6/8", "6/8, high loss", RED),
        ("bridge_low", "6/8", "6/8, low loss", NAVY),
        ("bridge_low", "v2", "V2, low loss at W = 6", GOLD),
        ("bridge_high", "ranked", "Ranked, high loss", GREEN),
    ]:
        line(c, x, 100 * grid(rows, case, "change", arm)("upper"), t, col)
    c.axhline(1, color=GREY, ls="--", lw=1)
    c.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.07))
    c.set_ylim(0.001, 90)
    e.set_title("Cost of the ranked solver", loc="left")
    e.set_ylabel("Isolated probe (ms)")
    e.set_yscale("log")
    for case, mode, t, col, style in [
        ("extended", "preserve", "Interior 11", NAVY, "-"),
        ("bridge_high", "change", "High, change", RED, "-"),
        ("bridge_low", "change", "Low, change", GREEN, "--"),
        ("bridge_high", "preserve", "High, preserve", GOLD, "-"),
    ]:
        line(e, x, 1000 * grid(rows, case, mode)("cost"), t, col, style=style)
    e.legend(frameon=False, loc="upper left", fontsize=8)
    e.set_ylim(2, 7000)
    f.set_title("The 11-site projected solve", loc="left")
    f.set_ylabel("Bond dimension")
    u = grid(rows, "extended", "preserve")
    for k, t, col in [
        ("work_rank", "Working", RED),
        ("max_rank", "Retained", NAVY),
        ("update_r001", "Update at 0.001", GREEN),
    ]:
        line(f, x, u(k), t, col)
    f.legend(frameon=False, loc="upper left", fontsize=8)
    g.set_title("11 sites, unchanged fit marginal", loc="left")
    g.set_ylabel("Value relative to depth zero")
    for k, t, col in [
        ("per_action_s", "Time per action", RED),
        ("max_dim", "Projected dimension", NAVY),
        ("matvecs", "Actions", GREEN),
    ]:
        y = u(k)
        line(g, x, y / y[:, 0:1], t, col)
    g.set_yscale("log")
    g.legend(frameon=False, loc="upper left", fontsize=8)
    finish(fig, "paired")

    fig, axs = plt.subplots(2, 3, figsize=(13.2, 6.9))
    for i, (case, mode, n, label) in enumerate(
        [
            ("extended", "preserve", 11, "Preserve, 11 sites"),
            ("bridge_high", "change", 16, "Change, 16 sites"),
        ]
    ):
        items = [
            r for r in detail if r["case"] == case and r["mode"] == mode and r["kind"] == "input"
        ]
        for j, (k, title) in enumerate(
            [
                ("r001", "Effective bond"),
                ("tail8", "Squared tail after rank 8"),
                ("entropy", "Operator entropy (nats)"),
            ]
        ):
            ax = axs[i, j]
            ax.set_title(label + " · " + title, fontsize=10, loc="left")
            ax.set_xticks([1, 3, 5, 7, 9] if n == 11 else [1, 3, 5, 7, 9, 11, 13, 15])
            ax.grid(axis="y", alpha=0.15)
            ax.set_xlabel("Cut after site (one-based)")
            if j == 1:
                ax.set_yscale("log")
            allvals = np.array([float(r[k]) for r in items]).reshape(5, 6, n - 1)
            for depth, col in [(0, GREY), (2, GOLD), (4, GREEN), (16, NAVY)]:
                line(
                    ax,
                    np.arange(1, n),
                    np.maximum(allvals[:, DEPTHS.index(depth), :], 1e-11),
                    f"D = {depth}",
                    col,
                )
            if j == 0:
                ax.legend(loc="upper left", fontsize=7, frameon=False, ncol=2)
                ax.set_ylim(0, 92)
    finish(fig, "cuts")


if __name__ == "__main__":
    main()
