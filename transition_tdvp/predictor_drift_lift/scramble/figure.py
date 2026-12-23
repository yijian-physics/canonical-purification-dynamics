"""First-attempt coverage and fixed-support diagnostics. No speed comparisons."""

import numpy as np
from matplotlib import pyplot as plt
from .analysis import build, HERE

INK, BLUE, TEAL, GOLD, GRAY = "#1a344b", "#4959a0", "#057361", "#b15524", "#708491"
METHODS = (
    ("adaptive", "Published lift", BLUE),
    ("joint", "Joint lift", TEAL),
    ("ranked", "Ranked S-II-P", GOLD),
)
DEPTH = [0, 1, 2, 4, 8, 16]


def draw():
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#cbdae3",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 10,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
        }
    )
    rows, paired, stats = build()
    primary = [r for r in rows if r["group"] == "primary"]
    fig, axs = plt.subplots(2, 2, figsize=(11.4, 8.3))
    fig.subplots_adjust(left=0.088, right=0.977, bottom=0.09, top=0.832, hspace=0.50, wspace=0.275)
    fig.text(0.026, 0.943, "Test B   |   Local prediction under scrambling", weight="bold", size=18)
    fig.text(
        0.026,
        0.90,
        "Cold XX exposure at fixed physical loss. First attempts include timeouts. Nested depths reuse the same circuit seed.",
        size=10.4,
    )
    for z in axs.flat:
        z.grid(axis="y", alpha=0.23)
        z.set_axisbelow(True)
    a, b, c, d = axs.flat
    a.set_title("A    Passing primary exposures by time")
    for arm, label, color in METHODS:
        times = sorted(
            r["total_attempted_s"] for r in primary if r["arm"] == arm and r["decision"] == "pass"
        )
        a.step(
            [min([0.001] + times), *times, 4],
            np.r_[0, np.arange(1, len(times) + 1), len(times)],
            where="post",
            label=f"{label}  ({len(times)})",
            color=color,
            lw=2,
        )
    a.set_xscale("log")
    a.set_xlim(0.0006, 5)
    a.set_ylim(-5, 249)
    a.set_yticks([0, 60, 120, 180, 240])
    a.set_xlabel("Charged seconds, varying machine load")
    a.set_ylabel("Guarded passes out of 240")
    a.legend(loc="upper left", fontsize=8.5, frameon=False)
    b.set_title("B    Seven sites, strong interaction")
    for arm, label, color in METHODS[:2] + (("joint", "Six-site optimum", GRAY),):
        data = [r for r in primary if r["case"] == "strong" and r["arm"] == arm]
        qty = "actual_optimum" if color == GRAY else "true_pre"
        values = np.array([[100 * r[qty] for r in data if r["depth"] == k] for k in DEPTH])
        assert values.shape == (6, 5)
        pos = np.arange(6)
        b.fill_between(pos, values.min(axis=1), values.max(axis=1), color=color, alpha=0.1)
        b.plot(pos, np.median(values, axis=1), lw=1.9, marker="o", ms=4, label=label, color=color)
    b.set_xlabel("Circuit depth, median and range over five seeds")
    b.set_ylabel("Pre-cut error (%)")
    b.axhline(1, color=INK, ls=":", lw=1)
    b.set_xticks(np.arange(6), DEPTH)
    b.set_ylim(0, b.get_ylim()[1] * 1.36)
    b.legend(loc="upper left", frameon=False, fontsize=8.5, ncol=2, columnspacing=1)
    for ax, field, title, ylabel in [
        (c, "target_error", "C    Forecast vs training residual", "Predicted target error (%)"),
        (d, "true_pre", "D    Action vs optimum", "Actual pre-cut error (%)"),
    ]:
        ax.set_title(title)
        xfield = "training" if field == "target_error" else "dstar"
        xlab = "Training residual (%)" if xfield == "training" else "Optimal error at six sites (%)"
        for arm, label, color in METHODS[:2]:
            part = [r for r in paired if r["arm"] == arm]
            ax.scatter(
                [100 * r[xfield] for r in part],
                [100 * r[field] for r in part],
                s=28,
                marker="o" if color == TEAL else "s",
                facecolors="none",
                edgecolors=color,
                label=label,
                alpha=0.8,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylabel)
        lower, upper = ax.get_xlim()
        ax.axhline(1, color=INK, ls=":", lw=1)
        ax.set_ylim(min(ax.get_ylim()[0], lower), ax.get_ylim()[1] * 2)
        ax.plot([lower, upper], [lower, upper], color=GRAY, lw=1, ls="--")
        ax.set_xlim(lower, upper)
        ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.savefig(HERE / "scrambling.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    draw()
