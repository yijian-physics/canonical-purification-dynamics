"""Rebuild the cost, missed subspace and refinement panels from the distributed data."""

import gzip, json
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from .mesh import path, HERE
from .audit import timing_panel, mesh_audit
from .pilot import read

INK = "#152d43"
TEAL = "#027366"
AMBER = "#b34e1a"
BLUE = "#4157a3"
GOLD = "#cc8c18"
GRAY = "#688196"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#d2dce1",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 11,
    }
)


def main():
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.7))
    fig.subplots_adjust(left=0.079, right=0.969, top=0.846, bottom=0.089, wspace=0.24, hspace=0.49)
    fig.text(
        0.03, 0.94, "Where adaptation saves time and where it falls short", size=19, weight="bold"
    )
    fig.text(
        0.03,
        0.898,
        "Joint and always-wide have the same ceilings. All 12 early probes pass twice with both policies.",
        size=11,
    )
    for ax in axs.flat:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    a, b, c, d = axs.flat
    pairs = timing_panel()["pairs"]
    a.set_title("A   Solver time relative to always-wide")
    for i, p in enumerate(sorted(pairs, key=lambda r: r["ratio"])):
        color = TEAL if p["chosen"] == 6 else AMBER
        a.plot([i, i], p["rounds"], color=color, alpha=0.55, lw=2)
        a.plot(i, p["ratio"], "o", color=color, label={0: "6/6 only", 9: "Retried at 6/8"}.get(i))
    a.axhline(1, color=INK, ls="--", lw=1)
    a.set_xticks(range(12), [p["i"] + 1 for p in sorted(pairs, key=lambda p: p["ratio"])])
    a.set_xlabel("Timing case, sorted by ratio of summed times")
    a.set_ylabel("Joint / wide, two rounds")
    a.set_ylim(0.25, 2.36)
    a.legend(loc="upper left", frameon=False, fontsize=9)
    b.set_title("B   Increasing the cap after a good gate")
    cuts = [r["errors"] for r in read() if len(r["errors"]) > 1]
    wins = np.sum(np.array(cuts) + 2e-6 < 0.01, axis=0)
    b.plot(range(5), wins, "o-", color=TEAL, lw=2)
    for i, y in enumerate(wins):
        b.text(i, y + 0.8, str(y), ha="center", color=TEAL, weight="bold")
    b.set_xticks(range(5), [32, 48, 64, 80, 128])
    b.set_ylim(-1, 24)
    b.set_yticks([0, 5, 10, 15, 21])
    b.set_ylabel("Passes among 21 compression losses")
    b.set_xlabel("Split cap on the same uncut action")
    c.set_title("C   Twelve high-loss interiors")
    rows = sorted(json.loads((HERE / "interior.json").read_text()), key=lambda r: r["best"])
    for k, col, label in [
        ("pre", AMBER, "Pre-cut error"),
        ("outside", BLUE, "Outside span"),
        ("best", TEAL, "Optimal error"),
        ("train", GRAY, "Training residual"),
    ]:
        c.plot(range(1, 13), [r[k] for r in rows], "o-", ms=4, color=col, label=label)
    c.set_xlabel("Case, sorted by optimal six-site error")
    c.set_xlim(0.7, 12.3)
    c.axhline(0.01, ls="--", color=INK, lw=1)
    c.set_ylim(0.004, 0.0215)
    c.set_xticks(range(1, 13))
    c.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    c.legend(frameon=False, ncol=2, fontsize=8.5, loc="upper left")
    d.set_title("D   Long path at N = 7, V = 4, T = 2")
    rows = [r for r in mesh_audit.audit() if r["arm"] == "joint" and 1 <= r["i"] <= 3]
    for k, col, label, marker in [
        ("continuous", AMBER, "Endpoint error", "o"),
        ("uncut", BLUE, "Uncut vs split target", "x"),
        ("splitting", GRAY, "Splitting error", "D"),
    ]:
        d.semilogy(
            range(3),
            [r[k] for r in rows],
            marker=marker,
            color=col,
            ls="--" if k == "uncut" else "-",
            label=label,
        )
    d.axhline(0.01, color=INK, lw=1, ls=":")
    d.set_xticks(range(3), [r["h"] for r in rows])
    d.set_xlabel("Step ceiling, decreasing from left to right")
    d.set_ylim(0.00048, 0.11)
    d.set_yticks([0.001, 0.003, 0.01, 0.03, 0.06], ["0.1%", "0.3%", "1%", "3%", "6%"])
    d.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.savefig(HERE / "diagnostics.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
