"""Reproduce the fixed-rank diagnostics from audited rows."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .diagnostic_audit import OUT, TIMES, audit


def plot():
    groups, capacity = audit()
    rows = [r for r in groups[5, "site", 1] if 0.01 <= r["t"] <= 0.2]
    fine = [r for r in groups[5, "site", 8] if 0.01 <= r["t"] <= 0.2]
    ts = [r["t"] for r in rows]
    ink, teal, red, blue = "#233953", "#007c75", "#c45029", "#5b65ae"
    plt.rcParams.update(
        {
            "font.size": 9.3,
            "axes.labelcolor": ink,
            "axes.edgecolor": "#93a2b5",
            "xtick.color": "#3b4c5e",
            "ytick.color": "#3b4c5e",
            "text.color": ink,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    for ax in (a, b, c):
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.75, color="#dce3e7")
        ax.set_xlabel("Spin time")
    for ax in (a, b):
        ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
        ax.set_xlim(0, 0.204)
    a.axhline(0.01, color=ink, ls="--", lw=1.0)
    a.plot(ts, [r["error"] for r in rows], label="One site", color=red, marker="o", ms=4)
    a.plot([r["t"] for r in fine], [r["error"] for r in fine], label="Eight substeps", color=ink)
    for k, col, mark in [(4, blue, "s"), (8, teal, "^")]:
        a.plot(
            ts,
            [capacity[5, t][f"tt{k}"] for t in ts],
            label=f"Static TT-SVD, cap {k}",
            color=col,
            marker=mark,
            ms=3.8,
        )
    a.set_ylim(-0.0005, 0.029)
    a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    a.set_ylabel("Signed root error")
    a.set_title("a   Refinement on five spins", loc="left", pad=9)
    a.legend(loc="upper left", frameon=False, fontsize=8.6)
    for k, col, mark, label in [
        ("ambient", red, "o", "Full physical"),
        ("projected", teal, "s", "Site projected"),
    ]:
        b.plot(ts, [r[k] for r in rows], color=col, marker=mark, label=label, ms=4)
    b.set_yscale("log")
    b.set_ylabel("Relative residual")
    b.set_ylim(1.0e-10, 1.0)
    b.legend(loc="lower right", frameon=False, fontsize=8.6)
    b.set_title("b   Same accepted states", loc="left", pad=9)
    for n, col, mark in [(5, teal, "^"), (7, blue, "s"), (9, red, "o")]:
        c.plot(
            TIMES,
            [capacity[n, t]["needed"] for t in TIMES],
            label=f"{n} spins",
            color=col,
            marker=mark,
            ms=4,
        )
    c.axhline(20, color=ink, ls="--", lw=1.0)
    c.text(0.02, 20.8, "Coupled cap", color=ink, fontsize=8.2)
    c.set(xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2], ylim=(0, 34), ylabel="Necessary bond for 1%")
    c.legend(loc="upper left", frameon=False, fontsize=8.6, handlelength=1.4, handletextpad=0.4)
    c.set_title("c   Single-cut bound", loc="left", pad=9)
    fig.savefig(OUT / "failure.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot()
