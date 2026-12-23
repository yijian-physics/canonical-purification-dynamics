"""Plot signed errors, spatial bond growth and actual matched work."""

from statistics import median

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .crossing_audit import OUT, TC, audit, read


def plot():
    _, _, clocks = audit(strict=False)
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
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.2, 3.75), layout="constrained")
    for ax in (a, b, c):
        ax.grid(axis="y", lw=0.7, color="#dde4eb")
        ax.set_axisbelow(True)
    for ax in (a, b):
        ax.set(
            xlabel="Physical time", xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2], xlim=(-0.015, 1.225)
        )
        ax.axvline(TC, ls=":", lw=1.0, color="#7b8594")
    for n, color, marker in [(5, teal, "^"), (7, blue, "s"), (9, red, "o")]:
        path = OUT / f"primary_candidate_{n}_0.5_0"
        points = read(path, "steps.csv.gz")
        spins = [r for r in points if r["phase"] == "A"]
        t = [r["t"] for r in spins]
        a.plot(t, [r["error"] for r in spins], color=color, lw=1.5, label=f"{n} spins")
        b.step(t, [r["bond"] for r in spins], where="post", color=color, lw=1.5)
        if (path / "layers.csv").is_file():
            layers = read(path, "layers.csv")
            a.scatter(
                [r["t"] for r in layers],
                [r["peak"] for r in layers],
                marker=marker,
                color=color,
                s=16,
                zorder=4,
                edgecolor="white",
                lw=0.25,
            )
            b.scatter(
                [r["t"] for r in layers],
                [
                    max(x["bond"] for x in points if x["phase"] == "B" and x["t"] == r["t"])
                    for r in layers
                ],
                marker=marker,
                color=color,
                s=16,
                zorder=4,
                edgecolor="white",
                lw=0.25,
            )
    a.axhline(0.01, color=ink, ls="--", lw=1.0)
    a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    a.set_ylim(-0.00025, max(0.0105, a.get_ylim()[1]))
    a.set_ylabel("Signed root error")
    a.legend(
        frameon=True,
        framealpha=1.0,
        edgecolor="none",
        borderpad=0.25,
        fontsize=8.3,
        loc="upper center",
        ncol=3,
        columnspacing=0.85,
        handlelength=1.6,
        handletextpad=0.35,
        bbox_to_anchor=(0.5, 0.95),
    )
    a.set_title("a   Interacting evolution", loc="left", pad=9)
    b.set_title("b   Stored bond dimension", loc="left", pad=9)
    b.set_ylabel("Largest spatial bond")
    b.set_ylim(bottom=0)
    for j, (alg, color, label) in enumerate(
        [("frozen", blue, "Fixed rank"), ("adaptive", teal, "Adaptive")]
    ):
        for i, n in enumerate((17, 33, 65)):
            rows = [r for r in clocks if r["algorithm"] == alg and r["n"] == n]
            elapsed = [r["total_s"] for r in rows if r["passed"] == "True"]
            if len(elapsed) != 3:
                continue
            mid = median(elapsed)
            c.bar(
                i + (j - 0.5) * 0.37,
                mid,
                0.34,
                color=color,
                label=label if i == 0 else None,
                yerr=[[mid - min(elapsed)], [max(elapsed) - mid]],
                error_kw=dict(lw=1.3, ecolor=ink, capsize=2.5),
            )
    c.set(
        xlabel="Physical spins",
        xticks=[0, 1, 2],
        xticklabels=["17", "33", "65"],
        ylabel="Elapsed seconds",
    )
    c.set_title("c   Full schedule at V = 0", loc="left", pad=9)
    c.legend(frameon=False, loc="upper left", fontsize=8.8)
    fig.savefig(OUT / "crossing.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot()
