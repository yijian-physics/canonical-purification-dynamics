"""Generate all overview figures from the audited tables only."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
BLUE, TEAL, GOLD, PURPLE, RED = "#35558c", "#00786d", "#b26609", "#82549b", "#b92d48"


def table(stem):
    with (ROOT / (stem + ".csv")).open() as f:
        return list(csv.DictReader(f))


def series(rows, k):
    return np.array([float(x[k]) for x in rows])


def plot_opts():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b5bfc9",
            "axes.labelcolor": "#293645",
            "axes.titleweight": "bold",
            "text.color": "#182c39",
            "xtick.color": "#405367",
            "ytick.color": "#405367",
        }
    )


def progress():
    data = table("prefixes")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.4))
    for name, label, color in [
        ("base", "Reviewed, cap 80", BLUE),
        ("8", "Reviewed, cap 8", GOLD),
        ("16", "Reviewed, cap 16", PURPLE),
        ("new", "Rank control, cap 80", TEAL),
    ]:
        rows = [
            x
            for x in data
            if int(float(x["n"])) == 17 and (x["arm"] == name or x["arm"] == name + ".0")
        ]
        t = series(rows, "t")
        hi = 100 * series(rows, "upper")
        lo = 100 * series(rows, "lower")
        a.fill_between(t, lo, hi, color=color, alpha=0.105, lw=0)
        a.plot(t, hi, "o-", label=label, color=color, lw=1.8, ms=3.2)
        a.scatter(t[lo >= 1], hi[lo >= 1], marker="x", color=RED, s=45, zorder=6)
        b.step(t, series(rows, "rank"), where="post", lw=1.6, color=color)
        b.plot(t, series(rows, "rank"), "o", ms=3.5, color=color)
    a.axhline(1, lw=1.25, ls="--", color=RED)
    a.set(ylabel="Guarded global error (%)", ylim=(0, 2))
    b.set(ylabel="Largest retained bond", ylim=(0, 48))
    for ax, title in zip(
        (a, b), ("Signed-root error at 17 sites", "Storage along the same trajectories")
    ):
        ax.set_title(title, loc="left", pad=12)
        ax.set(xlim=(-0.003, 0.203), xticks=np.arange(0, 0.201, 0.04), xlabel="Physical time")
        ax.grid(axis="y", alpha=0.2)
    fig.legend(
        *a.get_legend_handles_labels(),
        frameon=False,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.subplots_adjust(left=0.076, bottom=0.246, top=0.88, right=0.985, wspace=0.22)
    fig.savefig(ROOT / "prefix.png", dpi=175)
    plt.close(fig)


def costs():
    data = table("components")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})
    for i, (case, arm) in enumerate(
        [("pair", "base"), ("pair", "new"), ("seven", "base"), ("seven", "new")]
    ):
        rows = [x for x in data if x["case"] == case and x["arm"] == arm]
        r = sorted(rows, key=lambda x: float(x["time"]))[1]
        left = 0
        for key, label, c in [
            ("action_s", "Operator", BLUE),
            ("source_s", "Source", TEAL),
            ("retract_s", "Retraction", "#da9a37"),
            ("other", "Other", "#cbd2de"),
        ]:
            w = float(r[key]) if key != "other" else float(r["time"]) - left
            assert w >= 0
            a.barh(i, w, left=left, color=c, label=label if i == 0 else None, height=0.6)
            left += w
        a.text(left + 0.34, i, f"{left:.2f}", va="center", fontsize=9)
    a.set(
        yticks=range(4),
        yticklabels=["Pair · reviewed", "Pair · new", "A+B · reviewed", "A+B · new"],
        xlim=(0, 27.5),
        xlabel="Solver time (s)",
    )
    a.invert_yaxis()
    a.set_title("Median-time repeats", loc="left", pad=12)
    a.legend(
        frameon=False,
        ncol=4,
        fontsize=9,
        handlelength=1.3,
        columnspacing=1.15,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.19),
    )
    rows = table("crossings")
    for arm, label, color, marker in [
        ("base", "Reviewed", BLUE, "s"),
        ("new", "Rank control", TEAL, "o"),
    ]:
        primary = [
            x
            for x in rows
            if x["arm"] == arm and x["case"].startswith("primary_") and x["case"].endswith("_0.5")
        ]
        assert len(primary) == 3 and all(x["passed"] == "True" for x in primary)
        b.plot(
            [5, 7, 9],
            series(primary, "time"),
            marker=marker,
            color=color,
            label=label,
            ms=6,
            lw=1.6,
            fillstyle="none" if arm == "base" else "full",
        )
    b.set(
        yscale="log",
        xticks=[5, 7, 9],
        xlabel="Spin sites",
        ylabel="Solver time (s)",
        ylim=(1, 1800),
    )
    b.set_title("Complete interacting A+B", loc="left", pad=12)
    b.grid(axis="y", alpha=0.2)
    b.legend(frameon=False, loc="upper left", fontsize=9)
    fig.subplots_adjust(left=0.115, bottom=0.235, top=0.88, right=0.981, wspace=0.29)
    fig.savefig(ROOT / "cost.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    plot_opts()
    progress()
    costs()
