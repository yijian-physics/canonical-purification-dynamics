"""Descriptive performance and failure diagnostics; no feedback to any solver."""

import csv

import numpy as np
from scipy.stats import rankdata
from .audit import HERE, assess, held_ok, read, table


def diagnostic(data, arm, kind, group):
    cases = [g for g in data if g[arm]["kind"] == kind]
    if group == "feasible":
        cases = [g for g in cases if g[arm]["selected_d"] + g[arm]["margin"] < 0.01]
    if group == "moving low":
        cases = [g for g in cases if held_ok(g[arm])]
    rows = [g[arm] for g in cases]
    bad = np.array([r["peak"] >= 0.01 for r in rows])
    nb = int(sum(bad))
    ng = len(rows) - nb
    for key in ("training", "check", "gap", "leak", "displacement", "outside", "missed"):
        if key == "leak" and arm == "V2":
            continue
        score = np.array([r[key] for r in rows])
        auc = (rankdata(score)[bad].sum() - nb * (nb + 1) / 2) / (nb * ng) if nb * ng else None
        yield dict(
            kind=kind,
            arm=arm,
            group=group,
            metric=key,
            online=int(key not in ("outside", "missed")),
            count=len(rows),
            misses=nb,
            auc=auc,
            lt_1pct=sum(score < 0.01),
            lt_1pct_misses=sum(bad & (score < 0.01)),
        )


def figures(data):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9BAAB6",
            "axes.labelcolor": "#344458",
            "xtick.color": "#344458",
            "ytick.color": "#344458",
            "text.color": "#172B3B",
        }
    )
    primary = [g for g in data if g["V2"]["kind"] == "main"]
    high = [g for g in data if g["V2"]["kind"] == "high"]
    arms = ["V2", "single", "combined", "ranked"]
    colors = ["#b24b1e", "#96b7c9", "#087975", "#343676"]
    labels = ["V2", "Single context", "Combined", "Ranked S-II-P"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.35))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.105, top=0.87, wspace=0.235, hspace=0.6)

    def heading(ax, title):
        ax.set_title(title, loc="left", fontsize=12, pad=9, fontweight="bold")
        ax.set_axisbelow(True)

    def bars(ax, title, groups, ticks):
        heading(ax, title)
        x = np.arange(len(groups))
        ax.grid(axis="y", alpha=0.23)
        for i, a in enumerate(arms):
            rates = [np.mean([g[a]["status"] == "pass" for g in group]) for group in groups]
            ax.bar(x + (i - 1.5) * 0.195, rates, 0.185, color=colors[i], label=labels[i], zorder=2)
        opt = [
            np.mean([g["V2"]["opt"] + g["V2"]["margin"] < 0.01 for g in group]) for group in groups
        ]
        ax.scatter(
            x,
            opt,
            color="#152631",
            marker="_",
            s=340,
            linewidth=2,
            zorder=5,
            label="Optimal at four sites",
        )
        ax.set_xticks(x, ticks)
        ax.set_ylim(0, 1.045)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylabel("Guarded pass rate")

    vs = [0, 0.25, 0.5, 1, 2, 4]
    bars(
        axes[0, 0],
        "A   Interaction strength  ·  96 probes per V",
        [[g for g in primary if g["V2"]["v"] == v] for v in vs],
        [str(v) for v in vs],
    )
    bars(
        axes[0, 1],
        "B   Four-site CMI loss",
        [[g for g in primary if g["V2"]["bin"] == k] for k in ("low", "middle")] + [high],
        ["Low (68)", "Intermediate (508)", "High subset (12)"],
    )
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.987))
    ax = axes[1, 0]
    heading(ax, "C   Error outside the V2 training span")
    tight = [
        g for g in primary if g["V2"]["width"] == 4 and g["V2"]["chosen_r"] == g["combined"]["r"]
    ]
    z = np.array([g["V2"]["missed"] for g in tight]) * 100
    y = np.array([g["combined"]["external"] for g in tight]) * 100
    ax.plot([0, 14], [0, 14], color=colors[0], ls="--", label="Identity extension")
    ax.scatter(z, y, s=13, c=colors[2], alpha=0.58, edgecolors="none", label="Combined")
    ax.set(
        xlim=(-0.4, 13.0),
        ylim=(-0.45, 13.0),
        ylabel="Outside error (%)",
        xlabel="Missed displacement (%)",
    )
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(alpha=0.15)
    ax = axes[1, 1]
    heading(ax, "D   Rotated interacting inputs  ·  48 probes")
    for ix, group in enumerate(["intermediate", "low"]):
        rows = [
            g for g in data if g["V2"]["kind"] == "held" and held_ok(g["V2"]) == (group == "low")
        ]
        ax.scatter(
            [100 * g["V2"]["peak"] for g in rows],
            [100 * g["combined"]["peak"] for g in rows],
            s=29,
            c=colors[2 if ix else 3],
            marker="o" if ix else "^",
            alpha=0.84,
            label=f"{group.capitalize()} ({len(rows)})",
            edgecolors="white",
            linewidths=0.4,
        )
    for f in [ax.axhline, ax.axvline]:
        f(1.0, color="#546475", lw=1, ls="--")
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="V2 guarded error (%)",
        ylabel="Combined guarded error (%)",
    )
    ax.set_ylim(1.0e-4, 2.0)
    ax.grid(alpha=0.15)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.savefig(HERE / "isolated.png", dpi=165)
    print("Matched spans", len(tight))


def main():
    rows = [assess(r, a) for r in read() for a in r["calls"]]
    data = table(rows)
    stats = [
        q
        for arm in ("V2", "combined")
        for kind, group in (
            ("main", "all"),
            ("main", "feasible"),
            ("held", "all"),
            ("held", "moving low"),
        )
        for q in diagnostic(data, arm, kind, group)
    ]
    with (HERE / "diagnostics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(stats)
    figures(data)


if __name__ == "__main__":
    main()
