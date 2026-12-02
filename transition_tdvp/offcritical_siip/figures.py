"""Generate the study figures from versioned data tables."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from .comparison import read
from .reference_study import OUT

FIG = OUT.parent / "figures"
GREEN = "#176857"
ORANGE = "#ba5e24"
BLUE = "#335d9f"
GRAY = "#707478"
PAL = (ORANGE, "#ac7e03", BLUE, GREEN)


def finish(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=165, bbox_inches="tight")
    plt.close(fig)


def rank_study():
    fig, axes = plt.subplots(1, 3, figsize=(10.3, 3.35), constrained_layout=True)
    ring = read("ring_rank_path.csv")
    coh = read("sampled_rank_ranges.csv")
    for a, color in zip((0.15, 0.30, 0.44, 0.80), PAL):
        rows = sorted(
            (
                r
                for r in ring
                if float(r["alpha"]) == a
                and float(r["tolerance"]) == 0.001
                and float(r["through"]) == 8
            ),
            key=lambda z: int(z["n"]),
        )
        draw_rank(
            axes[0],
            rows,
            "necessary_rank",
            "sufficient_rank",
            color,
            rf"$\alpha={a:.2f}$",
        )
    for i, model in enumerate(("pump", "spin"), 1):
        for g, color in zip((0, 0.25, 1), (GRAY, ORANGE, GREEN)):
            rows = sorted(
                (
                    r
                    for r in coh
                    if r["model"] == model
                    and float(r["target"]) == 0.001
                    and float(r["rate"]) == g
                ),
                key=lambda z: int(z["n"]),
            )
            draw_rank(
                axes[i], rows, "necessary", "sufficient", color, rf"$\gamma={g:g}$"
            )
    for ax, name in zip(axes, ("SWSSB ring", "Fermion pump", "S120")):
        ax.set(title=name, xlabel="Physical sites")
        ax.grid(alpha=0.18)
        ax.legend(fontsize=8)
    axes[0].set_xticks([6, 8, 10, 12, 14, 16, 18, 20])
    axes[2].set_xticks([4, 6, 8, 10])
    axes[0].set_ylabel("Spatial bond at global error 0.001")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(
        [4, 8, 16, 32, 64, 128], labels=["4", "8", "16", "32", "64", "128"]
    )
    finish(fig, "spatial_cost.png")


def draw_rank(ax, rs, lo, hi, col, name):
    n = [int(r["n"]) for r in rs]
    lower = [int(r[lo]) for r in rs]
    upper = [int(r[hi]) for r in rs]
    ax.fill_between(n, lower, upper, color=col, alpha=0.13)
    ax.plot(n, upper, ".-", color=col, label=name)
    ax.plot(n, lower, ":", color=col, lw=1.1)


def fixed_cost():
    data = read("trajectory_comparison.csv")
    markers = ("o", "s", "^", "D")
    fig, axes = plt.subplots(1, 3, figsize=(10.3, 3.45), constrained_layout=True)
    for ax, model, rates, tag in zip(
        axes,
        ("ring", "pump", "spin"),
        ((0.15, 0.30, 0.80), (0, 1), (0, 1)),
        ("fixed_", "fixed", "fixed_n"),
    ):
        for i, r in enumerate(rates):
            if model == "ring":
                color = {0.15: ORANGE, 0.30: "#ac7e03", 0.80: GREEN}[r]
            else:
                color = GRAY if r == 0 else GREEN
            rows = [
                z
                for z in data
                if z["model"] == model
                and float(z["rate"]) == r
                and float(z["T"]) == 8
                and int(z["cap"]) == 4
                and z["complete"] == "True"
                and z["case"].startswith(tag)
            ]
            if model == "pump" and r == 0:
                rows = [
                    z
                    for z in data
                    if z["model"] == "pump"
                    and float(z["rate"]) == 0
                    and float(z["T"]) == 8
                    and int(z["cap"]) == 4
                    and z["complete"] == "True"
                    and z["case"] == "gapless" + z["n"]
                ]
            rows = sorted(rows, key=lambda z: int(z["n"]))
            if not rows:
                continue
            ax.plot(
                [int(z["n"]) for z in rows],
                [max(float(z["peak_lower"]), 1e-15) for z in rows],
                marker=markers[i],
                ls="none",
                color=color,
                label=(rf"$\alpha={r:.2f}$" if model == "ring" else rf"$\gamma={r:g}$"),
            )
            if model == "ring":
                counted = [
                    q
                    for q in read("ring_counts.csv")
                    if float(q["alpha"]) == r and int(q["n"]) >= 32
                ]
                ax.scatter(
                    [int(q["n"]) for q in counted],
                    [float(q["signed_lower_99_99_family"]) for q in counted],
                    marker="+",
                    color=color,
                    s=52,
                    linewidths=1.4,
                )
        ax.axhline(0.01, lw=1, ls=":", color="black", alpha=0.65)
        ax.set(
            yscale="log",
            xscale="log",
            xlabel="Physical sites",
            title={"ring": "SWSSB ring", "pump": "Fermion pump", "spin": "S120"}[model],
            xticks=(4, 8, 16, 32, 64),
        )
        ax.set_xticklabels(("4", "8", "16", "32", "64"))
        ax.grid(alpha=0.18)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Established lower bound on peak error")
    finish(fig, "fixed_bond.png")


if __name__ == "__main__":
    rank_study()
    fixed_cost()
