"""Figures from audited rows. No simulation, model-specific dispatch or imputation."""

import csv
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
BLUE, RED, TEAL, GOLD = "#285790", "#ba432e", "#007565", "#b36c00"
DARK = "#1b3048"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#8d9aaa",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": DARK,
        "text.color": DARK,
        "axes.titlepad": 11,
        "legend.frameon": False,
        "ytick.color": DARK,
        "xtick.color": DARK,
        "ytick.major.size": 0,
    }
)


def read(f):
    with (HERE / f).open() as h:
        return list(csv.DictReader(h))


def vals(rows, k):
    return np.array([float(r[k]) for r in rows])


def layout(title, caption):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.83, bottom=0.13, wspace=0.265, hspace=0.53)
    fig.text(0.055, 0.936, title, fontsize=19, weight="bold")
    fig.text(0.055, 0.895, caption, fontsize=10)
    for a in ax.flat:
        a.grid(axis="y", color="#d6dfe8", lw=0.6)
        a.set_axisbelow(True)
    return fig, ax


def save(fig, name, caption):
    fig.text(0.055, 0.028, caption, fontsize=9)
    fig.savefig(HERE / name, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    g = read("scores.csv")
    d = [r for r in g if r["group"] == "main" and r["status"] == "pass"]
    tc = math.log(2)
    fig, ((a, b), (c, e)) = layout(
        "Prepared interacting chains  /  crossing and nearby clocks",
        "Projected policy  ·  1% signed-root limit at every prefix  ·  Spin preparation and independent observations excluded",
    )
    for kind, color, lab in [("layer", TEAL, "Layer"), ("second", BLUE, "Second map")]:
        rows = sorted(
            [r for r in d if r["kind"] == kind and float(r["t"]) == tc and float(r["V"]) == 0.5],
            key=lambda r: int(r["n"]),
        )
        for ax, x in [(a, vals(rows, "wall")), (b, 100 * vals(rows, "peak"))]:
            ax.plot(vals(rows, "n"), x, "o-", label=lab, color=color, lw=2)
            ax.set_xticks(range(7, 18, 2))
            ax.set_xlabel("Interacting spins")
    third = next(r for r in g if r["path"] == "third/bigl17v0.5k6-projected")
    assert third["status"] == "pass"
    for ax, val in [(a, float(third["wall"])), (b, 100 * float(third["peak"]))]:
        ax.scatter([17], [val], marker="D", s=45, color=GOLD, label="3 corrections")
    failed = next(r for r in g if r["path"] == "main/bigl17v0.5k6-projected")
    b.scatter([17], [100 * float(failed["peak"])], color=RED, s=65, marker="x", label="Stopped")
    b.axhline(1, color=RED, lw=1, ls="--")
    b.set_ylim(0, 1.45)
    b.set_title("B    Maximum guarded distance, V = 0.5")
    b.set_ylabel("Signed error (%)")
    a.set_yscale("log")
    a.set_title("A    Completed runs at the crossing, V = 0.5")
    a.set_ylabel("Solver wall time (s)")
    b.legend(loc="upper left", ncol=2, fontsize=8.5, bbox_to_anchor=(0, 0.99))
    a.legend(loc="lower right")
    for n, style in [(7, "--"), (9, "-")]:
        for v, col in [(0.5, BLUE), (1.4, RED)]:
            rows = sorted(
                [r for r in d if r["kind"] == "layer" and int(r["n"]) == n and float(r["V"]) == v],
                key=lambda r: float(r["t"]),
            )
            assert len(rows) == 12
            for ax, x in [(c, vals(rows, "wall")), (e, 100 * vals(rows, "peak"))]:
                ax.plot(
                    vals(rows, "t") - tc,
                    x,
                    linestyle=style,
                    marker="o",
                    ms=4,
                    color=col,
                    label=f"N={n}, V={v}",
                    lw=1.5,
                )
    for ax in [c, e]:
        ax.axvline(0, c="#888888", lw=1, zorder=0)
        ax.set_xscale("symlog", linthresh=0.001)
        ticks = [-0.5, -0.1, -0.01, -0.001, 0, 0.001, 0.01, 0.1, 0.5]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks], fontsize=8)
        ax.set_xlabel(r"Independent clock  $t-\ln 2$")
    c.set_title("C    Complete layer cost")
    c.set_yscale("log")
    c.set_ylabel("Solver wall time (s)")
    e.set_title("D    Complete layer accuracy")
    e.set_ylabel("Maximum signed error (%)")
    e.legend(loc="upper left", ncol=2, fontsize=9)
    e.set_ylim(0, 0.88)
    save(
        fig,
        "scaling.png",
        "A–B    Default runs and a three-correction follow-up. The cross marks the largest upper bound on a partial trajectory.     C–D    Time is linear within ±0.001 and logarithmic outside.",
    )

    fig, ((a, b), (c, e)) = layout(
        "Achieved accuracy and cost  /  nine interacting spins",
        "Single cold observations at V = 0.5 above  ·  All nominal nine-site layer maps below  ·  Spin preparation excluded",
    )
    for ax, key, title in [
        (a, "s9v0.5", "A    Isolated second mixture"),
        (b, "l9v0.5k6", "B    Complete critical layer"),
    ]:
        for group, arm, tag, color, marker in [
            ("base", None, "Prior settings", BLUE, "o"),
            ("main", None, "Projected", RED, "D"),
            ("variants", "tight", "Tighter", TEAL, "s"),
            ("variants", "other", "Ablations", GOLD, "^"),
        ]:
            subset = [
                r
                for r in g
                if r["key"] == key
                and r["group"] == group
                and r["status"] == "pass"
                and (arm is None or (r["path"].endswith("-tight")) == (arm == "tight"))
            ]
            ax.scatter(
                vals(subset, "peak") * 100,
                vals(subset, "wall"),
                marker=marker,
                s=58 if group != "variants" else 39,
                color=color,
                label=tag,
                alpha=0.9,
                zorder=4 if group == "main" else 2,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axvline(1, color=RED, lw=1, ls="--")
        ax.set_xlabel("Guarded peak signed error (%)")
        ax.set_ylabel("Solver wall time (s)")
        ax.set_title(title)
    b.legend(loc="lower left", fontsize=8.5, ncol=2)
    rows = [
        r
        for r in read("maps.csv")
        if r["path"].startswith("main/l9v") and r["status"] == "complete"
    ]
    assert len(rows) == 96
    for ax, k, label, subtitle in [
        (c, "lower4", "Four-site CMI loss (nats)", "C    Physical loss"),
        (e, "work", "Peak work bond", "D    Transient tensor size"),
    ]:
        for v, col in [(0.5, BLUE), (1.4, RED)]:
            u = [r for r in rows if float(r["V"]) == v]
            ax.scatter(vals(u, k), vals(u, "cpu"), color=col, label=f"V={v}", s=25, alpha=0.67)
        corr = spearmanr(vals(rows, k), vals(rows, "cpu"))[0]
        print(k, corr)
        ax.set_title(subtitle + f"    /    Spearman ρ = {corr:.2f}")
        ax.set_xlabel(label)
        ax.set_ylabel("Map CPU time (s)")
        ax.set_yscale("log")
    e.legend(loc="lower right")
    save(
        fig,
        "cost.png",
        "A–B    Passing jobs only. The dashed line is the 1% limit.     C–D    96 dependent map observations. Both working rank and CPU time depend on the solver.",
    )


if __name__ == "__main__":
    main()
