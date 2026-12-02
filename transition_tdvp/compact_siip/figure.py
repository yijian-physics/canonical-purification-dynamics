"""Plot directly observed signed-root errors on the accepted clocks of the selected paths."""

import gzip
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
OUT = ROOT / "results"


def curve(ax, file, label, color, style="-"):
    with gzip.open(OUT / file, "rt") as stream:
        data = json.load(stream)
    if "scores" in data:
        points = [(r["t"], r["signed"]) for r in data["scores"]]
    else:
        points = [
            (r["t"], r["signed_error"] if "signed_error" in r else r["score"]["upper"])
            for r in data["rows"]
            if r["accepted"]
        ]
    if points[-1][0] != 8 or max(e for t, e in points) > 0.01:
        raise ValueError(f"expected a complete passing path: {file}")
    times, scores = zip(*[(t, s) for t, s in points if t > 0 and s > 0])
    ax.plot(times, scores, color=color, lw=1.9, ls=style, label=label)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True, layout="constrained")
    for a, c in (
        (0.15, "#2975a3"),
        (0.30, "#2b9266"),
        (0.44, "#a54048"),
        (0.80, "#ab7621"),
    ):
        curve(
            axes[0],
            f"ring_n20_a{a:g}_t8_compact_c20_i96_r1e-05_a0.0008.json.gz",
            f"α={a:g}",
            c,
        )
    for gamma, color in ((0, "#a54048"), (1, "#2975a3")):
        n = 12 if gamma == 0 else 64
        file = (
            "pump_g0_n12_positive.json.gz"
            if gamma == 0
            else "pump_g1_n64_replay.json.gz"
        )
        bond = 24 if gamma == 0 else 16
        curve(axes[1], file, f"γ={gamma}, N={n}, χ={bond}", color)
        if gamma == 1:
            curve(
                axes[1],
                "pump_cap12_tighter64.json.gz",
                "γ=1, N=64, χ=12",
                "#29645c",
                "--",
            )
        spin_n = 10 if gamma == 0 else 12
        curve(
            axes[2],
            f"opening_budget_n{spin_n}_g{gamma}_extra2.json.gz",
            f"γ={gamma}, N={spin_n}",
            color,
        )
    for ax, title in zip(
        axes, ["SWSSB ring, N=20", "Vacuum gain pump", "S120 spin chain"]
    ):
        ax.set(xscale="log", yscale="log", xlabel="Physical time", title=title)
        ax.axhline(0.01, color="#333333", ls=":", lw=1.1)
        ax.grid(alpha=0.18)
        ax.legend(loc="upper left" if ax is axes[0] else "lower left", fontsize=8)
    axes[0].set(ylabel="Signed-root error or upper bound", ylim=(1e-6, 0.025))
    fig.savefig(ROOT / "trajectories.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
