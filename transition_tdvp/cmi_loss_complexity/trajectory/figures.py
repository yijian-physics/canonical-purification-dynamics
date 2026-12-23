"""Read the audited branch and channel records."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from .campaign import ROOT
from .audit import read


def main():
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9db2c0",
            "axes.titleweight": "bold",
            "text.color": "#223641",
        }
    )
    f, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    natural = read(ROOT / "natural.csv.gz")
    joined = read(ROOT / "scores.csv")
    mesh = read(ROOT / "sensitivity/scores.csv")
    navy, teal, red = "#42588d", "#007769", "#bb3153"
    a, b, c = axes
    for arm, label, col, marker in (("lift", "V2", red, "o"), ("ranked", "Ranked", teal, "s")):
        rows = [r for r in natural if r["arm"] == arm and r["phase"] == "B"]
        a.scatter(
            [max(1e-10, float(r["loss4"])) for r in rows],
            [100 * (float(r["error"]) + 2e-6) for r in rows],
            marker=marker,
            s=13,
            c=col,
            alpha=0.65,
            label=label,
            linewidths=0,
        )
    a.set(xscale="log", xlabel="Four-site loss (nats)", ylabel="Guarded endpoint error (%)")
    a.set_title("Bath channels on own histories", loc="left", pad=10)
    a.legend(frameon=False)
    labels = ["Optimal", "Refit", "V2", "Ranked"]
    for i, p in enumerate((0.0, 0.5)):
        rows = [
            x
            for x in joined
            if x["producer"] == "ranked" and x["V"] == "64.0" and float(x["p"]) == p
        ]
        v = next(x for x in rows if x["arm"] == "lift")
        r = next(x for x in rows if x["arm"] == "ranked")
        y = [float(v["best4"]), float(v["refit"]), float(v["final"]), float(r["final"])]
        b.scatter(
            np.arange(4) + (-0.08 if i == 0 else 0.08),
            100 * np.array(y),
            marker=["o", "D"][i],
            c=[teal, red][i],
            label=f"p = {p:g}",
            s=43,
        )
    b.set(xticks=np.arange(4), xticklabels=labels, ylabel="Raw probe error (%)", ylim=(0.009, 45))
    b.set_title("Shared ranked input at V = 64", loc="left", pad=10)
    b.legend(loc="upper left", frameon=False)
    b.set_xlabel("Exact diagnostics and numerical outputs")
    for n, p, col, m in ((7, 0.0, teal, "o"), (5, 0.0, navy, "D"), (7, 0.5, red, "s")):
        rows = [r for r in mesh if int(r["n"]) == n and float(r["p"]) == p]
        xx = [int(r["steps"]) for r in rows]
        c.plot(
            xx,
            [100 * float(r["peak"]) for r in rows],
            color=col,
            marker=m,
            label=f"N = {n}, p = {p:g}",
            ms=4,
        )
    c.set(xscale="log", xlabel="Strang steps", ylabel="Guarded peak (%)", ylim=(0.13, 450))
    c.set_xticks(xx, [str(i) for i in xx])
    c.set_title("V2 from product, Vτ = 1", loc="left", pad=10)
    c.legend(loc="upper right", frameon=False, ncol=1, fontsize=7, handlelength=1)
    for ax in axes:
        ax.set_yscale("log")
        ax.axhline(1, ls="--", lw=1, c="#526674")
        ax.grid(axis="y", alpha=0.15)
    f.tight_layout(pad=1.3)
    f.savefig(ROOT / "trajectory.png", dpi=145)
    plt.close(f)


if __name__ == "__main__":
    main()
