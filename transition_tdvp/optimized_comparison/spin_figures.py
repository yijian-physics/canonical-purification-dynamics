"""S120 matched path, representation and initial-force convergence figure."""

import csv
import gzip
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .spin_runs import OUT


def main():
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8), constrained_layout=True)
    data = []
    for p in sorted(OUT.glob("*.json.gz")):
        with gzip.open(p, "rt") as f:
            data.append(json.load(f))
    curves = []
    for cap, color in ((16, "#00665e"), (24, "#946000"), (64, "#4f60a7")):
        r = next(
            p
            for p in data
            if p["summary"]["arm"] == "S-PCG"
            and p["config"]["n"] == 6
            and p["config"]["cap"] == cap
            and p["config"]["mesh"] == 1.25
            and p["config"]["policy"] == ("state-cap" if cap < 64 else "efficient")
        )
        obs = [z for z in r["scores"] if z["t"] > 0]
        ax[0].loglog(
            [z["t"] for z in obs],
            np.maximum([z["upper"] for z in obs], 1e-15),
            ".-",
            color=color,
            ms=3,
            label=f"root bond {cap}",
        )
        z = next(y for y in obs if y["t"] == 0.125)
        curves.append((cap, z["upper"], z["ttsvd"], z["rank_floor"]))
    ax[0].set(
        xlabel="Physical time",
        ylabel="Signed root error",
        title="Six-site evolution from opening",
    )
    ax[0].legend(fontsize=8)
    x, y, b, f = map(np.array, zip(*curves))
    ax[1].semilogy(x, y, "o-", color="#00665e", label="evolved root")
    ax[1].semilogy(x, np.maximum(b, 1e-15), "s--", color="#946000", label="TT-SVD")
    ax[1].semilogy(
        x, np.maximum(f, 1e-15), "x:", color="#4f60a7", label="single-cut floor"
    )
    ax[1].set(
        xlabel="Stored root bond",
        ylabel="Signed root error",
        title="Six sites at t = 1/8",
    )
    ax[1].legend(fontsize=8)
    with (OUT / "opening_forces.csv").open() as ff:
        points = list(csv.DictReader(ff))
    for metric, marker in (
        ("identity", "x"),
        ("product", "s"),
        ("pair", "D"),
        ("local-spectrum", "o"),
    ):
        pts = [
            z
            for z in points
            if z["order"] == "6" and z["arm"] == "S-PCG" and z["metric"] == metric
        ]
        ax[2].semilogy(
            [int(z["budget"]) for z in pts],
            [float(z["relative_velocity"]) for z in pts],
            marker + "-",
            label=metric,
        )
    ax[2].set(
        xlabel="Krylov iteration ceiling",
        ylabel="Relative forward force error",
        title="Frozen six-site opening",
    )
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.25)
    fig.savefig(OUT / "spin_comparison.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
