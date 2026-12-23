"""Cross-validate scalar one-channel locality indicators by withholding an entire rate."""

import csv
import gzip
import json
from collections import defaultdict
from itertools import groupby

import numpy as np
from scipy.stats import spearmanr

from .locality import OUT, RATES

METRICS = (
    "one_site_cmi",
    "cmi",
    "endpoint_cmi",
    "parity_cmi",
    "collar1_loss",
    "collar2_loss",
    "cmi_loss",
)
BUDGETS = (0.01, 0.001, 0.0001)


def records(path):
    with gzip.open(path, "rt") as f:
        return [
            {k: (v if k in ("method", "prep") else float(v)) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def radius(curve, key, threshold):
    return next(
        (int(row["buffer"]) for row in curve if row[key] <= threshold),
        int(curve[-1]["buffer"]),
    )


def threshold_predictions(curves, target, metric, cutoff):
    train_y = np.array([radius(c, target, cutoff) for c in curves])
    alpha = np.array([c[0]["alpha"] for c in curves])
    # Candidate thresholds are fixed in advance, independent of the held-out rates.
    grid = np.r_[0, np.geomspace(1e-13, 2, 240)]
    vals = np.full((len(curves), max(len(c) for c in curves)), np.inf)
    for i, c in enumerate(curves):
        vals[i, : len(c)] = [x[metric] for x in c]
        # Fall back to the parity-complete support when no smaller width qualifies.
        vals[i, len(c) - 1] = 0.0
    preds = np.argmax(vals[:, :, None] <= grid, axis=1)
    errors = preds - train_y[:, None]
    folds = []
    for rate in RATES:
        train = alpha != rate
        losses = np.abs(errors[train]).mean(axis=0)
        best = int(np.argmin(losses))
        e = errors[~train, best]
        folds.append(
            dict(
                held_out=rate,
                threshold=float(grid[best]),
                count=len(e),
                abs_sum=int(abs(e).sum()),
                correct=int((e == 0).sum()),
                undersized=int((e < 0).sum()),
            )
        )
    total = sum(f["count"] for f in folds)
    return dict(
        metric=metric,
        target=target,
        cutoff=cutoff,
        mae=sum(f["abs_sum"] for f in folds) / total,
        exact=sum(f["correct"] for f in folds) / total,
        undersized=sum(f["undersized"] for f in folds) / total,
        folds=folds,
    )


def analysis():
    files = sorted(OUT.glob("locality_n*.csv.gz"))
    rows = [r for p in files for r in records(p)]

    def groupkey(row):
        return tuple(row[k] for k in ("n", "prep", "alpha", "center", "t", "exposure"))

    curves = [
        sorted(group, key=lambda r: r["buffer"])
        for _, group in groupby(sorted(rows, key=groupkey), groupkey)
    ]
    # Exclude exterior-one-bit cases and near-identity local events in correlations.
    proper = [
        r for r in rows if 3 + 2 * r["buffer"] < r["n"] - 1 and r["root_motion"] > 1e-8
    ]
    corr = []
    for name in ("controlled", "optimal"):
        for metric in METRICS:
            v = [max(x[metric], 1e-12) for x in proper]
            e = [max(x[name], 1e-8) for x in proper]
            corr.append(
                dict(
                    target=name, metric=metric, rho=float(spearmanr(v, e)[0]), n=len(e)
                )
            )
    cv = [
        threshold_predictions(curves, name, metric, cut)
        for name in ("controlled", "optimal")
        for cut in BUDGETS
        for metric in METRICS
    ]
    varied = [r for r in rows if r["n"] == 10] + records(
        OUT / "locality_exposure_n10.csv.gz"
    )
    for row in varied:
        row["step_times_loss"] = row["exposure"] * row["cmi_loss"]
    varied_curves = [
        sorted(g, key=lambda r: r["buffer"])
        for _, g in groupby(sorted(varied, key=groupkey), groupkey)
    ]
    varying_cv = [
        threshold_predictions(varied_curves, "controlled", m, cut)
        for m in (*METRICS, "step_times_loss")
        for cut in BUDGETS
    ]
    # Predict whether a support suffices throughout an entire trajectory at small N.
    oracle_files = sorted(OUT.glob("locality_oracle_n*_t8_dt0.25.csv.gz"))
    trajectories = {}
    for f in oracle_files:
        for r in records(f):
            if r["method"] != "conditional_feedback":
                continue
            key = tuple(r[k] for k in ("n", "prep", "alpha", "buffer"))
            trajectories[key] = max(trajectories.get(key, 0.0), r["signed_split"])
    group = defaultdict(dict)
    for r in rows:
        key = tuple(r[k] for k in ("n", "prep", "alpha", "buffer"))
        if r["t"] > 8 or key not in trajectories:
            continue
        item = group[key[:-1]].setdefault(
            key[-1], dict(alpha=r["alpha"], buffer=r["buffer"], traj=trajectories[key])
        )
        for m in METRICS:
            item[m] = max(item.get(m, 0.0), r[m])
    tcurves = [
        list(sorted(c.values(), key=lambda r: r["buffer"])) for c in group.values()
    ]
    tcv = [
        threshold_predictions(tcurves, "traj", m, cut)
        for m in METRICS
        for cut in BUDGETS[:2]
    ]
    return dict(
        samples=len(rows),
        source_curves=len(curves),
        sizes=sorted({int(r["n"]) for r in rows}),
        single_gate_spearman=corr,
        single_gate_width_cv=cv,
        variable_exposure_width_cv=varying_cv,
        trajectory_curves=len(tcurves),
        trajectory_width_cv=tcv,
    )


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = max(
        OUT.glob("locality_n*.csv.gz"),
        key=lambda p: int(p.stem.split("_n")[-1].split(".")[0]),
    )
    rows = records(f)
    n = int(rows[0]["n"])
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.1), sharex=True, layout="constrained")
    colors = [*plt.cm.viridis(np.linspace(0.05, 0.88, 5)), "#525252"]
    for i, prep in enumerate(("uniform", "pairs")):
        for j, (metric, label) in enumerate(
            (
                ("cmi", "Ordinary CMI (nats)"),
                ("parity_cmi", "Parity-conditioned CMI (nats)"),
                ("controlled", "One-gate signed error"),
            )
        ):
            ax = axes[i, j]
            for a, color in zip(RATES, colors):
                group = [
                    r
                    for r in rows
                    if r["alpha"] == a
                    and r["t"] == 8
                    and r["prep"] == prep
                    and r["center"] == 1
                    and 3 + 2 * r["buffer"] < n - 1
                ]
                if max(r[metric] for r in group) < 1e-13:
                    continue
                ax.semilogy(
                    [r["buffer"] for r in group],
                    [max(r[metric], 1e-14) for r in group],
                    ".--" if a == 1 else ".-",
                    color=color,
                    label=f"{a:g}",
                )
            ax.grid(which="major", alpha=0.18)
            if i == 0:
                ax.set_title(label)
            if i == 1:
                ax.set_xlabel("Buffer sites per side")
            if j == 0:
                ax.set_ylabel("Uniform odd" if i == 0 else "Independent even pairs")
    axes[0, 0].legend(title=r"$\alpha$", fontsize=8, ncol=2)
    fig.suptitle(f"Periodic SWSSB, N={n}, t=8, local channel exposure 0.125")
    fig.savefig(OUT.parent / "locality.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    (OUT / "locality_predictors.json").write_text(
        json.dumps(analysis(), indent=2, allow_nan=False) + "\n"
    )
    figure()
