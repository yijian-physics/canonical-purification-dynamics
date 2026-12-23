"""Test whether local loss ranks left/right allocations at the same total support."""

import argparse
import csv
import gzip
import json
from collections import defaultdict

import numpy as np
from scipy.integrate import trapezoid
from scipy.stats import spearmanr

from .locality import OUT, cmi, controlled, event, references, write

TIMES = (0.0, 0.01, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
RATES = (0.05, 0.15, 0.8)


def one(p, n, center, left, right, ch):
    s = [(center + j) % n for j in (-1, 0, 1)]
    b = [(center + j) % n for j in (*range(-left - 1, -1), *range(2, right + 2))]
    edge = list(dict.fromkeys([(center - left - 2) % n, (center + right + 2) % n]))
    e = [j for j in edge if j not in s + b]
    order = s + b + e + [j for j in range(n) if j not in s + b + e]
    v = p.reshape((2,) * n).transpose(order).reshape(8, 1 << (left + right), -1)
    noisy = (ch @ v.reshape(8, -1)).reshape(v.shape)
    x, y = np.sqrt(v), np.sqrt(np.maximum(0, noisy))
    norm = float(np.linalg.norm(controlled(x, y) - y))

    def project(z):
        return z.reshape(8, len(v[0]), 1 << len(e), -1).sum(axis=3)

    pre, post = cmi(project(v)), cmi(project(noisy))
    return norm, max(0.0, pre[0] - post[0])


def probe():
    for n in (12, 16):
        h = 0.125 if n == 12 else 0.0625
        for prep in ("uniform", "pairs"):
            for alpha in RATES:
                for t, p in zip(TIMES, references(n, alpha, prep, TIMES)):
                    for center in (1,) if prep == "uniform" else (0, 1):
                        for total in range(n - 3):
                            for l in range(total + 1):
                                r = total - l
                                signed, loss = one(p, n, center, l, r, event(alpha, h))
                                yield dict(
                                    n=n,
                                    alpha=alpha,
                                    prep=prep,
                                    center=center,
                                    t=t,
                                    h=h,
                                    left=l,
                                    right=r,
                                    error=signed,
                                    collar_loss=loss,
                                )


def summarize():
    f = OUT / "directional_cmi_probes.csv.gz"
    with gzip.open(f, "rt") as stream:
        rows = [
            {k: (v if k == "prep" else float(v)) for k, v in r.items()}
            for r in csv.DictReader(stream)
        ]
    groups = defaultdict(list)
    configs = defaultdict(list)
    for r in rows:
        r["total"] = int(r["left"] + r["right"])
        k = (int(r["n"]), r["alpha"], r["prep"])
        a = (int(r["left"]), int(r["right"]))
        groups[k + (r["center"], r["t"], r["total"])].append(r)
        configs[k + a].append(r)
    dir_stats = []
    for (n, alpha, p, k, t, total), rr in groups.items():
        if total < 1 or total == n - 4:
            continue
        loss = np.array([x["collar_loss"] for x in rr])
        errors = np.array([x["error"] for x in rr])
        if np.ptp(loss) < 1e-12 or np.ptp(errors) < 1e-8:
            continue
        idx = np.argmin(loss)
        best = errors.min()
        dir_stats.append(
            dict(
                n=n,
                alpha=alpha,
                prep=p,
                center=k,
                t=t,
                total=total,
                rho=float(spearmanr(loss, errors)[0]),
                top=int(errors[idx] <= best + 1e-10),
                regret=float(errors[idx] - best),
            )
        )
    # First rank candidate splits using exact physical inputs, independently
    # of the accumulated trajectory. Then join the published trajectory error.
    lookup = {}
    for k, probe_rows in configs.items():
        h = probe_rows[0]["h"]
        measures = []
        for t in TIMES:
            at_t = [r for r in probe_rows if r["t"] == t]
            measures.append(
                [
                    np.mean([np.sqrt(h * r["collar_loss"]) for r in at_t]),
                    np.mean([r["error"] for r in at_t]),
                ]
            )
        time_cost = trapezoid(measures, TIMES, axis=0)
        lookup[k] = dict(
            max_loss=max(x["collar_loss"] for x in probe_rows),
            int_root_loss=float(time_cost[0]),
            max_one=max(x["error"] for x in probe_rows),
            int_one=float(time_cost[1]),
        )
    coupled = []
    for f in sorted(OUT.glob("asymmetric_n*.csv")):
        with f.open() as stream:
            for x in csv.DictReader(stream):
                k = (
                    int(x["n"]),
                    float(x["alpha"]),
                    x["prep"],
                    int(x["left"]),
                    int(x["right"]),
                )
                if k not in lookup:
                    continue
                coupled.append(
                    dict(
                        n=k[0],
                        alpha=k[1],
                        prep=k[2],
                        left=k[3],
                        right=k[4],
                        width=3 + k[3] + k[4],
                        dt=float(x["dt"]),
                        peak=float(x["peak"]),
                        **lookup[k],
                    )
                )
    for name, data in (("fixed_width", dir_stats), ("joined", coupled)):
        with (OUT / f"directional_cmi_{name}.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    allgroups = defaultdict(list)
    for r in coupled:
        allgroups[r["n"], r["alpha"], r["prep"]].append(r)
    choice = []
    for key, g in allgroups.items():
        for target in (0.01, 0.001):
            passes = [r for r in g if r["peak"] <= target]
            if not passes:
                choice.append(
                    dict(
                        n=key[0],
                        alpha=key[1],
                        prep=key[2],
                        target=target,
                        measured_min_width=None,
                    )
                )
                continue
            width = min(r["width"] for r in passes)
            cohort = [r for r in g if r["width"] == width]
            row = dict(
                n=key[0],
                alpha=key[1],
                prep=key[2],
                target=target,
                measured_min_width=width,
                candidates=len(cohort),
                passing=sum(r["peak"] <= target for r in cohort),
            )
            for metric in ("peak", "max_loss", "int_root_loss", "max_one", "int_one"):
                select = min(cohort, key=lambda r: r[metric])
                row[metric] = dict(
                    left=select["left"],
                    right=select["right"],
                    signed=select["peak"],
                    passes=select["peak"] <= target,
                )
            choice.append(row)
    large_choice = [r for r in dir_stats if r["total"] >= 4]
    trajectory_ranks = []
    for prep in ("uniform", "pairs"):
        cohorts = defaultdict(list)
        for row in coupled:
            if row["prep"] == prep:
                cohorts[row["n"], row["alpha"], row["width"]].append(row)
        coeff = [
            float(spearmanr([r["peak"] for r in g], [r["max_loss"] for r in g])[0])
            for g in cohorts.values()
            if len(g) >= 3
        ]
        trajectory_ranks.append(
            dict(prep=prep, n=len(coeff), median_rho=float(np.median(coeff)))
        )
    j = dict(
        w_at_least_five_choices=dict(
            n=len(large_choice),
            median_rho=float(np.median([r["rho"] for r in large_choice])),
            best_fraction=float(np.mean([r["top"] for r in large_choice])),
        ),
        trajectory_ranks=trajectory_ranks,
        probes=len(rows),
        proper_rows=len(dir_stats),
        median_fixed_width_rho=float(np.median([r["rho"] for r in dir_stats])),
        fraction_gate_best=float(np.mean([r["top"] for r in dir_stats])),
        trajectories=len(coupled),
        selection=choice,
    )
    (OUT / "directional_cmi_selection.json").write_text(
        json.dumps(j, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if not args.summarize_only:
        write(OUT / "directional_cmi_probes.csv.gz", probe())
    summarize()
