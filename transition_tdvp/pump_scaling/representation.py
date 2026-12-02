"""Offline pump spatial-rank evidence and an independent adaptive root observer.

These routines never supply an evolution state, force, or acceptance decision.
They reuse the sealed parent study's exact-Gaussian cut spectra where available.
"""

import argparse
import csv
import gzip
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn
from ..offcritical_siip.pump import reference
from ..offcritical_siip.spatial_rank import rank_profile
from ..coherent_long_time.pump_schmidt import schmidt_mpo

HERE = Path(__file__).parent
OUT = HERE / "results"
SIZES = (8, 12, 16, 24, 32, 64)
TIMES = (1e-4, 0.001, 0.01, 0.03, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 24.0)


def rank_evidence():
    archived = HERE.parent / "offcritical_siip/results/spatial_ranks.csv"
    cache = {}
    for r in csv.DictReader(archived.open()):
        if r["model"] == "pump":
            cache[(int(r["n"]), float(r["t"]), float(r["gamma"]))] = r
    rows = []
    for n in SIZES:
        for gamma in (0.0, 1.0):
            for t in TIMES:
                key = (n, t, gamma)
                tic = perf_counter()
                if key in cache:
                    row = dict(cache[key])
                    row["origin"] = "../offcritical_siip/results/spatial_ranks.csv"
                else:
                    row = rank_profile("pump", n, t, gamma)
                    row["origin"] = "new exact-Gaussian cut spectra"
                row["seconds"] = perf_counter() - tic
                rows.append(row)
    OUT.mkdir(exist_ok=True)
    with (OUT / "representation_path.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summary = []
    for n in SIZES:
        for gamma in (0.0, 1.0):
            group = [r for r in rows if int(r["n"]) == n and float(r["gamma"]) == gamma]
            for target, label in ((0.001, "permil"), (0.01, "pct")):
                lo = max(group, key=lambda r: int(r["necessary_" + label]))
                hi = max(group, key=lambda r: int(r["sufficient_" + label]))
                summary.append(
                    dict(
                        n=n,
                        gamma=gamma,
                        target=target,
                        necessary=max(int(r["necessary_" + label]) for r in group),
                        sufficient=max(int(r["sufficient_" + label]) for r in group),
                        worst_lower_time=lo["t"],
                        worst_upper_time=hi["t"],
                        clocks=len(group),
                        horizon=max(float(r["t"]) for r in group),
                    )
                )
    with (OUT / "representation_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    return summary


@lru_cache(maxsize=2)
def independent_root(n, t, gamma, cap):
    """Cache a small number of observer roots; never imported by a force adapter."""
    return schmidt_mpo(reference(n, t, gamma), cap)


def score(
    x,
    t,
    gamma,
    target=1e-3,
    initial_bond=None,
    max_bond=256,
    radius_fraction=0.1,
    seconds=120.0,
):
    """Signed interval against an independent positive Gaussian root.

    Refinement changes only reference accuracy, never the trajectory. Stop once
    its radius is small relative to target, or the entire interval establishes
    failure. A resource limit returns the actual interval with resolved=False.
    Binary64 evaluation; this is not a floating-point enclosure certificate.
    """
    initial_bond = (16 if gamma > 0 else 32) if initial_bond is None else initial_bond
    if (
        not np.isfinite([target, radius_fraction, seconds]).all()
        or seconds <= 0
        or target <= 0
        or not 0 < radius_fraction < 1
        or initial_bond < 1
        or max_bond < initial_bond
    ):
        raise ValueError("invalid independent observer budget")
    begin = perf_counter()
    cap = initial_bond
    while True:
        y, r = independent_root(x.n, float(t), float(gamma), cap)
        distance = float(tn.distance(x, y))
        radius = float(r["signed_export_upper"])
        low = max(0.0, distance - radius)
        high = distance + radius
        resolved = radius <= radius_fraction * target or low > target
        if resolved or cap >= max_bond or perf_counter() - begin >= seconds:
            return dict(
                lower=low,
                upper=high,
                reference_radius=radius,
                reference_bond=cap,
                reference_seconds=perf_counter() - begin,
                resolved=bool(resolved),
                target=target,
            )
        cap = min(max_bond, 2 * cap)


def compare_evolved():
    """Compare archived worst numerical roots with same-bond reference capacity."""
    rows = []
    for snapshot in sorted(OUT.glob("*_worst.npz")):
        tag = snapshot.name[: -len("_worst.npz")]
        journal = OUT / (tag + ".json.gz")
        if not journal.exists():
            continue
        with gzip.open(journal, "rt") as stream:
            data = json.load(stream)
        summary, config = data["summary"], data["config"]
        with np.load(snapshot) as packed:
            t, n = float(packed["t"]), int(packed["n"])
            cores = [packed[f"core{j}"].copy() for j in range(n)]
        if n != summary["n"]:
            raise AssertionError((tag, "snapshot size mismatch"))
        state_bond = max(max(a.shape[0], a.shape[-1]) for a in cores)
        numerical = tn.MPS(n, max_bond=state_bond)
        numerical.tensors, numerical.center = cores, n - 1
        old = next(r for r in data["rows"] if r["accepted"] and r["t"] == t)
        if old["score"]["upper"] != summary["peak_upper"]:
            raise AssertionError((tag, "snapshot is not the recorded worst endpoint"))
        if old["bond"] != state_bond:
            raise AssertionError((tag, "snapshot bond mismatch"))
        tick = perf_counter()
        approx, info = schmidt_mpo(reference(n, t, summary["gamma"]), state_bond)
        norm = float(tn.norm(approx))
        rows.append(
            dict(
                case=tag,
                n=n,
                gamma=summary["gamma"],
                T=summary["T"],
                complete=summary["complete"],
                target=summary["target"],
                worst_time=t,
                state_bond=state_bond,
                configured_cap=config["max_cap"],
                peak_bond=summary["peak_bond"],
                evolved_lower=old["score"]["lower"],
                evolved_upper=old["score"]["upper"],
                cut_lower=info["cut_lower"],
                attainable_normalized_upper=info["signed_export_upper"]
                + abs(norm - 1.0),
                reference_norm=norm,
                root_construction_seconds=perf_counter() - tick,
                numerical_norm=float(tn.norm(numerical)),
            )
        )
    if rows:
        with (OUT / "representation_vs_evolution.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ranks", action="store_true")
    p.add_argument("--snapshots", action="store_true")
    a = p.parse_args()
    if a.ranks:
        print(json.dumps(rank_evidence(), indent=2))
    if a.snapshots:
        print(json.dumps(compare_evolved(), indent=2))


if __name__ == "__main__":
    main()
