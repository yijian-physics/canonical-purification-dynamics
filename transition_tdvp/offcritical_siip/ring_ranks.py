"""Rank brackets from the physical root on matching off-critical and reference clocks."""

import csv
import gzip
import json

import numpy as np

from ..spcg_galerkin_scaling.ring_reference import references, split_refs
from .ring_study import CRITICAL, OUT, RATES

TIMES = (0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0)
TOLERANCES = (1e-2, 1e-3, 1e-4)


def reference_rows(n, alpha):
    path = split_refs(n, alpha, "uniform")
    if path.exists():
        with gzip.open(path, "rt") as f:
            for row in map(json.loads, f):
                if row["t"] in TIMES or (
                    n <= 16 and row["t"] in (16.0, 32.0, 64.0, 128.0)
                ):
                    yield (
                        row["t"],
                        [np.array(c["s"]) for c in row["schmidt"]],
                        row["bonds"],
                        "spcg_galerkin_scaling",
                    )
        return
    times = TIMES + ((16.0, 32.0, 64.0, 128.0) if n <= 16 else ())
    for t, p in zip(times, references(n, alpha, "uniform", times)):
        x = np.sqrt(np.maximum(p, 0))
        half = [
            np.linalg.svd(x.reshape(1 << i, -1), compute_uv=False)
            for i in range(1, n // 2 + 1)
        ]
        yield t, half + half[:-1][::-1], {}, "new sparse physical reference"


def thresholds(spectra, measured, tol):
    # Eckart--Young per cut and sequential TT-SVD's sum of discarded squares.
    size = max(map(len, spectra))
    tails = np.zeros((len(spectra), size + 1))
    for i, s in enumerate(spectra):
        tails[i, : len(s)] = np.cumsum(s[::-1] ** 2)[::-1]
    lower = np.sqrt(tails.max(axis=0))
    upper = np.sqrt(tails.sum(axis=0))
    cap_lo = next(k for k in range(1, size + 1) if lower[k] <= tol)
    cap_hi = next(k for k in range(1, size + 1) if upper[k] <= tol)
    for key, record in measured.items():
        if record["odd_ttsvd"] is not None and record["odd_ttsvd"] <= tol:
            cap_hi = min(cap_hi, int(key))
    if cap_hi < cap_lo:
        raise ArithmeticError("empty rank bracket")
    return cap_lo, cap_hi


def main():
    rows = []
    for n in (6, 8, 10, 12, 14, 16, 18, 20):
        for a in (*RATES, CRITICAL):
            for t, spectra, bonds, source in reference_rows(n, a):
                for tol in TOLERANCES:
                    lo, hi = thresholds(spectra, bonds, tol)
                    rows.append(
                        {
                            "n": n,
                            "alpha": a,
                            "t": t,
                            "tolerance": tol,
                            "necessary_rank": lo,
                            "sufficient_rank": hi,
                            "source": source,
                        }
                    )
    with (OUT / "ring_rank.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
