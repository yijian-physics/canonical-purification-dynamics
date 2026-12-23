"""Compare left/right buffer allocations at fixed total width and timestep."""

import argparse
import csv
import gzip
from pathlib import Path
from time import process_time
import numpy as np
from .trajectory import DenseControl
from .study import clocks
from .locality import references


def allocations(n, prep):
    if n == 12:
        return [(l, b - l) for b in (4, 5, 6, 7) for l in range(b + 1)] + [(4, 4)]
    if n == 16 and prep == "uniform":
        return [(l, b - l) for b in (8, 9, 10) for l in range(b + 1)] + [
            (5, 6),
            (6, 5),
            (6, 6),
        ]
    if n == 16 and prep == "pairs":
        return [(l, 11 - l) for l in (0, 2, 4, 5, 6, 7, 9, 11)] + [(6, 6)]
    raise ValueError("unsupported size for the fixed-width ablation")


def run(n, prep, alpha):
    dt = 0.25 if n == 12 else 0.125
    times = list(clocks(8.0, dt))
    roots = [np.sqrt(p) for p in references(n, alpha, prep, times)]
    stem = Path(__file__).with_name("results") / f"asymmetric_n{n}_{prep}_a{alpha:g}"
    with (
        gzip.open(str(stem) + "_scores.csv.gz", "wt") as detail,
        open(str(stem) + ".csv", "w") as f,
    ):
        hist = csv.writer(detail, lineterminator="\n")
        hist.writerow(["left", "right", "t", "signed", "negative_norm"])
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "n",
                "prep",
                "alpha",
                "left",
                "right",
                "width",
                "dt",
                "T",
                "peak",
                "terminal",
                "peak_time",
                "gauge_peak",
                "cpu_s",
            ]
        )
        for l, r in allocations(n, prep):
            x = DenseControl(n, prep)
            elapsed = 0.0
            errors = []
            negatives = []
            for k, t in enumerate(times):
                if k:
                    tick = process_time()
                    x.step(alpha, t - times[k - 1], (l, r))
                    elapsed += process_time() - tick
                err = float(np.linalg.norm(x.x - roots[k]))
                neg = float(np.linalg.norm(np.minimum(0, x.x)))
                errors.append(err)
                negatives.append(neg)
                hist.writerow([l, r, t, err, neg])
            writer.writerow(
                [
                    n,
                    prep,
                    alpha,
                    l,
                    r,
                    l + 3 + r,
                    dt,
                    8.0,
                    max(errors),
                    errors[-1],
                    times[int(np.argmax(errors))],
                    2 * max(negatives),
                    elapsed,
                ]
            )
            f.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("n", type=int, choices=(12, 16))
    ap.add_argument("prep", choices=("uniform", "pairs"))
    ap.add_argument("alpha", type=float)
    args = ap.parse_args()
    run(**vars(args))
