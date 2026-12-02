"""Large-size S120 product-root scoring when sector or moment readouts are tight."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import hadamard
from factor_tdvp.tangent_solver import tn

from .observers import _spin_sector, _spin_moment, _interval
from .spin import partition, physical_mpo
from .spin_runs import archived


def sector_score(n, t, blocks, limit=1600):
    words, reference, degree, missing = _spin_sector(n, t, limit)
    selected = np.ones(reference.shape, dtype=np.result_type(*blocks))
    norm = 1.0
    start = 0
    for block in blocks:
        width = len(block).bit_length() - 1
        labels = words[:, start : start + width] @ (1 << np.arange(width - 1, -1, -1))
        unitary = hadamard(len(block)) * 2 ** (-0.5 * width)
        z = unitary @ block @ unitary.T
        selected *= z[labels[:, None], labels[None, :]]
        norm *= np.linalg.norm(block)
        start += width
    inside = np.linalg.norm(selected - reference)
    outside_squared = max(0.0, norm**2 - np.linalg.norm(selected) ** 2)
    distance = np.hypot(inside, np.sqrt(outside_squared))
    radius = np.sqrt(2 * missing)
    guard = np.sqrt(np.finfo(float).eps) * max(1.0, norm)
    lo = max(0.0, max(inside, distance - guard) - radius)
    return dict(
        signed_lower=lo,
        signed_upper=distance + guard + radius,
        distance_to_reference=distance,
        reference_radius=radius,
        method="low-flip sector",
        sector_order=degree,
        sector_size=len(words),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", type=int, required=True)
    parser.add_argument("--times", nargs="+", type=float, default=(2**-10, 2.0, 8.0))
    parser.add_argument("--widths", nargs="+", type=int, default=(2, 4, 6, 8))
    args = parser.parse_args()
    rows = []
    for t in args.times:
        for w in args.widths:
            started = perf_counter()
            blocks = [archived(k)[0][t] for k in partition(args.sites, w)]
            if t <= 0.015625:
                row = sector_score(args.sites, t, blocks)
            else:
                ref, rad = _spin_moment(args.sites, t)
                dist = tn.distance(physical_mpo(blocks), ref)
                lo, hi = _interval(dist, rad)
                row = dict(
                    signed_lower=lo,
                    signed_upper=hi,
                    distance_to_reference=dist,
                    reference_radius=rad,
                    method="spatial moment",
                    sector_order=None,
                    sector_size=None,
                )
            rows.append(
                dict(
                    n=args.sites, t=t, block=w, seconds=perf_counter() - started, **row
                )
            )
    out = (
        Path(__file__).parent
        / "results"
        / f"observer_product_intervals{args.sites}.csv"
    )
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
