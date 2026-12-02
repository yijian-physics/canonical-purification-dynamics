"""Full signed pump scores from exterior powers, sharing targets across saved runs."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from factor_tdvp.tangent_solver import matrix

from ..coherent import make_fermion
from .observers import _state


def exterior_sectors(n):
    """Laplace recurrence; peak work array is one particle-sector matrix."""
    rates, u = make_fermion(n)._modes
    previous = {(): 0}
    minor = np.ones((1, 1))
    groups = []
    for k in range(n + 1):
        subsets = list(combinations(range(n), k))
        if k:
            short_rows = np.array([previous[s[:-1]] for s in subsets])
            sites = np.array(subsets)
            next_minor = np.zeros((len(sites), len(sites)))
            for i in range(k):
                short_cols = np.array([previous[s[:i] + s[i + 1 :]] for s in subsets])
                sign = (-1) ** (k - 1 + i)
                next_minor += (
                    sign
                    * u[sites[:, -1, None], sites[None, :, i]]
                    * minor[short_rows[:, None], short_cols[None, :]]
                )
            minor = next_minor
        masks = np.zeros((len(subsets), n), dtype=bool)
        for i, sites in enumerate(subsets):
            masks[i, list(sites)] = True
        labels = masks @ (1 << np.arange(n - 1, -1, -1))
        groups.append((masks, labels, minor))
        previous = {s: i for i, s in enumerate(subsets)}
    return rates, groups


def subtract_principal(x, t, spec):
    """Subtract each physical number block directly, preserving off-block errors."""
    rates, groups = spec
    empty = np.exp(-0.5 * t * rates)
    filled = np.sqrt(-np.expm1(-t * rates))
    for modes, labels, transform in groups:
        weights = np.prod(np.where(modes, filled, empty), axis=1)
        x[np.ix_(labels, labels)] -= (transform * weights) @ transform.T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, required=True)
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()
    if not 1 <= args.sites <= 12:
        parser.error("dense full-matrix audit is available through twelve sites")
    spec = exterior_sectors(args.sites)
    rows = []
    for archive in args.archives:
        with np.load(archive, allow_pickle=False) as z:
            for i, t in zip(z["indices"], z["times"]):
                cores = [z[f"x{i}_{site}"] for site in range(args.sites)]
                cores = [
                    a.real if np.iscomplexobj(a) and not np.any(a.imag) else a
                    for a in cores
                ]
                difference = matrix(_state(cores)).copy()
                subtract_principal(difference, t, spec)
                rows.append(
                    dict(
                        n=args.sites,
                        t=t,
                        archive=archive.name,
                        signed_actual=np.linalg.norm(difference),
                    )
                )
        print(archive.name, rows[-1]["signed_actual"], flush=True)
    path = Path(__file__).parent / "results" / f"observer_pump_dense{args.sites}.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
