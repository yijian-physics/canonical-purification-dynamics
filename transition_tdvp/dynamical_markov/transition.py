"""Generate observer tables for the physical Markov-length crossing."""

import argparse
import csv
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from .reference import GAMMA, cmi, corr, dimer_data, rho, root, TC
from .transition_asymptotics import asymptotics
from .transition_checks import CHECK, commutator, verify

OUT = Path(__file__).parent / "transition_data"


def save(name, rows):
    OUT.mkdir(exist_ok=True)
    it = iter(rows)
    first = next(it)
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        output = csv.DictWriter(f, fieldnames=first.keys(), lineterminator="\n")
        output.writeheader()
        output.writerow(first)
        output.writerows(it)


def rank_diagnostics(y, n, target=0.01):
    """Single-cut necessity and global TT-SVD sufficiency via Schmidt tails."""
    order = tuple(k for j in range(n) for k in (j, j + n))
    y = y.reshape([2] * 2 * n).transpose(order).copy()
    tails = []
    for j in range(1, n):
        vals = np.linalg.svd(y.reshape(4**j, -1), compute_uv=False)
        tails.append(np.r_[np.cumsum(vals[::-1] ** 2)[::-1], 0.0])
    max_rank = max(map(len, tails))
    a = np.array([np.pad(t, (0, max_rank - len(t))) for t in tails])
    necessary = np.sqrt(a.max(axis=0))
    sufficient = np.sqrt(a.sum(axis=0))
    return dict(
        rank_min=int(np.where(necessary < target)[0][0]),
        rank_suff=int(np.where(sufficient < target)[0][0]),
        **{
            f"tail_{k}": necessary[min(k, max_rank - 1)] for k in [4, 8, 12, 16, 20, 24, 32, 48, 64]
        },
    )


def points():
    for n in (5, 7, 9):
        m = (n - 1) // 2
        for V in (0.0, 0.5):
            print("Observer", n, V, flush=True)
            for bath in (False, True):
                times = set(CHECK) | {0.0, 0.05, 0.1, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 1.1, 1.5, 2.0}
                if not bath:
                    times |= {t for t in (4.0, 8.0, math.log(m) / (4 * GAMMA))}
                for t in sorted(times):
                    start = perf_counter()
                    a = rho(n, V, t, bath)
                    y = root(a)
                    c = corr(y)
                    info = cmi(a)
                    ref_clock = perf_counter() - start
                    q, xi, q_power, fit_error = ("",) * 4
                    if V == 0.0:
                        q, gap, lq, xi = dimer_data(t, bath)
                        q_power = math.exp(m * lq)
                        fit_error = abs(c - q_power)
                        if bath and t == TC:
                            xi = ""  # pole, excluded from fits
                    yield dict(
                        n=n,
                        V=V,
                        time=t,
                        bath=int(bath),
                        cmi=info,
                        corr=c,
                        Q=q,
                        xi=xi,
                        predicted_corr=q_power,
                        corr_error=fit_error,
                        coherence=np.linalg.norm(a - np.diag(a.diagonal())),
                        trace_error=abs(np.trace(a) - 1),
                        square_error=np.linalg.norm(y @ y - a),
                        commutator_2site=commutator(),
                        observer_s=ref_clock,
                        **rank_diagnostics(y, n),
                    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "table", choices=["checks", "points", "asymptotics", "all"], default="all", nargs="?"
    )
    args = p.parse_args()
    if args.table in ("all", "checks"):
        save("checks", verify())
    if args.table in ("all", "points"):
        save("points", points())
    if args.table in ("all", "asymptotics"):
        asymptotics(save, OUT)


if __name__ == "__main__":
    main()
