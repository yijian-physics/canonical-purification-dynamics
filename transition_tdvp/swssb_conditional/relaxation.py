"""Compare physical horizons with finite-ring relaxation toward each stationary law."""

import csv
import numpy as np
from scipy.linalg import expm
from .locality import orbits
from .study import OUT, RATES
from ..swssb import _generator, stationary_populations


def stationary(n, alpha, prep):
    if prep == "uniform":
        return stationary_populations(n, alpha)
    p = np.zeros(1 << n)
    p[0] = 1.0
    if alpha == 1:
        from ..adaptive_stabilized.scan_tdvp import parity

        mask = parity(n) == 0
        mask[0] = False
        vacuum = 2.0 ** (-n // 2)
        p[mask] = (1.0 - vacuum) / mask.sum()
        p[0] = vacuum
    return p


def sample(n=8):
    result = []
    for prep in ("uniform", "pairs"):
        for a in RATES:
            words, reps, index, counts, mass = orbits(n, prep)
            G = _generator(n, a, reps, index)
            inf = stationary(n, a, prep)
            # Propagate orbit masses by binary powers of the finite Markov matrix.
            target = np.bincount(index[words], weights=inf[words], minlength=len(mass))
            prob = expm(G.toarray())
            init = mass.copy()
            for k in range(21):
                t = 1 << k
                m = prob @ init
                dist = np.linalg.norm(np.sqrt(np.maximum(m, 0)) - np.sqrt(target))
                result.append(
                    dict(n=n, prep=prep, alpha=a, t=t, stationary_root_distance=dist)
                )
                prob = prob @ prob
                prob = np.maximum(0, prob)
                prob /= prob.sum(axis=0)
    return result


if __name__ == "__main__":
    rows = sample()
    with (OUT / "relaxation.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for prep in ("uniform", "pairs"):
        for a in RATES:
            curve = [r for r in rows if r["prep"] == prep and r["alpha"] == a]
            print(
                prep,
                a,
                [
                    next(r["t"] for r in curve if r["stationary_root_distance"] <= tol)
                    for tol in (0.01, 0.001)
                ],
            )
