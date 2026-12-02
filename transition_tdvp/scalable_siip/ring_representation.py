"""Outward physical-root Schmidt lower bounds and achievable upper bounds from certified TTs."""

import csv
from fractions import Fraction as F
import gzip
import json
from math import comb

import numpy as np

from .ring_rational import rationalize, dot, minimum
from .ring_study import OUT
from ..root_only_certified.rational_ring import sqrt_bounds, up_decimal
from ..root_only_certified.ring_native import fetch
from ..root_only_certified import ring_tt as tt


def cut_squared(train, cut, weight=1):
    dtype = train.a[0].dtype
    l = np.ones((1, 1), dtype=dtype)
    r = l.copy()
    for a in train.a[:cut]:
        l = sum(v.T @ l @ v for v in a.transpose(1, 0, 2))
    for a in reversed(train.a[cut:]):
        r = sum(v @ r @ v.T for v in a.transpose(1, 0, 2))
    return (l @ r) * weight**2


def coefficients(matrix):
    """Exact characteristic polynomial via Newton identities."""
    n = len(matrix)
    z = np.eye(n, dtype=int).astype(object)
    poly = [F(1)]
    for j in range(1, n + 1):
        z = matrix @ z
        a = -F(np.trace(z)) / j
        poly.append(a)
        z[np.diag_indices(n)] += a
    return poly


def above(poly, t):
    # All roots are real. Descartes applied to p(z+t) and p(-z+t)
    # counts roots on either side exactly, dropping zero coefficients.
    degree = len(poly) - 1
    signs = []
    for k in range(degree, -1, -1):
        coeff = sum(
            a * comb(degree - j, k) * t ** (degree - j - k)
            for j, a in enumerate(poly[: degree - k + 1])
        )
        if coeff:
            signs.append(coeff > 0)
    return sum(a != b for a, b in zip(signs, signs[1:]))


def bounds(x, cap, endpoint):
    cuts = [
        np.maximum(0.0, np.sort(np.linalg.eigvals(cut_squared(x, j)).real)[::-1])
        for j in range(1, x.n)
    ]
    index = max(range(len(cuts)), key=lambda j: sum(cuts[j][cap:]))
    v = rationalize(x)
    poly = coefficients(cut_squared(v.tensor, index + 1, v.weight))
    lower = F(0)
    grid = 1 << 50
    for j, z in enumerate(cuts[index][cap:], cap + 1):
        t = F(max(0, int(z * grid) - 4), grid)
        while t > F(1, grid) and above(poly, t) < j:
            t /= 2
        if t and above(poly, t) >= j:
            lower += t
    spatial = max(F(0), sqrt_bounds(lower)[0] - endpoint)
    y, _ = tt.rounded(x, cap, normalize=True)
    w = rationalize(y)
    norm2 = dot(w, w)
    if norm2 <= 0:
        raise ArithmeticError("Zero rounded candidate")
    norm_change = max(abs(z - 1) for z in sqrt_bounds(norm2))
    distance = sqrt_bounds(dot(v, v) - 2 * dot(w, v) + norm2)[1]
    positive = minimum(w) >= 0
    # Store the lower bound rounded down and the candidate's upper bound rounded up.
    units = (spatial.numerator * 10**12) // spatial.denominator
    return dict(
        cut=index + 1,
        lower_decimal=f"{units // 10**12}.{units % 10**12:012d}",
        upper_decimal=up_decimal(endpoint + distance + norm_change),
        candidate_positive=positive,
        candidate_distance_upper=up_decimal(distance),
        normalization_upper=up_decimal(norm_change),
    )


def main():
    rows = []
    for name in ("fusedproof_6", "fusedproof_32", "fusedproof_64", "leanproof_0.08"):
        with gzip.open(OUT / f"ring_{name}.json.gz", "rt") as f:
            q = json.load(f)
        n = q["config"]["n"]
        end = F(q["records"][-1]["outward_decimal"])
        with np.load(OUT / f"ring_{name}.npz") as z:
            x = fetch(z, "", n)
        for cap in (1, 2, 4):
            rows.append(
                dict(
                    case=name,
                    n=n,
                    t=q["summary"]["reached"],
                    state_bond=x.bond,
                    cap=cap,
                    global_bound=str(float(end)),
                    **bounds(x, cap, end),
                )
            )
    with (OUT / "ring_representation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
