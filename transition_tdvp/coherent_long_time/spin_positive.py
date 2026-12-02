"""Manifestly positive S120 root, stored as a factored operator, and target control."""

from dataclasses import dataclass
from math import sqrt
from pathlib import Path
import json
from time import perf_counter
import numpy as np
from ..root_only_certified.trace_bounds import added, rounded, fro
from .spin import (
    ID,
    adjoint,
    channel,
    evaluate,
    physical_basis,
    product,
    scale,
    stationary_root,
)


@dataclass
class GramRoot:
    factor: tuple
    normalization: float
    audit: dict

    def cores(self):
        """Explicit spatial MPO of X. The factored form uses less memory."""
        return scale(product(adjoint(self.factor), self.factor), 1 / self.normalization)


def load_gram(path):
    """Restore a deposited physical factor and its normalization receipt."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["representation"]) != "gram":
            raise ValueError("expected a positive Gram factor")
        n = sum(k.startswith("site_") for k in saved.files)
        factor = tuple(saved[f"site_{i}"] for i in range(n))
        norm = float(saved["normalization"])
    if n == 0 or norm <= 0 or not np.isfinite(norm):
        raise ValueError("invalid Gram archive")
    with path.with_suffix(".json").open() as f:
        audit = json.load(f)
    if n != audit["n"]:
        raise ValueError("site count does not match receipt")
    return GramRoot(factor, norm, audit)


def positive_root(n, t, degree=16, cap=10, root_cap=None):
    """A computed quarter-root factor gives a PSD root for the same channel.

    A separately verified polynomial of the *same numerical channel input*
    bounds the discrepancy to the physical root. The factor itself can be
    arbitrarily inaccurate without invalidating the measured discrepancy.
    """
    start = perf_counter()
    if cap > 24:
        raise ValueError("explicit Gram verifier limited to factor bond 24")
    trial = evaluate(n, t, degree, root_cap or cap, spectral="strip")
    if "polynomial_lower" not in trial.audit:
        raise ValueError("use the direct vacuum or dyadic stationary implementation")
    lo, hi = trial.audit["lower"], trial.audit["upper"]
    center = (hi + lo) / 2
    half = (hi - lo) / 2
    q = (sqrt(hi) - sqrt(lo)) / (sqrt(hi) + sqrt(lo))
    radius = sqrt((sqrt(hi) + sqrt(lo)) / 2)
    b = [1.0]
    for k in range(1, degree + 1):
        b.append(b[-1] * q * (1.25 - k) / k)
    coef = [
        radius * (1 if k == 0 else 2) * np.dot(b[: degree + 1 - k], b[k:])
        for k in range(degree + 1)
    ]
    I = (ID,) * n
    E = channel(n, t, offdiagonal=True)
    Z = (
        scale(E, 1 / half)
        if center == 1
        else added([(1 / half, E), ((1 - center) / half, I)])
    )
    previous = None
    current = I
    factor = scale(I, coef[0])
    for j in range(1, degree + 1):
        p = product(Z, current)
        if j > 1:
            p = added([(2.0, p), (-1.0, previous)])
        succ, _ = rounded(p, cap)
        factor, _ = rounded(added([(1.0, factor), (coef[j], succ)]), cap)
        previous, current = current, succ
    factor = physical_basis(factor)
    raw = product(adjoint(factor), factor)
    norm = fro(raw)
    if not np.isfinite(norm) or norm == 0:
        raise ArithmeticError("invalid squared factor norm")
    compact, tail = rounded(raw, 2 * cap)
    diff = fro(added([(1 / norm, compact), (-1.0, trial.cores)])) + tail / norm
    a = dict(
        n=n,
        t=t,
        degree=degree,
        factor_bond=max(v.shape[-1] for v in factor),
        root_bond=max(v.shape[-1] for v in raw),
        normalization=norm,
        comparison_cp=trial.audit["cp_bound"],
        root_shift=diff,
        cp_bound=trial.audit["cp_bound"] + diff,
        negative=0.0,
        seconds=perf_counter() - start,
        method="normalized PSD Gram MPO",
    )
    return GramRoot(factor, norm, a)


def select(
    n,
    t,
    target=1e-3,
    ladder=((6, 6), (12, 8), (20, 12), (32, 16)),
    require_positive=False,
):
    """Return the cheapest accepted proposal on an ordered schedule, or the best miss.

    All decisions use physical finite-channel data and numerical bounds only.
    A plain tuple is a spatial MPO; GramRoot carries its factor and normalization.
    """
    if target <= 0 or not np.isfinite(target):
        raise ValueError("positive finite target required")
    if t == 0:
        sol = evaluate(n, t)
        return sol.cores, dict(sol.audit, target=target, status="pass", proposals=[])
    # The rational combinatorial expression is intended for late-time tails.
    # At t<1 it can be both loose and expensive at large n.
    if t >= 1:
        identity, bound = stationary_root(n, t)
        if bound <= target:
            return identity, dict(
                cp_bound=bound,
                n=n,
                t=t,
                method="dyadic stationary identity",
                arithmetic="outward rational bound",
                root_bond=1,
                target=target,
                status="pass",
                proposals=[],
            )
    best = None
    best_bound = float("inf")
    history = []
    for degree, cap in ladder:
        if require_positive:
            g = positive_root(n, t, degree, cap)
            value, a = g, g.audit
        else:
            sol = evaluate(n, t, degree, cap, spectral="strip")
            value, a = sol.cores, sol.audit
        history.append(
            dict(degree=degree, cap=cap, cp_bound=a["cp_bound"], seconds=a["seconds"])
        )
        if a["cp_bound"] < best_bound:
            best = (value, a)
            best_bound = a["cp_bound"]
        if best_bound <= target:
            break
    if best is None:
        raise ValueError("empty target schedule")
    v, a = best
    return v, dict(
        a,
        target=target,
        status="pass" if best_bound <= target else "unresolved",
        proposals=history,
    )
