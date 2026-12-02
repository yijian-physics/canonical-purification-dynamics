"""Positive S120 global root using a factor and a density-residual verifier.

A finite polynomial proposes the factor. Its coefficient errors and TT cuts
need no individual charge: the final verifier acts on the retained factor.
"""

from math import sqrt
from time import perf_counter
import numpy as np
from ..root_only_certified.trace_bounds import added, fro, rounded
from .spin import ID, adjoint, channel, enclosure, physical_basis, product, scale
from .spin_spectrum import grouped_bounds
from .spin_strip import strip_bounds
from .spin_positive import GramRoot


def square_residual(z, B, cap):
    """Physical square of H=(z+z*)/2, including every intermediate cut.

    Form four low-bond terms separately instead of squaring a doubled bond.
    """
    star = adjoint(z)
    zz, a = rounded(product(z, z), cap)
    q, b = rounded(product(z, star), cap)
    r, c = rounded(product(star, z), cap)
    residual = added([(0.25, zz), (0.25, adjoint(zz)), (0.25, q), (0.25, r), (-1.0, B)])
    return fro(residual) + (2 * a + b + c) / 4


def gram_solve(n, t, degree=20, cap=12, verify_cap=12, window=1.0):
    start = perf_counter()
    if n < 2 or t <= 0 or degree < 1 or cap < 1 or verify_cap < 1 or window <= 0:
        raise ValueError(
            "positive finite time, degree, bonds, window and at least two sites required"
        )
    l, u, _ = enclosure(n, t)
    a, b = grouped_bounds(n, t)
    lo = max(l, a)
    hi = min(u, b)
    if hi > 1.5:
        a, b = strip_bounds(n, t, 6, 6)
        lo = max(lo, a)
        hi = min(hi, b)
    obs_hi = hi
    # Optional experimental narrower spectral window for proposing the
    # factor. It never enters a proof about the resulting factor.
    hi = max(1.0 + 1e-14, 1 + (hi - 1) * window)
    center = (hi + lo) / 2
    half = (hi - lo) / 2
    if half < 1e-12:
        raise ValueError("use the dyadic identity on the stationary tail")
    I = (ID,) * n
    B = channel(n, t)
    E = channel(n, t, True)
    Z = (
        scale(E, 1 / half)
        if center == 1
        else added([(1 / half, E), ((1 - center) / half, I)])
    )
    # Midpoint Chebyshev interpolant of fourth root; quality is determined
    # by the stored Gram verifier even when its proposal window was too small.
    theta = np.pi * (np.arange(degree + 1) + 0.5) / (degree + 1)
    target = (center + half * np.cos(theta)) ** 0.25
    coeff = (2 / (degree + 1)) * (
        np.cos(np.arange(degree + 1)[:, None] * theta) @ target
    )
    coeff[0] /= 2
    # Backward Clenshaw is much more efficient at restricted bond: small
    # high-order coefficients enter before truncation, instead of rounding
    # high-rank T_j(Z) and weighting them only after the cut.
    ahead = scale(I, 0.0)
    two = scale(I, 0.0)
    for j in range(degree, 0, -1):
        terms = [(coeff[j], I)]
        if j < degree:
            terms.append((2.0, product(Z, ahead)))
        if j < degree - 1:
            terms.append((-1.0, two))
        new, _ = rounded(added(terms), cap)
        two, ahead = ahead, new
    factor, _ = rounded(
        added([(coeff[0], I), (1.0, product(Z, ahead)), (-1.0, two)]), cap
    )
    raw = product(adjoint(factor), factor)
    norm = fro(raw)
    if norm == 0 or not np.isfinite(norm):
        raise ArithmeticError("unresolved Gram factor norm")
    compact, tail = rounded(raw, verify_cap)
    tail /= norm
    compact = scale(compact, 1 / norm)
    defect = square_residual(compact, B, max(verify_cap * 2, 8))
    # Distance of H to the normalized PSD Gram root is <=tail. Consequently
    # ||H_-|| <=tail. The gap of sqrt(B), when available, bounds the unsigned
    # difference via the two-sided Sylvester identity.
    bound = 3 * tail + min(sqrt(defect), defect / sqrt(lo) if lo > 0 else float("inf"))
    # A second proof considers the physical trace residual of the exact Gram.
    # ||X²-H²||_1/d <= tail(2+tail), a direct Schatten-Holder estimate.
    bound = min(bound, sqrt(tail * (2 + tail) + defect))
    return GramRoot(
        physical_basis(factor),
        norm,
        dict(
            n=n,
            t=t,
            degree=degree,
            cap=cap,
            work_cap=verify_cap,
            root_bond=max(v.shape[-1] for v in raw),
            factor_bond=max(v.shape[-1] for v in factor),
            spectral_lower=lo,
            spectral_upper=obs_hi,
            proposal_upper=hi,
            window=window,
            normalization=norm,
            hermitian_root_compression=tail,
            proxy_square_residual=defect,
            cp_bound=bound,
            negative=0.0,
            seconds=perf_counter() - start,
            method="Clenshaw Gram with physical residual",
        ),
    )


def choose_gram(
    n,
    t,
    target=1e-3,
    ladder=(
        (12, 6, 8, 1.0),
        (24, 10, 10, 1.0),
        (32, 12, 12, 1.0),
        (32, 12, 12, 0.6),
        (48, 16, 16, 1.0),
    ),
):
    """Choose a normalized PSD MPO, and report failures at the requested target.

    A returned tuple contains a physical vacuum/identity MPO. A GramRoot
    stores a computed physical factor and its measured normalization.
    """
    from .spin import evaluate, stationary_root

    if not np.isfinite(target) or target <= 0:
        raise ValueError("positive finite target required")
    if t == 0:
        root = evaluate(n, 0.0)
        return root.cores, dict(root.audit, target=target, status="pass", proposals=[])
    if t >= 1.0:
        ident, bound = stationary_root(n, t)
        if bound <= target:
            return ident, dict(
                n=n,
                t=t,
                target=target,
                status="pass",
                method="dyadic stationary identity",
                cp_bound=bound,
                root_bond=1,
                proposals=[],
                arithmetic="outward rational bound",
            )
    history = []
    best = None
    for degree, cap, work, window in ladder:
        candidate = gram_solve(n, t, degree, cap, work, window)
        h = candidate.audit
        history.append(
            {
                k: h[k]
                for k in ("degree", "cap", "work_cap", "window", "cp_bound", "seconds")
            }
        )
        if best is None or h["cp_bound"] < best.audit["cp_bound"]:
            best = candidate
        if best.audit["cp_bound"] <= target:
            break
    if best is None:
        raise ValueError("empty trial schedule")
    return best, dict(
        best.audit,
        target=target,
        status="pass" if best.audit["cp_bound"] <= target else "unresolved",
        proposals=history,
    )
