"""Independent physical observers. No update may import from this module."""

from functools import lru_cache

import numpy as np
from scipy.linalg import expm

from ..dynamical_markov.model import X, terms
from ..dynamical_markov.reference import rho, root
from ..dynamical_markov.spatial_reference import (
    chain_distance,
    chain_overlap,
    prefix_root,
)

GUARD = 2.0e-6


def matrix(y):
    """Tiny verification only."""
    n = len(y)
    if n > 9:
        raise ValueError("dense verification restricted to nine or fewer physical sites")
    a = y[0]
    for b in y[1:]:
        a = (a.reshape(-1, len(b)) @ b.reshape(len(b), -1)).reshape(-1, b.shape[2])
    axes = list(range(0, 2 * n, 2)) + list(range(1, 2 * n, 2))
    return a.reshape((2,) * (2 * n)).transpose(axes).reshape(2**n, 2**n)


@lru_cache(maxsize=8)
def _bath(n, V, t, k):
    if k == 0:
        return rho(n, V, t)
    a = _bath(n, V, t, k - 1)
    order = np.arange(len(a)) ^ (5 << (n - 2 * k - 1))
    p = -np.expm1(-t)
    return (1.0 - p) * a + p * a[np.ix_(order, order)]


def physical_prefix(n, V, t, k=-1, u=0.0, det=False, finish=False):
    if k < 0:
        return root(rho(n, V, t))
    if finish:
        return root(_bath(n, V, t, k + 1))
    a = _bath(n, V, t, k)
    order = np.arange(len(a)) ^ (5 << (n - 2 * k - 3))
    p = -0.5 * np.expm1(-2 * u)
    if det:
        p = 1.0 - p
    return root((1.0 - p) * a + p * a[np.ix_(order, order)])


def _adjoint(y):
    return [v[:, [0, 2, 1, 3], :].conj() for v in y]


def metrics(y):
    """Full norm and adjoint defect via transfer matrices on long chains."""
    value = chain_overlap(y, y).real
    skew2 = 2 * (value - chain_overlap(y, _adjoint(y)).real)
    # Values indistinguishable from cancellation only give an upper estimate.
    return abs(np.sqrt(value) - 1), np.sqrt(max(0.0, skew2))


def _gate(y, i, width, g):
    a = y[i]
    for b in y[i + 1 : i + width]:
        a = np.tensordot(a, b, axes=([-1], [0])).reshape(len(a), -1, b.shape[-1])
    a = g @ a
    for j in range(i, i + width - 1):
        p, s, v = np.linalg.svd(a.reshape(4 * len(a), -1), full_matrices=False)
        d = max(1, np.count_nonzero(s > 2.0e-14 * s[0]))
        y[j] = p[:, :d].reshape(len(a), 4, d)
        a = (s[:d, None] * v[:d]).reshape(d, -1, a.shape[-1])
    y[i + width - 1] = a


def _rot(y, i, j, term, t):
    w = j - i + 1
    p = np.eye(1)
    for k in range(i, j + 1):
        p = np.kron(p, term.get(k, np.eye(2)))
    u = expm(-1j * t * p)
    order = [offset + axis for offset in (0, 2 * w) for k in range(w) for axis in (k, k + w)]
    g = np.kron(u, u.conj()).reshape((2,) * (4 * w)).transpose(order).reshape(4**w, 4**w)
    _gate(y, i, w, g)


def strang(n, V, t):
    """Independent one-step Strang *root*, with a nested-commutator radius.

    Physical XX jumps on an open path give orthogonal computational words
    from the vacuum for every subset of edges. All XX channels commute
    with the XX rotations. Remaining terms are physical diagonal rotations.
    The bound is conservative for late times and does not certify them.
    """
    H, L = terms(n, V)
    x = H[: n - 1]
    z = H[n - 1 :]
    assert len(x) == len(L) == n - 1 and all(np.all(a == X) for _, op in x for a in op.values())
    y = [np.array([1.0, 0.0, 0.0, 0.0]).reshape(1, 4, 1) for _ in range(n)]
    swap = np.kron(X, X)
    for g, op in L:
        p = -0.5 * np.expm1(-2 * g * t)
        _gate(y, min(op), 2, np.sqrt(1.0 - p) * np.eye(16) + np.sqrt(p) * np.kron(swap, swap))
    for c, op in x:
        _rot(y, min(op), max(op), op, c * t)
    for c, op in z:
        _rot(y, min(op), max(op), op, 0.5 * c * t)
    # Hermitian 1->1 superoperator norms, the active overlap graph and
    # [A,[B,C]] <= 4 ||A|| ||B|| ||C||. Terms within each layer commute.
    Xs = [(2 * (abs(c) + g), set(op)) for (c, op), (g, _) in zip(x, L)]
    Zs = [(2 * abs(c), set(op)) for c, op in z]

    def nested(lhs, rhs):
        return 4 * sum(c * sum(d for d, u in lhs if s & u) ** 2 for c, s in rhs)

    defect = t**3 * (nested(Zs, Xs) / 24 + nested(Xs, Zs) / 12)
    return y, np.sqrt(min(2.0, defect)) + GUARD


def score(y, V, t, k=-1, u=0.0, det=False, finish=False):
    n = len(y)
    quality = "physical"
    guard = GUARD
    pair_error = ""
    if n <= 9:
        a = matrix(y)
        goal = physical_prefix(n, V, t, k, u, det, finish)
        err = np.linalg.norm(a - goal)
        norm2 = np.vdot(a, a).real
        pair_error = np.sqrt(
            max(
                0.0,
                0.5 * (norm2 - 1.0) ** 2
                + (norm2 + 1.0) * err**2
                - 0.5 * err**4
                + 2.0 * np.vdot(a, goal).imag ** 2,
            )
        )
        drift = abs(np.sqrt(norm2) - 1.0)
        skew = np.linalg.norm(a - a.conj().T)
        # Negative part of the Hermitian component. Principal target unchanged.
        negative = np.linalg.norm(np.minimum(np.linalg.eigvalsh((a + a.conj().T) * 0.5), 0.0))
    else:
        if V == 0.0:
            if k < 0:
                goal = prefix_root(n, t)
            elif finish:
                goal = prefix_root(n, t, k + 1)
            else:
                goal = prefix_root(n, t, k, u, det)
            quality = "bond-four"
        else:
            if k >= 0:
                raise ValueError("large interacting bound is spin-only")
            goal, guard = strang(n, V, t)
            quality = "split bound"
        err = chain_distance(y, goal)
        drift, skew = metrics(y)
        negative = ""
    return dict(
        error=err,
        delta=guard,
        drift=drift,
        skew=skew,
        negative=negative,
        quality=quality,
        pair_error=pair_error,
        bond=max(a.shape[-1] for a in y),
    )
