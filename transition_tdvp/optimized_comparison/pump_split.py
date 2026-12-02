"""Spatial even/odd dissipative loss integrating factor for the coherent pump."""

from copy import copy
from functools import lru_cache
import numpy as np
from factor_tdvp.tangent_solver import mpo, tn
from ..root_only_certified.coherent_algebra import multiply
from ..vacuum_spatial_tdvp.pump_spatial import CRE, Z, I, cut, normalize

jump = np.kron(CRE, I) + np.kron(Z, CRE)
D = jump.T @ jump


@lru_cache(None)
def hole_energy(n):
    """Sum of J_b†J_b. Each bond operator is local after string cancellation."""
    pair = D.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    u, s, v = np.linalg.svd(pair, full_matrices=False)
    keep = s > 1e-14
    left = u[:, keep] * s[keep]
    right = v[keep]
    w = np.zeros((len(right) + 2, 4, len(right) + 2))
    w[0, :, 0] = w[-1, :, -1] = I.reshape(4)
    w[0, :, 1:-1] = left
    w[1:-1, :, -1] = right
    d = tn.MPS(n)
    d.tensors = [w[:1]] + [w.copy() for _ in range(n - 2)] + [w[:, :, -1:]]
    d.max_bond = d.bond_dimension()
    d.center = n - 1
    return d


def loss(x, cap):
    k = multiply(hole_energy(x.n), x)
    return cut(tn.add(k, mpo.adjoint(k), alpha=-0.25, beta=-0.25), cap)


def sandwich_gate(h):
    g = np.eye(4) + np.expm1(-h / 2) * D / 2
    # ket and bra indices are adjacent at each physical site.
    return (
        np.kron(g, g)
        .reshape((2,) * 8)
        .transpose(0, 2, 1, 3, 4, 6, 5, 7)
        .reshape(16, 16)
    )


def propagate(x, h, cap):
    """Strang product of exact local congruences, with spatial TT cuts after layers."""
    y = copy(x)
    y.tensors = list(x.tensors)
    for parity, amount in ((0, h / 2), (1, h), (0, h / 2)):
        gate = sandwich_gate(amount)
        for j in range(parity, x.n - 1, 2):
            a, b = y.tensors[j : j + 2]
            left, right = a.shape[0], b.shape[-1]
            combined = (a.reshape(-1, a.shape[-1]) @ b.reshape(b.shape[0], -1)).reshape(
                left, 16, right
            )
            tensor = np.einsum("ij,ajb->aib", gate, combined, optimize=True)
            u, s, v = np.linalg.svd(
                tensor.reshape(4 * left, 4 * right), full_matrices=False
            )
            rank = max(1, np.count_nonzero(s > 2e-14 * s[0]))
            y.tensors[j] = u[:, :rank].reshape(left, 4, rank)
            y.tensors[j + 1] = (s[:rank, None] * v[:rank]).reshape(rank, 4, right)
        y = cut(y, cap)
    return y


def step(x, s, ds, cap, work, velocity, order):
    """Lawson midpoint/RK4 on F-A with the same stage force prescription."""
    mid = s + ds / 2
    h = ds * (2 * s + ds)
    hm = (ds / 2) * (2 * s + ds / 2)
    hr = h - hm

    def increment(y, at):
        return cut(tn.add(velocity(y), loss(y, work), alpha=2 * at, beta=-2 * at), work)

    f = increment(x, s)
    first = normalize(propagate(tn.add(x, f, beta=ds / 2), hm, work), cap)
    g = increment(first, mid)
    ex = propagate(x, hm, work)
    end = propagate(ex, hr, work)
    if order == 2:
        return tn.add(end, propagate(g, hr, work), beta=ds)
    second = normalize(tn.add(ex, g, beta=ds / 2), cap)
    q = increment(second, mid)
    last = normalize(tn.add(end, propagate(q, hr, work), beta=ds), cap)
    k = increment(last, s + ds)
    early = propagate(f, h, work)
    middle = propagate(tn.add(g, q), hr, work)
    total = cut(tn.add(tn.add(early, k), middle, beta=2.0), work)
    return tn.add(end, total, beta=ds / 6)
