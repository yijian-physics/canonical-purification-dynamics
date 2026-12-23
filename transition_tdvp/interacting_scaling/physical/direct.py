"""Independent direct physical density propagation and CMI differences."""

import numpy as np
from ...dynamical_markov.lift import strang, grid, Op
from ...dynamical_markov.lift_observe import exact_op
from ...adaptive_local_lift.solver import start
from ...cmi_loss_lift.s120 import reduced, unfold
from functools import lru_cache

TIMES = [0.001, 0.01, 0.2, 0.25, 0.5, 1.0, 1.2, 2.0]


def schedule(n, v, h, screen=False):
    ops = strang(n, v, h)
    if screen:
        p = -0.5 * np.expm1(-2 * h)
        ops += [Op(kind, j, 1, p) for kind in ("xnoise", "znoise") for j in range(n)]
    return ops


def initialize(n, screen=False):
    return [Op("xnoise", j, 1, 0.30) for j in range(n)] if screen else []


def apply(r, op):
    n = len(r).bit_length() - 1
    if op.kind == "xnoise":
        ix = np.arange(len(r)) ^ (1 << (n - op.j - 1))
        return (1 - op.arg) * r + op.arg * r[ix[:, None], ix]
    if op.kind == "znoise":
        signs = 1 - 2 * ((np.arange(len(r)) >> (n - op.j - 1)) & 1)
        return (1 - op.arg) * r + op.arg * (signs[:, None] * r * signs)
    return exact_op(r, op)


@lru_cache(None)
def indices(n):
    j = np.arange(2**n)
    parity = np.bitwise_xor.reduce([(j >> k) & 1 for k in range(n)], axis=0)
    return j[parity == 0], j[parity == 1]


def entropy(r):
    n = len(r).bit_length() - 1
    x = np.concatenate([np.linalg.eigvalsh(r[k[:, None], k]) for k in indices(n)])
    assert abs(x.sum() - 1) < 1e-10 and min(x) > -1e-10
    x = x[x > 0]
    return float(-x @ np.log(x))


def local(r, n, l, w):
    return reduced(r, n, range(l, l + w))


def loss(r, b, n, op, ds, w):
    l = start(n, op.j, op.width, w)
    a = local(r, n, l, w)
    m = Op(op.kind, op.j - l, op.width, op.arg)
    return ds - (entropy(apply(a, m)) - entropy(a))


@lru_cache(maxsize=6)
def generator(n, v):
    """Sparse physical Hamiltonian, with no basis truncation."""
    from scipy.sparse import csr_matrix

    j = np.arange(1 << n)
    x = [j ^ (3 << i) for i in range(n - 1)]
    z = [1 - 2 * ((j >> k) & 1) for k in range(1, n, 2)]
    diag = 0.8 * sum(z) + v * sum(a * b for a, b in zip(z, z[1:]))
    H = csr_matrix(
        (np.r_[diag, np.ones(len(j) * (n - 1))], (np.tile(j, n), np.concatenate([j] + x))),
        shape=(len(j), len(j)),
    )
    return H, x


def segment(rho, v, h):
    """Continuous spin generator for h, without local refreshes."""
    n = len(rho).bit_length() - 1
    H, x = generator(n, v)
    bound = 2 * ((n - 1) * 1.15 + 0.8 * (n // 2) + abs(v) * (n // 2 - 1))
    steps = max(1, int(np.ceil(bound * h)))
    result = rho.astype(complex, copy=True)
    for _ in range(steps):
        term = result.copy()
        for k in range(1, 23):
            y = -1j * ((H @ term) - (H @ term.T).T) - 0.15 * len(x) * term
            for m in x:
                y += 0.15 * term[m[:, None], m]
            term = y * (h / (k * steps))
            result += term
            if k >= 6 and np.linalg.norm(term) < 2e-17:
                break
    return result
