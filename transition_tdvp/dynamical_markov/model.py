"""Physical channel schedule and minimal adapter to frozen EXTENDED."""

from time import perf_counter
import numpy as np
from scipy import sparse
from ..compact_siip.force import MPOModel
from ..loss_siip.spin import supplied
from ..loss_siip.integrate import evolve
from ..loss_siip.study import EXTENDED
from ..pump_scaling.kernels import round_root
from factor_tdvp.tangent_solver import matrix

X = np.array([[0.0, 1.0], [1.0, 0.0]])
Z = np.diag([1.0, -1.0])
I = np.eye(2)
TC = np.log(2.0)
TIMES = sorted(
    [0.001, 0.01, 0.2, 1.0, 1.2, TC] + [TC + d for d in [-0.1, -0.01, -0.001, 0.001, 0.01, 0.1]]
)


def terms(n, V):
    edges = [{i: X, i + 1: X} for i in range(n - 1)]
    return (
        [(1.0, e) for e in edges]
        + [(0.8, {i: Z}) for i in range(1, n, 2)]
        + [(V, {i: Z, i + 2: Z}) for i in range(1, n - 2, 2) if V],
        [(0.15, e) for e in edges],
    )


def spin(n, op):
    out = sparse.csr_matrix([[1.0]])
    for j in range(n):
        out = sparse.kron(out, op.get(j, I), format="csr")
    return out


def generator(n, H, L):
    """Finite-state MPO, one path per local product commutator or jump."""
    paths = []
    for c, op in H:
        paths += [
            (-1j * c, {i: np.kron(a, I) for i, a in op.items()}),
            (1j * c, {i: np.kron(I, a.T) for i, a in op.items()}),
        ]
    for rate, op in L:
        paths += [
            (rate, {i: np.kron(a, a.conj()) for i, a in op.items()}),
            (-rate, {min(op): np.eye(4)}),
        ]
    rails = [[k for k, (_, p) in enumerate(paths) if min(p) <= i < max(p)] for i in range(-1, n)]
    for i in range(n):
        a, b = rails[i : i + 2]
        w = np.zeros((len(a) + 2, 4, 4, len(b) + 2), complex)
        w[0, :, :, 0] = w[-1, :, :, -1] = np.eye(4)
        for k, (c, p) in enumerate(paths):
            if min(p) <= i <= max(p):
                u = 0 if min(p) == i else 1 + a.index(k)
                v = -1 if max(p) == i else 1 + b.index(k)
                w[u, :, :, v] += (c if u == 0 else 1) * p.get(i, np.eye(4))
        if i == 0:
            w = w[:1]
        if i == n - 1:
            w = w[:, :, :, -1:]
        yield w


def opening(n, H, L, h):
    """Positive first interval from a symmetric product of elementary CP maps."""
    rho = np.zeros((2**n, 2**n), complex)
    rho[0, 0] = 1.0
    rotations = [
        np.cos(c * h / 2) * sparse.eye(2**n) - 1j * np.sin(c * h / 2) * spin(n, o) for c, o in H
    ]
    for u in rotations:
        rho = u @ rho @ u.getH()
    for g, o in L:
        u = spin(n, o)
        p = -0.5 * np.expm1(-2 * g * h)
        rho = (1 - p) * rho + p * (u @ rho @ u.getH())
    for u in reversed(rotations):
        rho = u @ rho @ u.getH()
    ind = np.flatnonzero(np.any(rho != 0, axis=1))
    ix = np.ix_(ind, ind)
    e, q = np.linalg.eigh(rho[ix])
    if min(e) < -1e-12:
        raise ArithmeticError("opening lost positivity")
    rho[ix] = (q * np.sqrt(np.maximum(e, 0))) @ q.conj().T
    return rho


class Frozen(MPOModel):
    def __init__(self, y, n, H, L):
        self.stats = []
        super().__init__(supplied(y, n, EXTENDED.cap), generator(n, H, L))

    def retract(self, x, cap):
        return round_root(x, cap, relative_tol=1.5e-4)

    def force(self, *args, **kwargs):
        y, info = super().force(*args, **kwargs)
        self.stats.append(info)
        return y, info


def baseline(n, V, end=1.2, h=0.001):
    tick = perf_counter()
    H, L = terms(n, V)
    y = opening(n, H, L, h)
    op = perf_counter() - tick
    model = Frozen(y, n, H, L)
    setup = perf_counter() - tick - op
    states, work = evolve(model, [h] + [t for t in TIMES if h < t < end] + [end], EXTENDED)
    for fld in ("build_seconds", "solve_seconds", "round_seconds"):
        work[fld] = sum(i[fld] for i in model.stats)
    work.update(
        n=n,
        V=V,
        end=end,
        opening=op,
        init=setup,
        force_bond=max(i["force_bond"] for i in model.stats),
    )
    return [(t, matrix(x)) for t, x in states], work
