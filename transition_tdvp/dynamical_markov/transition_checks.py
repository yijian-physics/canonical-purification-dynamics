"""Fresh cross-checks of the physical reference and the joint evolution."""

from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import expm_multiply

from .reference import GAMMA, TC, X, Z, bath_layer, cmi, corr, physical, rho, root

CHECK = (
    0.001,
    0.01,
    0.2,
    TC - 0.1,
    TC - 0.01,
    TC - 0.001,
    TC,
    TC + 0.001,
    TC + 0.01,
    TC + 0.1,
    1.0,
    1.2,
)


def _operator(n, factors):
    a = sparse.csr_matrix([[1.0]])
    for i in range(n):
        a = sparse.kron(a, factors.get(i, np.eye(2)), format="csr")
    return a


@lru_cache(maxsize=1)
def _joint_generator(V):
    """Full 128-state spin+bath Hilbert space, no sector or Kraus reduction."""
    n, m = 5, 2
    unit = sparse.eye(2 ** (n + m))
    pairs = [_operator(n + m, {i: X, i + 1: X}) for i in range(n - 1)]
    h = sum(pairs) + 0.8 * sum(_operator(n + m, {i: Z}) for i in range(1, n, 2))
    h += V * _operator(n + m, {1: Z, 3: Z})
    decay = np.array([[0.0, 1.0], [0.0, 0.0]])
    jumps = [np.sqrt(GAMMA) * u for u in pairs]
    for i in range(m):
        jumps.append(_operator(n + m, {2 * i: X, 2 * i + 2: X, n + i: decay}))

    def kron(a, b):
        return sparse.kron(a, b, format="csr")

    g = -1j * (kron(h, unit) - kron(unit, h.T))
    for l in jumps:
        t = l.getH() @ l
        g += kron(l, l.conj()) - 0.5 * (kron(t, unit) + kron(unit, t.T))
    return g


def joint(V, t):
    d = 128
    e = np.zeros((d, d), complex)
    e[3, 3] = 1.0  # 00000 11
    y = expm_multiply(_joint_generator(V) * t, e.ravel())
    return np.trace(y.reshape(32, 4, 32, 4), axis1=1, axis2=3)


def commutator():
    """Local Frobenius norm of [field channel generator, jump generator]."""
    z = 0.8 * np.kron(np.eye(2), Z)
    flip = np.kron(X, X)
    g = -1j * (np.kron(z, np.eye(4)) - np.kron(np.eye(4), z))
    d = GAMMA * (np.kron(flip, flip) - np.eye(16))
    return float(np.linalg.norm(g @ d - d @ g))


def ode(n, V, times, rtol):
    """Full physical, unprojected density for DOP853 convergence checks."""
    d = 2**n
    flip = [_operator(n, {i: X, i + 1: X}) for i in range(n - 1)]
    h = sum(flip) + 0.8 * sum(_operator(n, {i: Z}) for i in range(1, n, 2))
    h += V * sum(_operator(n, {i: Z, i + 2: Z}) for i in range(1, n - 2, 2))

    def rhs(t, y):
        a = y.reshape(d, d)
        b = -1j * (h @ a - (h @ a.T).T) - GAMMA * (n - 1) * a
        for f in flip:
            b += GAMMA * (f @ (f @ a).T).T
        return b.ravel()

    y0 = np.zeros(d * d, complex)
    y0[0] = 1.0
    out = solve_ivp(
        rhs, (0.0, times[-1]), y0, method="DOP853", t_eval=times, rtol=rtol, atol=rtol * 1.0e-3
    )
    if not out.success:
        raise ValueError(out.message)
    return out.y.T.reshape(-1, d, d)


def compare(n, V, t, bath, other, method, elapsed):
    exact = rho(n, V, t, bath)
    y = root(exact)
    z = root(other)
    return dict(
        n=n,
        V=V,
        time=t,
        bath=int(bath),
        check=method,
        density_error=np.linalg.norm(other - exact),
        root_error=np.linalg.norm(y - z),
        trace_error=abs(np.trace(other) - 1),
        hermiticity=np.linalg.norm(other - other.conj().T),
        min_eig=np.linalg.eigvalsh((other + other.conj().T) / 2)[0],
        cmi_discrepancy=abs(cmi(exact) - cmi(other)),
        corr_discrepancy=abs(corr(y) - corr(z)),
        seconds=elapsed,
    )


def verify():
    for V in (0.0, 0.5):
        for t in CHECK:
            t0 = perf_counter()
            a = joint(V, t)
            yield compare(5, V, t, True, a, "joint", perf_counter() - t0)
    for n in [5, 7, 9]:
        for t in (0.001, 0.2, TC, 1.2):
            t0 = perf_counter()
            v = physical(n, 0.0, t)
            elapsed = perf_counter() - t0
            for bath in (False, True):
                a = bath_layer(v, -np.expm1(-t)) if bath else v
                yield compare(n, 0.0, t, bath, a, "spin_sparse", elapsed)
        # For interacting runs compare a different propagator on the complete basis.
        for tol in (3.0e-10, 3.0e-13):
            t0 = perf_counter()
            series = ode(n, 0.5, CHECK, tol)
            elapsed = perf_counter() - t0
            for t, data in zip(CHECK, series):
                for bath in (False, True):
                    a = bath_layer(data, -np.expm1(-t)) if bath else data
                    yield compare(n, 0.5, t, bath, a, f"DOP853_{tol:g}", elapsed)
