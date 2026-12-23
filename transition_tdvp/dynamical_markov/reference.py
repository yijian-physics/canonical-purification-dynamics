"""Independent physical observers. No update routine should import this module."""

from functools import lru_cache
import math

import numpy as np
from scipy import sparse
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

TC = math.log(2.0)
GAMMA = 0.15
X = np.array([[0.0, 1.0], [1.0, 0.0]])
Z = np.diag([1.0, -1.0])
F = np.kron(X, X)


def _check(n, t):
    if n < 5 or n % 2 == 0 or not (0 <= t < np.inf):
        raise ValueError("expected odd N >= 5 and nonnegative finite time")


def root(a):
    """Principal positive square root. Exclude exact null rows before diagonalizing."""
    active = np.flatnonzero(np.any(a != 0, axis=0) | np.any(a != 0, axis=1))
    ind = np.ix_(active, active)
    b = a[ind]
    if np.linalg.norm(b - b.conj().T) > 1.0e-11:
        raise ArithmeticError("non-Hermitian reference density")
    e, u = np.linalg.eigh((b + b.conj().T) / 2)
    if e.size and e[0] < -1.0e-11:
        raise ArithmeticError("negative reference density")
    out = np.zeros_like(a, dtype=complex)
    out[ind] = (u * np.sqrt(np.maximum(0.0, e))) @ u.conj().T
    return out


def entropy(a):
    vals = np.linalg.eigvalsh((a + a.conj().T) / 2)
    if vals.min() < -1.0e-11:
        raise ArithmeticError("negative marginal")
    vals = vals[vals > 0.0]
    return -float(vals @ np.log(vals))


def cmi(a):
    """Physical I(first:last|interior), in nats."""
    d = len(a) // 4
    b = a.reshape(2, d, 2, 2, d, 2)
    ab = np.trace(b, axis1=2, axis2=5).reshape(2 * d, 2 * d)
    bc = np.trace(b, axis1=0, axis2=3).reshape(2 * d, 2 * d)
    mid = np.trace(ab.reshape(2, d, 2, d), axis1=0, axis2=2)
    return entropy(ab) + entropy(bc) - entropy(mid) - entropy(a)


def corr(y):
    """Endpoint doubled X correlation for a physical principal root."""
    flip = np.arange(len(y)) ^ ((len(y) // 2) | 1)
    return float(np.vdot(y, y[np.ix_(flip, flip)]).real)


def bath_layer(a, p):
    """Mix each physical (2k-1, 2k+1) pair, tracing the baths at fixed time."""
    n = int(np.log2(len(a)))
    if not 0 <= p <= 1 or len(a) != 2**n or n % 2 == 0:
        raise ValueError("invalid probability or chain")
    for j in range(0, n - 2, 2):
        flip = np.arange(len(a)) ^ (5 << j)
        a = (1.0 - p) * a + p * a[np.ix_(flip, flip)]
    return a


@lru_cache(None)
def _pair_generator():
    i = np.eye(2)
    jumps = np.kron(X, i), np.kron(i, X)
    h = sum(jumps) + 0.8 * np.kron(Z, Z)
    unit = np.eye(4)
    return -1j * (np.kron(h, unit) - np.kron(unit, h.T)) + GAMMA * sum(
        np.kron(j, j) - np.eye(16) for j in jumps
    )


def dimer(t, bath=False):
    a = expm(t * _pair_generator())[:, 0].reshape(4, 4)
    if bath:
        p = -np.expm1(-t)
        a = (1.0 - p) * a + p * (F @ a @ F)
    return (a + a.conj().T) / 2


def dimer_data(t, bath=False):
    a = dimer(t, bath)
    y = root(a)
    q = float(np.vdot(y, F @ y @ F).real)
    deficit = float(np.linalg.norm(y - F @ y @ F) ** 2 / 2)
    if np.array_equal(a, F @ a @ F):
        # An exact symmetry of the density also holds for its principal root.
        return q, 0.0, 0.0, math.inf
    logq = (math.log(q) if q > 0.0 else -math.inf) if deficit > 0.5 else math.log1p(-deficit)
    xi = -2 / logq if logq else math.inf
    return q, deficit, logq, xi


def _embed(a, m):
    b = a
    for _ in range(m - 1):
        b = np.kron(b, a)
    bits = np.arange(4**m)
    phys = bits ^ (bits << 1)
    out = np.zeros((2 * len(b), 2 * len(b)), dtype=complex)
    out[np.ix_(phys, phys)] = b
    return out


def root_mpo(n, t, bath=False):
    """Exact V=0 observer. The virtual index carries (b_j, b'_j)."""
    from factor_tdvp.tangent_solver import tn

    _check(n, t)
    y = root(dimer(t, bath))
    # dimer row/column -> interleaved bit pairs
    block = y.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    d = np.arange(4)
    copy = d[:, None, None] ^ d[None, :, None] == d[None, None, :]
    cores = []
    for j in range(n):
        a = copy * block[:, None, :] if j % 2 else copy.astype(complex)
        if j == 0:
            a = a[:1]
        if j == n - 1:
            a = a[:, :, :1]
        cores.append(a)
    x = tn.MPS(n, max_bond=4)
    x.tensors = cores
    x.center = 0
    x.move_center(n - 1)
    return x


@lru_cache(maxsize=4)
def physical_generator(n, V):
    """Sparse row-vectorized Liouvillian in the reachable physical spin basis.

    Each physical XX flips two adjacent bits. Retain every even basis word, no
    dimer coordinates. Verification also uses a full joint Liouvillian.
    """
    even = np.array([i for i in range(2**n) if bin(i).count("1") % 2 == 0])
    z = 1 - 2 * ((even[:, None] >> np.arange(1, n, 2)) & 1)
    energies = 0.8 * z.sum(axis=1) + V * (z[:, :-1] * z[:, 1:]).sum(axis=1)
    d = len(even)
    i = sparse.eye(d, format="csr")
    h = sparse.diags(energies, format="csr")
    diff = sparse.eye(d * d, format="csr") * (-GAMMA * (n - 1))
    for j in range(n - 1):
        flip = i[np.searchsorted(even, even ^ (3 << j))]
        h += flip
        diff += GAMMA * sparse.kron(flip, flip, format="csr")
    g = diff - 1j * (sparse.kron(h, i, format="csr") - sparse.kron(i, h.T, format="csr"))
    return even, g.tocsr()


@lru_cache(maxsize=96)
def _physical(n, V, t):
    even, g = physical_generator(n, V)
    e = np.zeros(g.shape[0], complex)
    e[0] = 1.0
    x = expm_multiply(t * g, e).reshape(len(even), len(even))
    if abs(np.trace(x) - 1) > 1.0e-11 or np.linalg.norm(x - x.conj().T) > 1.0e-11:
        raise ArithmeticError("trace or Hermiticity drift in physical reference")
    return (x + x.conj().T) / 2


def physical(n, V, t):
    """Spin-only physical evolution by sparse exponential action."""
    _check(n, t)
    if n > 9:
        raise ValueError("sparse observer limited to N<=9")
    even, _ = physical_generator(n, V)
    out = np.zeros((2**n, 2**n), complex)
    out[np.ix_(even, even)] = _physical(n, V, t)
    return out


def rho(n, V, t, bath=False):
    """Physical density, big-endian ordering. V=0 uses the product reference."""
    _check(n, t)
    if n > 11:
        raise ValueError("use root_mpo for large noninteracting chains")
    if V == 0:
        return _embed(dimer(t, bath), (n - 1) // 2)
    a = physical(n, V, t)
    return bath_layer(a, -np.expm1(-t)) if bath else a
