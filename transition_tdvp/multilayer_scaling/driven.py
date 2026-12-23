"""Offline exact spin-sector observer. No exchange symmetry after preparation."""

from functools import lru_cache

import numpy as np

from ..dynamical_markov import reference
from ..rank_controlled_siip.reference import basis

WIDTHS = (3, 4, 5, 6)
LOSS_RADIUS = 1e-10
ROOT_RADIUS = 2e-7


def _unpair(a, n):
    axes = (*range(0, 2 * n, 2), *range(1, 2 * n, 2))
    return a.reshape((2,) * (2 * n)).transpose(axes).reshape(2**n, 2**n)


def matrix(y):
    """Dense spin matrix including all parity sectors, using a balanced product."""
    if not 1 <= len(y) <= 11:
        raise ValueError("dense grading limited to eleven sites")
    mid = len(y) // 2
    left = right = np.ones((1, 1), complex)
    for a in y[:mid]:
        left = (left @ a.reshape(len(a), -1)).reshape(-1, a.shape[-1])
    for a in reversed(y[mid:]):
        right = (a.reshape(-1, a.shape[-1]) @ right).reshape(len(a), -1)
    return _unpair(left @ right, len(y))


@lru_cache(8)
def _initial(n, v, t):
    # Even spin words give all reachable rows and columns. Sort them for tracing.
    word = np.arange(1 << (n - 1))
    phys = word ^ (word << 1)
    perm = np.argsort(phys)
    even = phys[perm]
    if n == 9 or v == 0:
        density = reference.rho(n, v, t)[np.ix_(even, even)]
    else:
        # Independent Chebyshev propagation prior to the drive. Transform all
        # entries to physical spin coordinates once, without TT compression.
        x = basis.density(n // 2, t, v)
        for _ in range(n // 2):
            x = np.tensordot(x, basis._inverse.T, axes=(0, 0))
        density = _unpair(x, n - 1)[np.ix_(perm, perm)]
    return even, density


def _spectrum(a):
    if abs(np.trace(a) - 1) > 1e-11 or np.linalg.norm(a - a.conj().T) > 1e-11:
        raise ArithmeticError("invalid physical density")
    w, u = np.linalg.eigh((a + a.conj().T) / 2)
    if -w[w < 0].sum() > 1e-12:
        raise ArithmeticError("nonpositive physical density")
    p = w[w > 0]
    return (u * np.sqrt(w.clip(min=0))) @ u.conj().T, -float(p @ np.log(p))


class Observer:
    """Sequential physical maps and conjugations, independent of either solver."""

    def __init__(self, n, v, t):
        if n not in (9, 11):
            raise ValueError("driven reference is validated for N=9 and 11")
        self.n = n
        self.even, self.rho = _initial(n, v, t)
        self.ix = np.ix_(self.even, self.even)
        self.lookup = np.full(2**n, -1)
        self.lookup[self.even] = np.arange(len(self.even))
        self.js = tuple(range(0, n - 2, 2))
        self.flips = {}
        for j in self.js:
            p = self.lookup[self.even ^ (5 << (n - 3 - j))]
            assert min(p) >= 0 and np.array_equal(p[p], np.arange(len(p)))
            self.flips[j] = np.ix_(p, p)
        z = sum(1 - 2 * ((self.even >> (n - 1 - j)) & 1) for j in range(0, n, 2))
        self.phase = np.exp(-1j * np.pi * z / 8)
        self.root, self.h = _spectrum(self.rho)

    def _window(self, a, j, w):
        left = min(max(0, j - (w - 3) // 2), self.n - w)
        right = self.n - left - w
        env = np.arange(1 << (self.n - w))[:, None]
        off = ((env >> right) << (right + w)) | (env & ((1 << right) - 1))
        ix = self.lookup[off | (np.arange(1 << w) << right)]
        valid = ix >= 0
        return np.sum(
            a[ix[:, :, None], ix[:, None, :]], axis=0, where=valid[:, :, None] & valid[:, None, :]
        )

    def _update(self, b, js):
        root, h = _spectrum(b)
        out = {"change": float(np.linalg.norm(b - self.rho))}
        for w in WIDTHS:

            def delta(j, w=w):
                return reference.entropy(self._window(b, j, w)) - reference.entropy(
                    self._window(self.rho, j, w)
                )

            # For a product rotation keep the signed residual of largest
            # magnitude across all map windows, including the two boundaries.
            out[f"L{w}"] = max((h - self.h - delta(j) for j in js), key=abs)
            out[f"e{w}"] = LOSS_RADIUS
        self.rho, self.h, self.root = b, h, root
        return out

    def step(self, j, q):
        if j not in self.js or not (0 <= q <= 1):
            raise ValueError("invalid physical channel")
        return self._update((1 - q) * self.rho + q * self.rho[self.flips[j]], (j,))

    def rotate(self):
        b = (self.phase[:, None] * self.rho) * self.phase.conj()
        return self._update(b, self.js)

    def score(self, y):
        if len(y) != self.n:
            raise ValueError("MPO length mismatch")
        a = matrix(y)
        a[self.ix] -= self.root
        return float(np.linalg.norm(a)), ROOT_RADIUS
