"""Numerically extrapolated independent references from short interacting chains.

Only the offline observer uses the exchange and bond-bit representation.
No solver path consumes this module, its parameters or scored errors.
"""

from functools import lru_cache
import numpy as np

from .basis import density, principal, to_tt


def overlap(a, b):
    """Frobenius overlap in the orthogonal 10-component local basis."""
    z = np.ones((1, 1))
    for x, y in zip(a, b):
        q = (z @ y.reshape(len(y), -1)).reshape(-1, y.shape[-1])
        z = x.reshape(-1, x.shape[-1]).conj().T @ q
    return z.item()


def distance(a, b):
    return float(np.sqrt(max(0.0, (overlap(a, a) + overlap(b, b) - 2 * overlap(a, b)).real)))


def _left(x, sites, weight):
    """Left boundary indexed by (10,)*sites plus the last TT rank."""
    x = x.reshape(-1, len(weight)) * weight[None, :]
    out = []
    q = 1
    for i in range(sites - 1):
        a, s, b = np.linalg.svd(x.reshape(q * 10, -1), full_matrices=False)
        k = max(1, int(np.count_nonzero(np.cumsum(s[::-1] ** 2) > 1.0e-25)))
        out.append(a[:, :k].copy().reshape(q, 10, k))
        x = s[:k, None] * b[:k]
        q = k
    return out + [x.reshape(q, 10, -1) / weight[None, None, :]]


class Observer:
    """One clock. done baths have p(t), pending is an optional next probability."""

    def __init__(self, t, V=0.5, exponent=0.5):
        self.exponent = exponent
        self.t = float(t)
        self.V = float(V)
        self.p = float(-np.expm1(-t))
        if abs(self.p - 0.5) < 1.0e-14:
            self.p = 0.5
        # Cache locally to avoid reference cycles holding previous clock data.
        self.rho = {}
        self._small = lru_cache(maxsize=9)(self._small)
        self._split = lru_cache(maxsize=64)(self._split)
        self._window = lru_cache(maxsize=112)(self._window)

    def clear(self):
        self._window.cache_clear()
        self._split.cache_clear()
        self._small.cache_clear()
        self.rho.clear()

    def _small(self, pattern):
        k = len(pattern)
        if k not in self.rho:
            self.rho[k] = density(k, self.t, self.V)
        return principal(self.rho[k], pattern, self.exponent)

    def _split(self, pattern, a, tol):
        y = self._small(pattern).reshape(10**a, -1)
        u, s, v = np.linalg.svd(y, full_matrices=False)
        k = max(1, int(np.count_nonzero(s > tol * s[0])))
        return u[:, :k].conj().T / np.sqrt(s[:k, None]), v[:k].conj().T / np.sqrt(s[:k])

    def _window(self, pattern, a, tol, kind):
        b = len(pattern) - a - 1
        y = self._small(pattern)
        if kind == "left":
            _, r = self._split(pattern[1:], a, tol)
            return _left(y.reshape(-1, 10**b) @ r, a + 1, 1.0 / np.linalg.norm(r, axis=0))
        l, _ = self._split(pattern[:-1], a, tol)
        x = l @ y.reshape(10**a, -1)
        if kind == "right":
            right = _left(
                x.reshape(len(l), *([10] * (b + 1))).T, b + 1, 1.0 / np.linalg.norm(l, axis=1)
            )
            return [v.transpose(2, 1, 0) for v in right[::-1]]
        _, r = self._split(pattern[1:], a, tol)
        return [(x.reshape(-1, 10**b) @ r).reshape(len(l), 10, -1)]

    def prediction(self, p, a=3, b=2, tol=1.0e-5):
        """Sliding weighted Hankel/pseudoinverse fit to compact exact roots."""
        w = a + b + 1
        if len(p) <= w:
            return to_tt(self._small(tuple(p)), 1.0e-12)
        seq = []
        for i in range(len(p) - w + 1):
            kind = "left" if i == 0 else ("right" if i == len(p) - w else "middle")
            seq.extend(self._window(tuple(p[i : i + w]), a, tol, kind))
        return seq

    def pattern(self, m, done=0, pending=None):
        if not 0 <= done <= m or (pending is not None and done == m):
            raise ValueError("bath prefix outside chain")
        x = [self.p] * done + [0.0] * (m - done)
        if pending is not None:
            x[done] = float(pending)
        return tuple(x)
