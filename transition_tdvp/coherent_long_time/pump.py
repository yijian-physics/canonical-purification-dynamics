"""Positive canonical-root coordinates for the uniform open-chain creation pump."""

from dataclasses import dataclass
import numpy as np


def rates(n):
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("positive site count required")
    return 4 * np.sin((0.5 * np.pi / n) * np.arange(n)) ** 2


def basis_rows(n, sites):
    """Rows of the staggered orthonormal path-Laplacian cosine basis."""
    j = np.asarray(sites, dtype=int)
    if j.ndim != 1 or np.any((j < 0) | (j >= n)):
        raise ValueError("invalid physical sites")
    v = np.cos((j[:, None] + 0.5) * (np.pi / n) * np.arange(n))
    v *= np.where(j % 2 == 0, 1.0, -1.0)[:, None] * np.sqrt(2.0 / n)
    v[:, 0] /= np.sqrt(2.0)
    return v


@dataclass(frozen=True)
class PumpRoot:
    """Normalized by each pair's Euclidean length in its exact binary interpretation."""

    empty: np.ndarray
    filled: np.ndarray

    def __post_init__(self):
        a, b = np.asarray(self.empty, dtype=float), np.asarray(self.filled, dtype=float)
        if a.ndim != 1 or not len(a) or b.shape != a.shape:
            raise ValueError("one equally sized pair per mode required")
        if (
            not np.isfinite(a).all()
            or not np.isfinite(b).all()
            or np.any(a < 0)
            or np.any(b < 0)
            or np.any((a == 0) & (b == 0))
        ):
            raise ValueError("finite nonnegative, nonzero root pairs required")
        for name, arr in (("empty", a), ("filled", b)):
            owned = arr.copy()
            owned.flags.writeable = False
            object.__setattr__(self, name, owned)

    @classmethod
    def vacuum(cls, n):
        n = len(rates(n))
        return cls(np.ones(n), np.zeros(n))

    def pairs(self):
        # Scale first so that even general finite input weights can be normalized.
        scale = np.maximum(self.empty, self.filled)
        a, b = self.empty / scale, self.filled / scale
        length = np.hypot(a, b)
        return a / length, b / length

    def advance(self, dt, dark_rate=0.0):
        """Exact root-channel step in real arithmetic; arbitrary commuting dark pump."""
        if not np.isfinite(dt) or dt < 0 or not np.isfinite(dark_rate) or dark_rate < 0:
            raise ValueError("finite nonnegative time and dark rate required")
        if dt == 0:
            return self
        lam = rates(len(self.empty))
        lam[0] = dark_rate
        a, b = self.pairs()
        with np.errstate(over="ignore", under="ignore"):
            h = dt * lam
            return PumpRoot(
                a * np.exp(-0.5 * h), np.hypot(b, a * np.sqrt(-np.expm1(-h)))
            )

    def covariance(self, sites):
        u = basis_rows(len(self.empty), sites)
        _, b = self.pairs()
        rows = u * b
        return rows @ rows.T

    def stationary_distance(self):
        """Signed Frobenius distance to the filled bright modes, empty dark mode."""
        a, b = self.pairs()
        # 1-cos(theta) as a chord avoids subtracting an overlap from unity at late t.
        losses = 0.5 * (a * a + (b - 1.0) ** 2)
        losses[0] = 0.5 * ((a[0] - 1.0) ** 2 + b[0] ** 2)
        with np.errstate(divide="ignore"):
            return float(
                np.sqrt(-2 * np.expm1(np.log1p(-np.minimum(1.0, losses)).sum()))
            )

    def slater_orbitals(self):
        """Oriented doubled pure-state orbitals in interleaved particle/hole order."""
        n = len(self.empty)
        u = basis_rows(n, np.arange(n))
        a, b = self.pairs()
        orbitals = np.empty((2 * n, n))
        orbitals[::2] = (u * b) @ u.T
        orbitals[1::2] = (u * a) @ u.T
        return orbitals
