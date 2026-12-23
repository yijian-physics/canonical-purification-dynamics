"""Independent, undriven observer. Candidate routines never see these coordinates."""

from functools import lru_cache

import numpy as np

from ..rank_controlled_siip.reference import basis
from ..study_b_prepared_siip.large import core, geometry

_idx = np.arange(4)[:, None]
_xor = _idx ^ _idx.T


def _attach(z, a):
    """Append a physical site. Its symbol is the XOR of adjacent edge symbols."""
    return (z.reshape(-1, len(a)) @ a.reshape(len(a), -1)).reshape(len(z), 4, 4, a.shape[2])[
        :, _idx, _xor, :
    ]


def _half(y):
    """Transform closed edge pairs, keeping the last edge and MPO bond open."""
    z = np.eye(4)[0].reshape(1, 4, 1)
    for a, b in zip(y[::2], y[1::2]):
        even = _attach(z, a).sum(axis=1)
        odd = _attach(even, b)
        z = np.einsum("jxyr,xyk->jkyr", odd, basis._inverse.reshape(4, 4, 10)).reshape(
            -1, 4, b.shape[2]
        )
    return z


def project(y):
    """Adjoint physical embedding. The Bell pair operators are exchange invariant."""
    m = len(y) // 2
    h = m // 2
    a = _attach(_half(y[: 2 * h]), y[2 * h]).sum(axis=1)
    b = _half([x.transpose(2, 1, 0) for x in y[: 2 * h : -1]])
    z = a.reshape(len(a), -1) @ b.reshape(len(b), -1).T
    return z.reshape((10,) * m).transpose(*range(h), *reversed(range(h, m)))


def norm2(y):
    e = np.ones((1, 1))
    for a in y:
        left = (e @ a.reshape(len(a), -1)).reshape(-1, a.shape[-1])
        e = a.reshape(left.shape).conj().T @ left
    return float(e[0, 0].real)


@lru_cache(maxsize=2)
def _prepare(m, v, t):
    x, info = core.taylor(m, v, t)
    cores, cut = core.compact(x, 1e-12)
    return x, info["density_rad"], cores, cut, core.blocks(x)


class Observer:
    """Grade physical MPOs. Only export() constructs a physical principal root."""

    def __init__(self, n, v, t):
        if n not in (7, 9, 11, 13):
            raise ValueError("undriven compact observer supports odd N=7 through 13")
        self.n = n
        self.m = n // 2
        self.x, self.err, self.cores, self.cut, initial = _prepare(self.m, v, t)
        self.projected = set()
        self._record(initial)

    def _record(self, data):
        self.root, self.entropy, self.negative = data
        self.radius = float(np.sqrt(2**self.m * self.err + self.negative))

    def step(self, j, q):
        if j % 2 or j < 0 or j + 2 >= self.n or not (0 <= q <= 0.5):
            raise ValueError("unsupported undriven map")
        k = j // 2
        if k in self.projected or q == 0:
            return dict(change=0.0, **{f"{f}{w}": 0.0 for w in range(3, 7) for f in ("L", "e")})
        a = basis.embed(self.cores)
        factor = 1 - q + q * basis.F
        next_x = self.x * factor.reshape((1,) * k + (10,) + (1,) * (self.m - k - 1))
        out = {"change": float(np.linalg.norm(next_x - self.x))}
        old = self.entropy
        self._record(core.blocks(next_x))
        trace_err = (self.err + self.cut) * 2**self.m + 2e-10
        whole = 2 * geometry.change(self.err * 2**self.m + 4e-10, self.n)
        for w in range(3, 7):
            left = geometry.start(self.n, j, 3, w)
            gain, unc = geometry.local_gain(
                geometry.marginal(a, left, w), j - left, 3, q, trace_err
            )
            loss = self.entropy - old - gain
            assert loss >= -whole - unc
            out[f"L{w}"] = float(loss)
            out[f"e{w}"] = float(whole + unc)
        self.x = next_x
        # Update one density core. Every map contracts the initial TT residual.
        self.cores = list(self.cores)
        self.cores[k] = self.cores[k] * factor[None, :, None]
        if q == 0.5:
            self.projected.add(k)
        return out

    def score(self, y):
        if len(y) != self.n:
            raise ValueError("wrong physical length")
        z = project(y)
        # Add the norm outside the observer basis, including any leaked sectors.
        outside = norm2(y) - np.vdot(z, z).real
        assert outside >= -1e-9
        return float(np.sqrt(np.linalg.norm(z - self.root) ** 2 + max(0.0, outside))), self.radius

    def export(self, tol=2e-5):
        y, self.export_info = core.export(self.root, tol)
        return y
