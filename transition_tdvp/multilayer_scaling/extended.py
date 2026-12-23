"""Offline undriven observers and common physical inputs only."""

import numpy as np

from ..dynamical_markov import reference as ref
from ..dynamical_markov.spatial_reference import _copy, chain_distance, prefix_root
from ..study_b_prepared_siip.large import core
from ..rank_controlled_siip.reference import basis
from ..study_b_prepared_siip.large.geometry import local_gain, marginal, start


def _pair(a):
    return _copy * a.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 1, 4)


def _losses(rho, j, q, gain, change, trace_error=2e-11):
    out = dict(change=float(change))
    n = len(rho)
    for w in (3, 4, 5, 6):
        l = start(n, j, 3, w)
        g, e = local_gain(marginal(rho, l, w), j - l, 3, q, trace_error)
        out[f"L{w}"] = float(gain - g)
        out[f"e{w}"] = float(e + 1e-9)
        assert out[f"L{w}"] >= -out[f"e{w}"]
    return out


class Observer:
    """Product of exact edge pairs. Only physical outputs are exposed to solvers."""

    def __init__(self, n, v, t):
        ref._check(n, t)
        if n < 7 or v != 0:
            raise ValueError("expected odd N >= 7, V=0")
        self.n, self.t = n, t
        a = ref.dimer(t)
        self.cells = [a] * (n // 2)
        self.rho = [_copy] * n
        self.rho[0], self.rho[-1] = _copy[:1], _copy[:, :, :1]
        self.rho[1::2] = [_pair(a)] * (n // 2)
        self.y = prefix_root(n, t)

    def export(self, tol=2e-5):
        """Initial physical root. At V=0 no truncation is needed."""
        return [a.copy() for a in prefix_root(self.n, self.t)]

    def score(self, y):
        return float(chain_distance(y, self.y)), 0.0

    def step(self, j, q):
        if j % 2 or not 0 <= j <= self.n - 3 or not 0 <= q <= 1:
            raise ValueError("expected an even bath index and a probability")
        k = j // 2
        a = self.cells[k]
        b = (1 - q) * a + q * (ref.F @ a @ ref.F)
        if np.array_equal(a, b):
            return dict(change=0.0, **{f"{x}{w}": 0.0 for x in "Le" for w in (3, 4, 5, 6)})
        change = np.linalg.norm(b - a)
        for i, cell in enumerate(self.cells):
            if i != k:
                change *= np.linalg.norm(cell)
        out = _losses(self.rho, j, q, ref.entropy(b) - ref.entropy(a), change)
        self.cells[k] = b
        self.rho[j + 1] = _pair(b)
        self.y[j + 1] = _pair(ref.root(b))
        return out


def _prepare_block(m, left, right, v, t):
    """Exact intrablock generator plus open-cut fields. Taylor tail in Frobenius norm."""
    z = basis._Z
    dz = -1j * v * (z[basis.KEEP // 4] - z[basis.KEEP % 4])
    boundary = np.zeros((10,) * m, dtype=complex)
    if left:
        boundary += dz.reshape((10,) + (1,) * (m - 1))
    if right:
        boundary += dz
    action = basis._step(m, v)
    x = np.array(1.0, complex)
    for _ in range(m):
        x = np.multiply.outer(x, basis._VAC)
    a = t * (m * np.linalg.norm(basis._local(), 2) + (m - 1 + left + right) * 2 * abs(v))
    y = x.copy()
    term, rem = x, 1.0
    for k in range(1, 80):
        term = (t / k) * (action(term) + boundary * term)
        y += term
        rem *= a / k
        tail = rem * a / (k + 1)
        if tail < 1e-22:
            break
    assert tail < 1e-22 and abs(basis.trace(y) - 1) < 1e-11
    return y, tail


def _parts(a):
    # Measure each discarded Frobenius tail against the complete block tensor.
    return core.compact(a, 1e-12)


def _root(a, tail):
    x, entropy, negative = core.blocks(a)
    y, cut = core.compact(x, 1e-8)
    return y, entropy, cut + np.sqrt(negative + (2**a.ndim) * tail)


def _join(parts):
    return [c for block in parts for c in block]


class EarlyObserver:
    """Undriven short-time V=.5 observer. See EXTENDED.md for its nonzero radii."""

    def __init__(self, n, v, t, block=4):
        ref._check(n, t)
        if n < 7 or v != 0.5 or t != 0.01 or not 1 <= block <= 4:
            raise ValueError("expected N>=7, V=.5, t=.01, block size 1..4")
        self.n = n
        m = n // 2
        count = (m + block - 1) // block
        sizes = [m // count + (i < m % count) for i in range(count)]
        self.coords = [(i, j) for i, k in enumerate(sizes) for j in range(k)]
        self.blocks, self.tails, self.densities = [], [], []
        self.roots, self.entropies, self.errors = [], [], []
        self.trace_error = 0.0
        for i, k in enumerate(sizes):
            a, tail = _prepare_block(k, i > 0, i + 1 < count, v, t)
            rho, cut = _parts(a)
            self.trace_error += 2**k * (tail + cut)
            self.blocks.append(a)
            self.tails.append(tail)
            self.densities.append(rho)
            y, h, rad = _root(a, tail)
            self.roots.append(y)
            self.entropies.append(h)
            self.errors.append(rad)
        self.initial = _join(self.roots)
        self.initial_error = float(np.expm1(sum(self.errors)))
        self.projected = set()
        cuts = count - 1
        self.delta = float(
            (np.sqrt(cuts // 2) + np.sqrt(cuts - cuts // 2))
            * 4
            * v
            * (2 / 5)
            * t**2.5
            * np.sqrt(4 * t + 8 * ref.GAMMA)
        )
        assert self.trace_error < 1e-8

    def export(self, tol=2e-5):
        y, info = core.to_physical(self.initial, tol=tol)
        self.export_info = dict(
            info,
            cuts=len(self.blocks) - 1,
            vector_bound=self.delta,
            block_root_error=self.initial_error,
        )
        return [a.astype(complex, copy=False) for a in y]

    def score(self, y):
        target = basis.embed(_join(self.roots))
        radius = np.sqrt(2) * self.delta + np.expm1(sum(self.errors))
        return float(chain_distance(y, target)), float(radius)

    def step(self, j, q):
        if j % 2 or not 0 <= j <= self.n - 3 or not 0 <= q <= 1:
            raise ValueError("expected an even bath index and a probability")
        if j in self.projected or not q:
            return dict(change=0.0, **{f"{x}{w}": 0.0 for x in "Le" for w in (3, 4, 5, 6)})
        i, k = self.coords[j // 2]
        a = self.blocks[i]
        factor = 1 - q + q * basis.F
        b = a * factor.reshape((1,) * k + (10,) + (1,) * (a.ndim - k - 1))
        y, h, rad = _root(b, self.tails[i])
        change = np.linalg.norm(a - b)
        for bidx, block in enumerate(self.blocks):
            if bidx != i:
                change *= np.linalg.norm(block)
        rho = basis.embed(_join(self.densities))
        out = _losses(rho, j, q, h - self.entropies[i], change, 2 * self.trace_error + 2e-10)
        for w in (3, 4, 5, 6):
            out[f"e{w}"] += float(8 * np.sqrt(q * (1 - q)) * self.delta + 1e-8)
        self.blocks[i], self.roots[i], self.entropies[i], self.errors[i] = b, y, h, rad
        self.densities[i][k] = self.densities[i][k] * factor[None, :, None]
        if q == 0.5:
            self.projected.add(j)
        return out
