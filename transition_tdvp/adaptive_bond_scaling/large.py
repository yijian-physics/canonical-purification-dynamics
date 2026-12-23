"""Independent V=0 observer for arbitrary N with up to five interacting dimers.

All special structure stays inside the offline reference. Physical signed scores
include every component of the candidate, including any parity leakage.
"""

import functools

import numpy as np

from ..dynamical_markov.reference import TC, dimer, entropy
from ..dynamical_markov.reference import root as sqrt_density
from ..dynamical_markov.spatial_reference import _copy, chain_distance, chain_overlap
from ..noncommuting_drive.protocol import gate
from ..study_b_prepared_siip.large.geometry import marginal, start

ROOT_RADIUS = 2e-7
LOSS_RADIUS = 1e-9
WIDTHS = (3, 4, 5, 6)


class BlockLimit(ValueError):
    """The required reference block is larger than the audited resource limit."""


def _tt(a, b, cut=3e-14):
    """TT-SVD in the sectors of the current edge's row/column bits."""
    x = a.reshape((2,) * (4 * b)).transpose([i for j in range(2 * b) for i in (j, j + 2 * b)])
    x = x.reshape(4, -1)
    out = [_copy[:1]]
    err = 0.0
    prev = np.arange(4)
    for _ in range(2 * b - 2):
        z = x.reshape(len(prev), 4, -1)
        bases = []
        data = []
        here = []
        for i in range(4):
            u, s, v = np.linalg.svd(z[:, i, :], full_matrices=False)
            # Split a per-cut allowance equally across four orthogonal sectors.
            k = max(1, len(s) - int(np.sum(np.cumsum(s[::-1] ** 2) <= (cut / 2) ** 2)))
            err += float(s[k:] @ s[k:])
            bases.append(u[:, :k])
            data.append(s[:k, None] * v[:k])
            here.extend([i] * k)
        here = np.array(here)
        c = np.zeros((len(prev), 4, len(here)), complex)
        c[np.arange(len(prev))[:, None], prev[:, None] ^ here, np.arange(len(here))] = np.hstack(
            bases
        )
        out.append(c)
        prev = here
        x = np.concatenate(data)
    out.append(x[:, None, :] * _copy[prev])
    out.append(_copy[:, :, :1])
    return out, err**0.5


def _physical(groups):
    """Fuse adjacent boundary sites by XOR of their physical symbols."""
    out = []
    for g in groups:
        if out:
            out.pop()
            out.append(_copy)
            out.extend(g[1:])
        else:
            out.extend(g)
    return out


@functools.lru_cache(maxsize=4)
def _dense(key):
    """Dense density or omitted root in dual coordinates, independent of TT storage."""
    op = key[0]
    if op == "initial_root":
        return sqrt_density(dimer(TC))
    if op == "start":
        return dimer(TC)
    if op == "merge":
        x = np.ones((1, 1))
        for k in key[1]:
            x = np.kron(x, _dense(k))
        return x
    _, old, i, p = key
    a = _dense(old)
    cols = np.arange(len(a))
    shift = len(a).bit_length() - 1 - 2 * (i + 1)
    flip = cols ^ (3 << shift)
    f = a[np.ix_(flip, flip)]
    if op == "bath":
        return (1 - p) * a + p * f
    # Physical YZY = -XX times ZZZ. The Z product telescopes to the
    # edge bits immediately to either side of this dimer.
    phase = 1 - 2 * ((cols >> (shift + 2)) & 1)
    if shift:
        phase *= 1 - 2 * ((cols >> (shift - 1)) & 1)
    left = phase[:, None] * a[flip]
    return 0.5 * (a + phase[:, None] * f * phase[None, :] + 1j * (left - left.conj().T))


@functools.lru_cache(maxsize=100)
def _spectrum(key):
    a = _dense(key)
    b = (len(a).bit_length() - 1) // 2
    s, v = np.linalg.eigh(a)
    y = (v * np.sqrt(s.clip(min=0))) @ v.conj().T
    checks = {
        "hermiticity": float(np.linalg.norm(a - a.conj().T)),
        "trace_error": float(abs(s.sum() - 1)),
        "root_residual": float(np.linalg.norm(y @ y - a)),
        "negative_mass": float(-s[s < 0].sum()),
    }
    rho, checks["density_tail"] = _tt(a, b)
    root, checks["root_tail"] = _tt(y, b, 1e-8)
    if not all(x < (5e-8 if k == "root_tail" else 2e-12) for k, x in checks.items()):
        raise ArithmeticError(checks)
    positive = s[s > 0]
    return (
        -float(positive @ np.log(positive)),
        rho,
        root,
        checks,
        float(np.linalg.norm(y - _dense(_nobath(key)))),
    )


@functools.lru_cache(maxsize=32)
def _nobath(key):
    if key[0] == "start":
        return ("initial_root",)
    if key[0] == "bath":
        return _nobath(key[1])
    if key[0] == "merge":
        return ("merge", tuple(_nobath(k) for k in key[1]))
    if key[0] == "kick":
        return ("kick", _nobath(key[1]), *key[2:])
    return key


def _outside(key, site):
    """Entropy on a physical block after tracing the partition pair."""
    a = _dense(key)
    d = len(a)
    n = d.bit_length()
    words = np.arange(d)
    phys = words ^ (words << 1)
    s = n - 3 - site
    p = (phys >> s) & 5
    ix = ((phys >> (s + 3)) << (s + 1)) | (((phys >> (s + 1)) & 1) << s) | (phys & ((1 << s) - 1))
    red = np.zeros((d // 2, d // 2), complex)
    for val in (0, 1, 4, 5):
        pos = np.flatnonzero(p == val)
        red[np.ix_(ix[pos], ix[pos])] += a[np.ix_(pos, pos)]
    return entropy(red)


def _window(a, j, w):
    l = start(len(a), j, 3, w)
    x = marginal(a, l, w)
    t = x.reshape([2] * (2 * w))
    t = np.trace(t, axis1=j + 2 - l, axis2=j + 2 - l + w)
    t = np.trace(t, axis1=j - l, axis2=j - l + w - 1)
    return entropy(x) - entropy(t.reshape(1 << (w - 2), -1))


def _merge(keys):
    return ("merge", tuple(keys)) if len(keys) > 1 else keys[0]


class Observer:
    """V=0 schedule. Each group is a tuple (first dimer, count, history)."""

    def __init__(self, n):
        if n < 7 or n % 2 != 1:
            raise ValueError(n)
        self.n = n
        self.blocks = [(j, 1, ("start",)) for j in range(n // 2)]
        self.omitted = 0.0

    def _chain(self, which):
        return _physical([_spectrum(k)[which] for _, _, k in self.blocks])

    @property
    def root(self):
        return self._chain(2)

    def score(self, y):
        z = self.root
        gap = chain_overlap(y, y).real + 1 - 2 * chain_overlap(y, z).real
        return (float(gap**0.5) if gap > 1e-9 else float(chain_distance(y, z))), ROOT_RADIUS

    def _position(self, j):
        for i, (offset, size, _) in enumerate(self.blocks):
            if offset <= j < offset + size:
                return i
        raise ValueError(j)

    def bath(self, j, p):
        if j % 2 or not (0 <= p <= 1):
            raise ValueError((j, p))
        i = self._position(j // 2)
        lo, b, key = self.blocks[i]
        new = ("bath", key, j // 2 - lo, p)
        oldh = _spectrum(key)[0]
        old = self._chain(1)
        self.blocks[i] = (lo, b, new)
        gain = _spectrum(new)[0] - oldh
        self.omitted = float(
            np.sqrt(
                -2 * np.expm1(sum(np.log1p(-0.5 * _spectrum(q)[4] ** 2) for _, _, q in self.blocks))
            )
        )
        out = self._measure(old, j, new, gain)
        h2 = -sum(x * np.log(x) for x in (p, 1 - p) if x > 0)
        assert -LOSS_RADIUS <= gain <= h2 + LOSS_RADIUS
        for w in WIDTHS:
            assert -LOSS_RADIUS <= out[f"L{w}"] <= h2 + LOSS_RADIUS
        return out

    def _measure(self, old, j, key, delta):
        rho = self._chain(1)
        out = dict(
            partition_j=j, omitted=self.omitted, omit_radius=2 * ROOT_RADIUS, **_spectrum(key)[3]
        )
        for w in WIDTHS:
            out[f"L{w}"] = float(delta + _window(old, j, w) - _window(rho, j, w))
            out[f"e{w}"] = LOSS_RADIUS
        return out

    def _bc(self, i, site):
        lo, b, _ = self.blocks[i]
        l = i - int(lo > 0 and site == 2 * lo)
        r = i + 1 + int(site + 2 == 2 * (lo + b) and site + 3 < self.n)
        sub = self.blocks[l:r]
        if sum(c for _, c, _ in sub) > 6:
            raise BlockLimit("marginal exceeds six dimers")
        return _outside(_merge([k for _, _, k in sub]), site - 2 * sub[0][0])

    def kick(self, j, u):
        if j % 2 or not 0 <= j <= self.n - 3 or np.linalg.norm(u - gate(0)) > 1e-13:
            raise ValueError("expected the V=0 pulse at an even anchor")
        l = self._position(max(0, j // 2 - 1))
        r = 1 + self._position(min(self.n // 2 - 1, j // 2 + 1))
        sub = self.blocks[l:r]
        lo = sub[0][0]
        b = sum(c for _, c, _ in sub)
        if b > 5:
            raise BlockLimit("coupled region exceeds five dimers")
        key = _merge([k for _, _, k in sub])
        old = self._chain(1)
        oldh = sum(_spectrum(k)[0] for _, _, k in sub)
        self.blocks[l:r] = [(lo, b, key)]
        pair = self.n // 2 - 1
        same = {pair, pair + 2}.isdisjoint(range(j, j + 3))
        before = 0.0 if same else self._bc(l, pair)
        new = ("kick", key, j // 2 - lo, None)
        self.blocks[l] = (lo, b, new)
        after = 0.0 if same else self._bc(l, pair)
        assert abs(_spectrum(new)[0] - oldh) < LOSS_RADIUS
        return self._measure(old, pair, new, before - after)
