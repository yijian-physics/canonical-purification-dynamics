"""Outward a posteriori arithmetic for the stored odd TT. No physical-word enumeration."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement
from math import ceil

import numpy as np

from ..root_only_certified import ring_tt as tt
from ..root_only_certified.rational_ring import sqrt_bounds
from ..swssb import SCRAMBLE
from .ring_channel import event_operator, generator, apply


@dataclass(eq=False)
class RationalTT:
    tensor: tt.Train
    weight: F


def rationalize(train):
    """One dyadic denominator per core; all numbers are exact stored binary64."""
    cores = []
    weight = F(1)
    for a in train.a:
        frac = [float(v).as_integer_ratio() for v in a.flat]
        den = max(d for _, d in frac)
        core = np.array([n * (den // d) for n, d in frac], dtype=object).reshape(
            a.shape
        )
        cores.append(core)
        weight /= den
    return RationalTT(tt.Train(cores, train.q), weight)


@lru_cache(maxsize=4)
def physical_generator(n, alpha):
    rate = F(str(alpha))
    a, b = rate.numerator, rate.denominator
    if 12 * b > 2**50:
        raise ValueError("The exact event constructor needs a shorter decimal rate")
    # Every interior/wrap term uses precisely one weighted local transition.
    g = event_operator(n, 12 * (b - a), a, 12 * b, np.rint(12 * SCRAMBLE))
    return RationalTT(
        tt.Train([k.astype(np.int64).astype(object) for k in g.a], g.q), F(1, 12 * b)
    )


def square(x, scale=1):
    return RationalTT(tt.had(x.tensor, x.tensor), scale * x.weight**2)


def gen_action(g, u):
    cores = []
    for a, b in zip(g.tensor.a, u.tensor.a):
        w = a.reshape(len(a), 2, 2, -1)
        core = np.stack(
            [
                sum(
                    w[:, o, i, None, :, None] * b[None, :, i, None, :] for i in range(2)
                )
                for o in range(2)
            ],
            axis=2,
        )
        cores.append(core.reshape(len(a) * len(b), 2, -1))
    q = [(a[:, None] ^ b).ravel() for a, b in zip(g.tensor.q, u.tensor.q)]
    return RationalTT(tt.Train(cores, q), g.weight * u.weight)


def right_multiply(env, core):
    if core.size < 128 or np.count_nonzero(core) * 4 > core.size:
        return env @ core
    product = np.zeros((len(env), core.shape[1]), dtype=object)
    for j, col in enumerate(core.T):
        support = np.flatnonzero(col)
        if len(support):
            product[:, j] = env[:, support] @ col[support]
    return product


def dot(x, y):
    """Exact two-layer contraction in the matching parity sectors."""
    a = x.tensor
    b = y.tensor
    env = np.ones((1, 1), dtype=object)
    for j, (core, other) in enumerate(zip(a.a, b.a)):
        next_env = np.zeros((core.shape[2], other.shape[2]), dtype=object)
        for p in (0, 1):
            lhs = np.flatnonzero(a.q[j] == p)
            rhs = np.flatnonzero(b.q[j] == p)
            if not len(lhs) or not len(rhs):
                continue
            piece = env[np.ix_(lhs, rhs)]
            for s in (0, 1):
                il = np.flatnonzero(a.q[j + 1] == (p ^ s))
                ir = np.flatnonzero(b.q[j + 1] == (p ^ s))
                if len(il) and len(ir):
                    left = core[:, s, :][np.ix_(lhs, il)]
                    right = other[:, s, :][np.ix_(rhs, ir)]
                    next_env[np.ix_(il, ir)] += right_multiply(
                        right_multiply(piece, right).T, left
                    ).T
        env = next_env
    return x.weight * y.weight * int(env[0, 0])


def minimum(x, block=3):
    """Exact lower bound on every odd entry from fixed-size backward blocks."""
    cores = x.tensor.a
    tails = {1: (np.ones(1, dtype=object), np.ones(1, dtype=object))}
    for start in reversed(range(0, len(cores), block)):
        group = [(np.eye(len(cores[start]), dtype=int).astype(object), 0)]
        for core in cores[start : start + block]:
            group = [
                (v @ core[:, s, :], charge ^ s) for v, charge in group for s in (0, 1)
            ]
        new = {}
        for charge in (0, 1):
            lows = []
            highs = []
            for mat, flip in group:
                if (charge ^ flip) not in tails:
                    continue
                l, u = tails[charge ^ flip]
                pos = np.maximum(mat, 0)
                neg = mat - pos
                lows.append(pos @ l + neg @ u)
                highs.append(pos @ u + neg @ l)
            if lows:
                new[charge] = (np.min(lows, axis=0), np.max(highs, axis=0))
        tails = new
    return int(tails[0][0][0]) * x.weight


def initial_upper(x):
    """The positive uniform amplitude is exactly 1/sqrt(D)."""
    z = rationalize(x)
    D = 1 << (x.n - 1)
    mask = [
        ((a[:, None, None] ^ np.arange(2)[None, :, None]) == b).astype(object)
        for a, b in zip(
            [np.zeros(1, int)] + [np.arange(2)] * (x.n - 1),
            [np.arange(2)] * (x.n - 1) + [np.ones(1, int)],
        )
    ]
    q = [np.zeros(1, int)] + [np.arange(2)] * (x.n - 1) + [np.ones(1, int)]
    ones = RationalTT(tt.Train(mask, q), F(1))
    inner = dot(z, ones)
    half = 1 << ((x.n - 1) // 2)
    lo, hi = (z / half for z in sqrt_bounds(F(half * half, D)))
    overlap = inner * (lo if inner >= 0 else hi)
    return sqrt_bounds(max(F(0), F(1) + dot(z, z) - 2 * overlap))[1]


def local(x, y, delta, alpha, work=8, order=3):
    """Propose dyadic TT Taylor coefficients; independently validate their residual.

    Returns rational unsigned local bound and rational negative norm allowance.
    The physical rate is the decimal alpha; delta is the exact accepted clock difference.
    """
    if order < 1 or work < 1 or delta <= 0 or x.n != y.n:
        raise ValueError("Invalid rational local check parameters")
    h = F(delta)
    scale = 1 << ((x.n - 1) // 2)
    D = 1 << (x.n - 1)
    g = physical_generator(x.n, alpha)
    dx = rationalize(x)
    dy = rationalize(y)
    rho = square(dx, scale)
    target = square(dy, scale)
    # Only the proposal uses floating-point rounding. The verification below
    # treats each stored coefficient as an independent exact dyadic tensor.
    powers = tt.Train(
        [2 * a if j and j % 2 == 0 else a for j, a in enumerate(x.a)], x.q
    )
    u, _ = tt.rounded(tt.had(powers, x), work)
    coeff = [rationalize(u)]
    for k in range(1, order + 1):
        u, _ = tt.rounded(tt.scale(apply(generator(x.n, alpha), u), float(h) / k), work)
        coeff.append(rationalize(u))

    @lru_cache(maxsize=None)
    def inner(v, w):
        return dot(v, w)

    def norm(parts):
        value = F(0)
        for i, j in combinations_with_replacement(range(len(parts)), 2):
            a, v = parts[i]
            b, w = parts[j]
            value += a * b * (1 if i == j else 2) * inner(v, w)
        return sqrt_bounds(value)[1]

    error = norm([(1, rho), (-1, coeff[0])])
    for k in range(1, order + 1):
        error += norm([(h / k, gen_action(g, coeff[k - 1])), (-1, coeff[k])])
    error += h / (order + 1) * norm([(1, gen_action(g, coeff[-1]))])
    endpoint = norm([(1, target)] + [(-1, v) for v in coeff])
    sqrtD = sqrt_bounds(F(D))[1]
    unsigned = sqrt_bounds((endpoint + error) * sqrtD / scale)[1]
    # ||C||_2 <= alpha+(1-alpha)*sqrt(2) <= 1+(1-alpha)/2.
    rate = F(str(alpha))
    growth = (1 - rate) * x.n * h / 2
    pieces = max(1, ceil(2 * growth))
    amplification = (1 - growth / pieces) ** (-pieces)
    decay = x.n * h / 2
    pieces = max(1, ceil(2 * decay))
    survival = (1 - decay / pieces) ** pieces
    left = max(F(0), minimum(dx))
    right = minimum(dy)
    denom = scale * (max(F(0), right) + survival * left)
    if denom:
        unsigned = min(unsigned, (endpoint + amplification * error) / denom)
    return unsigned, max(F(0), -right) * sqrtD
