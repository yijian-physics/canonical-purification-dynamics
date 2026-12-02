"""Outward enclosures for S120 spectral moments using a spatial transfer matrix.

The exponentially sized index is the *replica order*, independent of chain
length. Inputs are integrated local clocks for the homogeneous commuting model.
No many-body configuration vector, density matrix or independent trajectory.
"""

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from math import comb, isqrt
import numpy as np


@dataclass(frozen=True)
class SpinClocks:
    n: int
    time: Fraction = Fraction(0)

    def __post_init__(self):
        if (
            not isinstance(self.n, (int, np.integer))
            or self.n < 1
            or Fraction(str(self.time)) < 0
        ):
            raise ValueError("positive length and nonnegative clocks required")
        object.__setattr__(self, "n", int(self.n))
        object.__setattr__(self, "time", Fraction(str(self.time)))

    def advance(self, dt):
        h = Fraction(str(dt))
        if h < 0:
            raise ValueError("cannot run a negative dephasing channel")
        return SpinClocks(self.n, self.time + h)


def decay_brackets(t, bits):
    """Fixed-point outward bounds for exp(-2*t) with t an exact rational."""
    t = Fraction(t)
    scale = 1 << bits
    if t == 0:
        return scale, scale
    with localcontext() as ctx:
        ctx.prec = bits // 3 + 30
        v = Decimal(-2 * t.numerator) / Decimal(t.denominator)
        lo = Fraction(v.next_minus().exp().next_minus())
        hi = Fraction(v.next_plus().exp().next_plus())
    return max(0, (lo * scale).__floor__()), min(scale, (hi * scale).__ceil__())


@lru_cache(maxsize=12)
def orbit_counts(order):
    """Collapse rotations, reflection and simultaneous bit inversion of replicas."""
    if not 2 <= order <= 12:
        raise ValueError("supported replica orders are 2 through 12")
    count = 1 << order
    words = np.arange(count)
    bits = ((words[:, None] >> np.arange(order)) & 1).astype(np.int16)
    diff = bits - np.roll(bits, 1, axis=1)
    reps = words.copy()
    for b in (bits, bits[:, ::-1]):
        for shift in range(order):
            v = np.roll(b, shift, axis=1) @ (1 << np.arange(order))
            reps = np.minimum(reps, np.minimum(v, count - 1 - v))
    keep, labels, pop = np.unique(reps, return_inverse=True, return_counts=True)
    boundary = (diff[keep] ** 2).sum(axis=1)
    table = []
    for row in keep:
        e = ((diff + diff[row]) ** 2).sum(axis=1)
        flat = labels * (4 * order + 1) + e
        table.append(
            np.bincount(flat, minlength=len(keep) * (4 * order + 1)).reshape(
                len(keep), -1
            )
        )
    return pop, boundary, np.array(table)


def moment(n, order, q, bits, upper):
    """Evaluate d^-1 Tr B^order, B=d times the physical channel output."""
    scale = 1 << bits
    pad = scale - 1 if upper else 0
    pop, bd, table = orbit_counts(order)
    powers = [scale]
    for _ in range(4 * order):
        powers.append((powers[-1] * q + pad) // scale)
    weights = np.array(powers, dtype=object)
    # T has one factor 1/2 per site and no stochastic normalization assumption.
    a = ((table @ weights) + (1 if upper else 0)) // 2
    v = weights[bd]
    end = pop * v
    exponent = n - 1
    while exponent:
        if exponent & 1:
            v = (a @ v + pad) // scale
        exponent //= 2
        if exponent:
            a = (a @ a + pad) // scale
    return Fraction(int(end @ v), 2 * scale * scale)


def spectral_moments(chart, order=8, bits=144):
    """Intervals for tr(B^j)/d and tr((B-I)^j)/d on the stored chart."""
    if not 1 <= order <= 12 or bits < 40:
        raise ValueError("invalid replication or precision budget")
    lo, hi = decay_brackets(chart.time, bits)
    raw = [(Fraction(1), Fraction(1))] * 2
    for j in range(2, order + 1):
        raw.append(
            (moment(chart.n, j, lo, bits, False), moment(chart.n, j, hi, bits, True))
        )
    centered = []
    for k in range(order + 1):
        coeff = [comb(k, j) * (-1) ** (k - j) for j in range(k + 1)]
        a, b = expectation(coeff, raw)
        centered.append(
            (max(0, a), b)
        )  # nonnegative entries of B-I including a zero diagonal
    return raw, centered


def expectation(coefficients, moments):
    lo = hi = Fraction(0)
    for c, (a, b) in zip(coefficients, moments):
        lo += c * (a if c >= 0 else b)
        hi += c * (b if c >= 0 else a)
    if len(coefficients) > len(moments):
        raise ValueError("insufficient replica order")
    return lo, hi


def sqrt_up(q, bits=128):
    scale = 1 << bits
    z = isqrt(q.numerator * scale**2 // q.denominator)
    return Fraction(z + int(z * z * q.denominator < q.numerator * scale**2), scale)


def outward_decimal(x, places=12):
    scale = 10**places
    k = (x * scale).__ceil__()
    return f"{k // scale}.{k % scale:0{places}d}"
