"""Directed scalar enclosures for the implicit and late-time physical pump roots."""

from decimal import Decimal as D, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from functools import lru_cache
from math import isfinite
import numpy as np


def _point(x):
    return D(x), D(x)


def _add(a, b):
    return (a[0] + b[0]).next_minus(), (a[1] + b[1]).next_plus()


def _sub(a, b):
    return (a[0] - b[1]).next_minus(), (a[1] - b[0]).next_plus()


def _positive(a):
    return max(D(0), a[0]), max(D(0), a[1])


def _mul(a, b):
    """Both inputs nonnegative."""
    return _positive(
        ((max(D(0), a[0]) * max(D(0), b[0])).next_minus(), (a[1] * b[1]).next_plus())
    )


def _divide(a, b):
    if b[0] <= 0:
        raise ArithmeticError("uncertain denominator")
    return _positive(((a[0] / b[1]).next_minus(), (a[1] / b[0]).next_plus()))


def _sqrt(a):
    return _positive((a[0].sqrt().next_minus(), a[1].sqrt().next_plus()))


def _dyad(x):
    return _point(D.from_float(float(x)))


def _normalized(a, b):
    a, b = _dyad(a), _dyad(b)
    den = _sqrt(_positive(_add(_mul(a, a), _mul(b, b))))
    return _divide(a, den), _divide(b, den)


def _maxdiff(a, b):
    return max(abs(a[0] - b[1]).next_plus(), abs(a[1] - b[0]).next_plus())


def _atan_inv(q):
    """Two successive alternating partial sums bracket atan(1/q)."""
    q = Fraction(1, q)
    total = term = q
    for k in range(1, 100):
        term *= -q * q
        nxt = total + term / (2 * k + 1)
        if abs(term) < Fraction(1, 10**68):
            return min(total, nxt), max(total, nxt)
        total = nxt
    raise ArithmeticError("pi construction did not converge")


@lru_cache(maxsize=1)
def _pi():
    l5, h5 = _atan_inv(5)
    l239, h239 = _atan_inv(239)
    lo, hi = 16 * l5 - 4 * h239, 16 * h5 - 4 * l239
    return (D(lo.numerator) / D(lo.denominator)).next_minus(), (
        D(hi.numerator) / D(hi.denominator)
    ).next_plus()


@lru_cache(maxsize=16384)
def _sine_quarter(num, den):
    """sin(pi*num/den), 0 <= num/den <= 1/2."""
    if not 0 <= 2 * num <= den:
        raise ValueError("angle outside first quadrant")
    if num == 0:
        return _point(0)
    if 2 * num == den:
        return _point(1)
    x = _divide(_mul(_pi(), _point(num)), _point(den))
    x2 = _mul(x, x)
    term = total = x
    for k in range(1, 30):
        term = _divide(_mul(term, x2), _point((2 * k) * (2 * k + 1)))
        total = _sub(total, term) if k % 2 else _add(total, term)
    remainder = _divide(_mul(term, x2), _point(60 * 61))
    return _positive((total[0], (total[1] + remainder[1]).next_plus()))


@lru_cache(maxsize=8192)
def _rate(n, k):
    s = _sine_quarter(k, 2 * n)
    return _mul(_point(4), _mul(s, s))


def _mode(n, k, i):
    # Exact reduction of (2i+1)k*pi/(2N) before floating point occurs.
    j = ((2 * i + 1) * k) % (4 * n)
    if j > 2 * n:
        j = 4 * n - j
    sign = (j > n) ^ bool(i % 2)
    co = _sine_quarter(abs(n - j), 2 * n)
    mag = _mul(co, _sqrt(_divide(_point(1 if k == 0 else 2), _point(n))))
    return (-mag[1], -mag[0]) if sign else mag


def _scaled_context(ctx):
    ctx.prec = 50
    ctx.rounding = ROUND_HALF_EVEN
    # Intended audit grids remain well inside the representable exponent range.
    ctx.Emin, ctx.Emax = -999_999_999, 999_999_999


def _exp_negative(x):
    return _positive(((-x[1]).exp().next_minus(), (-x[0]).exp().next_plus()))


def step_upper(old, new, dt, dark_rate=0.0):
    """Outward global signed error of one given pair of stored modal endpoints."""
    if (
        len(old.empty) != len(new.empty)
        or not isfinite(dt)
        or dt < 0
        or not isfinite(dark_rate)
        or dark_rate < 0
    ):
        raise ValueError("incompatible modal step")
    with localcontext() as ctx:
        _scaled_context(ctx)
        total = D(0)
        for k, (ea, ob, an, bn) in enumerate(
            zip(old.empty, old.filled, new.empty, new.filled)
        ):
            a, b = _normalized(ea, ob)
            c, d = _normalized(an, bn)
            lam = _rate(len(old.empty), k) if k else _dyad(dark_rate)
            h = _mul(_dyad(dt), lam)
            stay = _exp_negative(_divide(h, _point(2)))
            moved = _positive(_sub(_point(1), _mul(stay, stay)))
            y = _mul(stay, a)
            z = _sqrt(_positive(_add(_mul(b, b), _mul(_mul(a, a), moved))))
            uy, uz = _maxdiff(y, c), _maxdiff(z, d)
            total = (
                (total + (uy * uy).next_plus() + (uz * uz).next_plus())
                .next_plus()
                .next_plus()
            )
        return total.sqrt().next_plus()


def add_upper(a, b):
    with localcontext() as ctx:
        _scaled_context(ctx)
        return (a + b).next_plus()


def hole_upper(root, target, stored, state):
    """Certificate for the untruncated binary64 physical MPO built by hole_mpo.

    Assumes IEEE nearest binary64 products, including the sparse single-term
    einsums in its construction. The represented MPO contracts its stored
    tensors mathematically; evaluating other observables can add rounding.
    """
    from .pump_holes import _mode_vector, core_digest, hole_plan

    if core_digest(state) != stored["core_sha256"]:
        raise ValueError(
            "the current binary physical cores differ from the construction receipt"
        )
    n = len(root.empty)
    keep, _ = hole_plan(root, target)
    if len(keep) != stored["active_modes"] or [int(k) for k in keep] != stored["kept"]:
        raise ValueError("orbital plan mismatch")
    stored_a, stored_b = root.pairs()
    with localcontext() as ctx:
        _scaled_context(ctx)
        active = set(keep)
        mask2 = D(0)
        for k in range(n):
            if k in active:
                continue
            a, b = _normalized(root.empty[k], root.filled[k])
            delta = _maxdiff(b, _point(1))
            mask2 = (
                (mask2 + (a[1] * a[1]).next_plus() + (delta * delta).next_plus())
                .next_plus()
                .next_plus()
            )
        perturbation, envelope, minimum = D(0), D(1), D(1)
        for j, k in enumerate(keep):
            ua = _mode_vector(n, k)
            sq = D(0)
            for i, u in enumerate(ua):
                e = _maxdiff(_mode(n, k, i), _dyad(u))
                sq = (sq + (e * e).next_plus()).next_plus()
            eu = sq.sqrt().next_plus()
            norm2 = ((1 + eu).next_plus() ** 2).next_plus()
            ah, bh = _dyad(stored_a[k]), _dyad(stored_b[k])
            a, b = _normalized(root.empty[k], root.filled[k])
            growth = _add(bh, _mul(ah, _point(norm2)))
            change = _add(
                _point(_maxdiff(bh, b)), _mul(_point(_maxdiff(ah, a)), _point(norm2))
            )
            change = _add(
                change, _mul(a, _mul(_point(eu), _add(_point(2), _point(eu))))
            )
            perturbation = _add(_mul(growth, _point(perturbation)), change)[1]
            row_growth = _add(bh, _mul(ah, _mul(_point(j + 1), _point(norm2))))
            envelope = (envelope * row_growth[1]).next_plus()
            nonzero = np.abs(ua[ua != 0]).tolist() + [
                z for z in (stored_a[k], stored_b[k]) if z != 0
            ]
            minimum = min(minimum, D.from_float(min(nonzero)))
        # Each path entry has <= 2 orbital weights and 1 root weight per mode/site.
        # Check tiny entry products never approach the normal/subnormal boundary.
        if keep and (minimum ** (3 * len(keep))).next_minus() < D(2) ** -1010:
            raise ArithmeticError("normal-product range unresolved")
        unit = _divide(_point(1), _point(2**53))
        ku = _mul(_point(3 * n * len(keep)), unit)
        gamma = _divide(ku, _sub(_point(1), ku))
        rounding = _mul(gamma, _point(envelope))[1]
        truncation = mask2.sqrt().next_plus()
        complete = _add(
            _add(_point(perturbation), _point(rounding)), _point(truncation)
        )[1]
        return dict(
            modal_mask=str(truncation),
            orbital_and_weight_roundoff=str(perturbation),
            materialized_core_roundoff=str(rounding),
            export_upper=str(complete),
        )
