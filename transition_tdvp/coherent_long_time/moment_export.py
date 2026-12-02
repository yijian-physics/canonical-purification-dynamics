"""Outward certificate for the emitted binary64 MPO in the physical X basis."""

from fractions import Fraction as F
from itertools import product
from math import isqrt
from pathlib import Path
import numpy as np
from .replica import decay_brackets, spectral_moments, sqrt_up, outward_decimal


def compounded(eta, count):
    x = count * eta
    if x >= 1:
        raise ArithmeticError("relative tensor enclosure exceeds its precision budget")
    return x / (1 - x)


def _table(j, q):
    if j == 0:
        a = np.array([F(1), F(0), F(0), F(1)], dtype=object).reshape(1, 4, 1)
        return a, 0, [F(1)]
    words = np.array(list(product((0, 1), repeat=j + 1)))
    ds = words[:, :-1] - words[:, 1:]
    ids, index = np.unique(ds, axis=0, return_inverse=True)
    deg = ((ids[:, None, :] + ids[None, :, :]) ** 2).sum(axis=-1)
    powers = np.array([q**k for k in range(4 * j + 1)], dtype=object)
    a = np.full((len(ids), 4, len(ids)), F(0), dtype=object)
    for bits, v in zip(words, index):
        a[:, 2 * bits[0] + bits[-1], v] += powers[deg[:, v]]
    return (
        a,
        int(np.flatnonzero((ids == 0).all(axis=1))[0]),
        powers[(ids**2).sum(axis=1)],
    )


def _round(a, factor):
    cache = {}
    err = F(0)
    out = np.empty(a.shape)
    for i, v in enumerate(a.flat):
        if v not in cache:
            expected = v * factor
            z = float(expected)
            if expected:
                err = max(err, abs(F(z) / expected - 1))
            cache[v] = z
        out.flat[i] = cache[v]
    return out, err


def _stack(cores, last=False, first=False):
    if first and last:
        return sum(cores)
    if first:
        return np.concatenate(cores, axis=2)
    if last:
        return np.concatenate(cores, axis=0)
    dim = sum(a.shape[0] for a in cores)
    out = np.zeros((dim, 4, dim))
    offset = 0
    for a in cores:
        d = a.shape[0]
        out[offset : offset + d, :, offset : offset + d] = a
        offset += d
    return out


def export(r, bits=144):
    """Return actual shared cores, their signed error bound and rounding allowance.

    The product of the returned finite binary cores is the audited operator,
    without a subsequent renormalization. All error calculations use rational
    numbers with integer square-root brackets.
    """
    n = r.chart.n
    if r.chart.time == 0:
        return r.cores("x"), F(0), F(0)
    raw, cm = spectral_moments(r.chart, max(1, 2 * r.degree), bits)
    lo, hi = decay_brackets(r.chart.time, bits)
    q = F(lo + hi, 2 * (1 << bits))
    qrel = F(hi - lo, lo) if lo else None
    from .moment_root import center, mul
    from .replica import expectation

    normlo, normhi = expectation(mul(center(r.coeff), center(r.coeff)), cm)
    normlo = max(F(1), normlo)
    su = sqrt_up(normhi)
    scale = 1 << 128
    sl = F(isqrt(normlo.numerator * scale * scale // normlo.denominator), scale)
    b = F(float(np.sqrt(0.5)))
    rt2 = sqrt_up(F(2))
    b_err = max(abs(b * rt2 - 1), abs(b * (rt2 - F(1, scale)) - 1))
    b_drift = compounded(b_err, n)
    rounding = b_drift + (su - sl) / su
    layers = [[], [], []]
    for j, c in enumerate(r.coeff):
        if not c:
            continue
        a, z, e = _table(j, q)
        edge = a @ np.asarray(e, dtype=object).reshape(-1, 1)
        first = a[z : z + 1] if n > 1 else edge[z : z + 1]
        aa, df = _round(first, b * c / su)
        layers[0].append(aa)
        if n > 1:
            aa, dl = _round(edge, b)
            layers[-1].append(aa)
        else:
            dl = F(0)
        if n > 2:
            aa, dm = _round(a, b)
            layers[1].append(aa)
        else:
            dm = F(0)
        eta = compounded(max(dm, df, dl), n)
        if j and qrel is None:
            raise ArithmeticError("increase precision to resolve the channel clock")
        clock = compounded(qrel or F(0), j * (4 * (n - 1) + 2))
        # Each contraction within a single power layer has constant sign.
        # The Frobenius cost of its relative perturbation follows from tr B^2j.
        rounding += (
            (1 + b_drift)
            * abs(c)
            / su
            * sqrt_up(raw[2 * j][1])
            * (eta + clock + eta * clock)
        )
    left = _stack(layers[0], first=True, last=n == 1)
    if n == 1:
        losses = [
            F(left.flat[i]) - sum(F(a.flat[i]) for a in layers[0])
            for i in range(left.size)
        ]
        rounding += sqrt_up(sum(z * z for z in losses))
        cores = [left]
    else:
        bulk = [_stack(layers[1])] * (n - 2) if n > 2 else []
        cores = [left] + bulk + [_stack(layers[-1], last=True)]
    return cores, r.bound + rounding, rounding


def save(path, r, bits=144):
    cores, upper, rounding = export(r, bits)
    arrays = dict(
        n=r.chart.n,
        time=str(r.chart.time),
        basis="X",
        left=cores[0],
        signed_upper=outward_decimal(upper),
        rounding_upper=outward_decimal(rounding, 18),
        degree=r.degree,
        coefficients=[str(c) for c in r.coeff],
    )
    if len(cores) > 1:
        arrays["right"] = cores[-1]
    if len(cores) > 2:
        arrays["bulk"] = cores[1]
    with Path(path).open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    return cores, upper, rounding


def load(path):
    with np.load(path, allow_pickle=False) as z:
        n = int(z["n"])
        return (
            [z["left"]]
            + ([z["bulk"]] * (n - 2) if n > 2 else [])
            + ([z["right"]] if n > 1 else [])
        )
