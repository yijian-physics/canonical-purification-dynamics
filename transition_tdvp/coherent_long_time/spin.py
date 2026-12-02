"""Positive spectral approximation for a single finite S120 channel from vacuum.

Temporary B = 2**n Phi_t(X_vac**2) is represented in the physical X basis.
A tensor tuple represents a dimensionless operator divided by sqrt(2**n).
Multiplication therefore includes a sitewise sqrt(2). No global dense array
or independent evolved density is used.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb, exp, isfinite, log, pi, sqrt
from time import perf_counter
import numpy as np
from ..root_only_certified.trace_bounds import added, fro, rounded

ROOT2 = sqrt(2.0)
ID = np.eye(2).reshape(1, 4, 1) / ROOT2
HAD = np.array([[1.0, 1.0], [1.0, -1.0]]) / ROOT2


def channel(n, t, offdiagonal=False):
    """Three-state automaton contracting the local commuting dephasing maps."""
    if n < 1 or not isfinite(t) or t < 0:
        raise ValueError("positive N and nonnegative finite time required")
    increments = np.array([0, 1, -1, 0])
    charge = np.array([0, 1, -1, 0]) if offdiagonal else np.array([0, 1, -1])
    states = np.array([0, 1, 2, 0])
    tensors = []
    for site in range(n):
        dl = 1 if site == 0 else len(charge)
        dr = 1 if site == n - 1 else len(charge)
        a = np.zeros((dl, 4, dr))
        for j in range(dl):
            # Each jump eigenvalue difference is twice the integer sum.
            cost = (charge[j] + increments) ** 2
            if site == n - 1:
                cost = cost + increments**2
            active = offdiagonal and j != 0
            dst = np.where(increments == 0, 3, states) if active else states
            vals = np.exp(-2 * t * cost) / ROOT2
            if offdiagonal and dr == 1 and j == 0:
                vals = np.where(increments == 0, 0.0, vals)
            a[j, np.arange(4), 0 if dr == 1 else dst] = vals
        tensors.append(a)
    return tuple(tensors)


def adjoint(a):
    return tuple(
        z.reshape(z.shape[0], 2, 2, z.shape[-1])
        .transpose(0, 2, 1, 3)
        .conj()
        .reshape(z.shape)
        for z in a
    )


def physical_basis(a):
    rotation = np.kron(HAD, HAD)
    return tuple(np.einsum("st,ltr->lsr", rotation, x) for x in a)


def product(a, b):
    """Exact local multiplication in normalized trace coordinates."""
    out = []
    for x, y in zip(a, b):
        z = np.einsum(
            "aikb,ckjd->acijbd",
            x.reshape(x.shape[0], 2, 2, -1),
            y.reshape(y.shape[0], 2, 2, -1),
            optimize=True,
        )
        out.append(
            (ROOT2 * z).reshape(x.shape[0] * y.shape[0], 4, x.shape[-1] * y.shape[-1])
        )
    return tuple(out)


def scale(a, factor):
    return (factor * a[0], *a[1:])


def _radius(n, t):
    q = exp(-4 * t)
    # Avoid cancellation when most row weight is on the diagonal.
    term = 1.0
    total = 0.0
    for k in range(1, (n + 1) // 2 + 1):
        term *= q * ((n + 3 - 2 * k) * (n + 2 - 2 * k)) / ((2 * k) * (2 * k - 1))
        total += term
        if term == 0.0 or not isfinite(total):
            break
    return total


@lru_cache(maxsize=256)
def block_maximum(m, t, left, right):
    """Fixed-size open block with physical endpoints only if actually present."""
    words = np.arange(1 << m)
    bits = (words[:, None] >> np.arange(m - 1, -1, -1)) & 1
    step = bits[:, None, :] - bits[None, :, :]
    energy = np.sum((step[:, :, :-1] + step[:, :, 1:]) ** 2, axis=-1)
    if left:
        energy += step[:, :, 0] ** 2
    if right:
        energy += step[:, :, -1] ** 2
    M = np.exp(-2 * t * energy)
    return float(np.linalg.eigvalsh(M)[-1])


def enclosure(n, t, block=6):
    if block < 1 or n < 1 or not isfinite(t) or t < 0:
        raise ValueError("invalid interval")
    rad = _radius(n, t)
    # Embed each spin word into its n+1 jump labels. B is an isometric
    # compression of the tensor product of the corresponding local Gramians.
    Q = exp(-2 * t)
    Q4 = Q**4
    small = max(0.0, 1 + 0.5 * Q4 - np.hypot(0.5 * Q4, ROOT2 * Q))
    low = (1 - Q) ** 2 * small ** (n - 1)
    high = (
        (1 + Q) ** 2 * (1 + 0.5 * Q4 + np.hypot(0.5 * Q4, ROOT2 * Q)) ** (n - 1)
        if n * Q < 450
        else float("inf")
    )
    lo = max(0.0, 1 - rad, low)
    hi = min(1 + rad, high)
    block = min(block, max(1, n // 2))
    # Drop crossing jumps. The omitted correlation kernel is PSD and unit
    # diagonal, so its unital Schur channel cannot raise the largest eigenvalue.
    if n > 1 and hi > 1.5:
        sizes = [block] * (n // block) + ([n % block] if n % block else [])
        exponent = sum(
            log(block_maximum(m, t, i == 0, i == len(sizes) - 1))
            for i, m in enumerate(sizes)
        )
        if exponent < 700:
            hi = min(hi, exp(exponent))
    return float(lo), float(hi), rad


@dataclass
class Result:
    cores: tuple
    audit: dict


def stationary_root(n, t):
    """Dyadic physical identity, with an outward global signed error bound.

    e**(7/10)>2 follows from the first four exponential-series terms.
    Therefore exp(-4t) <= 2**(-floor(40t/7)); all subsequent operations
    up to the final outward float conversion use integers or rationals.
    """
    if n < 1 or not isfinite(t) or t < 0:
        raise ValueError("invalid chain or time")
    exponent = min(2048, int(40 * Fraction(t) // 7))
    q = Fraction(1, 1 << exponent)
    first = comb(n + 1, 2) * q
    ratio = Fraction(max(0, (n - 1) * (n - 2)), 12) * q
    if n > 512:
        # Ratios of consecutive positive binomial terms decrease with k.
        # A loose radius need not be computed, since normalized positive
        # roots already have distance <=sqrt(2)<2.
        rad = first / (1 - ratio) if ratio < 1 else Fraction(2)
    else:
        rad = sum(comb(n + 1, 2 * k) * q**k for k in range(1, (n + 1) // 2 + 1))
    rad_bound = rad / (2 - rad) if rad < 1 else min(rad, Fraction(2))
    # The product is exactly I/sqrt(2**n) for even n. For odd n one
    # inexact factor is needed, whose squared discrepancy bounds its error.
    unit = np.eye(2).reshape(1, 4, 1)
    out = tuple(unit * (0.5 if j % 2 else 1.0) for j in range(n))
    if n % 2:
        a = float(1 / ROOT2)
        out = (*out[:-1], a * unit)
        rad_bound += abs(2 * Fraction(a) ** 2 - 1)
    upper = float(np.nextafter(float(rad_bound), np.inf))
    return out, upper


def evaluate(n, t, degree=8, cap=12, block=6, check_square=True, spectral="grouped"):
    """Evaluate an MPO Chebyshev root with a posteriori residual and sign bounds."""
    if degree < 0 or cap < 1:
        raise ValueError("nonnegative degree and positive cap required")
    if n < 1 or block < 1 or not isfinite(t) or t < 0:
        raise ValueError("invalid chain, time or block")
    start = perf_counter()
    if t == 0:
        vac = np.array([1.0, 0.0, 0.0, 0.0]).reshape(1, 4, 1)
        return Result(
            (vac,) * n,
            dict(
                n=n,
                t=t,
                degree=0,
                cap=cap,
                root_bond=1,
                peak_bond=1,
                lower=0.0,
                upper=2.0**n if n < 1023 else None,
                cp_bound=0.0,
                seconds=perf_counter() - start,
                method="exact vacuum",
                rounding=0.0,
                density_rms=0.0,
            ),
        )
    L, U, rad = enclosure(n, t, block)
    if not np.isfinite(U):
        raise ArithmeticError("spectral enclosure exceeds floating range")
    if spectral not in ("basic", "grouped", "strip"):
        raise ValueError("unknown spectral enclosure")
    if spectral != "basic" and t > 0 and L < 0.9 * U:
        from .spin_spectrum import grouped_bounds

        a, b = grouped_bounds(n, t, block)
        L, U = max(L, a), min(U, b)
        if spectral == "strip":
            from .spin_strip import strip_bounds

            a, b = strip_bounds(n, t, power=6, block=6)
            L, U = max(L, a), min(U, b)
    I = (ID,) * n
    B = channel(n, t)
    width = U - L
    # The stationary identity has signed root error bounded by max |lambda-1|.
    if width < 1e-12:
        out, bound = stationary_root(n, t)
        return Result(
            out,
            dict(
                n=n,
                t=t,
                degree=0,
                cap=cap,
                root_bond=1,
                peak_bond=1,
                lower=L,
                upper=U,
                cp_bound=bound,
                seconds=perf_counter() - start,
                method="dyadic stationary identity",
                arithmetic="outward rational bound",
                rounding=0.0,
                density_rms=rad,
            ),
        )
    # Positive Chebyshev partial sums for sqrt on [0,U]. For resolved L,
    # a Taylor expansion at the center has a sharper geometric remainder.
    degree = int(degree)
    half = width / 2
    center = (U + L) / 2
    if L > 0.02 * U:
        mode = "gapped Taylor"
        coeff = [sqrt(center)]
        for j in range(1, degree + 1):
            coeff.append(coeff[-1] * (1.5 - j) / j * (half / center))
        frac = half / center
        approx = (
            sqrt(center)
            * abs((1.5 - (degree + 1)) / (degree + 1) * (coeff[-1] / sqrt(center)))
            * frac
            / (1 - frac)
        )
        # Bound errors by geometric majorization of the omitted scalar terms.
        pmin = max(sqrt(L) - approx, coeff[0] - sum(abs(v) for v in coeff[1:]))
    else:
        mode = "positive Chebyshev"
        center = half = U / 2
        coeff = [2 * sqrt(U) / pi] + [
            (-1) ** (j + 1) * sqrt(U) / (pi * (j * j - 0.25))
            for j in range(1, degree + 1)
        ]
        approx = sqrt(U) / (pi * (degree + 0.5))
        pmin = approx
    if spectral != "basic" and L > 0 and degree > 0:
        # Fejer-Riesz factor of the scalar square root.  On the parametrized
        # interval its exact form is s*|sqrt(1+q exp(i theta))|**2.
        q = (sqrt(U) - sqrt(L)) / (sqrt(U) + sqrt(L))
        s = (sqrt(U) + sqrt(L)) / 2
        b = [1.0]
        for j in range(1, degree + 2):
            b.append(b[-1] * (1.5 - j) * q / j)
        delta = min(
            abs(b[-1]) / max(1e-300, 1 - q),
            q ** (degree + 1) * comb(2 * degree, degree) / 4**degree,
        )
        err = s * (2 * sqrt(1 + q) + delta) * delta
        if err < approx:
            coeff = [
                s
                * (1 if j == 0 else 2)
                * float(np.dot(b[: degree + 1 - j], b[j : degree + 1]))
                for j in range(degree + 1)
            ]
            approx = err
            pmin = s * max(0.0, 1 - sum(abs(v) for v in b[1 : degree + 1])) ** 2
            center = (U + L) / 2
            half = (U - L) / 2
            mode = "positive Fourier factor"
    # Form the affine generator at small exact MPO bond. Compressing here
    # without propagating its error through each power would break the proof.
    E = channel(n, t, offdiagonal=True)
    Z = (
        scale(E, 1 / half)
        if center == 1.0
        else added([(1 / half, E), ((1 - center) / half, I)])
    )
    current = I
    previous = None
    value = scale(I, coeff[0])
    cut_errors = []
    val_error = 0.0
    peak = max(z.shape[-1] for z in Z)
    for j in range(1, degree + 1):
        raw = product(Z, current)
        if j > 1 and mode != "gapped Taylor":
            raw = added([(2.0, raw), (-1.0, previous)])
        peak = max(peak, max(z.shape[-1] for z in raw))
        nxt, loss = rounded(raw, cap)
        cut_errors.append(loss)
        # In the Chebyshev recurrence each past perturbation is propagated
        # by U_k(Z), whose operator norm is at most k+1 on the entire spectrum.
        weights = range(j, 0, -1) if mode != "gapped Taylor" else [1] * j
        basis_error = sum(w * d for w, d in zip(weights, cut_errors))
        value, loss = rounded(added([(1.0, value), (coeff[j], nxt)]), cap)
        val_error += loss + abs(coeff[j]) * basis_error
        previous, current = current, nxt
    # Orthogonal Hermitian projection is contractive in normalized HS norm.
    h = added([(0.5, value), (0.5, adjoint(value))])
    norm = fro(h)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ArithmeticError("unresolved root norm")
    # Charge final normalization separately; using pre-normalized signed
    # defect avoids a dimension factor or an assumption about a missing gap.
    normalize = abs(norm - 1.0)
    bound = approx + val_error + normalize
    residual = None
    post = float("inf")
    if check_square:
        square_bond = max(z.shape[-1] for z in h) ** 2
        if square_bond > 1024:
            raise ArithmeticError("residual product work cap")
        raw = product(h, h)
        peak = max(peak, square_bond)
        hr, tail = rounded(raw, max(cap * 2, 8))
        residual = fro(added([(1.0, hr), (-1.0, B)])) + tail
        # The exact polynomial lower bound controls the negative part of h
        # by its certified distance to that polynomial (and a known offset).
        neg = val_error + max(0.0, -pmin)
        lower_h = (
            pmin - np.exp2(n / 2) * val_error
            if spectral != "basic" and n < 1800
            else -np.inf
        )
        if lower_h >= 0:
            neg = 0.0
        den = sqrt(L) + max(0.0, lower_h)
        post = (
            2 * neg
            + min(sqrt(residual), residual / den if den > 0 else float("inf"))
            + normalize
        )
        bound = min(bound, post)
    out = physical_basis(scale(h, 1 / norm))
    return Result(
        out,
        dict(
            n=n,
            t=t,
            degree=degree,
            cap=cap,
            method=mode,
            lower=L,
            upper=U,
            row_radius=rad,
            polynomial_lower=pmin,
            uniform_tail=approx,
            rounding=val_error,
            normalization=normalize,
            density_rms=residual,
            residual_bound=post if isfinite(post) else None,
            cp_bound=float(bound),
            root_bond=max(z.shape[-1] for z in out),
            peak_bond=peak,
            seconds=perf_counter() - start,
        ),
    )
