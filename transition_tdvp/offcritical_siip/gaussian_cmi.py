"""Positive integrand for bulk Gaussian CMI and a locality bound at positive gain."""

from math import exp, expm1, log1p, sinh, sqrt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ive


def partial_correlation(row, shift):
    """Last partial autocorrelation of a positive symmetric Toeplitz matrix."""
    variance = row[0] + shift
    coef = np.empty(0)
    for k in range(1, len(row)):
        reflection = (row[k] - coef @ row[k - 1 : 0 : -1]) / variance
        if abs(reflection) >= 1 or variance <= 0:
            raise ArithmeticError("singular entropy resolvent")
        if k + 1 == len(row):
            return reflection
        coef = np.r_[coef - reflection * coef[::-1], reflection]
        variance *= (1 - reflection) * (1 + reflection)
    raise ValueError("an endpoint pair is required")


def cmi(b, t, gamma):
    if b < 1 or t <= 0 or gamma < 0:
        raise ValueError("invalid buffer, time or rate")
    j = np.arange(b + 2)
    holes = exp(-gamma * t) * ive(j, 2 * t)  # staggered gauge
    particles = -holes.copy()
    particles[0] += 1

    def integrand(s):
        r1 = partial_correlation(holes, s)
        r2 = partial_correlation(particles, s)
        return -log1p(-r1 * r1) - log1p(-r2 * r2)

    # Scaling before quadrature preserves relative accuracy for tiny CMI.
    # The shift scale resolves the narrow near-zero spectrum at large buffers.
    unit = max(1e-12, min(1.0, t * (gamma + 1 / (b + 1) ** 2), exp(-(gamma + 4) * t)))
    scale = integrand(0.0) * unit
    if scale == 0:
        raise ArithmeticError("lost CMI integrand")

    def normalized(x):
        s = unit * x / (1 - x)
        return integrand(s) * (unit / scale) / (1 - x) ** 2

    value, error = quad(normalized, 0.0, 1.0, epsabs=1e-13, epsrel=1e-10, limit=200)
    return value * scale, error * scale


def locality_parameters(t, gamma):
    """Exponent and prefactor for the positive-time singleton-CMI bound."""
    if t <= 0 or gamma <= 0:
        raise ValueError("positive local gain and time required")
    a = min(-expm1(-gamma * t), exp(-(gamma + 4) * t))

    def perturb(theta):
        first = 2 * t * (2 * sinh(theta / 2) ** 2)
        second = 2 * t * (2 * sinh(theta) ** 2)
        return exp(-gamma * t) * sqrt(max(0.0, expm1(second) - 2 * expm1(first)))

    delta = a / 2
    # delta(theta) is monotone and tends to infinity.
    hi = 0.25
    while perturb(hi) < delta:
        hi *= 2
    theta = brentq(lambda z: perturb(z) - delta, 0.0, hi, xtol=1e-16)
    coefficient = delta / (a - delta)
    return a, theta, coefficient


def rows():
    for gamma in (0.0, 0.25, 1.0):
        for t in (0.01, 0.125, 0.5, 1.0, 2.0):
            if gamma:
                a, theta, c = locality_parameters(t, gamma)
            for b in (1, 2, 4, 6, 8, 12, 16, 24, 32):
                value, err = cmi(b, t, gamma)
                bound = None
                if gamma:
                    denominator = expm1(theta * (b + 1))
                    if c / (a * denominator) <= 1 / sqrt(2):
                        bound = 4 * c * c / (a * denominator**2)
                yield dict(
                    gamma=gamma,
                    t=t,
                    buffer=b,
                    cmi=value,
                    quadrature_error=err,
                    locality_theta=theta if gamma else None,
                    locality_upper=bound,
                )


if __name__ == "__main__":
    from .reference_study import save

    print(save("gaussian_cmi.csv", rows()), "positive-integrand Gaussian CMI values")
