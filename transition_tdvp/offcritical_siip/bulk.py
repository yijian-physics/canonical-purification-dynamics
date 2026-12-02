"""Independent CMI profiles for the uniformly lifted pump and S120 chain."""

from functools import lru_cache
from math import acosh, exp
import numpy as np
from scipy.linalg import toeplitz
from scipy.special import entr, ive
from ..coherent import entropy, initial_cmi_slope, spin_interval_xbasis


def spin_density(n, t, gamma):
    """Exact marginal on n consecutive sites, including both crossing channels."""
    if n < 1 or min(t, gamma) < 0:
        raise ValueError("require positive n and nonnegative time and rate")
    bits = np.unpackbits(np.arange(2**n, dtype=">u8").view("u1")).reshape(-1, 64)
    hamming = bits[:, -n:].sum(axis=1).astype(int)
    words = np.arange(2**n)
    onsite = np.exp(-2 * t * gamma * hamming[words[:, None] ^ words])
    return spin_interval_xbasis(n, t) * onsite


@lru_cache(maxsize=256)
def interval_entropy(model, n, t, gamma):
    if model == "spin":
        return entropy(spin_density(n, t, gamma))
    if model != "pump" or n < 1 or t < 0 or gamma < 0:
        raise ValueError("invalid Gaussian interval")
    j = np.arange(n)
    # Hole covariance exp(-Gamma t), with the infinite-chain hopping kernel.
    holes = np.linalg.eigvalsh(
        toeplitz(np.exp(-t * gamma) * (-1.0) ** j * ive(j, 2 * t))
    )
    if holes.min() < -1e-12 or holes.max() > 1 + 1e-12:
        raise ArithmeticError("unphysical hole covariance")
    holes = np.clip(holes, 0, 1)
    return float(np.sum(entr(holes) + entr(1 - holes)))


def slope(b, gamma):
    """Stable infinite-chain initial CMI derivative for single-site endpoints."""
    if b < 1 or gamma < 0:
        raise ValueError("invalid buffer or local rate")
    if gamma == 0:
        return float(initial_cmi_slope(b))
    # Only the even harmonics multiple of 2(L+1) survive the nonaffine
    # part of the Dirichlet interval sum of lambda log(lambda).
    log_r = -acosh(1 + gamma / 2)
    r2 = exp(2 * log_r)

    def remainder(length):
        step = 2 * (length + 1)
        total = 0.0
        for m in range(step, step * 100000, step):
            coefficient = (
                exp((m - 1) * log_r) * ((1 - r2) * (m - 1) + 2) / (m * (m * m - 1))
            )
            total += coefficient
            if coefficient == 0 or coefficient < 2e-16 * total:
                return step * total
        raise ArithmeticError("harmonic tail failed to converge")

    return remainder(b) - 2 * remainder(b + 1) + remainder(b + 2)


def rows():
    for gamma in (0.0, 0.25, 1.0):
        for b in (1, 2, 4, 6, 8, 12, 16, 24, 32, 64):
            yield dict(
                model="both",
                gamma=gamma,
                observable="initial_slope",
                t=0,
                buffer=b,
                value=slope(b, gamma),
                eps_scale=0.0,
                resolved=True,
            )
        for model, buffers in (
            ("pump", (1, 2, 4, 6, 8, 12, 16, 24, 32)),
            ("spin", range(1, 8)),
        ):
            for t in (0.01, 0.125, 0.5, 1.0, 2.0):
                for b in buffers:
                    sb, sab, sabc = [
                        interval_entropy(model, k, t, gamma) for k in (b, b + 1, b + 2)
                    ]
                    value = 2 * sab - sb - sabc
                    eps_scale = (
                        128 * np.finfo(float).eps * max(1.0, 2 * sab + sb + sabc)
                    )
                    yield dict(
                        model=model,
                        gamma=gamma,
                        observable="finite_cmi",
                        t=t,
                        buffer=b,
                        value=value,
                        eps_scale=eps_scale,
                        resolved=bool(value > eps_scale),
                    )
