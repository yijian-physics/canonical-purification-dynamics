"""Vacuum-start S120 physical-site TDVP with prescribed rank-one spatial cuts."""

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
from factor_tdvp.tangent_solver import matrix_to_mpo, tn

TIMES = (
    0.0,
    2**-10,
    2**-8,
    2**-6,
    2**-4,
    0.125,
    0.25,
    0.5,
    1.0,
    2.0,
    4.0,
    8.0,
    16.0,
    32.0,
)


@lru_cache(maxsize=12)
def energy(width):
    """S120 Schur generator in a finite physical block with both end jumps."""
    words = (np.arange(1 << width)[:, None] >> np.arange(width - 1, -1, -1)) & 1
    diff = (words[:, None, :] - words[None, :, :]) * 2
    return (
        (diff**2).sum(axis=2) + (diff[:, :, 1:] * diff[:, :, :-1]).sum(axis=2)
    ).astype(float)


def vacuum(width):
    return np.full((1 << width, 1 << width), 2.0**-width)


def positive_root(rho):
    eig, u = np.linalg.eigh((rho + rho.T) * 0.5)
    return (u * np.sqrt(np.maximum(eig, 0.0))) @ u.T


def open_from_vacuum(width, h):
    """Dedicated positive branch of one local finite channel on the product input."""
    x = vacuum(width)
    target = np.exp(-h * energy(width)) * (x @ x)
    return positive_root(target)


@dataclass
class Stats:
    stages: int = 0
    steps: int = 0
    negative_correction_max: float = 0.0
    normalization_change_max: float = 0.0
    discarded_source_norm_max: float = 0.0
    min_trial_eigenvalue: float = 0.0
    total_scaled_density_defect: float = 0.0


def force(x, e, floor, stats):
    """Full block tangent Sylvester solve; cross-block residual is Galerkin-orthogonal."""
    eig, u = np.linalg.eigh((x + x.T) * 0.5)
    square = (u * (eig * eig)) @ u.T
    rhs = u.T @ (-e * square) @ u
    sums = eig[:, None] + eig[None, :]
    kept = sums > floor * max(np.max(np.abs(eig)), 1.0e-15)
    velocity = np.zeros_like(rhs)
    np.divide(rhs, sums, out=velocity, where=kept)
    stats.stages += 1
    stats.discarded_source_norm_max = max(
        stats.discarded_source_norm_max, float(np.linalg.norm(rhs[~kept]))
    )
    return u @ velocity @ u.T


def lawson(x, a, b, e, floor, stats):
    """Fourth-order integrating-factor RK in s=sqrt(t), using four TDVP forces."""
    s, stop = np.sqrt(a), np.sqrt(b)
    ds = stop - s
    mid = (s + stop) * 0.5
    first = np.exp(-(mid * mid - a) * e)
    second = np.exp(-(b - mid * mid) * e)
    full = first * second

    def correction(z, time_s):
        return 2 * time_s * (force(z, e, floor, stats) + e * z)

    k1 = correction(x, s)
    k2 = correction(first * (x + 0.5 * ds * k1), mid)
    k3 = correction(first * x + 0.5 * ds * k2, mid)
    k4 = correction(full * x + ds * second * k3, stop)
    trial = full * x + (ds / 6) * (full * k1 + 2 * second * (k2 + k3) + k4)
    vals, u = np.linalg.eigh((trial + trial.T) * 0.5)
    stats.min_trial_eigenvalue = min(stats.min_trial_eigenvalue, float(vals.min()))
    neg = float(np.linalg.norm(np.minimum(vals, 0.0)))
    stats.negative_correction_max = max(stats.negative_correction_max, neg)
    vals = np.maximum(vals, 0.0)
    norm = float(np.linalg.norm(vals))
    if not np.isfinite(norm) or norm == 0:
        raise ArithmeticError("invalid retracted root")
    stats.normalization_change_max = max(
        stats.normalization_change_max, abs(1.0 - norm)
    )
    new = (u * (vals / norm)) @ u.T
    # Unital Schur evolution is Frobenius contractive. This block ledger
    # measures errors within the block's effective dynamics only.
    stats.total_scaled_density_defect += np.sqrt(len(x)) * np.linalg.norm(
        new @ new - full * (x @ x)
    )
    stats.steps += 1
    return new


def partition(n, width):
    if min(n, width) < 1:
        raise ValueError("positive chain length and block width required")
    return tuple(min(width, n - i) for i in range(0, n, width))


def physical_mpo(blocks):
    """One paired-site MPS in the local jump (X) basis, including explicit cuts."""
    widths = [int(np.log2(len(block))) for block in blocks]
    cores = []
    for block, width in zip(blocks, widths):
        part = matrix_to_mpo(block, width)
        cores.extend(part.tensors)
    root = tn.MPS(sum(widths), max_bond=max(a.shape[-1] for a in cores))
    root.tensors = cores
    return root


def evolve(width, mesh=1.0, stop=32.0, opening=2**-10, floor=1e-10):
    """A trajectory of the numerical root on one active block; all equal blocks share it."""
    if mesh <= 0 or not 0 < opening <= stop or not 1 <= width <= 10 or floor < 0:
        raise ValueError("invalid trajectory parameters")
    stats = Stats()
    times = sorted({0.0, opening, stop, *(t for t in TIMES if opening < t <= stop)})
    x = vacuum(width)
    states, logs = {0.0: x}, {0.0: dict(vars(stats), seconds=0.0)}
    start = perf_counter()
    x = open_from_vacuum(width, opening)
    e = energy(width)
    t = opening
    stats.total_scaled_density_defect = np.sqrt(len(x)) * np.linalg.norm(
        x @ x - np.exp(-opening * e) * vacuum(width)
    )
    states[t], logs[t] = x, dict(vars(stats), seconds=perf_counter() - start)
    for target in times[2:]:
        while t < target - 1e-14:
            # A bounded step in sqrt(t) resolves the initial singular derivative.
            h = min(
                (np.sqrt(t) + mesh * 0.016) ** 2 - t, mesh * (0.07 if t < 1 else 0.16)
            )
            end = min(target, t + h)
            x = lawson(x, t, end, e, floor, stats)
            t = end
        states[target], logs[target] = (
            x,
            dict(vars(stats), seconds=perf_counter() - start),
        )
    return states, logs
