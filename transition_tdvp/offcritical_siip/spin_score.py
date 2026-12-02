"""Independent finite-channel checks of a supplied physical S120 root."""

from functools import lru_cache
from math import sqrt
import numpy as np
from factor_tdvp.tangent_solver import matrix, mpo, tn
from ..coherent_long_time.spin import channel as vacuum_channel, ID, physical_basis
from ..coherent_long_time import tdvp
from ..root_only_certified.trace_bounds import added, fro
from ..vacuum_spatial_tdvp.observers import (
    _feature_values,
    _state,
    _principal,
    _words,
    _omitted_weight,
)
from ..vacuum_spatial_tdvp.control import Chart, interleave
from ..scalable_siip.sector_channel import norm_partition
from .spin import local_channel


def onsite(cores, t, gamma):
    mult = np.exp(-t * gamma * tdvp.DIFFERENCE**2 / 2)[None, :, None]
    return [a * mult for a in cores]


@lru_cache(maxsize=6)
def dense_root(n, t, gamma):
    """Stable small-system Kraus-factor SVD, independent of the evolved root."""
    bits = (np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
    labels = [
        bits[:, 0],
        *(bits[:, j] + bits[:, j + 1] for j in range(n - 1)),
        bits[:, -1],
    ]
    jumps = [(a, t) for a in labels]
    if gamma:
        jumps += [(a, t * gamma) for a in bits.T]
    d = 1 << n
    F = np.ones((d, 1)) / sqrt(d)
    for v, tau in jumps:
        features = _feature_values(tau)[v, : 1 + int(v.max())]
        F = (F[:, :, None] * features[:, None, :]).reshape(d, -1)
        if F.shape[1] > d:
            F = np.linalg.qr(F.T, mode="r").T
    from scipy.linalg import svd

    U, S, _ = svd(F, full_matrices=False, lapack_driver="gesvd")
    return (U * S) @ U.T


def dense_blocks(n, t, gamma):
    """Complement symmetry splits the real jump-basis density into two exact blocks."""
    bits = np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1) & 1
    half = 1 << (n - 1)
    # Accumulate the rates in two-index arrays; avoid an N*d*d temporary.
    energy = np.zeros((half, 2 * half))
    previous = 0
    for bit in bits.T:
        delta = bit[:half, None] - bit[None, :]
        energy += (delta + previous) ** 2 + gamma * delta**2
        previous = delta
    energy += previous**2
    rho = np.exp(-2 * t * energy) / (2 * half)
    a = rho[:, :half]
    b = rho[:, half:][:, ::-1]
    plus = pos_root(a + b)
    minus = pos_root(a - b)
    c = 0.5 * (plus + minus)
    e = 0.5 * (plus - minus)
    return np.block([[c, e[:, ::-1]], [e[::-1, :], c[::-1, ::-1]]])


def compressed_cost(root, n, bond):
    vec = interleave(root, n)
    floor = max(
        np.linalg.norm(np.linalg.svd(vec.reshape(4**cut, -1), compute_uv=False)[bond:])
        for cut in range(1, n)
    )
    attainable = np.linalg.norm(Chart.retract(root, n, bond).matrix() - root)
    return dict(rank_floor=float(floor), achievable=float(attainable))


def reduced(cores, start, width):
    """Reduce a supplied density MPO to a small contiguous interval."""
    left = np.ones(1)
    for a in cores[:start]:
        left = left @ (a[:, 0, :] + a[:, 3, :])
    right = np.ones(1)
    for a in reversed(cores[start + width :]):
        right = (a[:, 0, :] + a[:, 3, :]) @ right
    block = list(cores[start : start + width])
    block[0] = (left @ block[0].reshape(len(left), -1)).reshape(1, 4, -1)
    block[-1] = (block[-1] @ right)[:, :, None]
    return matrix(_state(block))


def pos_root(a):
    eig, u = np.linalg.eigh((a + a.conj().T) * 0.5)
    return (u * np.sqrt(np.maximum(0.0, eig))) @ u.conj().T


def stationary(x, t, gamma):
    """Enclose the distance to the finite-time root using its uniform diagonal."""
    radius = fro(onsite(vacuum_channel(x.n, t, offdiagonal=True), t, gamma))
    low = max(tdvp.true_scaled_gap(x.n, t), (-np.expm1(-2 * gamma * t)) ** (0.5 * x.n))
    radius /= 1.0 + low
    dist = fro(added([(1.0, x.tensors), (-1.0, [ID] * x.n)]))
    return max(0.0, dist - radius), dist + radius, radius


def enclose(x, t, gamma, sector_limit=40, blocks=True):
    """Whole signed interval using a stationary comparator and a partial excitation block.

    The lower bound also uses contractivity under partial trace. Finite channel
    references use the specified physical input only and never alter x.
    """
    lo, hi, radius = stationary(x, t, gamma)
    stats = dict(stationary_radius=radius)
    if t < 0.65 or ((1 << x.n) <= sector_limit and hi > 1e-4):
        words, degree = _words(x.n, sector_limit)
        rho = onsite(vacuum_channel(x.n, t), t, gamma)
        rho = physical_basis([a / np.sqrt(2) for a in rho])
        end = physical_basis(x.tensors)
        reference = pos_root(_principal(rho, words))
        miss = _omitted_weight(rho, degree)
        allowance = sqrt(2 * miss)
        _, outside, _ = norm_partition(end, degree, False)
        dist = np.hypot(
            np.linalg.norm(_principal(end, words) - reference), sqrt(outside)
        )
        lo = max(lo, dist - allowance)
        hi = min(hi, dist + allowance)
        stats.update(sector_dimension=len(words), missing=miss)
    if blocks and hi > 1e-4 and t < 4:
        sq = tdvp.multiply(x, mpo.adjoint(x))
        skew = 0.5 * fro(added([(1.0, x.tensors), (-1.0, mpo.adjoint(x).tensors)]))
        width = min(4, x.n)
        reference = pos_root(local_channel(width, t, gamma))
        for cut in {0, (x.n - width) // 2, x.n - width}:
            rr = pos_root(reduced(sq.tensors, cut, width))
            lo = max(lo, np.linalg.norm(reference - rr) - sqrt(2) * skew)
    hi = min(1 + tn.norm(x), hi)
    if lo > hi + 1e-7:
        raise ArithmeticError((t, lo, hi))
    return dict(lower=float(lo), upper=float(hi), **stats)


def score(x, t, gamma, rank=False, dense_limit=10):
    if t == 0:
        return dict(lower=0.0, upper=0.0, method="known preparation")
    if x.n <= dense_limit:
        ref = dense_root(x.n, t, gamma) if x.n <= 8 else dense_blocks(x.n, t, gamma)
        v = float(np.linalg.norm(matrix(x) - ref))
        result = dict(
            lower=v,
            upper=v,
            method="independent finite Kraus SVD"
            if x.n <= 8
            else "independent complement eigensolves",
        )
        if rank:
            result.update(compressed_cost(ref, x.n, x.bond_dimension()))
        return result
    return dict(
        method="sector, stationary and reduced-block bounds", **enclose(x, t, gamma)
    )
