"""Offline necessary and sufficient unrestricted spatial ranks for exact roots."""

import numpy as np
from ..coherent_long_time.pump import rates, PumpRoot
from ..coherent_long_time.pump_schmidt import cut_minorities
from .bulk import spin_density


def pump_root(n, t, gamma):
    lam = rates(n) + gamma
    return PumpRoot(np.exp(-0.5 * t * lam), np.sqrt(-np.expm1(-t * lam)))


def tail_profile(minorities, cap):
    """Exact-arithmetic discarded mass past every rank through cap, by pruning."""
    weights = np.ones(1)
    discarded = 0.0
    for p in minorities:
        split = np.sort(np.r_[p * weights, (1 - p) * weights])[::-1]
        discarded += split[cap:].sum()
        weights = split[:cap]
    weights = np.pad(weights, (0, cap - len(weights)))
    after = np.zeros(cap)
    after[:-1] = np.cumsum(weights[:0:-1])[::-1]
    return after + discarded


def pump_tails(n, t, gamma, cap):
    minorities = cut_minorities(pump_root(n, t, gamma).slater_orbitals())
    return np.stack([tail_profile(p, cap) for p in minorities])


def dense_tails(root, n, cap):
    paired = root.reshape([2] * (2 * n)).transpose(
        [i for j in range(n) for i in (j, j + n)]
    )
    arrays = []
    for cut in range(1, n):
        singular = np.linalg.svd(paired.reshape(4**cut, -1), compute_uv=False)
        after = np.r_[np.cumsum(singular[:0:-1] ** 2)[::-1], 0.0]
        arrays.append(np.pad(after[:cap], (0, max(0, cap - len(after)))))
    return np.stack(arrays)


def spin_root(n, t, gamma):
    eig, basis = np.linalg.eigh(spin_density(n, t, gamma))
    if np.min(eig) < -5e-13:
        raise ArithmeticError("negative reference density")
    return (basis * np.sqrt(np.maximum(eig, 0.0))) @ basis.T


def rank_profile(model, n, t, gamma, cap=256):
    tails = (
        pump_tails(n, t, gamma, cap)
        if model == "pump"
        else dense_tails(spin_root(n, t, gamma), n, cap)
    )
    lo, hi = np.sqrt(tails.max(axis=0)), np.sqrt(tails.sum(axis=0))
    result = dict(model=model, n=n, t=t, gamma=gamma, rank_limit=cap)
    for label, target in (("pct", 0.01), ("permil", 0.001), ("tight", 0.0001)):
        for kind, errs in (("necessary", lo), ("sufficient", hi)):
            feasible = np.flatnonzero(errs <= target)
            result[kind + "_" + label] = int(feasible[0] + 1) if len(feasible) else None
    for chi in (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64):
        if chi <= cap:
            result[f"floor_{chi}"] = float(lo[chi - 1])
            result[f"ttsvd_upper_{chi}"] = float(hi[chi - 1])
    return result


def rows():
    for model, sizes in (("pump", (4, 8, 16, 32, 64, 128)), ("spin", (4, 6, 8, 10))):
        for n in sizes:
            for gamma in (0.0, 0.25, 1.0):
                for t in (0.001, 0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
                    yield rank_profile(model, n, t, gamma)
