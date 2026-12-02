"""Offline signed Frobenius scores for physical-site vacuum trajectories.

The numerical root is the only trajectory argument. No propagation routines
import this module. All scalar distances and interval contractions use binary64.
"""

from functools import lru_cache
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import matrix, tn

from ..coherent import make_fermion
from ..coherent_long_time.moment_export import export
from ..coherent_long_time.moment_root import choose
from ..coherent_long_time.pump import PumpRoot
from ..coherent_long_time.pump_schmidt import schmidt_mpo
from ..coherent_long_time.replica import SpinClocks
from ..coherent_long_time.spin import physical_basis


def _state(cores):
    cores = list(cores)
    if not cores or cores[0].shape[0] != 1 or cores[-1].shape[-1] != 1:
        raise ValueError("expected open physical-site MPO")
    bond = 1
    for core in cores:
        if core.ndim != 3 or core.shape[:2] != (bond, 4):
            raise ValueError("expected matching (left,4,right) paired-site cores")
        bond = core.shape[-1]
    out = tn.MPS(len(cores), max_bond=max(core.shape[-1] for core in cores))
    out.tensors = cores
    out.center = out.n - 1
    return out


@lru_cache(maxsize=3)
def _pump_chain(n):
    return make_fermion(n)


def _feature_values(t):
    """Row Cholesky factors of exp(-2t(i-j)^2) for i,j=0,1,2."""
    q = np.exp(-2 * t)
    s = np.sqrt(-np.expm1(-4 * t))
    return np.array(
        [
            [1, 0, 0],
            [q, s, 0],
            [q**4, q * s * (1 + q * q), s * np.sqrt(-np.expm1(-8 * t))],
        ]
    )


def _spin_dense_root(n, t):
    """SVD a Kraus factor; avoiding square-and-diagonalize resolves small roots."""
    count = 1 << n
    labels = np.arange(count)[:, None]
    bits = (labels >> np.arange(n - 1, -1, -1)) & 1
    jumps = [
        bits[:, 0],
        *(bits[:, i] + bits[:, i + 1] for i in range(n - 1)),
        bits[:, -1],
    ]
    factor = np.full((count, 1), 1 / np.sqrt(count))
    features = _feature_values(t)
    for jump in jumps:
        width = 1 + int(jump.max())
        factor = (factor[:, :, None] * features[jump, None, :width]).reshape(count, -1)
        if factor.shape[1] > count:
            # Right isometry removal preserves F F^T at every stage.
            factor = np.linalg.qr(factor.T, mode="r").T
    try:
        u, s, _ = np.linalg.svd(factor, full_matrices=False)
    except np.linalg.LinAlgError:
        # Divide-and-conquer can fail for the nearly singular early Kraus map.
        from scipy.linalg import svd

        u, s, _ = svd(factor, full_matrices=False, lapack_driver="gesvd")
    return (u * s) @ u.T


@lru_cache(maxsize=18)
def _dense_root(model, n, t):
    if model == "pump":
        return _pump_chain(n).reference_root(t)
    return _spin_dense_root(n, t)


@lru_cache(maxsize=10)
def _pump_spatial(n, t, cap):
    x, receipt = schmidt_mpo(PumpRoot.vacuum(n).advance(t), cap)
    return x, receipt["signed_export_upper"]


@lru_cache(maxsize=8)
def _spin_moment(n, t):
    trial, _ = choose(SpinClocks(n, t), target=1e-6, max_nodes=2)
    cores, radius, _ = export(trial)
    return _state(cores), float(radius)


def _interval(distance, radius):
    return max(0.0, distance - radius), distance + radius


def _words(n, max_dimension):
    """Computational strings with at most k flips, using only complete shells."""
    from itertools import combinations
    from math import comb

    words = [np.zeros(n, dtype=np.int8)]
    order = 0
    for flips in range(1, n + 1):
        if len(words) + comb(n, flips) > max_dimension:
            break
        for positions in combinations(range(n), flips):
            word = np.zeros(n, dtype=np.int8)
            word[list(positions)] = 1
            words.append(word)
        order = flips
    return np.stack(words), order


def _principal(cores, words):
    """Selected spatial matrix entries; largest dense array is sector size squared."""
    # Share equal spatial prefixes instead of contracting one MPO per pair.
    inverse = np.zeros(len(words), dtype=np.intp)
    env = np.ones((1, 1, 1), dtype=np.result_type(*cores))
    for core, local_bits in zip(cores, words.T):
        labels, inverse = np.unique(2 * inverse + local_bits, return_inverse=True)
        parents = labels // 2
        indices = [np.flatnonzero((labels % 2) == bit) for bit in (0, 1)]
        next_env = np.empty((len(labels), len(labels), core.shape[-1]), dtype=env.dtype)
        for u, rows in enumerate(indices):
            for v, cols in enumerate(indices):
                if not len(cols):
                    continue
                # Tile gathered prefixes to bound temporary memory.
                chunk = max(1, 200000 // (len(cols) * max(core.shape)))
                for start in range(0, len(rows), chunk):
                    selected = rows[start : start + chunk]
                    value = env[parents[selected, None], parents[None, cols]]
                    out = value.reshape(-1, core.shape[0]) @ core[:, 2 * u + v, :]
                    next_env[selected[:, None], cols[None, :]] = out.reshape(
                        len(selected), len(cols), -1
                    )
        env = next_env
    return env[inverse[:, None], inverse[None, :], 0]


def _omitted_weight(rho, degree):
    # Saturating count of physical 1 spins on the diagonal. This computes the
    # omitted probability directly instead of subtracting nearly equal norms.
    weights = np.zeros((degree + 2, 1))
    weights[0] = 1.0
    for core in rho:
        next_weights = weights @ core[:, 0, :]
        flips = weights @ core[:, 3, :]
        next_weights[1:] += flips[:-1]
        next_weights[-1] += flips[-1]
        weights = next_weights
    return max(0.0, float(weights[-1, 0].real))


@lru_cache(maxsize=6)
def _spin_sector(n, t, max_dimension):
    from ..spcg_galerkin_scaling.coherent_reference import spin_density_mpo

    words, degree = _words(n, max_dimension)
    rho = spin_density_mpo(n, t)
    missing = _omitted_weight(rho.tensors, degree)
    # Parity is a symmetry of the density from the polarized vacuum.
    root = np.zeros((len(words), len(words)))
    parity = words.sum(1) % 2
    for group in (0, 1):
        active = np.flatnonzero(parity == group)
        if len(active):
            part = _principal(rho.tensors, words[active])
            vals, vectors = np.linalg.eigh((part + part.T) * 0.5)
            root[np.ix_(active, active)] = (
                vectors * np.sqrt(np.maximum(vals, 0.0))
            ) @ vectors.T
    return words, root, degree, missing


def _sector_interval(x, length, t, dimension):
    words, projected_root, degree, missing = _spin_sector(x.n, t, dimension)
    represented = _principal(physical_basis(x.tensors), words)
    inside = float(np.linalg.norm(represented - projected_root))
    outside_squared = max(0.0, length * length - np.linalg.norm(represented) ** 2)
    distance = np.hypot(inside, np.sqrt(outside_squared))
    radius = np.sqrt(2 * missing)
    # Outside squared is a binary64 norm difference. Supply an arithmetic
    # scale as a diagnostic. The theorem still assumes exact contractions.
    cancellation_scale = np.sqrt(np.finfo(float).eps) * max(1.0, length)
    lower = max(0.0, max(inside, distance - cancellation_scale) - radius)
    upper = distance + cancellation_scale + radius
    return (
        lower,
        upper,
        dict(
            sector_order=degree,
            sector_states=len(words),
            sector_omitted_weight=missing,
            sector_radius=radius,
            sector_distance=float(distance),
        ),
    )


def _density_check(x, length, t):
    """Physical S125 square residual; branch bound for arbitrary signed inputs."""
    from ..coherent_long_time.bridge_block import block_gap
    from ..coherent_long_time.spin import adjoint, channel
    from ..coherent_long_time.tdvp import true_scaled_gap
    from ..root_only_certified.coherent_algebra import multiply

    # The scaled transfer gives sqrt(d) rho. Dividing each local core by
    # sqrt(2) gives rho in the X basis with no large normalization scalar.
    rho = _state([a / np.sqrt(2) for a in channel(x.n, t)])
    square_residual = tn.distance(multiply(x, x), rho)
    anti = 0.5 * tn.distance(x, _state(adjoint(x.tensors)))
    # H = Hermitian part of X. A lower bound on Re <v|X|v> bounds H.
    gap = block_gap(x, width=2)
    scale = 2.0 ** (0.5 * x.n)
    scaled = scale * (square_residual + 2 * length * anti)
    physical_gap = true_scaled_gap(x.n, t)
    negative_part = min(length, max(0.0, -gap))
    # Powers-Stormer on |H|, followed by the signed correction 2||H_-||.
    upper = np.sqrt(scaled) + 2 * negative_part
    if gap + physical_gap > 0:
        upper = min(upper, scaled / (gap + physical_gap))
    lower = max(anti, square_residual / (1 + length))
    return (
        lower,
        float(np.hypot(upper, anti)),
        dict(
            density_residual=float(square_residual),
            antihermitian_fro=anti,
            scaled_branch_lower=gap,
            negative_part_upper=negative_part,
            scaled_physical_gap_lower=physical_gap,
        ),
    )


def score(model, t, x, basis="z", *, dense_limit=9, pump_cap=64, sector_limit=256):
    """Measure ||X-sqrt(rho(t))||_F in the physical paired-site basis.

    For dense comparisons signed_actual is the direct binary64 distance. For
    larger chains signed_actual is None and signed_lower/signed_upper are
    estimates of rigorous real-arithmetic inequalities evaluated in binary64.
    """
    tick = perf_counter()
    if model not in ("pump", "s120") or basis.lower() not in ("x", "z"):
        raise ValueError("expected model pump/s120 and basis x/z")
    if not np.isfinite(t) or t < 0:
        raise ValueError("expected finite nonnegative physical time")
    t = float(t)
    native_basis = "z" if model == "pump" else "x"
    cores = x.tensors if hasattr(x, "tensors") else x
    x = _state(cores if basis.lower() == native_basis else physical_basis(cores))
    n = x.n
    actual = None
    info = {}
    if t == 0:
        vacuum = tn.vacuum(n)
        reference = (
            vacuum if native_basis == "z" else _state(physical_basis(vacuum.tensors))
        )
        actual = tn.distance(x, reference)
        method = "exact product vacuum"
        lo = hi = actual
    elif n <= dense_limit:
        represented = matrix(x)
        target = _dense_root(model, n, t)
        actual = float(np.linalg.norm(represented - target))
        method = "dense Slater sectors" if model == "pump" else "dense Kraus-factor SVD"
        lo = hi = actual
    elif model == "pump":
        reference, radius = _pump_spatial(n, t, pump_cap)
        distance = tn.distance(x, reference)
        lo, hi = _interval(distance, radius)
        method = "spatial Slater reference interval"
        info.update(
            reference_bond=reference.bond_dimension(),
            reference_radius=radius,
            distance_to_reference=distance,
        )
    else:
        reference, radius = _spin_moment(n, t)
        distance = tn.distance(x, reference)
        lo, hi = _interval(distance, radius)
        method = "spatial moment reference interval"
        info.update(reference_radius=radius, distance_to_reference=distance)
        length = tn.norm(x)
        if t < 0.5 and sector_limit > 0:
            s_lo, s_hi, sector = _sector_interval(x, length, t, sector_limit)
            lo, hi = max(lo, s_lo), min(hi, s_hi)
            info.update(sector, sector_lower=s_lo, sector_upper=s_hi)
            method += "; low-excitation projection"
        if x.n <= 256 and x.bond_dimension() <= 12:
            s_lo, s_hi, density = _density_check(x, length, t)
            lo, hi = max(lo, s_lo), min(hi, s_hi)
            info.update(density, density_lower=s_lo, density_upper=s_hi)
            method += "; signed density check"
        hi = min(hi, length + 1.0)
    return dict(
        model=model,
        n=n,
        t=t,
        signed_actual=actual,
        signed_lower=lo,
        signed_upper=hi,
        method=method,
        arithmetic="binary64",
        scoring_seconds=perf_counter() - tick,
        **info,
    )
