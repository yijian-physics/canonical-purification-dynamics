"""Local time increments for the uniform open creation pump, starting in vacuum.

A Slater frame has particle rows followed by reference-hole rows. Rotations
are local in doubled fermionic modes. Ordinary paired-spin vectorization needs
a parity rephasing (see pump_fock_test.py and the separate spin-local sweep).
"""

from functools import lru_cache

import numpy as np


def vacuum(n):
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("expected at least two sites")
    return np.vstack((np.zeros((n, n)), np.eye(n)))


@lru_cache(maxsize=256)
def _stencil(size, left_end, right_end):
    """Principal submatrix of the gain Gram matrix, before adding gamma I."""
    k = np.eye(size) * 2
    k[0, 0] -= left_end
    k[-1, -1] -= right_end
    k += np.eye(size, k=1) + np.eye(size, k=-1)
    rates, modes = np.linalg.eigh(k)
    if left_end and right_end:
        # The alternating null orbital is exact. A spurious O(eps) occupation
        # rate becomes O(sqrt(eps)) after square-root opening.
        rates[0] = 0.0
    return rates, modes


def _angle(exposure):
    return np.arctan2(np.sqrt(-np.expm1(-exposure)), np.exp(-0.5 * exposure))


def bands(n, gamma, t0, t1, radius, padding):
    """Symmetric Givens angles for offsets 0..radius from bounded local solves.

    Cut only off-diagonals at artificial edges. All equivalent bulk windows
    reuse one row. Storage for the assembled angle table is O(n * (radius+1)).
    """
    if not all(isinstance(x, (int, np.integer)) for x in (n, radius, padding)):
        raise ValueError("integer size, radius and padding required")
    if n < 2 or not 0 <= radius < n or padding < 0:
        raise ValueError("invalid size or recovery window")
    if not np.isfinite([gamma, t0, t1]).all() or gamma < 0 or not 0 <= t0 <= t1:
        raise ValueError("expected a finite nonnegative gain and ordered times")
    reach = radius + padding
    rows = {}
    table = np.zeros((2 * radius + 1, n))
    for i in range(n):
        lo, hi = max(0, i - reach), min(n, i + reach + 1)
        key = (i - lo, hi - lo, lo == 0, hi == n)
        if key not in rows:
            rates, modes = _stencil(*key[1:])
            rates = rates + gamma
            delta = _angle(t1 * rates) - _angle(t0 * rates)
            rows[key] = (modes[i - lo] * delta) @ modes.T
        a, b = max(i - radius, 0), min(i + radius + 1, n)
        table[a - i + radius : b - i + radius, i] = rows[key][a - lo : b - lo]
    return [table[radius]] + [
        0.5 * (table[radius + d, : n - d] + table[radius - d, d:])
        for d in range(1, radius + 1)
    ]


def layers(n, gamma, t0, t1, radius, padding, substeps=1):
    """Yield (j-i, angles) for mode pairs (P_i,H_j), indexed by min(i,j)."""
    if not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError("expected a positive integer substep count")
    angles = bands(n, gamma, t0, t1, radius, padding)
    forward = []
    for d in range(radius, 0, -1):
        theta = angles[d] / (2 * substeps)
        forward.extend(((d, theta), (-d, theta)))
    for _ in range(substeps):
        yield from forward
        yield 0, angles[0] / substeps
        yield from reversed(forward)


def advance(frame, gamma, t0, t1, radius, padding, substeps=1):
    """Apply the signed angle increment in place by symmetric Givens sweeps.

    One displacement connects disjoint mode pairs, vectorized across the chain.
    Subdivide the *angle increment*, avoiding the singular derivative at t=0.
    No analytic full-chain root, eigensystem or probability cache is an input.
    """
    if frame.ndim != 2 or frame.shape[0] != 2 * frame.shape[1] or frame.dtype != float:
        raise ValueError("expected a real float64 (2n,n) frame")
    n = frame.shape[1]
    count = 0
    for offset, theta in layers(n, gamma, t0, t1, radius, padding, substeps):
        i, j = max(0, -offset), n + max(0, offset)
        p, h = frame[i : i + len(theta)], frame[j : j + len(theta)]
        c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
        p[:], h[:] = c * p + s * h, c * h - s * p
        count += len(theta)
    return count


def signed_error(frame, reference):
    """Normalized real Slater distance, including the orientation of both frames.

    Inputs have orthonormal columns to roundoff. Near unit overlap use the
    squared sines of the principal angles to avoid subtracting a determinant
    indistinguishable from one. A reflected frame must give distance two.
    """
    overlap = reference.T @ frame
    sign, logabs = np.linalg.slogdet(overlap)
    if sign > 0 and logabs > -0.1:
        residual = frame - reference @ overlap
        gram = residual.T @ residual
        # log det(I-G) = -tr G + O(tr(G)^2); for larger defects use eigenvalues.
        trace = np.trace(gram)
        if trace < 1e-12:
            return float(np.sqrt(trace))
        logabs = 0.5 * np.log1p(-np.linalg.eigvalsh(gram)).sum()
    if sign > 0:
        return float(np.sqrt(-2 * np.expm1(logabs)))
    return float(np.sqrt(2 - 2 * sign * np.exp(logabs)))
