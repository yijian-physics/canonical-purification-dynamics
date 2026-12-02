"""Bound one S120 channel on a supplied numerical square using symmetry and shell budgets."""

from itertools import combinations
from math import comb, sqrt

import numpy as np

from ..coherent_long_time import tdvp
from ..coherent_long_time.spin import physical_basis
from ..root_only_certified.trace_bounds import added, fro
from ..vacuum_spatial_tdvp.observers import _principal
from .sector_channel import density


def shell_masses(cores):
    """Trace of each magnetization block of a density MPO, by counting one site at a time."""
    masses = np.ones((1, 1))
    for a in cores:
        zero, one = masses @ a[:, 0, :], masses @ a[:, 3, :]
        masses = np.zeros((len(masses) + 1, a.shape[-1]), dtype=zero.dtype)
        masses[:-1] += zero
        masses[1:] += one
    return masses[:, 0].real


def row_weights(cores, column=False):
    """Positive QR accumulation of all row/column shell weights of a root."""
    factors = [np.ones((1, 1))]
    for core in cores:
        groups = [[] for _ in range(len(factors) + 1)]
        for j, factor in enumerate(factors):
            for s in range(4):
                groups[j + (s % 2 if column else s // 2)].append(factor @ core[:, s, :])
        factors = [np.linalg.qr(np.vstack(parts), mode="r") for parts in groups]
    return np.array([np.vdot(f, f).real for f in factors])


def parity_distance(cores):
    """Frobenius distance between X and its conjugation by Z on every site."""
    z = np.array([1.0, -1.0, -1.0, 1.0])[None, :, None]
    return fro(added([(1.0, cores), (-1.0, [a * z for a in cores])]))


def selected_shells(n, masses, limit, parity):
    """Select whole shells by positive mass per basis state under a hard cap."""
    shells = range(parity, n + 1, 2)
    selected = []
    available = limit
    for j in sorted(shells, key=lambda i: -max(0.0, masses[i]) / comb(n, i)):
        count = comb(n, j)
        if count <= available:
            selected.append(j)
            available -= count
    words = []
    for j in selected:
        for positions in combinations(range(n), j):
            word = np.zeros(n, np.int8)
            word[list(positions)] = 1
            words.append(word)
    return selected, np.asarray(words).reshape(-1, n)


def local(x, y, h, *, block_limit=32, square_limit=256):
    """Signed interval about Phi_h(XX†) using only MPOs and two budgeted blocks."""
    if x.n != y.n or not np.isfinite(h) or h <= 0 or block_limit < 1:
        raise ValueError("invalid S120 certificate input")
    projected_density = physical_basis(
        tdvp.channel(density(x, square_limit), h).tensors
    )
    weights = shell_masses(projected_density)
    end = physical_basis(y.tensors)
    # Pinching the input density before this parity-covariant channel costs at
    # most ||X-ZXZ||_F in unsigned root distance, including non-Hermitian X.
    pinch = parity_distance(physical_basis(x.tensors))
    inside = 0.0
    neg = 0.0
    kept = []
    sizes = []
    for parity in (0, 1):
        shells, words = selected_shells(x.n, weights, block_limit, parity)
        kept.extend(shells)
        sizes.append(len(words))
        if len(words):
            matrix = _principal(projected_density, words)
            eig, basis = np.linalg.eigh((matrix + matrix.conj().T) / 2)
            neg += float(-np.minimum(eig, 0.0).sum())
            root = (basis * np.sqrt(np.maximum(eig, 0.0))) @ basis.conj().T
            inside += np.linalg.norm(_principal(end, words) - root) ** 2
    excluded = [j for j in range(x.n + 1) if j not in kept]
    omitted = float(np.maximum(weights[excluded], 0.0).sum())
    row = col = 0.0
    if excluded:
        row = float(row_weights(end)[excluded].sum())
        col = float(row_weights(end, column=True)[excluded].sum())
    off = (parity_distance(end) / 2) ** 2
    small = sqrt(inside + max(row, col, off))
    large = sqrt(inside + row + col + off)
    radius = sqrt(2 * omitted) + pinch + sqrt(neg)
    return dict(
        lower=max(0.0, small - radius),
        upper=large + radius,
        omitted_mass=omitted,
        parity_charge=pinch,
        negative_trace=neg,
        space=max(sizes),
        selected_count=sum(sizes),
        full_coverage=not excluded,
        block_sizes=sizes,
        numerical_outside_upper=sqrt(row + col + off),
        selected_weights=sorted(kept),
    )


def stationary(y, t):
    """Independent global interval from the conserved uniform jump-basis diagonal.

    This check uses the specified polarized preparation and time-homogeneous S120
    channel. The numerical endpoint may be signed or non-Hermitian.
    """
    from ..coherent_long_time.spin import channel, ID

    if not np.isfinite(t) or t < 0:
        raise ValueError("invalid absolute physical time")
    deviation = fro(added([(1.0, y.tensors), (-1.0, [ID] * y.n)]))
    gap = tdvp.true_scaled_gap(y.n, t)
    radius = fro(channel(y.n, t, offdiagonal=True)) / (1 + gap)
    return dict(
        lower=max(0.0, deviation - radius),
        upper=deviation + radius,
        radius=radius,
        space=0,
        stationary_distance=deviation,
    )
