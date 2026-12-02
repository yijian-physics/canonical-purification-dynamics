"""A posteriori endpoint bounds by a local polynomial of the physical Markov channel."""

from math import exp, sqrt

import numpy as np

from ..root_only_certified import ring_tt as tt
from .ring_channel import generator, apply, relative_root, scaled_square


def uniform_target(n):
    """Physical positive preparation before any numerical canonicalization."""
    q = [np.zeros(1, int)] + [np.arange(2)] * (n - 1) + [np.ones(1, int)]
    cores = [
        ((left[:, None, None] ^ np.arange(2)[None, :, None]) == right).astype(float)
        for left, right in zip(q, q[1:])
    ]
    return tt.Train([cores[0]] + [a / np.sqrt(2.0) for a in cores[1:]], q)


def initial_distance(x):
    return (
        tt.stable_norm(tt.add(x, uniform_target(x.n), -1.0))
        + 2 * x.n * np.finfo(float).eps
    )


def local_bound(x, y, h, alpha, work, order=5, visits=64):
    """Return a local Hellinger defect and a separate sign allowance on stored y.

    u[k] approximates h**k L**k (sqrt(D)*x**2)/k!. Integrate the residual
    of sum u[k] (t/h)**k. Markov l1 contraction charges each compression
    once. A distinct l2 bound supports a tighter conversion on positive roots.
    """
    if h <= 0 or order < 1 or work < 1 or visits < 0:
        raise ValueError("Invalid local certificate parameters")
    op = generator(x.n, alpha)
    u, initial = tt.rounded(scaled_square(x), work)
    polynomial = u
    compressed = initial
    peak = u.bond
    for k in range(1, order + 1):
        candidate = tt.scale(apply(op, u), h / k)
        u, lost = tt.rounded(candidate, work)
        compressed += lost
        polynomial = tt.add(polynomial, u)
        peak = max(peak, candidate.bond, polynomial.bond)
    remainder = h / (order + 1) * tt.stable_norm(apply(op, u))
    endpoint = tt.stable_norm(tt.add(scaled_square(y), polynomial, -1.0))
    interior = compressed + remainder
    density_l1 = endpoint + interior
    growth = x.n * (1 - alpha) * (np.sqrt(2.0) - 1.0) * h
    density_l2_scaled = endpoint + (
        exp(growth) * interior if growth < 700 else float("inf")
    )
    xmin, _, xnodes = tt.positivity(relative_root(x), threshold=0.0, visits=visits)
    ymin, _, ynodes = tt.positivity(relative_root(y), threshold=0.0, visits=visits)
    # No-event survival >= exp(-nh) applies to the incoming squared state.
    denom = max(0.0, ymin) + exp(-0.5 * x.n * h) * max(0.0, xmin)
    local = sqrt(density_l1)
    if denom > 0:
        local = min(local, density_l2_scaled / denom)
    sign = min(tt.stable_norm(y), max(0.0, -ymin))
    return dict(
        local=float(local),
        negative_upper=float(sign),
        density_l1=float(density_l1),
        scaled_endpoint=float(endpoint),
        series_remainder=float(remainder),
        series_compression=float(compressed),
        min_relative=float(ymin),
        positivity_nodes=int(xnodes + ynodes),
        certificate_peak_bond=peak,
    )
