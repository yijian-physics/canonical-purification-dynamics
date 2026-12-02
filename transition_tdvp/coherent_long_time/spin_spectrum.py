"""Spectral bounds from compatible subsets of local S120 jump features."""

from functools import lru_cache
from math import exp, log
import numpy as np
from scipy.spatial.distance import cdist


@lru_cache(maxsize=512)
def local_spectrum(length, t, endpoint):
    """Only O(2**(length+1)) fixed local labels; identical features merge."""
    sites = length if endpoint else length + 1
    words = np.arange(1 << sites)
    bits = (words[:, None] >> np.arange(sites - 1, -1, -1)) & 1
    bonds = bits[:, :-1] + bits[:, 1:]
    features = (
        np.column_stack((bits[:, 0], bonds)) if endpoint else np.unique(bonds, axis=0)
    )
    gram = np.exp(-2 * t * cdist(features, features, metric="sqeuclidean"))
    eig = np.linalg.eigvalsh(gram)
    return max(0.0, float(eig[0])), float(eig[-1])


def grouped_bounds(n, t, max_length=6):
    """Optimize log-product bounds over partitions of n+1 ordered jump labels.

    The Cartesian product of independent block feature sets includes every
    globally compatible feature word exactly once as a selected coordinate.
    Eigenvalue interlacing gives both bounds from the Kronecker spectrum.
    """
    width = min(max_length, max(1, n // 2))
    low = np.full(n + 2, -np.inf)
    hi = np.full(n + 2, np.inf)
    low[0] = hi[0] = 0.0
    for j in range(1, n + 2):
        for m in range(1, min(width, j) + 1):
            l, u = local_spectrum(m, t, j == n + 1 or j == m)
            if l > 0:
                low[j] = max(low[j], low[j - m] + log(l))
            hi[j] = min(hi[j], hi[j - m] + log(u))
    return exp(low[-1]), exp(hi[-1]) if hi[-1] < 700 else float("inf")
