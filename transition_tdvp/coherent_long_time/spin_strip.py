"""Bound extremal eigenvalues of a nonnegative transfer kernel by strip powers.

The maximized word of the row is free only at block boundaries; advancing
a componentwise upper envelope keeps an upper bound on every physical row.
"""

from functools import lru_cache
from math import exp, log
import numpy as np


def strip_radius(n, edge, boundary, power=4, block=5):
    """Upper bound max row sum of K**power, to the 1/power."""
    count = 1 << power
    interior = (np.arange(count)[:, None] >> np.arange(power - 1, -1, -1)) & 1
    strips = [np.column_stack((np.full(count, z), interior)) for z in (0, 1)]
    ends = [boundary[v[:, :-1], v[:, 1:]].prod(axis=1) for v in strips]
    transfer = {}
    for i, left in enumerate(strips):
        for j, right in enumerate(strips):
            feat = left[:, None, :] + right[None, :, :]
            transfer[i, j] = edge[feat[:, :, :-1], feat[:, :, 1:]].prod(axis=-1)
    env = [v.reshape(1, -1) for v in ends]
    scale = 0.0
    # Rows within an envelope share the last initial-layer spin. Interior
    # spins are summed exactly before any maximization at each block boundary.
    for i in range(1, n):
        env = [
            np.concatenate([env[a] @ transfer[a, b] for a in (0, 1)]) for b in (0, 1)
        ]
        if i % block == 0 or i == n - 1:
            env = [a.max(axis=0, keepdims=True) for a in env]
            norm = max(np.max(a) for a in env)
            scale += log(norm)
            env = [a / norm for a in env]
    value = max(float((a @ b).max()) for a, b in zip(env, ends))
    log_norm = (scale + log(value)) / power
    return exp(log_norm) if log_norm < 700 else float("inf")


@lru_cache(maxsize=512)
def strip_bounds(n, t, power=5, block=6):
    labels = np.arange(3)
    edge = np.exp(-2 * t * (labels[:, None] - labels[None, :]) ** 2)
    boundary = edge[:2, :2]
    hi = strip_radius(n, edge, boundary, power, block)
    # For an isometric coordinate selection V, (V* A V)^(-1) <= V* A^(-1) V
    # by the positive Schur complement. Every entry of the latter factors.
    if np.linalg.cond(edge) > 1e8:
        return 0.0, hi
    inverse_edge = np.abs(np.linalg.inv(edge))
    inverse_boundary = np.abs(np.linalg.inv(boundary))
    ilo = strip_radius(n, inverse_edge, inverse_boundary, power, block)
    return 1 / ilo, hi
