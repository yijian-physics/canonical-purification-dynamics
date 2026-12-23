"""Unrestricted eight-outcome rotations for one SWSSB triple."""

from functools import lru_cache

import numpy as np
from scipy.linalg import expm

from ..swssb_tables import ABSORB, SCRAMBLE
from .reference import initial


@lru_cache(maxsize=128)
def clock(alpha, exposure):
    if not 0 <= alpha <= 1 or exposure < 0 or not np.isfinite(exposure):
        raise ValueError("invalid SWSSB clock")
    m = (1 - alpha) * np.kron(ABSORB, np.eye(2)) + alpha * SCRAMBLE
    return expm(exposure * (m - np.eye(8)))


def _plane(u, v):
    j = v[:, :, None] * u[:, None, :] - u[:, :, None] * v[:, None, :]
    return np.eye(8) + j + (j @ j) / (1 + (u * v).sum(axis=1))[:, None, None]


def rotations(probability, kernel, left, right, method="plane"):
    """Use only the local probability and physical 8 by 8 stochastic kernel."""
    table = np.asarray(probability, dtype=float).reshape(2**left, 8, 2**right)
    table = table.transpose(0, 2, 1).reshape(-1, 8)
    if not np.isfinite(table).all() or np.min(table) < 0:
        raise ValueError("invalid marginal")
    total = table.sum(axis=1, keepdims=True)
    p = table / np.where(total > 0, total, 1)
    u = np.sqrt(p)
    v = np.sqrt(np.maximum(p @ kernel.T, 0))
    if method == "plane":
        return _plane(u, v)
    if method != "polar":
        raise ValueError("unknown gate prescription")
    # Whiten the joint distribution of the incoming and outgoing words.
    # For occupied full-support blocks T u = v and T.T v = u, hence the
    # polar factor maps u to v. Resolve zero entries by a vanishing floor
    # only in the auxiliary fit, then correct its action on the true u.
    regular = np.maximum(p, 1e-24)
    ratio = np.sqrt(regular[:, None, :] / (regular @ kernel.T)[:, :, None])
    l, _, rt = np.linalg.svd(kernel * ratio, full_matrices=False)
    turn = l @ rt
    turn = _plane((turn @ u[:, :, None])[:, :, 0], v) @ turn
    turn[total[:, 0] == 0] = np.eye(8)
    return turn


def cycle(x, start, n):
    return x.reshape(2 ** (start % n), -1).T.reshape(-1)


class Dense:
    def __init__(self, n, density=0.5):
        self.n = n
        self.x = np.sqrt(initial(n, density))

    def apply(self, center, left, right, gate_builder):
        start = center - 1 - left
        n = self.n
        block = cycle(self.x, start, n).reshape(2**left, 8, 2**right, -1)
        marginal = np.einsum("ijkm,ijkm->ijk", block, block).ravel()
        gates = gate_builder(marginal)
        x = block.transpose(0, 2, 1, 3).reshape(-1, 8, block.shape[-1])
        out = (gates @ x).reshape(2**left, 2**right, 8, -1)
        self.x = cycle(out.transpose(0, 2, 1, 3), -start, n)

    def dense(self):
        return self.x


def step(state, alpha, dt, left, right, method="plane", offset=0):
    n = state.n
    if min(left, right) < 0 or 3 + left + right > n:
        raise ValueError("invalid window")
    k = clock(alpha, dt / 2)

    def build(marginal):
        return rotations(marginal, k, left, right, method)

    for order in (range(n), reversed(range(n))):
        for j in order:
            state.apply((j + offset) % n, left, right, build)
