"""Direct three-layer contraction of the ring generator into the variation frame."""

import numpy as np

from ..root_only_certified import ring_tt as tt
from .ring_channel import generator


def symmetric_square(x):
    """Scaled density sqrt(D)*x² with one virtual state per unordered same-charge pair."""
    pairs = []
    for charge in x.q:
        left, right = np.triu_indices(len(charge))
        keep = charge[left] == charge[right]
        pairs.append((left[keep], right[keep]))
    cores = []
    for j, a in enumerate(x.a):
        i, l = pairs[j]
        k, m = pairs[j + 1]
        tiles = []
        for t in (0, 1):
            b = a[:, t, :]
            direct = b[np.ix_(i, k)] * b[np.ix_(l, m)]
            exchanged = b[np.ix_(l, k)] * b[np.ix_(i, m)]
            tiles.append(direct + (i != l)[:, None] * exchanged)
        core = np.stack(tiles, axis=1)
        cores.append(core * np.sqrt(2.0) if j else core)
    return tt.Train(cores, [q[i] for q, (i, _) in zip(x.q, pairs)])


def project(frame, op, density):
    """B* [op density], using one input and one output symbol per physical site."""
    rho = density.a
    right = np.ones((1, 1, 1))
    tails = {}
    for j in range(density.n - 1, 0, -1):
        g = op.a[j].reshape(len(op.a[j]), 2, 2, -1)
        contracted = [right @ rho[j][:, i, :].T for i in range(2)]
        tile = np.stack(
            [sum(g[:, o, i, :] @ contracted[i] for i in range(2)) for o in range(2)],
            axis=1,
        )
        tails[j - 1] = tile.transpose(2, 3, 1, 0).reshape(
            tile.shape[2] * tile.shape[3], -1
        )
        if j > 1:
            core = frame.right[j]
            right = (
                core.transpose(0, 2, 1).reshape(len(core), -1)
                @ tile.reshape(tile.shape[0] * 2, -1)
            ).reshape(len(core), tile.shape[2], tile.shape[3])
    left = np.ones((1, 1, 1))
    result = np.empty(frame.dimension)
    for j, Q in enumerate(frame.Q):
        g = op.a[j].reshape(len(op.a[j]), 2, 2, -1)
        contracted = [left @ rho[j][:, i, :] for i in range(2)]
        tile = np.stack(
            [sum(g[:, o, i, :].T @ contracted[i] for i in range(2)) for o in range(2)],
            axis=1,
        )
        flat = tile.reshape(tile.shape[0] * 2, -1)
        if Q.shape[1]:
            local = (Q.T @ flat) @ tails[j]
            result[frame.offsets[j] : frame.offsets[j + 1]] = local.ravel()[
                frame.indices[j]
            ]
        if j < density.n - 2:
            a = frame.x.a[j].reshape(flat.shape[0], -1)
            left = (a.T @ flat).reshape(a.shape[1], tile.shape[2], tile.shape[3])
    return result


def rhs(frame, x, alpha, work):
    initial = symmetric_square(x)
    rho, loss = tt.rounded(initial, work)
    op = generator(x.n, alpha)
    b = project(frame, op, rho)
    radius = x.n * (1 + alpha + (1 - alpha) * np.sqrt(2.0)) * loss
    return b, float(radius), max(initial.bond, rho.bond, op.bond)
