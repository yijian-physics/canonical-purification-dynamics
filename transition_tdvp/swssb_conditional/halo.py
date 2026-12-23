"""Fit the free orthogonal complement using two exterior preview sites."""

import numpy as np
from .lift import PARITY, rotations


def halo_rotations(joint, channel, left, right, halo_left, halo_right):
    """The gate fixes B and Q and maps the marginal roots exactly.

    Preview symbols are training columns, never controls or changed sites.
    Among proper rotations preserving the required map, use an oriented
    Procrustes fit to the preview marginal, regularized toward the plane turn.
    """
    a = np.asarray(joint).reshape(
        1 << halo_left, 1 << left, 8, 1 << right, 1 << halo_right
    )
    p = a.transpose(1, 3, 2, 0, 4).reshape(1 << (left + right), 8, -1)
    marginal = p.sum(axis=-1)
    original = rotations(
        marginal.reshape(1 << left, 1 << right, 8).transpose(0, 2, 1),
        channel,
        left,
        right,
    )
    target = channel @ p
    x, y = np.sqrt(p), np.sqrt(np.maximum(target, 0))
    result = original.copy()
    for q in (0, 1):
        ix = np.flatnonzero(PARITY == q)
        a = np.sqrt(marginal[:, ix])
        norm = np.linalg.norm(a, axis=1)
        a /= np.where(norm > 0, norm, 1)[:, None]
        v = a.copy()
        v[:, 0] += 1.0
        # Columns 1..3 form an orthonormal basis perpendicular to a.
        basis = (
            np.eye(4)[None, :, 1:]
            - 2 * v[:, :, None] * v[:, None, 1:] / (v * v).sum(axis=1)[:, None, None]
        )
        turn = original[:, ix[:, None], ix]
        frame = turn @ basis
        start = basis.swapaxes(1, 2) @ x[:, ix, :]
        end = frame.swapaxes(1, 2) @ y[:, ix, :]
        cross = end @ start.swapaxes(1, 2)
        cross += 1e-11 * norm[:, None, None] ** 2 * np.eye(3)
        u, _, vh = np.linalg.svd(cross)
        u[:, :, -1] *= np.linalg.det(u @ vh)[:, None]
        result[:, ix[:, None], ix] += (
            frame @ (u @ vh - np.eye(3)) @ basis.swapaxes(1, 2)
        )
    return result
