"""Two-site real tangent diagonal by three-leg contractions only."""

import numpy as np

from ..projected import _LEFT


def _tile(prefix, q, op):
    t = np.tensordot(prefix, q, axes=(2, 0))
    return np.tensordot(t, op, axes=((1, 2), (0, 2)))


def _next(prefix, q, op):
    q = q.real
    t = _tile(prefix, q, op)
    return np.tensordot(q, t, axes=((0, 1), (0, 2))).transpose(0, 2, 1)


def diagonal(space, x):
    """Exact diagonal 2 tr(Y B_i²) of the projected anticommutator."""
    frame = space.frame
    assert frame.width == 2
    ops = [np.einsum("asb,ist->aitb", a, _LEFT) for a in x.tensors]
    e = np.ones((1, 1, 1))
    suffix = [None] * len(ops)
    for j in range(len(ops) - 1, 0, -1):
        suffix[j] = np.einsum("xax->xa", e).copy()
        if j > 1:
            e = _next(e, frame.right.tensors[j].transpose(2, 1, 0), ops[j].transpose(3, 1, 2, 0))
    pre = np.ones((1, 1, 1))
    diag = np.empty(space.dimension)
    for j, basis in enumerate(frame.complements):
        q = basis.real.reshape(len(pre), 4, -1)
        if q.shape[-1]:
            lhs = np.einsum("aix,axij->xj", q, _tile(pre, q, ops[j]))
            vals = 2 * (lhs @ ops[j + 1][:, 0, 0, :] @ suffix[j + 1].T).real
            diag[frame.offsets[j] : frame.offsets[j + 1]] = np.broadcast_to(
                vals[:, None, :], (vals.shape[0], 4, vals.shape[1])
            ).ravel()
        if j < len(ops) - 2:
            pre = _next(pre, frame.left.tensors[j], ops[j])
    return diag
