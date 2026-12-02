"""Spectral lower bound from local block operators and open virtual paths."""

import numpy as np


def block_gap(x, width=3):
    """Bound lambda_min(sqrt(d)X) using operator norms over disjoint blocks.

    Expand by first and last nonidentity block. Single active block terms
    live on disjoint factors so their lowest eigenvalues add. Multi-block
    terms use a product of spectral norms along each open virtual path.
    """
    blocks, means = [], []
    for start in range(0, x.n, width):
        sites = min(width, x.n - start)
        a = x.tensors[start] * np.sqrt(2.0)
        for b in x.tensors[start + 1 : start + sites]:
            a = np.tensordot(a, b * np.sqrt(2.0), axes=([-1], [0]))
        d = 1 << sites
        perm = (
            [0, 2 * sites + 1]
            + list(range(1, 2 * sites + 1, 2))
            + list(range(2, 2 * sites + 1, 2))
        )
        op = a.reshape(a.shape[0], *([2] * (2 * sites)), a.shape[-1]).transpose(perm)
        op = op.reshape(a.shape[0], a.shape[-1], d, d)
        blocks.append(op)
        means.append(np.trace(op, axis1=-2, axis2=-1) / d)
    rights = [np.ones(1)]
    for mean in reversed(means):
        rights.append(mean @ rights[-1])
    rights.reverse()
    lower = rights[0][0].real
    left = np.ones(1)
    active_norm = np.zeros(1)
    for i, (op, mean) in enumerate(zip(blocks, means)):
        z = op - mean[:, :, None, None] * np.eye(op.shape[-1])
        tail = np.einsum("abuv,b->auv", z, rights[i + 1])
        single = np.einsum("a,auv->uv", left, tail)
        lower += np.linalg.eigvalsh((single + single.conj().T) / 2)[0]
        lower -= active_norm @ np.linalg.norm(tail, ord=2, axis=(-2, -1))
        head = np.einsum("a,abuv->buv", left, z)
        active_norm = active_norm @ np.linalg.norm(
            op, ord=2, axis=(-2, -1)
        ) + np.linalg.norm(head, ord=2, axis=(-2, -1))
        left = left @ mean
    return float(lower)
