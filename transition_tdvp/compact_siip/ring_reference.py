"""Memory-bounded assembly of the independent translation-lumped reference.

The physical model and transition table are the same as in the existing
observer. Only the construction of the sparse matrix is partitioned, by
source orbit. The production TDVP never imports this module.
"""

from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

from ..swssb import _ring_orbits, _transitions


@lru_cache(maxsize=1)
def model(n, alpha, batch_size=4096):
    odd, reps, index, count = _ring_orbits(n)
    blocks = []
    for i in range(0, len(reps), batch_size):
        batch = reps[i : i + batch_size]
        rows, cols, data = [], [], []
        for src, dst, rate in _transitions(n, alpha, batch):
            rows.append(src)
            cols.append(index[dst])
            data.append(np.full(len(src), rate))
        # Assemble the transpose so each rectangular batch owns whole rows.
        blocks.append(
            sparse.coo_matrix(
                (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                shape=(len(batch), len(reps)),
            ).tocsr()
        )
    moves = sparse.vstack(blocks, format="csr")
    gen = (moves - sparse.diags(np.asarray(moves.sum(axis=1)).ravel())).T.tocsc()
    orbit = index[odd]
    return odd, count, orbit, gen


def references(n, alpha, times):
    odd, count, orbit, gen = model(n, alpha)
    mass = count / float(len(odd))
    t = 0.0
    for end in times:
        if end < t:
            raise ValueError("nonchronological observations")
        if end > t:
            mass = expm_multiply((end - t) * gen, mass)
        t = end
        p = np.zeros(2**n)
        p[odd] = (mass / count)[orbit]
        yield p
