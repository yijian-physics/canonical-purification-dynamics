"""Contract the exact two-site projected source B* L(X²) from physical-site MPOs."""

from functools import lru_cache
import numpy as np
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action
from ..coherent import _generator_tensor
from ..projected import _COORDS


@lru_cache(None)
def generator_cores(n):
    bulk = _generator_tensor(True)
    cores = (
        [bulk[:2].sum(axis=0, keepdims=True)]
        + [bulk.copy() for _ in range(n - 2)]
        + [bulk[:, :, :, -1:]]
    )
    # Expose linear dependencies in the fixed-bond generator once on each cut.
    for j in reversed(range(1, n)):
        a = cores[j]
        q, r = np.linalg.qr(a.reshape(a.shape[0], -1).T, mode="reduced")
        cores[j] = q.T.reshape(-1, 4, 4, a.shape[-1])
        cores[j - 1] = np.tensordot(cores[j - 1], r.T, axes=(-1, 0))
    for j in range(n - 1):
        a = cores[j]
        u, s, v = np.linalg.svd(a.reshape(-1, a.shape[-1]), full_matrices=False)
        rank = max(1, np.sum(s > s[0] * 1e-14))
        cores[j] = u[:, :rank].reshape(a.shape[0], 4, 4, rank)
        cores[j + 1] = np.tensordot(
            s[:rank, None] * v[:rank], cores[j + 1], axes=(1, 0)
        )
    left = np.array([np.kron(e.reshape(2, 2), np.eye(2)) for e in np.eye(4)])
    return [
        np.einsum("ps,lsmr,ami->lpiar", _COORDS.conj(), w, left, optimize=True)
        for w in cores
    ]


def rhs(space, x):
    """Encode L∘left(X) applied to X. Only structural null singular values of L are dropped."""
    ops = []
    for a, w in zip(x.tensors, generator_cores(x.n)):
        core = np.einsum("lpiar,uaq->lupirq", w, a, optimize=True)
        ops.append(
            core.reshape(w.shape[0] * a.shape[0], 4, 4, w.shape[-1] * a.shape[-1])
        )
    return space.restrict(encode_action(space.frame, ops, x))
