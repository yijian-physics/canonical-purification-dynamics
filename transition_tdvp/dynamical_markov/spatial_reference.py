"""Offline V=0 principal-root observer for partially reconstructed bath layers.

Only the observer uses the dual dimer representation. Neither the tensors nor
the resulting overlaps are inputs to an opening, update or step controller.
"""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from ..compact_siip.tensor import distance
from .reference import F, _check, dimer, root

# Interleaved physical matrix indices (row, column) on the XOR isometry.
_bits = np.arange(4)
_copy = ((_bits[:, None, None] ^ _bits[None, :, None]) == _bits[None, None, :]).astype(complex)
_copy.flags.writeable = False


@lru_cache(maxsize=64)
def _spin_pair(t):
    return dimer(t, False)


@lru_cache(maxsize=256)
def _pair_core(t, p):
    a = _spin_pair(t)
    y = root((1.0 - p) * a + p * (F @ a @ F))
    pairs = y.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    core = _copy * pairs[:, None, :]
    core.flags.writeable = False
    return core


def prefix_root(n, t, completed=0, u=0.0, flipped=False):
    """Physical principal root as read-only (left,4,right) MPO cores.

    The first completed baths have their exact endpoint probability 1-exp(-t).
    The next bath has exposure u under Ad_W - id and an optional W conjugation.
    Use u=inf to score that bath against exact half mixing. All subsequent
    baths have zero exposure. Calling with no bath arguments gives the spin-only
    target and completed=(n-1)//2 gives the full physical target.
    """
    _check(n, t)
    m = (n - 1) // 2
    if not isinstance(completed, (int, np.integer)) or not 0 <= completed <= m:
        raise ValueError("invalid number of completed bath channels")
    if not u >= 0 or (completed == m and (u != 0 or flipped)):
        raise ValueError("invalid current bath exposure or conjugation")
    cores = [_copy] * n
    cores[0], cores[-1] = _copy[:1], _copy[:, :, :1]
    if completed:
        cores[1 : 2 * completed : 2] = [_pair_core(t, -np.expm1(-t))] * completed
    if completed < m:
        p = -0.5 * np.expm1(-2 * u)
        cores[2 * completed + 1] = _pair_core(t, 1.0 - p if flipped else p)
        cores[2 * completed + 3 :: 2] = [_pair_core(t, 0.0)] * (m - completed - 1)
    return cores


def chain_overlap(A, B):
    """Complex Hilbert-Schmidt overlap Tr(A† B) on two physical MPO core lists."""
    if not A or len(A) != len(B):
        raise ValueError("expected two chains of equal positive length")
    env = np.ones((1, 1))
    for a, b in zip(A, B):
        right = env @ b.reshape(len(b), -1)
        env = a.reshape(-1, a.shape[-1]).conj().T @ right.reshape(-1, b.shape[-1])
    return complex(env.item())


def chain_distance(A, B):
    """Signed Frobenius error via QR, avoiding cancellation near coincident roots."""
    if not A or len(A) != len(B):
        raise ValueError("expected two chains of equal positive length")
    return distance(SimpleNamespace(n=len(A), tensors=A), SimpleNamespace(n=len(B), tensors=B))
