"""Disjoint two-site product metric from the *current* numerical root."""

from copy import copy
import numpy as np
from ..projected import _COORDS
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action


def pair_maps(x):
    """Untruncated local W_g(.)W_g actions, grouping (0,1), (2,3), ..."""
    cores = x.tensors
    left = [np.ones((1, 1), complex)]
    right = [None] * (x.n + 1)
    right[-1] = left[0]
    for a in cores:
        left.append(np.einsum("ab,asr,bsu->ru", left[-1], a, a.conj(), optimize=True))
    for j in reversed(range(x.n)):
        a = cores[j]
        right[j] = np.einsum("asr,bsu,ru->ab", a, a.conj(), right[j + 1], optimize=True)
    maps = []
    for j in range(0, x.n, 2):
        width = min(2, x.n - j)
        a = cores[j]
        if width == 2:
            a = np.tensordot(a, cores[j + 1], axes=(-1, 0))
            a = a.reshape(a.shape[0], 2, 2, 2, 2, a.shape[-1]).transpose(
                0, 1, 3, 2, 4, 5
            )
        d = 2**width
        a = a.reshape(a.shape[0], d, d, a.shape[-1])
        rho = np.einsum(
            "ab,apkr,bqku,ru->pq", left[j], a, a.conj(), right[j + width], optimize=True
        )
        rho = (rho + rho.conj().T) / (2 * np.trace(rho).real)
        values, vectors = np.linalg.eigh(rho)
        scale = np.maximum(values, 1e-12) ** (-0.25)
        w = (vectors * (scale / scale.max())) @ vectors.conj().T
        full = np.kron(w, w.T)
        if width == 2:
            order = np.arange(16).reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).ravel()
            full = full[np.ix_(order, order)]
        maps.append(full)
    return maps


def pauli_ops(maps):
    cores = []
    for a in maps:
        if len(a) == 4:
            cores.append((_COORDS.conj() @ a @ _COORDS.T).reshape(1, 4, 4, 1))
        else:
            c = np.kron(_COORDS, _COORDS)
            pair = (
                (c.conj() @ a @ c.T)
                .reshape(4, 4, 4, 4)
                .transpose(0, 2, 1, 3)
                .reshape(16, 16)
            )
            u, s, v = np.linalg.svd(pair, full_matrices=False)
            cores.extend(
                [u.reshape(1, 4, 4, 16), (s[:, None] * v).reshape(16, 4, 4, 1)]
            )
    return cores


def ambient_action(maps, state):
    """No truncation before applying the preconditioner on the Krylov residual."""
    out = copy(state)
    out.tensors = []
    for k, a in enumerate(maps):
        j = 2 * k
        c = state.tensors[j]
        if len(a) == 4:
            out.tensors.append(np.einsum("ij,ajb->aib", a, c))
        else:
            block = np.tensordot(c, state.tensors[j + 1], axes=(-1, 0))
            l, _, _, r = block.shape
            block = np.einsum("ij,ajb->aib", a, block.reshape(l, 16, r)).reshape(
                4 * l, 4 * r
            )
            u, s, v = np.linalg.svd(block, full_matrices=False)
            out.tensors.extend(
                [u.reshape(l, 4, -1), (s[:, None] * v).reshape(-1, 4, r)]
            )
    out.max_bond = out.bond_dimension()
    out.center = state.n - 1
    return out


def projected_action(problem):
    ops = pauli_ops(pair_maps(problem.x))
    f = problem.space.frame
    return lambda v: problem.space.restrict(
        encode_action(f, ops, f.decode(problem.space.lift(v))).real
    )
