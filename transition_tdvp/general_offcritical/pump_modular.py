"""Modular jump rotation for a positive local root and a single physical jump."""

import numpy as np
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action
from ..projected import _COORDS
from .local_response import environments, marginal
from .pump_jump_seed import local_jumps


def lift(rho, jump):
    """Return Z and the anti-Hermitian commutator correcting the rotation."""
    eig, u = np.linalg.eigh((rho + rho.conj().T) / 2)
    s = np.sqrt(np.maximum(eig, 0.0))
    j = u.conj().T @ jump @ u
    z = np.divide(
        j * s[None, :],
        s[:, None],
        out=np.zeros_like(j),
        where=s[:, None] > 1e-7 * s.max(),
    )
    sums = s[:, None] + s[None, :]
    contrast = np.divide(
        s[:, None] - s[None, :], sums, out=np.zeros_like(sums), where=sums > 1e-12
    )
    anti = contrast * (z @ z.conj().T + j.conj().T @ j) / 4
    return u @ z @ u.conj().T, u @ anti @ u.conj().T


def _train(superop, width):
    a = superop.reshape((2,) * (4 * width))
    axes = [j + k * width for j in range(width) for k in range(4)]
    a = a.transpose(axes).reshape((16,) * width)
    left = 1
    cores = []
    for i in range(width - 1):
        u, s, v = np.linalg.svd(a.reshape(left * 16, -1), full_matrices=False)
        rank = max(1, int(np.sum(s > 1e-9 * max(s[0], 1e-10))))
        cores.append(u[:, :rank].reshape(left, 4, 4, rank))
        a = s[:rank, None] * v[:rank]
        left = rank
    return cores + [a.reshape(left, 4, 4, 1)]


def _sum(n, terms):
    widths = [3] * (n + 1)
    entries = [[] for _ in range(n)]
    for start, odd, cores in terms:
        left = slice(int(odd), int(odd) + 1)
        for i, a in enumerate(cores):
            j = start + i
            if i + 1 == len(cores):
                right = slice(2, 3)
            else:
                right = slice(widths[j + 1], widths[j + 1] + a.shape[-1])
                widths[j + 1] = right.stop
            entries[j].append((left, right, a))
            left = right
    for j in range(n):
        w = np.zeros((widths[j], 4, 4, widths[j + 1]), complex)
        w[0, :, :, 0] = w[2, :, :, 2] = np.eye(4)
        w[1, :, :, 1] = np.diag([1.0, -1.0, -1.0, 1.0])
        for l, r, a in entries[j]:
            w[l, :, :, r] += a
        if j == 0:
            w = w[:2].sum(axis=0, keepdims=True)
        if j == n - 1:
            w = w[:, :, :, 2:3]
        yield np.einsum("ps,lsir->lpir", _COORDS.conj(), w, optimize=True)


def modular_seed(x, space, gamma, radius):
    left, right = environments(x)
    windows = {}
    for j in range(x.n):
        for length, rate in ((1, gamma), (2, 1.0)):
            if j + length <= x.n and rate:
                start, stop = max(0, j - radius), min(x.n, j + length + radius)
                windows.setdefault((start, stop), []).append((j - start, length, rate))
    terms = []
    for (start, stop), sources in windows.items():
        w = stop - start
        rho = marginal(x, left, right, start, w)
        ops = local_jumps(w)
        rot = np.zeros((4**w,) * 2, complex)
        anti = np.zeros_like(rho)
        for j, length, rate in sources:
            jump = sum(ops[j : j + length])
            z, a = lift(rho, jump)
            one = np.kron(jump, z.conj()) + np.kron(z, jump.conj())
            rot += rate * (one - one.conj().T) / 4
            anti += rate * a
        comm = np.kron(anti, np.eye(2**w)) - np.kron(np.eye(2**w), anti.T)
        terms.extend(((start, True, _train(rot, w)), (start, False, _train(comm, w))))
    return encode_action(space.frame, list(_sum(x.n, terms)), x).real
