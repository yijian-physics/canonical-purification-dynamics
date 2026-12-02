"""Marginal logarithmic-derivative guess for a Hermitian spatial root.

All inputs are a current root and a generator MPO in physical coordinates.
One- and two-site marginal contractions never propagate an auxiliary state.
"""

import numpy as np
from factor_tdvp.tangent_solver import mpo
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action
from ..projected import _COORDS, _LEFT, _transform


def _advance(prefix, w, a):
    # Keep the physical output open and all other local indices contracted.
    temp = np.einsum("...la,air->...lir", prefix, a, optimize=True)
    return np.einsum("...lir,lqim->...qmr", temp, w, optimize=True)


def marginals(rho, operators):
    """All singleton and neighboring-pair marginals of W(rho)."""
    n = len(operators)
    suffix = [None] * (n + 1)
    suffix[-1] = np.ones((1, 1))
    for j in reversed(range(n)):
        w, a = operators[j], rho.tensors[j]
        suffix[j] = np.einsum(
            "lim,air,mr->la", w[:, 0] + w[:, 3], a, suffix[j + 1], optimize=True
        )
    one, two = [], []
    left = np.ones((1, 1))
    previous = None
    for j, (w, a) in enumerate(zip(operators, rho.tensors)):
        local = _advance(left, w, a)
        one.append(np.einsum("qmr,mr->q", local, suffix[j + 1]).reshape(2, 2))
        if previous is not None:
            local_pair = _advance(previous, w, a)
            pair = np.einsum("pqmr,mr->pq", local_pair, suffix[j + 1])
            two.append(pair.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4))
        left = local[0] + local[3]
        previous = local
    return one, two


def _log_slope(rho, dotrho):
    # Find F with {sqrt(rho),F}=dotrho, then A with {A,sqrt(rho)}/2=F.
    p, u = np.linalg.eigh((rho + rho.conj().T) / 2)
    root = np.sqrt(np.maximum(p, 0))
    sums = root[:, None] + root
    rhs = u.conj().T @ ((dotrho + dotrho.conj().T) / 2) @ u
    score = np.divide(
        2 * rhs, sums**2, out=np.zeros_like(rhs), where=sums**2 > 1e-12 * p.max()
    )
    return u @ score @ u.conj().T


def local_seed(x, space, operators):
    rho = mpo.multiply(x, x)
    identity = np.eye(4).reshape(1, 4, 4, 1)
    rho1, rho2 = marginals(rho, [identity] * x.n)
    dot1, dot2 = marginals(rho, operators)
    pairs = [_log_slope(r, d) for r, d in zip(rho2, dot2)]
    # Embed all two-site operators in one exact sum MPO of bond six.
    cores = [np.zeros((6, 4, 6), complex) for _ in range(x.n)]
    for j, a in enumerate(cores):
        a[0, :, 0] = a[-1, :, -1] = [1, 0, 0, 1]
        if 0 < j < x.n - 1:
            a[0, :, -1] = -_log_slope(rho1[j], dot1[j]).reshape(4)
    for j, pair in enumerate(pairs):
        coeff = pair.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
        cores[j][0, :, 1:5] = np.eye(4)
        cores[j + 1][1:5, :, -1] = coeff
    cores[0] = cores[0][:1]
    cores[-1] = cores[-1][:, :, -1:]
    left = [np.einsum("asb,ist->aitb", a, _LEFT) for a in cores]
    return encode_action(space.frame, left, _transform(x, _COORDS.conj())).real


def _rotation(rho, dotrho):
    vals, u = np.linalg.eigh((rho + rho.conj().T) / 2)
    root = np.sqrt(np.maximum(vals, 0))
    sums = root[:, None] + root
    rhs = u.conj().T @ ((dotrho + dotrho.conj().T) / 2) @ u
    rate = np.divide(rhs, sums, out=np.zeros_like(rhs), where=sums > 1e-10)
    width = 1 if len(root) == 2 else 2
    axes = [k for j in range(width) for k in (j, width + j)]

    def interleave(a):
        return a.reshape((2,) * (2 * width)).transpose(axes).ravel()

    y = interleave((u * root) @ u.conj().T)
    f = interleave(u @ rate @ u.conj().T)
    return np.outer(f, y.conj()) - np.outer(y, f.conj())


def rotation_seed(x, space, operators, fermion=True):
    rho = mpo.multiply(x, x)
    rho1, rho2 = marginals(rho, [np.eye(4).reshape(1, 4, 4, 1)] * x.n)
    dot1, dot2 = marginals(rho, operators)
    pairs = [_rotation(r, d) for r, d in zip(rho2, dot2)]
    # The incoming fermionic rail of an odd left/right map conjugates the
    # preceding physical sites by parity. Even maps have identity prefixes.
    parity = np.diag([1.0, -1.0, -1.0, 1.0]) if fermion else np.eye(4)
    odd = (np.arange(4) // 2)[:, None] ^ (np.arange(4) // 2)[None, :]
    parts = []
    for g in pairs:
        g = g.reshape(4, 4, 4, 4).transpose(0, 2, 1, 3).reshape(16, 16)
        blocks = []
        for q in (0, 1):
            masked = g * ((odd.ravel()[:, None] ^ odd.ravel()[None, :]) == q)
            u, s, v = np.linalg.svd(masked, full_matrices=False)
            k = np.count_nonzero(s > 1e-12 * max(1.0, s[0]))
            blocks.append(
                (u[:, :k].reshape(4, 4, k), (s[:k, None] * v[:k]).reshape(k, 4, 4))
            )
        parts.append(blocks)
    ops = []
    for j in range(x.n):
        left = sum(z[1].shape[0] for z in parts[j - 1]) if j else 0
        right = sum(z[1].shape[0] for z in parts[j]) if j + 1 < x.n else 0
        w = np.zeros((3 + left, 4, 4, 3 + right), complex)
        w[0, :, :, 0] = w[2, :, :, 2] = np.eye(4)
        w[1, :, :, 1] = parity
        if 0 < j < x.n - 1:
            g = _rotation(rho1[j], dot1[j])
            for q in (0, 1):
                w[q, :, :, 2] -= g * (odd == q)
        if j + 1 < x.n:
            k = 3
            for q, (first, second) in enumerate(parts[j]):
                m = first.shape[-1]
                w[q, :, :, k : k + m] = first
                k += m
        if j:
            k = 3
            for first, second in parts[j - 1]:
                m = second.shape[0]
                w[k : k + m, :, :, 2] = second
                k += m
        if j == 0:
            w = w[:2].sum(axis=0, keepdims=True)
        if j + 1 == x.n:
            w = w[:, :, :, 2:3]
        ops.append(np.einsum("ps,lsir->lpir", _COORDS.conj(), w, optimize=True))
    return encode_action(space.frame, ops, x).real
