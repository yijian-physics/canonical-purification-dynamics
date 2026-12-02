"""Finite-buffer fitting of the modular image to the signed physical root."""

import numpy as np
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action
from ..projected import _COORDS
from ..vacuum_spatial_tdvp.pump_spatial import pair_ops
from .local_response import environments
from .pump_jump_seed import local_jumps
from .pump_modular import _train, _sum


def fit_modular(gram, cross, basis=None):
    """Solve the normal equation of ||XZ-JX|| on chosen regional operators."""
    if basis is not None:
        lhs = np.stack([(gram @ a).ravel() for a in basis])
        vec = basis.conj().reshape(len(basis), -1)
        metrics = vec @ lhs.T
        rhs = vec @ cross.ravel()
        coeff = np.linalg.lstsq(metrics, rhs, rcond=1e-8)[0]
        return np.einsum("i,ijk->jk", coeff, basis), coeff
    p, u = np.linalg.eigh((gram + gram.conj().T) / 2)
    rhs = u.conj().T @ cross
    valid = p > max(1e-8 * p.max(), np.finfo(float).tiny)
    return u[:, valid] @ (rhs[valid] / p[valid, None]), None


def signed_window(x, left, right, left_parity, start, width, jumps):
    """Return the conditional Gram matrix and the signed cross for each jump.

    A fermionic odd operator has the same Jordan-Wigner prefix on both
    physical rails. A generic spin operator uses the ordinary left environment.
    """
    block = x.tensors[start]
    for j in range(start + 1, start + width):
        block = np.tensordot(block, x.tensors[j], axes=(-1, 0))
    shape = (block.shape[0],) + (2, 2) * width + (block.shape[-1],)
    order = [0, *range(1, 2 * width + 1, 2), *range(2, 2 * width + 1, 2), 2 * width + 1]
    a = (
        block.reshape(shape)
        .transpose(order)
        .reshape(block.shape[0], 2**width, 2**width, block.shape[-1])
    )
    env = np.einsum(
        "ab,bqjs,sr->aqjr", left[start], a, right[start + width], optimize=True
    )
    gram = np.einsum("apir,apjr->ij", a.conj(), env, optimize=True)
    if left_parity is not left:
        env = np.einsum(
            "ab,bqjs,sr->aqjr",
            left_parity[start],
            a,
            right[start + width],
            optimize=True,
        )
    cross = [
        np.einsum("apir,pq,aqjr->ij", a.conj(), jump, env, optimize=True)
        for jump in jumps
    ]
    return gram, cross


def signed_seed(x, space, gamma, radius, full=False):
    left, right = environments(x)
    odd = [np.ones((1, 1))]
    for a in x.tensors:
        odd.append(
            sum(
                sign * a[:, p, :].conj().T @ odd[-1] @ a[:, p, :]
                for p, sign in enumerate((1.0, -1.0, -1.0, 1.0))
            )
        )
    windows = {}
    for j in range(x.n):
        for length, rate in ((1, gamma), (2, 1.0)):
            if j + length <= x.n and rate:
                start, stop = max(0, j - radius), min(x.n, j + length + radius)
                windows.setdefault((start, stop), []).append((j - start, length, rate))
    coeff = np.zeros((x.n, x.n))
    terms = []
    for (start, stop), sources in windows.items():
        width = stop - start
        basis = local_jumps(width)
        jumps = [sum(basis[j : j + length]) for j, length, rate in sources]
        gram, cross = signed_window(x, left, right, odd, start, width, jumps)
        if full:
            rotation = np.zeros((4**width, 4**width), complex)
        for jump, target, (j, length, rate) in zip(jumps, cross, sources):
            z, local = fit_modular(gram, target, None if full else basis)
            if full:
                raw = np.kron(jump, z.conj()) + np.kron(z, jump.conj())
                rotation += (rate / 4) * (raw - raw.conj().T)
            else:
                coeff[start + j : start + j + length, start:stop] += (
                    rate / 2
                ) * local.real
        if full:
            terms.append((start, True, _train(rotation, width)))
    if full:
        return encode_action(space.frame, list(_sum(x.n, terms)), x).real
    coeff = (coeff + coeff.T) / 2
    ops = [
        np.einsum("ps,lsir->lpir", _COORDS.conj(), w, optimize=True)
        for w in pair_ops(x.n, coeff)
    ]
    return encode_action(space.frame, ops, x).real


def product_gram(x, words):
    """Gram and cross matrices for X J_a and J_a X with general product words."""
    m = len(words)
    gram = np.ones((m, m, 1, 1), complex)
    cross = gram.copy()
    for site, a in enumerate(x.tensors):
        shaped = a.reshape(a.shape[0], 2, 2, a.shape[-1])
        left = np.einsum(
            "ikp,apqb->iakqb", words[:, site], shaped, optimize=True
        ).reshape((m,) + a.shape)
        right = np.einsum(
            "apqb,iqk->iapkb", shaped, words[:, site], optimize=True
        ).reshape((m,) + a.shape)

        def transfer(env, target):
            out = 0.0
            for p in range(4):
                lhs = right[:, None, :, p, :].conj().swapaxes(-1, -2)
                out = out + (lhs @ env) @ target[None, :, :, p, :]
            return out

        gram, cross = transfer(gram, right), transfer(cross, left)
    return gram[:, :, 0, 0], cross[:, :, 0, 0]


def fit_jump_rotations(x, words, channels):
    """Fit signed modular rotations of supplied jump operators on product words.

    Each channel supplies its complex coefficients in the word basis and a
    list of basis indices allowed in its modular image. The returned Hermitian
    coefficient matrix encodes the physical map summed over all jumps.
    """
    gram, cross = product_gram(x, words)
    coeff = np.zeros(gram.shape, complex)
    for weights, indices in channels:
        selected = np.asarray(indices, dtype=int)
        rhs = cross[selected] @ weights
        z = np.linalg.lstsq(gram[np.ix_(selected, selected)], rhs, rcond=1e-8)[0]
        coeff[:, selected] += np.outer(weights, z.conj()) / 2
    return (coeff + coeff.conj().T) / 2


def encode_word_rotation(x, space, words, coeff):
    """Direct matrix-free action for a general product-word jump dictionary."""
    out = np.zeros(space.dimension)
    for a, b in zip(*np.nonzero(coeff)):
        scale = coeff[a, b]
        plain = [np.kron(wa, wb.conj()) for wa, wb in zip(words[a], words[b])]
        for adj, factor in ((False, scale), (True, -scale.conjugate())):
            ops = [
                (_COORDS.conj() @ (v.conj().T if adj else v)).reshape(1, 4, 4, 1)
                for v in plain
            ]
            ops[0] = factor * ops[0]
            out += encode_action(space.frame, ops, x).real
    return out


def word_seed(x, space, gamma, radius):
    n = x.n
    words = np.tile(np.eye(2), (n, n, 1, 1))
    for j in range(n):
        words[j, :j] = np.diag([1.0, -1.0])
        words[j, j] = np.array([[0.0, 0.0], [1.0, 0.0]])
    channels = []
    for j in range(n):
        for length, rate in ((1, gamma), (2, 1.0)):
            if j + length > n or not rate:
                continue
            weights = np.zeros(n)
            weights[j : j + length] = np.sqrt(rate)
            selected = range(max(0, j - radius), min(n, j + length + radius))
            channels.append((weights, selected))
    coeff = fit_jump_rotations(x, words, channels).real
    ops = [
        np.einsum("ps,lsir->lpir", _COORDS.conj(), w, optimize=True)
        for w in pair_ops(n, (coeff + coeff.T) / 2)
    ]
    return encode_action(space.frame, ops, x).real
