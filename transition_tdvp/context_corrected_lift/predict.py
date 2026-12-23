"""Kraus-frame transport of paired amplitudes inside a proper interval."""

import numpy as np


def adj(a):
    return a.swapaxes(-2, -1).conj()


def matrices(x, k):
    l, _, r = x.shape
    return (
        x.reshape(l, *([2, 2] * k), r)
        .transpose([0, 2 * k + 1, *range(1, 2 * k + 1, 2), *range(2, 2 * k + 1, 2)])
        .reshape(l * r, 2**k, 2**k)
    )


def paired(b, x, k):
    l, _, r = x.shape
    return (
        b.reshape(l, r, *([2, 2] * k))
        .transpose([0, *[i + j for i in range(2, 2 + k) for j in (0, k)], 1])
        .reshape(x.shape)
    )


def rows(x, a, w):
    return (
        x.reshape(-1, 4**w, x.shape[2] * 4 ** ((x.shape[1].bit_length() - 1) // 2 - a - w))
        .transpose(1, 0, 2)
        .reshape(4**w, -1)
    )


def frame(H, inv=False):
    s, u = np.linalg.eigh((H + adj(H)) * 0.5)
    ix = s > s[-1] * 2e-14
    return (u[:, ix] * s[ix] ** (-0.5 if inv else 0.5)) @ adj(u[:, ix])


def transport(x, k, K):
    b = matrices(x, k)
    a = (b @ adj(b)).sum(0)
    sigma = sum(g @ a @ adj(g) for g in K)
    c, h = frame(a), frame(sigma, True)
    t = sum(g @ b @ (c @ adj(g) @ h) + (h @ g @ c) @ b @ adj(g) for g in K) * 0.5
    return paired(t, x, k)
