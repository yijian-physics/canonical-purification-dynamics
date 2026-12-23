"""Bounded panel contractions for a context with expensive open density legs."""

import numpy as np
from .spatial import Chain


def product(cores):
    if len(cores) == 1:
        return cores[0]
    # Choose an association from scalar contraction counts, without changing any cuts.
    work = {}

    def cost(i, j):
        if (i, j) not in work:
            work[i, j] = (
                min(
                    (
                        cost(i, k)[0]
                        + cost(k, j)[0]
                        + len(cores[i]) * len(cores[k]) * cores[j - 1].shape[-1] * 4 ** (j - i),
                        k,
                    )
                    for k in range(i + 1, j)
                )
                if j - i > 1
                else (0, None)
            )
        return work[i, j]

    def contract(i, j):
        k = cost(i, j)[1]
        if k is None:
            return cores[i]
        a, b = contract(i, k), contract(k, j)
        if len(a) * 4 ** (j - i) * b.shape[-1] > 16000000:
            raise MemoryError("panel")
        return (a.reshape(-1, len(b)) @ b.reshape(len(b), -1)).reshape(len(a), -1, b.shape[-1])

    return contract(0, len(cores))


def gram(x, w):
    h = (
        x.reshape(len(x), *([2] * (2 * w)), -1)
        .transpose(*range(1, 2 * w, 2), 0, *range(2, 2 * w + 1, 2), 2 * w + 1)
        .reshape(2**w, -1)
    )
    return h @ h.conj().T


def panels(y, sites):
    # Work with open boundary indices. No diagonalization beyond the context.
    n = len(y)
    start = sites[0]
    w = len(sites)
    if start + w <= n:
        c = Chain(y)
        c.move(start, w)
        return gram(product(c.y[start : start + w]), w)
    # Wrapping context. Sum the exterior in slices. Split each exterior into two panels,
    # each at most w sites. Exterior pair indices are contracted only with themselves.
    a = n - start
    b = w - a
    cut = min(start, max(b, n // 2))
    if n > 2 * w or not b <= cut <= start:
        raise MemoryError("panels unavailable")
    l, r = product(y[:cut]), product(y[cut:])
    l = l.reshape(4**b, -1, r.shape[0])
    r = r.reshape(r.shape[0], -1, 4**a)
    # Contract one exterior panel at a time, never assembling a full physical matrix.
    dim = 4**w
    if r.shape[1] >= l.shape[1]:
        return sum(
            gram(
                (l.reshape(-1, len(r)) @ r[:, k, :])
                .reshape(4**b, -1, 4**a)
                .transpose(1, 2, 0)
                .reshape(-1, dim, 1),
                w,
            )
            for k in range(r.shape[1])
        )
    return sum(
        gram(
            (l[:, k, :] @ r.reshape(len(r), -1))
            .reshape(4**b, -1, 4**a)
            .transpose(1, 2, 0)
            .reshape(-1, dim, 1),
            w,
        )
        for k in range(l.shape[1])
    )
