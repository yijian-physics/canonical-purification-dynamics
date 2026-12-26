"""Four-layer contraction of the normalized vectorized density matrix for Z noise."""

import numpy as np


def mps(n):
    d = {16: 14, 32: 16, 64: 18, 128: 22, 256: 26}[n]
    with np.load(f"cpcheck_{n}_{d}.npz") as f:
        return [f[f"arr_{i}"] for i in range(n)]


def calc(a, p):
    n = len(a)
    r = n // 8
    i = (n - r) // 2
    j = i + r
    t = 1 - 2 * p

    def update(e, x, flip):
        l, _, h = x.shape
        a0, a1 = x.transpose(1, 0, 2)

        def step(b, x, y):
            m = b.shape[-1]
            return (y.T @ (b.reshape(-1, m) @ x).reshape(-1, m, h)).transpose(0, 2, 1)

        # e has (one ket, bra, two ket, bra). Trace over site 1, then site 2.
        x0, x1 = (a1, a0) if flip else (a0, a1)
        m = e.reshape(l * l, l, l)
        A = step(m, a0, x0).reshape(l, l, h, h).transpose(2, 3, 0, 1).reshape(h * h, l, l)
        B = step(m, a1, x1).reshape(l, l, h, h).transpose(2, 3, 0, 1).reshape(h * h, l, l)
        return (step(A + (t * t) * B, a0, x0) + step(B + (t * t) * A, a1, x1)).reshape(h, h, h, h)

    e = np.ones((1,) * 4)
    for x in a[:i]:
        e = update(e, x, False)
    L = e
    e = np.ones((1,) * 4)
    for x in reversed(a[j + 1 :]):
        e = update(e, x.transpose(2, 1, 0), False)
    R = e

    def branch(flag):
        e = L
        for k in range(i, j + 1):
            e = update(e, a[k], flag and (k == i or k == j))
        return np.vdot(e, R)

    return branch(True) / branch(False)
