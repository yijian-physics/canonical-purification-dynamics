"""Spatial density observer in Pauli expectation coordinates for uniform screening."""

import numpy as np
from functools import lru_cache
from .direct import apply, local, entropy, start, Op, schedule, grid, TIMES
from .measure import rss

PAULI = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], np.diag([1.0, -1])], complex)


@lru_cache(None)
def gate(kind, prob):
    if kind == "zz":
        o = np.kron(np.kron(PAULI[3], PAULI[0]), PAULI[3])
        w = 3
    elif kind in ("mix", "xx"):
        o = np.kron(PAULI[1], PAULI[1])
        w = 2
    else:
        o = PAULI[1 if kind == "xnoise" else 3]
        w = 1
    p = PAULI
    for _ in range(w - 1):
        p = np.einsum("aij,bkl->abikjl", p, PAULI).reshape(-1, p.shape[1] * 2, p.shape[1] * 2)
    if kind in ("mix", "xnoise", "znoise"):
        z = (1 - prob) * p + prob * (o @ p @ o)
    else:
        u = np.eye(len(o)) * np.cos(prob) - 1j * np.sin(prob) * o
        z = u @ p @ u.conj().T
    return np.ascontiguousarray(
        (p.conj().reshape(len(p), -1) @ z.reshape(len(p), -1).T).real / (2**w)
    )


@lru_cache(None)
def chart(w):
    if w == 1:
        return PAULI.reshape(4, 4).T / 2
    return np.kron(chart(w - 1), chart(1))


def physical(a, w):
    b = a.reshape(1, -1)
    r = w
    while r:
        k = min(r, 3)
        b = (chart(k) @ b.reshape(4 ** (w - r), 4**k, -1)).reshape(1, -1)
        r -= k
    p = list(range(2 * w))
    return b.reshape((2,) * 2 * w).transpose(p[::2] + p[1::2]).reshape(2**w, 2**w)


def join(a, b):
    return (a.reshape(-1, len(b)) @ b.reshape(len(b), -1)).reshape(len(a), -1, b.shape[-1])


class Train:
    def __init__(self, n, tol=1e-11, cap=80, screen=True):
        self.n, self.cap, self.tol = n, cap, tol
        a = np.array([1.0, 0.0, 0.0, 0.4 if screen else 1.0]).reshape(1, 4, 1)
        norm = np.linalg.norm(a)
        self.A = [a / norm for _ in range(n)]
        self.A[0] = self.A[0] * (norm**n)
        self.center = 0
        self.error = 0.0
        self.maxrank = 1

    def move(self, j):
        a = self.A
        while self.center < j:
            i = self.center
            x = a[i]
            q, r = np.linalg.qr(x.reshape(-1, x.shape[-1]))
            a[i] = q.reshape(len(x), 4, -1)
            a[i + 1] = join(r, a[i + 1])
            self.center += 1
        while self.center > j:
            i = self.center
            x = a[i]
            q, r = np.linalg.qr(x.reshape(len(x), -1).T)
            a[i] = q.T.reshape(-1, 4, x.shape[-1])
            a[i - 1] = join(a[i - 1], r.T)
            self.center -= 1

    def step(self, op):
        j, d = op.j, op.width
        if not j <= self.center < j + d:
            self.move(j if self.center < j else j + d - 1)
        a = self.A[j]
        for b in self.A[j + 1 : j + d]:
            a = join(a, b)
        z = gate(op.kind, op.arg) @ a
        for i in range(j, j + d - 1):
            s = z.shape[-1]
            q, p, v = np.linalg.svd(z.reshape(4 * len(z), -1), full_matrices=False)
            k = min(self.cap, max(1, int(np.count_nonzero(np.cumsum(p[::-1] ** 2) > self.tol**2))))
            self.maxrank = max(self.maxrank, k)
            self.error += np.linalg.norm(p[k:])
            self.A[i] = q[:, :k].reshape(len(z), 4, k)
            z = (p[:k, None] * v[:k]).reshape(k, -1, s)
        self.A[j + d - 1] = z
        self.center = j + d - 1

    def window(self, l, w):
        a = self.A[l]
        for i in range(l - 1, -1, -1):
            a = join(self.A[i][:, 0, :], a)
        b = self.A[l + w - 1]
        for i in range(l + w, self.n):
            b = join(b, self.A[i][:, 0, :])
        for i in range(1, w // 2):
            a = join(a, self.A[l + i])
        for i in range(w - 2, w // 2 - 1, -1):
            b = join(self.A[l + i], b)
        return physical(join(a, b), w)


if __name__ == "__main__":
    import time, sys

    n = int(sys.argv[1])
    v = float(sys.argv[2])
    q = Train(n, float(sys.argv[3]), int(sys.argv[4]))
    t0 = time.monotonic()
    for t, h, c in grid(TIMES, 0.025):
        for op in schedule(n, v, h, True):
            q.step(op)
        print(t, q.maxrank, q.error, round(time.monotonic() - t0, 3), rss(), flush=True)
        if time.monotonic() - t0 > 60:
            break
