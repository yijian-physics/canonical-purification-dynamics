"""Canonical updates of a list of paired MPO cores. Geometry may wrap the ring."""

import time
import numpy as np
from scipy.linalg import svd, qr


def peak(y):
    return max(a.shape[-1] for a in y)


def left(y, k):
    a, b = y[k : k + 2]
    q, r = qr(a.reshape(-1, a.shape[2]), mode="economic", check_finite=False)
    y[k] = q.reshape(len(a), 4, -1)
    y[k + 1] = (r @ b.reshape(len(b), -1)).reshape(len(r), 4, -1)


def right(y, k):
    a, b = y[k - 1 : k + 1]
    q, r = qr(b.reshape(len(b), -1).T, mode="economic", check_finite=False)
    y[k] = q.T.reshape(-1, 4, b.shape[2])
    y[k - 1] = (a.reshape(-1, a.shape[-1]) @ r.T).reshape(len(a), 4, -1)


class Chain:
    def __init__(self, y):
        self.y = list(y)
        self.lo, self.hi = 0, len(y) - 1
        self.peak = peak(y)

    def move(self, i, w):
        j = i + w - 1
        for k in range(self.lo, i):
            left(self.y, k)
        for k in range(self.hi, j, -1):
            right(self.y, k)
        self.lo, self.hi = i, j

    def block(self, i, w):
        self.move(i, w)
        x = self.y[i]
        if len(x) * 4**w * self.y[i + w - 1].shape[-1] > 16000000:
            raise MemoryError("spatial block")
        for b in self.y[i + 1 : i + w]:
            x = (x.reshape(-1, len(b)) @ b.reshape(len(b), -1)).reshape(len(x), -1, b.shape[-1])
        return x

    def split(self, x, i, w, tol):
        discard = 0.0
        for k in range(w - 1):
            a = x.reshape(len(x) * 4, -1)
            if min(a.shape) > 2200 or a.size > 16000000:
                raise MemoryError("cut workspace")
            u, s, v = svd(a, full_matrices=False, check_finite=False)
            r = max(1, len(s) - int(np.sum(np.cumsum(s[::-1] ** 2) <= tol * tol / (w - 1))))
            discard += float(s[r:] @ s[r:])
            self.y[i + k] = u[:, :r].reshape(len(x), 4, r).copy()
            self.peak = max(r, self.peak)
            x = (s[:r, None] * v[:r]).reshape(r, -1, x.shape[-1])
        self.lo = self.hi = i + w - 1
        norm = float(np.linalg.norm(x))
        self.y[self.lo] = x / norm
        return discard, norm - 1

    def swap(self, k, tol):
        x = self.block(k, 2)
        t = x.reshape(len(x), 4, 4, -1).swapaxes(1, 2)
        return self.split(t.reshape(x.shape), k, 2, tol)[0]


def route(n, sites):
    """Slide the shorter end of a wrapping window next to the other end."""
    start = sites[0]
    w = len(sites)
    if tuple(sites) != tuple((start + j) % n for j in range(w)) or w >= n:
        raise ValueError("window")
    if start + w <= n:
        return [], start, tuple(range(w))
    a = n - start
    b = w - a
    if a <= b:
        swaps = [k for j in range(a) for k in range(start + j - 1, b + j - 1, -1)]
        pos = 0
    else:
        swaps = [k for j in reversed(range(b)) for k in range(j, start - b + j)]
        pos = n - w
    return swaps, pos, tuple(range(b, w)) + tuple(range(b))


def apply_gate(y, sites, gate, tol):
    """Apply a doubled-space unitary, supplied as matrix or thin callable."""
    q = Chain(y)
    w = len(sites)
    swaps, i, order = route(len(y), sites)
    tau = tol / np.sqrt(w - 1 + 2 * len(swaps))

    def slide(sequence):
        t = time.perf_counter()
        c = time.process_time()
        weights = [q.swap(k, tau) for k in sequence]
        total = sum(weights)
        shifts.extend(float(np.sqrt(2 * v / (1 + np.sqrt(1 - v)))) for v in weights)
        return total, time.process_time() - c, time.perf_counter() - t

    shifts = []
    d, c, t = slide(swaps)
    x = q.block(i, w)
    a = (
        x.reshape(len(x), *([4] * w), -1)
        .transpose(*[k + 1 for k in order], 0, w + 1)
        .reshape(4**w, -1)
    )
    b = gate(a) if callable(gate) else gate @ a
    z = b.reshape(*([4] * w), len(x), -1).transpose(w, *np.argsort(order), w + 1).reshape(x.shape)
    dropped, normal = q.split(z, i, w, tau * np.sqrt(w - 1))
    e, cc, tt = slide(reversed(swaps))
    return q.y, dict(
        discard=dropped + d + e,
        movement=float(np.hypot(np.sqrt(dropped), normal)),
        movement_bound=float(np.hypot(np.sqrt(dropped), normal)) + sum(shifts),
        normal=normal,
        peak=q.peak,
        swaps=2 * len(swaps),
        swap_discard=d + e,
        routing_cpu=c + cc,
        routing_wall=t + tt,
    )
