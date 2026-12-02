"""Charge-resolved tensor-train cross interpolation of a diagonal function on the occupied sector."""

import numpy as np
from scipy.linalg import qr
from ..root_only_certified.ring_tt import Train


def values(x, words):
    """Vectorized evaluations on selected words, without constructing the configuration array."""
    words = np.asarray(words, dtype=np.int64)
    rows = np.ones((len(words), 1))
    for j, core in enumerate(x.a):
        bit = ((words >> (x.n - j - 1)) & 1).astype(bool)
        nxt = np.empty((len(words), core.shape[-1]))
        for s in (False, True):
            mask = bit == s
            nxt[mask] = rows[mask] @ core[:, int(s), :]
        rows = nxt
    return rows[:, 0]


class SampledTrain:
    """Cache only half-word environments actually requested by cross interpolation."""

    def __init__(self, x):
        self.x = x
        self.offset = x.n // 2
        self.width = x.n - self.offset
        self.left = {}
        self.right = {}

    def half(self, words, right):
        cache = self.right if right else self.left
        unique, back = np.unique(words, return_inverse=True)
        missing = np.array([k for k in unique if int(k) not in cache], dtype=np.int64)
        if len(missing):
            rows = np.ones((len(missing), 1))
            layers = (
                range(self.x.n - 1, self.offset - 1, -1)
                if right
                else range(self.offset)
            )
            for j in layers:
                shift = self.x.n - j - 1 if right else self.offset - j - 1
                bits = (missing >> shift) & 1
                a = self.x.a[j]
                after = np.empty((len(rows), a.shape[0] if right else a.shape[-1]))
                for digit in (0, 1):
                    mask = bits == digit
                    after[mask] = rows[mask] @ (a[:, digit].T if right else a[:, digit])
                rows = after
            cache.update((int(k), v) for k, v in zip(missing, rows))
        return np.asarray([cache[int(k)] for k in unique]), back

    def __call__(self, words):
        left, i = self.half(words >> self.width, False)
        right, j = self.half(words % (1 << self.width), True)
        if len(left) * len(right) <= 2 * len(words):
            return (left @ right.T)[i, j]
        return np.einsum("ij,ij->i", left[i], right[j])


def interpolate(n, cap, sample):
    """Nested suffix samples, rank-revealing local row interpolation and exact odd charge.

    One left sweep constructs an approximation. The caller validates its accuracy with
    the full TT residual or uses it only as a checked SPD preconditioner.
    """
    if n > 62 or cap < 2:
        raise ValueError("Cross word geometry requires n<=62 and cap>=2")
    suffix = [None] * (n + 1)
    suffix[n] = {1: np.array([0], dtype=np.int64)}
    rng = np.random.default_rng(73931)
    for j in range(n - 1, 0, -1):
        ends = {}
        for q in (0, 1):
            v = np.concatenate(
                [
                    ((np.int64(s) << (n - j - 1)) | suffix[j + 1][q ^ s])
                    for s in (0, 1)
                    if q ^ s in suffix[j + 1]
                ]
            )
            size = min(len(v), cap // 2, 1 << (j - 1))
            ends[q] = (
                v
                if len(v) == size
                else v[np.sort(rng.choice(len(v), size=size, replace=False))]
            )
        suffix[j] = ends
    labels = [np.zeros(1, dtype=int)]
    prefixes = np.array([0], dtype=np.int64)
    cores = []
    count = 0
    for j in range(n - 1):
        possible = (prefixes[:, None] * 2 + np.arange(2)).ravel()
        parity = (labels[-1][:, None] ^ np.arange(2)).ravel()
        picks = []
        pieces = []
        newq = []
        for q in (0, 1):
            ix = np.flatnonzero(parity == q)
            if not len(ix):
                continue
            tail = suffix[j + 1][q]
            words = (possible[ix, None] << (n - j - 1)) | tail
            a = sample(words.ravel()).reshape(words.shape)
            count += a.size
            u, s, _ = np.linalg.svd(a, full_matrices=False)
            rank = min(
                cap // 2, max(1, np.count_nonzero(s > max(1e-300, 2e-13 * s[0])))
            )
            u = u[:, :rank]
            piv = qr(u.T, pivoting=True, mode="economic")[2][:rank]
            interpolation = np.linalg.solve(u[piv].T, u.T).T
            pieces.append((ix, interpolation))
            picks.extend(possible[ix[piv]])
            newq.extend([q] * rank)
        total = len(newq)
        core = np.zeros((len(possible), total))
        off = 0
        for ix, a in pieces:
            end = off + a.shape[1]
            core[ix, off:end] = a
            off = end
        cores.append(core.reshape(-1, 2, total))
        labels.append(np.asarray(newq))
        prefixes = np.asarray(picks, dtype=np.int64)
    possible = (2 * prefixes[:, None] + np.arange(2)).ravel()
    mask = (labels[-1][:, None] ^ np.arange(2)).ravel() == 1
    values_last = np.zeros(len(possible))
    values_last[mask] = sample(possible[mask])
    count += mask.sum()
    cores.append(values_last.reshape(-1, 2, 1))
    return Train(cores, labels + [np.ones(1, dtype=int)]), int(count)
