"""Split the exchange-even spin sector by reversal to limit dense observer memory."""

import numpy as np


def side(train):
    a = np.ones((1, 1))
    for g in train:
        a = (a @ g[:, :9, :].reshape(len(g), -1)).reshape(-1, g.shape[-1])
    m = len(train)
    p = [*range(0, 2 * m, 2), *range(1, 2 * m, 2), 2 * m]
    return a.reshape((3,) * (2 * m) + (-1,)).transpose(p).reshape(3**m, 3**m, -1)


def parity(y, sign):
    """The reversible cell-word index maps a,b to reverse(b),reverse(a)."""
    m = len(y) // 2
    assert sign in (-1, 1) and 2 * m == len(y)
    n = 3**m
    left = side(y[:m])
    right = side([g.transpose(2, 1, 0) for g in reversed(y[m:])])
    rev = np.arange(n).reshape((3,) * m).T.ravel()
    right = right[rev][:, rev].reshape(n * n, -1).T.copy()
    size = n * n
    indices = np.arange(size)
    perm = rev[indices % n] * n + rev[indices // n]
    keep = indices <= perm if sign == 1 else indices < perm
    a = indices[keep]
    b = perm[keep]
    wt = np.where(a == b, 0.5, 1 / np.sqrt(2.0))
    row = np.empty(size, dtype=int)
    row[a] = row[b] = np.arange(len(a))
    coeff = np.zeros(size)
    coeff[a] = 1 / np.sqrt(2.0)
    coeff[b] = sign / np.sqrt(2.0)
    if sign == 1:
        coeff[a[a == b]] = 1.0
    out = np.zeros((len(a), len(a)), complex)
    for j, l in enumerate(left):
        raw = (l @ right).reshape(n, n, n).transpose(1, 0, 2).reshape(n, -1)
        columns = (raw[:, a] + sign * raw[:, b]) * wt[None, :]
        rows = indices[n * j : n * (j + 1)]
        rows = rows[coeff[rows] != 0]
        # Separate updates even when two rows represent the same orbit.
        for i in rows:
            out[row[i]] += coeff[i] * columns[i % n]
    return out
