"""Physical CMI evaluation for the Bell-sector observer."""

from functools import lru_cache

import numpy as np
from scipy.linalg import hadamard

from ..dynamical_markov.reference import entropy
from ..multilayer_scaling.driven import WIDTHS


@lru_cache(6)
def labels(m):
    words = np.arange(2**m)
    place = sum(((words >> k) & 1) << (2 * k) for k in range(m))
    bank = place[:, None] + 2 * place[None, :]
    bond = bank ^ place[None, :]
    return bank, bond, hadamard(len(words)).astype(complex) / np.sqrt(len(words))


def marginal(a, n, j, w):
    # Within a contiguous window, equal exterior spin values and total even
    # parity force equal bond bits outside the w-1 internal positions.
    left = min(max(0, j - (w - 3) // 2), n - w)
    shift = n - w - left
    bank, x, h = labels(n // 2)
    masks = np.arange(2 ** (w - 1)) << shift
    low = sum(((masks >> (2 * k)) & 1) << k for k in range(n // 2))
    high = sum(((masks >> (2 * k + 1)) & 1) << k for k in range(n // 2))
    word = ((x ^ (x << 1)) >> shift) % (2**w)
    b = np.zeros((2**w, 2**w), complex)
    for parity in np.unique(low ^ high):
        z = a[bank[:, :, None], bank[np.arange(len(bank)) ^ parity, None, :]]
        z = h @ z @ h
        for k in np.flatnonzero((low ^ high) == parity):
            v = z[:, np.arange(len(bank)), np.arange(len(bank)) ^ high[k]]
            col = word ^ ((masks[k] ^ (masks[k] << 1)) >> shift)
            np.add.at(b, (word, col), v)
    assert abs(b.trace() - 1) < 1e-11 and np.linalg.norm(b - b.conj().T) < 1e-11
    return b


def window_data(a, n, j):
    info = {}
    for w in WIDTHS:
        x = marginal(a, n, j, w)
        q = j - min(max(0, j - (w - 3) // 2), n - w)
        t = x.reshape((2,) * (2 * w))
        t = np.trace(t, axis1=q + 2, axis2=q + 2 + w)
        t = np.trace(t, axis1=q, axis2=q + w - 1)
        info[w] = entropy(x) - entropy(t.reshape(2 ** (w - 2), -1))
    return info


def bc(a, n, j):
    from .thirteen import physical

    x = physical(a, n // 2)
    words = np.arange(len(a))
    phys = np.sort(words ^ (words << 1))
    shift = n - 3 - j
    flip = (phys >> shift) & 5
    ix = (
        (phys >> (shift + 3) << (shift + 1))
        | (((phys >> (shift + 1)) & 1) << shift)
        | (phys % (1 << shift))
    )
    h = 0.0
    for pair in ((0, 5), (1, 4)):
        z = np.zeros((len(a) // 4,) * 2, complex)
        for q in pair:
            pos = np.where(flip == q)[0]
            order = pos[np.argsort(ix[pos])]
            z += x[np.ix_(order, order)]
        h += entropy(z)
    return h
