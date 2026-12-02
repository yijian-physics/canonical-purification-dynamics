"""Finite-system spatial reflections used only to accelerate saturated S120 controls."""

from functools import lru_cache
import numpy as np
from scipy.sparse import csr_matrix


@lru_cache(maxsize=4)
def isometries(n):
    """Columns are orthonormal characters of bit reversal and global spin reversal."""
    size = 1 << n
    reverse = np.asarray([int(format(i, f"0{n}b")[::-1], 2) for i in range(size)])
    flip = size - 1
    bases = []
    for reflection in (1, -1):
        for inversion in (1, -1):
            row = []
            cols = []
            vals = []
            column = 0
            for word in range(size):
                orbit = (word, reverse[word], word ^ flip, reverse[word] ^ flip)
                if word != min(orbit):
                    continue
                weights = {}
                for v, s in zip(
                    orbit, (1, reflection, inversion, reflection * inversion)
                ):
                    weights[v] = weights.get(v, 0) + s
                norm = np.linalg.norm(list(weights.values()))
                if norm:
                    for i, w in weights.items():
                        row.append(i)
                        cols.append(column)
                        vals.append(w / norm)
                    column += 1
            if column:
                bases.append(csr_matrix((vals, (row, cols)), shape=(size, column)))
    return tuple(bases)


def restrict(operator, basis):
    return (basis.T @ (basis.T @ operator).T).T


def expand(operator, basis):
    return (basis @ (basis @ operator).T).T
