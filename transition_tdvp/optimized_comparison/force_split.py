"""Grouped physical-leg contractions on a saturated TT center.

Only the left and right half tensors of X are assembled. The derivative
unknown uses a full center with the row and column legs permuted. Its
Hermitian coordinates keep the real diagonal and scaled, complex upper half.
"""

from functools import lru_cache
import numpy as np
from factor_tdvp.tangent_solver import tn, mpo
from .force_center import _isometries


def halves(x):
    n, m = x.n, x.n // 2
    l = np.ones((1, 1))
    for c in x.tensors[:m]:
        l = (l @ c.reshape(c.shape[0], -1)).reshape(-1, c.shape[-1])
    r = np.ones((1, 1))
    for c in reversed(x.tensors[m:]):
        r = (c @ r).reshape(c.shape[0], -1)
    axes = list(range(0, 2 * m, 2)) + list(range(1, 2 * m, 2)) + [2 * m]
    l = l.reshape((2, 2) * m + (-1,)).transpose(axes).reshape(2**m, 2**m, -1)
    k = n - m
    axes = [0] + list(range(1, 2 * k + 1, 2)) + list(range(2, 2 * k + 1, 2))
    r = r.reshape((-1,) + (2, 2) * k).transpose(axes).reshape(-1, 2**k, 2**k)
    return l, r


def half_action(l, r, y):
    """Left multiplication by sum_a L_a ⊗ R_a in two BLAS contractions."""
    da, db = l.shape[0], r.shape[1]
    rows = da * db
    v = y.reshape(da, db, rows).transpose(1, 0, 2).reshape(db, -1)
    v = r.reshape(-1, db) @ v
    v = v.reshape(-1, db, da, rows).transpose(0, 2, 1, 3).reshape(-1, db * rows)
    return (l.transpose(0, 2, 1).reshape(da, -1) @ v).reshape(rows, rows)


@lru_cache(maxsize=8)
def indices(n):
    return np.triu_indices(2**n, 1)


def pack(a, n):
    i, j = indices(n)
    s = np.sqrt(2.0) * a[i, j]
    return np.concatenate((a.diagonal().real, s.real, s.imag))


def unpack(v, n):
    d = 2**n
    i, j = indices(n)
    a = np.zeros((d, d), complex)
    a[np.arange(d), np.arange(d)] = v[:d]
    re, im = np.split(v[d:], 2)
    z = (re + 1j * im) / np.sqrt(2.0)
    a[i, j] = z
    a[j, i] = z.conj()
    return a


def contiguous(a):
    """Assemble the saturated center of the input source or warm-start MPO."""
    n = a.n
    l, r = halves(a)
    c = (l.reshape(-1, l.shape[-1]) @ r.reshape(r.shape[0], -1)).reshape(
        l.shape[:2] + r.shape[1:]
    )
    return c.transpose(0, 2, 1, 3).reshape(2**n, 2**n)


def center_mpo(y, n):
    m = n // 2
    axes = np.arange(2 * n).reshape(2, n).T.ravel()
    paired = y.reshape((2, 2) * n).transpose(axes)
    left, right = _isometries(n)
    a = tn.MPS(n, max_bond=4**m)
    a.tensors = left + [paired.reshape(4**m, 4, -1)] + right
    a.center = m
    return a


def actions(x, metric, shift):
    n = x.n
    l, r = halves(x)

    def apply(v):
        y = unpack(v, n)
        xy = half_action(l, r, y)
        return pack(xy + xy.conj().T, n) + shift * v

    if metric == "product":
        m = n // 2
        local = mpo.product_preconditioner(x)
        wl = np.ones((1, 1))
        wr = wl
        for w in local[:m]:
            wl = np.kron(wl, w)
        for w in local[m:]:
            wr = np.kron(wr, w)
        wl = wl[:, :, None]
        wr = wr[None, :, :]

        def pre(v):
            wy = half_action(wl, wr, unpack(v, n))
            wyw = half_action(wl, wr, wy.conj().T)
            return pack(wyw, n)
    elif metric == "local-spectrum":
        from .spin_metric import local_spectrum

        inverse = local_spectrum(x, shift)
        pre = lambda v: pack(inverse(unpack(v, n)), n)
    elif metric == "identity":
        pre = lambda v: v
    else:
        raise ValueError(
            "split chart implements identity and single-site product metrics"
        )
    return apply, pre
