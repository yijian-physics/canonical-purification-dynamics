"""Offline numerical certification of an approximate principal root.

A Taylor polynomial in the full coupled generator controls density error.
A separate positive trial controls the sign of the proposed root.
"""

import numpy as np
from . import basis as o
from .fit import Observer
from ...dynamical_markov.spatial_reference import chain_distance

_PL = o._Z[o.KEEP // 4]
_PR = o._Z[o.KEEP % 4]
_V = o._VAC.reshape(1, 10, 1)


def degree(m, t, budget):
    # Duhamel remainder for a Frobenius-contracting generator.
    a = (m * np.linalg.norm(o._local(), 2) + (m - 1)) * t
    k, tail = 0, a
    while tail > budget:
        k += 1
        tail *= a / (k + 1)
    return a, k, tail


def truncate(cores, tol, ceiling=220):
    y = list(cores)
    for j in range(len(y) - 1, 0, -1):
        x = y[j]
        u, r = np.linalg.qr(x.reshape(len(x), -1).T)
        y[j - 1] = y[j - 1] @ r.T
        y[j] = u.T.reshape(-1, 10, x.shape[-1])
    lost = 0.0
    for j in range(len(y) - 1):
        x = y[j]
        a, s, v = np.linalg.svd(x.reshape(-1, x.shape[2]), full_matrices=False)
        d = min(ceiling, max(1, np.count_nonzero(np.cumsum(s[::-1] ** 2) > tol**2)))
        lost += s[d:] @ s[d:]
        y[j] = a[:, :d].reshape(len(x), 10, d)
        z = y[j + 1]
        y[j + 1] = ((s[:d, None] * v[:d]) @ z.reshape(len(z), -1)).reshape(d, 10, -1)
    return y, np.sqrt(lost)


def horner_step(y, c):
    out = []
    for j, a in enumerate(y):
        l, _, r = a.shape
        # start, left Z, right Z, end, and an independent vacuum path
        u = np.zeros((l * 4 + 1, 10, r * 4 + 1), complex)
        u[:l, :, :r] = a
        u[3 * l : 4 * l, :, 3 * r : 4 * r] = a
        u[:l, :, 3 * r : 4 * r] = c * (o._local() @ a)
        for k, v, d in [(1, _PL, -0.5j), (2, _PR, 0.5j)]:
            z = v[None, :, None] * a
            u[:l, :, k * r : (k + 1) * r] = c * d * z
            u[k * l : (k + 1) * l, :, 3 * r : 4 * r] = z
        u[-1, :, -1] = o._VAC
        if not j:
            u = u[:1] + u[-1:]
        if j == len(y) - 1:
            u = u[:, :, -2:-1] + u[:, :, -1:]
        out.append(u)
    return out


def taylor(m, t, budget=1.0e-11, tol=1.0e-13):
    a, k, tail = degree(m, t, budget)
    y = [_V] * m
    err = 0.0
    for j in range(k, 0, -1):
        y, loss = truncate(horner_step(y, t / j), tol)
        err = loss + err * a / j
    return y, dict(degree=k, tail=tail, rounding=err, rank=max(x.shape[-1] for x in y))


def square(cores):
    """Exact Z Z* in the exchange-invariant block algebra."""
    out = []
    for a in cores:
        l, _, r = a.shape
        if max(l, r) > 20:
            raise MemoryError("offline square")
        x = a[:, :9, :].reshape(l, 3, 3, r)
        y = np.empty((l * l, 10, r * r), complex)
        y[:, :9, :] = np.einsum("aijp,bkjq->abikpq", x, x.conj(), optimize=True).reshape(
            l * l, 9, r * r
        )
        y[:, 9, :] = np.kron(a[:, 9, :], a[:, 9, :].conj())
        out.append(y)
    return out


def fit(m, t, exponent, tol, clip):
    model = Observer(t, exponent=exponent)
    y = model.prediction(model.pattern(m), 2, 2, tol)
    model.clear()
    return truncate(y, clip, ceiling=16)[0]


def certify(m, t, tol=1.0e-13):
    z = fit(m, t, 0.5, 1.0e-8, 1.0e-10)
    w = fit(m, t, 0.25, 1.0e-5, 1.0e-6)
    a, info = taylor(m, t, tol=tol)
    resid = chain_distance(a, square(z))
    sign = chain_distance(z, square(w))
    upper = np.sqrt((2**m) * (resid + info["tail"] + info["rounding"])) + (1 + np.sqrt(2)) * sign
    info.update(
        radius=upper,
        residual=resid,
        sign=sign,
        z_rank=max(x.shape[-1] for x in z),
        w_rank=max(x.shape[-1] for x in w),
    )
    return z, info
