"""Bounded local correction from previously emitted Schmidt isometries."""

import numpy as np
from ..context_corrected_lift.predict import adj, matrices, paired

norm = np.linalg.norm


def moment(f):
    """Project products F_i F_j^* onto the emitted isometry F_a."""
    f = f.reshape(-1, 2, 2)
    return f.conj().reshape(len(f), 4) @ (f[:, None] @ adj(f)).reshape(-1, 4).T


def combine(left, right):
    """Tensor product in the same (left,right) column order as matrices()."""
    p, q = len(left), len(right)
    return (
        np.kron(left, right).reshape(p * q, p, p, q, q).transpose(0, 1, 3, 2, 4).reshape(p * q, -1)
    )


def refine(x, w, K, t, G, iterations):
    """Fixed-work defect polynomial on the occupied columns. Keep the best local residual."""
    b = matrices(x, w)
    y = matrices(t, w)
    r, d, _ = y.shape
    assert r <= 4 and G.shape == (r, r * r)

    def project(B):
        return (G @ (B[:, None] @ adj(B)).reshape(r * r, d * d)).reshape(r, d, d)

    bb = project(b)
    c = sum(k @ bb @ adj(k) for k in K)
    M = (y @ adj(y)).sum(0)
    s, U = np.linalg.eigh((M + adj(M)) * 0.5)
    s = np.sqrt(np.maximum(s, 0.0))
    inv = 0.85 / (s[:, None] + s + max(0.002 * s[-1], 1e-13))
    prev = y
    best = None
    log = []
    for j in range(iterations + 1):
        err = c - project(y)
        metric = norm(err)
        if not np.isfinite(metric):
            raise ArithmeticError("nonfinite projected error")
        log.append(metric)
        if best is None or metric < best[0]:
            best = metric, y, j
        if metric < 1e-12 or j == iterations or metric > 10 * best[0]:
            break
        shift = U @ ((adj(U) @ err @ U) * inv) @ adj(U)
        prev, y = y, y + shift + 0.38 * (y - prev)
    return paired(best[1], x, w), dict(projected=log, picked=best[2])


def extend(G, core):
    """Advance a bounded third moment through an isometry emitted in W."""
    a, _, b = core.shape
    if G is None:
        assert a == 1
        return moment(core.reshape(4, b).T)
    f = core.transpose(0, 2, 1).reshape(a, b, 2, 2)
    return np.einsum(
        "uvw,uars,virt,wjst->aij", G.reshape(a, a, a), f.conj(), f, f.conj(), optimize=True
    ).reshape(b, b * b)
