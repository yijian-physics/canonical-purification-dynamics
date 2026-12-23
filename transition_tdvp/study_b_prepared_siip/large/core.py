"""Observer-only coupled density Taylor propagator and principal-root export."""

import numpy as np

from ...dynamical_markov.spatial_reference import chain_distance
from ...rank_controlled_siip.reference import basis

norm = np.linalg.norm
ROOT_TOL = 2e-5


def degree(m, v, t, budget):
    a = t * (m * norm(basis._local(), 2) + (m - 1) * 2 * abs(v))
    k, tail = 0, a
    while tail > budget:
        k += 1
        tail *= a / (k + 1)
    return a, k, tail


def taylor(m, v, t, budget=1e-15):
    if not 1 <= m <= 7 or not 0 < t <= 1.21:
        raise ValueError("dense observer requires 1..7 cells in the scheduled interval")
    a, _, _ = degree(m, v, t, budget)
    steps = int(np.ceil(a / (6 if m == 7 else 3)))
    h = t / steps
    _, k, tail = degree(m, v, h, budget / steps)
    action = basis._step(m, v)
    y = np.array(1.0, complex)
    for _ in range(m):
        y = np.multiply.outer(y, basis._VAC)
    for _ in range(steps):
        z = y
        for j in range(k, 0, -1):
            z = y + (h / j) * action(z)
        y = z
    assert abs(basis.trace(y) - 1) < 1e-10
    return y, dict(
        steps=steps,
        degree=k,
        scaled_norm=a,
        density_rad=float(steps * tail * np.exp((steps - 1) * tail)),
    )


def blocks(y, need_root=True):
    m = y.ndim
    out = np.empty_like(y) if need_root else None
    entropy = skew = negative = 0.0
    for ix, k, perm in basis._blocks(m):
        b = y[ix].reshape((3,) * (2 * k)).transpose(perm).reshape((3**k,) * 2)
        skew += norm(b - b.T.conj()) ** 2
        h = (b + b.T.conj()) / 2
        if need_root:
            w, u = np.linalg.eigh(h)
        else:
            w = np.linalg.eigvalsh(h)
        negative -= float(w.clip(max=0).sum())
        p = w[w > 0]
        entropy -= float(p @ np.log(p))
        if need_root:
            z = (u * np.sqrt(w.clip(min=0))) @ u.conj().T
            out[ix] = (
                z.reshape((3,) * (2 * k)).transpose(np.argsort(perm).astype(int)).reshape((9,) * k)
            )
    assert negative < 1e-10 and skew < 1e-20
    return out, entropy, negative


def seven_cell(x):
    # Deterministically propose a pair of three-cell subspaces. Their actual
    # omitted norm is measured by re-expanding against all ten million entries.
    gen = np.random.default_rng(4217)

    def subspace(a):
        q, _ = np.linalg.qr(a @ gen.standard_normal((a.shape[1], 128)))
        return q

    left = subspace(x.reshape(1000, 10000))
    block = (left.conj().T @ x.reshape(1000, 10000)).reshape(-1, 1000)
    right = subspace(block.T)
    center = (block @ right.conj()).reshape(128, 10, 128)
    a = np.eye(10).reshape(1, 10, 10)
    b = np.eye(100).reshape(10, 10, 100)
    c = left.reshape(100, 10, 128)
    d = right.reshape(10, 100, 128)
    tail = b.transpose(2, 0, 1)
    return [a, b, c, center, d.transpose(2, 0, 1), tail, a.transpose(2, 1, 0)]


def compact(x, tol):
    cores = seven_cell(x) if x.ndim == 7 else basis.to_tt(x, tol)
    if x.ndim == 6 and cores[2].shape[-1] > 128:
        cores[2] = cores[2][:, :, :128]
        cores[3] = cores[3][:128]
    a = np.ones((1, 1))
    for t in cores:
        a = (a @ t.reshape(len(t), -1)).reshape(-1, t.shape[-1])
    a -= x.reshape(a.shape)
    return cores, float(norm(a))


def export(root, tol=ROOT_TOL):
    # The same interleaved complex TT convention as the small physical observer.
    c, compact_loss = compact(root, min(tol / 1000, 1e-8))
    return to_physical(c, compact_loss, tol)


def to_physical(c, compact_loss=0.0, tol=ROOT_TOL):
    y = basis.embed(c)
    a = y.copy()
    for j in range(len(y) - 1, 0, -1):
        u, r = np.linalg.qr(a[j].reshape(len(a[j]), -1).T)
        a[j] = u.T.reshape(-1, 4, a[j].shape[-1])
        a[j - 1] = a[j - 1] @ r.T
    for j in range(len(y) - 1):
        u, s, v = np.linalg.svd(a[j].reshape(-1, a[j].shape[-1]), full_matrices=False)
        rank = max(1, int(np.count_nonzero(np.cumsum(s[::-1] ** 2) > tol**2 / (len(y) - 1))))
        a[j] = u[:, :rank].reshape(len(a[j]), 4, rank)
        a[j + 1] = ((s[:rank, None] * v[:rank]) @ a[j + 1].reshape(v.shape[-1], -1)).reshape(
            rank, 4, -1
        )
    a[-1] = a[-1] / norm(a[-1])
    physical_loss = chain_distance(y, a)
    assert physical_loss < tol * 1.002 and compact_loss < 0.002
    return [np.ascontiguousarray(x) for x in a], dict(
        compact_cut=compact_loss, physical_cut=physical_loss
    )


def reference(y, density_rad, tol=ROOT_TOL):
    x, s, d = blocks(y)
    a, info = export(x, tol)
    raw = float(np.sqrt((2**y.ndim) * density_rad + d))
    info.update(
        negative=d, entropy=s, root_rad=raw, radius=raw + info["compact_cut"] + info["physical_cut"]
    )
    return a, info
