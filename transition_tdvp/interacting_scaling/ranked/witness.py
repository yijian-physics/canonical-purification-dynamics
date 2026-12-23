"""Independent continuous density propagation in scaled Pauli coordinates."""

from time import perf_counter as tick
import numpy as np
from ...projected import _COORDS as C, _PAULI as P
from .driver import model, HERE, ref
from ..physical.direct import grid, TIMES
from ..physical.pauli import Train
from ...compact_siip import site


def rails(n, v):
    h, l = model.terms(n, v)
    paths = []
    for c, g in h:
        a, b = min(g), max(g)
        u = site.left(g[a])
        if a == b:
            paths.append((2 * c, {a: u.imag}))
        else:
            v = site.left(g[b])
            paths.extend([(2 * c, {a: u.real, b: v.imag}), (2 * c, {a: u.imag, b: v.real})])
    for c, g in l:
        paths.extend(
            [
                (c, {i: (C.conj() @ np.kron(a, a.conj()) @ C.T).real for i, a in g.items()}),
                (-c, {min(g): np.eye(4)}),
            ]
        )
    idx = [[k for k, (_, g) in enumerate(paths) if min(g) <= j < max(g)] for j in range(-1, n)]
    w = []
    for j in range(n):
        a, b = idx[j : j + 2]
        t = np.zeros((len(a) + 2, 4, 4, len(b) + 2))
        t[0, :, :, 0] = t[-1, :, :, -1] = np.eye(4)
        for k, (c, g) in enumerate(paths):
            if min(g) <= j <= max(g):
                x = 0 if min(g) == j else 1 + a.index(k)
                y = -1 if max(g) == j else 1 + b.index(k)
                t[x, :, :, y] += (c if not x else 1.0) * g.get(j, np.eye(4))
        if j == 0:
            t = t[:1]
        if j == n - 1:
            t = t[:, :, :, -1:]
        w.append(t)
    return w, 2 * sum(abs(x) for x, _ in h + l)


def apply(w, x, coef):
    out = []
    for g, a in zip(w, x):
        p = np.tensordot(g, a, axes=(2, 1)).transpose(0, 3, 1, 2, 4)
        out.append(p.reshape(len(g) * len(a), 4, -1))
    out[0] *= coef
    return out


def add(x, y):
    out = [np.concatenate([x[0], y[0]], axis=2)]
    for a, b in zip(x[1:-1], y[1:-1]):
        c = np.zeros((len(a) + len(b), 4, a.shape[-1] + b.shape[-1]), dtype=np.result_type(a, b))
        c[: len(a), :, : a.shape[-1]] = a
        c[len(a) :, :, a.shape[-1] :] = b
        out.append(c)
    out.append(np.concatenate([x[-1], y[-1]], axis=0))
    return out


def truncate(x, tol, cap):
    y = list(x)
    for i in range(len(y) - 1, 0, -1):
        a = y[i]
        q, r = np.linalg.qr(a.reshape(len(a), -1).T)
        y[i - 1] = y[i - 1] @ r.T
        y[i] = q.T.reshape(-1, 4, a.shape[-1])
    err = 0.0
    for i in range(len(y) - 1):
        a = y[i]
        u, d, v = np.linalg.svd(a.reshape(len(a) * 4, -1), full_matrices=False)
        k = min(cap, max(1, int(sum(np.cumsum(d[::-1] ** 2) > tol**2))))
        err += d[k:] @ d[k:]
        y[i] = u[:, :k].reshape(len(a), 4, -1)
        y[i + 1] = ((d[:k, None] * v[:k]) @ y[i + 1].reshape(v.shape[1], -1)).reshape(k, 4, -1)
    return y, np.sqrt(err)


def segment(y, h, w, norm, tol, cap):
    a = h * norm
    total = 0.0
    t = y
    for k in range(1, 21):
        t, d = truncate(apply(w, t, h / k), tol * 0.1, cap)
        y, e = truncate(add(y, t), tol, cap)
        total += e + np.exp(a) * d
        tail = a * np.linalg.norm(t[-1]) / (k + 1)
        if tail < tol:
            break
    return y, total + tail, k


def refresh(y, h):
    b = np.exp(-2 * h)
    for kind in ([1, 1, b, b], [1, b, b, 1]):
        op = np.array(kind)[:, None]
        for j in range(len(y)):
            y[j] = y[j] * op
            yield y


S = site.SITE * np.sqrt(2.0)


def square(y):
    out = []
    for c in y:
        a = np.einsum("ps,lsr->lpr", C.conj(), c)
        assert np.linalg.norm(a.imag) < 1e-9
        q = np.einsum("pqr,aqb,crd->acpbd", S, a, a, optimize=True)
        out.append(q.reshape(len(a) ** 2, 4, -1))
    return out


def snap(i):
    with np.load(HERE / "scratch/s17v0.5" / f"{i}.npz") as f:
        return [f[f"arr_{k}"] for k in range(17)]


def run(tol, cap):
    n = 17
    v = 0.5
    w, a = rails(n, v)
    y = Train(n).A
    e = 0.0
    start = tick()
    for j, (t, h, _) in enumerate(grid(TIMES, 0.025)):
        y, d, k = segment(y, h, w, a, tol, cap)
        e += d
        r = ref.chain_distance(y, square(snap(n + j * 35)))
        for i, u in enumerate(refresh(y, h)):
            pass
        z = ref.chain_distance(y, square(snap(n + j * 35 + 34)))
        print(j, t, max(q.shape[-1] for q in y), k, d, e, r, z, tick() - start, flush=True)
        if tick() - start > 370:
            break


if __name__ == "__main__":
    import sys

    run(float(sys.argv[1]), int(sys.argv[2]))
