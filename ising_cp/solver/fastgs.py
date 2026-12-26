"""Two-site DMRG in the even sector, open critical H=-XX-Z."""

import time, json, sys
import numpy as np
from scipy.sparse.linalg import eigsh, LinearOperator
from scipy.linalg import svd


def seed():
    return np.zeros((1, 1)), np.zeros((1, 1)), np.array([0])


def grow(b):
    h, x, p = b
    a = np.kron(h, np.eye(2)) - np.kron(x, np.array([[0.0, 1.0], [1.0, 0.0]]))
    a[np.diag_indices_from(a)] -= np.tile([1.0, -1.0], len(h))
    return (a + a.T) * 0.5, (p[:, None] ^ np.arange(2)).ravel()


def absorb(b, t, p):
    a, _ = grow(b)
    v = t.reshape(len(a), -1)
    return v.T @ a @ v, v.T @ v[np.arange(len(a)) ^ 1], p


def right(t):
    return [a.transpose(2, 1, 0) for a in t[::-1]]


def step(mps, labs, D, tol):
    n = len(mps)
    r = [None] * (n + 1)
    r[n] = seed()
    for j in reversed(range(2, n)):
        r[j] = absorb(r[j + 1], mps[j].transpose(2, 1, 0), labs[j])
    l = seed()
    for j in range(n - 1):
        a, q = grow(l)
        b, p = grow(r[j + 2])
        b = b.T.copy()
        t = mps[j].reshape(len(a), -1) @ mps[j + 1].transpose(0, 2, 1).reshape(-1, len(b))
        ix = np.where((q[:, None] == p).ravel())[0]
        flip = (np.arange(len(a))[:, None] ^ 1) * len(b) + (np.arange(len(b)) ^ 1)

        def action(v):
            vfull = np.zeros(t.size)
            vfull[ix] = v
            m = vfull.reshape(t.shape)
            return (a @ m + m @ b - vfull[flip]).ravel()[ix]

        size = len(ix)
        if size <= 4:
            w, v = np.linalg.eigh(np.stack([action(x) for x in np.eye(size)]))
        else:
            op = LinearOperator((size, size), matvec=action, dtype=float)
            w, v = eigsh(
                op, 1, which="SA", v0=t.ravel()[ix], tol=tol, ncv=min(18, size), maxiter=800
            )
        t = np.zeros_like(t, order="C")
        t.ravel()[ix] = v[:, 0]
        factors = []
        for tag in [0, 1]:
            ii = np.where(q == tag)[0]
            jj = np.where(p == tag)[0]
            u, d, g = svd(t[np.ix_(ii, jj)], full_matrices=False, check_finite=False)
            factors.extend((s, tag, ii, jj, z, y) for s, z, y in zip(d, u.T, g) if s > 1e-14)
        f = sorted(factors, key=lambda x: -x[0])[:D]
        k = len(f)
        u = np.zeros((len(a), k))
        g = np.zeros((k, len(b)))
        for h, (s, tag, ii, jj, z, y) in enumerate(f):
            u[ii, h] = z
            g[h, jj] = s * y
        mps[j] = u.reshape(-1, 2, k)
        mps[j + 1] = (g / np.linalg.norm(g)).reshape(k, -1, 2).transpose(0, 2, 1)
        labs[j + 1] = np.array([x[1] for x in f])
        l = absorb(l, mps[j], labs[j + 1])
    return absorb(l, mps[-1], labs[n])[0].item()


def build(n, D, sweeps=8):
    ti = time.perf_counter()
    y = [np.array([1.0, 0.0]).reshape(1, 2, 1) for i in range(n)]
    labs = [np.array([0])] * (n + 1)
    old = 1.0
    e0 = -2 * np.sin((2 * np.arange(n) + 1) * np.pi / (4 * n + 2)).sum()
    for k in range(sweeps):
        for i in range(2):
            e = step(y, labs, D, 1e-12 if k >= 3 else 1e-10)
            y = right(y)
            labs = labs[::-1]
        print(
            json.dumps(
                dict(n=n, D=D, sweep=k + 1, e=e, e0=e0, dE=e - e0, sec=time.perf_counter() - ti)
            ),
            flush=True,
        )
        if k >= 3 and abs(e - old) < 1e-11:
            break
        old = e
    return y, e - e0


if __name__ == "__main__":
    n, D = map(int, sys.argv[1:3])
    y, err = build(n, D)
    np.savez(f"cpcheck_{n}_{D}.npz", *y, e=err)
