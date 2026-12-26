"""Window-projected S-II-P. Real Hermitian, parity-symmetric, qubits."""

import sys
from pathlib import Path

# Use the historical operator-basis block in this directory and the shared I/O one level up.
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from core import *
from suffix import Suffix
from scipy.sparse.linalg import LinearOperator, minres
from scipy.linalg import svd

P = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1, -1, 0]]) / np.sqrt(2)
Q = np.array([0, 0, 1, 3])


def pauli(x):
    return np.einsum("st,atb->asb", P, x)


def physical(x):
    return np.einsum("ts,atb->asb", P, x)


def norm(x):
    return np.linalg.norm(x)


def reduce_right(m, labels, cap, tol=1e-10):
    sv = []
    for d in range(4):
        idx = np.where(labels == d)[0]
        if not len(idx):
            continue
        u, w, v = svd(m[:, idx], full_matrices=False, check_finite=False)
        sv.extend([(s, d, idx, g) for s, g in zip(w, v) if s > tol])
    sv.sort(key=lambda x: -x[0])
    out = sv[:cap]
    q = np.zeros((len(out), m.shape[1]))
    for i, (_, _, idx, g) in enumerate(out):
        q[i, idx] = g
    return (
        m @ q.T,
        q,
        np.array([s[1] for s in out]),
        float(np.sqrt(sum(x[0] ** 2 for x in sv[cap:]))),
    )


def inputs(n, D=12):
    if n > 12:
        t, e = mps(n, D)
        return [x.copy() for x in t]
    ix, v, _ = ground(n)
    z = np.zeros(2**n)
    z[ix] = v
    r = []
    for j in range(n - 1):
        u, w, v = svd(z.reshape(-1, 2 ** (n - 1 - j)), full_matrices=False, check_finite=False)
        k = min(20, sum(w > 1e-12))
        r.append(u[:, :k].reshape(-1, 2, k))
        z = w[:k, None] * v[:k]
    r.append(z.reshape(-1, 2, 1))
    return r


def start(n, cap, D=12):
    psi = inputs(n, D)
    # left isometries, followed by symmetry-resolved right compression
    for j in range(n - 1):
        q, r = np.linalg.qr(psi[j].reshape(-1, psi[j].shape[2]))
        psi[j] = q.reshape(-1, 2, q.shape[1])
        psi[j + 1] = np.tensordot(r, psi[j + 1], axes=1)
    y = [None] * n
    lab = [None] * (n + 1)
    lab[0] = lab[n] = np.array([0])
    m = np.ones((1, 1))
    for j in reversed(range(n)):
        u = psi[j]
        b = np.einsum("aib,cjd->acijbd", u, u).reshape(len(u) ** 2, 4, -1)
        t = pauli(b @ m)
        if j:
            tags = (Q[:, None] ^ lab[j + 1]).ravel()
            m, r, lab[j], _ = reduce_right(t.reshape(len(t), -1), tags, cap)
            y[j] = r.reshape(len(r), 4, -1)
        else:
            t *= (Q[:, None] ^ lab[1]) == 0
            er = np.sqrt(max(0.0, 2 - 2 * norm(t)))
            y[j] = t / norm(t)
    return y, lab, er


def eye_env():
    return np.ones((1, 1, 1))


def propagate(e, t, scale=True):
    # e[i,a,b] = Tr(L_i^T L_a L_b)
    t = physical(t).reshape(len(t), 2, 2, -1)
    l, _, _, r = t.shape
    tmp = (e.reshape(-1, l) @ t.reshape(l, -1)).reshape(l, l, 2, 2, r)
    tmp = tmp.transpose(0, 3, 4, 1, 2).reshape(-1, 2 * l) @ t.swapaxes(1, 2).reshape(2 * l, -1)
    tmp = tmp.reshape(l, 2, r, 2, r).transpose(0, 3, 1, 4, 2).reshape(4 * l, -1)
    f = (t.reshape(4 * l, r).T @ tmp).reshape(r, r, r)
    return f / norm(f) if scale else f


def matrix(t):
    h = t.ndim - 2
    d = 1 << h
    s = t.reshape([len(t)] + [2, 2] * h + [-1])
    return s.transpose(
        [0] + list(range(1, 2 * h, 2)) + list(range(2, 2 * h + 1, 2)) + [2 * h + 1]
    ).reshape(len(t), d, d, -1)


def back(x):
    h = int(np.log2(x.shape[1]))
    idx = [i for j in range(1, h + 1) for i in (j, j + h)]
    return (
        x.reshape([len(x)] + [2] * 2 * h + [-1])
        .transpose([0] + idx + [2 * h + 1])
        .reshape([len(x)] + [4] * h + [-1])
    )


def ptrans(t, inv=False):
    for j in range(1, t.ndim - 1):
        t = np.moveaxis(np.tensordot(P.T if inv else P, t, axes=(1, j)), 0, j)
    return t


def pack_left(e, a):
    l, d, _, r = a.shape
    return (
        (e.transpose(0, 2, 1).reshape(l * l, l) @ a.reshape(l, -1))
        .reshape(l, l, d, d, r)
        .transpose(0, 2, 1, 4, 3)
        .reshape(l * d, -1)
    )


def pack_right(f, b):
    l, d, _, r = b.shape
    return (
        (b.reshape(-1, r) @ f.transpose(2, 1, 0).reshape(r, r * r))
        .reshape(l, d, d, r, r)
        .transpose(0, 3, 1, 2, 4)
        .reshape(-1, d * r)
    )


def step(old, lab, j, lo, E, F, pa, p, seed=1.0, goal=None, relax=1.0):
    h = old.ndim - 2
    d = 1 << h
    L, R = len(E), len(F)
    a = matrix(ptrans(old, True))
    flip = np.arange(d) ^ (1 << (h - 1 - j + lo))
    mask = 1 - 2 * ((lab[lo] >> 1)[:, None, None, None] ^ (lab[lo + h] >> 1)[None, None, None, :])

    def times(z):
        u, w = pack_left(E, z), pack_right(F, z)
        return (u @ w).reshape(z.shape)

    lhs = times(a)
    target = (1 - p) * lhs + p * lhs[:, flip][:, :, flip]
    if goal is not None:
        target = goal
    z = np.sqrt(1 - p) * a + seed * np.sqrt(p) * a[:, flip][:, :, flip]
    z /= norm(z)
    trace = []
    for k in range(pa.steps):
        u = pack_left(E, z)

        def left(v):
            return (u @ pack_right(F, v)).reshape(z.shape)

        c = left(z)
        rhs = target - c
        damp = pa.shift * max(1e-16, float(np.vdot(z, c)))

        def mat(v):
            b = left(v.reshape(z.shape))
            return (b + b.swapaxes(1, 2) * mask).ravel() + damp * v

        # SciPy MINRES with symmetric subspace and a fixed Krylov cap
        A = LinearOperator((z.size, z.size), matvec=mat, dtype=float)
        v, info = minres(A, rhs.ravel(), rtol=pa.rtol * 0.05, maxiter=pa.iters)
        size = norm(v)
        trace.append([float(norm(rhs) / norm(target)), float(size)])
        if not np.isfinite(size) or size > 1.5 or size < pa.stop:
            break
        z += relax * v.reshape(z.shape)
        z /= norm(z)
    out = ptrans(back(z))
    q = lab[lo]
    for _ in range(h):
        q = q[..., None] ^ Q
    out *= q[..., None] == lab[lo + h]
    return out / norm(out), trace


def run(
    n,
    cap,
    label,
    w=2,
    before=1,
    steps=4,
    iters=12,
    shift=0.003,
    p=0.25,
    D=12,
    seed=1.0,
    tol=1.0e-9,
    callback=None,
):
    ti = time.perf_counter()
    y, lab, err = start(n, cap, D)
    pa = Params(cap=cap, steps=steps, iters=iters, shift=shift, stop=0.00005)
    rr = Suffix(n, w, eye_env(), lambda k, e: propagate(e, y[k].transpose(2, 1, 0)))
    E = eye_env()
    a = 0
    lo = 0
    for j in range(n):
        lo = min(max(0, j - before), n - w)
        # Advance left environment only past sites that have left the window
        while a < lo:
            E = propagate(E, y[a])
            a += 1
        hi = lo + w
        old = y[lo]
        for t in y[lo + 1 : hi]:
            old = np.tensordot(old, t, axes=1)
        out, trace = step(old, lab, j, lo, E, rr[hi], pa, p, seed)
        cuts = []
        for i in reversed(range(lo + 1, hi)):
            tags = (Q[:, None] ^ lab[i + 1]).ravel()
            out, r, lab[i], cut = reduce_right(out.reshape(-1, len(tags)), tags, cap, tol)
            cuts.append(cut)
            y[i] = r.reshape(len(r), 4, -1)
        t = out.reshape(len(lab[lo]), 4, -1)
        y[lo] = t / norm(t)
        # left isometry of outgoing center if next window advances
        if min(max(0, j + 1 - before), n - w) > lo:
            tags = (lab[lo][:, None] ^ Q).ravel()
            g, u, lab[lo + 1], _ = reduce_right(
                y[lo].reshape(-1, len(lab[lo + 1])).T, tags, cap, 1e-13
            )
            y[lo] = u.T.reshape(len(lab[lo]), 4, -1)
            y[lo + 1] = np.tensordot(g.T, y[lo + 1], axes=1)
        if callback is not None:
            callback(j, [physical(x) for x in y])
        print(
            json.dumps(
                dict(
                    i=j + 1,
                    n=n,
                    label=label,
                    prep=err,
                    steps=trace,
                    cut=cuts,
                    chi=max(len(b) for b in lab),
                    sec=time.perf_counter() - ti,
                )
            ),
            flush=True,
        )
    z = [physical(a) for a in y]
    save(z, label)
    return z


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], **json.loads(sys.argv[4]))
