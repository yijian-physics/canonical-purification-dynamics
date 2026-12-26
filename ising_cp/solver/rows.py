"""Check full-string diagonal and pair-flip matrix elements using iid Born samples."""

import numpy as np, time, sys, csv
from probes import *


def sample(psi, count, rng):
    a = psi[:]
    for i in range(len(a) - 1, 0, -1):
        q, r = np.linalg.qr(a[i].reshape(len(a[i]), -1).T)
        a[i] = q.T.reshape(-1, 2, a[i].shape[-1])
        a[i - 1] = a[i - 1] @ r.T
    v = np.ones((count, 1))
    x = []
    for t in a:
        u = (v @ t.reshape(len(t), -1)).reshape(count, 2, -1)
        p = np.sum(u**2, axis=2)
        s = (rng.random(count) > p[:, 0] / p.sum(axis=1)).astype(int)
        x.append(s)
        v = u[np.arange(count), s]
    return np.array(x), v[:, 0]


def amp(psi, x):
    v = np.ones((x.shape[1], 1))
    for a, s in zip(psi, x):
        v = (v @ a.reshape(len(a), -1)).reshape(len(v), 2, -1)[np.arange(len(v)), s]
    return v[:, 0]


def pairs(t, e, x, y, f=0):
    # left and right input strings x and y, ancillary bit flipped when f=1
    a = t[2 * x]
    b = t[2 * x + 1]
    c = t[2 * y + f]
    d = t[2 * y + 1 - f]
    return a.swapaxes(1, 2) @ (e @ c) + b.swapaxes(1, 2) @ (e @ d)


def outer(v, x):
    e = np.ones((x.shape[1], 1, 1))
    for a, s in zip(v, x):
        e = pairs(a, e, s, s)
    return e


def measure(v, x, i, j):
    l = outer(v[:i], x[:i])
    r = outer([u.swapaxes(1, 2) for u in v[j + 1 :][::-1]], x[j + 1 :][::-1])
    o = []
    for aa, bb, c in [(0, 0, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1)]:
        e = l
        for k in range(i, j + 1):
            f = int(k == i or k == j)
            e = pairs(v[k], e, x[k] ^ (f * aa), x[k] ^ (f * bb), f * c)
        o.append((e * r).sum((1, 2)))
    return np.array(o)


def test(label, p, ns=512, seed=1615, project=False, block=32):
    y = load(label)
    if project:
        y = ref(y)[0]
    n = len(y)
    psi = inputs(n, Dgs[n])
    i, j, *_ = refs(n, p)
    t = time.perf_counter()
    v = [np.ascontiguousarray(a.transpose(1, 0, 2)) for a in y]
    x, b = sample(psi, ns, np.random.default_rng(seed + n))
    z = x.copy()
    z[[i, j]] ^= 1
    a = amp(psi, z)
    assert np.max(abs(amp(psi, x) / b - 1)) < 1e-6
    assert np.min(a * b) > 0
    w = 2 * a * b / (a * a + b * b)
    u, v1, q, m = np.hstack([measure(v, x[:, k : k + block], i, j) for k in range(0, ns, block)])
    assert u.min() > 0 and v1.min() > 0

    def avg(a):
        return np.average(a, weights=w)

    def se(a):
        return (w * (a - avg(a))).std(ddof=1) / w.mean() / np.sqrt(ns)

    g = m / np.sqrt(u * v1)
    overlap = q / np.sqrt(u * v1) / (1 - 2 * p) ** 2
    ratio = u / b**2
    diag = 0.5 * abs(ratio - 1)
    return dict(
        label=label,
        n=n,
        p=p,
        ns=ns,
        seed=seed + n,
        project=project,
        C=w.mean(),
        tv=diag.mean(),
        tv_se=diag.std(ddof=1) / np.sqrt(ns),
        pair_ratio=avg(overlap),
        pair_se=se(overlap),
        pair_abs=avg(abs(overlap - 1)),
        Tnorm=avg(g),
        Tnorm_se=se(g),
        sec=time.perf_counter() - t,
    )


if __name__ == "__main__":
    f = None
    with open(sys.argv[1], "w") as s:
        for arg in sys.argv[2:]:
            lab, pc, num, proj = arg.split(":")
            out = test(lab, float(pc) / 100, int(num), project=bool(int(proj)))
            print(out, flush=True)
            if f is None:
                f = csv.DictWriter(s, fieldnames=list(out.keys()))
                f.writeheader()
            f.writerow(out)
            s.flush()
