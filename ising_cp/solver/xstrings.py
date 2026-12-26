"""X-dephased Ising strings and spectra. See ../docs/notes_xstrings.md."""

import os

import numpy as np, csv
from core import load
from mirror import project, mirror
from observe import covariance, transfer, environments, Z, X, I

par = np.kron(Z, Z)
swap = np.eye(4)[[0, 2, 1, 3]]
Xi = np.kron(X, I)


def env(y):
    """QR orthogonalization from an edge, also compress parity and exchange."""
    r = np.ones((1, 1))
    ps = r.copy()
    ss = r.copy()
    for a in y:
        x = np.tensordot(r, a, axes=1)
        q, r = np.linalg.qr(x.reshape(-1, x.shape[2]))
        t = q.reshape(len(ps), 4, -1)
        ps = transfer(ps, t, par)
        ss = transfer(ss, t, swap)
    return r, ps, ss


def spec(y):
    k = len(y) // 2
    l, p, s = env(y[:k])
    r, *_ = env(mirror(y[k:]))
    u, d, _ = np.linalg.svd(l @ r.T, full_matrices=False)
    e = d * d / (d @ d)
    return e, np.diag(u.T @ p @ u), np.diag(u.T @ s @ u)


def gs(g):
    """Low half-chain spectrum and exact Renyi sums via fermion modes."""
    n = len(g)
    q = (1.0 - np.linalg.svd(g[: n // 2, : n // 2], compute_uv=False)).clip(0) / 2
    q = q[q > 1.0e-13]
    a = np.array([[1.0, 1.0]])
    for x in q:
        a = np.vstack((a * np.array([1.0 - x, 1.0]), a * np.array([x, -1.0])))
        a = a[np.argsort(-a[:, 0])[:256]]
    return (a[:, 0], a[:, 1], np.ones(len(a))), q


def renyi(e, x):
    e = e[e > 1e-18]
    return (
        -e @ np.log(e)
        if x == 1
        else -np.log(e.max()) if x == np.inf else np.log(np.sum(e**x)) / (1 - x)
    )


def train(y, ev, ops):
    l, r = ev
    i = min(ops)
    j = max(ops) + 1
    a = l[i]
    for k in range(i, j):
        a = transfer(a, y[k], ops.get(k))
    return float((a * r[j]).sum() / l[-1].item())


def D(i, j):
    return {k: par for k in range(i, j)}


def M(i, j):
    return {i: Xi, j: Xi, **D(i + 1, j)}


def W(i, j):
    return {i: Xi, j: Xi}


def U(i, j):
    return {i: par @ Xi, j: par @ Xi, **D(i + 1, j)}


def det(g, A, B=None):
    return np.linalg.det(g[np.ix_(A, A if B is None else B)])


def dump(rows, name):
    with open(name + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def measure(series=(("x", "_4"), ("a", "_s2"), ("u", "_s2")), sizes=(64, 128, 256)):
    spectra = []
    ent = []
    strings = []
    four = []
    for n in sizes:
        g = covariance(n)
        for t, suffix in [("Ising", "")] + list(series):
            name = f"{t}{n}{suffix}"
            if t == "Ising":
                (e, p, s), q = gs(g)
            else:
                y = project(load(name))[0]
                e, p, s = spec(y)
                assert np.max(abs(abs(p[:12]) - 1)) < 1e-5 and np.max(abs(abs(s[:12]) - 1)) < 1e-5
            gap = np.log(e[0] / e[1])
            r = np.log(e[0] / e[:16]) / gap
            for idx, b in enumerate(r):
                spectra.append(
                    dict(
                        root=name,
                        n=n,
                        idx=idx,
                        weight=e[idx],
                        gap=b * gap,
                        ratio=b,
                        parity=p[idx],
                        swap=s[idx],
                    )
                )
            for alpha in [0.5, 1, 2, 3, 4, np.inf]:
                H = (
                    renyi(e, alpha)
                    if t != "Ising"
                    else sum(renyi(np.array([x, 1 - x]), alpha) for x in q)
                )
                ent.append(dict(root=name, n=n, alpha=alpha, S=H, swap_odd_weight=e[s < 0].sum()))
            if t == "Ising":
                continue
            ev = environments(y)

            def Y(*ops):
                return train(y, ev, {k: a for o in ops for k, a in o.items()})

            for h in [16, 8, 4, 2, 1]:
                b = n // h
                i = (n - b) // 2
                j = i + b if h != 1 else n // 2
                v = Y(D(i, j))
                v0 = np.linalg.det(g[i:j, i:j])
                m = Y(M(i, j))
                u = Y(U(i, j))
                strings.append(
                    dict(
                        root=name,
                        n=n,
                        i=i,
                        j=j,
                        r=j - i,
                        D=v,
                        D0=v0,
                        D_ratio=v / v0,
                        M=m,
                        M0=-g[j, i],
                        M_ratio=-m / g[j, i],
                        U=u,
                        U0=g[i, j],
                        U_ratio=u / g[i, j],
                    )
                )
            pts = [
                (n // 2 - L - h, n // 2 - h, n // 2 + h, n // 2 + L + h)
                for L in [n // 8, n // 4]
                for h in [n // 32, n // 16, n // 8]
            ]
            for i, j, k, l in pts:
                a, b = list(range(i, j)), list(range(k, l))
                c = list(range(i + 1, j + 1))
                r1 = Y(D(i, j))
                r2 = Y(D(k, l))
                r3 = Y(W(i, j))
                d = Y(D(i, j), D(k, l)) / r1 / r2
                mix = Y(W(i, j), D(k, l)) / r3 / r2
                d0 = det(g, a + b) / det(g, a) / det(g, b)
                e0 = det(g, c + b, a + b) / det(g, c, a) / det(g, b)
                m = Y(M(i, j))
                n2 = Y(M(k, l))
                mm = Y(M(i, j), M(k, l)) / m / n2
                wick = 1 + Y(M(i, l)) * Y(U(j, k)) / m / n2
                wick0 = 1 - g[l, i] * g[j, k] / g[j, i] / g[l, k]
                four.append(
                    dict(
                        root=name,
                        n=n,
                        i=i,
                        j=j,
                        k=k,
                        l=l,
                        L=j - i,
                        h=(k - j) // 2,
                        DD=d,
                        DD0=d0,
                        XXD=mix,
                        XXD0=e0,
                        MM=mm,
                        MM_Wick=wick,
                        MM0=wick0,
                    )
                )
            print(name, flush=True)
    for rows, name in zip([spectra, ent, strings, four], ["xes", "xrenyi", "xstrings", "xfour"]):
        dump(rows, name)


if __name__ == "__main__":
    measure()
