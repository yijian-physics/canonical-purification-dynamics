"""Analytic Z-channel bounds using exact OBC Cauchy determinants."""

import math, numpy as np, pandas as pd
from observe import covariance
from scipy.special import gammaln


def logbond(n):
    # X product represented by disjoint intervals of bonds.
    q = np.pi / (2 * n + 1)
    v = np.arange(1, n) * q
    u = v + 0.5 * q
    x = np.sin(v) ** 2
    y = np.sin(u) ** 2
    B = np.log(2 / (2 * n + 1) * np.cos(u) * np.sin(v) / abs(x - y))

    def dif(a):
        d = abs(a[:, None] - a[None, :])
        np.fill_diagonal(d, 1)
        return np.log(d)

    f = dif(x) + dif(y)
    a = np.log(abs(x[:, None] - y[None, :]))
    np.fill_diagonal(a, 0)
    z = f - a - a.T
    np.fill_diagonal(z, 2 * B)
    return z.cumsum(0).cumsum(1)


def allcorr(n, a, b):
    L = np.pad(logbond(n), ((1, 0), (1, 0)))

    def block(i, j, k, l):
        return L[j, l] - L[i, l] - L[j, k] + L[i, k]

    i, j = np.indices((n, n))
    C = np.exp(0.5 * block(i, j, i, j))
    i, j = np.triu_indices(n, 1)
    v, w, x, y = np.sort(np.array([i, j, 0 * i + a, 0 * i + b]), axis=0)
    M = C[v, w] * C[x, y] * np.exp(block(v, w, x, y))
    g = covariance(n)
    for t in np.random.default_rng(41).integers(len(M), size=10):
        ix = np.r_[v[t] : w[t], x[t] : y[t]]
        assert abs(M[t] - np.linalg.det(-g[np.ix_(ix + 1, ix)])) < 1e-8
    assert np.max(C) < 1.00001
    return C[a, b], M.sum(), np.triu(C, 1).sum(), C[a].sum() * C[b].sum()


def bnd(n, p, C, A, S, B):
    t = 1 - 2 * p
    m = np.arange(n + 1)
    prob = np.exp(gammaln(n + 1) - gammaln(m + 1) - gammaln(n - m + 1) - n * np.log(2))
    c = (1 - t * t) ** (0.25 * n)
    h = (prob / np.cosh((2 * m - n) * np.arctanh(t))).sum() / c**2
    u = t**4 * S
    tail = C * (np.expm1(u) - u) + t**4 * B * np.expm1(u)
    triv = sum([math.comb(n, k) * t ** (2 * k) for k in range(4, n + 1, 2)])
    deficit = (t**4 * A + min(triv, tail)) / (2 * c * C)
    return dict(
        c=c,
        h=h,
        by_h=1 / h,
        by_res=1 - deficit,
        by_res_elementary=1 - (t**4 * A + triv) / (2 * c * C),
        lower=max(C, 1 / h, 1 - deficit),
    )


if __name__ == "__main__":
    rows = []
    for n in [16, 32, 64, 128, 256, 512, 1024]:
        for r in (n // 16, n // 8, n // 4):
            a = (n - r) // 2
            b = a + r
            C, A, S, B = allcorr(n, a, b)
            for p in [0.35, 0.4, 0.425, 0.45, 0.46, 0.475, 0.48, 0.49, 0.495]:
                if n > 512 and p < 0.45:
                    continue
                d = bnd(n, p, C, A, S, B)
                rows.append(dict(n=n, r=r, p=p, C0=C, A=A, S=S, B=B, K_upper=A / 8 / C, **d))
        pd.DataFrame(rows).to_csv("bounds.csv", index=False)
    df = pd.DataFrame(rows)
    print(
        df[(df.n == df.r * 8) & df.p.isin([0.4, 0.45, 0.48, 0.49])][
            ["n", "p", "K_upper", "by_h", "by_res", "by_res_elementary", "lower"]
        ]
    )
