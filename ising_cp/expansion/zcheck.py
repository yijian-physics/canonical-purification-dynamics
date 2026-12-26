"""Exact ED coefficient, dense-root extrapolation, and independent sampling check."""

import numpy as np, scipy.sparse as sp
import scipy.sparse.linalg as sla
from zcoeff import sam
import csv


def verify(n):
    e = np.arange(1 << n)
    e = e[np.bitwise_count(e) % 2 == 0]
    i = np.arange(len(e))
    h = sp.diags(2.0 * np.bitwise_count(e) - n, format="csr")
    for j in range(n - 1):
        h += sp.csr_matrix(
            (-np.ones(len(e)), (i, np.searchsorted(e, e ^ (3 << j)))), shape=h.shape
        )
    _, x = sla.eigsh(h, k=1, which="SA", v0=np.ones(len(e)), tol=2e-15)
    x = np.abs(x.ravel())
    d = np.bitwise_count(e[:, None] ^ e[None, :])
    H = x[None, :] / (x[:, None] + x[None, :]) * (d == 2)

    def aff(t):
        w, v = np.linalg.eigh(x[:, None] * x[None, :] * t**d)
        return (v * np.sqrt(w)) @ v.T

    Y = [aff(t) for t in [0.02, 0.01]]
    for _, r, _, _, C, _, _, K, se, _, _ in sam(n, 200000, 936213 + n):
        u = (1 << ((n - r) // 2)) | (1 << ((n - r) // 2 + r))
        j = np.searchsorted(e, e ^ u)
        assert abs(C - x @ x[j]) < 1.0e-10
        c = 0.5 * ((x * x[j]) @ np.sum((H - H[np.ix_(j, j)]) ** 2, axis=1)) / C
        p = [(1 - (y * y[np.ix_(j, j)]).sum() / C) / t**4 for y, t in zip(Y, [0.02, 0.01])]
        cext = (4 * p[1] - p[0]) / 3
        assert abs(cext - c) < 0.0005 and abs(K - c) < 5 * se
        yield (n, r, C, c, *p, cext, K, se)


if __name__ == "__main__":
    with open("zcheck.csv", "w") as f:
        out = csv.writer(f)
        out.writerow("N,r,C0,K_ED,K_t020,K_t010,K_Richardson,K_MC,K_SE".split(","))
        for n in [6, 8, 10]:
            for row in verify(n):
                print(row, flush=True)
                out.writerow(row)
