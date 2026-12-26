"""Exact ED coefficient, dense-root extrapolation, and independent sampling check."""

import numpy as np, scipy.sparse as sp
import scipy.sparse.linalg as sla
from zsix import sam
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

    Y = [aff(t) for t in [0.05, 0.025]]
    for _, r, _, _, C, _, _, K, se, k6, se6, _ in sam(n, 200000, 936213 + n):
        u = (1 << ((n - r) // 2)) | (1 << ((n - r) // 2 + r))
        j = np.searchsorted(e, e ^ u)
        assert abs(C - x @ x[j]) < 1.0e-10
        c = 0.5 * ((x * x[j]) @ np.sum((H - H[np.ix_(j, j)]) ** 2, axis=1)) / C
        p = [(1 - (y * y[np.ix_(j, j)]).sum() / C) / t**4 for y, t in zip(Y, [0.05, 0.025])]
        A = x[:, None] * H
        B = -(A @ A) / (x[None, :] + x[:, None]) * (d == 2)
        D = B / x[:, None]
        c6 = ((x * x[j]) @ np.sum((H - H[np.ix_(j, j)]) * (D - D[np.ix_(j, j)]), axis=1)) / C
        cext = (4 * (p[1] - c) / (0.025**2) - (p[0] - c) / (0.05**2)) / 3
        print("ED, extrapolated, MC, SE", c6, cext, k6, se6)
        assert abs(cext - c6) < 0.002 and abs(k6 - c6) < 5 * se6
        yield (n, r, C, c, c6, cext, k6, se6)


if __name__ == "__main__":
    with open("zcheck6.csv", "w") as f:
        out = csv.writer(f)
        out.writerow("N,r,C0,K_ED,K6_ED,K6_Richardson,K6_MC,K6_SE".split(","))
        for n in [8, 10]:
            for row in verify(n):
                print(row, flush=True)
                out.writerow(row)
