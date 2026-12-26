import numpy as np


def plan(pl, pr, d, F):
    # u,w: parity at the output left ket and bra. u',w': same at the right.
    # Keep only compatible internal v,v' for the matrix index between the two factors.
    L = len(pl)
    R = len(pr)
    qp = np.array([i.bit_count() % 2 for i in range(d)])
    odd = (pl[:, None] // 2) ^ qp
    out = []
    for U in range(2):
        for w in range(2):
            rows = np.where(((odd == U) & (pl[:, None] % 2 == w)).ravel())[0]
            cols = np.where(((pr[None, :] // 2 == U) & ((qp[:, None] ^ (pr % 2)) == w)).ravel())[
                0
            ]
            yy = np.where(pr // 2 == U)[0]
            if not len(rows) * len(cols):
                continue
            sub = []
            for V in range(2):
                bk = np.where(((pl[:, None] % 2 == w) & (odd == V)).ravel())[0]
                a = np.where(pr == 2 * U + V)[0]
                b = np.where(pr // 2 == V)[0]
                if not len(bk) * len(a) * len(b):
                    continue
                f = F[np.ix_(yy, a, b)].reshape(len(yy) * len(a), len(b)).T.copy()
                ins = ((bk[:, None] // d * R + a[None, :]) * d + (bk % d)[:, None]).ravel()
                ivec = (
                    (bk[:, None, None] * d + np.arange(d)[None, :, None]) * R + b[None, None, :]
                ).ravel()
                sel = np.searchsorted(yy, cols % R) * d + (cols // R)
                sub.append((ins, ivec, len(bk), len(a), len(b), f, sel))
            out.append((np.ix_(rows, cols), rows, sub))
    return out


def build(u, plan_, d):
    parts = [
        (ix, [(u[np.ix_(rows, ins)], iv, n, m, k, f, sel) for ins, iv, n, m, k, f, sel in sub])
        for ix, rows, sub in plan_
    ]

    def left(v):
        l, _, _, r = v.shape
        y = np.zeros((l * d, d * r))
        v = v.ravel()
        for ix, sub in parts:
            z = 0
            for a, index, n, m, k, f, sel in sub:
                g = (v[index].reshape(n * d, k) @ f).reshape(n, d, -1, m)
                b = g.transpose(2, 1, 0, 3).reshape(-1, n * m)[sel]
                z += a @ b.T
            y[ix] = z
        return y.reshape(l, d, d, r)

    return left
