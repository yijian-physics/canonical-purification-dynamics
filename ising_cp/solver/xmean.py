"""Connected correlations in real doubled MPS. Site axes are left, (ket,bra), right.
The main contractions are run by measure_run.py.
"""

import numpy as np
import csv
from pathlib import Path
from functools import lru_cache

I = np.eye(2)
X = I[::-1]
Z = np.diag((1.0, -1.0))
J = Z @ X
D = np.kron
ops = {
    "X": D(X, I),
    "Xm": (D(X, I) - D(I, X)) / np.sqrt(2),
    "Z": D(Z, I),
    "Zm": (D(Z, I) - D(I, Z)) / np.sqrt(2),
    "QX": D(X, X),
    "QZ": D(Z, Z),
    "QY": D(J, J),
    "Y": D(J, I),
    "Yp": (D(J, I) + D(I, J)) / np.sqrt(2),
    "YZp": (D(J, Z) + D(Z, J)) / np.sqrt(2),
}


def read(path, project=True):
    with np.load(path) as f:
        y = [f["arr_" + str(j)] for j in range(len(f.files))]
    if project:
        w = []
        for k, t in enumerate(y):
            v = y[-k - 1].transpose(2, 1, 0)
            if k == 0:
                w.append(np.concatenate([t, v], axis=2))
            elif k == len(y) - 1:
                w.append(np.concatenate([t, v], axis=0))
            else:
                a = np.zeros((len(t) + len(v), 4, t.shape[-1] + v.shape[-1]))
                a[: len(t), :, : t.shape[-1]] = t
                a[len(t) :, :, t.shape[-1] :] = v
                w.append(a)
        y = w
    return list(map(np.ascontiguousarray, y))


def env(y):
    b = [np.ones((1, 1))]
    for t in y:
        b.append(move(b[-1], t))
    return b


def move(e, t):
    return sum(a.T @ e @ a for a in t.transpose(1, 0, 2))


def centered(e, t, f, norm, operators=ops):
    mats = t.transpose(1, 0, 2)
    a = np.array([u.T @ e @ v for u in mats for v in mats])
    h = (
        np.array(list(operators.values())).reshape(len(operators), -1) @ a.reshape(16, -1)
    ).reshape(-1, t.shape[2], t.shape[2]) / np.sqrt(norm)
    means = np.sum(h * f, axis=(1, 2))
    return h - means[:, None, None] * move(e, t) / norm


@lru_cache(None)
def g(n):
    u, _, v = np.linalg.svd(np.eye(n) - np.eye(n, k=-1))
    return u @ v


def test(y, p=0.25, channel="X"):
    n = len(y)
    a = env(y)
    b = env([t.transpose(2, 1, 0) for t in y[::-1]])[::-1]
    norm = a[-1].item()
    offs = range(-n // 16, n // 16)
    pairs = {}
    for r in (n // 16, n // 8, n // 4):
        for o in offs:
            i = (n - r) // 2 + o
            pairs.setdefault(i, []).append(i + r)
    h = (1 - 2 * p) ** 2
    m = g(n)
    rr = {}
    for i, js in pairs.items():
        l = centered(a[i], y[i], b[i + 1], norm)
        k = i + 1
        for j in sorted(js):
            while k < j:
                l = move(l, y[k])
                k += 1
            if j not in rr:
                rr[j] = centered(b[j + 1], y[j].transpose(2, 1, 0), a[j], norm)
            values = (l * rr[j]).sum(axis=(1, 2))
            row = dict(n=n, r=j - i, r_N=(j - i) / n, i=i, j=j)
            row.update(zip(ops, values))
            # J=iY, so correlators with one J on each site need an additional sign.
            for t in ("Y", "Yp", "YZp"):
                row[t] *= -1
            for t in ("X", "Z"):
                row[t + "cross"] = row[t] - row[t + "m"]
            row["Xref"] = np.linalg.det(-m[i + 1 : j + 1, i:j]) * (h if channel == "Z" else 1.0)
            row["Zref"] = -m[i, j] * m[j, i] * (h if channel == "X" else 1.0)
            row["Yref"] = np.linalg.det(-m[i:j, i + 1 : j + 1]) * h
            row["QXref_p0"] = np.linalg.det(-m[i + 1 : j + 1, i:j]) ** 2
            yield row


def save(rows, out):
    with open(out, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
