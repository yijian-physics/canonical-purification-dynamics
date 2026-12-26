"""Independent postprocessing of the MPS. Central, position-averaged, and local checks."""

from probes import *
from observe import gswindow
from zscan import scan
from pathlib import Path
from functools import lru_cache
import csv, re


def window(v, l, r, start, width=4):
    x = v[start]
    for a in v[start + 1 : start + width]:
        x = (x.reshape(-1, x.shape[-1]) @ a.reshape(len(a), -1)).reshape(len(x), -1, a.shape[-1])
    ll, pr = x.shape[0], x.shape[2]
    y = (l[start] @ x.reshape(ll, -1)).reshape(-1, pr) @ r[start + width]

    def sh(z):
        return (
            z.reshape((ll,) + (2, 2) * width + (pr,))
            .transpose(
                tuple(range(1, width * 2, 2))
                + (0,)
                + tuple(range(2, width * 2 + 1, 2))
                + (2 * width + 1,)
            )
            .reshape(2**width, -1)
        )

    rho = sh(x) @ sh(y).T
    assert abs(np.trace(rho) - 1) < 1.0e-8 and abs(rho - rho.T).max() < 1.0e-8
    return (rho + rho.T) * 0.5


def exact(g, start, width, p):
    x = np.arange(2**width)
    return gswindow(g, start, width) * (1 - 2 * p) ** np.bitwise_count(x[:, None] ^ x[None, :])


def extras(label, p):
    y, odd = ref(load(label))
    n = len(y)
    g = covariance(n)
    t = [np.ascontiguousarray(a.transpose(1, 0, 2)) for a in y]
    l = [np.ones((1, 1))]
    r = [np.ones((1, 1))]
    for a in t:
        l.append(opstep(a, l[-1]))
    for a in t[::-1]:
        r.append(opstep(a.transpose(0, 2, 1), r[-1]))
    r = r[::-1]
    dd = []
    for m in (n // 4, n // 2, n * 3 // 4):
        z = window(y, l, r, m - 2, 4)
        a = exact(g, m - 2, 4, p)
        dd.append(abs(np.linalg.eigvalsh(z - a)).sum() * 0.5)
    nn = []
    for i in range(n - 1):
        val = np.vdot(opstep(t[i + 1], opstep(t[i], l[i], A), A), r[i + 2])
        nn.append(abs(val / (-((1 - 2 * p) ** 2) * g[i + 1, i]) - 1))
    return dict(window4max=max(dd), nnmax=max(nn), nnbulk=max(nn[n // 4 : n * 3 // 4]))
