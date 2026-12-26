"""Recontract completed runs. Central and common offset-average diagnostics."""

from core import load
from mirror import project
from entropy import entropy
from observe import covariance
from ope import step, A, P, Q, I, Z
from pathlib import Path
import numpy as np, re, sys, csv
from xmean import save

W = np.kron(Z, I)


def scan(name, p, cap, src):
    y, odd = project(load(name))
    n = len(y)
    g = covariance(n)
    t = [np.ascontiguousarray(a.transpose(1, 0, 2)) for a in y]
    l = [np.ones((1, 1))]
    rr = [np.ones((1, 1))]
    for a in t:
        l.append(step(a, l[-1]))
    for a in t[::-1]:
        rr.append(step(a.transpose(0, 2, 1), rr[-1]))
    rr = rr[::-1]
    assert abs(l[-1].item() - 1) < 1.0e-8

    def corr(i, j, o):
        e = step(t[i], l[i], o)
        for k in range(i + 1, j):
            e = step(t[k], e)
        e = step(t[j], e, o)
        return np.vdot(e, rr[j + 1])

    def string(i, j):
        e = l[i]
        for k in range(i, j):
            e = step(t[k], e, W)
        return np.vdot(e, rr[j])

    s = entropy(y)
    mz = max([abs(np.vdot(step(a, l[i], W), rr[i + 1]) - g[i, i]) for i, a in enumerate(t)])
    # Center plus offsets. Keep the previous averaging convention.
    for r in sorted(set((n // 16, n // 8, n // 4, n // 2, 4, 8, 16, 32, 64))):
        if r > n // 2:
            continue
        off = range(-n // 16, n // 16) if r in [n // 16, n // 8, n // 4] else [0]
        vals = []
        for o in off:
            i = (n - r) // 2 + o
            j = i + r
            C = np.linalg.det(-g[i + 1 : j + 1, i:j])
            G = corr(i, j, P)
            xx = corr(i, j, A)
            vals.append([C, C**2, G, xx])
            if o == 0:
                ratio = string(i, j) / np.linalg.det(g[i:j, i:j])
                cent = vals[-1]
        for avg, (C, c2, G, xx) in [("center", cent)] + (
            [("mean", np.mean(vals, axis=0))] if len(vals) > 1 else []
        ):
            yield dict(
                label=name,
                init=src,
                n=n,
                cap=cap,
                p=p,
                r=r,
                frac=r / n,
                kind=avg,
                C0=C,
                C2=c2,
                G=G,
                T=G / C,
                U=G / c2,
                XXratio=xx / (C * (1 - 2 * p) ** 2),
                DcenterRatio=ratio,
                maxZ=mz,
                odd=odd,
                S=s,
            )
