"""Batched supported local response and the original transport in one eigenbasis."""

import numpy as np
from ..context_corrected_lift.predict import adj, matrices, paired, frame, transport

norm = np.linalg.norm


def response(x, k, K, alpha=1.0):
    b = matrices(x, k)
    a = (b @ adj(b)).sum(0)
    c = sum(g @ a @ adj(g) for g in K)
    s, Q = np.linalg.eigh((c + adj(c)) * 0.5)
    keep = s > s[-1] * 2e-14
    roots = np.sqrt(np.where(keep, s, 0))
    inv = 1 / np.where(keep, roots, 1) * keep
    h = frame(a)
    R = sum(g @ (b @ h) @ adj(g) for g in K)
    L = sum(g @ (h @ b) @ adj(g) for g in K)
    r, l = [adj(Q) @ f @ Q for f in (R, L)]
    d = roots[:, None] + roots
    invsum = 1 / np.where(d > 0, d, 1) * (d > 0)
    raw = r + l
    lin = raw * invsum
    tran = (r * inv + inv[:, None] * l) * 0.5
    pred = tran + alpha * (lin - tran)
    info = dict(
        condition=roots[-1] / roots[keep][0],
        null_rhs=norm(raw * (d == 0)),
        discard_c=norm(s[~keep]),
        near_null=norm(lin * (d < roots[-1] * 1e-5)),
        linear_shift=norm(lin - tran),
        regularization=norm(raw - lin * d),
    )
    return paired(Q @ pred @ adj(Q), x, k), info


def metric(r, err, ridge=1e-7):
    s, Q = np.linalg.eigh((r + adj(r)) * 0.5)
    return Q @ ((adj(Q) @ err @ Q) / (np.maximum(s[:, None] + s, 0) + ridge)) @ adj(Q)


def tangent(x, k, H):
    b = matrices(x, k)
    return paired(0.5 * (H @ b + b @ H), x, k)


def estimate(x, k, K, alpha=0.7, balance=1.0):
    y, info = response(x, k, K, alpha)
    a = matrices(x, k)
    rho = (a @ adj(a)).sum(0)
    c = sum(g @ rho @ adj(g) for g in K)
    b = matrices(y, k)
    model = (b @ adj(b)).sum(0)
    H = metric(model, c - model)
    dx = tangent(y, k, H)
    size = norm(dx)
    eta = min(balance, 0.03 / (size + 1e-30))
    info.update(balance=size, damping=eta)
    return y + eta * dx, info
