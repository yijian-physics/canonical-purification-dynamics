"""Physical CMI lower bounds from full coupled real TT Taylor evolution."""

import json
import sys
from time import perf_counter as now
from time import process_time

import numpy as np

from ...interacting_scaling.probes.observe import initialize, rss
from ...rank_controlled_siip.reference.coupled import truncate
from . import BANK, HERE, TC, basis, core
from .geometry import local_gain, marginal, start


def chart():
    q = np.eye(10, dtype=complex)
    for i, j in [(1, 3), (2, 6), (5, 7)]:
        q[np.ix_([i, j], [i, j])] = np.asarray([[1, 1j], [1, -1j]]) / np.sqrt(2.0)
    return q


Q = chart()
L = (Q.conj().T @ basis._local() @ Q).real
Z = Q.conj().T @ (basis._Z[basis.KEEP // 4, None] * Q)
VAC = (Q.conj().T @ basis._VAC).real.reshape(1, 10, 1)


def apply(cores, v, h):
    result = []
    for i, a in enumerate(cores):
        l, _, r = a.shape
        b = np.zeros((4 * l, 10, 4 * r))
        b[:l, :, :r] = a
        b[3 * l :, :, 3 * r :] = a
        b[:l, :, 3 * r :] = h * (L @ a)
        x = Z.real @ a
        y = Z.imag @ a
        b[:l, :, r : 2 * r] = 2 * v * h * x
        b[:l, :, 2 * r : 3 * r] = 2 * v * h * y
        b[l : 2 * l, :, 3 * r :] = y
        b[2 * l : 3 * l, :, 3 * r :] = x
        if i == 0:
            b = b[:l]
        if i == len(cores) - 1:
            b = b[:, :, 3 * r :]
        result.append(b)
    return result


def add(x, y):
    out = [np.concatenate([x[0], y[0]], axis=2)]
    for a, b in zip(x[1:-1], y[1:-1]):
        c = np.zeros((len(a) + len(b), 10, a.shape[-1] + b.shape[-1]))
        c[: len(a), :, : a.shape[-1]] = a
        c[len(a) :, :, a.shape[-1] :] = b
        out.append(c)
    return out + [np.concatenate([x[-1], y[-1]], axis=0)]


def advance(x, h, v, cut, cap):
    a = core.degree(len(x), v, h, 1.0e-10)[0]
    err = 0.0
    t = x
    rows = []
    for k in range(1, 41):
        t, innov = truncate(apply(t, v, h / k), cut, cap)
        x, loss = truncate(add(x, t), cut, cap)
        tail = a * np.linalg.norm(t[-1]) / (k + 1)
        err += innov + loss
        rows.append([innov, loss, tail, max(u.shape[-1] for u in t), max(u.shape[-1] for u in x)])
        if tail < cut:
            break
    return x, err + tail, rows


def lower_bound(x, error):
    y = [Q @ b for b in x]
    y[0] *= 0.5 * (1 + basis.F[:, None])
    a = basis.embed(y)
    res = {}
    for w in [4, 6, 8, 10]:
        l = start(len(a), 2, 3, w)
        gain, eps = local_gain(marginal(a, l, w), 2 - l, 3, 0.5, error)
        res[w] = dict(left=l, gain=gain, error=eps)
    for w in [4, 6, 8]:
        s = res[w]
        s["lower"] = max(
            0.0,
            max(v["gain"] - v["error"] for k, v in res.items() if k > w) - s["gain"] - s["error"],
        )
    return res


def series(n, v, cut, cap, steps, limit=570):
    start = now()
    cpu = process_time()
    m = n // 2
    x = [VAC] * m
    err = 0.0
    ledger = []
    complete = False
    key = f"n{n}v{v:g}_c{cut:g}_b{cap}_s{steps}"
    bank = BANK / "tail"
    dest = HERE / "bounds"
    dest.mkdir(parents=True, exist_ok=True)
    bank.mkdir(parents=True, exist_ok=True)
    path = dest / (key + ".json")
    if path.exists():
        return
    for j in range(steps):
        x, inc, rows = advance(x, TC / steps, v, cut, cap)
        err += inc
        ledger.append(dict(rows=rows, inc=inc, elapsed=now() - start))
        print(
            key,
            j,
            len(rows),
            round(err, 12),
            round(2**m * err, 9),
            max(a.shape[-1] for a in x),
            round(now() - start, 3),
            rss(),
            flush=True,
        )
        if now() - start >= limit or 2**m * err > 0.002:
            break
    complete = len(ledger) == steps
    e = 2**m * (err + 2.0e-12)
    if complete:
        np.savez(bank / (key + ".npz"), *x)
        losses = lower_bound(x, e)
    else:
        losses = None
    obj = dict(
        n=n,
        v=v,
        t=TC,
        cut=cut,
        cap=cap,
        steps=steps,
        ledger=ledger,
        complete=complete,
        trace=e,
        loss=losses,
        wall=now() - start,
        cpu=process_time() - cpu,
        rss=rss(),
        limit=limit,
    )
    print(key, losses, flush=True)
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    initialize()
    series(
        int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    )
