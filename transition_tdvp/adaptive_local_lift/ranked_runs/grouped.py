"""Trace-norm certificate using local pairs for the dual weighting matrix."""

from pathlib import Path
import threading
from time import perf_counter
import numpy as np
from .refine import T, trial, coupled, sharper, layer, cross, protocol
from .early import basis
from .higher import square


def pair_tensor(a, b):
    l, _, r = a.shape
    x = a.reshape(l * 10, r) @ b.reshape(r, -1)
    y = np.zeros((l, 16, 16, b.shape[-1]), complex)
    bit = basis.KEEP
    row = np.add.outer(4 * (bit // 4), bit // 4)
    col = np.add.outer(4 * (bit % 4), bit % 4)
    y[:, row, col, :] = x.reshape(l, 10, 10, b.shape[-1])
    return y


def weight(a, w):
    return (w @ a.reshape(len(a), 16, -1)).reshape(len(a), 256, -1)


def optimize(x, ridge):
    m = x.transpose(1, 0, 2, 3).reshape(16, -1)
    d, u = np.linalg.eigh(m @ m.conj().T)
    v = np.sqrt(np.maximum(d, 0.0))
    p = (1 - ridge) * v / v.sum() + ridge / 16
    return (u / np.sqrt(p)) @ u.conj().T


def paired(x, ridge, sweeps):
    cores = [pair_tensor(a, b) for a, b in zip(x[::2], x[1::2])]
    ws = [4 * np.eye(16)] * len(cores)
    unit = np.ones((1, 1))
    for _ in range(sweeps):
        right = [unit]
        for a, w in zip(cores[:0:-1], ws[:0:-1]):
            right.append(sharper.next_env(right[-1], weight(a, w).transpose(2, 1, 0)))
        left = unit
        for i, a in enumerate(cores):
            center = (left @ a.reshape(len(a), -1)).reshape(len(left), 16, 16, -1) @ right.pop().T
            ws[i] = optimize(center, ridge)
            left = sharper.next_env(left, weight(a, ws[i]))
    return np.linalg.norm(left)


def run(t):
    start = perf_counter()
    a, info = coupled.taylor(8, t, budget=1.0e-13, tol=1.0e-14)
    old = trial(t, 2, 2, 1.0e-8)
    w = coupled.fit(8, t, 0.25, 1.0e-5, 1.0e-6)
    z = trial(t, 2, 2, 1.0e-8, 24)
    sign = coupled.chain_distance(z, coupled.square(w))
    gap = coupled.chain_distance(z, old)
    err, cut = coupled.truncate(sharper.difference(a, list(square(z))), 1.0e-13, ceiling=96)
    for ridge in (0.003, 0.0003):
        weighted = paired(err, ridge, 3)
        d = (
            np.sqrt(256 * (info["tail"] + info["rounding"] + cut) + weighted)
            + (1 + np.sqrt(2)) * sign
        )
        yield dict(
            t=t,
            ceiling=24,
            ridge=ridge,
            **info,
            sign=sign,
            gap=gap,
            weighted=weighted,
            cut=cut,
            delta=d,
            total=d + gap,
            rss_mib=protocol.rss(),
            cumulative_s=perf_counter() - start,
        )


if __name__ == "__main__":
    layer.threads()
    threading.Thread(target=cross.watchdog, daemon=True).start()
    rows = []
    for row in run(T):
        print(row, flush=True)
        rows.append(row)
        protocol.save(Path(__file__).with_name("grouped.csv"), rows)
