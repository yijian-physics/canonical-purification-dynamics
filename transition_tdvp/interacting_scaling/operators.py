"""Physical operator adapter for the benchmark. No observer imports."""

import numpy as np


def physical(op, theta=0):
    d = op.width
    i = np.eye(1 << d)
    f = i[np.arange(len(i)) ^ ((1 << (d - 1)) | 1)]
    a = op.arg
    s = 1 - 2 * (np.arange(len(i)) & 1)
    if d > 1:
        s = s * (1 - 2 * (np.arange(len(i)) >> (d - 1)))
    z = np.diag(s)
    mix = op.kind in ("mix", "xnoise", "znoise")
    if mix:
        ops = [np.sqrt(1 - a) * i, np.sqrt(a) * (z if op.kind == "znoise" else f)]
    elif op.kind in ("z", "zz"):
        ops = [np.diag(np.exp(-1j * a * s))]
    elif op.kind == "xx":
        ops = [np.cos(a) * i - 1j * np.sin(a) * f]
    elif op.kind == "w":
        ops = [f]
    else:
        raise ValueError(op)
    if theta:
        r = np.exp(1j * theta * np.array([bin(k).count("1") for k in range(len(i))]))
        ops = [r[:, None] * x * r.conj()[None, :] for x in ops]
    return mix, ops if mix else ops[0]
