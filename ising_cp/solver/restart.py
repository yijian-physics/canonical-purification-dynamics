"""Atomic sweep checkpoints. Uses numeric arrays and JSON only."""

from pathlib import Path
import numpy as np


def save_progress(path, signature, step, error, a, labs):
    path = Path(path)
    tmp = path.with_suffix(".tmp.npz")
    d = dict(signature=signature, step=step, error=error)
    for j, t in enumerate(a):
        d[f"a{j}"] = t
    for j, l in enumerate(labs):
        for k, x in enumerate(l):
            d[f"l{j}_{k}"] = x
    np.savez(tmp, **d)
    tmp.replace(path)


def read_progress(path, signature, n):
    with np.load(path, allow_pickle=False) as d:
        if str(d["signature"]) != signature:
            raise ValueError(
                "The saved run parameters and continuation schedule differ from this run"
            )
        a = [d[f"a{j}"] for j in range(n)]
        labs = [tuple(d[f"l{j}_{k}"] for k in range(3)) for j in range(n + 1)]
        return int(d["step"]), float(d["error"]), a, labs
