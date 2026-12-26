"""Local input, output, and precision controls for the block solver."""

import os, sys, time, json
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from scipy import sparse
from scipy.sparse.linalg import eigsh
from fastgs import build

OUT = Path(os.getenv("ROOTS", "roots"))
OUT.mkdir(parents=True, exist_ok=True)


@dataclass
class Params:
    cap: int = 24
    steps: int = 3
    iters: int = 10
    shift: float = 0.006
    stop: float = 0.00005
    rtol: float = 0.0004


def save(y, label):
    np.savez(OUT / (label + ".npz"), *y)


def load(label):
    with np.load(OUT / (label + ".npz")) as f:
        return [f[k] for k in f.files]


def mps(n, D):
    fn = Path(f"cpcheck_{n}_{D}.npz")
    if not fn.exists():
        u, e = build(n, D)
        np.savez(fn, *u, e=e)
    with np.load(fn) as f:
        return [f[f"arr_{i}"] for i in range(n)], float(f["e"])


def ground(n):
    k = np.array([i for i in range(2**n) if i.bit_count() % 2 == 0])
    h = sparse.diags([2.0 * int(i).bit_count() - n for i in k], format="csr")
    for j in range(n - 1):
        ix = np.arange(len(k))
        h += sparse.csr_matrix(
            (-np.ones(len(k)), (ix, np.searchsorted(k, k ^ (3 << j)))), shape=h.shape
        )
    e, v = eigsh(h, 1, which="SA", v0=np.ones(len(k)), tol=1.0e-14)
    return k, abs(v.ravel()), float(e[0])
