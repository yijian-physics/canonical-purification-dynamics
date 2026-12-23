"""Auxiliary, post-freeze sensitivity to reducing the local defect space.

Run in an isolated process. Only the projected residual changes. No reference
quantity, observer or model parameter participates in the correction.
"""

from unittest.mock import patch
import sys, threading, json
import numpy as np
from ..context_corrected_lift.predict import matrices, paired, adj
from . import solver, mesh
from .mesh import HERE, save, sha

norm = np.linalg.norm


def projected(x, w, K, t, G, iterations, fraction):
    b = matrices(x, w)
    y = matrices(t, w)
    r, d, _ = y.shape
    k = int(fraction * d)
    assert 0 < k < d and r <= 4
    M = (y @ adj(y)).sum(0)
    s, U = np.linalg.eigh((M + adj(M)) * 0.5)
    s = np.sqrt(np.maximum(s[-k:], 0.0))
    U = U[:, -k:]
    inv = 0.85 / (s[:, None] + s + max(0.002 * s[-1], 1e-13))

    def compress(A):
        return (G @ (A[:, None] @ adj(A)).reshape(r * r, k * k)).reshape(r, k, k)

    c = sum(compress((adj(U) @ h) @ b) for h in K)
    prev = y
    best = None
    log = []
    for j in range(iterations + 1):
        err = c - compress(adj(U) @ y)
        metric = norm(err)
        if not np.isfinite(metric):
            raise ArithmeticError("nonfinite defect")
        log.append(metric)
        if best is None or metric < best[0]:
            best = metric, y, j
        if metric < 1e-12 or j == iterations or metric > 10 * best[0]:
            break
        shift = U @ (err * inv) @ adj(U)
        prev, y = y, y + shift + 0.38 * (y - prev)
    return paired(best[1], x, w), dict(projected=log, picked=best[2], tested=k, full=d)


CASES = [(i, f) for i in [24, 2] for f in [0.5, 0.75]]


def path(i, f):
    return HERE / "sensitivity" / f"{i}-{int(100 * f)}.json.gz"


def run(i, f):
    def refine(*args):
        return projected(*args, fraction=f)

    with patch.object(solver, "refine", refine):
        r = mesh.run(i, "sweep")
    r.update(fraction=f, sketch=sha(__file__))
    save(path(i, f), r)
    print(
        i,
        f,
        r["seconds"],
        max(max(z["post"], z.get("continuous", 0.0)) for z in r["seq"]) + 2e-6,
        flush=True,
    )


if __name__ == "__main__":
    threading.Thread(target=mesh.m.watchdog, daemon=True).start()
    (HERE / "sensitivity").mkdir(exist_ok=True)
    for j in map(int, sys.argv[1:]):
        i, f = CASES[j]
        if not path(i, f).exists():
            run(i, f)
