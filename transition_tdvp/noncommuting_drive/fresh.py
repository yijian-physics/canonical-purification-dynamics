"""Separate one-map diagnostics. Use the predeclared union of later width maxima."""

import sys

import numpy as np

from ..multilayer_scaling.config import read
from ..multilayer_scaling.worker import digest, record
from ..multilayer_scaling.driven import matrix
from .grade import grade, scored, principal
from .launch import launch, check
from .protocol import DATA, WORK, N, ORDER, METHODS, log
from .reference import path


def select(c, m):
    r = read(log(c + "-" + m))
    scores = read(scored(c + "-" + m))["rows"]
    stops = [x["event"] for x in scores if x["point"] != "pass"]
    if r["stop"] != "complete":
        stops.append(r["calls"][-1]["event"])
    if not stops:
        return {}
    rows = read(path(c))["rows"]
    first = min(stops)
    after = rows[first - 1]["layer"] if first else 0
    points = {}
    for layer in range(after + 1, 6):
        maps = [x for x in rows if x["layer"] == layer and x["op"] == "bath"]
        for w in (4, 6):
            event = max(maps, key=lambda x: x[f"L{w}"])["event"]
            points.setdefault(event, []).append(w)
    return points


def decompose(root):
    """TT-SVD on paired spin indices with a total 8e-8 truncation budget."""
    order = [i for j in range(N) for i in (j, N + j)]
    a = root.reshape((2,) * (2 * N)).transpose(order).reshape(1, -1)
    tensors = []
    for _ in range(N - 1):
        u, s, v = np.linalg.svd(a.reshape(4 * len(a), -1), full_matrices=False)
        r = max(1, int(np.count_nonzero(np.cumsum(s[::-1] ** 2) > (8e-8) ** 2 / (N - 1))))
        tensors.append(u[:, :r].reshape(-1, 4, r).copy())
        a = s[:r, None] * v[:r]
    tensors.append(a.reshape(-1, 4, 1))
    return tensors


def probe(c, m, i):
    tag = f"fresh-{c}-{m}-{i}"
    before = principal(c, i - 1)
    y = decompose(before)
    assert np.linalg.norm(matrix(y) - before) < 1e-7
    src = WORK / tag / "pre.npz"
    record(y, src)
    e = read(DATA / "plan.json")["configs"][c]["events"][i - 1]
    assert e["op"] == "bath"
    launch(tag, m, src, digest(y), [e])
    grade(c, m, tag, i - 1, src)


if __name__ == "__main__":
    check()
    for c in sys.argv[2:] or ORDER:
        for m in METHODS if sys.argv[1] == "both" else [sys.argv[1]]:
            for i in select(c, m):
                if not scored(f"fresh-{c}-{m}-{i}").exists():
                    probe(c, m, i)
