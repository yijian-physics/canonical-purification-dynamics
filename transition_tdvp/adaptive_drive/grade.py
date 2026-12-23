"""Offline scoring including sectors outside the reference support."""

import sys
import time
from functools import lru_cache

import numpy as np
from scipy import sparse

from ..multilayer_scaling.driven import matrix, ROOT_RADIUS
from ..multilayer_scaling.grade import assess
from ..multilayer_scaling.worker import digest, load
from ..noncommuting_drive.grade import principal
from .design import CASES, POLICIES, config, graded, raw, tag, parent, read, save


@lru_cache(4)
def common(c):
    y = load(parent.source(c))
    assert digest(y) == config(c)["digest"]
    return assess(float(np.linalg.norm(matrix(y) - principal(c, 0))), ROOT_RADIUS)


def kick(e, before, after, goal, prev, metadata):
    j = e["j"]
    u = parent.decode(e["U"])
    full = sparse.kron(
        sparse.kron(sparse.eye(2**j), u), sparse.eye(2 ** (parent.N - 3 - j)), format="csr"
    )
    exact = full @ before @ full.getH()
    pre = float(np.linalg.norm(exact - goal))
    assert abs(pre - prev) < ROOT_RADIUS
    gap = float(np.linalg.norm(exact - after))
    tail = metadata["discard"]
    length = float(np.linalg.norm(exact))
    predicted = np.hypot(np.sqrt(tail), 1 - np.sqrt(length**2 - tail))
    assert abs(predicted - gap) < 1e-9
    return dict(pre=prev, exact=pre, shift=gap, discard=tail)


def score(c, key):
    t = tag(c, key)
    path = raw(t)
    r = read(path)
    assert r["stop"] != "interrupted"
    first = common(c)
    assert first["point"] == "pass"
    previous = None
    samples = []
    cfg = config(c)
    for i in range(len(r["calls"]) + 1):
        x = r["calls"][i - 1] if i else {}
        if i and "output" not in x:
            break
        y = load(parent.snap(t, i))
        h = digest(y)
        assert h == (x["output"] if i else r["entered"])
        a = matrix(y)
        target = principal(c, i)
        g = assess(float(np.linalg.norm(a - target)), ROOT_RADIUS)
        g.update(event=i, digest=h, norm=float(np.linalg.norm(a)))
        if x.get("op") == "kick":
            g["audit"] = kick(
                cfg["events"][i - 1], previous, a, target, samples[-1]["raw"], x["info"]
            )
        samples.append(g)
        previous = a if i < 29 and cfg["events"][i]["op"] == "kick" else None
        del target, a
    result = dict(case=c, policy=key, log=parent.sha(path), common=first, states=samples)
    save(graded(t), result)
    print(
        t,
        r["stop"],
        len(samples) - 1,
        "peak %",
        round(max(x["upper"] for x in samples) * 100, 5),
        "first",
        next((x["event"] for x in samples if x["point"] != "pass"), None),
        flush=True,
    )


if __name__ == "__main__":
    wait = "watch" in sys.argv
    jobs = [(c, k) for c in CASES for k in POLICIES if not graded(tag(c, k)).exists()]
    while jobs:
        for c, key in jobs.copy():
            f = raw(tag(c, key))
            if wait and (
                not f.exists()
                or read(f)["stop"] == "interrupted"
                or not (parent.WORK / "roots" / c / "29.npy").exists()
            ):
                continue
            score(c, key)
            jobs.remove((c, key))
        if wait and jobs:
            time.sleep(2)
