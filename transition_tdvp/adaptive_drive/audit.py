"""Recontract every output of the cheapest passing runs in a second tensor order."""

import csv
import sys
import numpy as np
from ..multilayer_scaling.worker import digest, load
from ..noncommuting_drive.replay import contract
from ..noncommuting_drive.reference import rootfile, path
from .design import DATA, config, graded, tag, parent, read, save


def winners():
    with (DATA / "best.csv").open() as f:
        for row in csv.DictReader(f):
            for method in ["lift", "siip"]:
                k = row[method + "_policy"]
                if k:
                    yield row["case"], k


def recompute(c, k):
    t = tag(c, k)
    samples = read(graded(t))
    parity = np.array([bin(i).count("1") % 2 == 0 for i in range(2**parent.N)])
    sub = np.ix_(parity, parity)
    gaps = []
    ref = read(path(c))
    for i, row in enumerate([samples["common"], *samples["states"]], -1):
        y = load(parent.source(c) if i < 0 else parent.snap(t, i))
        assert digest(y) == (config(c)["digest"] if i < 0 else row["digest"])
        mat = contract(y)
        f = rootfile(c, max(i, 0))
        assert parent.sha(f) == (ref["rows"][i - 1] if i > 0 else ref["initial"])["root_sha256"]
        inside = mat[sub] - np.load(f, allow_pickle=False)
        mat[sub] = 0
        fresh = float(np.sqrt(np.sum(np.abs(inside) ** 2) + np.sum(np.abs(mat) ** 2)))
        gaps.append(abs(fresh - row["raw"]))
        del mat, inside
    return dict(case=c, policy=k, count=len(gaps), max_abs=max(gaps), scores=parent.sha(graded(t)))


def check(data):
    assert [(r["case"], r["policy"]) for r in data] == list(winners())
    for r in data:
        assert r["count"] == 31 and 0 <= r["max_abs"] < 1e-11
        assert r["scores"] == parent.sha(graded(tag(r["case"], r["policy"])))


if __name__ == "__main__":
    out = DATA / "audit.json"
    if "--check" not in sys.argv:
        results = [recompute(c, k) for c, k in winners()]
        check(results)
        save(out, results)
    check(read(out))
