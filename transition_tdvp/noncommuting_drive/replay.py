"""Optional second contraction of all retained snapshots while scratch exists."""

import sys
import time

import numpy as np

from ..multilayer_scaling.config import read, save
from ..multilayer_scaling.worker import digest, load
from .grade import scored
from .protocol import DATA, N, ORDER, METHODS, WORK, snap, source
from .reference import rootfile
from .fresh import select


def contract(y):
    """Contract into physical row and column indices with a different split."""

    def left(seq):
        a = np.ones((1, 1, 1))
        for x in seq:
            t = np.tensordot(a, x.reshape(len(x), 2, 2, -1), axes=1)
            a = t.transpose(0, 2, 1, 3, 4).reshape(2 * len(a), 2 * len(a), -1)
        return a

    n = len(y)
    i = n // 2 - 1
    a = left(y[:i])
    b = left([x.transpose(2, 1, 0) for x in reversed(y[i:])])
    j = n - i
    b = b.reshape((2,) * (2 * j) + (-1,)).transpose(
        *reversed(range(j)), *reversed(range(j, 2 * j)), 2 * j
    )
    out = np.tensordot(a, b.reshape(2**j, 2**j, -1), axes=(-1, -1))
    return out.transpose(0, 2, 1, 3).reshape(2**n, 2**n)


def verify(tag):
    doc = read(scored(tag))
    c, start = doc["case"], doc["start"]
    before = WORK / tag / "pre.npz" if start else source(c)
    seq = [(before, start, doc["input"])]
    for row in doc["rows"]:
        i = row["event"]
        seq.append((snap(tag, i), i or start, row))
    errors = []
    for f, index, r in seq:
        y = load(f)
        assert digest(y) == r["digest"]
        a = contract(y)
        even = np.array([bin(i).count("1") % 2 == 0 for i in range(2**N)])
        sub = np.ix_(even, even)
        gap = a[sub] - np.load(rootfile(c, index), allow_pickle=False)
        a[sub] = 0
        err = float(np.sqrt(np.sum(np.abs(a) ** 2) + np.sum(np.abs(gap) ** 2)))
        errors.append(abs(err - r["raw"]))
        assert errors[-1] < 1e-11, (tag, index, err, r["raw"])
        del a, gap
    return dict(tag=tag, count=len(seq), max_abs=max(errors))


def main(wait):
    records = []
    for c in ORDER:
        for m in METHODS:
            tags = [c + "-" + m]
            while wait and not scored(tags[0]).exists():
                time.sleep(3)
            tags.extend(f"fresh-{c}-{m}-{i}" for i in select(c, m))
            for tag in tags:
                while wait and not scored(tag).exists():
                    time.sleep(3)
                records.append(verify(tag))
                print(records[-1], flush=True)
    save(DATA / "replay.json", records)


if __name__ == "__main__":
    main("watch" in sys.argv)
