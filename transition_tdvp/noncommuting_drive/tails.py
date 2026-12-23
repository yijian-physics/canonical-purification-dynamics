"""Post-hoc, observer-only rank obstruction at the two cuts crossed by a kick.

Across cut c each MPO bond of size D gives a rank <= D matricization.
By Eckart-Young the best unrestricted rank-D error there is the singular
tail in Frobenius norm. Distance to the rank-D set is 1-Lipschitz, so the
empirical observer radius applies directly. No solver guard enters this
geometric diagnostic. Separate single-cut minima need not be jointly attainable.
"""

import argparse
import csv

import numpy as np
from scipy.linalg import svdvals

from ..multilayer_scaling.config import read
from ..multilayer_scaling.driven import ROOT_RADIUS
from .grade import principal
from .protocol import DATA, ORDER, N
from .reference import path

FILE = DATA / "tails.csv"


def paired(root, n):
    axes = [i for j in range(n) for i in (j, n + j)]
    return root.reshape((2,) * (2 * n)).transpose(axes).reshape((4,) * n)


def measure(a, cut):
    mat = a.reshape(4**cut, -1)
    s = svdvals(mat if mat.shape[0] >= mat.shape[1] else mat.T)
    tails = np.r_[np.sqrt(np.cumsum(s[::-1] ** 2))[::-1], 0.0]
    assert abs(tails[0] - 1.0) < 1.0e-11
    d = float(tails[min(32, len(s))])
    k = int(np.argmax(tails < 0.01))
    return {
        "cut": cut,
        "tail32": d,
        "lower32": max(0.0, d - ROOT_RADIUS),
        "upper32": d + ROOT_RADIUS,
        "rank_1pct": k,
        "tail_at_rank": float(tails[k]),
        "tail_previous": float(tails[k - 1]),
    }


def build():
    out = []
    for c in ORDER:
        for r in read(path(c))["rows"]:
            if r["op"] != "kick":
                continue
            a = paired(principal(c, r["event"]), N)
            for cut in (r["j"] + 1, r["j"] + 2):
                out.append(
                    {
                        "case": c,
                        **{
                            k: r[k] for k in ("event", "k", "layer", "j", "root_sha256")
                        },
                        **measure(a, cut),
                    }
                )
            del a
        print(
            c,
            [
                (r["event"], r["cut"], round(r["tail32"], 6), r["rank_1pct"])
                for r in out[-8:]
            ],
            flush=True,
        )
    with FILE.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)


def check():
    # Three Bell pairs across the middle cut have 64 equal operator Schmidt values.
    psi = np.eye(8).ravel() / np.sqrt(8)
    toy = measure(paired(np.outer(psi, psi), 6), 3)
    assert abs(toy["tail32"] - 1 / np.sqrt(2)) < 1.0e-13 and toy["rank_1pct"] == 64
    with FILE.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 64
    for i, row in enumerate(rows):
        c = ORDER[i // 8]
        layer = (i % 8) // 2 + 1
        r = read(path(c))["rows"][6 * layer - 1]
        cut = 2 * layer - 1 + i % 2
        assert r["op"] == "kick" and c == row["case"] and cut == int(row["cut"])
        assert all(
            str(r[k]) == row[k] for k in ("event", "k", "layer", "j", "root_sha256")
        )
        d = float(row["tail32"])
        assert 0 <= d <= 1 and float(row["lower32"]) == max(0.0, d - ROOT_RADIUS)
        assert float(row["upper32"]) == d + ROOT_RADIUS
        k = int(row["rank_1pct"])
        assert 1 <= k <= 4 ** min(cut, N - cut)
        lo, hi = float(row["tail_at_rank"]), float(row["tail_previous"])
        assert (
            0 <= lo < 0.01 - ROOT_RADIUS and 0.01 + ROOT_RADIUS <= hi <= 1.0 + 1.0e-11
        )
        assert d <= lo if k <= 32 else d >= hi
        if 4 ** min(cut, N - cut) <= 32:
            assert d == 0.0
    print("Verified 64 post-kick rank diagnostics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Toy SVD and archive checks without scratch",
    )
    if not parser.parse_args().check:
        build()
    check()
