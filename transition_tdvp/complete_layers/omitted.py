"""First-channel support test using only the one-site complement of each gate.

Run after preparing the first two dense reference checkpoints at N = 8, 10, 12.
The 'check' command uses only the archived Gram matrices and reference records.
"""

import csv
import resource

import numpy as np

from . import ref
from .common import DATA, cases, parse, read

OUT = DATA / "omitted.csv"
TRI = np.triu_indices(4)


def grams(y, n, first):
    """Compute X*X for X with the four omitted-site pair states on its columns."""
    result = {}
    words = np.arange(1 << n)
    for site in range(first, n):
        bit = 1 << (n - 1 - site)
        rows = words[(words & bit) == 0]
        gram = np.zeros((4, 4), dtype=y.dtype)
        for k in range(0, len(rows), 32):
            r = rows[k : k + 32]
            # Pair the omitted physical and reference bits in the last two axes.
            block = y[np.stack((r, r + bit))].reshape(2, len(r), -1, 2, bit)
            panel = block.transpose(1, 2, 4, 0, 3).reshape(-1, 4)
            gram += panel.conj().T @ panel
        result[site] = gram
    return result


def frame(g):
    p, v = np.linalg.eigh(g)
    assert p[0] >= -1e-12
    return np.sqrt(np.maximum(0, p))[:, None] * v.conj().T


def optimum(g, h):
    a, b = frame(g), frame(h)
    u, _, v = np.linalg.svd(b @ a.conj().T)
    return float(np.linalg.norm((u @ v) @ a - b))


def label(c, omission):
    model, n, j, eta = parse(c)
    data = read(ref.record(c))
    r, s = data["rows"][:2]
    assert r["m"] == 0 and s["m"] == 1 and data["p"] == 0.25
    return {
        "case": c,
        "model": model,
        "n": n,
        "J": j,
        "eta": eta,
        "p": data["p"],
        "layer": 1,
        "m": 1,
        "j": 0,
        "width": n - 1,
        "left": (omission + 1) % n,
        "omitted": omission,
        "radius": r["radius"] + s["radius"],
    }


def snapshot(c, m, first):
    n = parse(c)[1]
    y = ref.target(c, m)
    if n == 12 and m == 1:
        ref.triangle.cache_clear()
    assert y.shape == (2**n, 2**n) and np.isrealobj(y)
    return grams(y, n, first)


def keys(prefix):
    return [f"{prefix}{i}{j}" for i, j in zip(*TRI)]


def rows(n):
    for c in cases(n):
        first = 1 if c[0] == "A" else 2
        start = snapshot(c, 0, first)
        end = snapshot(c, 1, first)
        for site, g in start.items():
            h = end[site]
            info = label(c, site)
            d = optimum(g, h)
            radius = info["radius"]
            yield {
                **info,
                "optimum": d,
                "lower": max(0.0, d - radius),
                "upper": d + radius,
                **dict(zip(keys("x"), g[TRI])),
                **dict(zip(keys("z"), h[TRI])),
            }
        print("Checked", c, flush=True)


def validate_small():
    with (DATA / "optima.csv").open() as f:
        original = {
            (r["case"], int(r["omitted"])): float(r["optimum"])
            for r in csv.DictReader(f)
            if r["m"] == "1" and r["omitted"]
        }
    for n in (8, 10):
        diff = []
        for row in rows(n):
            key = (row["case"], row["omitted"])
            gap = abs(row["optimum"] - original.pop(key))
            assert gap < row["radius"]
            diff.append(gap)
        print(n, len(diff), "omissions, max gap", max(diff), flush=True)
    assert not original


def write():
    validate_small()
    records = list(rows(12))
    with OUT.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def recover(row, prefix):
    g = np.zeros((4, 4))
    g[TRI] = [float(row[key]) for key in keys(prefix)]
    g[(TRI[1], TRI[0])] = g[TRI]
    assert abs(np.trace(g) - 1) < 1e-7
    return g


def check():
    # Explicitly permute all paired indices on a small, complex, nonsymmetric test.
    rng = np.random.default_rng(58597)
    x, y = (rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)) for _ in range(2))
    g, h = grams(x, 3, 0), grams(y, 3, 0)
    for k in range(3):
        order = [i for i in range(3) if i != k] + [k]
        axes = [p for i in order for p in (i, i + 3)]
        a, b = (t.reshape((2,) * 6).transpose(axes).reshape(-1, 4) for t in (x, y))
        u, _, v = np.linalg.svd(b @ a.conj().T)
        direct = np.linalg.norm((u @ v) @ a - b)
        assert abs(optimum(g[k], h[k]) - direct) < 1e-11

    with OUT.open() as f:
        table = list(csv.DictReader(f))
    assert len(table) == 84
    expected = {(c, i) for c in cases(12) for i in range(1 if c[0] == "A" else 2, 12)}
    for r in table:
        c, i = r["case"], int(r["omitted"])
        expected.remove((c, i))
        for key, value in label(c, i).items():
            assert str(value) == r[key]
        g, h = recover(r, "x"), recover(r, "z")
        d = optimum(g, h)
        radius = float(r["radius"])
        assert abs(float(r["optimum"]) - d) < 2e-7
        assert abs(float(r["lower"]) - max(0, float(r["optimum"]) - radius)) < 1e-14
        assert abs(float(r["upper"]) - float(r["optimum"]) - radius) < 1e-14
    assert not expected
    for c in cases(12):
        values = [float(r["optimum"]) for r in table if r["case"] == c]
        print(c, len(values), min(values), max(values))


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        write()
        print("Peak RSS", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    elif sys.argv[1:] != ["check"]:
        raise SystemExit("usage: omitted [check]")
    check()
