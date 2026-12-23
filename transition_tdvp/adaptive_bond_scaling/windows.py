"""Exhaustive local-unitary oracle on independently evolved physical roots.

The two even parity restrictions on a vectorized root make each unfolded
matrix block diagonal, up to row and column permutations. This is a fast
evaluation of the *unrestricted* unitary optimum, with no solver feedback.
"""

import argparse
import csv
import gzip
import hashlib
import io
import math
import os
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..multilayer_scaling.driven import ROOT_RADIUS
from ..noncommuting_drive.protocol import THREADS

DATA = Path(os.environ.get("SCALE_OUT", Path(__file__).parent / "data"))
WORK = Path(os.environ.get("DRIVE_WORK", DATA / "scratch"))
SCRATCH = WORK / "windows"
NUMERIC = 1e-7
RADIUS = 2 * ROOT_RADIUS + NUMERIC
PLAN = {
    f"{n}{letter}{schedule}": (n, v, p, depth, repeats)
    for n, schedule, p, depth, repeats in [
        (9, "weak", 2e-6, 20, 1),
        (9, "half", 0.5, 20, 1),
        (11, "weak", 2e-6, 5, 1),
        (11, "half", 0.5, 20, 1),
        (9, "zero", 0.0, 5, 1),
        (9, "forty", 0.4, 5, 1),
        (9, "uniform", 7.5e-6, 75, 1),
        (9, "merged", 0.000125, 5, 1),
        (9, "split", -0.5 * math.expm1(math.log1p(-2 * 0.000125) / 16), 5, 16),
    ]
    for letter, v in (("b", 0.0), ("d", 0.5))
}
BASE = ("case", "n", "v", "p", "layer", "k", "event", "j", "edge")
WINDOW = BASE + (
    "width",
    "left",
    "best",
    "floor",
    "lower",
    "upper",
    "overlap",
    "sq_identity_gap",
    "before_sha256",
    "after_sha256",
    "identity_bound",
)
MIN = BASE + (
    "criterion",
    "tolerance",
    "w_lo",
    "w_hi",
    "width",
    "left",
    "candidates",
    "floor",
    "lower",
    "upper",
)
LAYER = (
    "case",
    "n",
    "v",
    "p",
    "layer",
    "region",
    "criterion",
    "tolerance",
    "maps",
    "w_lo",
    "w_hi",
    "width",
    "event",
    "j",
    "left",
)
FILES = {
    "windows.csv.gz": WINDOW,
    "windows_min.csv.gz": MIN,
    "windows_layer.csv.gz": LAYER,
}


def criteria(n, depth, repeats):
    for pct in (1, 0.3, 0.1):
        yield f"{pct:g}%", pct / 100
    for d in sorted({5, 10, 20, depth}):
        if d <= depth:
            yield f"budget{d}", 0.01 / ((n // 2) * d * repeats)


def schedule(case):
    n, v, p, depth, repeats = PLAN[case]
    k = 0
    for layer in range(1, depth + 1):
        for j in range(0, n - 2, 2):
            for _ in range(repeats):
                k += 1
                yield {
                    "case": case,
                    "n": n,
                    "v": v,
                    "p": p,
                    "layer": layer,
                    "k": k,
                    "event": k + layer - 1,
                    "j": j,
                    "edge": int(j in (0, n - 3)),
                }


def starts(n, j, w):
    return range(max(0, j + 3 - w), min(j, n - w) + 1)


@lru_cache(maxsize=256)
def addresses(n, left, w):
    """Global even-word indices for each window/exterior parity match."""
    assert 0 <= left <= n - w and 0 < w < n

    def words(bits, parity):
        return np.array([i for i in range(1 << bits) if bin(i).count("1") % 2 == parity])

    slots = []
    right = n - left - w
    for parity in (0, 1):
        inside = words(w, parity)[:, None] << right
        outer = words(n - w, parity)
        outside = ((outer >> right) << (right + w)) | (outer & ((1 << right) - 1))
        # The least significant bit of an even word is fixed by all other bits.
        slots.append((inside | outside) >> 1)
    return slots


def block(x, i, j):
    dw, de = i.shape
    y = x[np.ix_(i.ravel(), j.ravel())]
    return y.reshape(dw, de, dw, de).transpose(0, 2, 1, 3).reshape(dw * dw, de * de)


def residual(a, b):
    """Direct squared polar residual to avoid subtracting nearly equal traces."""
    if a.shape[0] > a.shape[1]:
        a, b = (np.linalg.qr(q, mode="r") for q in (a, b))
    u, s, vh = np.linalg.svd(b @ a.conj().T, full_matrices=False)
    diff = (u @ vh) @ a - b
    return np.vdot(diff, diff).real, s.sum()


def optimum(x, y, n, left, w, hermitian=False):
    if w == n:
        return 0.0, 1.0, 0.0
    slots = addresses(n, left, w)
    d2 = overlap = 0.0
    for index, i in enumerate(slots):
        # For Hermitian roots the off-diagonal blocks are conjugates
        # up to permutations of their row and column indices.
        for j in slots[index if hermitian else 0 :]:
            mult = 2 if hermitian and i is not j else 1
            a, b = residual(block(x, i, j), block(y, i, j))
            d2 += mult * a
            overlap += mult * b
    gap = abs(2.0 - 2.0 * overlap - d2)
    assert gap < 1e-10
    return math.sqrt(d2), float(overlap), float(gap)


def principal(case, event, n):
    path = WORK / "roots" / case / f"{event}.npy"
    x = np.load(path, allow_pickle=False)
    norm = np.linalg.norm(x)
    assert x.shape == (2 ** (n - 1),) * 2 and abs(norm - 1) < 1e-11
    return x / norm, hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(event):
    case, n, j, e = (event[k] for k in ("case", "n", "j", "event"))
    x, pre = principal(case, e - 1, n)
    y, post = principal(case, e, n)
    deep = n == 11 and event["layer"] > 5
    bound = None
    if deep:
        assert max(np.linalg.norm(z - z.conj().T) for z in (x, y)) < 1e-11
        displacement = float(np.linalg.norm(x - y))
        if displacement < 1e-12:
            bound = displacement
    for w in range(3, n + 1):
        rows = []
        for left in starts(n, j, w):
            d, o, g = optimum(x, y, n, left, w, deep) if bound is None else (0.0, 1.0, 0.0)
            rows.append(
                dict(
                    **event,
                    width=w,
                    left=left,
                    best=0,
                    floor=d,
                    overlap=o,
                    sq_identity_gap=g,
                    before_sha256=pre,
                    after_sha256=post,
                    identity_bound=bound,
                )
            )
        min(rows, key=lambda a: a["floor"])["best"] = 1
        yield from rows


@contextmanager
def writer(path, keys):
    with path.open("wb") as f:
        stream = (
            gzip.GzipFile(mode="wb", fileobj=f, mtime=0, filename="") if path.suffix == ".gz" else f
        )
        with io.TextIOWrapper(stream, newline="") as text:
            out = csv.DictWriter(text, fieldnames=keys, lineterminator="\n")
            out.writeheader()
            yield out


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def scratch_file(case):
    suffix = "-D20" if PLAN[case][0] == 11 and PLAN[case][3] == 20 else ""
    return SCRATCH / f"{case}{suffix}.csv.gz"


def scan(case):
    SCRATCH.mkdir(exist_ok=True, parents=True)
    final = scratch_file(case)
    tmp = SCRATCH / f"{case}.tmp.gz"
    with writer(tmp, WINDOW) as out:
        for r in schedule(case):
            out.writerows(evaluate(r))
            if r["k"] % 10 == 0:
                print(case, r["k"], flush=True)
    tmp.replace(final)
    print(case, "complete", flush=True)


def minima(base, rows):
    n, _, _, depth, repeats = PLAN[base["case"]]
    best = [r for r in rows if int(r["best"])]
    assert [int(r["width"]) for r in best] == list(range(3, n + 1))
    for tag, tol in criteria(n, depth, repeats):
        if tag.startswith("budget") and base["layer"] > int(tag[6:]):
            continue
        possible, point, sure = (
            next(r for r in best if float(r[metric]) < tol)
            for metric in ("lower", "floor", "upper")
        )
        width = int(point["width"])
        candidates = [
            str(r["left"])
            for r in rows
            if int(r["width"]) == width and float(r["lower"]) <= float(point["upper"])
        ]
        yield dict(
            **base,
            criterion=tag,
            tolerance=tol,
            w_lo=int(possible["width"]),
            w_hi=int(sure["width"]),
            width=width,
            left=int(point["left"]),
            candidates="|".join(candidates),
            **{metric: float(point[metric]) for metric in ("floor", "lower", "upper")},
        )


def by_layer(rows):
    buckets = defaultdict(list)
    for r in rows:
        for region in ("all", "edge" if r["edge"] else "bulk"):
            buckets[(r["layer"], region, r["criterion"])].append(r)
    for (_, region, _), events in buckets.items():
        worst = max(events, key=lambda r: r["width"])
        yield dict(
            **{
                k: worst[k]
                for k in (
                    "case",
                    "n",
                    "v",
                    "p",
                    "layer",
                    "criterion",
                    "tolerance",
                    "width",
                    "event",
                    "j",
                    "left",
                )
            },
            region=region,
            maps=len(events),
            w_lo=max(r["w_lo"] for r in events),
            w_hi=max(r["w_hi"] for r in events),
        )


def checked(rows, base):
    n, j = base["n"], base["j"]
    per_event = []
    scores = {}
    for w in range(3, n + 1):
        same = []
        for left in starts(n, j, w):
            r = next(rows)
            assert all(str(v) == r[key] for key, v in base.items())
            assert (int(r["left"]), int(r["width"])) == (left, w)
            d, g = float(r["floor"]), float(r["sq_identity_gap"])
            assert (
                d >= 0 and g < 1e-10 and abs(abs(2 - 2 * float(r["overlap"]) - d * d) - g) < 1e-13
            )
            delta = RADIUS if w < n else 0.0
            assert (float(r["lower"]), float(r["upper"])) == (max(0.0, d - delta), d + delta)
            for smaller in ((left, w - 1), (left + 1, w - 1)):
                if smaller in scores:
                    assert d <= scores[smaller] + NUMERIC
            scores[left, w] = d
            same.append(r)
        assert [r for r in same if int(r["best"])] == [min(same, key=lambda r: float(r["floor"]))]
        per_event.extend(same)
    assert len({(r["before_sha256"], r["after_sha256"]) for r in per_event}) == 1
    return per_event


def intervals(rows):
    """Apply a common numerical allowance to every saved polar residual."""
    for row in rows:
        d = float(row["floor"])
        radius = RADIUS if row["width"] != row["n"] else 0.0
        row.update(lower=str(max(0.0, d - radius)), upper=str(d + radius))
        yield row


def collect():
    DATA.mkdir(exist_ok=True, parents=True)
    with (
        writer(DATA / "windows.csv.gz", WINDOW) as out,
        writer(DATA / "windows_min.csv.gz", MIN) as m,
        writer(DATA / "windows_layer.csv.gz", LAYER) as layers,
    ):
        for case in PLAN:
            rows = intervals(read(scratch_file(case)))
            results = []
            for base in schedule(case):
                per_event = checked(rows, base)
                out.writerows(per_event)
                results.extend(minima(base, per_event))
            assert next(rows, None) is None
            m.writerows(results)
            layers.writerows(by_layer(results))
            print(
                case,
                "max by threshold",
                {
                    t: max(r["width"] for r in results if r["criterion"] == t)
                    for t in dict.fromkeys(r["criterion"] for r in results)
                },
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", help="Process only these cases before collecting.")
    parser.add_argument(
        "--collect", action="store_true", help="Collect all previously scanned cases."
    )
    args = parser.parse_args()
    assert all(os.environ[k] == "1" for k in THREADS)
    if not args.collect:
        for case in args.cases or PLAN:
            scan(case)
    if args.collect or not args.cases:
        collect()


if __name__ == "__main__":
    main()
