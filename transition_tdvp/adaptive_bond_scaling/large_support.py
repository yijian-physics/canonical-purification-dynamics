"""Exact-input window support oracle for driven strong V=0 trajectories."""

import csv
import gzip
import io
import json

import numpy as np

from .design import DATA, SIZES, design
from .large import ROOT_RADIUS, Observer, chain_distance, gate
from .windows import criteria, read, starts

RADIUS = 2 * ROOT_RADIUS + 1e-7


def reverse(y):
    return [t.transpose(2, 1, 0) for t in reversed(y)]


def exteriors(x, y):
    """Represent left environments in a common orthonormal physical basis."""
    a = b = np.ones((1, 1))
    yield a, b
    for p, q in zip(x, y):
        c = (a @ p.reshape(len(p), -1)).reshape(-1, p.shape[2])
        d = (b @ q.reshape(len(q), -1)).reshape(-1, q.shape[2])
        h = np.linalg.qr(np.hstack((c, d)), mode="r")
        a, b = np.split(h, [p.shape[2]], axis=1)
        yield a, b


def interior(x, a, b):
    """Reduced row matrix, independent interior basis per root."""
    if len(x[0]) > x[-1].shape[-1]:
        s = interior(reverse(x), b, a)
        return s.reshape(len(s), len(b), len(a)).transpose(0, 2, 1).reshape(len(s), -1)
    r = len(x[0])
    v = np.eye(r).reshape(1, r, r)
    for c in x:
        z = (v @ c.reshape(len(c), -1)).reshape(len(v), r, 4, -1).transpose(0, 2, 1, 3)
        v = np.linalg.qr(z.reshape(len(v) * 4, -1), mode="r").reshape(-1, r, c.shape[2])
    return (a @ v @ b.T).reshape(len(v), -1)


def optimum(x, y, left, right, a, b):
    xx = interior(x[left:right], a[0], b[0])
    yy = interior(y[left:right], a[1], b[1])
    k = max(len(xx), len(yy))
    m, n = [np.pad(t, ((0, k - len(t)), (0, 0))) for t in (xx, yy)]
    for t in (m, n):
        norm = np.linalg.norm(t)
        assert abs(norm - 1) < 1e-10
        t /= norm
    u, s, vh = np.linalg.svd(n @ m.conj().T, full_matrices=False)
    d = float(np.linalg.norm((u @ vh) @ m - n))
    gap = float(abs(d * d - 2 * (1 - s.sum())))
    assert gap < 1e-10
    return d, gap


def scan(x, y, j):
    n = len(x)
    delta = float(chain_distance(x, y))
    if delta > 1e-7:
        l = list(exteriors(x[:j], y[:j]))
        r = list(exteriors(reverse(x[j + 3 :]), reverse(y[j + 3 :])))
    for w in range(3, n + 1):
        for left in starts(n, j, w):
            right = left + w
            if delta > 1e-7:
                d, gap = optimum(x, y, left, right, l[left], r[n - right])
                method = "svd"
            else:
                d, gap, method = 0.0, 0.0, "identity_bound"
            yield {
                "width": w,
                "left": left,
                "floor": d,
                "lower": max(0.0, d - RADIUS),
                "upper": d + RADIUS,
                "method": method,
                "identity_distance": delta,
                "sq_identity_gap": gap,
            }


def report(rows, n, j):
    widths = {}
    for r in rows:
        widths.setdefault(r["width"], []).append(r)
    for label, tol in criteria(n, 5, 1):
        lo = min(r["width"] for r in rows if r["lower"] < tol)
        hi = min(r["width"] for r in rows if r["upper"] < tol)
        candidates = widths[hi]
        best = min(candidates, key=lambda r: r["floor"])
        positions = " ".join(str(r["left"]) for r in candidates if r["lower"] <= best["upper"])
        yield {
            "criterion": label,
            "tolerance": tol,
            "w_lo": lo,
            "w_hi": hi,
            "width": hi,
            "left": best["left"],
            "candidates": positions,
            "floor": best["floor"],
            "lower": best["lower"],
            "upper": best["upper"],
        }


def generate(n):
    case = f"{n}bhalf"
    _, v, p, events = design(case, 5)
    obs = Observer(n)
    for e in events:
        j = e["j"]
        if e["op"] == "kick":
            obs.kick(j, gate(v))
            continue
        x = obs.root
        obs.bath(j, p)
        if e["layer"] == 1:
            continue
        meta = {
            "case": case,
            "n": n,
            "v": v,
            "p": p,
            "layer": e["layer"],
            "k": e["k"],
            "event": e["event"],
            "j": j,
            "edge": int(j in (0, n - 3)),
        }
        rows = list(scan(x, obs.root, j))
        yield meta, rows, list(report(rows, n, j))


def build():
    overlap = {
        (int(row["event"]), int(row["width"]), int(row["left"])): float(row["floor"])
        for row in read(DATA / "windows.csv.gz")
        if row["case"] == "11bhalf" and 2 <= int(row["layer"]) <= 5
    }
    gaps = []
    with (
        gzip.GzipFile(DATA / "large_support.csv.gz", "wb", mtime=0) as f,
        io.TextIOWrapper(f, newline="") as w,
        (DATA / "large_support_min.csv").open("w", newline="") as m,
    ):
        full = None
        for n in SIZES[1:]:
            worst = {}
            for meta, rows, summary in generate(n):
                if full is None:
                    full = csv.DictWriter(w, [*meta, *rows[0]], lineterminator="\n")
                    full.writeheader()
                    minima = csv.DictWriter(m, [*meta, *summary[0]], lineterminator="\n")
                    minima.writeheader()
                full.writerows(dict(**meta, **r) for r in rows)
                minima.writerows(dict(**meta, **r) for r in summary)
                label = meta["layer"]
                worst[label] = max(worst.get(label, 0), summary[0]["width"])
                if n == 11:
                    for r in rows:
                        key = (meta["event"], r["width"], r["left"])
                        gaps.append(abs(r["floor"] - overlap.pop(key)))
                if rows[0]["method"] == "svd":
                    print(meta["case"], label, meta["j"], summary[0]["width"], flush=True)
            print(n, worst, flush=True)
            assert worst[5] == 11
    assert not overlap and max(gaps) < RADIUS
    info = {
        "windows": len(gaps),
        "max_abs": max(gaps),
        "n": 11,
        "depth": 5,
        "p": 0.5,
        "v": 0.0,
        "layers": [2, 3, 4, 5],
    }
    (DATA / "large_support_checks.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    build()
