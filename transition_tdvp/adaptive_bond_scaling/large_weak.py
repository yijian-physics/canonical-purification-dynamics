"""Resolve larger weak width minima using exact dual-product exterior transfers."""

import csv
from functools import lru_cache

import numpy as np

from ..dynamical_markov.spatial_reference import _pair_core
from .design import DATA, SIZES, P, T, design
from .large_support import RADIUS, report
from .windows import addresses, block, principal, read, residual, starts


def _psi(layer):
    """Paired symbol amplitudes on a dimer after layer bath exposures."""
    p = -0.5 * np.expm1(layer * np.log1p(-2 * P["weak"]))
    return _pair_core(T, p).sum(axis=1)


@lru_cache(maxsize=2)
def active(event):
    return principal("11bweak", event, 11)[0]


@lru_cache(None)
def endweight(layer):
    """Distribution of the final doubled physical spin of the active block."""
    z = active(6 * layer - 1)
    p = np.array([bin(i).count("1") % 2 for i in range(len(z))])
    return np.bincount((2 * p[:, None] + p).ravel(), weights=(abs(z) ** 2).ravel())


@lru_cache(None)
def outer3(layer, first, last):
    x, y = _psi(layer - 1), _psi(layer)
    a = endweight(layer) if first else np.sum(abs(y) ** 2, axis=0)
    b = np.eye(4)[0] if last else np.sum(abs(x) ** 2, axis=1)
    u, v, r, s = np.indices((4, 4, 4, 4))

    def mat(z):
        m = np.zeros((64, 16), complex)
        m[16 * (u ^ r) + 4 * (r ^ s) + (s ^ v), 4 * u + v] = np.sqrt(a[u] * b[v]) * z[r, s]
        return m

    return float(np.sqrt(residual(mat(x), mat(y))[0]))


@lru_cache(None)
def seam(layer, j, left):
    """Last site of W is the XOR seam (site ten)."""
    event = 6 * (layer - 1) + 1 + j // 2
    x, y = [active(i) for i in (event - 1, event)]
    h = addresses(11, left, 11 - left)
    v = np.sum(abs(_psi(layer - 1)) ** 2, axis=1) ** 0.5

    def matrices(z):
        groups = [block(z, i, k) for i in h for k in h]
        return [np.hstack([v[s] * groups[q ^ s] for s in range(4)]) for q in range(4)]

    d2 = sum(residual(a, b)[0] for a, b in zip(matrices(x), matrices(y)))
    return float(np.sqrt(d2))


@lru_cache(None)
def overhang(layer):
    """W=[8,11]. Append one physical site to the active three-site suffix."""
    event = 6 * layer - 1
    x, y = [active(i) for i in (event - 1, event)]
    h = addresses(11, 8, 3)
    a = np.zeros((64, 64), complex)
    b = np.zeros_like(a)
    for e, i in enumerate(h):
        for f, k in enumerate(h):

            def words(parity):
                return np.array([r for r in range(8) if bin(r).count("1") % 2 == parity])

            idx = (8 * words(e)[:, None] + words(f)).ravel()
            aa, bb = block(x, i, k), block(y, i, k)
            # Joint right isometry, independent row labels for even and odd parity.
            z = np.linalg.qr(np.vstack([aa, bb]).T, mode="r").T
            a[np.ix_(idx, idx)] = z[:16, :16]
            b[np.ix_(idx, idx)] = z[16:, :16]
            if e == 0 and f == 0:
                extra = np.zeros_like(a)
                other = np.zeros_like(a)
            extra[np.ix_(idx, idx)] = z[:16, 16:]
            other[np.ix_(idx, idx)] = z[16:, 16:]
    psi = _psi(layer - 1)

    def extended(c):
        blocks = []
        for t in range(4):
            trans = np.zeros((256, 64), complex)
            col = np.arange(64)
            for s in range(4):
                row = 2 * ((col // 8) ^ (s // 2)) + ((s ^ t) // 2)
                bra = 2 * ((col % 8) ^ (s % 2)) + ((s ^ t) % 2)
                trans[16 * row + bra, col] = psi[s, t]
            blocks.append(trans @ c)
        return np.hstack(blocks)

    return float(
        np.sqrt(residual(extended(np.hstack((a, extra))), extended(np.hstack((b, other))))[0])
    )


def resolve(interior, n, e):
    j, layer = e["j"], e["layer"]
    values = []
    for width in range(3, n + 1):
        for left in starts(n, j, width):
            stop = left + width
            if j >= 10:
                assert width == 3
                d = outer3(layer, j == 10, j == n - 3)
                method = "dimer"
            elif stop <= 10:
                d = interior[layer, j, left, width]
                method = "interior"
            elif stop == 11:
                d = seam(layer, j, left)
                method = "seam"
            elif j == 8:
                assert width == 4 and left == 8
                d = overhang(layer)
                method = "overhang"
            else:
                d = interior[layer, j, left, 11 - left]
                method = "lower_bound"
            values.append(
                {
                    "width": width,
                    "left": left,
                    "floor": d,
                    "lower": max(0.0, d - RADIUS),
                    "upper": d + RADIUS if method != "lower_bound" else 2.0,
                    "method": method,
                }
            )
        if any(r["upper"] < 0.01 / ((n // 2) * 5) for r in values):
            break
    # A lower-bound-only row must neither be necessary nor a possible minimizer.
    for r in values:
        if r["method"] == "lower_bound":
            assert min(t["upper"] for t in values if t["width"] == r["width"]) < r["lower"]
    return values


def build():
    interior = {
        (int(r["layer"]), int(r["j"]), int(r["left"]), int(r["width"])): float(r["floor"])
        for r in read(DATA / "windows.csv.gz")
        if r["case"] == "11bweak" and int(r["layer"]) <= 5
    }
    with (
        (DATA / "large_weak.csv").open("w", newline="") as raw,
        (DATA / "large_weak_min.csv").open("w", newline="") as summary,
    ):
        detail = None
        for n in SIZES[2:]:
            case = f"{n}bweak"
            _, v, p, events = design(case, 5)
            worst = {}
            for e in events:
                if e["op"] != "bath" or e["layer"] == 1:
                    continue
                j = e["j"]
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
                rows = resolve(interior, n, e)
                checks = list(report(rows, n, j))
                if detail is None:
                    detail = csv.DictWriter(raw, [*meta, *rows[0]], lineterminator="\n")
                    detail.writeheader()
                    minima = csv.DictWriter(summary, [*meta, *checks[0]], lineterminator="\n")
                    minima.writeheader()
                detail.writerows(dict(**meta, **r) for r in rows)
                minima.writerows(dict(**meta, **r) for r in checks)
                for r in checks:
                    k = r["criterion"]
                    worst[k] = max(worst.get(k, 0), r["w_hi"])
            print(n, worst, flush=True)


if __name__ == "__main__":
    build()
