"""Offline all-window support floors in the undriven V=0 first sweep only."""

import csv
import gzip
import io
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..dynamical_markov.reference import TC, F, dimer, entropy, root
from ..dynamical_markov.spatial_reference import _copy, _pair_core
from ..noncommuting_drive.protocol import THREADS

DATA = Path(os.environ.get("SCALE_OUT", Path(__file__).resolve().parent / "data"))
SIZES = (9, 11, 13, 15, 19, 23, 31, 47, 63, 99)
PROBS = (2e-6, 0.5)
# Empirical numerical allowances with exact analytic reference, see DIMER.md.
ROOT_RADIUS, LOSS_RADIUS = 1e-9, 1e-9
RADIUS = 2 * ROOT_RADIUS + 1e-9


def goals(n):
    yield from (("1pct", 0.01), ("0.3pct", 0.003), ("0.1pct", 0.001))
    for depth in (5, 10, 20):
        yield f"D{depth}", 0.01 / ((n // 2) * depth)


def _qr(x):
    return np.linalg.qr(x.reshape(-1, 16), mode="r")


@lru_cache(None)
def factor(p, a, b, after):
    """R factor for the unweighted interior with a,b sites left,right of j+1.

    Rows are physical doubled indices modulo isometry, columns are cut labels.
    The left/right chain boundaries are handled later by exterior weights.
    """
    if b:
        r = factor(p, a, b - 1, after)
        c = _pair_core(TC, 0.0) if b % 2 == 0 else _copy
        x = r.reshape(-1, 4) @ c.reshape(4, -1)
        return _qr(x.reshape(-1, 4, 4, 4).transpose(0, 2, 1, 3))
    if a:
        r = factor(p, a - 1, 0, after).reshape(-1, 4, 4)
        c = _pair_core(TC, p) if a % 2 == 0 else _copy
        x = c.reshape(-1, 4) @ r
        return _qr(x.reshape(-1, 4, 4, 4).transpose(0, 2, 1, 3))
    return _qr(_pair_core(TC, p if after else 0.0).transpose(1, 0, 2))


@lru_cache(None)
def exterior(p, side, parity, edge):
    """Diagonal entries of the common exterior Gram matrix on one side."""
    if edge:
        return np.eye(4)[0]
    if not parity:
        # Even displacement ends at an odd site, so the adjacent exterior
        # site is an unweighted copy. Its exterior columns have unit norm.
        return np.ones(4)
    pair = _pair_core(TC, p)
    return (abs(pair) ** 2).sum(axis=(0, 1) if side == "left" else (1, 2))


@lru_cache(None)
def window(p, a, b, touch_l, touch_r):
    """Return minimum residual and nuclear-identity discrepancy."""
    scale = np.sqrt(
        np.kron(
            exterior(p, "left", a % 2, touch_l),
            exterior(0.0, "right", b % 2, touch_r),
        )
    )
    x, y = [scale * factor(p, a, b, after) for after in (False, True)]
    for z in (x, y):
        norm = np.linalg.norm(z)
        assert abs(norm - 1) < 1e-12
        z /= norm
    # Independent QR bases on the two windows preserve all nonzero singular
    # values. Evaluate the polar residual directly, including near d=0.
    u, s, vh = np.linalg.svd(y @ x.conj().T, full_matrices=False)
    distance = float(np.linalg.norm((u @ vh) @ x - y))
    gap = float(abs(distance**2 - 2 * (1 - s.sum())))
    assert gap < 1e-12
    return distance, gap


@lru_cache(None)
def _density(p):
    d = dimer(TC, False)
    return (1.0 - p) * d + p * (F @ d @ F)


@lru_cache(None)
def _rho_core(p):
    return _copy * _density(p).reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 1, 4)


def marginal(n, j, p, w, after):
    """Clamped-window physical density using trace transfers outside W."""
    start = min(max(0, j - (w - 3) // 2), n - w)
    v = np.eye(4)[0].reshape(1, 4)
    for site in range(n):
        q = p if site < j + 1 or (after and site == j + 1) else 0.0
        c = _rho_core(q) if site % 2 else _copy
        if start <= site < start + w:
            v = (v @ c.reshape(4, -1)).reshape(-1, 4)
        else:
            v = v @ (c[:, 0] + c[:, 3])
    order = [*range(0, 2 * w, 2), *range(1, 2 * w, 2)]
    m = v[:, 0].reshape((2,) * (2 * w)).transpose(order).reshape(2**w, 2**w)
    assert abs(m.trace() - 1) < 1e-12
    return m


def metrics(n, j, p):
    before, after = _density(0.0), _density(p)
    gain = entropy(after) - entropy(before)
    h2 = -p * np.log(p) - (1.0 - p) * np.log1p(-p)
    out = {}
    for w in (4, 6):
        b, a = [entropy(marginal(n, j, p, w, k)) for k in (False, True)]
        loss = gain - (a - b)
        assert -LOSS_RADIUS < loss < h2 + LOSS_RADIUS
        out[f"loss{w}"] = loss
    # k equally mixed dimers. The remaining overlaps with the input equal one.
    delta = 0.5 * np.linalg.norm(root(after) - root(before)) ** 2
    out["omit"] = float(np.sqrt(-2 * np.expm1((j // 2 + 1) * np.log1p(-delta))))
    return out


def windows(n, j, p):
    """Cover all contiguous windows containing j, j+2."""
    for width in range(3, n + 1):
        for left in range(max(0, j + 3 - width), min(j, n - width) + 1):
            a = j + 1 - left
            b = width - 1 - a
            d, gap = window(p, a, b, left == 0, left + width == n)
            yield {
                "n": n,
                "p": p,
                "event": j // 2 + 1,
                "j": j,
                "width": width,
                "left": left,
                "d": d,
                "radius": RADIUS,
                "sq_identity_gap": gap,
            }


def summarize(n, j, p, rows):
    meta = dict(n=n, p=p, event=j // 2 + 1, j=j, edge=int(j in (0, n - 3)), **metrics(n, j, p))
    by_width = {w: {} for w in range(3, n + 1)}
    for r in rows:
        by_width[r["width"]][r["left"]] = r["d"]
    best = {w: min(options.values()) for w, options in by_width.items()}
    for k, tol in goals(n):
        lo = min(w for w, d in best.items() if d - RADIUS < tol)
        hi = min(w for w, d in best.items() if d + RADIUS < tol)
        candidates = by_width[hi]
        starts = [str(i) for i, d in candidates.items() if d <= best[hi] + 2 * RADIUS]
        yield dict(
            **meta,
            goal=k,
            tol=tol,
            w_min=lo,
            w_max=hi,
            width=hi,
            left=min(candidates, key=candidates.get),
            d=best[hi],
            positions=" ".join(starts),
            radius=RADIUS,
        )


def build():
    assert all(os.environ[k] == "1" for k in THREADS)
    DATA.mkdir(exist_ok=True, parents=True)
    with (
        gzip.GzipFile(DATA / "dimer_windows.csv.gz", "wb", mtime=0) as raw,
        io.TextIOWrapper(raw, encoding="utf-8", newline="") as detail,
        (DATA / "dimer.csv").open("w", encoding="utf-8", newline="") as summary,
    ):
        full_writer = None
        for p in PROBS:
            for n in SIZES:
                widths = {}
                for j in range(0, n - 2, 2):
                    all_rows = list(windows(n, j, p))
                    values = list(summarize(n, j, p, all_rows))
                    if full_writer is None:
                        full_writer = csv.DictWriter(
                            detail, fieldnames=list(all_rows[0]), lineterminator="\n"
                        )
                        sum_writer = csv.DictWriter(
                            summary, fieldnames=list(values[0]), lineterminator="\n"
                        )
                        full_writer.writeheader()
                        sum_writer.writeheader()
                    full_writer.writerows(all_rows)
                    sum_writer.writerows(values)
                    for r in values:
                        k = r["goal"]
                        widths[k] = max(widths.get(k, 0), r["width"])
                print(n, p, widths, flush=True)


if __name__ == "__main__":
    build()
