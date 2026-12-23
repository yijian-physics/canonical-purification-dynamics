"""Separate signed check against the compact physical density, one sector at a time."""

import json
import sys
from itertools import product
from math import prod
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import eigh

from ...interacting_scaling.probes.observe import initialize, rss
from . import BANK, HERE, TC, basis, digest
from .core import chain_distance
from .guess import Observer, overlap, record, sample, truncate
from .reflection import parity
from .tail import Q

SOURCE = "n17v0.5_c1e-11_b152_s10"
REST = ([0, 1, 2], [3])
MIXED = ([0, 1], [2], [3])


def sector(y, sites):
    if isinstance(sites, int):
        return parity(y, sites)
    dims = [len(k) for k in sites]
    a = np.ones((1, 1))
    for g, ix, d in zip(y, sites, dims):
        select = [3 * i + j for i in ix for j in ix] if ix[0] != 3 else [9]
        a = (a @ g[:, select, :].reshape(len(g), -1)).reshape(-1, g.shape[-1])
    return (
        a.reshape(tuple(d for d in dims for _ in (0, 1)))
        .transpose([*range(0, 2 * len(y), 2), *range(1, 2 * len(y), 2)])
        .reshape(prod(dims), -1)
    )


def compare(rho, x, sites):
    b = sector(rho, sites)
    skew = 0.0
    for j in range(0, len(b), 128):
        skew += np.linalg.norm(b[j : j + 128] - b[:, j : j + 128].conj().T) ** 2
    assert skew < 1e-20
    # b is constructed in C order. Diagonalize the transpose in place,
    # and transpose the result back.
    if not b.flags.c_contiguous:
        b = np.ascontiguousarray(b)
    s, u = eigh(b.T, driver="evr", overwrite_a=True)
    del b
    v = u.conj()
    v *= np.sqrt(s.clip(min=0))
    r = v @ u.T
    del v, u
    z = sector(x, sites)
    r -= z
    return [
        len(r),
        float(-s.clip(max=0).sum()),
        float(np.linalg.norm(r) ** 2),
        float(np.linalg.norm(z) ** 2),
        float(skew),
        float(s.sum()),
    ]


def compact_estimate(k):
    obs = Observer(TC, V=0.5)
    a = obs.prediction(obs.pattern(8, k), 3, 2, 2e-6)
    obs.clear()
    x, _ = truncate(a, 2e-7, ceiling=80)
    x[0] = x[0] / float(np.sqrt(overlap(x, x).real))
    y, _ = sample(17, 0.5, TC, k)
    row = record(17, 0.5, TC)["states"][k]
    assert row["hash"] == digest(y)
    cut = chain_distance(basis.embed(x), y)
    assert cut < 5e-5
    return x, cut, row["hash"]


def radius(done):
    rec = json.loads((HERE / "sectors" / f"k{done}.json").read_text())
    assert rec["hash"] == record(17, 0.5, TC)["states"][done]["hash"]
    return rec["radius"]


def run(k):
    assert 0 <= k <= 8
    path = HERE / "sectors" / f"k{k}.json"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        return
    start = perf_counter()
    cpu = process_time()
    x, cut, h = compact_estimate(k)
    table = json.loads((HERE / "bounds" / (SOURCE + ".json")).read_text())
    assert table["complete"]
    with np.load(BANK / "tail" / (SOURCE + ".npz")) as z:
        rho = [Q @ z[f"arr_{i}"] for i in range(8)]
    rows = []
    print("start", k, perf_counter() - start, rss(), flush=True)
    sectors = list(product(*([MIXED] * k + [REST] * (8 - k))))
    if k == 0:
        sectors[:1] = [1, -1]
    for sites in sectors:
        rows.append(compare(rho, x, sites))
        if len(rows) % 100 == 1:
            print(k, len(rows), rows[-1], perf_counter() - start, rss(), flush=True)
        if perf_counter() - start > 585:
            break
    assert len(rows) == 3**k * 2 ** (8 - k) + int(k == 0)
    dimension, neg, squared, projected, skew, trace = np.asarray(rows).sum(0)
    assert dimension == 4**8 and projected <= 1 + 1e-8 and skew < 1e-20
    trace_err = table["trace"]
    assert abs(trace - 1) <= trace_err
    residual = float(np.sqrt(max(0, 1 - projected) + squared + 1e-12))
    radius = float(cut + residual + np.sqrt(trace_err + neg))
    rec = dict(
        hash=h,
        trace_rad=trace_err,
        negative=neg,
        squared=squared,
        projected=projected,
        raw=residual,
        physical_cut=cut,
        radius=radius,
        wall=perf_counter() - start,
        cpu=process_time() - cpu,
        rss=rss(),
        done=k,
        source=SOURCE,
    )
    print(k, rec, flush=True)
    rec["rows"] = rows
    path.write_text(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    initialize()
    for k in sys.argv[1:]:
        run(int(k))
