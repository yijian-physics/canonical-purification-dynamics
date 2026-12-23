"""Common preparations, physical clocks and finite-ring observers for comparison."""

from functools import lru_cache
from pathlib import Path
import gzip
import json
import numpy as np

OUT = Path(__file__).with_name("results")
RATES = (0.05, 0.15, 0.30, 0.44, 0.80, 1.0)
MARKS = (0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)


def initial_population(n, prep):
    from ..adaptive_stabilized.scan_tdvp import parity

    if prep == "uniform":
        p = (parity(n) == 1).astype(float)
    elif prep == "pairs" and n % 2 == 0:
        p = np.array([1.0])
        for _ in range(n // 2):
            p = np.kron(p, [1.0, 0.0, 0.0, 1.0])
    else:
        raise ValueError("expected uniform odd ring or even-length pair product")
    return p / p.sum()


def clocks(horizon, dt):
    if not np.isfinite([dt, horizon]).all() or min(dt, horizon) <= 0:
        raise ValueError("positive horizon and step required")
    t = 0.0
    yield t
    for stop in [s for s in MARKS if s < horizon] + [float(horizon)]:
        while t < stop:
            t = min(t + dt, stop)
            yield t


def physical_sweep(p, n, alpha, h, order=None):
    from ..local_lift_comparison.ring import event, cyclic_order

    g = event(alpha, h / 2)
    order = range(n) if order is None else order
    for center in [*order, *reversed(order)]:
        start = (center - 1) % n
        local = cyclic_order(p, start, n).reshape(8, -1)
        p = cyclic_order(g @ local, -start, n)
    return p


@lru_cache(maxsize=2)
def generator(n, alpha):
    from ..swssb import swssb_generator

    return swssb_generator(n, alpha)


def exact_populations(n, alpha, prep, times):
    from scipy.sparse.linalg import expm_multiply

    p = initial_population(n, prep)
    previous = 0.0
    g = generator(n, alpha)
    for t in times:
        if t < previous:
            raise ValueError("expected chronological times")
        if t > previous:
            p = expm_multiply((t - previous) * g, p)
        yield p
        previous = t


def write(name, summary, scores):
    OUT.mkdir(exist_ok=True)
    dest = OUT / (name + ".json.gz")
    with gzip.open(dest.with_suffix(".tmp"), "wt") as f:
        json.dump(
            dict(summary=summary, scores=scores),
            f,
            allow_nan=False,
            separators=(",", ":"),
        )
    dest.with_suffix(".tmp").replace(dest)
