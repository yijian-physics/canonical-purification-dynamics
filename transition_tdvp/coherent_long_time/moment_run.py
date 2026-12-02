"""Generate spatial S120 moment-root outputs and independent small-chain scores."""

import csv
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
import numpy as np
from .moment_root import choose, all_later, identity_lower
from .replica import SpinClocks, outward_decimal
from ..coherent import spin_interval_xbasis

OUT = Path(__file__).with_name("results")


def materialized(cores):
    n = len(cores)
    a = cores[0][0]
    for x in cores[1:]:
        a = (a @ x.reshape(x.shape[0], -1)).reshape(-1, x.shape[-1])
    return (
        a.reshape((2,) * (2 * n))
        .transpose(list(range(0, 2 * n, 2)) + list(range(1, 2 * n, 2)))
        .reshape(2**n, -1)
    )


def grid():
    for n in (4, 6, 8, 16, 32, 64, 128, 256, 1024, 4096):
        for t in (
            (0.001, 0.1, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0, 32.0)
            if n <= 128
            else (0.75, 1.0, 1.5, 2.0, 2.5, 4.0, 8.0, 32.0)
        ):
            yield n, t, 2
    for n, t in (
        (8, 0.5),
        (16, 0.75),
        (32, 1.0),
        (128, 1.25),
        (1024, 1.5),
        (4096, 1.75),
    ):
        yield n, t, 3


def run(n, t, k):
    started = perf_counter()
    chart = SpinClocks(n).advance(F(str(t)) / 3).advance(2 * F(str(t)) / 3)
    r, cm = choose(chart, target=0.0001, max_nodes=k)
    elapsed = perf_counter() - started
    start = perf_counter()
    cores = r.cores("x")
    physical = perf_counter() - start
    lower = identity_lower(cm)
    scale = 10**12
    future = [all_later(chart, cm, j) for j in range(1, 2 * k, 2)]
    row = dict(
        n=n,
        t=t,
        replica_order=4 * k,
        target=0.0001,
        degree=r.degree,
        formal_bond=r.formal_bond,
        physical_bond=max(a.shape[0] for a in cores),
        unique_core_bytes=sum(a.nbytes for a in {id(x): x for x in cores}.values()),
        upper=outward_decimal(r.bound),
        success=r.bound <= F(1, 10000),
        pass_001=r.bound <= F(1, 1000),
        stationary_lower=float((lower * scale).__floor__() / scale),
        stationary_upper=outward_decimal(min(F(2), all_later(chart, cm, 0))),
        future_degree=2 * int(np.argmin(future)) + 1,
        future_upper=outward_decimal(min(future)),
        root_and_certificate_seconds=elapsed,
        materialize_seconds=physical,
        measured_signed=None,
        measured_trace_error=None,
        negative_norm=None,
        measured_stationary=None,
    )
    if n <= 8:
        density = spin_interval_xbasis(n, t)
        eig, u = np.linalg.eigh(density)
        true = (u * np.sqrt(np.maximum(0.0, eig))) @ u.T
        x = materialized(cores)
        row.update(
            measured_signed=float(np.linalg.norm(true - x)),
            measured_trace_error=float(
                np.abs(np.linalg.eigvalsh(x @ x - density)).sum()
            ),
            negative_norm=float(np.linalg.norm(np.minimum(0.0, np.linalg.eigvalsh(x)))),
            measured_stationary=float(
                np.linalg.norm(true - np.eye(len(x)) / np.sqrt(len(x)))
            ),
        )
        if row["measured_signed"] > float(row["upper"]) + 1e-7:
            raise ArithmeticError("independent score exceeds enclosure")
    return row


def main():
    rows = []
    for args in grid():
        rows.append(run(*args))
        with (OUT / "moment_grid.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(*args, rows[-1]["upper"], flush=True)


if __name__ == "__main__":
    main()
