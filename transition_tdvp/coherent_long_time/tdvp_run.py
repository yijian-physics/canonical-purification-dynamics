"""Run and independently score physical-site S120 shifted Galerkin trajectories."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import argparse
import gzip
import json
import resource
import signal
import numpy as np
from factor_tdvp.tangent_solver import matrix
from ..coherent import spin_interval_xbasis
from .tdvp import (
    Run,
    drive,
    scaled_length,
    channel,
    initial,
    true_scaled_gap,
    multiply,
    tn,
    sign,
)

ROOT = Path(__file__).parent / "tdvp_results"


def score(n, t, x):
    if n > 9:
        # Physical-site reference transfer written independently in S125.
        from ..spcg_galerkin_scaling.coherent_reference import spin_density_mpo

        rho = spin_density_mpo(n, t)
        had = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
        rot = np.kron(had, had)
        rho.tensors = [np.einsum("uv,avb->aub", rot, a) for a in rho.tensors]
        dr = scaled_length(n) * tn.distance(multiply(x, x), rho)
        bound = sign(x, max(16, x.bond_dimension() * 3)) + true_scaled_gap(n, t)
        return dict(
            s125_scaled_density=dr, s125_cp_upper=dr / bound if bound > 0 else None
        )

    rho = spin_interval_xbasis(n, t)
    vals, U = np.linalg.eigh(rho)
    root = (U * np.sqrt(np.maximum(vals, 0.0))) @ U.conj().T
    a = matrix(x)
    return dict(
        cp=float(np.linalg.norm(a - root)),
        neg=float(np.linalg.norm(np.minimum(np.linalg.eigvalsh(a), 0.0))),
        error_to_identity=float(
            np.linalg.norm(root - np.eye(len(root)) / scaled_length(n))
        ),
    )


def trial(c):
    ROOT.mkdir(exist_ok=True)
    scores = []
    states = []
    name = f"n{c.n}_opening{c.start:g}_t{c.stop:g}_d{c.chi}_h{c.h:g}_w{c.work}_{c.integrator}_src{int(c.exact_source)}_sym{int(c.stable)}_{c.polynomial}{c.degree}_pauli{int(c.pauli)}.json.gz"
    dest = ROOT / name
    if dest.exists():
        return name, "cached"
    rows = []
    start = perf_counter()
    last = 0.0

    def append(r):
        nonlocal last
        if r["kind"] in ("accepted", "opening"):
            last = r["t"]
        rows.append(r)

    def observe(t, x):
        if c.n <= 9 or any(
            abs(t - z) < 1e-10
            for z in (c.start, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, c.stop)
        ):
            states.append((t, x))

    def deadline(sig, frame):
        raise TimeoutError("wall_budget")

    prev = signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, c.budget)
    try:
        drive(c, append, observe)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError, TimeoutError) as err:
        rows.append(dict(kind="failed", t=last, reason=str(err)))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev)
    numerical = perf_counter() - start
    if states:
        saved = [
            (t, x)
            for t, x in states
            if abs(t - c.start) < 1e-10 or abs(t - last) < 1e-10
        ]
        cores = {
            f"x{i}_{j}": a
            for i, (_, x) in enumerate(saved)
            for j, a in enumerate(x.tensors)
        }
        np.savez_compressed(
            ROOT / name.replace(".json.gz", ".npz"),
            times=np.array([t for t, _ in saved]),
            **cores,
        )
    for t, x in states:
        scores.append(dict(t=t, **score(c.n, t, x)))
    data = dict(
        case=asdict(c),
        rows=rows,
        seconds=numerical,
        scoring_seconds=perf_counter() - start - numerical,
        peak_worker_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scores=scores,
    )
    with gzip.open(dest, "wt") as f:
        json.dump(data, f, allow_nan=False)
    return (
        name,
        rows[-1]["kind"],
        last,
        [
            (l.get("cp_bound"), l.get("lower"))
            for l in rows
            if l["kind"] in ("accepted", "opening")
        ][-1:],
        numerical,
    )


def grid(group):
    def case(n, start, chi, h, stop=8.0, work=16, seconds=90.0):
        return Run(n=n, start=start, chi=chi, h=h, stop=stop, work=work, budget=seconds)

    if group == "small":
        return [
            case(n, t, c, h)
            for n, t, c, h in (
                (4, 1.0, 4, 0.1),
                (6, 1.0, 4, 0.1),
                (6, 1.5, 4, 0.1),
                (8, 1.5, 4, 0.1),
                (6, 1.0, 8, 0.1),
                (8, 1.5, 8, 0.1),
            )
        ]
    if group == "entrance":
        return [
            Run(
                n=n,
                start=t,
                stop=8.0,
                chi=c,
                work=w,
                h=h,
                budget=250.0,
                polynomial="chebyshev",
                degree=32,
            )
            for n, t, c, w, h in (
                (6, 0.25, 8, 32, 0.1),
                (6, 0.5, 4, 16, 0.1),
                (8, 0.5, 8, 24, 0.1),
                (10, 0.75, 6, 24, 0.1),
                (12, 1.0, 4, 16, 0.1),
                (16, 1.25, 4, 16, 0.1),
                (8, 0.25, 8, 24, 0.1),
            )
        ]
    if group == "extended":
        return [
            Run(
                n=n,
                start=t,
                stop=stop,
                chi=c,
                work=w,
                h=h,
                budget=300.0,
                polynomial="chebyshev",
                degree=18,
            )
            for n, t, c, w, h, stop in (
                (8, 0.5, 6, 20, 0.05, 8.0),
                (12, 1.0, 5, 16, 0.15, 16.0),
                (16, 1.25, 4, 12, 0.2, 16.0),
                (24, 1.5, 4, 12, 0.3, 16.0),
                (32, 1.5, 4, 12, 0.25, 32.0),
                (32, 2.0, 4, 12, 0.25, 32.0),
                (48, 2.5, 3, 8, 0.5, 32.0),
                (64, 3.0, 3, 8, 0.5, 32.0),
                (128, 3.5, 3, 8, 0.5, 32.0),
            )
        ]
    if group == "early":
        return [
            Run(
                n=n,
                start=t,
                stop=8.0,
                chi=c,
                work=w,
                h=h,
                budget=210.0,
                polynomial="chebyshev",
                degree=degree,
            )
            for n, t, c, w, h, degree in (
                (6, 0.125, 12, 32, 0.05, 48),
                (6, 0.25, 12, 32, 0.05, 36),
                (6, 0.25, 12, 32, 0.025, 40),
                (8, 0.5, 8, 24, 0.05, 32),
                (8, 0.375, 8, 24, 0.05, 32),
                (8, 0.25, 12, 24, 0.05, 48),
            )
        ]
    if group == "pauli_large":
        return [
            Run(
                n=n,
                start=t,
                stop=stop,
                chi=c,
                work=w,
                h=h,
                budget=210.0,
                degree=order,
                polynomial=polynomial,
            )
            for n, t, c, w, h, stop, order, polynomial in (
                (32, 1.5, 4, 12, 0.25, 32.0, 18, "chebyshev"),
                (48, 2.5, 3, 8, 0.5, 32.0, 10, "binomial"),
                (64, 3.0, 3, 8, 0.5, 32.0, 10, "binomial"),
                (128, 3.5, 3, 8, 0.5, 32.0, 10, "binomial"),
                (64, 2.0, 3, 8, 0.5, 32.0, 18, "chebyshev"),
                (48, 1.5, 4, 12, 0.25, 32.0, 18, "chebyshev"),
                (24, 1.0, 4, 12, 0.2, 16.0, 24, "chebyshev"),
            )
        ]
    if group == "large_early":
        return [
            Run(
                n=n,
                start=t,
                stop=stop,
                chi=c,
                work=w,
                h=h,
                budget=210.0,
                degree=20,
                polynomial="chebyshev",
            )
            for n, t, c, w, h, stop in (
                (128, 2.0, 3, 8, 0.5, 32.0),
                (64, 1.5, 3, 8, 0.4, 32.0),
                (48, 1.25, 4, 12, 0.25, 16.0),
            )
        ]
    if group == "controls":
        return [
            Run(
                n=6,
                start=1.5,
                stop=8.0,
                chi=4,
                work=16,
                h=h,
                integrator=integrator,
                budget=120.0,
            )
            for h in (0.05, 0.1)
            for integrator in ("midpoint", "lawson")
        ]
    if group == "large":
        return [
            case(n, t, c, h, stop, work, seconds)
            for n, t, c, h, stop, work, seconds in (
                (10, 1.5, 4, 0.1, 8.0, 12, 180.0),
                (12, 2.0, 4, 0.1, 8.0, 12, 180.0),
                (16, 2.0, 4, 0.1, 8.0, 12, 180.0),
                (24, 2.5, 4, 0.1, 8.0, 12, 240.0),
                (32, 3.0, 3, 0.1, 8.0, 8, 240.0),
            )
        ]
    if group == "refinement":
        return [
            case(n, t, c, h, stop, work, seconds)
            for n, t, c, h, stop, work, seconds in (
                (6, 1.0, 4, 0.05, 8.0, 12, 140.0),
                (8, 1.5, 4, 0.05, 8.0, 12, 180.0),
                (12, 2.0, 4, 0.05, 8.0, 12, 180.0),
                (6, 0.5, 8, 0.1, 8.0, 24, 90.0),
                (8, 0.5, 8, 0.1, 8.0, 24, 90.0),
                (16, 1.0, 4, 0.1, 8.0, 12, 90.0),
            )
        ]
    raise ValueError(group)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("groups", nargs="*")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--case")
    a = p.parse_args()
    cases = (
        [Run(**json.loads(a.case))]
        if a.case
        else [s for g in a.groups for s in grid(g)]
    )
    with ProcessPoolExecutor(a.workers) as pool:
        for job in as_completed([pool.submit(trial, c) for c in cases]):
            print(job.result(), flush=True)
