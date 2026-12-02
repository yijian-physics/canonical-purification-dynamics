"""Off-critical SWSSB benchmark with offline signed-root scoring at all accepted times."""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig
from ..unified_siip.ring import Adapter as Baseline
from ..spcg_galerkin_scaling.ring_reference import references
from ..root_only_certified.ring_observer import vector
from ..adaptive_stabilized.scan_tdvp import parity_round
from .ring import Adapter

OUT = Path(__file__).parent / "results"


def run(
    n,
    alpha,
    horizon=4.0,
    cap=16,
    atol=3e-4,
    iterations=24,
    rtol=1e-3,
    seconds=120.0,
    baseline=False,
):
    model = Baseline(n, alpha, metric="identity") if baseline else Adapter(n, alpha)
    cfg = Config(
        cap=cap,
        max_cap=cap,
        opening=0.0,
        atol=atol,
        adaptive_bond=False,
        step=0.04,
        max_dt=0.4,
        reuse_endpoint_force=True,
        work_factor=2.0,
        positivity_tol=0.01,
        seconds=seconds,
        solver=SolverConfig(iterations=iterations, rtol=rtol),
    )
    records, states, times = [], [], []
    tick = perf_counter()
    stops = [s for s in (0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0) if s <= horizon]
    for t, x, r in evolve(model, horizon, cfg, stops):
        records.append(dict(r, t=t))
        if r["accepted"]:
            times.append(t)
            states.append(x)
    evolution_seconds = perf_counter() - tick
    tick = perf_counter()
    scores = []
    for t, x, p in zip(times, states, references(n, alpha, "uniform", times)):
        exact = np.sqrt(np.maximum(p, 0))
        numerical = vector(x)
        scores.append(
            dict(t=t, signed=float(np.linalg.norm(numerical - exact)), bond=x.bond)
        )
    worst = int(np.argmax([s["signed"] for s in scores]))
    reference = np.sqrt(
        np.maximum(next(references(n, alpha, "uniform", [times[worst]])), 0)
    )
    bond = states[worst].bond
    lower = max(
        np.linalg.norm(
            np.linalg.svd(reference.reshape(2**k, -1), compute_uv=False)[bond:]
        )
        for k in range(1, n // 2 + 1)
    )
    attainable = np.linalg.norm(reference - parity_round(reference, n, bond)[0])
    stages = [s for r in records for s in r["stages"] if not s.get("reused")]
    result = dict(
        n=n,
        alpha=alpha,
        horizon=horizon,
        peak=scores[worst]["signed"],
        complete=times[-1] == horizon,
        reached=times[-1],
        cap=cap,
        solver="gmres" if baseline else "minres",
        atol=atol,
        max_iter=iterations,
        rtol=rtol,
        steps=len(times) - 1,
        rejects=sum("proposed" in r and not r["accepted"] for r in records),
        force_calls=len(stages),
        matvecs=sum(s["matvecs"] for s in stages),
        unconverged=sum(not s["converged"] for s in stages),
        max_relative_residual=max((s["relative_residual"] for s in stages), default=0),
        evolution_seconds=evolution_seconds,
        observer_seconds=perf_counter() - tick,
        worst_time=times[worst],
        cut_floor=float(lower),
        attainable=float(attainable),
    )
    payload = dict(config=asdict(cfg), summary=result, records=records, scores=scores)
    tag = f"ring_n{n}_a{alpha:g}_t{horizon:g}_c{cap}_{result['solver']}_i{iterations}_r{rtol:g}_a{atol:g}"
    OUT.mkdir(exist_ok=True)
    dest = OUT / (tag + ".json.gz")
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(payload, f, allow_nan=False, default=lambda v: v.item())
    tmp.replace(dest)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, nargs="+", default=[6, 10, 14])
    p.add_argument("--alpha", type=float, nargs="+", default=[0.15, 0.3, 0.8])
    p.add_argument("--time", type=float, default=4.0)
    p.add_argument("--cap", type=int, default=16)
    p.add_argument("--atol", type=float, default=3e-4)
    p.add_argument("--iterations", type=int, default=24)
    p.add_argument("--rtol", type=float, default=1e-3)
    p.add_argument("--seconds", type=float, default=120.0)
    p.add_argument("--baseline", action="store_true")
    a = p.parse_args()
    for n in a.n:
        for alpha in a.alpha:
            run(
                n,
                alpha,
                a.time,
                a.cap,
                a.atol,
                a.iterations,
                a.rtol,
                a.seconds,
                a.baseline,
            )
