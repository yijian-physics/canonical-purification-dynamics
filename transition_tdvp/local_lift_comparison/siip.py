"""Score additional sizes using the published compact S-II-P production profile."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from factor_tdvp.tangent_solver import matrix
from ..compact_siip import evolve
from ..compact_siip.__main__ import setup
from ..compact_siip.ring_study import rss_mib
from ..offcritical_siip.spin_score import dense_blocks
from ..pump_scaling.representation import score
from ..root_only_certified.ring_observer import vector
from ..spcg_galerkin_scaling.ring_reference import references

OUT = Path(__file__).with_name("results")


def run(name, n, rate):
    start, cpu = perf_counter(), process_time()
    model, cfg = setup(name, n, rate)
    marks = ([0.0001, 0.001] if name == "pump" else []) + [
        0.01,
        0.125,
        0.5,
        1.0,
        2.0,
        4.0,
        8.0,
    ]
    states, times = [], []
    actions = 0
    for t, x, rec in evolve(model, 8.0, cfg, marks):
        actions += sum(s["matvecs"] for s in rec["stages"] if not s.get("reused"))
        if rec["accepted"]:
            states.append(x)
            times.append(t)
    seconds, cpu_s, rss = perf_counter() - start, process_time() - cpu, rss_mib()
    start = perf_counter()
    points = []
    if name == "ring":
        for t, x, p in zip(times, states, references(n, rate, "uniform", times)):
            err = float(np.linalg.norm(vector(x) - np.sqrt(np.maximum(0, p))))
            points.append(dict(t=t, lower=err, upper=err))
    else:
        for t, x in zip(times, states):
            if name == "pump":
                bounds = score(x, t, rate, target=0.01)
                lo, hi = bounds["lower"], bounds["upper"]
            else:
                lo = hi = (
                    float(np.linalg.norm(matrix(x) - dense_blocks(n, t, rate)))
                    if t
                    else 0.0
                )
            points.append(dict(t=t, lower=lo, upper=hi))
    stats = dict(
        model=name,
        n=n,
        rate=rate,
        cap=cfg.cap,
        reached=times[-1],
        steps=len(times) - 1,
        actions=actions,
        peak_upper=max(p["upper"] for p in points),
        evolution_s=seconds,
        evolution_cpu_s=cpu_s,
        evolution_rss_mib=rss,
        observer_s=perf_counter() - start,
    )
    dest = OUT / f"siip_{name}_n{n}_r{rate:g}.json.gz"
    with gzip.open(dest, "wt") as f:
        json.dump(dict(summary=stats, points=points), f, allow_nan=False)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=("ring", "spin", "pump"))
    p.add_argument("n", type=int)
    p.add_argument("rate", type=float)
    args = p.parse_args()
    run(args.name, args.n, args.rate)
