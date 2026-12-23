"""Run the published odd-ring S-II-P profile at a size beyond dense observation."""

import argparse
import json
from pathlib import Path
from time import process_time, perf_counter
import numpy as np
from ..compact_siip.ring import Adapter
from ..compact_siip.ring_study import rss_mib
from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig
from .scaling_observer import count_pmf, mc_file, witness
from .study import MARKS, write


def run(
    n,
    alpha,
    cap,
    atol=0.0008,
    seconds=1200.0,
    horizon=8.0,
    snapshots=None,
    iterations=96,
    every=False,
):
    cfg = Config(
        cap=cap,
        max_cap=cap,
        opening=0,
        step=0.04,
        max_dt=0.4,
        atol=atol,
        adaptive_bond=False,
        work_factor=2,
        positivity_tol=0.01,
        reuse_endpoint_force=True,
        seconds=seconds,
        solver=SolverConfig(iterations=iterations, rtol=1e-5),
    )
    model = Adapter(n, alpha)
    hist = json.loads(mc_file(n, alpha, "uniform", 32768).read_text())["hist"]
    rows = []
    actions = 0
    elapsed = cpu = 0.0
    peak = rss_mib()
    stop_reason = "horizon"
    stop_detail = None
    rejected = 0
    stream = evolve(model, horizon, cfg, [t for t in MARKS if t <= horizon])
    while True:
        wall, pcpu = perf_counter(), process_time()
        try:
            t, x, rec = next(stream)
        except StopIteration:
            break
        elapsed += perf_counter() - wall
        cpu += process_time() - pcpu
        peak = max(peak, rss_mib())
        actions += sum(k["matvecs"] for k in rec["stages"] if not k.get("reused"))
        if rec.get("stopped"):
            stop_reason = rec.get("kind", "stopped")
            stop_detail = rec.get("reason")
        if not rec["accepted"] and "proposed" in rec:
            rejected += 1
        if rec["accepted"]:
            row = dict(
                t=t,
                bond=x.bond,
                actions=actions,
                evolution_cpu_s=cpu,
                evolution_wall_s=elapsed,
            )
            if str(float(t)) in hist:
                row["count_lcb"] = witness(hist[str(float(t))], count_pmf(x.a))
            if snapshots and (str(float(t)) in hist or every):
                snapshots.mkdir(parents=True, exist_ok=True)
                label = (
                    format(t, ".17g")
                    if every and str(float(t)) not in hist
                    else format(t, "g")
                )
                np.savez(snapshots / f"t{label}.npz", *x.a, order=np.arange(n))
            rows.append(row)
    name = (
        f"baseline_large_siip_uniform_n{n}_a{alpha:g}_c{cap}_t{horizon:g}_tol{atol:g}"
    )
    if iterations != 96:
        name += f"_i{iterations}"
    s = dict(
        stop=stop_reason,
        stop_detail=stop_detail,
        rejected=rejected,
        iterations=iterations,
        method="siip-large",
        n=n,
        alpha=alpha,
        prep="uniform",
        cap=cap,
        atol=atol,
        seconds_budget=seconds,
        horizon=horizon,
        reached=rows[-1]["t"],
        steps=len(rows) - 1,
        actions=actions,
        wall_s=elapsed,
        cpu_s=cpu,
        rss_mib=peak,
        peak_count_lcb=max(r.get("count_lcb", 0) for r in rows),
    )
    write(name, s, rows)
    print(name, s, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("n", type=int)
    p.add_argument("alpha", type=float)
    p.add_argument("cap", type=int)
    p.add_argument("--atol", type=float, default=0.0008)
    p.add_argument("--seconds", type=float, default=1200.0)
    p.add_argument("--horizon", type=float, default=8.0)
    p.add_argument("--snapshots", type=Path)
    p.add_argument("--iterations", type=int, default=96)
    p.add_argument("--every", action="store_true")
    run(**vars(p.parse_args()))
