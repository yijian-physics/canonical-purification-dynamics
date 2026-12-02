"""Isolate temporary opening storage at fixed regular S120 bonds and physical time."""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
import numpy as np

from factor_tdvp.tangent_solver import matrix
from ..offcritical_siip.spin_score import dense_blocks
from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig
from .spin import Adapter

OUT = Path(__file__).parent / "results"


def open_with_budget(model, t, cap, work, extra):
    gram_cap = max(1, min(cap + extra, work - 1))
    return model.window_open(t, cap, gram_cap, True)


def run(n, gamma, cap, extra):
    class Arm(Adapter):
        def open(self, t, cap, work):
            return open_with_budget(self, t, cap, work, extra)

    model = Arm(n=n, gamma=gamma)
    cfg = Config(
        cap=cap,
        max_cap=cap,
        adaptive_bond=False,
        opening=0.01,
        step=0.01,
        max_dt=8.0,
        seconds=550,
        atol=0.001,
        positivity_tol=0.01,
        reuse_endpoint_force=True,
        solver=SolverConfig(iterations=200, rtol=1e-5),
    )
    rows = []
    observer = 0.0
    for t, x, r in evolve(model, 8.0, cfg, [0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0]):
        row = dict(r, t=t)
        if r["accepted"]:
            start = perf_counter()
            err = (
                0.0
                if not t
                else float(np.linalg.norm(matrix(x) - dense_blocks(n, t, gamma)))
            )
            row["signed_error"] = err
            observer += perf_counter() - start
        rows.append(row)
    ac = [r for r in rows if r["accepted"]]
    stages = [s for r in rows for s in r["stages"] if not s.get("reused")]
    s = dict(
        model="spin",
        n=n,
        gamma=gamma,
        cap=cap,
        extra=extra,
        T=8.0,
        reached=ac[-1]["t"],
        peak_error=max(r["signed_error"] for r in ac),
        terminal_error=ac[-1]["signed_error"],
        matvecs=sum(s["matvecs"] for s in stages),
        unconverged=sum(not s["converged"] for s in stages),
        opening_error=ac[1]["signed_error"],
        opening_bond=ac[1]["bond"],
        evolution_seconds=rows[-1]["seconds"],
        observer_seconds=observer,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (2**20 if sys.platform == "darwin" else 1024),
    )
    with gzip.open(
        OUT / f"opening_budget_n{n}_g{gamma:g}_extra{extra}.json.gz", "wt"
    ) as f:
        json.dump(
            dict(summary=s, config=asdict(cfg), rows=rows),
            f,
            allow_nan=False,
            default=lambda a: a.item(),
        )
    print(json.dumps(s))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name, typ in [("n", int), ("gamma", float), ("cap", int), ("extra", int)]:
        p.add_argument(name, type=typ)
    a = p.parse_args()
    run(a.n, a.gamma, a.cap, a.extra)
