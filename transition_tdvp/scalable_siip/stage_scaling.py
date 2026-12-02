"""Fresh-process fixed-bond cost of a frozen physical-site Galerkin solve."""

from dataclasses import asdict
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
from . import pump, spin, ring

OUT = Path(__file__).parent / "results" / "stage_scaling.json"


def measure(model, n):
    tick = perf_counter()
    if model == "pump":
        c = pump.Config(n=n, cap=4, work=8, iterations=4, source_mode="direct")
        x, _ = pump.prepare(c, 0.001)
        solve = lambda: pump.force(x, c)
        cores = x.tensors
    elif model == "spin":
        c = spin.Config(
            n=n,
            cap=4,
            work=8,
            factor_cap=4,
            window=3,
            iterations=4,
            metric="identity",
            solver="arnoldi",
            adaptive_krylov=False,
        )
        x, _, _ = spin.opening(c, 0.001)
        solve = lambda: spin.velocity(x, c, t=0.001)
        cores = x.tensors
    else:
        ring.tt.FAST_REDUCE.set(True)
        c = ring.Config(n=n, cap=4, work=8, iterations=4)
        x, _, _ = ring.step(ring.tt.uniform(n), None, 0.02, c)
        solve = lambda: ring.velocity(x, None, c)
        cores = x.a
    prep = perf_counter() - tick
    secs = []
    for _ in range(4):
        tick = perf_counter()
        f, z = solve()
        secs.append(perf_counter() - tick)
    return dict(
        model=model,
        n=n,
        settings=asdict(c),
        cap=4,
        work=8,
        bond=max(a.shape[-1] for a in cores),
        root_bytes=sum(a.nbytes for a in cores),
        coordinates=z["dimension"],
        matvecs=z["matvecs"],
        iterations=z["iterations"],
        seconds=secs,
        median_warm_seconds=float(np.median(secs[1:])),
        setup_seconds=prep,
        process_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1048576 if sys.platform == "darwin" else 1024),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", nargs=2)
    args = p.parse_args()
    if args.case:
        print(json.dumps(measure(args.case[0], int(args.case[1]))))
    else:
        rows = []
        for model in ("ring", "pump", "spin"):
            for n in (8, 16, 32, 64):
                cmd = [
                    sys.executable,
                    "-m",
                    "transition_tdvp.scalable_siip.stage_scaling",
                    "--case",
                    model,
                    str(n),
                ]
                env = {
                    **os.environ,
                    **{
                        k: "1"
                        for k in (
                            "OPENBLAS_NUM_THREADS",
                            "VECLIB_MAXIMUM_THREADS",
                            "OMP_NUM_THREADS",
                        )
                    },
                }
                rows.append(json.loads(subprocess.check_output(cmd, env=env)))
        OUT.write_text(json.dumps(rows, indent=2) + "\n")
