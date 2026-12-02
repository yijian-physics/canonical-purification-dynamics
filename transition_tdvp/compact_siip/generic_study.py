"""Generic Liouvillian-MPO benchmark on the CZ-conjugated cluster chain.

The physical jumps Z X Z and Z do not all commute. Their conjugation
superoperators commute and give an independent exact root of MPO bond four.
"""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter, process_time

from . import Config, MPOModel, SolverConfig, evolve
from .tensor import distance
from ..general_offcritical.cluster_study import generator, local_terms, reference


def run(n, seed, seconds):
    start = perf_counter()
    model = MPOModel(
        reference(n, 0), generator(n), seed=local_terms(n) if seed == "local" else None
    )
    cfg = Config(
        opening=0,
        cap=6,
        max_cap=6,
        work_factor=2,
        adaptive_bond=False,
        atol=3e-4,
        step=0.05,
        max_dt=0.5,
        positivity_tol=0.01,
        seconds=seconds,
        reuse_endpoint_force=True,
        solver=SolverConfig(iterations=32, rtol=1e-4),
    )
    setup = perf_counter() - start
    cpu = process_time()
    scoring = score_cpu = 0.0
    stages, scores = [], []
    peak_bond = 0
    for t, x, row in evolve(model, 1.0, cfg, checkpoints=(0.125, 0.5, 1.0)):
        stages.extend(s for s in row["stages"] if not s.get("reused"))
        if row["accepted"]:
            mark, mark_cpu = perf_counter(), process_time()
            scores.append((t, distance(x, reference(n, t))))
            scoring += perf_counter() - mark
            score_cpu += process_time() - mark_cpu
            peak_bond = max(peak_bond, x.bond_dimension())
    peak = max(error for _, error in scores)
    end, terminal = scores[-1]
    return dict(
        n=n,
        seed=seed,
        cap=cfg.cap,
        work=12,
        atol=cfg.atol,
        iterations=cfg.solver.iterations,
        rtol=cfg.solver.rtol,
        target=0.01,
        reached=end,
        pass_1pct=end == 1.0 and peak <= 0.01,
        peak=peak,
        terminal=terminal,
        steps=len(scores) - 1,
        root_bond=peak_bond,
        force_bond=max((s["force_bond"] for s in stages), default=0),
        coordinates=max((s["dimension"] for s in stages), default=0),
        fresh_forces=len(stages),
        converged=sum(s["converged"] for s in stages),
        matvecs=sum(s["matvecs"] for s in stages),
        setup_s=setup,
        evolution_s=row["seconds"],
        scoring_s=scoring,
        evolution_cpu_s=process_time() - cpu - score_cpu,
        seed_s=sum(s["seed_seconds"] for s in stages),
        solve_s=sum(s["solve_seconds"] for s in stages),
        signed_endpoints=json.dumps(scores, separators=(",", ":")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", type=int, nargs="+", default=[32, 128, 256])
    p.add_argument(
        "--seeds",
        choices=("previous", "local"),
        nargs="+",
        default=["previous", "local"],
    )
    p.add_argument("--seconds", type=float, default=420)
    p.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "results" / "generic.csv"
    )
    args = p.parse_args()
    with args.output.open("w", newline="") as stream:
        writer = None
        for n in args.sizes:
            for seed in args.seeds:
                row = run(n, seed, args.seconds)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(
                    n, seed, row["reached"], row["peak"], row["evolution_s"], flush=True
                )
