"""Connected pump trajectories scored independently at every accepted endpoint."""

import argparse
from dataclasses import asdict
import gzip, json
from pathlib import Path
from time import perf_counter
import numpy as np
from .adapter import Adapter
from .numerics import Correction
from .representation import score
from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig

OUT = Path(__file__).parent / "results"
MARKS = (0.0001, 0.001, 0.01, 0.03125, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 24.0)


def run(tag, adapter, config, T=24.0, target=1e-3):
    OUT.mkdir(exist_ok=True)
    data = []
    snapshots = {}
    evolution = scoring = 0.0
    issue = None
    worst = -1.0
    iterator = iter(
        evolve(adapter, T, config, checkpoints=[t for t in MARKS if t <= T])
    )
    last = None
    while True:
        tick = perf_counter()
        try:
            t, x, r = next(iterator)
        except StopIteration:
            break
        except (ValueError, ArithmeticError, MemoryError, np.linalg.LinAlgError) as exc:
            evolution += perf_counter() - tick
            issue = str(exc)
            break
        evolution += perf_counter() - tick
        row = dict(r, t=t, bond=adapter.bond(x))
        if r["accepted"]:
            last = x
            tick = perf_counter()
            row["score"] = score(x, t, adapter.gamma, target=target)
            scoring += perf_counter() - tick
            if row["score"]["upper"] > worst:
                worst = row["score"]["upper"]
                snapshots["worst"] = (t, x)
            snapshots["terminal"] = (t, x)
            if t in (0.0001, 0.01, 0.125, 1.0, 8.0, 24.0):
                snapshots["t" + str(t)] = (t, x)
        data.append(row)
        if r["accepted"] and t in (0.125, 1.0, 8.0, 24.0):
            print(
                json.dumps(
                    dict(
                        progress=tag,
                        t=t,
                        upper=row["score"]["upper"],
                        seconds=evolution,
                    )
                ),
                flush=True,
            )
    accepted = [r for r in data if r["accepted"]]
    if not accepted:
        raise RuntimeError("no initial state")
    end = accepted[-1]["t"]
    stages = [s for r in data for s in r.get("stages", []) if not s.get("reused")]
    summary = dict(
        case=tag,
        n=adapter.n,
        gamma=adapter.gamma,
        T=T,
        target=target,
        reached=end,
        complete=end == T,
        peak_lower=max(r["score"]["lower"] for r in accepted),
        peak_upper=max(r["score"]["upper"] for r in accepted),
        terminal_upper=accepted[-1]["score"]["upper"],
        steps=len(accepted) - 1,
        rejected=sum(not r["accepted"] and "proposed" in r for r in data),
        peak_bond=max(r["bond"] for r in accepted),
        force_calls=len(stages),
        matvecs=sum(r.get("matvecs", 0) for r in stages),
        evolution_seconds=evolution,
        scoring_seconds=scoring,
        issue=issue or (data[-1].get("reason", data[-1]["kind"]) if end < T else None),
    )
    payload = dict(
        adapter=asdict(adapter), config=asdict(config), summary=summary, rows=data
    )
    dest = OUT / (tag + ".json.gz")
    temp = dest.with_suffix(".tmp")
    with gzip.open(temp, "wt") as f:
        json.dump(payload, f, allow_nan=False, default=lambda z: z.item())
    temp.replace(dest)
    for label, (t, x) in snapshots.items():
        np.savez_compressed(
            OUT / (tag + "_" + label + ".npz"),
            t=t,
            n=x.n,
            **{f"core{j}": a for j, a in enumerate(x.tensors)},
        )
    print(json.dumps(summary, default=lambda z: z.item()), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--time", type=float, default=8.0)
    p.add_argument("--target", type=float, default=1e-3)
    p.add_argument("--cap", type=int, default=16)
    p.add_argument("--work", type=float, default=1.5)
    p.add_argument("--atol", type=float, default=1e-4)
    p.add_argument("--mode", choices=("range", "gmres"), default="range")
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--rtol", type=float, default=1e-4)
    p.add_argument("--trust", type=float, default=0.15)
    p.add_argument("--residual-start", action="store_true")
    p.add_argument("--slow", action="store_true")
    p.add_argument("--no-support", action="store_true")
    p.add_argument("--no-reuse", action="store_true")
    p.add_argument("--adaptive-bond", action="store_true")
    p.add_argument("--max-dt", type=float, default=1.0)
    p.add_argument("--seconds", type=float, default=180.0)
    p.add_argument("--opening", type=float, default=1e-4)
    p.add_argument("--heun", action="store_true")
    p.add_argument("--state-tol", type=float, default=0.0)
    p.add_argument("--force-tol", type=float, default=0.0)
    p.add_argument(
        "--predictor-kind",
        choices=("legacy", "gaussian", "measured", "hybrid"),
        default="legacy",
    )
    a = p.parse_args()
    adapter = Adapter(
        n=a.n,
        gamma=a.gamma,
        mode=a.mode,
        fast=not a.slow,
        support=not a.no_support,
        state_tol=a.state_tol,
        force_tol=a.force_tol,
        predictor_kind=a.predictor_kind,
        correction=Correction(
            iterations=a.iterations,
            rtol=a.rtol,
            trust=a.trust if a.trust > 0 else None,
            range_start=not a.residual_start,
        ),
    )
    cfg = Config(
        atol=a.atol,
        cap=4 if a.adaptive_bond else a.cap,
        max_cap=a.cap,
        adaptive_bond=a.adaptive_bond,
        work_factor=a.work,
        opening=a.opening,
        step=0.02,
        max_dt=a.max_dt,
        positivity_tol=a.target,
        seconds=a.seconds,
        reuse_endpoint_force=not a.no_reuse,
        integrator="heun" if a.heun else "bs32",
        solver=SolverConfig(iterations=max(1, a.iterations), rtol=a.rtol),
    )
    run(a.tag, adapter, cfg, a.time, a.target)


if __name__ == "__main__":
    main()
