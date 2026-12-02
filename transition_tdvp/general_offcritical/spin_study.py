"""Run independently scored S120 trajectories with the common projected solver."""

import argparse
import gzip
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from ..offcritical_siip.spin_score import score
from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig
from ..unified_siip.spin import Adapter as Baseline
from .spin import Adapter

OUT = Path(__file__).parent / "results" / "spin"


def run(
    tag,
    sites,
    horizon,
    cap,
    iterations,
    rtol,
    atol,
    opening,
    seconds,
    lawson=True,
    baseline=False,
    window=3,
    warm=True,
    dense_limit=10,
    gamma=1.0,
    marginal_seed=False,
):
    model_type = Baseline if baseline else Adapter
    model = model_type(
        n=sites, gamma=gamma, metric="identity", lawson=lawson, window=window, warm=warm
    )
    if marginal_seed:
        if baseline:
            raise ValueError("baseline uses its ordinary Krylov warm start")
        model.marginal_seed = True
    cfg = Config(
        atol=atol,
        cap=cap,
        max_cap=cap,
        work_factor=2,
        step=0.01,
        opening=opening,
        max_dt=0.4,
        positivity_tol=0.01,
        adaptive_bond=False,
        reuse_endpoint_force=True,
        seconds=seconds,
        solver=SolverConfig(iterations=iterations, rtol=rtol),
    )
    marks = [
        t
        for t in [opening, 0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0]
        if opening <= t <= horizon
    ]
    iterator = iter(evolve(model, horizon, cfg, checkpoints=sorted(set(marks))))
    rows = []
    evolution = checking = 0.0
    worst = -1.0
    worst_state = None
    issue = None
    while True:
        tick = perf_counter()
        try:
            t, x, r = next(iterator)
        except StopIteration:
            break
        except (ArithmeticError, ValueError, MemoryError, np.linalg.LinAlgError) as exc:
            issue = str(exc)
            evolution += perf_counter() - tick
            break
        evolution += perf_counter() - tick
        row = dict(r, t=t, bond=x.bond_dimension())
        if r["accepted"]:
            tick = perf_counter()
            z = score(x, t, model.gamma, dense_limit=dense_limit)
            checking += perf_counter() - tick
            row["score"] = z
            if z["upper"] > worst:
                worst = z["upper"]
                worst_state = (t, x)
        rows.append(row)
    accepted = [r for r in rows if r["accepted"]]
    stages = [s for r in rows for s in r.get("stages", []) if not s.get("reused")]
    reached = accepted[-1]["t"]
    t, x = worst_state
    rank = {}
    if 0 < t and sites <= 10:
        tick = perf_counter()
        full = score(x, t, model.gamma, rank=True, dense_limit=10)
        rank = {k: full[k] for k in ("rank_floor", "achievable")}
        checking += perf_counter() - tick
    relative = [s["relative_residual"] for s in stages]
    summary = dict(
        case=tag,
        n=sites,
        gamma=model.gamma,
        T=horizon,
        reached=reached,
        complete=reached == horizon,
        target=0.01,
        passed=reached == horizon and worst <= 0.01,
        peak_upper=worst,
        peak_lower=max(r["score"]["lower"] for r in accepted),
        terminal_upper=accepted[-1]["score"]["upper"],
        worst_time=t,
        **rank,
        bond=max(r["bond"] for r in accepted),
        steps=len(accepted) - 1,
        rejections=sum("proposed" in r and not r["accepted"] for r in rows),
        force_calls=len(stages),
        matvecs=sum(s.get("matvecs", 0) for s in stages),
        unconverged=sum(not s.get("converged", False) for s in stages),
        median_residual=float(np.median(relative)) if relative else None,
        peak_residual=max(relative, default=None),
        evolution_seconds=evolution,
        scoring_seconds=checking,
        issue=issue
        or (rows[-1].get("reason", rows[-1]["kind"]) if reached < horizon else None),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / (tag + ".json.gz"), "wt") as f:
        json.dump(
            dict(
                summary=summary,
                model=asdict(model),
                config=asdict(cfg),
                baseline=baseline,
                dense_limit=dense_limit,
                rows=rows,
            ),
            f,
            allow_nan=False,
            default=lambda value: value.item(),
        )
    np.savez_compressed(
        OUT / (tag + "_worst.npz"),
        t=t,
        **{f"core{i}": a for i, a in enumerate(x.tensors)},
    )
    print(json.dumps(summary, default=lambda value: value.item()), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--sites", type=int, default=4)
    p.add_argument("--horizon", type=float, default=1.0)
    p.add_argument("--cap", type=int, default=6)
    p.add_argument("--iterations", type=int, default=40)
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument("--atol", type=float, default=0.001)
    p.add_argument("--opening", type=float, default=0.01)
    p.add_argument("--seconds", type=float, default=65.0)
    p.add_argument("--dense-limit", type=int, default=10)
    p.add_argument("--window", type=int, default=3)
    p.add_argument("--no-lawson", dest="lawson", action="store_false")
    p.add_argument("--marginal-seed", action="store_true")
    p.add_argument("--cold", dest="warm", action="store_false")
    p.add_argument("--baseline", action="store_true")
    run(**vars(p.parse_args()))
