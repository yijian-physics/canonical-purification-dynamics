"""Independently score every accepted physical pump root, including its opening."""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from time import perf_counter

from ..pump_scaling.representation import score
from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig
from .pump import Pump


def run(tag, model, cfg, horizon, target):
    begin = perf_counter()
    rows = []
    scoring = 0.0
    for time, x, row in evolve(
        model,
        horizon,
        cfg,
        checkpoints=[
            a
            for a in (0.0001, 0.001, 0.01, 0.125, 0.5, 1, 2, 4)
            if cfg.opening <= a <= horizon
        ],
    ):
        row = dict(row, t=time)
        if row["accepted"]:
            tick = perf_counter()
            row["score"] = score(x, time, model.gamma, target=target)
            scoring += perf_counter() - tick
        rows.append(row)
    accepted = [r for r in rows if r["accepted"]]
    stages = [s for r in rows for s in r["stages"] if not s.get("reused")]
    summary = dict(
        tag=tag,
        sites=model.n,
        target=target,
        T=horizon,
        reached=accepted[-1]["t"],
        upper=max(r["score"]["upper"] for r in accepted),
        peak_lower=max(r["score"]["lower"] for r in accepted),
        terminal_upper=accepted[-1]["score"]["upper"],
        seconds=rows[-1]["seconds"],
        score_seconds=scoring,
        wall=perf_counter() - begin,
        steps=len(accepted) - 1,
        matvecs=sum(s["matvecs"] for s in stages),
        converged=sum(s["converged"] for s in stages),
        forces=len(stages),
        peak_bond=max(r["bond"] for r in accepted),
        issue=rows[-1].get("reason", rows[-1]["kind"])
        if accepted[-1]["t"] < horizon
        else None,
    )
    destination = Path(__file__).parent / "results" / ("pump_" + tag + ".json.gz")
    with gzip.open(destination, "wt") as stream:
        json.dump(
            dict(summary=summary, config=asdict(cfg), adapter=asdict(model), rows=rows),
            stream,
            default=lambda z: z.item(),
            allow_nan=False,
        )
    print(json.dumps(summary, default=lambda z: z.item()), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--cap", type=int, default=8)
    p.add_argument("--T", type=float, default=1)
    p.add_argument("--target", type=float, default=0.01)
    p.add_argument("--iterations", type=int, default=12)
    p.add_argument("--rtol", type=float, default=1e-4)
    p.add_argument("--atol", type=float, default=0.0005)
    p.add_argument("--opening", type=float, default=0.0001)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--window", action="store_true")
    p.add_argument("--rotation", action="store_true")
    p.add_argument("--blend", action="store_true")
    p.add_argument("--jump-radius", type=int, default=-1)
    p.add_argument("--modular-radius", type=int, default=-1)
    p.add_argument("--solver", choices=("gmres", "minres", "seed"), default="minres")
    p.add_argument("--signed-radius", type=int, default=-1)
    p.add_argument("--full-window", action="store_true")
    p.add_argument("--words", action="store_true")
    p.add_argument("--audit-stored-force", action="store_true")
    p.add_argument("--fast-words", action="store_true")
    a = p.parse_args()
    cfg = Config(
        atol=a.atol,
        cap=a.cap,
        max_cap=a.cap,
        adaptive_bond=False,
        work_factor=2,
        opening=a.opening,
        seconds=a.seconds,
        positivity_tol=a.target,
        reuse_endpoint_force=True,
        solver=SolverConfig(iterations=a.iterations, rtol=a.rtol),
    )
    run(
        a.tag,
        Pump(
            n=a.n,
            method=a.solver,
            window=a.window,
            rotation=a.rotation,
            blend=a.blend,
            jump_radius=a.jump_radius,
            modular_radius=a.modular_radius,
            signed_radius=a.signed_radius,
            full_window=a.full_window,
            fast_words=a.fast_words,
            words=a.words,
            audit_stored_force=a.audit_stored_force,
        ),
        cfg,
        a.T,
        a.target,
    )
