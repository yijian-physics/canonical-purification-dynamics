"""Evolve physical pump root tensors without importing an independent reference."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from .adapter import Adapter
from .numerics import Correction
from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sites", type=int, default=8)
    p.add_argument("--gamma", type=float, default=0.0)
    p.add_argument("--time", type=float, default=8.0)
    p.add_argument("--cap", type=int, default=32)
    p.add_argument("--work", type=float, default=1.5)
    p.add_argument("--atol", type=float, default=1e-4)
    p.add_argument("--sign-tol", type=float, default=1e-3)
    p.add_argument("--seconds", type=float, default=300.0)
    p.add_argument("--max-dt", type=float, default=1.0)
    p.add_argument("--corrections", type=int, default=0)
    p.add_argument(
        "--predictor",
        choices=("legacy", "hybrid", "gaussian", "measured"),
        default="legacy",
    )
    p.add_argument("--state-tol", type=float, default=0.0)
    p.add_argument("--force-tol", type=float, default=0.0)
    p.add_argument("--dark-projection", action="store_true")
    p.add_argument("--save-root", type=Path)
    a = p.parse_args()
    try:
        model = Adapter(
            n=a.sites,
            gamma=a.gamma,
            support=a.dark_projection,
            predictor_kind=a.predictor,
            correction=Correction(iterations=a.corrections),
            state_tol=a.state_tol,
            force_tol=a.force_tol,
        )
        cfg = Config(
            atol=a.atol,
            cap=a.cap,
            max_cap=a.cap,
            adaptive_bond=False,
            work_factor=a.work,
            opening=1e-4,
            step=0.02,
            max_dt=a.max_dt,
            positivity_tol=a.sign_tol,
            seconds=a.seconds,
            reuse_endpoint_force=True,
            solver=SolverConfig(iterations=max(1, a.corrections), rtol=1e-4),
        )
    except ValueError as exc:
        p.error(str(exc))
    stops = [
        t
        for t in (
            0.0001,
            0.001,
            0.01,
            0.03125,
            0.125,
            0.5,
            1.0,
            2.0,
            4.0,
            8.0,
            16.0,
            24.0,
        )
        if t <= a.time
    ]
    t = 0.0
    x = model.initial()
    cost = 0.0
    accepted = rejected = 0
    reason = ""
    peak = 1
    try:
        for t, x, row in evolve(model, a.time, cfg, checkpoints=stops):
            cost = row["seconds"]
            peak = max(peak, model.bond(x))
            accepted += int(row["accepted"] and t > 0)
            rejected += int(not row["accepted"] and "proposed" in row)
            reason = row.get("reason", row["kind"])
    except (ValueError, ArithmeticError, MemoryError) as exc:
        reason = str(exc)
    complete = t == a.time
    print(
        json.dumps(
            dict(
                adapter=asdict(model),
                config=asdict(cfg),
                reached=t,
                horizon=a.time,
                complete=complete,
                accepted=accepted,
                rejected=rejected,
                peak_bond=peak,
                seconds=cost,
                reason="" if complete else reason,
                accuracy="Local numerical controls; global signed accuracy requires independent validation.",
            ),
            default=lambda z: z.item(),
        )
    )
    if a.save_root:
        np.savez_compressed(
            a.save_root,
            t=t,
            n=model.n,
            **{f"core{j}": v for j, v in enumerate(x.tensors)},
        )
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
