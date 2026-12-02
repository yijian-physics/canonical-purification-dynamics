"""Reference-free off-critical S-II-P trajectory for one of the three benchmarks."""

import argparse
import json
from pathlib import Path
import numpy as np
from ..unified_siip.adaptive import Config, evolve
from .solver import SolverConfig
from .ring import Adapter as Ring
from .spin import Adapter as Spin
from .pump import Pump


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["ring", "pump", "spin"])
    p.add_argument("--sites", type=int, required=True)
    p.add_argument(
        "--spin-marginal",
        action="store_true",
        help="Start each S120 force solve from one- and two-site marginals.",
    )
    p.add_argument("--rate", type=float, help="SWSSB alpha or independent onsite gamma")
    p.add_argument("--time", type=float, default=4.0)
    p.add_argument("--cap", type=int)
    p.add_argument(
        "--max-cap", type=int, help="Allow adaptive bond growth above the starting cap."
    )
    p.add_argument("--iterations", type=int)
    p.add_argument("--rtol", type=float)
    p.add_argument("--atol", type=float)
    p.add_argument("--opening", type=float)
    p.add_argument("--seconds", type=float, default=300.0)
    p.add_argument("--save-root", type=Path)
    p.add_argument(
        "--jump-radius",
        type=int,
        help="Pump jump-fit buffer. Use -1 for a previous-force start.",
    )
    a = p.parse_args()
    if a.spin_marginal and a.model != "spin":
        p.error("--spin-marginal applies to S120")
    if a.jump_radius is not None and (a.model != "pump" or a.jump_radius < -1):
        p.error("--jump-radius applies to the pump and must be at least -1")
    if a.model == "ring":
        model = Ring(a.sites, 0.3 if a.rate is None else a.rate)
        cap, iterations, atol, rtol, opening, step, max_dt = (
            20,
            96,
            8e-4,
            1e-5,
            0.0,
            0.04,
            0.4,
        )
    elif a.model == "spin":
        model = Spin(
            n=a.sites,
            gamma=1.0 if a.rate is None else a.rate,
            marginal_seed=a.spin_marginal,
        )
        cap, iterations, atol, rtol, opening, step, max_dt = (
            6,
            40 if a.spin_marginal else 128,
            0.001,
            1e-5,
            0.01,
            0.01,
            0.4,
        )
    else:
        radius = 6 if a.jump_radius is None else a.jump_radius
        model = Pump(
            n=a.sites,
            gamma=1.0 if a.rate is None else a.rate,
            signed_radius=radius,
            words=radius >= 0,
            fast_words=radius >= 0,
        )
        cap, iterations, atol, rtol, opening, step, max_dt = (
            (16, 4, 2e-4, 5e-4, 1e-4, 0.02, 0.5)
            if radius >= 0
            else (16, 96, 2e-4, 1e-5, 0.05, 0.02, 0.5)
        )
    cap = cap if a.cap is None else a.cap
    max_cap = cap if a.max_cap is None else a.max_cap
    if cap < 1 or max_cap < cap:
        p.error("require 1 <= starting cap <= maximum cap")
    opening = opening if a.opening is None else a.opening
    if min(opening, a.time) > max_dt:
        p.error(f"the physical opening must fit the maximum step of {max_dt}")
    if (a.model == "ring") != (opening == 0.0):
        p.error(
            "the odd ring has fixed support and the two vacuum models require a finite positive opening"
        )
    cfg = Config(
        cap=cap,
        max_cap=max_cap,
        atol=atol if a.atol is None else a.atol,
        opening=opening,
        step=step,
        max_dt=max_dt,
        adaptive_bond=max_cap > cap,
        work_factor=2,
        reuse_endpoint_force=True,
        seconds=a.seconds,
        positivity_tol=0.01,
        solver=SolverConfig(
            rtol=rtol if a.rtol is None else a.rtol,
            iterations=iterations if a.iterations is None else a.iterations,
        ),
    )
    marks = [
        t
        for t in ([0.0001, 0.001] if a.model == "pump" else [])
        + [0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0]
        if opening <= t <= a.time
    ]
    accepted = forces = misses = 0
    opening_time = 0.0
    for t, x, row in evolve(model, a.time, cfg, marks):
        accepted += int(row["accepted"] and t > 0)
        if row["accepted"] and row["kind"] == "opening":
            opening_time = t
        for stage in row["stages"]:
            if not stage.get("reused"):
                forces += 1
                misses += int(not stage["converged"])
    print(
        json.dumps(
            dict(
                model=a.model,
                sites=a.sites,
                reached=t,
                horizon=a.time,
                opening_time=opening_time,
                completed=t == a.time,
                steps=accepted,
                force_calls=forces,
                above_solver_tolerance=misses,
                bond=model.bond(x),
                seconds=row["seconds"],
                reason=row.get("reason", row["kind"]) if t != a.time else None,
            ),
            default=lambda z: z.item(),
        )
    )
    if a.save_root:
        tensors = x.a if a.model == "ring" else x.tensors
        extras = (
            {f"charge{i}": v for i, v in enumerate(x.q)} if a.model == "ring" else {}
        )
        np.savez_compressed(
            a.save_root,
            t=t,
            n=a.sites,
            **extras,
            **{f"core{i}": v for i, v in enumerate(tensors)},
        )
    return int(t != a.time)


if __name__ == "__main__":
    raise SystemExit(main())
