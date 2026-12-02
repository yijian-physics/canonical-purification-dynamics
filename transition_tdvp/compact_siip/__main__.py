"""Evolve a physical qubit root with projected S-II-P; print reference-free run statistics."""

from dataclasses import asdict
import argparse
import json
from pathlib import Path
import numpy as np
from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig
from .pump import Pump
from .ring import Adapter as Ring
from .spin import Adapter as Spin


def setup(
    name,
    n,
    rate,
    cap=None,
    max_cap=None,
    work_factor=2,
    atol=None,
    rtol=None,
    iterations=None,
    opening=None,
    seconds=1800,
    jump_radius=None,
    state_cut=None,
    open_at_work_bond=False,
):
    """The defaults reproduce the physical controls documented in the benchmark."""
    if name != "pump" and open_at_work_bond:
        raise ValueError("the optional work-bond Gram applies to the pump")
    if name != "pump" and jump_radius is not None:
        raise ValueError("jump radius applies to the fermion pump")
    if name == "ring" and state_cut is not None:
        raise ValueError("the parity ring uses a fixed root cap")
    if name == "ring":
        rate = 0.44 if rate is None else rate
        model = Ring(n, rate)
        defaults = (20, 8e-4, 1e-5, 96, 0.0, 0.04, 0.4)
    elif name == "spin":
        rate = 1.0 if rate is None else rate
        model = Spin(
            n=n, gamma=rate, root_cut=1.5e-4 if state_cut is None else state_cut
        )
        defaults = (8 if rate == 0 else 4, 0.001, 1e-5, 200, 0.01, 0.01, 8.0)
    elif name == "pump":
        rate = 1.0 if rate is None else rate
        radius = (
            (min(n, 12) if rate == 0 else 6) if jump_radius is None else jump_radius
        )
        cut = (1.5e-5 if rate == 0 else 1e-5) if state_cut is None else state_cut
        model = Pump(
            n=n,
            gamma=rate,
            radius=radius,
            state_tol=cut,
            open_at_work_bond=open_at_work_bond,
        )
        defaults = (
            24 if rate == 0 else 16,
            4e-4,
            5e-4,
            4,
            0.0001,
            0.02,
            0.5,
        )
    else:
        raise ValueError("unknown benchmark model")
    base_cap, tol, rel, iters, h, step, max_dt = defaults
    cap = base_cap if cap is None else cap
    max_cap = cap if max_cap is None else max_cap
    opening = h if opening is None else opening
    if (name == "ring" and opening != 0) or (
        name != "ring" and not 0 < opening <= max_dt
    ):
        raise ValueError(
            "the ring needs zero opening; the vacuum models need a positive opening within one step"
        )
    cfg = Config(
        cap=cap,
        max_cap=max_cap,
        adaptive_bond=max_cap > cap,
        work_factor=work_factor,
        atol=tol if atol is None else atol,
        step=step,
        max_dt=max_dt,
        opening=opening,
        seconds=seconds,
        positivity_tol=0.01,
        reuse_endpoint_force=True,
        solver=SolverConfig(
            rtol=rel if rtol is None else rtol,
            iterations=iters if iterations is None else iterations,
        ),
    )
    return model, cfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("pump", "ring", "spin"))
    p.add_argument("--sites", type=int, required=True)
    p.add_argument(
        "--rate", type=float, help="SWSSB branching rate or extra onsite gain/dephasing"
    )
    p.add_argument("--time", type=float, default=8.0)
    p.add_argument("--cap", type=int)
    p.add_argument(
        "--max-cap", type=int, help="Optional ceiling for adaptive state-bond growth"
    )
    p.add_argument("--work-factor", type=float, default=2.0)
    p.add_argument("--atol", type=float)
    p.add_argument("--rtol", type=float)
    p.add_argument("--iterations", type=int)
    p.add_argument("--opening", type=float)
    p.add_argument("--seconds", type=float, default=1800.0)
    p.add_argument(
        "--jump-radius",
        type=int,
        help="Buffer around each pump jump for its initial force fit",
    )
    p.add_argument(
        "--state-cut",
        type=float,
        help="Relative per-retraction tolerance for S120 and the pump",
    )
    p.add_argument(
        "--open-at-work-bond",
        action="store_true",
        help="Use the force bond budget for the positive pump opening",
    )
    p.add_argument("--save-root", type=Path)
    a = p.parse_args(argv)
    model, cfg = setup(
        a.model,
        a.sites,
        a.rate,
        a.cap,
        a.max_cap,
        a.work_factor,
        a.atol,
        a.rtol,
        a.iterations,
        a.opening,
        a.seconds,
        a.jump_radius,
        a.state_cut,
        a.open_at_work_bond,
    )
    marks = ([0.0001, 0.001] if a.model == "pump" else []) + [
        0.01,
        0.125,
        0.5,
        1.0,
        2.0,
        4.0,
        8.0,
    ]
    marks = [t for t in marks if cfg.opening <= t <= a.time]
    steps = matvecs = forces = unconverged = 0
    actual_opening = 0.0
    peak_bond = 0
    for t, x, row in evolve(model, a.time, cfg, marks):
        if row["accepted"]:
            peak_bond = max(peak_bond, model.bond(x))
            steps += int(t > 0)
            if row["kind"] == "opening":
                actual_opening = t
        for stage in row["stages"]:
            if not stage.get("reused"):
                matvecs += stage["matvecs"]
                forces += 1
                unconverged += int(not stage["converged"])
    rate = model.alpha if a.model == "ring" else model.gamma
    controls = asdict(cfg)
    physical_controls = {
        name: getattr(model, name)
        for name in (
            "radius",
            "state_tol",
            "window",
            "root_cut",
            "positive_opening",
            "open_at_work_bond",
        )
        if hasattr(model, name)
    }
    if a.save_root:
        tensors = x.a if a.model == "ring" else x.tensors
        extras = (
            {f"charge{i}": q for i, q in enumerate(x.q)} if a.model == "ring" else {}
        )
        np.savez_compressed(
            a.save_root,
            t=t,
            n=a.sites,
            model=a.model,
            rate=rate,
            controls=json.dumps(controls),
            physical_controls=json.dumps(physical_controls),
            **extras,
            **{f"core{i}": c for i, c in enumerate(tensors)},
        )
    print(
        json.dumps(
            dict(
                model=a.model,
                sites=a.sites,
                rate=rate,
                controls=controls,
                physical_controls=physical_controls,
                reached=t,
                horizon=a.time,
                complete=t == a.time,
                opening=actual_opening,
                steps=steps,
                cap=cfg.cap,
                peak_stored_bond=peak_bond,
                terminal_bond=model.bond(x),
                forces=forces,
                unconverged=unconverged,
                matvecs=matvecs,
                seconds=row["seconds"],
                stop=None if t == a.time else row.get("reason", row["kind"]),
            )
        )
    )
    return int(t != a.time)


if __name__ == "__main__":
    raise SystemExit(main())
