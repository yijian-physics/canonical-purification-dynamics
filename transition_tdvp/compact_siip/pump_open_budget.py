"""Test using the existing work cap during the positive pump opening only."""

import argparse
from .pump_study import Control, run
from ..unified_siip.adaptive import Config
from ..unified_siip.solver import SolverConfig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gamma", type=float)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--cap", type=int)
    p.add_argument("--radius", type=int)
    p.add_argument("--state-cut", type=float)
    p.add_argument("--atol", type=float)
    p.add_argument("--rtol", type=float, default=0.0005)
    p.add_argument("--seconds", type=float, default=350.0)
    p.add_argument("--tag")
    a = p.parse_args()
    critical = a.gamma == 0
    radius = (8 if critical else 6) if a.radius is None else a.radius
    cut = (4e-6 if critical else 1e-5) if a.state_cut is None else a.state_cut
    model = Control(
        n=a.n, gamma=a.gamma, radius=radius, state_tol=cut, open_at_work_bond=True
    )
    cap = (24 if critical else 16) if a.cap is None else a.cap
    atol = (0.0002 if critical else 0.0004) if a.atol is None else a.atol
    cfg = Config(
        cap=cap,
        max_cap=cap,
        adaptive_bond=False,
        opening=0.0001,
        step=0.02,
        atol=atol,
        positivity_tol=0.01,
        seconds=a.seconds,
        reuse_endpoint_force=True,
        solver=SolverConfig(iterations=4, rtol=a.rtol),
    )
    run(a.tag or f"open_work{a.n}_g{a.gamma:g}", model, cfg, 8.0, 0.01)
