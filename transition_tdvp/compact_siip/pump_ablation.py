"""Compare jump-guess-only, transported-force and corrected updates at matched settings."""

import argparse
import numpy as np
from ..pump_scaling.kernels import make_space, round_tangent
from ..unified_siip.adaptive import Config
from ..unified_siip.solver import SolverConfig
from .pump_study import Control, run
from .real_action import RealAction


class SeedOnly(Control):
    def force(self, x, t, cap, work, solver_cfg, prior=None):
        space = make_space(x)
        source = self.source(x, space)
        seed = self.seed(space, x, prior, source)
        image = RealAction(space, x)(seed)
        residual = np.linalg.norm(image - source) / max(
            np.linalg.norm(source), np.finfo(float).tiny
        )
        normal = space.encode(x)
        force, cut = round_tangent(
            space, seed - (seed @ normal) * normal, work, return_info=True
        )
        return force, dict(
            cut,
            dimension=space.dimension,
            force_bond=force.bond_dimension(),
            iterations=0,
            matvecs=1,
            solver="jump guess only",
            relative_residual=residual,
            converged=bool(residual <= solver_cfg.rtol),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("guess", choices=("seed-only", "previous", "minres"))
    p.add_argument("n", type=int)
    p.add_argument("gamma", type=float)
    args = p.parse_args()
    critical = args.gamma == 0.0
    model_type = SeedOnly if args.guess == "seed-only" else Control
    model = model_type(
        n=args.n,
        gamma=args.gamma,
        radius=min(8, args.n) if critical else 6,
        state_tol=4e-6 if critical else 1e-5,
        opening_method="factor",
        seed_method="previous" if args.guess == "previous" else "band",
    )
    cap = 24 if critical else 16
    cfg = Config(
        cap=cap,
        max_cap=cap,
        adaptive_bond=False,
        opening=0.0001,
        atol=0.0002 if critical else 0.0004,
        seconds=230,
        positivity_tol=0.01,
        reuse_endpoint_force=True,
        solver=SolverConfig(iterations=4, rtol=0.0005),
    )
    run(f"ablate_{args.guess}_n{args.n}_g{args.gamma:g}", model, cfg, 8.0, 0.01)
