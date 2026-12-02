"""Single-process trajectory ablations of the common physical force and integrator."""

import argparse
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

from .real_action import RealAction
from ..general_offcritical.spin import Adapter as Spin
from ..general_offcritical.word_gram import fast_seed
from ..offcritical_siip.pump import projected_rhs
from ..offcritical_siip.spin_score import score as spin_score
from ..pump_scaling.representation import score as pump_score
from ..pump_scaling.kernels import sylvester_action
from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig
from ..unified_siip.spin import projected_source
from .action import InsertionAction
from .force import projected_force
from .pump_study import Control

OUT = Path(__file__).parent / "results"


class ForceControl:
    def __init__(self, model, source, seed, prepare):
        self.model, self.source, self.seed, self.prepare = model, source, seed, prepare

    def __getattr__(self, name):
        return getattr(self.model, name)

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        return projected_force(
            x, work, solver_cfg, self.source, prior, self.seed, prepare=self.prepare
        )


def run(model_name, variant, n, gamma, horizon):
    if model_name == "pump":
        # Use an immutable parent source and word fit for paired contraction trials.
        model = Control(n=n, gamma=gamma, opening_method="schmidt", state_tol=0.0)
        seed = lambda space, x, prior, b: fast_seed(x, space, gamma, 6)
        source = lambda x, space: projected_rhs(x, space, gamma)
        scorer = lambda x, t: pump_score(x, t, gamma, target=0.01)
        cfg = Config(
            cap=16,
            max_cap=16,
            adaptive_bond=False,
            opening=0.0001,
            atol=0.0002,
            seconds=400,
            positivity_tol=0.01,
            reuse_endpoint_force=True,
            solver=SolverConfig(iterations=4, rtol=0.0005),
        )
    else:
        model = Spin(n=n, gamma=gamma)
        source = lambda x, space: projected_source(x, space, gamma)
        seed = None
        scorer = lambda x, t: spin_score(x, t, gamma)
        cfg = Config(
            cap=6,
            max_cap=6,
            adaptive_bond=False,
            opening=0.01,
            step=0.01,
            max_dt=0.4,
            atol=0.001,
            seconds=250,
            positivity_tol=0.01,
            reuse_endpoint_force=True,
            solver=SolverConfig(iterations=40, rtol=1e-5),
        )
    prepare = {"insertions": InsertionAction, "real": RealAction}.get(
        variant, sylvester_action
    )
    model = ForceControl(model, source, seed, prepare)
    if variant == "fresh":
        cfg = replace(cfg, reuse_endpoint_force=False)
    if variant == "one-work":
        cfg = replace(cfg, work_factor=1)
    if variant == "no-probe":
        cfg = replace(cfg, positivity=False)
    marks = [
        t
        for t in (0.0001, 0.001, 0.01, 0.125, 0.5, 1, 2, 4, 8)
        if cfg.opening <= t <= horizon
    ]
    rows = []
    scoring = 0.0
    for t, x, r in evolve(model, horizon, cfg, marks):
        row = dict(r, t=t)
        if r["accepted"]:
            start = perf_counter()
            row["score"] = scorer(x, t)
            scoring += perf_counter() - start
        rows.append(row)
    accepted = [r for r in rows if r["accepted"]]
    stages = [s for r in rows for s in r["stages"] if not s.get("reused")]
    mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )
    result = dict(
        model=model_name,
        variant=variant,
        n=n,
        gamma=gamma,
        T=horizon,
        reached=accepted[-1]["t"],
        peak_upper=max(r["score"]["upper"] for r in accepted),
        peak_lower=max(r["score"]["lower"] for r in accepted),
        matvecs=sum(s["matvecs"] for s in stages),
        forces=len(stages),
        peak_rss_mib=mib,
        seconds=rows[-1]["seconds"],
        observer_seconds=scoring,
    )
    filename = f"control_{model_name}{n}_g{gamma:g}_{variant}_t{horizon:g}.json.gz"
    with gzip.open(OUT / filename, "wt") as f:
        json.dump(
            dict(summary=result, config=asdict(cfg), rows=rows),
            f,
            allow_nan=False,
            default=lambda a: a.item(),
        )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["pump", "spin"])
    p.add_argument(
        "variant",
        choices=["dense", "insertions", "real", "fresh", "no-probe", "one-work"],
    )
    p.add_argument("n", type=int)
    p.add_argument("gamma", type=float)
    p.add_argument("--T", type=float, default=8.0)
    a = p.parse_args()
    run(a.model, a.variant, a.n, a.gamma, a.T)
