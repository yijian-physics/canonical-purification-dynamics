"""Matched signed-root runs and targeted alternatives for the compact pump."""

import argparse
from dataclasses import asdict, dataclass
import gzip
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig
from ..unified_siip.pump import Adapter as Parent
from ..general_offcritical.word_gram import fast_seed
from ..pump_scaling.representation import score
from factor_tdvp.tangent_solver import tn
from .pump import Pump, opening_rates
from ..coherent_long_time.pump import PumpRoot
from ..coherent_long_time.pump_schmidt import schmidt_mpo
from ..pump_scaling.kernels import round_root
import numpy as np
from .pump_seed import jump_seed

OUT = Path(__file__).parent / "results"


def signed_opening(n, gamma, h, cap, state_tol=0.0):
    exponent = h * opening_rates(n, gamma)
    pairs = PumpRoot(np.exp(-exponent / 2), np.sqrt(-np.expm1(-exponent)))
    raw, info = schmidt_mpo(pairs, cap)
    x, _ = round_root(raw, cap, state_tol)
    displacement = tn.distance(raw, x)
    bound = info["signed_export_upper"] + displacement
    return x, dict(
        method="physical gain-channel Schmidt",
        compression=bound,
        signed_opening_bound=bound,
        reference_free_rates=True,
        stored_bond=x.bond_dimension(),
    )


@dataclass(frozen=True)
class Control(Pump):
    source_method: str = "separate"
    opening_method: str = "factor"
    seed_method: str = "band"

    def source(self, x, space):
        if self.source_method == "fused":
            from ..offcritical_siip.pump import projected_rhs

            return projected_rhs(x, space, self.gamma)
        return super().source(x, space)

    def open(self, h, cap, work):
        if self.opening_method == "schmidt":
            return signed_opening(self.n, self.gamma, h, cap, self.state_tol)
        if self.opening_method == "givens":
            return Parent(n=self.n, gamma=self.gamma, support=False).open(h, cap, work)
        return super().open(h, cap, work)

    def seed(self, space, x, prior, b):
        if self.seed_method == "archived":
            return fast_seed(x, space, self.gamma, self.radius)
        if self.seed_method == "no-dark":
            return jump_seed(x, space, self.gamma, self.radius, False)
        if self.seed_method == "previous":
            return space.encode(prior) if prior is not None else None
        return super().seed(space, x, prior, b)


def run(tag, model, cfg, T, target):
    rows = []
    scoring = 0.0
    for t, x, r in evolve(
        model,
        T,
        cfg,
        checkpoints=[
            a
            for a in (0.0001, 0.001, 0.01, 0.125, 0.5, 1, 2, 4, 8)
            if cfg.opening <= a <= T
        ],
    ):
        row = dict(r, t=t)
        if r["accepted"]:
            start = perf_counter()
            row["score"] = score(x, t, model.gamma, target=target)
            scoring += perf_counter() - start
        rows.append(row)
    accepted = [r for r in rows if r["accepted"]]
    stages = [s for r in rows for s in r.get("stages", []) if not s.get("reused")]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    worst = max(accepted, key=lambda r: r["score"]["upper"])
    budgeted = all(row["score"]["resolved"] for row in accepted)
    summary = dict(
        tag=tag,
        n=model.n,
        gamma=model.gamma,
        T=T,
        reached=accepted[-1]["t"],
        target=target,
        complete=accepted[-1]["t"] == T,
        passed=accepted[-1]["t"] == T
        and budgeted
        and worst["score"]["upper"] <= target,
        peak_upper=worst["score"]["upper"],
        peak_lower=max(r["score"]["lower"] for r in accepted),
        worst_t=worst["t"],
        terminal_upper=accepted[-1]["score"]["upper"],
        seconds=rows[-1]["seconds"],
        scoring_seconds=scoring,
        process_peak_mib=rss / (2**20 if sys.platform == "darwin" else 1024),
        peak_root_bond=max(r["bond"] for r in accepted),
        peak_force_bond=max((s["force_bond"] for s in stages), default=0),
        peak_tangent_dimension=max((s["dimension"] for s in stages), default=0),
        steps=len(accepted) - 1,
        fresh_forces=len(stages),
        converged=sum(s["converged"] for s in stages),
        matvecs=sum(s["matvecs"] for s in stages),
        solver_seconds=sum(s.get("solve_seconds", 0.0) for s in stages),
        seed_seconds=sum(s.get("seed_seconds", 0.0) for s in stages),
        build_seconds=sum(s.get("build_seconds", 0.0) for s in stages),
        round_seconds=(
            sum(s["round_seconds"] for s in stages)
            if all("round_seconds" in s for s in stages)
            else None
        ),
    )
    dest = OUT / ("pump_" + tag + ".json.gz")
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(
            dict(summary=summary, adapter=asdict(model), config=asdict(cfg), rows=rows),
            f,
            default=lambda z: z.item(),
            allow_nan=False,
        )
    tmp.replace(dest)
    print(json.dumps(summary, default=lambda z: z.item()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    for key, val in dict(n=8, cap=16, radius=6, iterations=4).items():
        p.add_argument("--" + key, type=int, default=val)
    for key, val in dict(
        gamma=1.0,
        T=8.0,
        state_tol=1e-5,
        opening=0.0001,
        atol=0.0002,
        rtol=0.0005,
        target=0.01,
        seconds=180.0,
    ).items():
        p.add_argument("--" + key, type=float, default=val)
    p.add_argument(
        "--seed", choices=("band", "archived", "no-dark", "previous"), default="band"
    )
    p.add_argument("--source", choices=("fused", "separate"), default="separate")
    p.add_argument(
        "--bridge", choices=("schmidt", "givens", "factor"), default="factor"
    )
    a = p.parse_args()
    model = Control(
        n=a.n,
        gamma=a.gamma,
        radius=a.radius,
        state_tol=a.state_tol,
        opening_method=a.bridge,
        seed_method=a.seed,
        source_method=a.source,
    )
    cfg = Config(
        atol=a.atol,
        cap=a.cap,
        max_cap=a.cap,
        seconds=a.seconds,
        opening=a.opening,
        adaptive_bond=False,
        reuse_endpoint_force=True,
        work_factor=2.0,
        positivity_tol=a.target,
        solver=SolverConfig(iterations=a.iterations, rtol=a.rtol),
    )
    run(a.tag, model, cfg, a.T, a.target)
