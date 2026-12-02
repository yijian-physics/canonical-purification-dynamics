"""Score all accepted S120 roots against independent finite-channel roots."""

import argparse
import gzip
import json
from dataclasses import asdict, dataclass
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import matrix

from ..general_offcritical.pump_window import local_seed
from ..general_offcritical.spin import Adapter as Previous
from ..general_offcritical.spin import generator_cores
from ..offcritical_siip.spin import local_channel
from ..offcritical_siip.spin_score import compressed_cost, dense_blocks
from ..pump_scaling.kernels import sylvester_action
from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig
from ..unified_siip.spin import projected_source
from .force import projected_force
from .spin import Adapter
from .spin_open import conditional_gram, positive_shift

OUT = Path(__file__).parent / "results" / "spin"


@dataclass
class Comparison(Adapter):
    opening_mode: str = "conditional"
    opening_bond: int = 0
    marginal_seed: bool = False

    def open(self, t, cap, work):
        if self.opening_mode in ("conditional", "production"):
            return self.window_open(t, cap, cap, self.positive_opening)
        if self.opening_mode == "baseline":
            return Previous(self.n, self.gamma, window=self.window).open(t, cap, work)
        if self.opening_mode == "gram":
            storage = self.opening_bond or cap
            return conditional_gram(
                self.n,
                lambda w: local_channel(w, t, self.gamma),
                self.window,
                isqrt(storage),
                storage,
                strict=True,
            )
        if self.opening_mode == "shift":
            x, info = self.window_open(t, cap, cap, False)
            x, lift = positive_shift(x, info["compression"])
            info.update(
                shift=info["compression"],
                lift=lift,
                compression=info["compression"] + lift,
                negative_upper=0.0,
                strict=True,
                bond=x.bond_dimension(),
            )
            return x, info
        raise ValueError("unknown comparison opening")

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        if self.opening_mode == "production":
            return super().force(x, t, cap, work, solver_cfg, prior)
        source = lambda root, space: projected_source(root, space, self.gamma)
        if not self.marginal_seed:
            return projected_force(
                x, work, solver_cfg, source, prior=prior, prepare=sylvester_action
            )

        def seed(space, root, previous, b):
            return local_seed(root, space, generator_cores(self.n, self.gamma))

        return projected_force(
            x,
            work,
            solver_cfg,
            source,
            prior=prior,
            seed=seed,
            prepare=sylvester_action,
        )


def run(
    tag,
    n=8,
    gamma=1.0,
    T=8.0,
    cap=6,
    opening=0.01,
    mode="conditional",
    window=5,
    seed=False,
    atol=0.001,
    iterations=160,
    seconds=180.0,
    positivity=True,
    max_dt=0.4,
    work_factor=2.0,
    step=0.01,
    opening_bond=0,
    root_cut=0.0,
):
    if n > 12:
        raise ValueError("independent dense reference is intended for N <= 12")
    model = Comparison(
        n,
        gamma,
        window=window,
        opening_mode=mode,
        positive_opening=mode == "production",
        marginal_seed=seed,
        opening_bond=opening_bond,
        root_cut=root_cut,
    )
    cfg = Config(
        atol=atol,
        cap=cap,
        max_cap=cap,
        work_factor=work_factor,
        step=step,
        opening=opening,
        max_dt=max_dt,
        positivity=positivity,
        positivity_tol=0.01,
        adaptive_bond=False,
        reuse_endpoint_force=True,
        seconds=seconds,
        solver=SolverConfig(iterations=iterations, rtol=1e-5),
    )
    stops = sorted(
        t for t in {opening, 0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0} if opening <= t <= T
    )
    history = []
    evolve_seconds = check_seconds = 0.0
    worst = -1.0
    root_bytes = 0
    issue = None
    it = iter(evolve(model, T, cfg, checkpoints=stops))
    while True:
        tick = perf_counter()
        try:
            t, x, r = next(it)
        except StopIteration:
            break
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            issue = str(exc)
            evolve_seconds += perf_counter() - tick
            break
        evolve_seconds += perf_counter() - tick
        row = dict(
            r,
            t=t,
            stored_bonds=[int(a.shape[2]) for a in x.tensors[:-1]],
            root_bytes=sum(core.nbytes for core in x.tensors),
        )
        root_bytes = max(root_bytes, sum(core.nbytes for core in x.tensors))
        if r["accepted"]:
            tick = perf_counter()
            ref = dense_blocks(n, t, gamma) if t else matrix(x)
            err = float(np.linalg.norm(matrix(x) - ref))
            row["signed_error"] = err
            if err > worst:
                worst, worst_t, worst_ref, worst_bond = err, t, ref, x.bond_dimension()
            check_seconds += perf_counter() - tick
        history.append(row)
    accepted = [r for r in history if r["accepted"]]
    stages = [s for r in history for s in r.get("stages", ()) if not s.get("reused")]
    tick = perf_counter()
    ranks = compressed_cost(worst_ref, n, worst_bond) if n <= 10 else {}
    check_seconds += perf_counter() - tick
    summary = dict(
        case=tag,
        n=n,
        gamma=gamma,
        T=T,
        reached=accepted[-1]["t"],
        peak_error=worst,
        worst_time=worst_t,
        opening_error=accepted[1]["signed_error"] if len(accepted) > 1 else None,
        final_error=accepted[-1]["signed_error"],
        target=0.01,
        passed=bool(accepted[-1]["t"] == T and worst <= 0.01),
        issue=issue
        or (
            history[-1].get("reason", history[-1]["kind"])
            if accepted[-1]["t"] < T
            else None
        ),
        root_bytes=root_bytes,
        bond=max(r.get("bond", 1) for r in accepted),
        force_bond=max((s["force_bond"] for s in stages), default=0),
        steps=len(accepted) - 1,
        rejects=sum(not r["accepted"] and "proposed" in r for r in history),
        force_calls=len(stages),
        matvecs=sum(s["matvecs"] for s in stages),
        unconverged=sum(not s["converged"] for s in stages),
        evolution_seconds=evolve_seconds,
        scoring_seconds=check_seconds,
        **ranks,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / (tag + ".json.gz"), "wt") as out:
        json.dump(
            {
                "summary": summary,
                "model": asdict(model),
                "config": asdict(cfg),
                "rows": history,
            },
            out,
            default=lambda value: value.item(),
            allow_nan=False,
        )
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    for key, default in (
        ("n", 8),
        ("cap", 4),
        ("window", 6),
        ("opening-bond", 0),
        ("iterations", 200),
    ):
        p.add_argument("--" + key, type=int, default=default)
    for key, default in (
        ("gamma", 1.0),
        ("T", 8.0),
        ("opening", 0.01),
        ("atol", 0.001),
        ("seconds", 180.0),
        ("root-cut", 0.00015),
        ("max-dt", 8.0),
        ("work-factor", 2.0),
        ("step", 0.01),
    ):
        p.add_argument("--" + key, type=float, default=default)
    p.add_argument(
        "--mode",
        choices=("conditional", "baseline", "gram", "shift", "production"),
        default="production",
    )
    p.add_argument("--seed", action="store_true")
    p.add_argument("--no-positivity", dest="positivity", action="store_false")
    run(**vars(p.parse_args()))
