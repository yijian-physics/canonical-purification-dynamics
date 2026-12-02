"""Full-rank initial-state control for the same onsite-gain fermion pump."""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn
from ..coherent_long_time.pump import PumpRoot, rates
from ..coherent_long_time.pump_schmidt import schmidt_mpo
from ..unified_siip.adaptive import Config, evolve
from .solver import SolverConfig
from .mpo import MPOModel
from .pump import pump_generator


def run(n, T, cap, iterations, seconds):
    x = tn.MPS(n, max_bond=1)
    x.tensors = [(np.eye(2).ravel() / np.sqrt(2.0)).reshape(1, 4, 1) for _ in range(n)]
    x.center = n - 1
    model = MPOModel(x, pump_generator(n, 1.0))
    cfg = Config(
        opening=0,
        cap=cap,
        max_cap=cap,
        adaptive_bond=False,
        step=0.02,
        max_dt=0.4,
        atol=0.0005,
        reuse_endpoint_force=True,
        work_factor=2,
        positivity_tol=0.01,
        solver=SolverConfig(iterations=iterations, rtol=1e-5),
        seconds=seconds,
    )
    rows = []
    observer = 0.0
    for t, y, r in evolve(
        model, T, cfg, [s for s in (0.125, 0.5, 1.0, 2.0, 4.0) if s <= T]
    ):
        row = dict(r, t=t)
        if r["accepted"]:
            tick = perf_counter()
            hole = 0.5 * np.exp(-t * (rates(n) + 1))
            exact, info = schmidt_mpo(PumpRoot(np.sqrt(hole), np.sqrt(1 - hole)), 32)
            distance = tn.distance(y, exact)
            radius = info["signed_export_upper"]
            row["score"] = dict(
                lower=max(0.0, distance - radius),
                upper=distance + radius,
                radius=radius,
            )
            observer += perf_counter() - tick
        rows.append(row)
    accepted = [r for r in rows if r["accepted"]]
    stages = [s for r in rows for s in r["stages"] if not s.get("reused")]
    summary = dict(
        n=n,
        T=T,
        gamma=1.0,
        initial="maximally mixed",
        reached=accepted[-1]["t"],
        peak_upper=max(r["score"]["upper"] for r in accepted),
        peak_lower=max(r["score"]["lower"] for r in accepted),
        terminal_upper=accepted[-1]["score"]["upper"],
        matvecs=sum(s["matvecs"] for s in stages),
        forces=len(stages),
        unconverged=sum(not s["converged"] for s in stages),
        evolution_seconds=rows[-1]["seconds"],
        observer_seconds=observer,
    )
    out = (
        Path(__file__).parent
        / "results"
        / f"mixed_pump_n{n}_c{cap}_i{iterations}_t{T:g}.json.gz"
    )
    with gzip.open(out, "wt") as f:
        json.dump(
            dict(summary=summary, config=asdict(cfg), rows=rows),
            f,
            default=lambda v: v.item(),
            allow_nan=False,
        )
    print(json.dumps(summary, default=lambda z: z.item()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, nargs="+", default=[8, 16])
    p.add_argument("--T", type=float, default=4.0)
    p.add_argument("--cap", type=int, default=12)
    p.add_argument("--iterations", type=int, default=32)
    p.add_argument("--seconds", type=float, default=130.0)
    a = p.parse_args()
    for n in a.n:
        run(n, a.T, a.cap, a.iterations, a.seconds)
