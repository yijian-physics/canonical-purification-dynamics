"""Fresh-process SWSSB trajectory and independent finite-ring scoring."""

import argparse
import gzip
import json
import resource
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from ..adaptive_stabilized.scan_tdvp import parity_round
from ..root_only_certified.ring_observer import vector
from ..spcg_galerkin_scaling.ring_reference import references as original_reference
from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig
from . import ring_round
from .ring import Adapter
from .ring_reference import references as batched_reference

OUT = Path(__file__).with_name("results")


def rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**20 if sys.platform == "darwin" else 1024)


def run(args):
    def observer(times):
        if args.n >= 24:
            return batched_reference(args.n, args.alpha, times)
        return original_reference(args.n, args.alpha, "uniform", times)

    model = Adapter(
        args.n,
        args.alpha,
        cached=args.variant in ("compact", "legacy-round"),
        compress_generator=args.variant != "legacy",
    )
    if args.variant in ("compact", "no-blocks"):
        model.round = ring_round.rounded
        model.retract = ring_round.retract
    cfg = Config(
        cap=args.cap,
        max_cap=args.cap,
        opening=0,
        step=0.04,
        max_dt=0.4,
        atol=args.atol,
        adaptive_bond=False,
        work_factor=2,
        positivity_tol=0.01,
        reuse_endpoint_force=True,
        seconds=args.seconds,
        solver=SolverConfig(iterations=args.iterations, rtol=args.rtol),
    )
    records, states, times = [], [], []
    stops = [t for t in (0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0) if t <= args.time]
    initial_rss = rss_mib()
    tick = perf_counter()
    for t, x, rec in evolve(model, args.time, cfg, stops):
        records.append(dict(rec, t=t))
        if rec["accepted"]:
            states.append(x)
            times.append(t)
    evolution_seconds = perf_counter() - tick
    evolution_rss = rss_mib()
    tick = perf_counter()
    scores = []
    for t, state, p in zip(times, states, observer(times)):
        scores.append(
            {
                "t": t,
                "bond": state.bond,
                "signed": float(
                    np.linalg.norm(np.sqrt(np.maximum(0, p)) - vector(state))
                ),
            }
        )
    worst = np.argmax([s["signed"] for s in scores])
    peak = scores[worst]
    reference = np.sqrt(np.maximum(0, next(observer([peak["t"]]))))
    attainable = float(
        np.linalg.norm(reference - parity_round(reference, args.n, peak["bond"])[0])
    )
    # The middle cut is a rigorous lower bound on the error at this state bond.
    cut = np.linalg.svd(reference.reshape(2 ** (args.n // 2), -1), compute_uv=False)
    floor = float(np.linalg.norm(cut[peak["bond"] :]))
    stages = [s for r in records for s in r["stages"] if not s.get("reused")]
    summary = {
        "n": args.n,
        "alpha": args.alpha,
        "variant": args.variant,
        "cap": args.cap,
        "horizon": args.time,
        "reached": times[-1],
        "complete": times[-1] == args.time,
        "peak": peak["signed"],
        "end": scores[-1]["signed"],
        "worst_time": peak["t"],
        "attainable": attainable,
        "center_cut_floor": floor,
        "steps": len(times) - 1,
        "rejected": sum("proposed" in r and not r["accepted"] for r in records),
        "calls": len(stages),
        "actions": sum(s["matvecs"] for s in stages),
        "missed": sum(not s["converged"] for s in stages),
        "evolution_seconds": evolution_seconds,
        "observer_seconds": perf_counter() - tick,
        "initial_rss_mib": initial_rss,
        "evolution_peak_rss_mib": evolution_rss,
        "combined_peak_rss_mib": rss_mib(),
        "peak_root_bond": max(s["bond"] for s in scores),
    }
    for name in (
        "square_bond",
        "source_bond",
        "generator_bond",
        "force_bond",
        "dimension",
    ):
        summary["peak_" + name] = max(s[name] for s in stages)
    for name in ("force_seconds", "build_seconds", "solve_seconds", "seed_seconds"):
        summary[name] = sum(s[name] for s in stages)
    dest = OUT / (
        f"ring_n{args.n}_a{args.alpha:g}_t{args.time:g}_{args.variant}_c{args.cap}"
        f"_i{args.iterations}_r{args.rtol:g}_a{args.atol:g}.json.gz"
    )
    OUT.mkdir(exist_ok=True)
    with gzip.open(dest.with_suffix(".tmp"), "wt") as f:
        json.dump(
            {
                "config": asdict(cfg),
                "summary": summary,
                "records": records,
                "scores": scores,
            },
            f,
            allow_nan=False,
            default=lambda v: v.item(),
            separators=(",", ":"),
        )
    dest.with_suffix(".tmp").replace(dest)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--alpha", type=float, default=0.44)
    p.add_argument("--time", type=float, default=8.0)
    p.add_argument("--cap", type=int, default=20)
    p.add_argument("--atol", type=float, default=8e-4)
    p.add_argument("--iterations", type=int, default=96)
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument("--seconds", type=float, default=400.0)
    p.add_argument(
        "--variant",
        choices=["compact", "legacy", "no-blocks", "legacy-round"],
        default="legacy-round",
    )
    run(p.parse_args())
