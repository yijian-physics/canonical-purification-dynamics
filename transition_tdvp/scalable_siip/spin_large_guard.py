"""Partial-shell online S120 gates at fixed work budgets from the true vacuum."""

from dataclasses import asdict, replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import argparse
import gzip
import json
import numpy as np
from .spin import Config
from .control import Control, evolve

OUT = Path(__file__).with_name("results") / "spin"


def run(args):
    n, target, rel, fixed_time, lean, ablation = args
    horizon = 2**-16 if fixed_time else 2**-12 / n
    if lean:
        horizon = 2**-13 / n
    cfg = Config(
        n=n,
        cap=5,
        work=10,
        window=3,
        factor_cap=6,
        solver="arnoldi",
        metric="product",
        iterations=6,
        excitation_until=0.01,
        trust=0.02,
        full_audit=not lean,
        rk=1 if lean else 2,
        balance=not lean,
        target=horizon,
        opening=horizon / 4,
        relative=rel,
    )
    switches = {
        "balance": dict(balance=True),
        "full": dict(full_audit=True),
        "rk2": dict(rk=2),
        "no_prior": dict(excitation_until=0.0, trust=0.0),
        "no_single": dict(single=False),
    }
    if ablation:
        cfg = replace(cfg, **switches[ablation])
    policy = Control(
        target=target,
        blocks=(128,),
        retries=2,
        anchor=True,
        seed_first=True,
        seconds=130,
    )
    rows = []
    roots = {}
    begin = perf_counter()
    for t, x, r in evolve("spin", cfg, horizon, policy):
        rows.append(dict(t=t, **r))
        if r["accepted"]:
            roots[t] = x
        if r.get("stopped"):
            break
    tag = f"partial_guard_{n}_{target}_{rel}" + ("_fixed" if fixed_time else "")
    if lean:
        tag += "_lean"
    if ablation:
        tag += "_" + ablation
    arrays = {"times": list(roots)}
    for k, x in enumerate(roots.values()):
        for i, core in enumerate(x.tensors):
            arrays[f"r{k}_{i}"] = core
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(OUT / (tag + ".npz"), **arrays)
    checks = [c for r in rows for c in r.get("checks", [])]
    summary = dict(
        tag=tag,
        n=n,
        reached=t,
        horizon=horizon,
        target=target,
        rel=rel,
        smooth=sum(r["accepted"] and r["kind"] == "step" for r in rows),
        rejected=sum(not r["accepted"] for r in rows),
        peak=max(r.get("peak", 0) for r in rows),
        max_block_dimension=max((c["space"] for c in checks), default=0),
        full_chain_coverage=any(c["full_coverage"] for c in checks),
        evolution_seconds=sum(r.get("evolution_seconds", 0) for r in rows),
        check_seconds=sum(r.get("check_seconds", 0) for r in rows),
        elapsed=perf_counter() - begin,
    )
    with gzip.open(OUT / (tag + ".guard.gz"), "wt") as f:
        json.dump(
            dict(
                config=asdict(cfg), control=asdict(policy), summary=summary, rows=rows
            ),
            f,
            allow_nan=False,
        )
    print(tag, summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lean", action="store_true")
    p.add_argument("--ablate", action="store_true")
    a = p.parse_args()
    args = [(n, 0.001, rel, False) for n in (16, 32, 64) for rel in (0.35, 0.2)]
    args.extend([(32, 0.01, 0.35, True), (64, 0.01, 0.35, True)])
    args = [
        tuple(z) + (a.lean, "") for z in args if not a.lean or (z[0] >= 32 and not z[3])
    ]
    if a.ablate:
        args = [
            (32, 0.001, 0.35, False, True, change)
            for change in ("balance", "full", "rk2", "no_prior", "no_single")
        ]
    with ProcessPoolExecutor(a.workers) as p:
        list(p.map(run, args))
