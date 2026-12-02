"""Connected signed-error benchmarks of the shared adaptive integrator on the ring."""

import argparse
import csv
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .ring import Adapter
from .solver import SolverConfig
from .adaptive import Config, evolve
from ..root_only_certified.ring_native import pack
from ..root_only_certified.ring_observer import vector
from ..spcg_galerkin_scaling.ring_reference import references
from ..adaptive_stabilized.scan_tdvp import parity_round
from ..optimized_comparison.ring_large import translation_lower

OUT = Path(__file__).parent / "results"
MARKS = (0.001, 0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0)


def cases():
    base = Config(
        atol=1e-5,
        cap=4,
        max_cap=32,
        work_factor=2,
        opening=0.0,
        step=0.02,
        max_dt=0.3,
        seconds=120.0,
        time_first=False,
        solver=SolverConfig(iterations=24, rtol=1e-5),
    )
    jobs = {}
    for n in (6, 10, 14):
        for a in (0.15, 0.3, 0.44, 0.8):
            jobs[f"base_{n}_{a}"] = (n, a, {}, base, 8.0)
    for name, delta, adapter in (
        ("identity", {}, dict(metric="identity")),
        ("cold", {}, dict(warm=False)),
        ("no_sign", dict(positivity=False), {}),
        ("fixed_bond", dict(cap=16, max_cap=16, adaptive_bond=False), {}),
        ("loose", dict(atol=4e-5), {}),
        ("tight", dict(atol=2e-6), {}),
        ("short_solve", dict(solver=SolverConfig(iterations=8, rtol=1e-4)), {}),
        ("tight_solve", dict(solver=SolverConfig(iterations=48, rtol=1e-7)), {}),
        ("thin_work", dict(work_factor=1), {}),
    ):
        for a in (0.15, 0.44, 0.8):
            jobs[f"{name}_10_{a}"] = (10, a, adapter, replace(base, **delta), 8.0)
    for name, atol in [
        ("tol1e4", 1e-4),
        ("tol3e4", 3e-4),
        ("tol5e4", 5e-4),
        ("tol2e3", 2e-3),
    ]:
        for n in (6, 10, 14, 16):
            for a in (0.15, 0.3, 0.44, 0.8):
                jobs[f"{name}_{n}_{a}"] = (
                    n,
                    a,
                    {},
                    replace(base, atol=atol, cap=4, max_cap=48, seconds=120),
                    8.0,
                )
    for name, opts in [
        ("identity", dict(metric="identity")),
        ("cold", dict(warm=False)),
        ("no_sign", {}),
    ]:
        for atol, suffix in [(1e-4, "1e4"), (5e-4, "5e4"), (2e-3, "2e3")]:
            jobs[f"{name}_{suffix}_10_0.44"] = (
                10,
                0.44,
                opts,
                replace(base, atol=atol, positivity=name != "no_sign", max_cap=48),
                8.0,
            )
    for name, changes in [
        ("heun", dict(integrator="heun", atol=1e-4)),
        ("fixed_time", dict(adaptive_time=False, step=0.08)),
    ]:
        for a in (0.15, 0.44, 0.8):
            jobs[f"{name}_10_{a}"] = (10, a, {}, replace(base, **changes), 8.0)
    for n in (14, 16):
        for a in (0.15, 0.3, 0.44, 0.8):
            jobs[f"practical_{n}_{a}"] = (
                n,
                a,
                {},
                replace(
                    base,
                    atol=2e-3,
                    cap=4,
                    max_cap=32,
                    seconds=90,
                    solver=SolverConfig(iterations=12, rtol=1e-4),
                ),
                8.0,
            )
            jobs[f"fixed32_{n}_{a}"] = (
                n,
                a,
                {},
                replace(
                    base,
                    atol=1e-4,
                    cap=32,
                    max_cap=32,
                    adaptive_bond=False,
                    seconds=120,
                ),
                8.0,
            )
    for n in (14, 16):
        for a in (0.15, 0.3, 0.44, 0.8):
            jobs[f"frontier_{n}_{a}"] = (
                n,
                a,
                {},
                replace(
                    base,
                    atol=5e-4,
                    cap=4,
                    max_cap=24,
                    seconds=60,
                    solver=SolverConfig(iterations=12, rtol=1e-4),
                ),
                8.0,
            )
    for a in (0.15, 0.3, 0.44, 0.8):
        jobs[f"large_32_{a}"] = (
            32,
            a,
            {},
            replace(base, atol=1e-3, cap=4, max_cap=12, seconds=90),
            8.0,
        )
    for n, a in [(14, 0.44), (16, 0.15)]:
        jobs[f"timefirst_{n}_{a}"] = (
            n,
            a,
            {},
            replace(base, atol=3e-4, cap=4, max_cap=32, seconds=90, time_first=True),
            8.0,
        )
    jobs["heun_tight_10_0.44"] = (
        10,
        0.44,
        {},
        replace(base, integrator="heun", atol=1e-5),
        8.0,
    )
    for a in (0.15, 0.44):
        jobs[f"long_10_{a}"] = (
            10,
            a,
            {},
            replace(base, atol=1e-4, max_cap=32, time_first=True),
            24.0,
        )
    for label, solver in [
        ("base", base.solver),
        ("short", SolverConfig(iterations=8, rtol=1e-4)),
    ]:
        for enabled in (False, True):
            jobs[f"reuse_{label}_{int(enabled)}_10_0.44"] = (
                10,
                0.44,
                {},
                replace(base, solver=solver, reuse_endpoint_force=enabled),
                8.0,
            )
    return jobs


def run(tag):
    n, a, opts, c, T = cases()[tag]
    path = OUT / f"ring_{tag}.json.gz"
    if path.exists():
        try:
            with gzip.open(path, "rt") as f:
                json.load(f)
            return
        except (ValueError, EOFError):
            pass
    model = Adapter(n, a, **opts)
    roots = []
    grid = []
    records = []
    begin = perf_counter()
    issue = None
    try:
        for t, x, rec in evolve(model, T, c, MARKS):
            rec = dict(rec, t=t)
            records.append(rec)
            if rec["accepted"]:
                roots.append(x)
                grid.append(t)
    except (ArithmeticError, ValueError, MemoryError) as e:
        issue = repr(e)
    elapsed = perf_counter() - begin
    if not roots:
        raise RuntimeError((tag, issue))
    scoring = perf_counter()
    scores = []
    oracle = references(n, a, "uniform", grid) if n <= 16 else None
    for j, (t, x) in enumerate(zip(grid, roots)):
        d = dict(t=t, bond=x.bond)
        if oracle is not None:
            target = np.sqrt(np.maximum(next(oracle), 0.0))
            v = vector(x)
            d.update(
                signed=float(np.linalg.norm(v - target)),
                negative=float(np.linalg.norm(np.minimum(v, 0))),
            )
            if t in MARKS or j == len(grid) - 1:
                floor = max(
                    np.linalg.norm(
                        np.linalg.svd(target.reshape(2**k, -1), compute_uv=False)[
                            x.bond :
                        ]
                    )
                    for k in range(1, n // 2 + 1)
                )
                comp, _, _ = parity_round(target, n, x.bond)
                d.update(
                    rank_floor=float(floor),
                    achievable=float(np.linalg.norm(comp - target)),
                )
        if t in MARKS or j == len(grid) - 1:
            d["translation_lower"] = translation_lower(x)
        scores.append(d)
    all_stages = [s for r in records for s in r.get("stages", [])]
    summary = dict(
        case=tag,
        n=n,
        alpha=a,
        T=T,
        reached=grid[-1],
        complete=grid[-1] == T,
        options=opts,
        initial_cap=c.cap,
        max_cap=c.max_cap,
        atol=c.atol,
        steps=len(roots) - 1,
        rejected=sum(not r["accepted"] for r in records),
        peak=max((s["signed"] for s in scores if "signed" in s), default=None),
        terminal=scores[-1].get("signed"),
        negative=max((s["negative"] for s in scores if "negative" in s), default=None),
        largest_bond=max(x.bond for x in roots),
        stages=len(all_stages),
        seconds=elapsed,
        offline_seconds=perf_counter() - scoring,
        issue=issue,
        reason=records[-1].get(
            "reason", records[-1]["kind"] if records[-1].get("stopped") else None
        ),
        translation_lower=scores[-1]["translation_lower"],
    )
    OUT.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(
            dict(config=asdict(c), summary=summary, records=records, scores=scores),
            f,
            allow_nan=False,
            default=lambda v: v.item(),
        )
    tmp.replace(path)
    x, q = pack(roots[-1])
    np.savez_compressed(OUT / f"ring_{tag}.npz", x=x, q=q, t=grid[-1])
    print(
        tag,
        grid[-1],
        summary["peak"],
        summary["largest_bond"],
        round(elapsed, 2),
        summary["reason"],
        flush=True,
    )


def aggregate():
    data = []
    for p in sorted(OUT.glob("ring_*.json.gz")):
        try:
            with gzip.open(p, "rt") as f:
                q = json.load(f)
        except (ValueError, EOFError):
            continue
        r = q["summary"]
        r["options"] = json.dumps(r["options"], sort_keys=True)
        data.append(r)
    if not data:
        return
    with (OUT / "ring_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="*")
    p.add_argument("--aggregate", action="store_true")
    arg = p.parse_args()
    for name in arg.cases:
        run(name)
    aggregate()
