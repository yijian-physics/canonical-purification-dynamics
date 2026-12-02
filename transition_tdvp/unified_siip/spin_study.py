"""Empirical fixed-global-accuracy benchmarks and S120 ablations."""

import argparse
import csv
import gzip
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from ..offcritical_siip.spin_score import score
from .adaptive import Config, evolve
from .solver import SolverConfig
from .spin import Adapter

OUT = Path(__file__).parent / "results" / "spin"
MARKS = (0.001, 0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0)


def cases():
    data = {}
    for n in (4, 6, 8):
        for g in (0.0, 1.0):
            for tol in (0.001, 0.0003, 0.0001):
                cfg = Config(
                    atol=tol,
                    cap=4,
                    max_cap=16,
                    work_factor=2,
                    opening=1e-4,
                    step=0.01,
                    max_dt=0.4,
                    solver=SolverConfig(iterations=36, rtol=1e-5),
                    seconds=120,
                )
                data[f"auto_n{n}_g{int(g)}_a{tol}"] = (Adapter(n=n, gamma=g), cfg, 8.0)
    base = Config(
        atol=0.0003,
        cap=4,
        max_cap=16,
        work_factor=2,
        opening=1e-4,
        step=0.01,
        max_dt=0.4,
        solver=SolverConfig(iterations=36, rtol=1e-5),
        seconds=120,
    )
    for g in (0.0, 1.0):
        adapter = Adapter(n=4, gamma=g)
        for label, model, cfg in (
            ("base", adapter, base),
            ("identity", replace(adapter, metric="identity"), base),
            ("cold", replace(adapter, warm=False), base),
            ("explicit", replace(adapter, lawson=False), base),
            ("no_sign", adapter, replace(base, positivity=False)),
            ("fixed", adapter, replace(base, cap=16, adaptive_bond=False)),
            ("thin", adapter, replace(base, max_cap=4, adaptive_bond=False)),
            (
                "small_krylov",
                adapter,
                replace(base, solver=SolverConfig(iterations=12, rtol=1e-5)),
            ),
            ("heun", adapter, replace(base, integrator="heun")),
            ("no_adapt_time", adapter, replace(base, adaptive_time=False, step=0.02)),
        ):
            data[f"ablate_g{int(g)}_{label}"] = (model, cfg, 8.0)
    for n in (16, 32, 64):
        for g in (0.0, 1.0):
            data[f"stress_n{n}_g{int(g)}"] = (
                Adapter(n=n, gamma=g),
                replace(
                    base,
                    atol=0.003,
                    cap=4,
                    max_cap=8,
                    solver=SolverConfig(iterations=12, rtol=1e-4),
                    seconds=100,
                ),
                0.125,
            )
    for n in (4, 6, 8):
        for g in (0.0, 1.0):
            for tol in (0.01, 0.003, 0.001, 0.0003):
                cheap = replace(
                    base,
                    atol=tol,
                    max_cap=8,
                    solver=SolverConfig(iterations=16, rtol=1e-3),
                )
                data[f"lean_n{n}_g{int(g)}_a{tol}"] = (
                    Adapter(n=n, gamma=g),
                    cheap,
                    8.0,
                )
    for g in (0.0, 1.0):
        for tol in (0.01, 0.003, 0.001, 0.0003):
            cheap = replace(
                base, atol=tol, max_cap=8, solver=SolverConfig(iterations=12, rtol=1e-5)
            )
            adapter = Adapter(n=4, gamma=g)
            for label, model, cfg in (
                ("identity", replace(adapter, metric="identity"), cheap),
                ("materialized", replace(adapter, source="materialized"), cheap),
                ("cold", replace(adapter, warm=False), cheap),
                ("explicit", replace(adapter, lawson=False), cheap),
                ("no_sign", adapter, replace(cheap, positivity=False)),
                ("fixed4", adapter, replace(cheap, max_cap=4, adaptive_bond=False)),
                ("fixed8", adapter, replace(cheap, cap=8, adaptive_bond=False)),
                (
                    "k8",
                    adapter,
                    replace(cheap, solver=SolverConfig(iterations=8, rtol=1e-3)),
                ),
                ("heun", adapter, replace(cheap, integrator="heun")),
                ("predict", replace(adapter, excitation_until=0.04), cheap),
            ):
                data[f"match_g{int(g)}_{label}_a{tol}"] = (model, cfg, 8.0)
    for n in (4, 6, 8):
        for g in (0.0, 1.0):
            for tol in (0.01, 0.003, 0.001):
                tight = replace(
                    base,
                    atol=tol,
                    max_cap=8,
                    solver=SolverConfig(iterations=24, rtol=1e-5),
                )
                data[f"tight_n{n}_g{int(g)}_a{tol}"] = (
                    Adapter(n=n, gamma=g),
                    tight,
                    8.0,
                )
    for n in (4, 6, 8):
        for g in (0.0, 1.0):
            for tol in (0.01, 0.003, 0.001):
                cfg = replace(
                    base,
                    atol=tol,
                    max_cap=8,
                    solver=SolverConfig(iterations=12, rtol=1e-5),
                )
                data[f"direct_n{n}_g{int(g)}_a{tol}"] = (
                    Adapter(n=n, gamma=g),
                    cfg,
                    8.0,
                )
    for n in (4, 6, 8):
        for g in (0.0, 1.0):
            for tol in (0.001, 0.003, 0.01):
                cfg = replace(
                    base,
                    atol=tol,
                    max_cap=8,
                    seconds=180.0,
                    solver=SolverConfig(iterations=12, rtol=1e-5),
                )
                data[f"final_n{n}_g{int(g)}_a{tol}"] = (Adapter(n=n, gamma=g), cfg, 8.0)
    for n in (6, 8):
        data[f"wide_n{n}_g0"] = (
            Adapter(n=n),
            replace(
                base,
                atol=0.001,
                max_cap=12,
                seconds=200.0,
                solver=SolverConfig(iterations=12, rtol=1e-5),
            ),
            8.0,
        )
    for tol in (0.001, 0.0003):
        data[f"match_g0_identity_deep_a{tol}"] = (
            Adapter(n=4, metric="identity"),
            replace(
                base, atol=tol, max_cap=8, solver=SolverConfig(iterations=36, rtol=1e-5)
            ),
            8.0,
        )
    for n in (16, 32):
        for g in (0.0, 1.0):
            data[f"finalstress_n{n}_g{int(g)}"] = (
                Adapter(n=n, gamma=g),
                replace(
                    base,
                    atol=0.003,
                    max_cap=8,
                    seconds=20.0,
                    solver=SolverConfig(iterations=12, rtol=1e-5),
                ),
                0.125,
            )
    data["reuse_n8_g1"] = (
        Adapter(n=8, gamma=1.0),
        replace(
            base,
            atol=0.003,
            max_cap=8,
            reuse_endpoint_force=True,
            solver=SolverConfig(iterations=12, rtol=1e-5),
        ),
        8.0,
    )
    data["wide_deep_n8_g0"] = (
        Adapter(n=8),
        replace(
            base,
            atol=0.001,
            max_cap=12,
            seconds=300.0,
            reuse_endpoint_force=True,
            solver=SolverConfig(iterations=36, rtol=1e-5),
        ),
        8.0,
    )
    # Preserve the measured development configurations under their original names.
    for label, (model, cfg, horizon) in list(data.items()):
        if label.startswith(("auto_", "ablate_", "lean_")):
            data[label] = (
                replace(model, source="materialized", fast_round=False),
                replace(cfg, time_first=False, positivity_tol=cfg.atol),
                horizon,
            )
        elif label.startswith(("direct_", "stress_")):
            data[label] = (
                replace(model, fast_round=False),
                replace(cfg, time_first=False),
                horizon,
            )
    return data


def run(tag):
    model, cfg, T = cases()[tag]
    rows = []
    evolution = checking = 0.0
    start = perf_counter()
    issue = None
    snapshots = {}
    worst = -1.0
    iterator = iter(evolve(model, T, cfg, checkpoints=[t for t in MARKS if t <= T]))
    while True:
        tick = perf_counter()
        try:
            t, x, r = next(iterator)
        except StopIteration:
            break
        except (ValueError, ArithmeticError, MemoryError, np.linalg.LinAlgError) as exc:
            evolution += perf_counter() - tick
            issue = str(exc)
            break
        evolution += perf_counter() - tick
        row = dict(r, t=t, bond=x.bond_dimension())
        if r.get("accepted", True):
            tick = perf_counter()
            z = score(x, t, model.gamma, rank=False, dense_limit=8)
            checking += perf_counter() - tick
            row["score"] = z
            if z["upper"] > worst:
                worst = z["upper"]
                snapshots["worst"] = (t, x)
            snapshots["terminal"] = (t, x)
        rows.append(row)
    accepted = [r for r in rows if r.get("accepted", True)]
    scored = [r for r in accepted if "score" in r]
    reached = accepted[-1]["t"] if accepted else 0.0
    summary = dict(
        case=tag,
        n=model.n,
        gamma=model.gamma,
        T=T,
        reached=reached,
        complete=reached == T,
        atol=cfg.atol,
        initial_cap=cfg.cap,
        max_cap=cfg.max_cap,
        peak_bond=max((r["bond"] for r in accepted), default=1),
        peak_lower=max((r["score"]["lower"] for r in scored), default=0),
        peak_upper=max((r["score"]["upper"] for r in scored), default=0),
        terminal_upper=scored[-1]["score"]["upper"] if scored else 0,
        accepted=len(accepted) - 1,
        rejected=sum(not r.get("accepted", True) and "h" in r for r in rows),
        force_calls=sum(
            not s.get("reused", False) for r in rows for s in r.get("stages", [])
        ),
        matvecs=sum(s.get("matvecs", 0) for r in rows for s in r.get("stages", [])),
        coordinates=max(
            (s.get("dimension", 0) for r in rows for s in r.get("stages", [])),
            default=0,
        ),
        sign_checks=sum("positivity" in r for r in rows),
        evolution_seconds=evolution,
        scoring_seconds=checking,
        wall_seconds=perf_counter() - start,
        issue=issue
        or (rows[-1].get("reason", rows[-1]["kind"]) if rows and reached < T else None),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / (tag + ".json.gz"), "wt") as f:
        json.dump(
            dict(model=asdict(model), config=asdict(cfg), summary=summary, rows=rows),
            f,
            allow_nan=False,
            default=lambda v: v.item() if isinstance(v, np.generic) else v,
        )
    for label, (t, x) in snapshots.items():
        np.savez_compressed(
            OUT / f"{tag}_{label}.npz",
            t=t,
            gamma=model.gamma,
            **{f"core{j}": a for j, a in enumerate(x.tensors)},
        )
    print(summary, flush=True)


def aggregate():
    records = [
        json.load(gzip.open(p, "rt"))["summary"] for p in sorted(OUT.glob("*.json.gz"))
    ]
    with (OUT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in records for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(records)


def matched_ablations():
    groups = {}
    for path in OUT.glob("*.json.gz"):
        with gzip.open(path, "rt") as stream:
            data = json.load(stream)
        summary = data["summary"]
        label = summary["case"]
        if label.startswith("match_g0_"):
            variant = label[len("match_g0_") :].rsplit("_a", 1)[0]
            if variant == "identity_deep":
                variant = "identity"
            if variant in ("fixed4", "fixed8"):
                variant = "fixed_bond"
        elif label.startswith("final_n4_g0_"):
            variant = "baseline"
        else:
            continue
        groups.setdefault(variant, []).append(data)
    rows = []
    for variant, candidates in sorted(groups.items()):
        for target in (0.001, 0.01):
            passing = [
                d
                for d in candidates
                if d["summary"]["complete"] and d["summary"]["peak_upper"] <= target
            ]
            best = min(
                passing, key=lambda d: d["summary"]["evolution_seconds"], default={}
            )
            summary = best.get("summary", {})
            config = best.get("config", {})
            rows.append(
                dict(
                    variant=variant,
                    target=target,
                    tested=len(candidates),
                    passes=len(passing),
                    case=summary.get("case", ""),
                    peak_upper=summary.get("peak_upper", ""),
                    seconds=summary.get("evolution_seconds", ""),
                    force_calls=summary.get("force_calls", ""),
                    matvecs=summary.get("matvecs", ""),
                    bond=summary.get("peak_bond", ""),
                    atol=config.get("atol", ""),
                    iterations=config.get("solver", {}).get("iterations", ""),
                )
            )
    with (OUT / "matched_ablations.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--aggregate", action="store_true")
    a = p.parse_args()
    for name in a.names:
        run(name)
    if a.aggregate:
        aggregate()
        matched_ablations()
