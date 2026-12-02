"""Adaptive project-first pump trajectories scored independently at every accepted time."""

import argparse
import csv
import gzip
import json
import hashlib
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn, matrix
from .pump import Adapter
from .solver import SolverConfig
from ..offcritical_siip.pump_study import dense_root
from ..offcritical_siip.pump import signed_interval

OUT = Path(__file__).parent / "results"


def cases():
    from .adaptive import Config

    base = Config(
        atol=1e-5,
        cap=4,
        max_cap=32,
        work_factor=2,
        opening=1e-4,
        step=0.02,
        max_dt=0.5,
        seconds=120,
        solver=SolverConfig(iterations=8, rtol=1e-5, restart=8),
    )
    jobs = {}
    for n in (4, 8, 12, 16, 32):
        for g in (0.0, 1.0):
            tag = f"n{n}_g{int(g)}"
            jobs[tag] = (Adapter(n=n, gamma=g), base, 8.0)
    for n in (4, 8):
        for g in (0.0, 1.0):
            original = jobs[f"n{n}_g{int(g)}"]
            for name, attr, val in [
                ("cold", "predictor", False),
                ("metric", "metric", "product"),
                ("no_support", "support", False),
            ]:
                jobs[f"{name}_n{n}_g{int(g)}"] = (
                    replace(original[0], **{attr: val}),
                    original[1],
                    8.0,
                )
            jobs[f"fixed_n{n}_g{int(g)}"] = (
                original[0],
                replace(base, cap=16, max_cap=16, adaptive_bond=False),
                8.0,
            )
            jobs[f"no_sign_n{n}_g{int(g)}"] = (
                original[0],
                replace(base, positivity=False),
                8.0,
            )
    return jobs


def observe(x, t, gamma, witness=64):
    if x.n <= 6:
        e = float(np.linalg.norm(matrix(x) - dense_root(x.n, t, gamma)))
        return dict(lower=e, upper=e)
    return signed_interval(x, t, gamma, witness)


def run(tag, custom=None):
    from .adaptive import evolve

    a, c, T = cases()[tag] if custom is None else custom
    sources = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("solver.py", "adaptive.py", "pump.py")
    }
    OUT.mkdir(exist_ok=True)
    rows = []
    cost = 0.0
    references = 0.0
    states = {}
    last = None
    state = iter(
        evolve(
            a,
            T,
            c,
            checkpoints=[t for t in (0.001, 0.01, 0.125, 0.5, 1.0, 2.0, 4.0) if t < T],
        )
    )
    status = "complete"
    try:
        while True:
            tick = perf_counter()
            try:
                t, x, r = next(state)
            except StopIteration:
                break
            cost += perf_counter() - tick
            last = x
            row = dict(r, t=t, bond=a.bond(x))
            if r["accepted"]:
                tick = perf_counter()
                row["score"] = observe(x, t, a.gamma)
                references += perf_counter() - tick
                if t in (0.0, 0.125, 1.0, T):
                    states[t] = [core.copy() for core in x.tensors]
            rows.append(row)
    except (TimeoutError, np.linalg.LinAlgError, ArithmeticError, MemoryError) as ex:
        cost += perf_counter() - tick
        status = str(ex)
    if rows and rows[-1].get("stopped"):
        status = rows[-1].get("reason", rows[-1]["kind"])
    accepted = [r for r in rows if r["accepted"]]
    if not accepted:
        raise AssertionError("missing initial state")
    if last is not None and accepted[-1]["t"] not in states:
        states[accepted[-1]["t"]] = [core.copy() for core in last.tensors]
    peak = max(accepted, key=lambda r: r["score"]["upper"])
    summary = dict(
        case=tag,
        n=a.n,
        gamma=a.gamma,
        T=T,
        reached=accepted[-1]["t"],
        complete=accepted[-1]["t"] == T,
        status=status,
        atol=c.atol,
        cap=c.cap,
        max_cap=c.max_cap,
        peak_bond=max(r["bond"] for r in accepted),
        steps=len(accepted) - 1,
        rejected=len(rows) - len(accepted),
        peak_lower=max(r["score"]["lower"] for r in accepted),
        peak_upper=peak["score"]["upper"],
        peak_time=peak["t"],
        terminal_upper=accepted[-1]["score"]["upper"],
        evolution_seconds=cost,
        reference_seconds=references,
    )
    journal = OUT / f"pump_{tag}.json.gz"
    pending = journal.with_suffix(".gz.tmp")
    with gzip.open(pending, "wt") as f:
        json.dump(
            dict(
                adapter=asdict(a),
                config=asdict(c),
                summary=summary,
                sources=sources,
                rows=rows,
            ),
            f,
            allow_nan=False,
            default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
        )
    pending.replace(journal)
    packed = {"times": np.array(sorted(states)), "n": a.n}
    for i, t in enumerate(sorted(states)):
        for j, core in enumerate(states[t]):
            packed[f"x{i}_{j}"] = core
    np.savez_compressed(OUT / f"pump_{tag}.npz", **packed)
    print(summary, flush=True)


def stored_case(tag):
    """Replay exact recorded settings, preserving old explicit default semantics."""
    from .adaptive import Config

    data = json.load(gzip.open(OUT / f"pump_{tag}.json.gz", "rt"))
    cfg = dict(data["config"])
    cfg.setdefault("positivity_tol", cfg["atol"])
    cfg.setdefault("time_first", False)
    cfg["solver"] = SolverConfig(**cfg["solver"])
    return Adapter(**data["adapter"]), Config(**cfg), data["summary"]["T"]


def representation():
    """Offline attainable root compression, never used by the evolution."""
    from ..offcritical_siip.pump import reference
    from ..coherent_long_time.pump_schmidt import schmidt_mpo

    rows = []
    for n in (8, 12, 16, 32, 64):
        for gamma in (0.0, 1.0):
            for t in (0.125, 1.0, 8.0):
                root = reference(n, t, gamma)
                for cap in (8, 16):
                    start = perf_counter()
                    x, info = schmidt_mpo(root, cap)
                    rows.append(
                        dict(
                            n=n,
                            gamma=gamma,
                            t=t,
                            cap=cap,
                            lower=info["cut_lower"],
                            attainable=info["signed_export_upper"]
                            + abs(tn.norm(x) - 1),
                            seconds=perf_counter() - start,
                        )
                    )
    with (OUT / "pump_representation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def aggregate():
    rows = []
    for p in sorted(OUT.glob("pump_*.json.gz")):
        rows.append(json.load(gzip.open(p, "rt"))["summary"])
    with (OUT / "pump_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="*")
    p.add_argument("--aggregate", action="store_true")
    p.add_argument("--representation", action="store_true")
    p.add_argument("--replay", nargs="*", default=[])
    args = p.parse_args()
    for tag in args.cases:
        run(tag)
    for tag in args.replay:
        run(tag, stored_case(tag))
    if args.aggregate:
        aggregate()
    if args.representation:
        representation()
