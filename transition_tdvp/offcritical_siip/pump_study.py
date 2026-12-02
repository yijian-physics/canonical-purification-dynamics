"""Matched off-critical pump paths, signed errors, spatial floors and budgets."""

import argparse
import csv
import gzip
import json
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import matrix, tn

from ..coherent_long_time.pump import basis_rows
from ..coherent_long_time.pump_schmidt import schmidt_mpo
from . import pump

OUT = Path(__file__).parent / "results"
MARKS = (0.0, 0.001, 1 / 256, 0.01, 0.032, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
BASE = pump.Config(
    cap=4,
    work=6,
    order=2,
    iterations=2,
    mesh=0.15,
    relative=0.3,
    max_dt=0.5,
    seconds=185,
)
MID = replace(
    BASE,
    cap=12,
    work=18,
    iterations=3,
    relative=0.18,
    mesh=0.08,
    max_dt=0.32,
    seconds=180,
)
RK4 = replace(
    BASE, cap=16, work=24, iterations=3, relative=0.2, mesh=0.08, order=4, seconds=200
)
FINE = replace(RK4, relative=0.15, mesh=0.06, max_dt=0.38, seconds=260)
START = replace(
    BASE, cap=8, work=12, iterations=3, relative=0.18, mesh=0.08, seconds=120
)


def case_grid():
    jobs = {}
    for n in (4, 8, 16, 32, 64):
        jobs[f"fixed{n}"] = replace(BASE, n=n), 8.0, None, 32
    for n in (4, 8, 16, 32):
        jobs[f"gapless{n}"] = replace(BASE, n=n, gamma=0.0, dark=True), 8.0, None, 32
    for n in (4, 6, 8):
        jobs[f"gate{n}"] = replace(RK4, n=n), 8.0, 0.001, 32
    for n in (8, 16, 32):
        jobs[f"gate1pct_{n}"] = replace(MID, n=n), 8.0, 0.01, 24
        jobs[f"rank12_long{n}"] = replace(MID, n=n), 8.0, None, 32
    for n in (8, 16, 32, 64):
        jobs[f"startup_{n}"] = replace(START, n=n), 0.125, 0.01, 24
        jobs[f"late_fixed{n}"] = replace(BASE, n=n), 24.0, None, 32
    for n in (8, 12, 16):
        jobs[f"gateprecise_{n}"] = replace(FINE, n=n), 8.0, 0.001, 36
    for n in (16, 32):
        jobs[f"gatewide_{n}"] = replace(RK4, n=n, seconds=260), 8.0, 0.01, 32
    jobs["gapped_weak16"] = replace(BASE, n=16, gamma=0.25), 8.0, None, 32
    jobs["gapless_bare16"] = replace(BASE, n=16, gamma=0.0), 8.0, None, 32
    jobs["startup_small_64"] = (
        replace(START, n=64, cap=12, work=18, relative=0.2),
        0.01,
        0.001,
        28,
    )
    jobs["matched_gapless8"] = (
        replace(RK4, n=8, gamma=0.0, dark=True, seconds=180),
        8.0,
        0.001,
        32,
    )
    jobs["late_gate8"] = replace(RK4, n=8), 24.0, 0.001, 32
    return jobs


CASES = case_grid()


@lru_cache(maxsize=8)
def fock_basis(n):
    u = basis_rows(n, np.arange(n))
    basis = np.zeros((2**n, 2**n))
    for k in range(n + 1):
        subsets = list(combinations(range(n), k))
        ids = [sum(1 << (n - j - 1) for j in s) for s in subsets]
        for a, i in zip(subsets, ids):
            for b, j in zip(subsets, ids):
                basis[i, j] = np.linalg.det(u[np.ix_(a, b)])
    return basis


def dense_root(n, t, gamma):
    if n > 8:
        raise ValueError("dense observer is limited to eight sites")
    p, q = pump.reference(n, t, gamma).pairs()
    diagonal = np.ones(1)
    for a, b in zip(p, q):
        diagonal = np.kron(diagonal, [a, b])
    U = fock_basis(n)
    return (U * diagonal) @ U.T


def score(x, t, gamma, witness, compression):
    if t == 0:
        return dict(
            lower=0.0, upper=0.0, reference_radius=0.0, floor=0.0, achievable=0.0
        )
    if x.n <= 6:
        target = dense_root(x.n, t, gamma)
        e = float(np.linalg.norm(matrix(x) - target))
        d = dict(lower=e, upper=e, reference_radius=0.0)
    else:
        d = pump.signed_interval(x, t, gamma, witness)
    if compression:
        psi = pump.reference(x.n, t, gamma)
        cap = x.bond_dimension()
        trial, stats = schmidt_mpo(psi, cap)
        d.update(
            floor=stats["cut_lower"],
            achievable=stats["signed_export_upper"] + abs(tn.norm(trial) - 1),
        )
    return d


def run(tag):
    c, T, target, witness = CASES[tag]
    marks = sorted({q for q in MARKS if q <= T} | {T})
    rows = []
    last_state = None
    issue = None
    obs = 0.0
    try:
        for t, x, r in pump.evolve(c, marks, target=target, witness_bond=witness):
            r.update(t=t, bond=x.bond_dimension())
            if r["accepted"]:
                last_state = x
            if r["accepted"] and (t in marks or c.n <= 6):
                tick = perf_counter()
                r["score"] = score(x, t, c.gamma, witness, t in marks)
                obs += perf_counter() - tick
            rows.append(r)
    except (TimeoutError, np.linalg.LinAlgError) as exc:
        issue = str(exc)
    accepted = [r for r in rows if r["accepted"]]
    if "score" not in accepted[-1]:
        tick = perf_counter()
        accepted[-1]["score"] = score(
            last_state, accepted[-1]["t"], c.gamma, witness, True
        )
        obs += perf_counter() - tick
    if accepted[-1]["t"] != T and not issue:
        issue = (
            "last trial exceeds signed target at maximum retries"
            if rows[-1]["lower"] > target
            else "signed target unresolved at maximum retries"
        )
    scored = [r for r in accepted if "score" in r]
    stages = [s for r in rows for s in r["stages"]]
    s = dict(
        case=tag,
        n=c.n,
        gamma=c.gamma,
        T=T,
        reached=accepted[-1]["t"],
        complete=accepted[-1]["t"] == T,
        cap=c.cap,
        work=c.work,
        mesh=c.mesh,
        order=c.order,
        iterations=c.iterations,
        target=target,
        reference_work=witness,
        accepted_steps=len(accepted) - 1,
        rejected=len(rows) - len(accepted),
        stages=len(stages),
        max_dimension=max((q["dimension"] for q in stages), default=0),
        observed_lower=max(r["score"]["lower"] for r in scored),
        observed_upper=max(r["score"]["upper"] for r in scored),
        terminal_lower=scored[-1]["score"]["lower"],
        terminal_upper=scored[-1]["score"]["upper"],
        last_scored=scored[-1]["t"],
        score_scope="every accepted endpoint"
        if len(scored) == len(accepted)
        else "checkpoints",
        accepted_bound=max((r.get("upper", 0.0) for r in accepted), default=0.0)
        if target is not None
        else None,
        evolution_seconds=rows[-1]["evolution_seconds"],
        certificate_seconds=sum(r.get("check_seconds", 0.0) for r in rows),
        scoring_seconds=obs,
        issue=issue,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / f"pump_{tag}.json.gz", "wt") as f:
        json.dump(dict(config=asdict(c), summary=s, path=rows), f, allow_nan=False)
    print(
        tag,
        s["reached"],
        s["observed_lower"],
        s["observed_upper"],
        s["accepted_bound"],
        round(s["evolution_seconds"], 2),
        flush=True,
    )


def aggregate():
    summaries, points = [], []
    for path in sorted(OUT.glob("pump_*.json.gz")):
        with gzip.open(path, "rt") as f:
            q = json.load(f)
        s = q["summary"]
        summaries.append(s)
        for r in q["path"]:
            if r.get("score") and "floor" in r["score"]:
                d = r["score"]
                points.append(
                    dict(
                        case=s["case"],
                        n=s["n"],
                        gamma=s["gamma"],
                        t=r["t"],
                        bond=r["bond"],
                        signed_lower=d["lower"],
                        signed_upper=d["upper"],
                        floor=d["floor"],
                        achievable=d["achievable"],
                        excess_lower=max(0.0, d["lower"] - d["achievable"]),
                        excess_upper=max(0.0, d["upper"] - d["floor"]),
                    )
                )
    for name, rows in [("summary", summaries), ("compression", points)]:
        with (OUT / f"pump_{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=["aggregate"] + list(CASES))
    for name in parser.parse_args().cases:
        aggregate() if name == "aggregate" else run(name)
