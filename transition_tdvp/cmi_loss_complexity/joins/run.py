"""Two-copy joins at fixed strength, exact incoming physical references only."""

from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter as tick
from unittest.mock import patch
import argparse
import csv
import io
import gzip
import json
import os
import subprocess
import sys
import threading

import numpy as np

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from ...adaptive_local_lift import local
from ...adaptive_local_lift.bridges.geometry import optimum, active_action
from ...adaptive_spatial_siip.bridge import _target
from ...adaptive_spatial_siip.crossing import rss, save
from ...adaptive_spatial_siip.crossing_pair import digest
from ...cmi_loss_lift.s120 import reduced
from ...compact_siip import ranked
from ...compact_siip.adaptive import tt
from ...dynamical_markov import reference as ref, bridge
from ...dynamical_markov.model import X, TC
from ...dynamical_markov.lift import Op
from ...dynamical_markov.spatial_reference import chain_distance
from ...local_lift_comparison import core
from ...scaling_adaptive_siip.cross import watchdog

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUDGET = 20.0
DATA = HERE / "data"
KEYS = ("V2", "ranked")
EXPECTED = (
    "7e996fd9b2b34aabfa7e397545d48ccb2bf0f972307de9ef011b190e7708957a",
    "ecdb1187a522df50025f890cdaa4c6b045ac6091c6bd30b2452c11bc1e74e070",
)


def hashed(p):
    return sha256(json.dumps(asdict(p), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def manifest():
    f = HERE / "sources.sha256"
    for line in f.read_text().splitlines():
        h, name = line.split()
        assert sha256((ROOT / name).read_bytes()).hexdigest() == h, name
    assert Path(local.__file__).resolve() == ROOT / "transition_tdvp/adaptive_local_lift/local.py"
    assert Path(ranked.__file__).resolve() == ROOT / "transition_tdvp/compact_siip/ranked.py"
    assert (hashed(local.Policy()), hashed(ranked.Policy())) == EXPECTED
    return sha256(f.read_bytes()).hexdigest()


def cases():
    """Rows include the two calibration controls first."""
    for n in (5, 7):
        for t in (0.001, TC, 0.01):
            yield n, 0.5, t, 0.5 if t == TC else -np.expm1(-t), True
        vs = (0, 0.25, 0.5, 1, 2, 4) if n == 5 else (0, 0.5, 2, 4)
        for v in vs:
            for t in (0.01, 0.2, 0.5, 1, 2) if n == 5 else (0.01, 0.5):
                for p in (0, 0.05, 0.30, 0.50) if n == 5 else (0, 0.50):
                    yield n, v, t, p, False


def arms(n, v, t, p, schedule):
    a = [*KEYS, "4-6-32"]
    if n == 5 or v == 0:
        a.append("6-8-32")
    if n == 5 and (schedule or (v == 2 and t in (0.01, 0.5) and p in (0, 0.5))):
        a.extend(["4-6-8", "6-6-32"])
    if n == 5 and v in (0, 2) and (t, p) in ((0.01, 0), (0.5, 0.5)):
        a.append("disabled")
    return a


def paired():
    return [
        i
        for i, (n, v, t, p, _) in enumerate(cases())
        if n == 5 and v == 2 and (t, p) in ((0.01, 0), (0.5, 0.5))
    ]


def convert(x, n):
    """Same TT-SVD per-cut absolute tolerance for both numerical inputs."""
    block = tn.to_interleaved(x, n)
    tensors = []
    m = 1
    for _ in range(n - 1):
        u, s, v = np.linalg.svd(block.reshape(4 * m, -1), full_matrices=False)
        d = max(1, int(np.sum(np.cumsum(s[::-1] ** 2) > 1.0e-18)))
        tensors.append(u[:, :d].reshape(m, 4, d))
        block = s[:d, None] * v[:d]
        m = d
    tensors.append(block.reshape(m, 4, 1))
    return tensors


def prepare(n, v, t, p):
    start = tick()
    a = ref.bath_layer(ref.rho(n, v, t), p)
    x = ref.root(a)
    half = convert(x, n)
    state = tt([c.copy() for c in half + half])
    state.move_center(0)
    state.move_center(2 * n - 1)
    return a, x, state.tensors, tick() - start


def complexity(y):
    """Max per-cut tail ranks and operator entropy. Only for observation."""
    t = tt([a.copy() for a in y])
    t.move_center(0)
    out = []
    for j in range(len(y) - 1):
        a = t.tensors[j]
        s = np.linalg.svd(a.reshape(-1, a.shape[-1]), compute_uv=False)
        p = (s / np.linalg.norm(s)) ** 2
        tail = np.cumsum(p[::-1])
        p = p[p > 0]
        out.append((int(np.sum(tail > 1.0e-4)), int(np.sum(tail > 1.0e-12)), float(-p @ np.log(p))))
        t.move_center(j + 1)
    return np.max(out, axis=0).tolist()


def reference(a, x, y, n):
    start = tick()
    exact = matrix_to_mpo(x, n)
    radius = np.linalg.norm(matrix(exact) - x)
    bridge.gatecheck(x)
    flip = np.arange(2**n) ^ (2 ** (n - 1))
    assert np.linalg.norm(x @ x[np.ix_(flip, flip)]) < 1.0e-10
    flip = np.arange(2**n) ^ 1
    assert np.linalg.norm(x @ x[np.ix_(flip, flip)]) < 1.0e-10
    target = _target(exact.tensors, bridge.S)
    motion = chain_distance(target, exact.tensors * 2)
    assert abs(motion - np.sqrt(2 - 2 * bridge.WEIGHTS[0])) < 1.0e-10
    # Exact target and signed update share the same two MPO branches.
    update = [b.copy() for b in target]
    update[n - 1][:, :, :1] -= exact.tensors[-1]
    velocity = [b.copy() for b in target]
    c, s = bridge.WEIGHTS
    velocity[n - 1][:, :, :1] *= -s / c
    velocity[n - 1][:, :, 1:] *= c / s
    fields = dict(
        radius=radius,
        input_error=chain_distance(y, exact.tensors * 2),
        motion=motion,
        overlap=0.0,
        bond=max(a.shape[-1] for a in y),
    )
    for key, z in (
        ("input", exact.tensors * 2),
        ("target", target),
        ("delta", update),
        ("velocity", velocity),
    ):
        effective, six, entropy = complexity(z)
        fields.update(
            {key + "_r01": int(effective), key + "_r6": int(six), key + "_entropy": entropy}
        )
    for k in (1, 2, 3):
        ci, co, loss = bridge.losses(a, n, k)
        opt = optimum(x, n, k)
        fields.update(
            {
                key + str(2 * k): float(value)
                for key, value in zip(("ci", "co", "loss", "opt"), (ci, co, loss, opt))
            }
        )
    return fields, exact.tensors, tick() - start


def policy(arm):
    if arm in ("ranked", "disabled"):
        return ranked.Policy()
    if arm == "V2":
        return local.Policy()
    w, r, cap = map(int, arm.split("-"))
    return local.Policy(w=w, r=r, cap=cap, fixed=True)


def solve(arm, inp):
    """Only physical tensors enter here. No observer objects are arguments."""
    start = tick()
    n = len(inp) // 2
    y = [c.copy() for c in inp]
    pol = policy(arm)
    if arm in ("ranked", "disabled"):
        context = (
            patch.object(ranked.old, "orbit", lambda *a: None)
            if arm == "disabled"
            else nullcontext()
        )
        with context:
            path, info = ranked.expose(y, {n - 1: X, n: X}, bridge.S, policy=pol, seconds=BUDGET)
        cost = tick() - start
        row = {k: v for k, v in info.items() if np.isscalar(v)}
        row["per_action_s"] = info["action_s"] / info["matvecs"] if info.get("matvecs") else None
        if info["backend"] == "orbit":
            # Supported 2x2 projected Sylvester basis on accepted states only.
            row["kappa"] = max(1.0 / np.sqrt(np.tanh(u)) for u, _ in path if u > 0)
        gate = None
    else:
        solver = local.Adaptive(2 * n, pol, y)
        left, w, gate, cut = solver.step(Op("mix", n - 1, 2, bridge.A))
        path = [(0.0, inp), (bridge.S, solver.y.tensors)]
        cost = tick() - start
        m = solver.history[-1]
        q = next(q for q in m["queries"] if q["w"] == w and q["r"] == m["chosen_r"])
        row = dict(
            status="complete",
            backend="polar",
            **solver.bill(),
            left=left,
            w=w,
            cut=cut,
            off=m["off"],
            r=m["r"],
            chosen_r=q["r"],
            chosen_start=q["off"],
            gate_rank=m["gate_rank"],
            queries=json.dumps(m["queries"], separators=(",", ":")),
            max_query_w=max(k["w"] for k in m["queries"]),
            displacement=m["displacement"],
        )
    return path, row, gate, cost, hashed(pol), rss()


def fresh_gate(x, a, n, row, gate):
    w = row["w"]
    assert row["left"] == n - w // 2
    err, outside = active_action(x, n, w // 2, gate)
    left = n - row["chosen_start"]
    right = row["chosen_r"] - left
    rho = np.kron(reduced(a, n, range(n - left, n)), reduced(a, n, range(right)))
    fresh = core.fit(rho, bridge.channel(rho, right), left - w // 2, w)
    refit, _ = active_action(x, n, w // 2, fresh)
    return dict(before_cut=err, outside=outside, refit=refit)


def score(path, exact, margin):
    steps = [
        dict(
            i=i,
            u=u,
            error=chain_distance(y, _target(exact, u)),
            rank=max(c.shape[-1] for c in y),
            output=digest([(u, y)]),
        )
        for i, (u, y) in enumerate(path)
    ]
    peak = max(s["error"] for s in steps)
    first = next((s["u"] for s in steps if s["error"] + margin >= 0.01), None)
    return dict(
        peak=peak,
        last=steps[-1]["error"],
        until=steps[-1]["u"],
        first=first,
        upper=peak + margin,
        lower=max(peak - margin, 0.0),
        steps_signed=json.dumps(steps, separators=(",", ":")),
    )


def evaluate(i, case, selected, rep, sha):
    n, v, t, p, schedule = case
    # Flush the physical preparation cache to charge each cold input construction.
    ref.physical_generator.cache_clear()
    ref._physical.cache_clear()
    a, x, y, prep = prepare(n, v, t, p)
    h = digest([(0.0, y)])
    calls = [(arm, solve(arm, y)) for arm in selected]
    assert digest([(0.0, y)]) == h
    fields, exact, obs = reference(a, x, y, n)
    margin = 4.0e-6 + (2 * fields["radius"] + fields["radius"] ** 2) * sum(bridge.WEIGHTS)
    for arm, (path, row, gate, cost, pol, highwater) in calls:
        start = tick()
        row.update(score(path, exact, margin))
        if gate is not None:
            row.update(fresh_gate(x, a, n, row, gate))
            for key in ("ci", "co", "loss", "opt"):
                row["chosen_" + key] = fields[key + str(row["w"])]
        done = row["until"] == bridge.S and row["status"] == "complete" and cost <= BUDGET
        outcome = (
            "loss"
            if row["lower"] >= 0.01
            else "budget"
            if row["status"] == "budget" or cost > BUDGET
            else "unsupported"
            if not done
            else "pass"
            if row["upper"] < 0.01
            else "inconclusive"
        )
        record = dict(
            case=i,
            n=n,
            V=v,
            t=t,
            p=p,
            schedule=int(schedule),
            arm=arm,
            rep=rep,
            source=sha,
            policy=pol,
            input_hash=h,
            prep_s=prep,
            update_s=cost,
            total_s=cost + prep,
            margin=margin,
            outcome=outcome,
            **fields,
            **row,
            observer_s=obs + tick() - start,
            peak_solver_mib=highwater,
            peak_process_mib=rss(),
        )
        print(
            i,
            arm,
            row["backend"],
            round(fields["loss4"], 7),
            outcome,
            row["upper"],
            cost,
            rss(),
            flush=True,
        )
        yield record


def load_rows(path):
    if not path.exists():
        return []
    with gzip.open(path, "rt") as f:
        return list(csv.DictReader(f))


def collect(out, i, selected, rep):
    sha = manifest()
    cases_list = list(cases())
    if rep >= 0:
        assert i in paired() and selected in KEYS
    file = out / ("grid.csv.gz" if i is None else f"repeat-{i}-{rep}-{selected}.csv.gz")
    records = load_rows(file)
    assert all(r["source"] == sha for r in records)
    known = {(int(r["case"]), r["arm"]) for r in records}
    for j, case in enumerate(cases_list):
        if i is not None and i != j:
            continue
        names = [a for a in ([selected] if selected else arms(*case)) if (j, a) not in known]
        if not names:
            continue
        records.extend(evaluate(j, case, names, rep, sha))
        tmp = file.with_suffix(".tmp.gz")
        save(tmp, records)
        tmp.replace(file)


def repeat(out):
    for rep in range(3):
        for i in paired():
            for arm in KEYS if rep != 1 else KEYS[::-1]:
                subprocess.run(
                    [
                        sys.executable,
                        "-Bu",
                        "-m",
                        __package__ + ".run",
                        "one",
                        "--out",
                        str(out),
                        "--case",
                        str(i),
                        "--rep",
                        str(rep),
                        "--arm",
                        arm,
                    ],
                    check=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["grid", "pairs", "one"])
    p.add_argument("--out", type=Path, default=DATA)
    p.add_argument("--case", type=int)
    p.add_argument("--arm", choices=KEYS)
    p.add_argument("--rep", type=int, default=-1)
    args = p.parse_args()
    threading.Thread(target=watchdog, daemon=True).start()
    if args.mode == "pairs":
        repeat(args.out)
    else:
        collect(args.out, args.case, args.arm, args.rep)
