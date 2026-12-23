"""Separate solver and observer clocks for continuous S-II-P and independent baths."""

from pathlib import Path
from time import perf_counter as tick, process_time as cpu
from dataclasses import asdict
import sys, gzip, json, hashlib, threading, os
import numpy as np

from ...compact_siip import ranked
from ...dynamical_markov import model
from ...adaptive_spatial_siip import crossing as protocol, crossing_reference as ref
from ...rank_controlled_siip import reference as bound
from ...adaptive_local_lift.ranked_runs import dense13

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE.parent / "matrix.json").read_text())
assert PLAN["B"] == model.TIMES
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def observe(y, v, t, k, u, det, finish, theta):
    n = len(y)
    if theta:
        a = np.diag(np.exp(0.5j * theta * np.array([1, -1])))
        y = [np.kron(a, a.conj()) @ b for b in y]
    if n <= 9:
        a = ref.matrix(y)
        g = ref.physical_prefix(n, v, t, k, u, det, finish)
        return float(np.linalg.norm(a - g)), 0.0, "direct"
    if v == 0:
        g = (
            ref.prefix_root(n, t)
            if k < 0
            else ref.prefix_root(n, t, k + 1)
            if finish
            else ref.prefix_root(n, t, k, u, det)
        )
        return float(ref.chain_distance(y, g)), 0.0, "bond4"
    if v == 0.5:
        done = max(0, k + int(finish))
        p = 0.0 if k < 0 or finish else -0.5 * np.expm1(-2 * u)
        if n <= 13:
            g, d = bound.dense_target(n // 2, t, done, p) if n < 13 else dense13.target(t, done, p)
            return float(ref.chain_distance(y, g)), float(d), "Taylor"
        if t <= bound.MATCH:
            g, d = bound.target(n, t, done, p)
            return float(ref.chain_distance(y, g)), float(d), "short"
        if n == 17 and 0.04 < t <= 0.2 and k < 0:
            g, d = bound.target(n, t)
            return float(ref.chain_distance(y, g)), float(d), "Taylor-TT"
    if k < 0:
        g, d = ref.strang(n, v, t)
        return float(ref.chain_distance(y, g)), float(d - ref.GUARD), "Strang"
    return None, None, "missing"


def ops(n, v, theta):
    h, l = model.terms(n, v)
    if theta:
        a = np.diag(np.exp(-0.5j * theta * np.array([1, -1])))
        h, l = [
            [(c, {j: a @ b @ a.conj().T for j, b in g.items()}) for c, g in items]
            for items in [h, l]
        ]
    return h, l


def profile(arm):
    if arm == "base":
        return ranked, ranked.Policy()
    from . import tune

    return tune, tune.policy(arm)


def cost(info, wall, processor, k=-1, clock=0.0):
    out = protocol.scalar(info)
    details = info.get("details", [])
    out.update(
        wall=wall,
        cpu=processor,
        k=k,
        clock=clock,
        rss=protocol.rss(),
        details=[
            {
                i: d[i]
                for i in (
                    "method",
                    "rel",
                    "source_norm",
                    "iterations",
                    "velocity",
                    "work",
                    "active",
                    "rtol",
                    "ranks",
                    "negative",
                )
                if i in d
            }
            for d in details
        ],
    )
    return out


def measure(n, v, study="A", arm="base", limit=180, theta=0.0, until=None):
    solver, policy = profile(arm)
    clocks = [0.0, *PLAN[study]]
    if until:
        clocks = [t for t in clocks if t < until] + [until]
    a, b = tick(), cpu()
    h, l = ops(n, v, theta)
    states, info = solver.evolve(
        None,
        clocks,
        model.generator(n, h, l),
        policy=policy,
        strings=(h, l),
        seconds=limit - (tick() - a),
    )
    spent = tick() - a
    logs = [cost(info, spent, cpu() - b)]
    events = []
    outcome = info["status"]
    obs = 0.0

    def record(t, y, k=-1, u=0.0, det=False, finish=False):
        nonlocal obs
        if obs >= 420:
            return "observer"
        a = tick()
        e, d, kind = observe(y, v, t, k, u, det, finish, theta)
        obs += tick() - a
        row = dict(
            t=t,
            k=k,
            u=u,
            det=det,
            finish=finish,
            common=bool(t in clocks and (k < 0 or finish)),
            raw=e,
            radius=d,
            upper=e + d + ref.GUARD if e is not None else None,
            quality=kind,
            obs=obs,
            bond=max(b.shape[-1] for b in y),
            storage=sum(b.nbytes for b in y),
            ranks=[b.shape[-1] for b in y[:-1]],
        )
        events.append(row)
        if obs >= 420:
            return "observer"
        if e is not None and e - d - ref.GUARD >= 0.01:
            return "loss"
        return None

    failure = None
    for t, y in states:
        failure = record(t, y)
        if failure:
            break
    if failure:
        outcome = failure
    if outcome == "complete" and study == "B":
        for t, y in states:
            if t == 0 or t not in clocks:
                continue
            a, b = tick(), cpu()
            z = [c.copy() for c in y]
            stop, det = protocol.exposure(t, 20.0)
            assert t != model.TC or -0.5 * np.expm1(-2 * stop) == 0.5
            for k, j in enumerate(range(0, n - 1, 2)):
                op = {j: l[0][1][0], j + 2: l[0][1][0]}
                path, info = solver.expose(
                    z, op, stop, policy=policy, seconds=max(0.0, limit - spent - (tick() - a))
                )
                z = path[-1][1]
                outcome = info["status"]
                if det and outcome == "complete":
                    z = protocol.flip(z, op)
                wall = tick() - a
                logs.append(cost(info, wall, cpu() - b, k, t))
                spent += wall
                for idx, (u, r) in enumerate(path[1:], 1):
                    failure = record(
                        t,
                        r,
                        k,
                        u,
                        False,
                        bool(not det and idx == len(path) - 1 and outcome == "complete"),
                    )
                    if failure:
                        break
                if not failure and outcome == "complete" and det:
                    failure = record(t, z, k, stop, True, True)
                if failure:
                    outcome = failure
                if spent >= limit:
                    outcome = "budget"
                if outcome != "complete":
                    break
                a, b = tick(), cpu()
            if outcome != "complete":
                break
    if spent > limit and outcome == "complete":
        outcome = "budget"
    peak = max([x["upper"] or 0 for x in events], default=None)
    common = max([x["upper"] or 0 for x in events if x["common"]], default=None)
    if outcome == "complete" and (
        not events or peak >= 0.01 or any(x["raw"] is None for x in events)
    ):
        outcome = "inconclusive"
    return dict(
        n=n,
        V=v,
        study=study,
        arm=arm,
        theta=theta,
        clocks=clocks,
        limit=limit,
        policy=asdict(policy),
        status=outcome,
        peak=peak,
        common=common,
        wall=spent,
        cpu=sum(i["cpu"] for i in logs),
        observer=obs,
        rss=protocol.rss(),
        logs=logs,
        events=events,
    )


def watch():
    while True:
        if protocol.rss() > 2048:
            print("RSS LIMIT", flush=True)
            os._exit(77)
        threading.Event().wait(0.12)


def check():
    for key in [
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
    ]:
        assert os.getenv(key) == "1"
    threading.Thread(target=watch, daemon=True).start()


def run(name, spec):
    dest = HERE / (name + ".json.gz")
    assert not dest.exists()
    dest.parent.mkdir(exist_ok=True, parents=True)
    print(name, spec, flush=True)
    obj = measure(**spec)
    obj["spec"] = spec
    obj["hashes"] = {
        k: sha(HERE / k) for k in ["driver.py"] + ([] if obj["arm"] == "base" else ["tune.py"])
    }
    with dest.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(obj, allow_nan=False, default=lambda x: x.item()).encode(), mtime=0
            )
        )
    print(
        name,
        *[obj[k] for k in ("status", "wall", "peak", "observer", "rss")],
        len(obj["events"]),
        obj["events"][-1]["t"],
        obj["events"][-1]["k"],
        flush=True,
    )


if __name__ == "__main__":
    check()
    run(sys.argv[1], json.loads(sys.argv[2]))
