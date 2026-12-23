"""Repeated physical segment evolution with separately graded one-site refresh channels."""

from .driver import tick, cpu, profile, ops, HERE, PLAN, check, sha, model, ref, protocol, asdict
from ..physical import direct
from ..physical.measure import root
import sys, json, gzip
import numpy as np


def measure(n, v, arm="base", limit=180, theta=0.0, until=2.0):
    solver, policy = profile(arm)
    clocks = [t for t in PLAN["A"] if t < until] + [until]
    start, proc = tick(), cpu()
    h, l = ops(n, v, theta)
    x = l[0][1][0]
    z = model.Z
    generator = list(model.generator(n, h, l))
    y = [np.array([1.0, 0.0, 0.0, 0.0]).reshape(1, 4, 1) for _ in range(n)]
    spent, processor = tick() - start, cpu() - proc
    events, logs = [], []
    obs = 0.0
    rho = None
    if n <= 9:
        rho = np.zeros((2**n, 2**n), complex)
        rho[0, 0] = 1

    def score(states, t0, t, op, finish, idx):
        nonlocal obs
        start = tick()
        u, yy = states
        error = None
        if rho is not None:
            if op:
                exposure = op.arg if finish else -0.5 * np.expm1(-2 * u)
                target = direct.apply(rho, direct.Op(op.kind, op.j, 1, exposure))
            else:
                target = direct.segment(rho, v, u)
            if theta:
                a = np.diag(np.exp(0.5j * theta * np.array([1, -1])))
                yy = [np.kron(a, a.conj()) @ b for b in yy]
            error = float(np.linalg.norm(ref.matrix(yy) - root(target)))
        obs += tick() - start
        events.append(
            dict(
                t=t,
                u=u,
                finish=finish,
                idx=idx,
                op=op.kind if op else "spin",
                site=op.j if op else -1,
                common=bool(
                    finish and t in clocks and op and op.kind == "znoise" and op.j == n - 1
                ),
                raw=error,
                upper=error + ref.GUARD if error is not None else None,
                obs=obs,
                bond=max(b.shape[-1] for b in yy),
                storage=sum(b.nbytes for b in yy),
                elapsed=spent,
            )
        )
        if obs >= 420:
            return "observer"
        if error is not None and error - ref.GUARD >= 0.01:
            return "loss"
        return None

    outcome = "complete"
    t0 = 0.0
    for t, dt, _ in [(0.0, 0.0, True), *direct.grid(clocks, 0.025)]:
        stages = (
            direct.initialize(n, True)
            if not t
            else [None, *direct.schedule(n, v, dt, True)[-2 * n :]]
        )
        for op in stages:
            a, b = tick(), cpu()
            if op:
                path, info = solver.expose(
                    y,
                    {op.j: x if op.kind == "xnoise" else z},
                    -0.5 * np.log1p(-2 * op.arg),
                    policy=policy,
                    seconds=limit - spent,
                )
            else:
                path, info = solver.evolve(
                    y, [0.0, dt], generator, policy=policy, seconds=limit - spent
                )
            y = path[-1][1]
            wall = tick() - a
            processor += cpu() - b
            spent += wall
            logs.append(
                {
                    **protocol.scalar(info),
                    "t": t,
                    "op": op.kind if op else "spin",
                    "wall": wall,
                    "rss": protocol.rss(),
                }
            )
            outcome = info["status"]
            for i, step in enumerate(path[1:], 1):
                finish = i == len(path) - 1 and outcome == "complete"
                fail = score(step, t0, t, op, finish, len(logs) - 1)
                if fail:
                    outcome = fail
                    break
            if spent >= limit:
                outcome = "budget"
            if outcome != "complete":
                break
            if rho is not None:
                a = tick()
                rho = direct.apply(rho, op) if op else direct.segment(rho, v, dt)
                obs += tick() - a
        print(
            arm,
            n,
            v,
            t,
            round(spent, 2),
            round(obs, 2),
            max(b.shape[-1] for b in y),
            len(events),
            max([r["upper"] or 0 for r in events], default=0),
            outcome,
            flush=True,
        )
        if outcome != "complete":
            break
        t0 = t
    peak = max([r["upper"] or 0 for r in events], default=0) if rho is not None else None
    common = max([r["upper"] or 0 for r in events if r["common"]], default=None)
    if outcome == "complete" and (peak is None or peak >= 0.01):
        outcome = "inconclusive"
    return dict(
        n=n,
        V=v,
        study="screen",
        arm=arm,
        theta=theta,
        clocks=clocks,
        limit=limit,
        policy=asdict(policy),
        status=outcome,
        peak=peak,
        common=common,
        wall=spent,
        cpu=processor,
        observer=obs,
        rss=protocol.rss(),
        logs=logs,
        events=events,
    )


if __name__ == "__main__":
    check()
    dest = HERE / (sys.argv[1] + ".json.gz")
    assert not dest.exists()
    dest.parent.mkdir(exist_ok=True, parents=True)
    spec = json.loads(sys.argv[2])
    obj = measure(**spec)
    obj["spec"] = spec
    obj["hashes"] = {
        k: sha(HERE / k)
        for k in ["screen.py", "driver.py"] + ([] if obj["arm"] == "base" else ["tune.py"])
    }
    with dest.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(obj, allow_nan=False, default=lambda x: x.item()).encode(), mtime=0
            )
        )
    print(
        dest.name,
        *[obj[k] for k in ("status", "wall", "peak", "observer", "rss")],
        len(obj["events"]),
        flush=True,
    )
