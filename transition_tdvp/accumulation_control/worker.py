"""One isolated physical trajectory. No scoring or observer calls."""

from dataclasses import asdict
import time, sys, os
import numpy as np
from ..multilayer_scaling import worker as frozen
from ..multilayer_scaling.variants import budget
from .design import raw, snapshot, read, save, TEMP


def operation(j, name):
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    z = np.diag([1.0, -1.0])
    if name == "xx":
        return {j: x, j + 2: x}
    if name == "xz":
        return {j: x, j + 1: z}
    if name == "tx":
        return {j: (x + z) / np.sqrt(2), j + 1: x}
    raise ValueError(name)


def channel(op, q):
    j = min(op)
    u = np.ones((1, 1))
    for i in range(j, max(op) + 1):
        u = np.kron(u, op.get(i, np.eye(2)))
    return [np.sqrt(1 - q) * np.eye(len(u)), np.sqrt(q) * u]


def setup(y, m, M, opts):
    if m == "lift":
        state = frozen.convert(y, {**read(frozen.POLICY)["new"], **opts})
        assert (state.width, state.m, state.p.cap, state.adapt, state.carry) == (
            5,
            20,
            32,
            True,
            True,
        )
        return state, state.y.tensors
    if m == "local":
        from .lift import make

        state = make(y, M, **opts)
        return state, state.y.tensors
    if m == "projected":
        from .siip import Controller

        return Controller(M, **opts), y
    return frozen.solver.Policy(orbit=False, **(budget(M) if m == "depth" else opts)), y


def advance(m, state, y, event, remaining):
    ctrl = state if m in ("lift", "local") else None
    j, q = event["j"], event["q"]
    if j < 0:
        if m == "projected":
            state.rotated()
        return frozen.rotate(y, ctrl)
    op = operation(j, event["op"])
    if ctrl is not None:
        *_, lost = ctrl.channel(j, max(op) - j + 1, channel(op, q))
        return ctrl.y.tensors, dict(ctrl.history[-1], lost=lost, work=ctrl.work), "Local"
    u, flip = frozen.driver.exposure(q)
    assert not flip
    if m == "projected":
        steps, info = state.expose(y, op, u, seconds=remaining)
    else:
        steps, info = frozen.solver.expose(y, op, u, policy=state, seconds=remaining)
    info["exposures"] = [x for x, _ in steps]
    assert not info.get("orbit_allowed", False)
    if info["status"] == "complete":
        assert len(steps) == 2 and steps[-1][0] == u and info["backend"] == "midpoint"
        return steps[-1][1], info, info["backend"]
    return None, info, info.get("backend", "input")


def run(key, m, rep, position, spec):
    start = time.time_ns()
    y = frozen.load(spec["path"])
    digest = frozen.digest
    before = digest(y)
    assert before == spec["digest"]
    if m == "projected":
        from . import siip
    if m == "local":
        from . import lift
    (state, y), base = frozen.timed(lambda: setup(y, m, spec["M"], spec["opts"]))
    log = dict(
        key=key,
        method=m,
        rep=rep,
        position=position,
        input=before,
        entered=digest(y),
        setup=base,
        pid=os.getpid(),
        start_ns=start,
        opts=spec["opts"],
        M=spec["M"],
        threads={k: os.environ[k] for k in frozen.THREADS},
        stop="interrupted",
        calls=[],
    )
    if m in ("siip", "depth"):
        log["resolved"] = asdict(state)
    dest = raw(key, m, rep)
    wall, cpu = base["wall"], base["cpu"]
    if rep == 1:
        frozen.record(y, snapshot(key, m, 0))
    save(dest, log)
    for i, e in enumerate(spec["events"], 1):
        prev = digest(y)
        assert prev == (log["calls"][-1]["output"] if i > 1 else log["entered"])
        left = max(0, spec["limit"] - wall)
        (z, info, backend), cost = frozen.timed(lambda: advance(m, state, y, e, left))
        wall += cost["wall"]
        cpu += cost["cpu"]
        assert digest(y) == prev
        row = dict(
            event=i, **e, **cost, elapsed=wall, cpu_sum=cpu, input=prev, info=info, backend=backend
        )
        if m == "lift":
            row["mem_out"] = frozen.memory(state)
        log["calls"].append(row)
        if z is None or wall > spec["limit"] or not all(np.isfinite(a).all() for a in z):
            log["stop"] = (
                info["status"] if z is None else "budget" if wall > spec["limit"] else "nonfinite"
            )
            break
        y = z
        row.update(output=digest(y), bonds=frozen.bonds(y))
        if rep == 1:
            frozen.record(y, snapshot(key, m, i))
        if i % 5 == 0 or cost["wall"] > 0.6:
            save(dest, log)
    else:
        log["stop"] = "complete"
    log.update(end_ns=time.time_ns(), elapsed=wall, cpu_sum=cpu)
    save(dest, log)
    print(key, m, rep, len(log["calls"]), round(wall, 3), log["stop"], flush=True)


if __name__ == "__main__":
    frozen.initialize()
    k, m, r, p = sys.argv[1:]
    run(k, m, int(r), int(p), read(TEMP / "requests" / (k + "-" + m + ".json")))
