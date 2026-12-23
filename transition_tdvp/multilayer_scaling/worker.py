"""One fresh process. Only physical cores, a channel schedule and numerical options."""

from dataclasses import asdict
import os, sys, time
import numpy as np
from .config import TEMP, OUT, read, save, snap, rawlog
from ..unified_four_regimes.run import (
    convert,
    Local,
    POLICY,
    solver,
    driver,
    memory,
    timed,
    digest,
    initialize,
    THREADS,
    support,
    kraus,
)


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return [z[k] for k in z.files]


def rotate(y, state):
    u = np.diag(np.exp([-1j * np.pi / 8, 1j * np.pi / 8]))
    if state is not None:
        start = len(state.history)
        for j in range(0, len(y), 2):
            state.coherent(j, 1, u)
        return state.y.tensors, dict(gates=state.history[start:]), "Local.coherent"
    pair = np.kron(u, u.conj())
    return [pair @ a if j % 2 == 0 else a for j, a in enumerate(y)], {}, "paired"


def bonds(y):
    return [x.shape[-1] for x in y[:-1]]


def record(y, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.with_suffix(".tmp").open("wb") as f:
        np.savez(f, *y)
    p.with_suffix(".tmp").replace(p)


def run(key, m, r, position, spec):
    init = time.time_ns()
    lift = m == "lift"
    p = OUT / "inputs" / (spec["source"] + ".npz")
    y = load(p)
    before = digest(y)
    assert before == read(p.with_suffix(".json"))["hash"]
    opt = {**read(POLICY)["new"], **spec["opts"]} if lift else spec["opts"]

    def setup():
        if lift:
            a = convert(y, opt)
            return a, a.y.tensors
        return solver.Policy(orbit=False, **opt), y

    (state, y), setup_cost = timed(setup)
    ctrl = state if lift else None
    if lift and not spec["opts"]:
        assert type(state) is Local and (
            state.width,
            state.p.cap,
            state.m,
            state.adapt,
            state.carry,
            state.p.cut,
            state.eps,
            state.small,
            state.reg,
        ) == (5, 32, 20, True, True, 3.0e-5, 3.0e-5, 4.0e-5, 1.0e-8)
    elapsed, cpu = setup_cost["wall"], setup_cost["cpu"]
    calls = []
    log = dict(
        key=key,
        method=m,
        rep=r,
        position=position,
        pid=os.getpid(),
        start_ns=init,
        threads={k: os.environ[k] for k in THREADS},
        input=before,
        entered=digest(y),
        options=opt if lift else asdict(state),
        setup=setup_cost,
        calls=calls,
        stop="interrupted",
    )
    path = rawlog(key, m, r)
    if r == 1:
        record(y, snap(key, m, 0))
    save(path, log)
    q = spec["q"]
    for i, event in enumerate(spec["events"], 1):
        j = event["j"]
        previous = digest(y)
        assert previous == (calls[-1]["output"] if calls else log["entered"])
        mem = memory(ctrl)

        def advance():
            if j < 0:
                return rotate(y, ctrl)
            if lift:
                *_, lost = ctrl.channel(j, 3, kraus(q))
                return ctrl.y.tensors, dict(ctrl.history[-1], lost=lost, work=ctrl.work), "Local"
            end, flip = driver.exposure(q)
            assert not flip
            steps, info = solver.expose(
                y, support(j), end, policy=state, seconds=max(0.0, spec["limit"] - elapsed)
            )
            info["exposures"] = [x for x, _ in steps]
            assert not info["orbit_allowed"]
            assert info["backend"] == "midpoint" or (
                info["status"] != "complete" and info["backend"] == "input"
            )
            assert steps[0][0] == 0 and steps[0][1] is y
            if info["status"] == "complete":
                assert len(steps) == 2 and steps[-1][0] == end
                return steps[-1][1], info, info["backend"]
            return None, info, info["backend"]

        (z, info, backend), cost = timed(advance)
        elapsed += cost["wall"]
        cpu += cost["cpu"]
        call = dict(
            event=i,
            **event,
            **cost,
            elapsed=elapsed,
            cpu_sum=cpu,
            input=previous,
            mem_in=mem,
            mem_out=memory(ctrl),
            info=info,
            backend=backend,
        )
        calls.append(call)
        assert digest(y) == previous
        if z is None or elapsed > spec["limit"] or not all(np.all(np.isfinite(a)) for a in z):
            log["stop"] = (
                info["status"]
                if z is None
                else "budget"
                if elapsed > spec["limit"]
                else "nonfinite"
            )
            break
        y = z
        call.update(output=digest(y), bonds=bonds(y))
        if r == 1:
            record(y, snap(key, m, i))
        if i % 5 == 0 or cost["wall"] > 0.7:
            save(path, log)
    else:
        log["stop"] = "complete"
    log.update(end_ns=time.time_ns(), elapsed=elapsed, cpu_sum=cpu)
    save(path, log)
    print(key, m, r, len(calls), round(elapsed, 3), log["stop"], flush=True)


if __name__ == "__main__":
    initialize()
    key, m, r, pos = sys.argv[1:]
    run(key, m, int(r), int(pos), read(TEMP / "requests" / (key + "-" + m + ".json")))
