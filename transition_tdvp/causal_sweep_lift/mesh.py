"""Independent prefix scoring and fixed-gate replay. No imports here from the solver side."""

from pathlib import Path
from time import perf_counter as tick
import json, os, sys, threading
import numpy as np
from ..predictor_drift_lift.mesh import CASES as ORIGINAL, m, act, sha
from ..predictor_drift_lift.replicate import save
from .solver import Lift, old, norm
from .cold import Previous
from .trajectory.schedules import ceiling

HERE = Path(__file__).resolve().parent
HOLD = [(1.25, 2.0), (2.35, 2.0), (3.55, 2.0), (4.4, 2.0), (2.15, 3.0), (3.35, 3.0)]
CASES = list(ORIGINAL) + [(7, v, t, 0.025) for v, t in HOLD] + [(5, 4.0, 2.0, 0.025)]
OPTIONS = {
    "previous": {},
    "sweep": {},
    "tiers": {"tight": False},
    "plain": {"iterations": 0},
    "nosteer": {"steer": False},
    "nocarry": {"carry": False},
    "short": {"horizon": 3},
}


def jobs():
    for i in range(18, 24):
        for arm in ["sweep", "previous", "tiers"] if i % 2 else ["previous", "sweep", "tiers"]:
            yield i, arm
    for arm in OPTIONS:
        yield 24, arm
        if arm not in ("previous", "sweep"):
            yield 2, arm
    for i in (3, 2, 1, 0, 17, 16, *range(4, 16)):
        yield i, "sweep"


def path(i, arm):
    return HERE / "paths" / f"{i}-{arm}.json.gz"


def mesh(i):
    n, v, t, h = CASES[i]
    if 18 <= i <= 24:
        assert ceiling(m.lift.strang(n, v, 1.0)) == h
    ts = [u for u in (0.001, 0.01, 0.2, 0.5, 1.0, 2.0) if u < t] if n == 7 or i == 24 else []
    return list(m.lift.grid(ts + [t], h))


def run(i, arm):
    n, v, t, h = CASES[i]
    start = tick()
    rho = x = live = replay = m.ref.rho(n, v, 0.0)
    error = np.zeros_like(x)
    stamp = tick()
    ctl = Previous(n) if arm == "previous" else Lift(n)
    for name, value in OPTIONS[arm].items():
        setattr(ctl, name, value)
    grid = mesh(i)
    cost = tick() - stamp
    rows = []
    for time, dt, anchor in grid:
        stamp = tick()
        ops = m.lift.strang(n, v, dt)
        cost += tick() - stamp
        for idx, op in enumerate(ops):
            stamp = tick()
            l, w, g, cut = ctl.step(op)
            sec = tick() - stamp
            cost += sec
            q = ctl.history[-1]
            mix = op.kind == "mix"
            b = m.exact_op(rho, op)
            z = m.ref.root(b) if mix else m.exact_op(x, op)
            inc = act(x, n, l, w, g) - z
            carried = act(error, n, l, w, g)
            error = carried + inc
            replay = act(replay, n, l, w, g)
            pre = act(live, n, l, w, g)
            live = m.matrix(ctl.y.tensors)
            row = dict(
                time=time,
                idx=idx,
                op=op.kind,
                j=op.j,
                d=op.width,
                arg=op.arg,
                seconds=sec,
                elapsed=cost,
                inc=norm(inc),
                cross=2 * np.vdot(carried, inc).real,
                uncut=norm(replay - z),
                transported=norm(error),
                recursion=norm(replay - z - error),
                pre=norm(pre - z),
                post=norm(live - z),
                gap=norm(live - replay),
                actual_cut=norm(live - pre),
                drift=abs(norm(live) - 1),
                new=max([1] + [c.shape[-1] for c in ctl.y.tensors[l : l + w - 1]]),
                meta=q,
            )
            if mix:
                geom = {}
                for width in sorted({4, w} | {a["w"] for a in q["queries"]}):
                    left = old.start(n, op.j, op.width, width)
                    ci, co, loss = m.loss(rho, b, n, {op.j, op.j + op.width - 1}, left, width)
                    best = m.optimum(m.unfold(x, n, left, width), m.unfold(z, n, left, width))
                    geom[str(width)] = [ci, co, loss, best]
                row["geometry"] = geom
            if idx == len(ops) - 1:
                true = m.ref.root(m.ref.rho(n, v, time))
                row.update(
                    continuous=norm(live - true),
                    splitting=norm(z - true),
                    uncut_continuous=norm(replay - true),
                )
            rho, x = b, z
            rows.append(row)
            if cost > 180:
                break
        if cost > 180:
            break
    return dict(
        case=i,
        arm=arm,
        params=CASES[i],
        seq=rows,
        bill=ctl.bill(),
        seconds=cost,
        observer=tick() - start - cost,
        rss=m.rss(),
        script=sha(__file__),
        policy=sha(HERE / "frozen.sha256"),
        stop=cost > 180,
    )


if __name__ == "__main__":
    assert __debug__ and all(
        os.environ[key] == "1"
        for key in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        )
    )
    threading.Thread(target=m.watchdog, daemon=True).start()
    shard, count = map(int, sys.argv[1:])
    (HERE / "paths").mkdir(exist_ok=True)
    for index, job in enumerate(jobs()):
        if index % count != shard or path(*job).exists():
            continue
        result = run(*job)
        save(path(*job), result)
        peak = max(max(x["post"], x.get("continuous", 0.0)) for x in result["seq"]) + 2e-6
        print(
            *job,
            round(result["seconds"], 2),
            round(result["observer"], 2),
            round(peak, 7),
            result["stop"],
            flush=True,
        )
