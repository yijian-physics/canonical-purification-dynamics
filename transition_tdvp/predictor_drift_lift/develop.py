"""Exploratory matched spin sweeps, separate from frozen first attempts."""

import json, sys, threading
from time import perf_counter as now
from .solver import Lift, norm
from .replicate import pub, HERE

m = pub.m


def run(
    i, arm="joint", geometry="66", alpha=0.7, balance=1.0, strength=1.4, carried=1.0, instant=1.0
):
    rec = locals().copy()
    n, v, t, h = pub.CASES[i]
    ctl = Lift(n, arm, geometry=geometry)
    for key in ["alpha", "balance", "strength", "carried", "instant"]:
        setattr(ctl, key, rec[key])
    start = now()
    for time, dt, _ in pub.mesh(i):
        for op in m.lift.strang(n, v, dt):
            ctl.step(op)
    wall = now() - start
    y = m.matrix(ctl.y.tensors)
    z = m.ref.root(m.ref.rho(n, v, t))
    return dict(
        **rec,
        seconds=wall,
        error=norm(y - z),
        accept=ctl.bill()["feedback_accept"],
        rss=m.rss(),
        discard=ctl.bill()["discard"],
    )


def jobs(i):
    for arm in ["baseline", "predict", "none", "drift", "instant", "joint"]:
        yield dict(i=i, arm=arm)
    for a, b in [(1.0, 0.0), (0.7, 0.0), (0.0, 1.0), (1.0, 1.0), (0.7, 1.7)]:
        yield dict(i=i, arm="predict", alpha=a, balance=b)
    for s, c, k in [
        (1.0, 1.0, 0.0),
        (1.0, 1.0, 1.0),
        (2.0, 1.0, 1.0),
        (1.0, 2.0, 1.0),
        (1.0, 1.0, 2.0),
        (1.0, 0.0, 1.6),
    ]:
        yield dict(i=i, strength=s, carried=c, instant=k)


def replay(mode):
    from . import initial, prototype, solver

    global Lift
    Lift = {"calibration-4": initial.Lift, "boundary": prototype.Lift, "finalcheck": solver.Lift}[
        mode
    ]
    for line in (HERE / (mode + ".jsonl")).read_text().splitlines():
        args = json.loads(line)
        yield run(
            **{
                k: args[k]
                for k in (
                    "i",
                    "arm",
                    "geometry",
                    "alpha",
                    "balance",
                    "strength",
                    "carried",
                    "instant",
                )
            }
        )


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    for mode in sys.argv[1:]:
        for r in replay(mode):
            print(json.dumps(r), flush=True)
