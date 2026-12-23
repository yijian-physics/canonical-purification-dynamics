"""Published trajectory schedule with a new observer and unchanged comparator calls."""

import argparse
import gzip
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from time import perf_counter as tick
from unittest.mock import patch


from ...context_corrected_lift import feedback, predict, solver
from ...adaptive_support_bond_lift import solver as original
from ...adaptive_support_bond_lift.trajectory import campaign as published
from ...context_corrected_lift.trajectory import campaign as sim
from ...cmi_loss_complexity.trajectory.campaign import (
    CASES,
    GUARD,
    DEADLINES,
    lift,
    core,
    sha,
    clocks,
    baths,
    watchdog,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data"
BASE = ("ranked", "adaptive")
PRIMARY = (*BASE, "joint")
FACTORIAL = ("predict", "drift")
CONTROLS = ("none", "instant")
CONTROL_CASE = 5
COLD = "cold"


def consumers(arm):
    if arm not in PRIMARY:
        return ()
    return tuple(other for other in PRIMARY if other != arm) + ((COLD,) if arm != "ranked" else ())


def jobs(stage):
    for phase in ("own", "swaps"):
        for i in range(len(CASES)):
            for producer in PRIMARY if i % 2 == 0 else PRIMARY[::-1]:
                for method in ("own",) if phase == "own" else consumers(producer):
                    baseline = producer in BASE and method in ("own", COLD, *BASE)
                    if (stage == "base" and baseline) or (stage == "joint" and not baseline):
                        yield i, producer, method
    if stage == "joint":
        for i in range(len(CASES)):
            for arm in FACTORIAL if i % 2 else FACTORIAL[::-1]:
                yield i, arm, "own"
    if stage == "controls":
        for arm in CONTROLS:
            yield CONTROL_CASE, arm, "own"


def identity(new):
    files = dict(
        driver=sha(Path(__file__).read_bytes()),
        baseline=sim.old.identity(),
        protocol=sha((ROOT / "PLAN.md").read_bytes()),
    )
    for module in (feedback, predict, solver, sim, original, published):
        files[module.__name__] = sha(Path(module.__file__).read_bytes())
    if new:
        from .. import solver as controller

        files["controller"] = sha(Path(controller.__file__).read_bytes())
        files["freeze"] = sha((ROOT.parent / "frozen.sha256").read_bytes())
    return files


def create(n, arm, y=None):
    if arm == "adaptive":
        return original.Adaptive(n, arm="joint", y=y)
    from ..solver import Lift

    return Lift(n, arm=arm, y=y)


def run(i, producer, method, cache):
    arm = producer if method in ("own", COLD) else method

    def ident(_):
        return identity(producer not in BASE or arm not in BASE)

    # In the published driver BASE excludes warm history, so only ranked belongs to it here.
    with (
        patch.object(sim, "create", create),
        patch.multiple(
            sim,
            identity=ident,
            clocks=clocks,
            BASE=("ranked",),
            PRIMARY=PRIMARY,
            lift_step=published.lift_step,
        ),
    ):
        return sim.trial(i, producer, method, cache)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("base", "joint", "controls"))
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--job", type=int)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    assert __debug__ and all(
        os.environ[k] == "1"
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS",
        )
    )
    if args.job is not None:
        threading.Thread(target=watchdog, daemon=True).start()
        i, producer, method = list(jobs(args.stage))[args.job]
        path = args.out / f"{i}-{producer}-{method}.json.gz"
        assert not path.exists()
        start = tick()
        result = run(i, producer, method, args.cache)
        result["wall"] = tick() - start
        payload = json.dumps(
            result, default=sim.output, allow_nan=False, separators=(",", ":")
        ).encode()
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(payload, compresslevel=6, mtime=0))
        tmp.replace(path)
        print(path.name, len(payload), result["seconds"], result["wall"], result["rss"], flush=True)
        return
    for index, (i, producer, method) in enumerate(jobs(args.stage)):
        if index % args.parts != args.shard:
            continue
        path = args.out / f"{i}-{producer}-{method}.json.gz"
        if not path.exists():
            subprocess.run(
                [
                    sys.executable,
                    "-Bu",
                    "-m",
                    __spec__.name,
                    args.stage,
                    str(args.cache),
                    "--out",
                    str(args.out),
                    "--job",
                    str(index),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
