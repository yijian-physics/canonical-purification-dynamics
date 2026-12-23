"""External split schedule and own-branch replay. Never expose reference data to a solver."""

import gzip
import json
import os
import sys
import subprocess
import threading
from pathlib import Path
from time import perf_counter as tick
from types import SimpleNamespace
from unittest.mock import patch
from ...predictor_drift_lift.trajectory import campaign as old
from .baseline import DATA, HERE

sim = old.sim
REFINED = "joint_refined"


def ceiling(ops):
    largest = max((abs(op.arg) for op in ops if op.kind != "mix"), default=0.0)
    return min(0.025, 0.25 / largest) if largest else 0.025


def setup(n, v, refined):
    start = tick()
    h = ceiling(old.lift.strang(n, v, 1.0)) if refined else 0.05
    return h, tick() - start


def identity():
    return dict(
        published=old.identity(True),
        protocol=old.sha((HERE / "PLAN.md").read_bytes()),
        schedule=old.sha(Path(__file__).read_bytes()),
    )


def run(i, arm, cache, make, ident, step):
    n, v = old.CASES[i]
    h, fee = setup(n, v, arm.endswith("_refined"))

    def grid(times, _):
        return old.lift.grid(times, h)

    ops = SimpleNamespace(grid=grid, strang=old.lift.strang, Op=old.lift.Op)
    with (
        patch.object(sim, "create", make),
        patch.multiple(
            sim, identity=lambda _: ident(), lift=ops, BASE=("ranked",), PRIMARY=(), lift_step=step
        ),
    ):
        job = sim.trial(i, arm, "own", cache)
    # The initial external rate/mesh selection is charged once per preparation.
    job.update(ceiling=h, mesh_s=fee)
    job["seconds"] += fee
    for r in job["A"]:
        r["elapsed"] += fee
    for b in job["branches"]:
        if "at" in b:
            b["at"] += fee
    return job


def collect(cache, dest, arm, i, trial, module):
    dest.mkdir(parents=True, exist_ok=True)
    assert __debug__ and all(
        os.environ[k] == "1"
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        )
    )

    def name(k):
        return dest / f"{k}-{arm}-own.json.gz"

    if i is None:
        for k in range(len(old.CASES)):
            if not name(k).exists():
                subprocess.run(
                    [sys.executable, "-Bu", "-m", module, str(cache), str(dest), arm, str(k)],
                    check=True,
                )
        return
    assert not name(i).exists()
    threading.Thread(target=old.watchdog, daemon=True).start()
    start = tick()
    job = trial(i, arm, cache)
    job["wall"] = tick() - start
    data = json.dumps(job, default=sim.output, separators=(",", ":"), allow_nan=False).encode()
    tmp = name(i).with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))
    tmp.replace(name(i))
    print(name(i).name, len(data), job["seconds"], job["wall"], job["rss"], flush=True)


def trial(i, arm, cache):
    def make(n, _, y=None):
        return old.create(n, "joint", y)

    return run(i, arm, cache, make, identity, old.published.lift_step)


if __name__ == "__main__":
    _, cache, dest, arm, *extra = sys.argv
    assert arm == REFINED
    collect(Path(cache), Path(dest), arm, int(extra[0]) if extra else None, trial, __spec__.name)
