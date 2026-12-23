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

import numpy as np

from ...context_corrected_lift import feedback, predict, solver
from ...context_corrected_lift.trajectory import campaign as sim
from ...cmi_loss_complexity.trajectory.campaign import (
    CASES,
    GUARD,
    DEADLINES,
    Q,
    lift,
    ref,
    exact_op,
    unfold,
    core,
    measure,
    diagnostics,
    matrix,
    rss,
    sha,
    clocks,
    baths,
    watchdog,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data"
BASE = ("ranked", "46")
PRIMARY = (*BASE, "joint")
CONTROLS = ("width", "rank", "44", "66", "68", "wide", "trigger")
CONTROL_CASE = 4
COLD = "cold"
norm = np.linalg.norm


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
    if stage == "controls":
        for arm in CONTROLS:
            yield CONTROL_CASE, arm, "own"


def identity(new):
    files = dict(
        driver=sha(Path(__file__).read_bytes()),
        baseline=sim.old.identity(),
        protocol=sha((ROOT / "PLAN.md").read_bytes()),
    )
    for module in (feedback, predict, solver, sim):
        files[module.__name__] = sha(Path(module.__file__).read_bytes())
    if new:
        from .. import solver as adaptive

        files["controller"] = sha(Path(adaptive.__file__).read_bytes())
    return files


def create(n, arm, y=None):
    if arm == "46":
        return feedback.Revised(n, y=y, mode="combined")
    from ..solver import Adaptive

    return Adaptive(n, arm=arm, y=y)


def lift_step(run, op, a, x, idx, initial=None):
    start = tick()
    before = matrix(run.y.tensors)
    previous = [c.shape[-1] for c in run.y.tensors]
    pre = tick() - start
    st = tick()
    left, w, g, cut = run.step(op)
    seconds = tick() - st
    start = tick()
    b = exact_op(a, op)
    z = ref.root(b) if op.kind == "mix" else exact_op(x, op)
    meta = run.history[-1]
    after = run.bill()
    n = run.n
    X, T, Y = [unfold(u, n, left, w) for u in (x, z, before)]
    UY = g.act(Y[None])[0]
    result = matrix(run.y.tensors)
    incoming = before @ before.conj().T if initial is None else initial
    target = ref.root(exact_op(incoming, op))
    row = dict(
        idx=idx,
        op=op.kind,
        j=op.j,
        d=op.width,
        arg=op.arg,
        backend="gate",
        seconds=seconds,
        **measure(run.y.tensors, z),
        left=left,
        w=w,
        cut=cut,
        displacement=meta["displacement"],
        defect=meta["defect"],
        depth=after["depth"],
        work_rank=after["work_bond"],
        bill=after,
        meta=meta,
        history=len(run.history),
        incoming_rank=max(previous),
        exterior_rank=max(previous[:left] + previous[left + w - 1 :]),
        split_rank=max([c.shape[-1] for c in run.y.tensors[left : left + w - 1]] + [1]),
        actual=norm(g.act(X[None])[0] - T),
        before_cut=norm(UY - T),
        cut_distance=norm(UY - unfold(result, n, left, w)),
        before=norm(before - x),
        incremental=norm(result - target),
        pre_incremental=norm(UY - unfold(target, n, left, w)),
    )
    if op.kind == "mix":
        row.update(diagnostics(a, b, x, z, op))
        assert w in (4, 6) and core.geometry(n, op.j, op.width, w, w)[0] == left
        # Both geometries are scored even for rejected proposals.
        row.update(
            {
                k: row[f"{s}{w}"]
                for k, s in zip(["inc", "out", "loss", "best"], ["in", "out", "loss", "best"])
            }
        )
        row.update(
            off=meta["off"],
            r=meta["r"],
            queries=meta["queries"],
            picked=meta["chosen_r"],
            feedback=meta["feedback"],
        )
    row["observer_s"] = pre + tick() - start
    return row, b, z


def run(i, producer, method, cache):
    arm = producer if method in ("own", COLD) else method

    def ident(_):
        return identity(producer not in BASE or arm not in BASE)

    def times(v):
        return clocks(v)[:3] if producer in CONTROLS else clocks(v)

    # In the published driver BASE excludes warm history, so only ranked belongs to it here.
    with (
        patch.object(sim, "create", create),
        patch.multiple(
            sim,
            identity=ident,
            clocks=times,
            BASE=("ranked",),
            PRIMARY=PRIMARY,
            lift_step=lift_step,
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
