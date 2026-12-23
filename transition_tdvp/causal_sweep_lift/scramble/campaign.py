"""Replicate each published scramble and score signed checkpoint errors."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import threading
import numpy as np
from ...predictor_drift_lift.scramble import baseline as b, validate, observer
from ...predictor_drift_lift.scramble.baseline import old, obs, geom

HERE = Path(__file__).resolve().parent
JOBS = [*b.inventory(False), *b.inventory(True)]


def identity(stage):
    codes = validate.source()
    files = [Path(__file__), HERE / "PLAN.md"]
    if stage == "sweep":
        files += [HERE.parent / "solver.py", HERE.parent / "frozen.sha256"]
    for f in files:
        codes[str(f.relative_to(HERE.parents[2]))] = sha256(f.read_bytes()).hexdigest()
    return codes


def expected(stage, group, seed):
    if stage == "sweep":
        return ("sweep",)
    if group == "primary":
        return ("joint", "ranked")[:: (-1 if seed % 2 else 1)]
    return ("joint",)


def launch(folder, stage, i):
    inputs = JOBS[i]
    group, name, mode, seed = inputs
    prior = {}
    if stage == "sweep":
        from .candidate import solve

        prior = {r["d"]: r for r in old.read(old.destination("base", i, folder))}
    base = {}
    code = identity(stage)
    for f, d, ops, prep, err in b.frames(*inputs):
        h = raw_hash = old.digest(f.raw)
        file = b.cachepath(folder, *inputs, d)
        diff = 0.0
        if stage == "base" and f.n == 9:
            np.savez_compressed(file, *f.raw)
        elif stage == "sweep":
            if h != prior[d]["setup_digest"]:
                assert f.n == 9
                with np.load(file, allow_pickle=False) as z:
                    saved = [z[f"arr_{k}"] for k in range(len(f.raw))]
                diff = obs.distance(obs.tt(saved), obs.tt(f.raw))
                assert diff < 1e-10
                f.raw = saved
                h = old.digest(saved)
            assert h == prior[d]["setup_digest"] and prior[d]["ops"] == ops
        stamp = old.tick()
        o = obs.Observe(f, base)
        info = geom.initial(o) if stage == "base" else {}
        base.setdefault("raw", f.raw)
        info.update(
            raw_hash=raw_hash,
            fresh_conversion=err,
            delta=diff,
            detail=observer.check_conversion(f, o),
        )
        epsilon = err if stage == "base" else prior[d]["conversion"]
        margin = 2e-6 * len(f.x) + 2e-8 + epsilon
        common = f.observation + old.tick() - stamp
        rows = []
        for arm in expected(stage, group, seed):
            if arm == "joint":
                trial = validate.solve(arm, f.raw, f.j)
            elif arm == "ranked":
                trial = b.ref.trials(arm, f.raw, f.j)
            else:
                trial = solve(f.raw, f.j)
            rows.append(b.score(arm, trial, o, h, common if not rows else 0.0, prep, margin))
            del trial
        print(
            stage,
            i,
            *inputs,
            d,
            [(r["arm"], r["decision"], round(r["cost"], 3)) for r in rows],
            flush=True,
        )
        yield b.archive.record(*inputs, f, d, ops, prep, epsilon, h, o, rows, code, info)
        del o


if __name__ == "__main__":
    assert __debug__ and all(
        os.environ.get(k) == "1"
        for k in [
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ]
    )
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("stage", choices=("base", "sweep"))
    p.add_argument("--job", type=int)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--pack", action="store_true")
    args = p.parse_args()
    folder = args.folder
    folder.mkdir(exist_ok=True, parents=True)

    def dest(i):
        return old.destination(args.stage, i, folder)

    if args.pack:
        old.write(
            HERE / (args.stage + ".jsonl.gz"),
            (row for i in range(len(JOBS)) for row in old.read(dest(i))),
        )
    elif args.job is not None:
        threading.Thread(target=old.watchdog, daemon=True).start()
        assert not dest(args.job).exists()
        old.write(dest(args.job), launch(folder, args.stage, args.job))
    else:
        for i in range(len(JOBS)):
            if i % args.parts == args.shard and not dest(i).exists():
                subprocess.run(
                    [
                        sys.executable,
                        "-Bu",
                        "-m",
                        __spec__.name,
                        str(folder),
                        args.stage,
                        "--job",
                        str(i),
                    ],
                    check=True,
                )
