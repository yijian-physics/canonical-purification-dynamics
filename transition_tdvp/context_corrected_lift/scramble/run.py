"""Fresh, resumable paired Test B. Each worker handles one cluster or a single timing call."""

import argparse
import gzip
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys
import threading
import numpy as np

from ...cmi_loss_complexity.scramble.run import (
    LIMIT,
    local,
    Op,
    br,
    sources,
    watchdog,
    tick,
    rss,
    digest,
)
from ...cmi_loss_complexity.interior import run_ranked
from .observer import Observe, frames, jobs, FRESH

HERE = Path(__file__).resolve().parent
BASE = ("v2", "4/6", "6/8", "ranked")
NEW = ("single", "combined")


def trials(arm, y, j):
    if arm == "ranked":
        path, stats = run_ranked(y, j, LIMIT)
        return path, None, dict(arm=arm, cost=stats.pop("seconds"), **stats)
    if arm in NEW:
        from ..solver import Context
    start = tick()
    if arm in NEW:
        model = Context(len(y), y=y, mode=arm)
    else:
        p = local.Policy()
        if arm != "v2":
            w, r = map(int, arm.split("/"))
            p = replace(p, w=w, r=r, fixed=True)
        model = local.Adaptive(len(y), policy=p, y=y)
    setup = tick() - start
    left, w, g, cut = model.step(Op("mix", j, 2, br.A))
    elapsed = tick() - start
    stats = model.bill()
    entry = model.history[-1]
    path = [(0.0, y), (br.S, model.y.tensors)]
    return (
        path,
        g,
        dict(
            arm=arm,
            cost=elapsed,
            setup_s=setup,
            backend="unitary",
            status="complete",
            left=left,
            w=w,
            r=entry["chosen_r"],
            query_lo=entry["off"],
            query_r=entry["r"],
            residual=g.residual,
            entry=entry,
            bill=stats,
        ),
    )


def feasible(arm, n, mode):
    return arm != "6/8" or n not in (9, 11) or mode != "preserve"


def timing_jobs():
    for i, seed in enumerate(FRESH):
        for name, mode in (("early", "change"), ("extended", "preserve"), ("bridge_low", "change")):
            for depth in (0, 16) if i % 2 == 0 else (16, 0):
                order = ["v2", "combined", "ranked"]
                if (i + depth // 16) % 2:
                    order.reverse()
                for arm in order:
                    yield "fresh", name, mode, seed, depth, arm


def schedule(stage):
    if stage == "timing":
        yield from timing_jobs()
    else:
        for job in jobs():
            if stage != "baseline" or job[0] == "primary":
                yield (*job, None, None)


def source_keys(stage):
    identities = sources()
    for p in (
        HERE / "run.py",
        HERE / "observer.py",
        HERE / "PLAN.md",
        HERE.parents[1] / "cmi_loss_complexity/interior.py",
    ):
        identities[p.name] = sha256(p.read_bytes()).hexdigest()
    if stage != "baseline":
        for p in (HERE.parent / "solver.py", HERE.parent / "predict.py"):
            identities["context_" + p.name] = sha256(p.read_bytes()).hexdigest()
    return identities


def one(stage, group, name, mode, seed, depth, only):
    identities = source_keys(stage)
    base = {}
    for f, d, ops, prep, err in frames(name, mode, seed):
        if only and d != depth:
            continue
        t = tick()
        o = Observe(f, base)
        h = digest(f.raw)
        info = o.initial() if stage != "timing" else {}
        margin = 2e-6 * len(f.x) + 2e-8 + err
        n = len(f.raw)
        rows = []
        common = f.observation + tick() - t
        if only:
            arms = [only]
        else:
            order = BASE if stage == "baseline" else NEW if group == "primary" else BASE + NEW
            arms = [k for k in order if feasible(k, n, mode)]
            if not seed % 2:
                arms.reverse()
        for arm in arms:
            path, gate, r = trials(arm, f.raw, f.j)
            t = tick()
            assert digest(f.raw) == h
            steps = o.score(path)
            if gate and not only:
                r.update(o.fit(r, gate))
            upper = max(e for _, e in steps) + margin
            finished = steps[-1][0] == br.S and r["cost"] <= LIMIT and r["status"] == "complete"
            decision = (
                "budget"
                if not finished
                else "pass"
                if upper < 0.01
                else "loss"
                if upper - 2 * margin >= 0.01
                else "inconclusive"
            )
            rows.append(
                dict(
                    **r,
                    upper=upper,
                    steps=steps,
                    decision=decision,
                    final_digest=digest(path[-1][1]),
                    observer=common + tick() - t,
                    rss_mib=rss(),
                    total=prep + r["cost"],
                    retained=max(a.shape[-1] for a in path[-1][1]),
                )
            )
        print(
            group,
            name,
            mode,
            seed,
            d,
            [(r["arm"], r["decision"], round(r["cost"], 4)) for r in rows],
            flush=True,
        )
        yield dict(
            group=group,
            case=name,
            mode=mode,
            seed=seed,
            d=d,
            ops=ops,
            n=n,
            j=f.j,
            W=f.w,
            R=f.r,
            prep=prep,
            margin=margin,
            conversion=err,
            setup_digest=h,
            target_digest=digest(o.goal),
            source=identities,
            arms=rows,
            **info,
        )
        if only:
            break
        del o


def destination(stage, idx, path):
    return path / f"{stage}-{idx:03d}.jsonl.gz"


def write(path, records):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    with gzip.open(tmp, "wt", compresslevel=6) as out:
        for row in records:
            out.write(
                json.dumps(row, default=lambda x: x.item(), allow_nan=False, separators=(",", ":"))
                + "\n"
            )
    tmp.replace(path)


def read(path):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


def main():
    assert __debug__ and all(
        os.environ.get(key + "_NUM_THREADS") == "1" for key in ("OPENBLAS", "OMP", "MKL")
    )
    assert os.environ.get("VECLIB_MAXIMUM_THREADS") == "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("baseline", "frozen", "timing", "pack"))
    parser.add_argument("idx", type=int, nargs="?")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dest", type=Path, default=HERE)
    a = parser.parse_args()
    if a.stage == "pack":
        for stage in ("baseline", "frozen", "timing"):
            write(
                a.dest / f"{stage}.jsonl.gz",
                (
                    r
                    for i, _ in enumerate(schedule(stage))
                    for r in read(destination(stage, i, a.out))
                ),
            )
    elif a.idx is not None:
        threading.Thread(target=watchdog, daemon=True).start()
        write(destination(a.stage, a.idx, a.out), one(a.stage, *list(schedule(a.stage))[a.idx]))
    else:
        for i, _ in enumerate(schedule(a.stage)):
            if not destination(a.stage, i, a.out).is_file():
                subprocess.run(
                    [
                        sys.executable,
                        "-Bu",
                        "-m",
                        __package__ + ".run",
                        a.stage,
                        str(i),
                        "--out",
                        str(a.out),
                    ],
                    check=True,
                )


if __name__ == "__main__":
    main()
