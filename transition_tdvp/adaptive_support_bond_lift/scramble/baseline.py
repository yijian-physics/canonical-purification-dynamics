"""Fresh comparators for the published cluster inventory. Workspace and cut guards stay unchanged."""

import argparse
import os
import subprocess
import sys
import threading
from pathlib import Path
from hashlib import sha256
import numpy as np

from ...context_corrected_lift.feedback import Revised
from ...context_corrected_lift.scramble import run as old, observer as obs

HERE = Path(__file__).resolve().parent
BASE = ("46", "ranked")


def inventory():
    for group, name, mode, seed in obs.jobs():
        if group == "primary" or name == "interacting" or group == "swap":
            yield ("repeat" if name == "interacting" else group), name, mode, seed


def source():
    result = old.source_keys("frozen")
    for p in (HERE / "baseline.py", HERE.parents[1] / "context_corrected_lift/feedback.py"):
        result[str(p.relative_to(HERE.parents[2]))] = sha256(p.read_bytes()).hexdigest()
    return result


def trials(arm, raw, j):
    if arm == "ranked":
        return old.trials(arm, raw, j)
    assert arm == "46"
    start = old.tick()
    y = Revised(len(raw), y=raw, mode="combined")
    setup = old.tick() - start
    left, w, g, cut = y.step(old.Op("mix", j, 2, old.br.A))
    elapsed = old.tick() - start
    e = y.history[-1]
    return (
        [(0.0, raw), (old.br.S, y.y.tensors)],
        g,
        dict(
            arm=arm,
            cost=elapsed,
            setup_s=setup,
            backend="unitary",
            status="complete",
            left=left,
            w=w,
            r=e["chosen_r"],
            query_lo=e["off"],
            query_r=e["r"],
            entry=e,
            bill=y.bill(),
            residual=g.residual,
            split_rank=max(c.shape[2] for c in y.y.tensors[left : left + w - 1]),
        ),
    )


def result(r, path, o, h, prep, margin, stamp, obs_s):
    assert old.digest(o.f.raw) == h
    steps = o.score(path)
    peak = max(e for u, e in steps) + margin
    complete = steps[-1][0] == old.br.S and r["cost"] <= old.LIMIT and r["status"] == "complete"
    decision = (
        ("pass" if peak < 0.01 else "loss" if peak - 2 * margin >= 0.01 else "inconclusive")
        if complete
        else ("budget" if r["status"] in ("complete", "budget") else r["status"])
    )
    return dict(
        **r,
        upper=peak,
        steps=steps,
        decision=decision,
        final_digest=old.digest(path[-1][1]),
        observer=obs_s + old.tick() - stamp,
        rss_mib=old.rss(),
        total=prep + r["cost"],
        retained=max(a.shape[2] for a in path[-1][1]),
    )


def record(group, name, mode, seed, f, d, ops, prep, err, h, o, rows, identity, info):
    return dict(
        group=group,
        case=name,
        mode=mode,
        seed=seed,
        d=d,
        ops=ops,
        n=len(f.raw),
        j=f.j,
        W=f.w,
        R=f.r,
        prep=prep,
        margin=2e-6 * len(f.x) + 2e-8 + err,
        conversion=err,
        setup_digest=h,
        target_digest=old.digest(o.goal),
        source=identity,
        arms=rows,
        **info,
    )


def launch(group, name, mode, seed):
    init = {}
    identity = source()
    for f, d, ops, prep, err in obs.frames(name, mode, seed):
        start = old.tick()
        o = obs.Observe(f, init)
        info = o.initial()
        h = old.digest(f.raw)
        margin = 2e-6 * len(f.x) + 2e-8 + err
        common = f.observation + old.tick() - start
        rows = []
        for arm in BASE[:: (-1 if seed % 2 else 1)]:
            path, g, r = trials(arm, f.raw, f.j)
            stamp = old.tick()
            if g is not None:
                r.update(o.fit(r, g))
            rows.append(result(r, path, o, h, prep, margin, stamp, common))
        print(
            group,
            name,
            mode,
            seed,
            d,
            [(b["arm"], b["decision"], round(b["cost"], 4)) for b in rows],
            flush=True,
        )
        yield record(group, name, mode, seed, f, d, ops, prep, err, h, o, rows, identity, info)


def main():
    assert all(
        os.environ[k] == "1"
        for k in (
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        )
    )
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("idx", nargs="?", type=int)
    p.add_argument("--pack", action="store_true")
    args = p.parse_args()

    def dest(i):
        return old.destination("baseline", i, args.out)

    if args.pack:
        old.write(
            HERE / "baseline.jsonl.gz",
            (q for i, _ in enumerate(inventory()) for q in old.read(dest(i))),
        )
    elif args.idx is None:
        for i, _ in enumerate(inventory()):
            if not dest(i).is_file():
                subprocess.run(
                    [sys.executable, "-Bu", "-m", __spec__.name, str(args.out), str(i)], check=True
                )
    else:
        threading.Thread(target=old.watchdog, daemon=True).start()
        old.write(dest(args.idx), launch(*list(inventory())[args.idx]))


if __name__ == "__main__":
    main()
