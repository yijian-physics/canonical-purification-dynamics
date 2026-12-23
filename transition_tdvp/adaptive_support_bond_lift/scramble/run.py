"""Frozen adaptive exposures on the same incoming tensor digests, plus alternating repeats."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess, sys, threading
import numpy as np

from . import baseline as b, frames as geom, extra
from .baseline import HERE, old, obs
from ..solver import Adaptive

CONTROLS = ("44", "66", "68", "width", "rank", "wide", "trigger")
TIMED = ("46", "joint", "wide", "ranked")
PAIRS = (("early", "change"), ("extended", "preserve"), ("matched", "preserve"))


def inventory():
    yield from b.inventory()
    yield from geom.jobs()


def timing():
    for name, mode in PAIRS:
        for i, seed in enumerate(geom.SEEDS):
            for d in (0, 16) if i % 2 == 0 else (16, 0):
                for arm in TIMED[:: 1 if (i + d // 16) % 2 == 0 else -1]:
                    yield "new", name, mode, seed, d, arm


def schedule(stage):
    if stage == "timing":
        yield from timing()
    else:
        for q in inventory():
            yield (*q, None, None)


def arms(group, name, mode, seed, d):
    keys = list(inventory())
    first = next(s for g, n, m, s in keys if (g, n, m) == (group, name, mode))
    include = seed == first and (d in (0, 16) or group == "swap")
    return ("joint", *CONTROLS) if include else ("joint",)


def source():
    ids = extra.source()
    for p in [Path(__file__), HERE.parent / "solver.py"]:
        ids[str(p.relative_to(HERE.parents[2]))] = sha256(p.read_bytes()).hexdigest()
    return ids


def trials(arm, raw, j):
    if arm in b.BASE:
        return b.trials(arm, raw, j)
    stamp = old.tick()
    y = Adaptive(len(raw), y=raw, arm=arm)
    setup = old.tick() - stamp
    try:
        l, w, g, _ = y.step(old.Op("mix", j, 2, old.br.A))
    except (MemoryError, np.linalg.LinAlgError, ArithmeticError) as exc:
        elapsed = old.tick() - stamp
        log = dict(
            arm=arm,
            setup_s=setup,
            cost=elapsed,
            backend="unitary",
            status=type(exc).__name__,
            reason=str(exc),
            failed=y.failed,
            bill=y.bill(),
        )
        assert old.digest(raw) == old.digest(y.y.tensors) or obs.distance(obs.tt(raw), y.y) < 1.0e-7
        return [(0.0, raw)], None, log
    elapsed = old.tick() - stamp
    e = y.history[-1]
    r = dict(
        arm=arm,
        cost=elapsed,
        setup_s=setup,
        backend="unitary",
        status="complete",
        left=l,
        w=w,
        r=e["chosen_r"],
        query_lo=e["off"],
        query_r=e["r"],
        entry=e,
        bill=y.bill(),
        residual=g.residual,
        split_rank=max(c.shape[-1] for c in y.y.tensors[l : l + w - 1]),
    )
    return [(0.0, raw), (old.br.S, y.y.tensors)], g, r


def diagnose(o, r, g):
    # Independently score the submitted gate, with no ancillary rotations.
    w, l = r["w"], r["left"]
    u, k = r["query_lo"], r["query_r"]
    if (u, k) not in o.queries:
        a = obs.marginal(o.f.raw, u, k)
        o.queries[u, k] = np.linalg.norm(a - obs.marginal(o.base["raw"], u, k))
    if w not in o.pairs:
        o.pairs[w] = obs.exact_pair(o.f, w)
        o.rows[w] = tuple(obs.common_rows(o.f.raw, o.goal, l, w))
    x, z = o.pairs[w]
    h, y = o.rows[w]
    return dict(
        actual=o.f.geometry(w),
        fit_drift=o.queries[u, k],
        numerical_pre=np.linalg.norm(g.act(h) - y),
        true_pre=np.linalg.norm(g.act(x[None])[0] - z),
    )


def one(group, name, mode, seed, depth, only):
    identity = source()
    init = {}
    for f, d, ops, prep, err in geom.frames(name, mode, seed):
        if only and depth != d:
            continue
        stamp = old.tick()
        o = obs.Observe(f, init)
        h = old.digest(f.raw)
        if not only:
            init.setdefault("raw", f.raw)
        info = {}
        margin = 2e-6 * len(f.x) + 2e-8 + err
        common = f.observation + old.tick() - stamp
        order = [only] if only else arms(group, name, mode, seed, d)
        rows = []
        for arm in order:
            path, g, r = trials(arm, f.raw, f.j)
            start = old.tick()
            if not only:
                proposals = (
                    r.get("entry", {}).get("trials", [])
                    if g is not None
                    else r["failed"][-1]["trials"]
                )
                r.update(windows={str(t["w"]): f.geometry(t["w"]) for t in proposals})
                if g is not None:
                    r.update(diagnose(o, r, g))
            rows.append(b.result(r, path, o, h, prep, margin, start, common))
            del path, g
        print(
            group,
            name,
            mode,
            seed,
            d,
            [(z["arm"], z["decision"], round(z["cost"], 3)) for z in rows],
            flush=True,
        )
        yield b.record(group, name, mode, seed, f, d, ops, prep, err, h, o, rows, identity, info)
        if only:
            break
        del o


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
    p.add_argument("stage", choices=("run", "timing"))
    p.add_argument("out", type=Path)
    p.add_argument("idx", nargs="?", type=int)
    p.add_argument("--pack", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()

    def dest(i):
        return old.destination(a.stage, i, a.out)

    if a.pack:
        old.write(
            HERE / (a.stage + ".jsonl.gz"),
            (q for i, _ in enumerate(schedule(a.stage)) for q in old.read(dest(i))),
        )
    elif a.idx is None:
        for i, _ in enumerate(schedule(a.stage)):
            if i % a.parts == a.shard and not dest(i).is_file():
                subprocess.run(
                    [sys.executable, "-Bu", "-m", __spec__.name, a.stage, str(a.out), str(i)],
                    check=True,
                )
    else:
        threading.Thread(target=old.watchdog, daemon=True).start()
        old.write(dest(a.idx), one(*list(schedule(a.stage))[a.idx]))


if __name__ == "__main__":
    main()
