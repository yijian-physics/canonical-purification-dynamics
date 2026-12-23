"""Run frozen first updates. Each arm gets a copy; observers execute only after calls."""

import argparse
from dataclasses import replace
from pathlib import Path
import subprocess, sys, threading
from time import perf_counter as clock

import numpy as np

from ..solver import Context
from .baseline import HERE, old
from .inputs import Observer, channel, diagnostic, digest, inventory, prepare

BASE = {"V2": "adaptive", "4/6": "fixed", "6/8": "wide"}
PAIRED = ("V2", "combined")


def identity():
    frozen = HERE / "sources.sha256"
    for line in frozen.read_text().splitlines():
        h, name = line.split()
        assert old.sha((HERE.parents[2] / name).read_bytes()) == h, name
    return old.sha(frozen.read_bytes())


def arms(row):
    n, v, t, p, kind = row
    yield from ["V2", "combined", "ranked", "single", "4/6"]
    if n >= 7 and not (kind == "join" and n == 14 and v != 0):
        yield "6/8"


def budget(n):
    return 4 if n < 9 else 8 if n == 9 else 20


def run(arm, y, j, ops):
    """Solver boundary. No physical labels or observer data enter here."""
    start = clock()
    n = len(y)
    if arm == "ranked":
        op = {j: old.ref.X, j + 1: old.ref.X} if ops is None else ops
        trace, info = old.ranked.expose(
            [c.copy() for c in y], op, old.END, policy=old.ranked.Policy(), seconds=budget(n)
        )
        cost = clock() - start
        summary = {k: v for k, v in info.items() if np.isscalar(v)}
        logs = info.get("details", [])
        summary.update(
            seconds=cost,
            rss=old.rss(),
            methods=sorted({q["method"] for q in logs}),
            velocity_bond=max([q.get("work", 0) for q in logs] + [0]),
        )
        return trace, summary, None, None
    if arm in BASE:
        p = old.local.Policy()
        if arm != "V2":
            w, r = map(int, arm.split("/"))
            p = replace(p, fixed=True, w=w, r=min(r, n - 1))
        solver = old.local.Adaptive(n, policy=p, y=y)
    else:
        solver = Context(n, y=y, mode=arm)
    f = None
    if ops is None:
        l, w, g, _ = solver.step(old.Op("mix", j, 2, old.Q))
    else:
        f = np.kron(ops[j], ops[j + 1])
        if arm in BASE:
            l, w, g, _ = solver.update(j, 2, channel(f, j))
        else:
            l, w, g, _ = solver.mix(j, 2, old.Q, f)
    cost = clock() - start
    meta = dict(solver.history[-1])
    meta["post_check"] = meta.pop("post")
    meta.update(
        seconds=cost,
        rss=old.rss(),
        cap=solver.p.cap,
        bill=solver.bill(),
        training=g.residual,
        split_rank=max(c.shape[-1] for c in solver.y.tensors[l : l + w - 1]),
    )
    return [(old.END, solver.y.tensors)], meta, g, f


def trial(row, seed, source, base=None, only=None, rep=None, reverse=False):
    n, v, t, p, kind = row
    y, j, ops, prep, refs = prepare(row, seed)
    h = digest(y)
    if base is not None:
        assert base["digest"] == h and base["identity"] == old.verify()
        assert base["baseline_source"] == old.sha((HERE / "baseline.py").read_bytes())
    order = [only] if only else list(arms(row))
    results = {}
    for arm in order[:: -1 if reverse else 1]:
        if arm == "ranked" and base is not None:
            continue
        results[arm] = run(arm, y, j, ops)
        assert digest(y) == h
    start = clock()
    ref = Observer(row, j, ops, y, refs, base)
    scores = {}
    for arm, (path, m, g, f) in results.items():
        if g is not None:
            m.update(diagnostic(ref, y, m, g, f, arm in BASE))
            m.update(status="complete", post=ref.path(path)[-1][1])
            m["trace"] = [[0.0, ref.inputs["input_error"]], [old.END, m["post"]]]
            if base is not None and arm in BASE:
                measured = base["gates"][BASE[arm]]
                assert abs(m["post"] - measured["post"]) < 1.0e-7
                assert abs(m["pre"] - measured["pre"]) < 1.0e-7
                m["refit"] = measured["refit"]
        else:
            m["trace"] = ref.path(path)
        m["output"] = digest(path[-1][1])
        scores[arm] = m
    if base is not None:
        scores["ranked"] = base["ranked"]
    return dict(
        row=row,
        seed=seed,
        rep=rep,
        j=j,
        digest=h,
        source=source,
        prep=prep,
        margin=ref.margin,
        inputs=ref.inputs,
        observer=clock() - start,
        rss=old.rss(),
        windows=ref.windows,
        calls=scores,
        baseline=None
        if base is None
        else dict(
            identity=base["identity"],
            source=base["baseline_source"],
            prep=base["prep"],
            observer=base["observer"],
            rss=base["rss"],
            digest=base["digest"],
            v2=base["gates"]["adaptive"]["post"],
        ),
    )


def worker(out, shard, parts, only=None, rep=None):
    threading.Thread(target=old.watchdog, daemon=True).start()
    source = identity()
    for i, (row, seed) in enumerate(inventory()):
        if (i + i // 8) % parts != shard or (only and seed is None):
            continue
        name = old.label(*row) + ".json.gz"
        folder = "data" if only is None else f"repeat-{rep}-{only}"
        path = out / folder / name
        if path.exists():
            continue
        base = None if row[-1] in ("held", "join") else old.read(out / "base" / name)
        ans = trial(row, seed, source, base, only, rep, i % 2)
        old.write(path, ans)
        print(i, row, ans["rss"], flush=True)


def repeat(out):
    n = len(list(inventory()))
    for rep in range(2):
        for i, (row, seed) in enumerate(inventory()):
            if seed is None:
                continue
            for arm in PAIRED[:: -1 if (i + rep) % 2 else 1]:
                name = old.label(*row) + ".json.gz"
                if (out / f"repeat-{rep}-{arm}" / name).exists():
                    continue
                subprocess.run(
                    [
                        sys.executable,
                        "-Bu",
                        "-m",
                        __package__ + ".campaign",
                        "one",
                        str(out),
                        str(i + i // 8),
                        str(2 * n),
                        arm,
                        str(rep),
                    ],
                    check=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["run", "one", "pairs"])
    p.add_argument("out", type=Path)
    p.add_argument("shard", type=int, nargs="?")
    p.add_argument("parts", type=int, nargs="?")
    p.add_argument("arm", nargs="?", choices=PAIRED)
    p.add_argument("rep", nargs="?", type=int)
    a = p.parse_args()
    if a.task == "pairs":
        repeat(a.out)
    else:
        worker(a.out, a.shard, a.parts, a.arm, a.rep)
