"""Fresh first attempts on the published isolated A inventory."""

import gzip, json, sys, threading
from pathlib import Path
from time import perf_counter as now
import numpy as np
from ...adaptive_support_bond_lift.isolated import baseline as base, campaign as prev
from ...adaptive_support_bond_lift.isolated.baseline import src, old
from ...adaptive_support_bond_lift.solver import Adaptive

HERE = Path(__file__).resolve().parent


def submitted():
    with gzip.open(prev.HERE / "calls.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            yield (tuple(r["row"]), r["seed"]), r["digest"]


def observe(ref, run):
    path, m, g = run
    if ref.join and g is not None:
        m.update(prev.bridge(ref, g, m["width"]))
        m["post"] = ref.path(path)[-1][1]
        m["trace"] = [[0.0, ref.inputs["input_error"]], [old.END, m["post"]]]
        m.update(output=src.digest(path[-1][1]), retained=max(c.shape[-1] for c in path[-1][1]))
    else:
        m = base.observe(ref, path, m, g)
    for q in m.get("trials", []):
        ref.observe(q["left"], q["w"])
    return m


def prepare(i, row, seed, expected=None):
    y, j, ops, prep, refs = src.prepare(row, seed)
    digest = src.digest(y)
    if expected is not None:
        assert digest == expected, (i, digest)
    calls = {}
    for arm in ["adaptive", "ranked"][:: (-1 if i % 2 else 1)]:
        if arm == "adaptive":
            run = base.measure(lambda: Adaptive(len(y), arm="joint", y=y), y, j, ops)
        else:
            run = base.prev.run("ranked", y, j, ops)[:3]
        assert digest == src.digest(y)
        calls[arm] = run
    start = now()
    ref = src.Observer(row, j, ops, y, refs)
    results = {key: observe(ref, r) for key, r in calls.items()}
    a = old.tt(y)
    a.move_center(0)
    a.move_center(j)
    profile = dict(
        input=[v.shape[-1] for v in y[:-1]], before=[v.shape[-1] for v in a.tensors[:-1]]
    )
    return dict(
        i=i,
        row=row,
        seed=seed,
        digest=digest,
        prep=prep,
        inputs=ref.inputs,
        profile=profile,
        margin=ref.margin,
        windows=ref.windows,
        calls=results,
        observer=now() - start,
        rss=old.rss(),
        source=old.sha(Path(__file__).read_bytes()),
        parent=prev.source(),
    )


def run(folder, shard, parts):
    threading.Thread(target=old.watchdog, daemon=True).start()
    data = list(submitted())
    assert len(data) == 830 and list(prev.inventory()) == [pair for pair, _ in data]
    for i, ((row, seed), digest) in enumerate(data):
        f = folder / "base" / f"{i}.json.gz"
        if (i + i // 8) % parts != shard or f.exists():
            continue
        a = prepare(i, row, seed, digest)
        old.write(f, a)
        print(
            i,
            row,
            a["calls"]["ranked"]["status"],
            a["calls"]["adaptive"]["status"],
            a["rss"],
            flush=True,
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
