"""Matched geometry, held-out factorial and full adaptive replay.

Only raw paired tensors and physical operations cross the solver boundary.
"""

import sys, threading
from pathlib import Path
from time import perf_counter as now
from itertools import product
from .baseline import Adaptive, base, prev, HERE, src, old, observe, prepare
from .observer import compare

FACTORIAL = ("adaptive", "drift", "predict", "joint")


def holdout():
    params = product(
        (1.08, 1.31, 1.53, 1.72), (0.59, 0.695, 0.785, 0.875, 0.935, 1.08), (0.0, 0.027, 0.285)
    )
    for k, (v, t, p) in enumerate(params):
        yield (7, v, t, p, "holdout"), 612980 + k if k % 2 else None


def inventory():
    yield from prev.inventory()
    yield from holdout()


def ablate(row):
    return row[-1] in ("high", "holdout")


def source():
    manifest = HERE / "sources.sha256"
    for line in manifest.read_text().splitlines():
        digest, f = line.split()
        assert old.sha((HERE.parents[2] / f).read_bytes()) == digest, f
    return old.sha(manifest.read_bytes())


class Matched(Adaptive):
    """Retain adaptive split tiers while forcing one proposal on W=R=6."""

    def first(self, j, d):
        return 6, 6

    def more(self, q):
        return None


def solver(name, y, fixed):
    from ..solver import Lift

    if name == "adaptive":
        assert fixed
        return Matched(len(y), arm="joint", y=y)
    if fixed:
        return Lift(len(y), arm=name, y=y, geometry="66")
    return Lift(len(y), arm=name, y=y)


def run_block(raw, stage, identity):
    from ..solver import propose

    i, row, seed = raw["i"], tuple(raw["row"]), raw["seed"]
    y, j, ops, cost, refs = src.prepare(row, seed)
    digest = src.digest(y)
    assert raw["digest"] == digest, (i, raw["digest"], digest)
    forced = stage == "fixed"
    names = FACTORIAL if forced else (FACTORIAL[1:] if ablate(row) else ("joint",))
    results = {}
    for arm in names[:: (-1 if i % 2 else 1)]:
        results[arm] = base.measure(lambda: solver(arm, y, forced), y, j, ops)
        assert src.digest(y) == digest
    start = now()
    ref = src.Observer(row, j, ops, y, refs)
    assert ref.margin == raw["margin"]
    methods = {arm: observe(ref, r) for arm, r in results.items()}
    assert ref.windows == raw["windows"]
    gauge = compare(ref, y, j, ops, propose) if forced else None
    return dict(
        stage=stage,
        i=i,
        digest=digest,
        calls=methods,
        gauge=gauge,
        source=identity,
        observer=now() - start,
        prep=cost,
        rss=old.rss(),
    )


def run(folder, stage, shard, parts):
    assert stage in ("fixed", "auto")
    threading.Thread(target=old.watchdog, daemon=True).start()
    identity = source()
    marker = folder / "fixed"
    if stage == "auto":
        assert all(
            (marker / f"{i}.json.gz").exists() for i, (r, _) in enumerate(inventory()) if ablate(r)
        )
    for i, (row, seed) in enumerate(inventory()):
        if (i + i // 8) % parts != shard or (stage == "fixed" and not ablate(row)):
            continue
        out = folder / stage / f"{i}.json.gz"
        if out.exists():
            continue
        data = folder / "base" / f"{i}.json.gz"
        if row[-1] == "holdout" and not data.exists():
            assert stage == "fixed"
            old.write(data, prepare(i, row, seed))
        raw = old.read(data)
        assert raw["i"] == i and (tuple(raw["row"]), raw["seed"]) == (row, seed)
        a = run_block(raw, stage, identity)
        old.write(out, a)
        print(stage, i, row, a["calls"]["joint"]["status"], a["rss"], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
