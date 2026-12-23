"""Rebuild each shared input and replay both publication comparators."""

import gzip, json, sys, threading
from pathlib import Path
from time import perf_counter as now
import numpy as np
from ...context_corrected_lift import rotations
from ...context_corrected_lift.feedback import Revised
from ...context_corrected_lift.isolated import inputs as src, campaign as prev
from ...context_corrected_lift.isolated.smaller_observer import rows as bridge_rows

HERE = Path(__file__).resolve().parent
old = src.old
norm = np.linalg.norm


def archive():
    for f in (prev.HERE / "calls.jsonl.gz", rotations.PATH):
        with gzip.open(f, "rt") as file:
            for line in file:
                r = json.loads(line)
                if "combined" in r["calls"] and r.get("rep") in (None, 0):
                    yield (
                        (tuple(r["row"]), r["seed"]),
                        (r["digest"], r["calls"]["combined"]["post"]),
                    )


def inventory():
    yield from src.inventory()
    yield from (
        (row, seed) for row, seed, rep, arm in rotations.jobs() if arm == "combined" and rep == 0
    )


def angle(ref, m, g):
    l, w = m["left"], m["width"]
    if ref.join:
        X, Y, Z = bridge_rows(ref.x, ref.yn, ref.n // 2, w)
    else:
        X, Y, Z = ref.rows(l, w)
    return dict(pre=norm(g.act(X[None])[0] - Z), numerical=norm(g.act(Y[None])[0] - Z))


def measure(call, y, j, ops):
    t = now()
    try:
        obj = call()
        if ops is None:
            l, w, g, _ = obj.step(old.Op("mix", j, 2, old.Q))
        else:
            l, w, g, _ = obj.mix(j, 2, old.Q, np.kron(ops[j], ops[j + 1]))
    except (ArithmeticError, np.linalg.LinAlgError, MemoryError, TimeoutError) as e:
        return (
            [(0.0, y)],
            dict(status=type(e).__name__, error=str(e), seconds=now() - t, rss=old.rss()),
            None,
        )
    cost = now() - t
    meta = dict(obj.history[-1])
    meta["post_check"] = meta.pop("post", None)
    meta.update(
        seconds=cost,
        status="complete",
        rss=old.rss(),
        bill=obj.bill(),
        split_rank=max(c.shape[-1] for c in obj.y.tensors[l : l + w - 1]),
        training=g.residual,
    )
    return [(old.END, obj.y.tensors)], meta, g


def observe(ref, path, m, g):
    if g is not None:
        m.update(angle(ref, m, g))
        m["trace"] = [[0.0, ref.inputs["input_error"]], *ref.path(path)]
        m["post"] = m["trace"][-1][-1]
    else:
        m["trace"] = ref.path(path)
    m["output"] = src.digest(path[-1][1])
    m["retained"] = max(a.shape[-1] for a in path[-1][1])
    return m


def spectra(z, n):
    a = old.tn.to_interleaved(z, n)
    tail = []
    for k in range(1, n):
        s = np.linalg.svd(a.reshape(4**k, -1), compute_uv=False)
        tail.append(
            dict(
                min01=int((np.cumsum(s[::-1] ** 2) > 1e-4).sum()),
                entropy=float(-np.dot(s * s, np.log(np.maximum(s * s, 1e-300)))),
                tails=[norm(s[cap:]) for cap in (32, 48, 64, 80, 128)],
            )
        )
    return tail


def prepare(i, row, seed):
    y, j, ops, cost, refs = src.prepare(row, seed)
    digest = src.digest(y)
    arms = {}
    for name in ["current", "ranked"][:: (-1 if i % 2 else 1)]:
        if name == "current":
            arms[name] = measure(lambda: Revised(len(y), mode="combined", y=y), y, j, ops)
        else:
            arms[name] = prev.run("ranked", y, j, ops)[:3]
        assert src.digest(y) == digest
    start = now()
    ref = src.Observer(row, j, ops, y, refs)
    results = {name: observe(ref, *r) for name, r in arms.items()}
    spec = (
        {}
        if ref.join
        else {a: spectra(z, len(y)) for a, z in [("input", ref.x), ("target", ref.z)]}
    )
    return dict(
        i=i,
        row=row,
        seed=seed,
        digest=digest,
        prep=cost,
        windows=ref.windows,
        margin=ref.margin,
        inputs=ref.inputs,
        spectra=spec,
        calls=results,
        observer=now() - start,
        rss=old.rss(),
        source=old.sha(Path(__file__).read_bytes()),
        parent=prev.identity(),
    )


def worker(folder, shard, parts):
    threading.Thread(target=old.watchdog, daemon=True).start()
    info = dict(archive())
    assert len(info) == len(list(inventory())) == 758
    for i, (row, seed) in enumerate(inventory()):
        f = folder / "base" / f"{i}.json.gz"
        if (i + i // 8) % parts != shard or f.exists():
            continue
        a = prepare(i, row, seed)
        assert a["digest"] == info[row, seed][0]
        old.write(f, a)
        print(i, row, a["calls"]["ranked"]["status"], a["rss"], flush=True)


if __name__ == "__main__":
    worker(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
