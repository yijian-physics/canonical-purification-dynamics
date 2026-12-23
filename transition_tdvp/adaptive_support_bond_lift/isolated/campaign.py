"""Frozen isolated probes. The controller is given geometry, tensors and the local map."""

import argparse, threading
from pathlib import Path
from time import perf_counter as now
import numpy as np
from . import baseline as base
from .baseline import HERE, src, old, norm

CONTROLS = ("44", "66", "68", "wide", "rank", "width", "trigger")
LIMITS = (32, 48, 64, 80, 128)


def fresh():
    i = 0
    for n in (7, 9):
        for v in (0.35, 0.8, 1.9, 3.35):
            for t in (0.27, 0.64, 1.36):
                for p in (0.023, 0.21, 0.475):
                    yield (n, v, t, p, "fresh"), 521030 + i if i % 2 else None
                    i += 1


def inventory():
    yield from base.inventory()
    yield from fresh()


def arms(row):
    yield "joint"
    if row[0] in (7, 9) and row[-1] in ("fresh", "high", "main"):
        for name in CONTROLS:
            if row[0] == 7 and name == "68":
                continue
            yield name


def source():
    manifest = HERE / "sources.sha256"
    for line in manifest.read_text().splitlines():
        h, f = line.split()
        assert old.sha((HERE.parents[2] / f).read_bytes()) == h, f
    return old.sha(manifest.read_bytes())


def bridge(ref, g, w):
    """Exact bridge pre-cut errors. QR the stacked half columns and stream the tensor product."""
    joint = src.join.bridge
    n = ref.n // 2
    k = w // 2
    x0, y0 = [joint.unfold(a, n, k) for a in (ref.x, ref.yn)]

    def reduce(a, b):
        return np.vsplit(np.linalg.qr(np.vstack([a, b]).conj().T, mode="r").conj().T, 2)

    (a, b), (c, d) = [reduce(*pair) for pair in zip(x0, y0)]
    l, r = joint.flip(k)
    s, t = joint.WEIGHTS
    err = np.zeros(3)
    for i in range(0, a.shape[1], 2):
        A = a[:, i : i + 2]
        X = np.kron(A, c)
        Y = np.kron(b[:, i : i + 2], d)
        Z = s * X + t * np.kron(A[l], c[r])
        err += (
            np.array([norm(g.act(X[None])[0] - Z), norm(g.act(Y[None])[0] - Z), norm(X - Y)]) ** 2
        )
    pre, num, start = np.sqrt(err)
    assert abs(start - ref.inputs["input_error"]) < 1e-8
    return dict(pre=pre, numerical=num)


def trial(i, row, seed, baseline, identity):
    from ..solver import Adaptive

    y, j, ops, cost, refs = src.prepare(row, seed)
    digest = src.digest(y)
    assert baseline["digest"] == digest and baseline["i"] == i
    b0 = now()
    ref = src.Observer(row, j, ops, y, refs)
    assert ref.margin == baseline["margin"]
    obs = now() - b0
    result = {}
    names = list(arms(row))[:: (-1 if i % 2 else 1)]
    for name in names:
        path, m, g = base.measure(lambda: Adaptive(len(y), arm=name, y=y), y, j, ops)
        stamp = now()
        assert src.digest(y) == digest
        if ref.join and g is not None:
            m.update(bridge(ref, g, m["width"]))
            m["post"] = ref.path(path)[-1][1]
            m["trace"] = [[0.0, ref.inputs["input_error"]], [old.END, m["post"]]]
            m.update(output=src.digest(path[-1][1]), retained=max(c.shape[-1] for c in path[-1][1]))
        else:
            m = base.observe(ref, path, m, g)
        # Every proposed or accepted support gets an independently scored partition.
        for a in m.get("trials", []):
            ref.observe(a["left"], a["w"])
        result[name] = m
        del path, g
        obs += now() - stamp
    assert ref.windows == baseline["windows"]
    return dict(
        **baseline,
        new_digest=digest,
        adaptive_source=identity,
        new_prep=cost,
        new_observer=obs,
        new_rss=old.rss(),
        methods=result,
    )


def run(folder, shard, parts):
    threading.Thread(target=old.watchdog, daemon=True).start()
    identity = source()
    for i, (row, seed) in enumerate(inventory()):
        if (i + i // 8) % parts != shard:
            continue
        data = folder / "comparison" / f"{i}.json.gz"
        if data.exists():
            continue
        raw = folder / "base" / f"{i}.json.gz"
        if row[-1] == "fresh" and not raw.exists():
            old.write(raw, base.prepare(i, row, seed))
        a = trial(i, row, seed, old.read(raw), identity)
        old.write(data, a)
        print(i, row, a["methods"]["joint"]["status"], a["new_rss"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("shard", type=int)
    p.add_argument("parts", type=int)
    a = p.parse_args()
    run(a.out, a.shard, a.parts)
