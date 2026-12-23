"""Observer only. Exhaust all maximal proper intervals after the spin preparation."""

import gzip
import json
import sys
import threading
import numpy as np
from time import perf_counter as tick
from pathlib import Path
from .schedules import old, sim, HERE

SOURCE = Path(__file__)
GUARD = old.GUARD
WIDTH_MARGIN = 1.0e-7


def maximal(n, j, d):
    # Every proper contiguous interval that can contain the operation is
    # contained in at least one of these two larger proper windows.
    return [l for l in (0, 1) if l <= j < j + d <= l + n - 1]


def operations(n, p):
    bath = []
    for j in range(0, n - 1, 2):
        if not p:
            continue
        if p > 0.5:
            bath.append(old.lift.Op("w", j, 3, 0.0))
        bath.append(sim.mix(j, 3, min(p, 1 - p)))
    return bath + [sim.mix(n // 2 - 1, 2, sim.Q)]


def observe(a, op, n):
    b = sim.exact_op(a, op)
    if op.kind != "mix":
        return b, None
    x, z = map(sim.ref.root, (a, b))
    stats = []
    for l in maximal(n, op.j, op.width):
        X, Z = (sim.unfold(y, n, l, n - 1) for y in (x, z))
        # Left isometries from thin QR leave the nonzero singular values of
        # Z X^† unchanged. Only a four-by-four middle product is needed.
        R, S = (np.linalg.qr(y, mode="r") for y in (X, Z))
        sq = 2 - 2 * np.linalg.svd(S @ R.conj().T, compute_uv=False).sum()
        optimum = sim.optimum(X, Z)
        ci, co, loss = sim.loss(a, b, n, {op.j, op.j + op.width - 1}, l, n - 1)
        stats.append(dict(left=l, best=optimum, sq=sq, ci=ci, co=co, loss=loss))
    return b, dict(j=op.j, d=op.width, arg=op.arg, windows=stats)


def execute():
    start = tick()
    rows = []
    for n, v in old.CASES:
        for t in old.clocks(v):
            init = sim.ref.rho(n, v, t)
            for p in old.baths(t, v):
                a = init
                ops = operations(n, p)
                events = []
                for op in ops:
                    a, r = observe(a, op, n)
                    if r is not None:
                        events.append(r)
                z = sim.exact_op(sim.ref.bath_layer(init, p), ops[-1])
                rows.append(dict(n=n, V=v, t=t, p=p, events=events, closure=np.linalg.norm(z - a)))
    return dict(
        rows=rows,
        seconds=tick() - start,
        rss=sim.rss(),
        source=old.sha(SOURCE.read_bytes()),
        identity=old.identity(True),
    )


def verify(data):
    assert data["source"] == old.sha(SOURCE.read_bytes()) and data["identity"] == old.identity(True)
    assert data["seconds"] > 0 and data["rss"] < 2048
    rows = data["rows"]
    keys = [(n, v, t, p) for n, v in old.CASES for t in old.clocks(v) for p in old.baths(t, v)]
    assert len(keys) == len(rows) == 184
    result = {}
    for k, r in zip(keys, rows):
        n, v, t, p = k
        assert (r["n"], r["V"], r["t"], r["p"]) == k and r["closure"] < 1.0e-10
        todo = [op for op in operations(n, p) if op.kind == "mix"]
        assert len(r["events"]) == len(todo)
        values = []
        for op, entry in zip(todo, r["events"]):
            assert (entry["j"], entry["d"], entry["arg"]) == (op.j, op.width, op.arg)
            assert [s["left"] for s in entry["windows"]] == maximal(n, op.j, op.width)
            centred = old.core.geometry(n, op.j, op.width, n - 1, n - 1)[0]
            ds = {}
            for s in entry["windows"]:
                assert abs(s["ci"] - s["co"] - s["loss"]) < 1.0e-9
                assert 0 <= s["best"] and abs(s["best"] ** 2 - s["sq"]) < 1.0e-10
                assert s["sq"] <= s["loss"] + 2.0e-7
                ds[s["left"]] = s["best"]
            values.append((op.j, op.width, ds[centred], min(ds.values())))
        result[k] = values
    return result


def load(path=HERE):
    with gzip.open(path / "feasibility.json.gz") as f:
        return verify(json.load(f))


if __name__ == "__main__":
    if "--run" in sys.argv:
        threading.Thread(target=old.watchdog, daemon=True).start()
        d = execute()
        verify(d)
        data = json.dumps(d, default=sim.output, allow_nan=False, separators=(",", ":")).encode()
        (HERE / "feasibility.json.gz").write_bytes(gzip.compress(data, mtime=0))
        print(d["seconds"], d["rss"])
    results = load()
    for idx in (2, 3):
        vals = {k: max(e[idx] for e in a) for k, a in results.items()}
        print(
            idx,
            len(vals),
            sum(v >= 0.01 - GUARD for v in vals.values()),
            sum(v > 2 * (0.01 - GUARD) + WIDTH_MARGIN for v in vals.values()),
            max(vals.items(), key=lambda x: x[1]),
        )
