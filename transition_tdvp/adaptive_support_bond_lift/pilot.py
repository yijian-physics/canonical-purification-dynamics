"""Rebuild the width pilot with the unchanged transport and actual MPO splits."""

from dataclasses import replace
import csv, gzip, json, threading, sys
from time import perf_counter as tick
from pathlib import Path
import numpy as np
from ..context_corrected_lift.feedback import Revised, old, norm
from ..context_corrected_lift.isolated import inputs
from ..cmi_loss_complexity import interior as m

HERE = Path(__file__).resolve().parent
CAPS = [32, 48, 64, 80, 128]


def one(row):
    n, v, t, p, kind = row
    y, j, _, prep, (rho, x, _) = inputs.prepare(row, None)
    tic = tick()
    ctl = Revised(n, y=y, policy=replace(m.local.Policy(), w=6, r=min(n - 1, 8)))
    l, w, g, _ = ctl.step(m.Op("mix", j, 2, m.Q))
    wall = tick() - tic
    tic = tick()
    predicted = m.matrix(ctl.y)
    sigma = rho + m.Q * (m.flip(rho, j, 2) - rho)
    z = m.ref.root(sigma)
    X, Z = [m.unfold(b, n, l, w) for b in (x, z)]
    E = g.act(X[None])[0] - Z
    geo = m.geometry(rho, sigma, x, z, n, j, l, w)
    errors = [norm(predicted - z)]
    meta = ctl.history[-1]
    d = dict(
        row=row,
        sha=inputs.digest(y),
        prep=prep,
        solver=wall,
        geometry=geo,
        pre=norm(E),
        errors=errors,
        meta=meta,
        bill=ctl.bill(),
        extra_s=[],
        tail32=0.0,
    )
    if norm(E) + 2e-6 < 0.01 <= errors[0] + 2e-6:
        tails = []
        zflat = m.tn.to_interleaved(z, n)
        for k in range(n - 1):
            s = np.linalg.svd(zflat.reshape(4 ** (k + 1), -1), compute_uv=False)
            tails.append(norm(s[32:]))
        d.update(tails=tails, tail32=max(tails))
        for k in CAPS[1:]:
            stamp = tick()
            fresh = Revised(n, y=y, policy=replace(ctl.p, cap=k))
            # Use only the frozen uncut gate. Restart the entire split each time.
            fresh.y.move_center(j)
            fresh._apply(l, w, g, {"kind": "refactor"})
            d["extra_s"].append(tick() - stamp)
            errors.append(norm(m.matrix(fresh.y) - z))
    d.update(observer=tick() - tic - sum(d["extra_s"]), rss=m.rss())
    return d


def read():
    for n in [7, 9]:
        with gzip.open(HERE / f"pilot{n}.jsonl.gz", "rt") as f:
            yield from map(json.loads, f)


def run(n, folder):
    folder.mkdir(exist_ok=True, parents=True)
    jobs = [x for x in inputs.grid() if x[0] == n and x[-1] in ("main", "high")]
    for i, row in enumerate(jobs):
        path = folder / f"{n}-{i}.json"
        if path.exists():
            continue
        r = one(row)
        path.write_text(json.dumps(r, default=lambda a: a.item(), allow_nan=False))
        print(i, row, r["pre"], r["errors"], r["solver"], r["rss"], flush=True)
    data = "".join((folder / f"{n}-{i}.json").read_text() + "\n" for i in range(len(jobs)))
    (HERE / f"pilot{n}.jsonl.gz").write_bytes(gzip.compress(data.encode(), mtime=0))


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    run(int(sys.argv[1]), Path(sys.argv[2]))
