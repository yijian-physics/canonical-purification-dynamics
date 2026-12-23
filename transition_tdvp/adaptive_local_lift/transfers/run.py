"""Each invocation runs one independent local-unitary transfer."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import gzip
import json
import os
import sys
from pathlib import Path
from time import perf_counter

from ...adaptive_spatial_siip import transfer_runs as tr, transfer
from ...scaling_adaptive_siip.transfer import inputs
from . import channels, observer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def classify(rows):
    for r in rows:
        e, d = r["error"], r.get("radius", 0.0) + tr.GUARD
        r.update(upper=e + d, lower=max(0.0, e - d))
        r["result"] = (
            "pass" if r["upper"] < 0.01 else "loss" if r["lower"] >= 0.01 else "inconclusive"
        )


def simulate(group, idx, method, factor=1):
    c = (tr.direct_grid() if group == "direct" else tr.grid())[idx]
    y, clocks, g, setup = tr.initial(c.family, c.prep) if group == "direct" else tr.scale_input(c)
    fingerprint = inputs(y, g)
    limit = factor * tr.budget(c)
    observer_s = setup.pop("observer_s")
    if method == "new":
        from ..solver import Adaptive, Policy

        policy = Policy()
        opts = asdict(policy)
    else:
        opts = dict(w=4, r=min(6, c.n - 1), cap=4 if method == "old4" else 32)

    start = perf_counter()
    m = transfer.mpo([a.copy() for a in y])
    m.move_center(0)
    solver = Adaptive(c.n, policy=policy, y=m) if method == "new" else channels.Original(m, **opts)
    cap = opts["cap"]
    stored = [(clocks[0], [a.copy() for a in solver.y.tensors])]
    spent = perf_counter() - start
    tick = perf_counter()
    prefix = observer.Prefix(c)
    observer_s += perf_counter() - tick
    rows = []
    status = "complete"
    for step, (u, t) in enumerate(zip(clocks, clocks[1:]), 1):
        before = perf_counter()
        terms = channels.sequence(c, t - u)
        spent += perf_counter() - before
        for i, event in enumerate(terms):
            if spent >= limit:
                status = "budget"
                break
            if tr.rss() > 2048:
                status = "memory"
                break
            before = perf_counter()
            with tr.candidate_only():
                data = channels.dispatch(solver, event, cap)
            if i + 1 == len(terms):
                stored.append((t, [a.copy() for a in solver.y.tensors]))
            spent += perf_counter() - before
            tick = perf_counter()
            prefix.advance(event)
            err, rad, ref = prefix.score(solver.y.tensors)
            row = dict(
                step=step,
                i=i,
                t=t,
                j=event.j,
                h=event.h,
                error=err,
                radius=rad,
                reference_cap=ref,
                state=inputs(solver.y.tensors),
                bond=solver.y.bond_dimension(),
                drift=abs(1 - observer.ts.tn.norm(solver.y)),
                elapsed=spent,
                **data,
            )
            rows.append(row)
            observer_s += perf_counter() - tick
        if status != "complete":
            break
    tick = perf_counter()
    initial, *check = observer.check_clock(c, [(clocks[0], y), *stored])
    for r, (t, a) in zip(check, stored):
        assert r["t"] == t
        r.update(bond=max(x.shape[-1] for x in a), state=inputs(a))
    initial.update(state=inputs(y), bond=max(x.shape[-1] for x in y))
    classify([initial, *check, *rows])
    observer_s += perf_counter() - tick
    assert inputs(y, g) == fingerprint
    bill = solver.bill()
    return dict(
        case=asdict(c),
        clocks=clocks,
        policy=opts,
        method=method,
        factor=factor,
        group=group,
        idx=idx,
        setup=setup,
        fingerprint=fingerprint,
        budget=limit,
        seconds=spent,
        total=spent + sum(setup[k] for k in ["generator_s", "prepare_s", "conversion_s"]),
        observation=observer_s,
        rss=tr.rss(),
        bill=bill,
        status=status,
        submitted=initial,
        check=check,
        prefix=rows,
        history=getattr(solver, "history", []),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=("old", "new", "old4"))
    p.add_argument("name")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--double", action="store_true")
    a = p.parse_args()
    assert all(os.environ[k] == "1" for k in tr.THREADS)
    sys.addaudithook(tr.ban_archives)
    group, idx = a.name.split("_")
    record = simulate(group, int(idx), a.method, 2 if a.double else 1)
    modules = [
        Path(m.__file__).resolve()
        for m in tuple(sys.modules.values())
        if getattr(m, "__file__", None) and m.__file__.endswith(".py")
    ]
    record["hashes"] = {
        str(p.relative_to(ROOT)): digest(p) for p in modules if p.is_relative_to(ROOT)
    }
    record["hashes"]["local_cp_large/procrustes.py"] = digest(ROOT / "local_cp_large/procrustes.py")
    out = a.out / ("twice" if a.double else "") / a.method
    out.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(record, default=tr.encoding, separators=(",", ":"), allow_nan=False)
    with (out / (a.name + ".json.gz")).open("xb") as f:
        f.write(gzip.compress(blob.encode(), mtime=0))
    print(
        a.name,
        a.method,
        record["status"],
        record["check"][-1]["t"],
        len(record["prefix"]),
        max(r["upper"] for r in record["check"]),
        max((r["upper"] for r in record["prefix"]), default=0),
        round(record["total"], 2),
        round(record["observation"], 2),
        round(record["rss"], 1),
        flush=True,
    )


if __name__ == "__main__":
    main()
