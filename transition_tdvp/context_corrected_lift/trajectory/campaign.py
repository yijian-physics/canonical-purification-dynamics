"""Connected forks and shared checkpoint swaps. Uses the published ranked driver."""

import argparse
import gzip
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from time import perf_counter as tick

import numpy as np

from ...cmi_loss_complexity.trajectory import campaign as old
from ...cmi_loss_complexity.trajectory.campaign import (
    CASES,
    GUARD,
    DEADLINES,
    Q,
    U,
    local,
    lift,
    ref,
    exact_op,
    quality,
    loss,
    unfold,
    optimum,
    core,
    reduced,
    measure,
    diagnostics,
    matrix,
    checkpoint,
    digest,
    rss,
    sha,
    clocks,
    baths,
    mix,
    rank_channel,
    watchdog,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data"
BASE = ("ranked", "lift")
PRIMARY = (*BASE, "combined")
ARMS = (*PRIMARY, "fit", "correction")
COLD = "cold"


def consumers(arm):
    if arm not in PRIMARY:
        return ()
    return tuple(other for other in PRIMARY if other != arm) + (
        (COLD,) if arm == "combined" else ()
    )


def identity(new):
    files = dict(driver=sha(Path(__file__).read_bytes()), baseline=old.identity())
    if new:
        from .. import solver

        files["context"] = sha(Path(solver.__file__).read_bytes())
    return files


def create(n, arm, y=None):
    if arm == "lift":
        return local.Adaptive(n, y=y)
    from ..solver import Context

    return Context(n, y=y, mode=arm)


def coverage(g, oldfit, X, Z):
    # On V2 use the actual numerical gate span. On changed rules take the
    # numerical marginal fit on the selected support and context as a control.
    B = oldfit.basis

    def outside(v):
        return np.linalg.norm(v - B @ (B.conj().T @ v))

    e = g.act(X[None])[0] - Z
    base = oldfit.act(X[None])[0] - Z
    return dict(
        span=B.shape[1],
        outside=outside(X),
        missed=outside(Z - X),
        inside=np.linalg.norm(B.conj().T @ e),
        outside_err=outside(e),
        v2_error=np.linalg.norm(base),
        v2_inside=np.linalg.norm(B.conj().T @ base),
        v2_training=oldfit.residual,
        actual=np.linalg.norm(e),
    )


def lift_step(run, op, a, x, idx, initial=None):
    start = tick()
    before = matrix(run.y.tensors) if op.kind == "mix" else None
    bill = run.bill()
    pre = tick() - start
    st = tick()
    left, w, g, cut = run.step(op)
    seconds = tick() - st
    start = tick()
    b = exact_op(a, op)
    z = ref.root(b) if op.kind == "mix" else exact_op(x, op)
    meta = run.history[-1]
    after = run.bill()
    row = dict(
        idx=idx,
        op=op.kind,
        j=op.j,
        d=op.width,
        arg=op.arg,
        backend="gate",
        seconds=seconds,
        **measure(run.y.tensors, z),
        left=left,
        w=w,
        cut=cut,
        displacement=meta["displacement"],
        defect=meta["defect"],
        depth=after["depth"],
        work_rank=after["work_bond"],
        block_elements=after["block_elements"],
        **{
            k: after[k] - bill[k]
            for k in ("action_s", "compress_s", "fit_s", "marginal_s", "check_s", "fits")
        },
    )
    if "feedback" in meta:
        row["feedback"] = meta["feedback"]
    if op.kind == "mix":
        n = run.n
        row.update(diagnostics(a, b, x, z, op))
        X, T = [unfold(u, n, left, w) for u in (x, z)]
        if w in (4, 6) and core.geometry(n, op.j, op.width, w, w)[0] == left:
            inc, out, l, best = [row[f"{k}{w}"] for k in ("in", "out", "loss", "best")]
        else:
            inc, out, l = loss(a, b, n, {op.j, op.j + op.width - 1}, left, w)
            best = optimum(X, T)
        queries = meta["queries"]
        chosen = next(
            q for q in queries if (q["left"], q["w"], q["r"]) == (left, w, meta["chosen_r"])
        )
        sub = range(chosen["off"], chosen["off"] + chosen["r"])
        gate = core.fit(reduced(a, n, sub), reduced(b, n, sub), left - chosen["off"], w)
        if type(run) is local.Adaptive:
            oldfit = g
        else:
            rho = before @ before.conj().T
            oldfit = core.fit(
                reduced(rho, n, sub), reduced(exact_op(rho, op), n, sub), left - chosen["off"], w
            )
        row.update(
            inc=inc,
            out=out,
            loss=l,
            best=best,
            refit=np.linalg.norm(gate.act(X[None])[0] - T),
            before_cut=np.linalg.norm(g.act(unfold(before, n, left, w)[None])[0] - T),
            off=meta["off"],
            r=meta["r"],
            picked=meta["chosen_r"],
            gate_rank=meta["gate_rank"],
            queries=queries,
            **coverage(g, oldfit, X, T),
        )
        if initial is not None:
            row["incremental"] = np.linalg.norm(
                matrix(run.y.tensors) - ref.root(exact_op(initial, op))
            )
    row["observer_s"] = pre + tick() - start
    return row, b, z


def spin(n, v, arm):
    if arm == "ranked":
        return old.spin(n, v, arm)
    start = tick()
    run = create(n, arm)
    elapsed = tick() - start
    obs = tick()
    a = x = ref.rho(n, v, 0.0)
    rows = [
        dict(
            t=0.0,
            op="A",
            idx=-1,
            elapsed=elapsed,
            **measure(run.y.tensors, x),
            observer_s=tick() - obs,
        )
    ]
    states = {}
    for t, h, anchor in lift.grid(clocks(v), 0.05):
        start = tick()
        ops = lift.strang(n, v, h)
        elapsed += tick() - start
        for k, op in enumerate(ops):
            r, a, x = lift_step(run, op, a, x, k)
            elapsed += r["seconds"]
            rows.append(dict(t=t, h=h, elapsed=elapsed, **r))
            if elapsed > DEADLINES["A"]:
                rows[-1]["status"] = "budget"
                return rows, states
        if anchor:
            start = tick()
            cp = run.duplicate()
            elapsed += tick() - start
            states[t] = (cp, elapsed)
        obs = tick()
        cont = ref.root(ref.rho(n, v, t))
        rows.append(
            dict(
                t=t,
                h=h,
                op="A",
                idx=-1,
                elapsed=elapsed,
                split=np.linalg.norm(cont - x),
                **measure(run.y.tensors, cont),
                observer_s=tick() - obs,
            )
        )
    rows[-1]["status"] = "complete"
    return rows, states


def layer(n, v, arm, t, p, state):
    if arm == "ranked":
        rows, z, elapsed, status = old.layer(n, v, arm, t, p, state)
        return rows, z, elapsed, status, None
    obs = tick()
    a = ref.rho(n, v, t)
    x = ref.root(a)
    pre = tick() - obs
    start = tick()
    y = state.duplicate()
    ops = [mix(j, 3, p) for j in range(0, n - 1, 2)] if p else []
    if p > 0.5:
        ops = [o for op in ops for o in (lift.Op("w", op.j, 3, 0.0), mix(op.j, 3, 1.0 - p))]
    elapsed = tick() - start
    rows = []
    for k, op in enumerate(ops):
        r, a, x = lift_step(y, op, a, x, k)
        rows.append(r)
        elapsed += r["seconds"]
        if elapsed > DEADLINES["B"]:
            break
    start = tick()
    z = checkpoint(y.y.tensors)
    elapsed += tick() - start
    obs = tick()
    status = "budget" if elapsed > DEADLINES["B"] else "complete"
    if status == "complete":
        phys = ref.bath_layer(ref.rho(n, v, t), p)
        assert np.linalg.norm(a - phys) < 1.0e-10
        rows.append(dict(idx=len(ops), op="endpoint", **measure(z, ref.root(phys))))
    rows[-1].update(layer_status=status, elapsed=elapsed)
    rows[-1]["observer_s"] = rows[-1].get("observer_s", 0.0) + pre + tick() - obs
    return rows, z, elapsed, status, y


def probe(n, v, t, p, arm, z, warm=None):
    obs = tick()
    key = digest(z)
    a = ref.bath_layer(ref.rho(n, v, t), p)
    x = ref.root(a)
    actual = matrix(z)
    initial = actual @ actual.conj().T
    q = quality(actual, x)
    inc_gap = np.linalg.norm(actual - ref.root(initial))
    pre = tick() - obs
    st = tick()
    op = mix(n // 2 - 1, 2, Q)
    if arm == "ranked":
        y = checkpoint(z)
        setup = tick() - st
        rows, _, _, secs, status = rank_channel(y, op, 0, a, DEADLINES["P"] - setup, initial)
        elapsed = setup + secs
        conversion = 0.0
    else:
        run = create(n, arm, checkpoint(z)) if warm is None else warm.duplicate()
        setup = tick() - st
        obs = tick()
        conversion = np.linalg.norm(matrix(run.y.tensors) - actual)
        pre += tick() - obs
        row, _, _ = lift_step(run, op, a, x, 0, initial)
        rows = [row]
        elapsed = setup + row["seconds"]
        status = "complete"
    if elapsed > DEADLINES["P"]:
        status = "budget"
    assert digest(z) == key and conversion < 1.0e-8
    rows[-1]["observer_s"] += pre
    return dict(
        P=rows,
        time=elapsed,
        status=status,
        conversion=conversion,
        digest=key,
        inc_gap=inc_gap,
        input_error=q["error"],
        skew=q["hermiticity"],
        negative=q["negative"],
        off_domain=bool(arm == "ranked" and q["hermiticity"] > 1.0e-7),
        history=warm is not None,
    )


def trial(idx, producer, method, cache):
    n, v = CASES[idx]
    own = method == "own"
    arm = producer if method in ("own", COLD) else method
    info = dict(
        n=n,
        V=v,
        producer=producer,
        method=method,
        arm=arm,
        **identity(producer not in BASE or arm not in BASE),
    )
    cache = cache / f"{idx}-{producer}"
    cache.mkdir(parents=True, exist_ok=True)
    if own:
        info["A"], states = spin(n, v, arm)
    branches = []
    total = info["A"][-1]["elapsed"] if own else 0.0
    for t in clocks(v):
        for p in baths(t, v):
            item = dict(t=t, p=p)
            slot = cache / f"{len(branches)}.npz"
            branches.append(item)
            warm = None
            if own:
                if t not in states:
                    item.update(status="A stop")
                    continue
                state, cost = states[t]
                rows, z, bt, status, y = layer(n, v, arm, t, p, state)
                total += bt
                item.update(B=rows, bt=bt, at=cost, digest=digest(z))
                if status != "complete":
                    item.update(status="B stop")
                    continue
                if producer in PRIMARY:
                    np.savez(slot, *z)
                if producer not in BASE:
                    warm = y
            else:
                with np.load(slot) as f:
                    z = [f[f"arr_{i}"] for i in range(n)]
            item["probe"] = probe(n, v, t, p, arm, z, warm=warm)
            item["status"] = item["probe"]["status"]
            total += item["probe"]["time"]
    return dict(**info, branches=branches, rss=rss(), seconds=total)


def output(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--case", type=int, choices=range(len(CASES)))
    p.add_argument("--producer", choices=ARMS)
    p.add_argument("--method", choices=("own", *PRIMARY, COLD))
    p.add_argument("--base", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.method:
        threading.Thread(target=watchdog, daemon=True).start()
        assert all(
            os.environ[k] == "1"
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS",
            )
        )
        path = args.out / f"{args.case}-{args.producer}-{args.method}.json.gz"
        assert not path.exists()
        start = tick()
        result = trial(args.case, args.producer, args.method, args.cache)
        result["wall"] = tick() - start
        data = json.dumps(result, default=output, allow_nan=False, separators=(",", ":")).encode()
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))
        tmp.replace(path)
        print(path.name, len(data), result["seconds"], result["wall"], result["rss"], flush=True)
        return
    cases = range(len(CASES)) if args.case is None else [args.case]
    # Own preparations first. Swaps use only serialized tensor copies.
    for phase in ("prep", "swaps"):
        for idx in cases:
            for arm in ARMS if idx % 2 == 0 else ARMS[::-1]:
                if args.producer and arm != args.producer:
                    continue
                for method in ("own",) if phase == "prep" else consumers(arm):
                    if args.base and (arm not in BASE or method not in (*BASE, "own")):
                        continue
                    if not (args.out / f"{idx}-{arm}-{method}.json.gz").exists():
                        subprocess.run(
                            [
                                sys.executable,
                                "-Bu",
                                "-m",
                                __package__ + ".campaign",
                                str(args.cache),
                                "--out",
                                str(args.out),
                                "--case",
                                str(idx),
                                "--producer",
                                arm,
                                "--method",
                                method,
                            ],
                            check=True,
                        )


if __name__ == "__main__":
    main()
