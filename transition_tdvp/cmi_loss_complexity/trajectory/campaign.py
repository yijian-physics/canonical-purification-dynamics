"""Connected generation and shared imperfect-input replay. Run from checkout root."""

import argparse
import csv
import hashlib
import inspect
import json
import os
import subprocess
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from time import perf_counter as tick

import numpy as np
from ...adaptive_local_lift import local, solver, refined
from ...adaptive_local_lift.natural import loss, unfold
from ...adaptive_spatial_siip.crossing import rss, save, flip
from ...adaptive_spatial_siip.crossing_reference import matrix
from ...compact_siip import ranked, orbit
from ...dynamical_markov import model, reference as ref, lift
from ...dynamical_markov.lift_observe import exact_op, quality
from ...dynamical_markov.lift_prefix import optimum
from ...local_lift_comparison import core
from ...cmi_loss_lift.s120 import reduced
from ...scaling_adaptive_siip.cross import watchdog

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data"
ARMS = ("ranked", "lift")
CASES = [(n, v) for n in (5, 7) for v in (0.0, 0.5, 4.0)] + [(5, 32.0), (7, 64.0)]
DEADLINES = dict(A=180.0, B=30.0, P=12.0)
U = 0.125
Q = -0.5 * np.expm1(-2 * U)
GUARD = 2e-6


def clocks(v):
    return [1.0 / v] if v > 4 else [0.001, 0.01, 0.2, 0.5, 1.0, 2.0]


def baths(t, v):
    return [0.0, 0.5] if v > 4 else [0.0, 0.05, 0.30, 0.50, -np.expm1(-t)]


def sha(z):
    return hashlib.sha256(z).hexdigest()


def identity():
    paths = [
        Path(inspect.getfile(module)).resolve()
        for module in (local, solver, refined, ranked, orbit)
    ]
    live = dict(
        files={p.relative_to(Path.cwd().resolve()).as_posix(): sha(p.read_bytes()) for p in paths}
    )
    for arm, policy in [("ranked", ranked.Policy()), ("lift", local.Adaptive(5).p)]:
        live[arm] = sha(json.dumps(asdict(policy), sort_keys=True).encode())
    assert live == json.loads((ROOT / "identity.json").read_text())
    return dict(
        manifest=sha((ROOT / "identity.json").read_bytes()),
        driver=sha(Path(__file__).read_bytes()),
        **live,
    )


def digest(cores):
    obj = hashlib.sha256()
    for a in cores:
        obj.update(repr((a.shape, str(a.dtype))).encode())
        obj.update(a.tobytes())
    return obj.hexdigest()


def checkpoint(cores):
    return [a.copy() for a in cores]


def measure(z, target):
    value = matrix(z)
    return dict(
        error=np.linalg.norm(value - target),
        bond=max(a.shape[-1] for a in z),
        norm_drift=abs(np.linalg.norm(value) - 1),
    )


def mix(j, d, p):
    return lift.Op("mix", j, d, p)


def channel(n, j, d):
    return {i: model.X for i in (j, j + d - 1)}


def diagnostics(a, b, x, z, op):
    n = len(a).bit_length() - 1
    S = {op.j, op.j + op.width - 1}
    out = dict(motion=np.linalg.norm(x - z), overlap=np.vdot(x, lift.flip(x, op.j, op.width)).real)
    for w in [4, 6]:
        if w >= n:
            continue
        j = core.geometry(n, op.j, op.width, w, w)[0]
        before, after, l = loss(a, b, n, S, j, w)
        best = optimum(unfold(x, n, j, w), unfold(z, n, j, w))
        out.update({f"in{w}": before, f"out{w}": after, f"loss{w}": l, f"best{w}": best})
    return out


def lift_step(run, op, a, x, idx, initial=None):
    obs0 = tick()
    before = matrix(run.y.tensors) if op.kind == "mix" else None
    bill = run.bill()
    prep_obs = tick() - obs0
    st = tick()
    left, w, g, cut = run.step(op)
    seconds = tick() - st
    start = tick()
    b = exact_op(a, op)
    z = ref.root(b) if op.kind == "mix" else exact_op(x, op)
    meta = run.history[-1]
    final = run.bill()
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
        depth=final["depth"],
        **{
            k: final[k] - bill[k]
            for k in ("action_s", "compress_s", "fit_s", "marginal_s", "check_s")
        },
    )
    if op.kind == "mix":
        row.update(**diagnostics(a, b, x, z, op))
        if w in (4, 6):
            inc, out, l, best = [row[f"{k}{w}"] for k in ("in", "out", "loss", "best")]
        else:
            inc, out, l = loss(a, b, run.n, {op.j, op.j + op.width - 1}, left, w)
            best = optimum(unfold(x, run.n, left, w), unfold(z, run.n, left, w))
        queries = meta["queries"]
        chosen = next(v for v in queries if (v["w"], v["r"]) == (w, meta["chosen_r"]))
        sub = range(chosen["off"], chosen["off"] + chosen["r"])
        gate = core.fit(reduced(a, run.n, sub), reduced(b, run.n, sub), left - chosen["off"], w)
        P = unfold(x, run.n, left, w)
        T = unfold(z, run.n, left, w)
        row.update(
            inc=inc,
            out=out,
            loss=l,
            best=best,
            refit=np.linalg.norm(gate.act(P[None])[0] - T),
            actual=np.linalg.norm(g.act(P[None])[0] - T),
            before_cut=np.linalg.norm(g.act(unfold(before, run.n, left, w)[None])[0] - T),
            off=meta["off"],
            r=meta["r"],
            picked=meta["chosen_r"],
            gate_rank=meta["gate_rank"],
            mixed=meta["wide"],
            queries=json.dumps(
                [[k["left"], k["w"], k["off"], k["r"], k["reason"]] for k in queries],
                separators=(",", ":"),
                default=int,
            ),
        )
        if initial is not None:
            row["incremental"] = np.linalg.norm(
                matrix(run.y.tensors) - ref.root(exact_op(initial, op))
            )
    row["observer_s"] = prep_obs + tick() - start
    return row, b, z


def metrics(stats):
    keys = (
        "status",
        "backend",
        "max_rank",
        "work_rank",
        "max_dim",
        "max_res",
        "retries",
        "forces",
        "iterations",
        "matvecs",
        "action_s",
        "solve_s",
        "source_s",
        "setup_s",
        "retract_s",
        "opening_s",
        "post_res",
        "compression",
        "strict_retries",
        "retry_trial_s",
    )
    details = stats.get("details", [])
    return dict(
        **{k: stats[k] for k in keys if k in stats},
        force_types=" ".join(sorted(set(r["method"] for r in details))),
        velocity_rank=max([int(r.get("work", 0)) for r in details], default=0),
    )


def rank_channel(y, op, idx, a, remaining, initial=None):
    st = tick()
    pauli = channel(len(y), op.j, op.width)
    p = min(op.arg, 1 - op.arg)
    end = 9.0 if p == 0.5 else -0.5 * np.log1p(-2 * p)
    path, info = ranked.expose(
        y, pauli, end, policy=ranked.Policy(), seconds=max(0, remaining - (tick() - st))
    )
    success = info["status"] == "complete"
    if success and op.arg > 0.5:
        path.append((end, flip(path[-1][1], pauli)))
    seconds = tick() - st
    start = tick()
    b = exact_op(a, op)
    rows = []
    for i, (u, z) in enumerate(path):
        last = success and i == len(path) - 1
        sub = op if last else mix(op.j, op.width, -0.5 * np.expm1(-2 * u))
        target = ref.root(exact_op(a, sub))
        row = dict(
            idx=idx,
            op="mix",
            j=op.j,
            d=op.width,
            arg=op.arg,
            sub=i,
            u=u,
            final=last,
            **measure(z, target),
        )
        if initial is not None:
            row["incremental"] = np.linalg.norm(matrix(z) - ref.root(exact_op(initial, sub)))
        if last:
            row.update(diagnostics(a, b, ref.root(a), target, op))
        rows.append(row)
    rows[-1].update(**metrics(info), seconds=seconds, observer_s=tick() - start)
    return rows, b, path[-1][1], seconds, info["status"]


def spin(n, v, arm):
    times = clocks(v)
    rows = []
    checkpoints = {}
    start = tick()
    if arm == "ranked":
        h, l = model.terms(n, v)
        gen = model.generator(n, h, l)
        policy = ranked.Policy()
        setup = tick() - start
        path, info = ranked.evolve(
            None, [0.0, *times], gen, policy=policy, strings=(h, l), seconds=DEADLINES["A"] - setup
        )
        total = tick() - start
        for i, (t, z) in enumerate(path):
            obs = tick()
            elapsed = 0 if i == 0 else setup + info["steps_log"][i - 1]["elapsed_s"]
            if i == len(path) - 1:
                elapsed = total
            row = dict(
                t=t, op="A", idx=i, elapsed=elapsed, **measure(z, ref.root(ref.rho(n, v, t)))
            )
            if i:
                row.update(engine=info["steps_log"][i - 1]["backend"])
            row.update(observer_s=tick() - obs)
            rows.append(row)
            if t in times and elapsed <= DEADLINES["A"]:
                checkpoints[t] = (z, elapsed)
        rows[-1].update(**metrics(info), seconds=total)
        return rows, checkpoints
    run = local.Adaptive(n)
    elapsed = tick() - start
    obs = tick()
    a = x = ref.rho(n, v, 0.0)
    rows.append(
        dict(
            t=0.0,
            op="A",
            idx=-1,
            elapsed=elapsed,
            **measure(run.y.tensors, x),
            observer_s=tick() - obs,
        )
    )
    for t, h, anchor in lift.grid(times, 0.05):
        start = tick()
        ops = lift.strang(n, v, h)
        elapsed += tick() - start
        for k, op in enumerate(ops):
            r, a, x = lift_step(run, op, a, x, k)
            elapsed += r["seconds"]
            rows.append(dict(t=t, h=h, elapsed=elapsed, **r))
            if elapsed > DEADLINES["A"]:
                rows[-1]["status"] = "budget"
                return rows, checkpoints
        if anchor:
            start = tick()
            z = run.duplicate()
            elapsed += tick() - start
            checkpoints[t] = (z, elapsed)
        obs = tick()
        phys = ref.root(ref.rho(n, v, t))
        rows.append(
            dict(
                t=t,
                h=h,
                op="A",
                idx=-1,
                elapsed=elapsed,
                split=np.linalg.norm(phys - x),
                **measure(run.y.tensors, phys),
                observer_s=tick() - obs,
            )
        )
    rows[-1]["status"] = "complete"
    return rows, checkpoints


def layer(n, v, arm, t, p, spin_state):
    obs = tick()
    a = ref.rho(n, v, t)
    x = ref.root(a)
    obs0 = tick() - obs
    st = tick()
    y = checkpoint(spin_state) if arm == "ranked" else spin_state.duplicate()
    ops = [mix(j, 3, p) for j in range(0, n - 1, 2)] if p else []
    if arm == "lift" and p > 0.5:
        ops = [item for op in ops for item in (lift.Op("w", op.j, 3, 0.0), mix(op.j, 3, 1.0 - p))]
    elapsed = tick() - st
    rows = []
    status = "complete"
    for k, op in enumerate(ops):
        if arm == "ranked":
            new, a, y, cost, status = rank_channel(y, op, k, a, DEADLINES["B"] - elapsed)
            rows.extend(new)
            elapsed += cost
        else:
            row, a, x = lift_step(y, op, a, x, k)
            rows.append(row)
            elapsed += row["seconds"]
        if elapsed > DEADLINES["B"]:
            status = "budget"
        if status != "complete":
            break
    st = tick()
    z = checkpoint(y if arm == "ranked" else y.y.tensors)
    elapsed += tick() - st
    if elapsed > DEADLINES["B"]:
        status = "budget"
    obs = tick()
    if status == "complete":
        phys = ref.bath_layer(ref.rho(n, v, t), p)
        assert np.linalg.norm(a - phys) < 1e-10
        rows.append(dict(idx=len(ops), op="endpoint", **measure(z, ref.root(phys))))
    rows[-1].update(layer_status=status, elapsed=elapsed)
    rows[-1]["observer_s"] = rows[-1].get("observer_s", 0) + obs0 + tick() - obs
    return rows, z, elapsed, status


def prepare(n, v, arm, tag, cache, path):
    rows, states = spin(n, v, arm)
    results = []
    for row in rows:
        row.update(phase="A")
    cumulative = rows[-1]["elapsed"]
    for t, (state, at) in states.items():
        for p in baths(t, v):
            group, z, bt, status = layer(n, v, arm, t, p, state)
            for row in group:
                row.update(t=t, p=p, phase="B")
            rows.extend(group)
            cumulative += bt
            k = len(results)
            key = digest(z)
            if status == "complete":
                np.savez(cache / f"{tag}-{k}.npz", *z)
            results.append(
                dict(
                    k=k,
                    t=t,
                    p=p,
                    status=status,
                    digest=key,
                    input_error=group[-1]["error"],
                    A=at,
                    B=bt,
                    cumulative_AB=cumulative,
                    rss=rss(),
                )
            )
    save(path / "steps.csv.gz", rows)
    save(path / "preparations.csv", results)
    return dict(
        rss=rss(),
        status=rows[[i for i, x in enumerate(rows) if x["phase"] == "A"][-1]]["status"],
        seconds=cumulative,
        obs=sum(r.get("observer_s", 0.0) for r in rows),
    )


def probes(n, v, producer, arm, tag, cache, path):
    output = []
    cost = observer = 0.0
    with (path / "preparations.csv").open() as file:
        items = list(csv.DictReader(file))
    for item in items:
        if item["status"] != "complete":
            continue
        k = int(item["k"])
        t, p = float(item["t"]), float(item["p"])
        with np.load(cache / f"{tag}-{k}.npz") as f:
            z = [f[f"arr_{i}"] for i in range(n)]
        key = digest(z)
        assert key == item["digest"]
        obs = tick()
        a = ref.bath_layer(ref.rho(n, v, t), p)
        x = ref.root(a)
        actual = matrix(z)
        initial = actual @ actual.conj().T
        q = quality(actual, x)
        assert abs(q.pop("error") - float(item["input_error"])) < 1e-9
        inc_skew = np.linalg.norm(actual - ref.root(initial))
        reference = tick() - obs
        st = tick()
        op = mix(n // 2 - 1, 2, Q)
        y = checkpoint(z)
        if arm == "lift":
            run = local.Adaptive(n, y=y)
            setup = tick() - st
            obs = tick()
            conversion = np.linalg.norm(matrix(run.y.tensors) - actual)
            reference += tick() - obs
            row, _, _ = lift_step(run, op, a, x, 0, initial)
            group = [row]
            elapsed = setup + row["seconds"]
            status = "complete"
        else:
            setup = tick() - st
            group, _, _, secs, status = rank_channel(y, op, 0, a, DEADLINES["P"] - setup, initial)
            elapsed = setup + secs
            conversion = 0.0
        if elapsed > DEADLINES["P"]:
            status = "budget"
        if status == "complete":
            assert abs(group[-1]["arg"] - Q) < 1e-15
        assert digest(z) == key and conversion < 1e-8
        for row in group:
            row.update(k=k, t=t, p=p, arm=arm, producer=producer, digest=key)
        group[-1].update(
            probe_status=status,
            elapsed=elapsed,
            conversion=conversion,
            inc_gap=inc_skew,
            input_skew=q["hermiticity"],
            input_negative=q["negative"],
            input_norm_drift=q["norm_drift"],
            rss=rss(),
        )
        group[-1]["observer_s"] += reference
        output.extend(group)
        observer += sum(r.get("observer_s", 0.0) for r in group)
        cost += elapsed
    save(path / f"{arm}.csv.gz", output)
    return dict(seconds=cost, obs=observer, rss=rss())


def job(args):
    threading.Thread(target=watchdog, daemon=True).start()
    assert all(
        os.environ[k] == "1"
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        )
    )
    case = args.case
    n, v = CASES[case]
    method = args.method
    arm = args.arm
    tag = f"{case}-{arm}"
    path = args.out / tag
    path.mkdir(exist_ok=True, parents=True)
    args.cache.mkdir(exist_ok=True, parents=True)
    record = path / f"{method}.json"
    assert not record.exists()
    meta = dict(case=case, n=n, v=v, producer=arm, method=method, **identity())
    if method == "prep":
        info = prepare(n, v, arm, tag, args.cache, path)
    else:
        info = probes(n, v, arm, method, tag, args.cache, path)
    record.write_text(json.dumps({**meta, **info}, indent=2) + "\n")
    print(tag, method, info, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--case", type=int, choices=range(len(CASES)))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--method", choices=["prep", *ARMS])
    args = parser.parse_args()
    if args.method:
        job(args)
        return
    for i in [args.case] if args.case is not None else range(len(CASES)):
        for arm in [args.arm] if args.arm else (ARMS if i % 2 == 0 else ARMS[::-1]):
            for method in ("prep", *ARMS):
                if not (args.out / f"{i}-{arm}" / f"{method}.json").exists():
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
                            str(i),
                            "--arm",
                            arm,
                            "--method",
                            method,
                        ],
                        check=True,
                    )


if __name__ == "__main__":
    main()
