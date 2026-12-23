"""Prepare each numerical input twice independently. Reference-only scoring runs separately."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import threading
import sys
from time import perf_counter as clock

import numpy as np

from ...adaptive_spatial_siip.crossing import collect, exposure, flip, rss, save
from ...adaptive_spatial_siip.crossing_pair import digest
from ...adaptive_spatial_siip.crossing_reference import matrix
from ...compact_siip import ranked
from ...dynamical_markov import lift, reference
from ...dynamical_markov.lift_observe import exact_op, positive
from ...dynamical_markov.model import TIMES, X, generator, terms
from ...scaling_adaptive_siip.cross import watchdog, sources
from .geometry import DATA

ARMS = ("legacy", "ranked", "adaptive")
BUDGET = 180.0
DT = 0.05


def policy(arm, n):
    if arm == "ranked":
        return ranked.Policy()
    if arm == "legacy":
        return dict(w=min(4, n - 1), r=min(6, n - 1), cap=32)
    from ..solver import Policy

    return Policy()


def identify(arm, n):
    opt = policy(arm, n)
    body = opt if isinstance(opt, dict) else asdict(opt)
    files = sources()
    for path in [
        Path(sys.modules["__main__"].__file__).resolve(),
        Path("local_cp_large/procrustes.py").resolve(),
    ]:
        files[path.relative_to(Path.cwd()).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return dict(
        arm=arm,
        n=n,
        policy=body,
        policy_hash=hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(),
        files=files,
    )


def runner(arm, n, initial=None):
    if arm == "legacy":
        m = lift.Lift(n, **policy(arm, n))
        if initial is not None:
            m.y = initial
        return m
    from ..solver import Adaptive

    return Adaptive(n, policy=policy(arm, n), y=initial)


def pair_error(y, target):
    # QR-free stable identity for ||y otimes y − target otimes target||.
    err = np.linalg.norm(y - target)
    norm = np.vdot(y, y).real
    imag = np.vdot(y, target).imag
    return dict(
        error=err,
        pair_error=np.sqrt(
            max(0.0, 0.5 * (norm - 1) ** 2 + (norm + 1) * err**2 - 0.5 * err**4 + 2 * imag**2)
        ),
        drift=abs(np.sqrt(norm) - 1),
    )


def score(m, target):
    return dict(**pair_error(matrix(m.y.tensors), target), bond=m.y.bond_dimension())


def prepare_lift(n, arm, times):
    start = clock()
    m = runner(arm, n)
    at = clock() - start
    obs = clock()
    exact = reference.rho(n, 0.5, 0.0)
    ao = clock() - obs
    rows = []
    records = []
    for t, h, anchor in [(0.0, 0.0, False), *lift.grid(times, DT)]:
        start = clock()
        ops = lift.strang(n, 0.5, h) if h else []
        at += clock() - start
        for j, op in enumerate(ops):
            start = clock()
            _, w, gate, cut = m.step(op)
            at += clock() - start
            obs = clock()
            exact = exact_op(exact, op)
            rows.append(
                dict(
                    phase="split",
                    t=t,
                    idx=j,
                    op=op.kind,
                    cut=cut,
                    w=w,
                    **score(m, positive(exact)[0]),
                )
            )
            ao += clock() - obs
        obs = clock()
        a = reference.rho(n, 0.5, t)
        rows.append(dict(phase="A", t=t, idx=-1, **score(m, reference.root(a))))
        ao += clock() - obs
        if not anchor:
            continue
        start = clock()
        layer = m.duplicate()
        ops = lift.reconstruct(n, t)
        bt = clock() - start
        bo = 0.0
        for j, op in enumerate(ops):
            start = clock()
            _, w, gate, cut = layer.step(op)
            bt += clock() - start
            obs = clock()
            a = exact_op(a, op)
            rows.append(
                dict(
                    phase="B", t=t, idx=j, op=op.kind, cut=cut, w=w, **score(layer, positive(a)[0])
                )
            )
            bo += clock() - obs
        start = clock()
        state = [x.copy() for x in layer.y.tensors]
        bill = layer.bill()
        bt += clock() - start
        obs = clock()
        check = reference.root(reference.rho(n, 0.5, t, True))
        assert np.linalg.norm(check - positive(a)[0]) < 1e-6
        rows.append(dict(phase="B", t=t, idx=len(ops), op="endpoint", **score(layer, check)))
        bo += clock() - obs
        records.append(
            (
                t,
                state,
                dict(
                    a_s=at,
                    b_s=bt,
                    observer_s=ao + bo,
                    w=bill["max_width"],
                    r=bill["max_fit"],
                    depth=bill["depth"],
                    defect=bill["max_unitary_defect"],
                ),
            )
        )
        if at + bt > BUDGET:
            raise TimeoutError("lift preparation")
    return rows, records


def prepare_ranked(n, times):
    start = clock()
    tag = dict(n=n, V=0.5)
    h, l = terms(n, 0.5)
    g = generator(n, h, l)
    policy = ranked.Policy()
    setup = clock() - start
    states, log = ranked.evolve(
        None, [0.0, *times], g, policy=policy, strings=(h, l), seconds=BUDGET - setup
    )
    elapsed = clock() - start
    assert log["status"] == "complete"
    rows, calls = [], []
    block = collect(tag, log, states, elapsed, times[-1], -1, None, rows, calls)
    ao = calls[-1]["observer_s"]
    records = []
    for t in times:
        i = next(i for i, p in enumerate(block) if p["t"] == t)
        at = elapsed if i == len(block) - 1 else setup + block[i]["elapsed_s"]
        start = clock()
        z = [a.copy() for a in states[i][1]]
        u, det = exposure(t, 9.0)
        bt = clock() - start
        bo = 0.0
        for j in range(n // 2):
            start = clock()
            op = {2 * j: X, 2 * j + 2: X}
            path, stats = ranked.expose(z, op, u, policy=policy, seconds=BUDGET - at - bt)
            assert stats["status"] == "complete"
            z = path[-1][1]
            if det:
                z = flip(z, op)
            dt = clock() - start
            bt += dt
            collect(tag, stats, path, dt, t, j, z if det else None, rows, calls)
            bo += calls[-1]["observer_s"]
        if at + bt > BUDGET:
            raise TimeoutError("ranked preparation")
        records.append((t, z, dict(a_s=at, b_s=bt, observer_s=ao + bo)))
    return rows, records


def prepare(out, cache, arm, n, copy, times=TIMES):
    rows, records = prepare_ranked(n, times) if arm == "ranked" else prepare_lift(n, arm, times)
    case = f"{arm}-{n}-{copy}"
    folder = out / "prep" / case
    tmp = cache / case
    tmp.mkdir(exist_ok=False, parents=True)
    result = []
    for i, (t, z, rec) in enumerate(records):
        use = [r for r in rows if (r["t"] == t if r["phase"] == "B" else r["t"] <= t)]
        y = matrix(z)
        target = reference.root(reference.rho(n, 0.5, t, True))
        metrics = pair_error(y, target)
        assert abs(metrics["pair_error"] - use[-1]["pair_error"]) < 1e-7
        np.savez(tmp / f"{i}.npz", *z)
        result.append(
            dict(
                arm=arm,
                n=n,
                t=t,
                copy=copy,
                digest=digest([(t, z)]),
                rss=rss(),
                **rec,
                half=max(r["error"] for r in use),
                pair=max(r["pair_error"] for r in use),
                final_half=metrics["error"],
                final_pair=metrics["pair_error"],
                count=len(use),
            )
        )
    save(folder / "steps.csv.gz", rows)
    save(folder / "summary.csv", result)
    (folder / "meta.json").write_text(json.dumps(identify(arm, n), indent=2) + "\n")
    print(case, result[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("n", type=int)
    p.add_argument("copy", type=int)
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path, default=DATA)
    a = p.parse_args()
    threading.Thread(target=watchdog, daemon=True).start()
    prepare(a.out, a.cache, a.arm, a.n, a.copy)
