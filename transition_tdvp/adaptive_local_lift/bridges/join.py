"""Join identical saved snapshots in fresh processes. Only diagnostics use exact inputs."""

import argparse
import csv
import json
from pathlib import Path
import threading
from time import perf_counter as clock

import numpy as np
from factor_tdvp.tangent_solver import matrix_to_mpo

from ...adaptive_spatial_siip.bridge import _target
from ...adaptive_spatial_siip.crossing import rss, save
from ...adaptive_spatial_siip.crossing_pair import digest
from ...adaptive_spatial_siip.crossing_reference import GUARD, metrics
from ...cmi_loss_lift.s120 import reduced
from ...compact_siip import ranked
from ...compact_siip.adaptive import tt
from ...dynamical_markov import bridge as old
from ...dynamical_markov.lift import Op
from ...dynamical_markov.model import X, TIMES
from ...dynamical_markov.reference import entropy, rho, root
from ...dynamical_markov.spatial_reference import chain_distance
from ...scaling_adaptive_siip.cross import watchdog
from .geometry import DATA, KEY, optimum, active_action
from .prepare import ARMS, BUDGET, identify, runner


def chosen_loss(density, n, k, m):
    left = reduced(density, n, range(n - k, n))
    right = reduced(density, n, range(m))
    inc = np.kron(left, right)
    end = old.channel(inc, m)
    b = [i for i in range(k + m) if i not in (k - 1, k)]
    ci = entropy(inc) + sum(entropy(x) for x in old.pair(density, n, n - 1))
    ci -= entropy(reduced(inc, k + m, b)) + 2 * entropy(density)
    loss = old.ENT - entropy(end) + entropy(inc)
    return ci, ci - loss, loss


def get_inputs(cache, out, producer, n, t, exact):
    if producer == "exact":
        tensors = [a.copy() for a in exact + exact]
        return tensors, 0.0, 0.0, 0.0
    states = []
    price, guard, obs = 0.0, 0.0, 0.0
    for copy in range(2):
        case = f"{producer}-{n}-{copy}"
        with (out / "prep" / case / "summary.csv").open() as f:
            rows = list(csv.DictReader(f))
        i = next(i for i, r in enumerate(rows) if float(r["t"]) == t)
        entry = rows[i]
        with np.load(cache / case / f"{i}.npz") as file:
            state = [file[f"arr_{j}"] for j in range(n)]
        assert digest([(t, state)]) == entry["digest"]
        if copy == 0:
            h = entry["digest"]
        else:
            assert h == entry["digest"]
        states.extend(state)
        price += float(entry["a_s"]) + float(entry["b_s"])
        obs += float(entry["observer_s"])
        guard = max(guard, float(entry["pair"]) + 2 * GUARD, float(entry["half"]) + GUARD)
    return states, price, guard, obs


def apply(arm, n, input_state):
    """Production-only interface. Operate on a copy. Return the complete MPO history."""
    start = clock()
    y = [a.copy() for a in input_state]
    if arm == "ranked":
        path, stats = ranked.expose(
            y, {n - 1: X, n: X}, old.S, policy=ranked.Policy(), seconds=BUDGET
        )
        cost = clock() - start
        return (
            path,
            None,
            dict(
                join_s=cost,
                backend=stats["backend"],
                status=stats["status"],
                forces=stats["forces"],
                work=stats["work_rank"],
            ),
        )
    # A product of two arbitrary trains needs a new orthogonality center.
    state = tt(y)
    state.center = 0
    state.move_center(2 * n - 1)
    model = runner(arm, 2 * n, state)
    left, w, gate, cut = model.step(Op("mix", n - 1, 2, old.A))
    bill = model.bill()
    result = [a.copy() for a in model.y.tensors]
    cost = clock() - start
    assert 0 < w <= bill["max_fit"] < 2 * n
    return (
        [(0.0, input_state), (old.S, result)],
        gate,
        dict(
            join_s=cost,
            backend=arm,
            status="complete",
            left=left,
            w=w,
            r=bill["max_fit"],
            rank=len(gate.rotation),
            fit_s=bill["fit_s"],
            action_s=bill["action_s"],
            compress_s=bill["compress_s"],
            cut=cut,
            unitary=bill["max_unitary_defect"],
            work=bill["work_bond"],
        ),
    )


def trial(cache, out, n, producer, arm, t):
    obs = clock()
    a = rho(n, 0.5, t, True)
    x = root(a)
    old.gatecheck(x)
    exact = matrix_to_mpo(x, n).tensors
    z, price, guard, prep_obs = get_inputs(cache, out, producer, n, t, exact)
    h = digest([(t, z)])
    elapsed = clock() - obs
    path, gate, record = apply(arm, n, z)
    obs = clock()
    assert digest([(t, z)]) == h
    trace = []
    for i, (u, y) in enumerate(path):
        err = chain_distance(y, _target(exact, u))
        drift, skew = metrics(y)
        trace.append(
            dict(
                t=t,
                i=i,
                u=u,
                err=err,
                drift=drift,
                skew=skew,
                bond=max(a.shape[2] for a in y),
                digest=digest([(u, y)]),
            )
        )
    extra = {}
    if gate is not None:
        k = n - record["left"]
        m = record["w"] - k
        ci, co, loss = chosen_loss(a, n, k, m)
        opt = optimum(x, n, k, m)
        err, outside = active_action(x, n, k, gate, m)
        assert opt <= err + 2e-7 and opt <= np.sqrt(max(0.0, -2 * np.expm1(-loss / 2))) + 2e-7
        extra.update(ci=ci, co=co, loss=loss, optimum=opt, implemented=err, outside=outside)
    common = old.losses(a, n, 2)[2]
    worst = max(trace, key=lambda r: r["err"])
    upper = max(guard, worst["err"] + 2 * GUARD)
    mode = "isolated" if producer == "exact" else "own" if producer == arm else "shared"
    complete = (
        record["status"] == "complete" and path[-1][0] == old.S and record["join_s"] <= BUDGET
    )
    row = dict(
        n=n,
        t=t,
        producer=producer,
        arm=arm,
        mode=mode,
        input_hash=h,
        input_error=trace[0]["err"],
        common=common,
        **record,
        **extra,
        prep_s=price,
        prep_upper=guard,
        prep_obs=prep_obs,
        total_s=price + record["join_s"],
        peak=worst["err"],
        worst=worst["u"],
        last=trace[-1]["err"],
        upper=upper,
        passed=complete and upper < 0.01,
        complete=complete,
        obs_s=elapsed + clock() - obs,
        rss=rss(),
    )
    return row, trace


def joins(cache, out, producer, arm, n):
    folder = out / "joins" / f"{producer}-{arm}-{n}"
    rows, steps = [], []
    times = [*KEY, *(t for t in TIMES if t not in KEY)] if producer in ("exact", arm) else KEY
    for t in times:
        row, trace = trial(cache, out, n, producer, arm, t)
        rows.append(row)
        steps.extend(trace)
        print(n, producer, arm, t, row["upper"], row["status"], row["join_s"], flush=True)
        save(folder / "summary.csv", rows)
        save(folder / "steps.csv.gz", steps)
    (folder / "meta.json").write_text(json.dumps(identify(arm, 2 * n), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("producer", choices=("exact", *ARMS))
    p.add_argument("arm", choices=ARMS)
    p.add_argument("n", type=int)
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path, default=DATA)
    a = p.parse_args()
    threading.Thread(target=watchdog, daemon=True).start()
    joins(a.cache, a.out, a.producer, a.arm, a.n)
