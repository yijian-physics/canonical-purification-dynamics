"""Paired isolated trials. One independent process per seed and physical case."""

import argparse
import json
import threading
from time import perf_counter as tick
from hashlib import sha256
from dataclasses import replace

import numpy as np
from ...adaptive_spatial_siip.crossing import save, rss
from ...compact_siip.adaptive import tt
from ...compact_siip.tensor import distance
from ...dynamical_markov.lift import Op
from ...scaling_adaptive_siip.cross import watchdog
from .physics import (
    HERE,
    CASES,
    DEPTHS,
    SEEDS,
    br,
    ref,
    local,
    ranked,
    make,
    sequence,
    SWAP,
    sources,
    tn,
)

LIMIT = 4.0


def digest(raw):
    return sha256(b"".join(t.tobytes() for t in raw)).hexdigest()


def cuts(raw, name):
    y = tt(raw)
    y.move_center(0)
    for i in range(len(raw) - 1):
        x = y.tensors[i]
        u, s, v = np.linalg.svd(x.reshape(-1, x.shape[2]), full_matrices=False)
        y.tensors[i] = u.reshape(*x.shape[:2], len(s))
        y.tensors[i + 1] = np.tensordot(s[:, None] * v, y.tensors[i + 1], axes=(1, 0))
        a = s * s
        prob = a[a > 0] / a.sum()
        tail = np.r_[np.cumsum(a[::-1])[::-1], 0.0]
        yield dict(
            kind=name,
            cut=i + 1,
            norm=np.linalg.norm(s),
            entropy=-prob @ np.log(prob),
            r01=np.sum(tail > 1e-4),
            r001=np.sum(tail > 1e-6),
            **{"tail" + str(k): a[k:].sum() for k in (4, 8, 16, 32)},
        )


def trials(kind, y, j):
    start = tick()
    if kind == "ranked":
        path, s = ranked.expose(
            [a.copy() for a in y],
            {j: ref.X, j + 1: ref.X},
            br.S,
            policy=ranked.Policy(),
            seconds=LIMIT,
        )
        cost = tick() - start
        fields = "backend status forces retries max_rank work_rank max_dim max_res matvecs iterations setup_s solve_s source_s retract_s action_s opening_s".split()
        stats = {k: s.get(k, 0) for k in fields}
        stats["work"] = max([d.get("work", 0) for d in s.get("details", [])] + [stats["work_rank"]])
        stats["methods"] = ",".join(sorted({d["method"] for d in s.get("details", [])}))
        stats["per_action_s"] = stats["action_s"] / stats["matvecs"] if stats["matvecs"] else None
        return path, None, dict(arm=kind, cost=cost, **stats)
    policy = local.Policy()
    if kind != "v2":
        w, r = map(int, kind.split("/"))
        policy = replace(policy, w=w, r=r, fixed=True)
    model = local.Adaptive(len(y), policy=policy, y=y)
    l, w, g, cut = model.step(Op("mix", j, 2, br.A))
    stats = model.bill()
    entry = model.history[-1]
    path = [(0.0, y), (br.S, model.y.tensors)]
    cost = tick() - start
    fields = "fit_s action_s compress_s root_s polar_s marginal_s check_s max_bond work_bond max_unitary_defect depth".split()
    q = entry["queries"]
    assert l == j - (w - 2) // 2 and entry["r"] < len(y) and stats["max_unitary_defect"] < 1e-8
    return (
        path,
        g,
        dict(
            arm=kind,
            cost=cost,
            backend="unitary",
            status="complete",
            left=l,
            w=w,
            r=entry["chosen_r"],
            query_lo=entry["off"],
            query_r=entry["r"],
            probe_w=max(v["w"] for v in q),
            queried=" ".join(f"{v['left']}:{v['w']}@{v['off']}:{v['r']}" for v in q),
            fits=len(q),
            cut=cut,
            displacement=entry["displacement"],
            gate_rank=entry["gate_rank"],
            **{k: stats[k] for k in fields},
        ),
    )


def spectra_error(a, b):
    # Pair sums inherit twice the single-spectrum maximum perturbation.
    return max(max(abs(u - v)) for u, v in zip(a, b))


def evaluate(frame, mode, seed, depth, initial):
    t = tick()
    g = frame.geometry(frame.w)
    g4 = frame.geometry(4)
    sig = frame.spectra()
    marg = frame.window(frame.r)
    goal = frame.target(br.S)
    motion = distance(tt(goal), tt(frame.raw))
    if not depth:
        initial.update(spectra=sig, geom=g, marg=marg, motion=motion)
    spread = spectra_error(sig, initial["spectra"])
    drift = np.linalg.norm(marg - initial["marg"])
    change = max(abs(g[k] - initial["geom"][k]) for k in g)
    assert spread < 1e-11 and change < 2e-7 and abs(motion - initial["motion"]) < 1e-7
    if mode == "preserve":
        assert drift < 1e-11
    rows = []
    delta = tn.add(tt(goal), tt(frame.raw), beta=-1).tensors
    for key, raw in zip(("input", "goal", "update"), (frame.raw, goal, delta)):
        rows.extend(cuts(raw, key))
    summary = dict(
        **g,
        ci4=g4["ci"],
        co4=g4["co"],
        loss4=g4["loss"],
        opt4=g4["optimum"],
        motion=motion,
        geometry_drift=change,
        motion_drift=abs(motion - initial["motion"]),
        fit_drift=drift,
        spectra_error=spread,
        sylvester_bound=2 * np.sqrt(spread),
        bond=max(a.shape[-1] for a in frame.raw),
        bond_cube=sum(a.shape[-1] ** 3 for a in frame.raw[:-1]),
        fit_bond=max(
            a.shape[-1]
            for a in frame.raw[frame.n // 2 - frame.r // 2 : frame.n // 2 + frame.r // 2 - 1]
        ),
        **{
            k + "_r001": max(r["r001"] for r in rows if r["kind"] == k)
            for k in ("input", "goal", "update")
        },
        **{
            k + "_sum001": sum(r["r001"] for r in rows if r["kind"] == k)
            for k in ("input", "goal", "update")
        },
        cut_s=tick() - t,
    )
    return rows, summary


def step(frame, mode, seed, depth, initial, ids, prep):
    t = tick()
    err = frame.export()
    prep += tick() - t - frame.observation
    hashed = digest(frame.raw)
    margin = 2e-6 * len(frame.x) + err + 2e-8
    prefix = dict(**ids, d=depth)
    raw, geom = evaluate(frame, mode, seed, depth, initial)
    arms = ["v2", "4/6", "ranked"]
    if frame.n > 8:
        arms.insert(2, "6/8")
    results = []
    for order, arm in enumerate(arms if seed % 2 else reversed(arms)):
        path, gate, rec = trials(arm, frame.raw, frame.j)
        stop = tick()
        assert digest(frame.raw) == hashed
        steps = [distance(tt(y), tt(frame.target(u))) for u, y in path]
        assert steps[0] < 1e-11
        peak = max(steps)
        complete = path[-1][0] == br.S and rec["cost"] <= LIMIT and rec["status"] == "complete"
        if gate:
            if frame.n == 7:
                from .physics import unfold

                x = unfold(frame.x[0], frame.n, rec["left"], rec["w"])
                rec["outside"] = np.linalg.norm(x - gate.basis @ (gate.basis.conj().T @ x))
            w, r = rec["w"], rec["r"]
            geom2 = frame.geometry(w)
            raw_error = frame.apply(gate, w)
            renewal = frame.fresh(w, r)
            assert (
                min(raw_error, renewal) + 2e-7 >= geom2["optimum"]
                and abs(steps[-1] - raw_error) <= rec["displacement"] + 1e-7
            )
            rec.update(
                actual_loss=geom2["loss"],
                actual_opt=geom2["optimum"],
                before=raw_error,
                fresh=renewal,
            )
        decision = (
            "pass"
            if complete and peak + margin < 0.01
            else "loss"
            if peak - margin >= 0.01
            else "budget"
            if not complete
            else "inconclusive"
        )
        results.append(
            dict(
                **prefix,
                **geom,
                **rec,
                order=order,
                prep=prep,
                conversion=err,
                margin=margin,
                setup_digest=hashed,
                final_digest=digest(path[-1][1]),
                last=path[-1][0],
                errors=" ".join(f"{s:.14g}" for s in steps),
                peak=peak,
                upper=peak + margin,
                decision=decision,
                complete=complete,
                total=prep + rec["cost"],
                observer=geom["cut_s"] + frame.observation + tick() - stop,
                rss_mib=rss(),
            )
        )
    return results, [dict(**prefix, **r) for r in raw]


def run(case, mode, seed, out):
    np.seterr(invalid="raise")
    sources()
    t = tick()
    frame = make(case)
    stream = sequence(case, mode, seed)
    charge = tick() - t
    results = []
    detail = []
    nops = 0
    initial = {}
    tau, p, v, _ = CASES[case]
    for depth in range(1 + max(DEPTHS)):
        t = tick()
        layer = next(stream)
        frame.rotate(layer)
        charge += tick() - t
        nops += len(layer)
        if depth not in DEPTHS:
            continue
        ids = dict(
            case=case,
            mode=mode,
            seed=seed,
            n=frame.n,
            j=frame.j,
            W=frame.w,
            R=frame.r,
            tau=tau,
            p=p,
            V=v,
            ops=nops,
        )
        rows, cuts = step(frame, mode, seed, depth, initial, ids, charge)
        print(
            case,
            mode,
            seed,
            depth,
            rows[0]["bond"],
            [(x["arm"], round(x["cost"], 4), round(x["upper"], 7)) for x in rows],
            flush=True,
        )
        results.extend(rows)
        detail.extend(cuts)
    for key, rows in zip(("cuts", "rows"), (detail, results)):
        save(out / f"{case}-{mode}-{seed}-{key}.csv.gz", rows)


def swap():
    frame = make("bridge_low", 1)
    records = []
    for i in (0, 1):
        err = frame.export()
        records.append(dict(moved=i, conversion=err, **frame.geometry(6), fitted=frame.fresh(6, 8)))
        if not i:
            frame.rotate([(0, SWAP), (10, SWAP), (1, SWAP), (9, SWAP)])
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=list(CASES) + ["swap"])
    parser.add_argument("mode", nargs="?", choices=["preserve", "change"])
    parser.add_argument("seed", nargs="?", type=int)
    parser.add_argument("--out", type=type(HERE), default=HERE / "data")
    args = parser.parse_args()
    threading.Thread(target=watchdog, daemon=True).start()
    if args.case == "swap":
        save(args.out / "swap.csv", swap())
    else:
        run(args.case, args.mode, args.seed, args.out)
