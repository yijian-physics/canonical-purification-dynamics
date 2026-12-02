"""Run and audit connected physical MPO Galerkin trajectories from vacuum."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from time import perf_counter
import numpy as np
from .spin_native import native_evolve
from .spin_runs import OUT, write_rows


def run(spec):
    tag = "tn_" + "_".join(str(x).replace(".", "p") for x in spec)
    n, cap, mesh, stop, shift, rtol, opening, order, *opt = spec
    begin = perf_counter()
    states, rows = native_evolve(
        n,
        cap,
        mesh,
        stop,
        opening,
        order,
        shift=shift,
        rtol=rtol,
        budget=260.0,
        rk=opt[0] if opt else 2,
        maxiter=opt[1] if opt else 24,
        plateau=bool(opt[2]) if len(opt) > 2 else False,
        balancing=bool(opt[3]) if len(opt) > 3 else False,
    )
    elapsed = perf_counter() - begin
    dest = OUT / "connected"
    dest.mkdir(exist_ok=True, parents=True)
    arrays = {}
    scores = []
    from .observers import score

    for i, (t, x) in enumerate(states.items()):
        if n <= 9:
            report = score("s120", t, x, basis="x")
        else:
            report = (
                score("s120", t, x, basis="x", dense_limit=10)
                if n == 10
                else score("s120", t, x, basis="x")
            )
        nr = (
            0
            if t == 0
            else sum(a["kind"] == "tdvp" and a["t"] <= t + 1e-12 for a in rows)
        )
        scores.append(
            dict(
                t=t,
                steps=int(nr),
                **{
                    k: report.get(k)
                    for k in (
                        "signed_actual",
                        "signed_lower",
                        "signed_upper",
                        "method",
                        "scoring_seconds",
                    )
                },
            )
        )
        for j, core in enumerate(x.tensors):
            arrays[f"r{i}_{j}"] = core
    tmp = dest / (tag + ".json.gz.tmp")
    with gzip.open(tmp, "wt") as stream:
        json.dump(
            dict(spec=spec, rows=rows, scores=scores, evolution_seconds=elapsed),
            stream,
            allow_nan=False,
        )
    tmp.replace(dest / (tag + ".json.gz"))
    np.savez_compressed(dest / (tag + ".npz"), times=list(states), n=n, **arrays)
    print(
        tag,
        rows[-1]["kind"],
        list(states)[-1],
        len(rows),
        max(s["signed_upper"] for s in scores),
        round(elapsed, 2),
        flush=True,
    )


def specs(group):
    h = 2**-10
    if group == "grid":
        return [(n, 4, 1.0, 8.0, 0.005, 0.0001, h, 3) for n in (3, 4, 5, 6, 8, 10)]
    if group == "balanced":
        return [
            (6, 4, 1.0, 8.0, 0.005, 0.0001, h, 3, 2, 24, 0, 1),
            (12, 4, 1.5, 8.0, 0.005, 0.0001, h, 2, 2, 24, 0, 1),
        ]
    if group == "long":
        return [(8, 4, 1.0, 32.0, 0.005, 0.0001, h, 3)] + [
            (n, c, 1.5, 32.0, 0.005, 0.0001, h, 2, 2, 24, 1)
            for n, c in ((8, 4), (16, 4), (32, 3))
        ]
    if group == "refined":
        return [
            (n, c, mesh, 8.0, 1e-7, 1e-9, opening, 4, 4, 100)
            for n, c, mesh, opening in (
                (4, 8, 0.5, h),
                (4, 16, 0.5, h),
                (4, 8, 0.5, h / 4),
                (6, 8, 0.75, h),
            )
        ]
    if group == "large":
        return [
            (n, c, 1.5, 8.0, 0.005, 0.0001, h, 2)
            for n, c in ((12, 4), (16, 4), (24, 3), (32, 3))
        ]
    if group == "rk4":
        return [
            (n, c, 1.0, 8.0, s, 1e-8, h, 4, 4, 70)
            for n, c, s in (
                (3, 4, 1e-6),
                (4, 4, 1e-6),
                (4, 8, 1e-6),
                (6, 6, 0.00005),
                (8, 6, 0.00005),
            )
        ]
    if group == "small":
        return [(n, 4, 1.0, 32.0, 0.005, 0.0001, h, 3) for n in (2, 4, 6)] + [
            (4, 6, 1.0, 8.0, 0.0003, 1e-7, h, 4)
        ]
    if group == "controls":
        return [
            (n, cap, mesh, 8.0, shift, rtol, h, 3)
            for n, cap, mesh, shift, rtol in (
                (4, 4, 0.5, 0.005, 0.0001),
                (6, 4, 0.5, 0.005, 0.0001),
                (4, 4, 2.0, 0.005, 0.0001),
                (6, 6, 1.0, 0.001, 1e-6),
                (8, 6, 1.0, 0.001, 1e-6),
                (4, 4, 1.0, 0.0001, 1e-7),
            )
        ]
    return []


def aggregate():
    entries = []
    for path in sorted((OUT / "connected").glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            p = json.load(f)
        n, cap, mesh, stop, shift, rtol, opening, order, *opt = p["spec"]
        for item in p["scores"]:
            t = item["t"]
            prev = [r for r in p["rows"] if r["kind"] == "tdvp" and r["t"] <= t + 1e-12]
            entries.append(
                dict(
                    file=path.name,
                    n=n,
                    cap=cap,
                    mesh=mesh,
                    target=stop,
                    shift=shift,
                    rtol=rtol,
                    opening=opening,
                    order=order,
                    integrator_order=opt[0] if opt else 2,
                    maxiter=opt[1] if opt else 24,
                    plateau=bool(opt[2]) if len(opt) > 2 else False,
                    balancing=bool(opt[3]) if len(opt) > 3 else False,
                    final_status=p["rows"][-1]["kind"],
                    **item,
                    max_relative_projected_residual=max(
                        (
                            r[k]["projected_residual"] / max(1e-13, r[k]["source_norm"])
                            for r in prev
                            for k in ("first", "midpoint", "third", "fourth")
                            if k in r
                        ),
                        default=0.0,
                    ),
                    evolution_seconds=p["evolution_seconds"],
                )
            )
    write_rows(OUT / "connected_scaling.csv", entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "group",
        choices=(
            "grid",
            "small",
            "controls",
            "rk4",
            "large",
            "refined",
            "long",
            "balanced",
            "aggregate",
        ),
    )
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.group == "aggregate":
        aggregate()
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run, specs(args.group)))
