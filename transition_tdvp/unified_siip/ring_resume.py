"""Continue an autonomous ring run from its stored root, without reference access."""

import argparse
from dataclasses import asdict, replace
import gzip
import json
from time import perf_counter
import numpy as np
from .adaptive import Config, evolve
from .solver import SolverConfig
from .ring import Adapter
from .ring_study import OUT, MARKS, aggregate
from ..root_only_certified.ring_native import fetch, pack
from ..root_only_certified.ring_observer import vector
from ..spcg_galerkin_scaling.ring_reference import references
from ..adaptive_stabilized.scan_tdvp import parity_round
from ..optimized_comparison.ring_large import translation_lower


def extend(tag, seconds=90):
    dest = OUT / f"ring_extended_{tag}.json.gz"
    if dest.exists():
        return
    with gzip.open(OUT / f"ring_{tag}.json.gz", "rt") as f:
        data = json.load(f)
    summary = data["summary"]
    n = summary["n"]
    a = summary["alpha"]
    start = summary["reached"]
    T = summary["T"]
    if start >= T:
        return
    model = Adapter(n, a, **summary["options"])
    root = fetch(np.load(OUT / f"ring_{tag}.npz"), "", n)
    model.initial = lambda: root
    values = dict(data["config"])
    values["solver"] = SolverConfig(**values["solver"])
    values.setdefault("time_first", False)
    # Preserve the positivity threshold of older driver snapshots.
    values.setdefault("positivity_tol", values["atol"])
    c = Config(**values)
    last = next(
        r
        for r in reversed(data["records"])
        if r.get("accepted") and r["kind"] != "initial"
    )
    c = replace(c, cap=last["cap"], step=last["h"], seconds=seconds, opening=0)
    roots = []
    grid = []
    records = []
    issue = None
    begin = perf_counter()
    try:
        for t, x, r in evolve(
            model, T - start, c, [v - start for v in MARKS if start < v < T]
        ):
            if r["kind"] == "initial":
                continue
            r = dict(r, t=start + t, seconds=r["seconds"] + summary["seconds"])
            if "proposed" in r:
                r["proposed"] += start
            records.append(r)
            if r["accepted"]:
                roots.append(x)
                grid.append(start + t)
    except (ArithmeticError, ValueError, MemoryError) as e:
        issue = repr(e)
    elapsed = perf_counter() - begin
    if not roots:
        raise RuntimeError((tag, issue))
    # Observer starts only after all resumed proposals have finished.
    begin = perf_counter()
    scores = []
    oracle = references(n, a, "uniform", grid)
    for j, (t, x) in enumerate(zip(grid, roots)):
        target = np.sqrt(np.maximum(next(oracle), 0))
        v = vector(x)
        row = dict(
            t=t,
            bond=x.bond,
            signed=float(np.linalg.norm(v - target)),
            negative=float(np.linalg.norm(np.minimum(v, 0))),
        )
        if t in MARKS or j == len(grid) - 1:
            floor = max(
                np.linalg.norm(
                    np.linalg.svd(target.reshape(2**k, -1), compute_uv=False)[x.bond :]
                )
                for k in range(1, n // 2 + 1)
            )
            comp, _, _ = parity_round(target, n, x.bond)
            row.update(
                rank_floor=float(floor),
                achievable=float(np.linalg.norm(comp - target)),
                translation_lower=translation_lower(x),
            )
        scores.append(row)
    data["records"] += records
    data["scores"] += scores
    summary.update(
        case=f"extended_{tag}",
        reached=grid[-1],
        complete=grid[-1] == T,
        steps=summary["steps"] + len(roots),
        rejected=summary["rejected"] + sum(not r["accepted"] for r in records),
        peak=max(q["signed"] for q in data["scores"]),
        terminal=scores[-1]["signed"],
        negative=max(q["negative"] for q in data["scores"]),
        largest_bond=max(summary["largest_bond"], max(x.bond for x in roots)),
        stages=summary["stages"] + sum(len(r.get("stages", [])) for r in records),
        seconds=summary["seconds"] + elapsed,
        offline_seconds=summary["offline_seconds"] + perf_counter() - begin,
        issue=issue,
        reason=records[-1].get(
            "reason", records[-1]["kind"] if records[-1].get("stopped") else None
        ),
        translation_lower=scores[-1]["translation_lower"],
    )
    data["continuation"] = dict(
        source=tag, from_time=start, cold_force_restart=True, config=asdict(c)
    )
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(data, f, allow_nan=False, default=lambda v: v.item())
    tmp.replace(dest)
    x, q = pack(roots[-1])
    np.savez_compressed(OUT / f"ring_extended_{tag}.npz", x=x, q=q, t=grid[-1])
    print(summary["case"], grid[-1], summary["peak"], summary["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="+")
    p.add_argument("--seconds", type=float, default=90)
    args = p.parse_args()
    for tag in args.cases:
        extend(tag, args.seconds)
    aggregate()
