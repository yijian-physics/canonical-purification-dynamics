"""Continue the two censored N14 ambient-cross trials from their archived numerical state."""

from dataclasses import asdict, replace
from hashlib import sha256
from time import perf_counter
import gzip
import json
import resource
import sys
import numpy as np
from .ring_runs import OUT, GRID, Case, one_step, pack, fetch
from ..root_only_certified import ring_tt as tt
from ..root_only_certified.ring_observer import vector
from ..spcg_galerkin_scaling.ring_reference import references
from ..adaptive_stabilized.scan_tdvp import parity_round


def run(h, allowance=220, second=False):
    base = Case(
        n=14,
        cap=32,
        work=48,
        arm="A",
        metric="cross",
        h=h,
        budget=230.0,
        group="rescue",
        refined=True,
    )
    if second:
        base = replace(base, group="continued", budget=base.budget + 220)
    c = replace(
        base,
        group="finished" if second else "continued",
        budget=base.budget + allowance,
    )
    dest = OUT / (c.name + ".json.gz")
    if dest.exists():
        return
    if c.strict or c.initial_cap or c.arm != "A" or c.metric != "cross":
        raise ValueError("Only memoryless, fixed-cap ambient crossing is supported")
    oldfile = OUT / (base.name + ".json.gz")
    with gzip.open(oldfile, "rt") as f:
        q = json.load(f)
    if q["status"] != "wall_budget":
        raise ValueError("only resume a wall-clock censor")
    archive = OUT / (base.name + ".npz")
    tick = perf_counter()
    tt.FAST_REDUCE.set(True)
    with np.load(archive) as z:
        arr = {k: z[k] for k in z.files}
        x = fetch(z, z["indices"][-1], c.n)
    t = q["reached"]
    prefix = len(q["scored"])
    times = []
    states = []
    status = "complete"
    records = list(q["records"])
    for end in sorted({c.T, *[a for a in GRID if t < a < c.T]}):
        while t < end - 1e-12:
            h = min(c.h, end - t)
            t0 = perf_counter()
            try:
                y, _, stages, loss = one_step(x, None, h, c.cap, c, tick + allowance)
                lo, _, _ = tt.positivity(y, visits=2048)
                if lo <= 0:
                    raise ArithmeticError("stored_sign_unresolved")
            except (ArithmeticError, TimeoutError, np.linalg.LinAlgError) as e:
                status = str(e)
                records.append(
                    dict(
                        accepted=False,
                        t=t,
                        h=h,
                        reason=status,
                        seconds=perf_counter() - t0,
                        stages=getattr(e, "stages", []),
                    )
                )
                break
            t = end if h == end - t else t + h
            x = y
            states.append(x)
            times.append(t)
            records.append(
                dict(
                    t=t,
                    h=h,
                    accepted=True,
                    loss=loss,
                    cap=c.cap,
                    root_bond=x.bond,
                    lower=lo,
                    stages=stages,
                    seconds=perf_counter() - t0,
                )
            )
        if status != "complete":
            break
    elapsed = perf_counter() - tick
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1048576 if sys.platform == "darwin" else 1024
    )
    score_time = perf_counter()
    scores = list(q["scored"])
    ids = list(arr["indices"])
    stored = list(arr["times"])
    for j, (t, x, p) in enumerate(
        zip(times, states, references(c.n, c.alpha, "uniform", times)), prefix
    ):
        a = vector(x)
        ex = np.sqrt(np.maximum(p, 0))
        err = float(np.linalg.norm(a - ex))
        row = dict(
            t=t,
            lower=err,
            upper=err,
            density_l1=float(np.linalg.norm(a * a - p, 1)),
            negative=float(np.linalg.norm(np.minimum(a, 0))),
            norm=float(np.linalg.norm(a)),
        )
        if t in GRID or t == times[-1]:
            row["rank_floor"] = max(
                float(
                    np.linalg.norm(
                        np.linalg.svd(ex.reshape(2**i, -1), compute_uv=False)[x.bond :]
                    )
                )
                for i in range(1, c.n // 2 + 1)
            )
            row["achievable"] = float(
                np.linalg.norm(ex - parity_round(ex, c.n, x.bond)[0])
            )
            ids.append(j)
            stored.append(t)
            arr[f"x{j}"], arr[f"q{j}"] = pack(x)
        scores.append(row)
    arr.update(indices=np.array(ids), times=np.array(stored))
    np.savez_compressed(OUT / (c.name + ".npz"), **arr)
    result = dict(
        case=asdict(c),
        parent=oldfile.name,
        parent_sha256=sha256(archive.read_bytes()).hexdigest(),
        prefix_seconds=q["elapsed"],
        records=records,
        scored=scores,
        reached=scores[-1]["t"],
        status=status,
        elapsed=q["elapsed"] + elapsed,
        scoring_seconds=q["scoring_seconds"] + perf_counter() - score_time,
        rss_mib=max(rss, q["rss_mib"]),
    )
    with gzip.open(dest, "wt") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
    print(
        c.name,
        status,
        result["reached"],
        max(v["upper"] for v in scores),
        result["elapsed"],
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("h", type=float, choices=(0.22, 0.14))
    p.add_argument("--second", action="store_true")
    args = p.parse_args()
    run(args.h, allowance=165 if args.second else 220, second=args.second)
