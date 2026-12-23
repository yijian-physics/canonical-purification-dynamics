"""One isolated transfer per process, with the original adapters and observers.

Use this driver by filename so imports can come from a detached baseline checkout.
The same constructor/action counters and process guard run on both sides.
"""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = "33327cc9c4e3f408e7463afcfb8513d8debcef3d"
LIMIT_MIB = 2048


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(*series):
    h = hashlib.sha256()
    for array in (a for cores in series for a in cores):
        h.update(str((array.shape, array.dtype.str)).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def measured(run, alg, case, policy):
    y, times, g, setup = (
        run.initial(case.family, case.prep) if case.n == 6 else run.scale_input(case)
    )
    fingerprint = inputs(y, g)
    counters = dict(tile_calls=0, sweep_calls=0, local_calls=0, action_count=0, action_s=0.0)

    def wrap(cls, key):
        class Timed(cls):
            def __init__(self, *a, **kw):
                counters[key] += 1
                super().__init__(*a, **kw)

            def __call__(self, *a, **kw):
                if run.rss() > LIMIT_MIB:
                    raise ArithmeticError("RSS limit")
                start = perf_counter()
                v = super().__call__(*a, **kw)
                counters["action_s"] += perf_counter() - start
                counters["action_count"] += 1
                return v

        return Timed

    names = ("Tiled", "RealAction", "CommutingAction")
    classes = [getattr(alg, name, None) for name in names]
    with run.candidate_only(), ExitStack() as stack:
        for name, cls, key in zip(names, classes, ("tile_calls", "sweep_calls", "local_calls")):
            if cls is not None:
                stack.enter_context(patch.object(alg, name, wrap(cls, key)))
        start = perf_counter()
        states, stats = alg.evolve(y, times, g, policy=policy, seconds=run.budget(case))
        elapsed = perf_counter() - start
    peak = run.rss()
    assert inputs(y, g) == fingerprint
    assert len(states) == len(stats["steps_log"]) + 1
    tick = perf_counter()
    check = [(times[0], y), *states]
    initial, *rows = (
        run.scores(case.family, case.prep, check) if case.n == 6 else run.scale_scores(case, check)
    )
    assert len(rows) == len(states)
    assert initial.get("radius", 0.0) == rows[0].get("radius", 0.0)
    rows[0].update(
        submitted_error=initial["error"], round_guard=max(0.0, initial["error"] - rows[0]["error"])
    )
    for r, (t, cores) in zip(rows, states):
        assert t == r["t"]
        r.update(
            bond=max(a.shape[-1] for a in cores),
            ranks=[a.shape[-1] for a in cores[:-1]],
            history_bytes=sum(a.nbytes for a in cores),
            fingerprint=inputs(cores),
        )
    for r, step in zip(rows[1:], stats.pop("steps_log")):
        r.update({"step_" + k: v for k, v in step.items()})
    setup["observer_s"] += perf_counter() - tick
    total = elapsed + setup["prepare_s"] + setup["conversion_s"] + setup["generator_s"]
    summary = run.summary(case, times, rows)
    info = {**stats, **counters, **setup, **summary}
    info.update(
        solver="spatial",
        solver_module=alg.__name__,
        input_hash=fingerprint,
        initial_rank=max(a.shape[-1] for a in y),
        generator_rank=max(w.shape[-1] for w in g),
        rss_mib=peak,
        observer_rss_mib=run.rss(),
        limit_mib=LIMIT_MIB,
        total_s=total,
        driver_s=elapsed,
        budget_s=run.budget(case),
        history_bytes=sum(r["history_bytes"] for r in rows),
        fallback=stats.get("fallback", 0),
    )
    assert peak <= LIMIT_MIB or not info["complete"]
    return dict(info=info, rows=rows, submitted=initial)


def run_one(args):
    checkout = args.checkout.resolve()
    sys.path[0] = str(checkout)
    from transition_tdvp.adaptive_spatial_siip import transfer_runs as run

    if args.method == "base":
        from transition_tdvp.compact_siip import adaptive as alg

        assert (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            == BASE
        )
        assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=checkout)
    else:
        from transition_tdvp.compact_siip import scaling as alg
    assert Path(alg.__file__).resolve().is_relative_to(checkout)
    if any(os.environ.get(k) != "1" for k in run.THREADS):
        raise RuntimeError("single thread required")
    sys.addaudithook(run.ban_archives)
    case = (run.direct_grid() if args.group == "direct" else run.grid())[args.index]
    spec = run.predeclared()[args.group][args.index]
    policy = alg.Policy()
    record = measured(run, alg, case, policy)
    hashes = {}
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and path.endswith(".py") and Path(path).resolve().is_relative_to(checkout):
            path = Path(path).resolve()
            hashes[path.relative_to(checkout).as_posix()] = digest(path)
    data = dict(
        base=BASE,
        method=args.method,
        group=args.group,
        spec=spec,
        driver=digest(Path(__file__)),
        hashes=hashes,
        policy=asdict(policy),
        **record,
    )
    out = args.out / args.method
    out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, default=run.encoding, allow_nan=False, separators=(",", ":"))
    with (out / f"{args.group}_{args.index:02d}.json.gz").open("xb") as stream:
        stream.write(gzip.compress(payload.encode(), mtime=0))
    info = record["info"]
    print(
        args.method,
        args.group,
        args.index,
        case.family,
        case.prep,
        info["status"],
        info["reached"],
        info["peak_upper"],
        round(info["total_s"], 2),
        round(info["rss_mib"], 1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("base", "candidate"))
    p.add_argument("--checkout", type=Path, default=HERE.parents[1])
    p.add_argument("--out", type=Path, default=HERE / "transfer_data")
    p.add_argument("--group", choices=("direct", "scale"))
    p.add_argument("--index", type=int)
    args = p.parse_args()
    if args.index is None:
        for group, n in (("direct", 6), ("scale", 22)):
            if args.group and group != args.group:
                continue
            for i in range(n):
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        __file__,
                        args.method,
                        "--checkout",
                        str(args.checkout),
                        "--out",
                        str(args.out),
                        "--group",
                        group,
                        "--index",
                        str(i),
                    ],
                    check=True,
                )
    else:
        assert args.group
        run_one(args)
