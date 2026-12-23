"""Fresh direct and larger spatial replays. Run the independent audit afterwards."""

import argparse
import hashlib
import json
import os
import resource
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from .transfer import CASES, initial, legacy, scores
from .transfer_scale import Case, grid, scale_input, scale_scores

HERE = Path(__file__).resolve().parent
OUT = HERE / "transfer_data"
THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
GUARD = 2.0e-6


def direct_grid():
    return [
        Case(
            name,
            6,
            prep,
            0.001 if prep == "vacuum" else 1.0 if prep == "thermal" else 0.0,
            0.5 if prep == "vacuum" else 1.5 if prep == "thermal" else 1.0,
        )
        for name, prep in CASES
    ]


def budget(case):
    return 180.0 if case.n == 6 else 75.0 if case.end == 8.0 else 45.0


def predeclared():
    return {
        group: [
            dict(
                id=idx,
                **asdict(c),
                clocks=c.clocks() if c.n > 6 else list(legacy.load(c.family, c.prep)[2]),
                seconds=budget(c),
            )
            for idx, c in enumerate(items)
        ]
        for group, items in (("direct", direct_grid()), ("scale", grid()))
    }


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )


def ban_archives(event, args):
    if event == "open" and isinstance(args[0], str):
        path = Path(args[0]).absolute()
        for archived in (
            "loss_siip/results",
            "dynamical_markov/legacy",
            "adaptive_spatial_siip/legacy",
        ):
            if path.is_relative_to(HERE.parent / archived) and path.suffix in (
                ".csv",
                ".gz",
                ".json",
            ):
                raise AssertionError(f"unexpected archive read from {archived}")


def forbidden(*a, **kw):
    raise AssertionError("offline control entered numerical evolution")


@contextmanager
def candidate_only():
    """Fail if key dense exports, Gaussian forces, or legacy evolution are called."""
    from factor_tdvp import tangent_solver

    from ..compact_siip import adaptive, blocks
    from ..dynamical_markov import reference
    from ..loss_siip import gaussian
    from . import transfer, transfer_scale

    calls = dict(tile_calls=0, sweep_calls=0)

    def trace(cls, key):
        def construct(*args, **kwargs):
            calls[key] += 1
            return cls(*args, **kwargs)

        return construct

    with ExitStack() as stack:
        for name, key in (("Tiled", "tile_calls"), ("RealAction", "sweep_calls")):
            stack.enter_context(patch.object(adaptive, name, trace(getattr(adaptive, name), key)))
        for mod, names in (
            (legacy, ("reference", "export_angle", "generator", "evolve")),
            (transfer, ("_contract", "scores")),
            (transfer_scale, ("scale_scores", "independent_root")),
            (blocks.FullCore, ("force",)),
            (blocks.Separable, ("force",)),
            (gaussian.Adapter, ("force",)),
            (reference, ("root", "rho")),
            (tangent_solver, ("matrix",)),
        ):
            for name in names:
                stack.enter_context(patch.object(mod, name, forbidden))
        yield calls


def trim(info):
    return {
        k: v
        for k, v in info.items()
        if v is None or isinstance(v, (str, int, float, bool, np.bool_, np.number))
    }


def summary(case, times, rows):
    for r in rows:
        r.setdefault("radius", 0.0)
        r["upper"] = r["error"] + r["radius"] + GUARD + r.get("round_guard", 0.0)
        r["checkpoint"] = int(r["t"] in times)
    peak = max(rows, key=lambda r: r["upper"])
    checkpoint = [r for r in rows if r["checkpoint"]]
    complete = [r["t"] for r in checkpoint] == list(times)
    return dict(
        complete=complete,
        peak=peak["error"],
        peak_upper=peak["upper"],
        peak_t=peak["t"],
        passed=complete and peak["upper"] < 0.01,
        final=rows[-1]["error"],
        reached=rows[-1]["t"],
        common_peak=max(r["upper"] for r in checkpoint),
        first_fail=next((r["t"] for r in rows if r["upper"] >= 0.01), None),
    )


def candidate(case, policy):
    from ..compact_siip import adaptive

    direct = case.n == 6
    y, times, g, setup = initial(case.family, case.prep) if direct else scale_input(case)
    initial_rank = max(a.shape[-1] for a in y)
    generator_rank = max(w.shape[-1] for w in g)
    with candidate_only() as calls:
        before = perf_counter()
        states, stats = adaptive.evolve(y, times, g, policy=policy, seconds=budget(case))
        elapsed = perf_counter() - before
    maxrss = rss()
    step_logs = stats.pop("steps_log")
    assert len(step_logs) == len(states) - 1
    tick = perf_counter()
    check = [(times[0], y), *states]
    submitted, *detail = (
        scores(case.family, case.prep, check) if direct else scale_scores(case, check)
    )
    for idx, (row, (t, cores)) in enumerate(zip(detail, states)):
        assert t == row["t"]
        row.update(bond=max(a.shape[-1] for a in cores))
        if not idx:
            row["submitted_error"] = submitted["error"]
            assert abs(submitted.get("radius", 0.0) - row.get("radius", 0.0)) < 1.0e-12
            row["round_guard"] = max(0.0, submitted["error"] - row["error"])
        if idx:
            row.update({"step_" + k: v for k, v in trim(step_logs[idx - 1]).items()})
    setup["observer_s"] += perf_counter() - tick
    total = elapsed + setup["prepare_s"] + setup["conversion_s"] + setup["generator_s"]
    status = summary(case, times, detail)
    assert not status["complete"] or stats["status"] == "complete"
    info = {**trim(stats), **setup, **status, **calls}
    info.update(
        solver="spatial",
        initial_rank=initial_rank,
        generator_rank=generator_rank,
        rss_mib=maxrss,
        observer_rss_mib=rss(),
        total_s=total,
        driver_s=elapsed,
        budget_s=budget(case),
        fallback=stats.get("fallback", 0),
    )
    return info, detail


def control(case, solver):
    info, detail, _ = legacy.run((case.family, case.prep), solver)
    for r in detail:
        for k in ("family", "prep", "n", "solver"):
            r.pop(k, None)
    times = legacy.load(case.family, case.prep)[2]
    status = summary(case, times, detail)
    info.update(status)
    info.update(
        backend=("Gaussian" if solver == "legacy" and case.family == "pump" else solver),
        total_s=info["setup"] + info["seconds"],
        observer_s=info["observer"],
        rss_mib=rss(),
        status="complete",
    )
    return trim(info), detail


def encoding(v):
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(str(type(v)))


def item(out, group, idx):
    from ..compact_siip import adaptive

    policy = adaptive.Policy()
    case = (direct_grid() if group == "direct" else grid())[idx]
    orders = (
        [
            ("legacy", "spatial", "full-core"),
            ("full-core", "spatial", "legacy"),
            ("legacy", "full-core", "spatial"),
        ]
        if group == "direct"
        else [("spatial",)]
    )
    records = []
    for rep, order in enumerate(orders):
        for method in order:
            info, rows = candidate(case, policy) if method == "spatial" else control(case, method)
            print(
                group,
                idx,
                case.family,
                case.prep,
                rep,
                method,
                info["status"],
                info["peak_upper"],
                info["reached"],
                info["total_s"],
                flush=True,
            )
            records.append(dict(rep=rep, info=info, rows=rows))
    import gzip

    # The exact solver sources are linked to the replay, irrespective of later reporting commits.
    hashes = {}
    for file in [
        Path(adaptive.__file__),
        HERE / "transfer.py",
        HERE / "transfer_scale.py",
        HERE / "transfer_runs.py",
    ]:
        hashes[str(file.relative_to(HERE.parent))] = hashlib.sha256(file.read_bytes()).hexdigest()
    data = dict(
        case=asdict(case), idx=idx, group=group, hashes=hashes, policy=asdict(policy), runs=records
    )
    name = f"{group}_{idx:02d}.json.gz"
    out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, default=encoding, separators=(",", ":"), allow_nan=False)
    (out / name).write_bytes(gzip.compress(payload.encode(), mtime=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=("declare", "direct", "scale"))
    parser.add_argument("indices", type=int, nargs="*")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if any(os.environ.get(t) != "1" for t in THREADS):
        raise RuntimeError("single thread required")
    sys.addaudithook(ban_archives)
    if args.group == "declare":
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "cases.json").write_text(json.dumps(predeclared(), indent=2) + "\n")
        return
    for k in args.indices or range(len(CASES) if args.group == "direct" else len(grid())):
        item(args.out, args.group, k)


if __name__ == "__main__":
    main()
