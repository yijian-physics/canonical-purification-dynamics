"""Run an isolated arm of the physical crossing experiment.

Run this file from the solver checkout (including a clean baseline tree).
All numerical and physical imports are resolved relative to that checkout.
"""

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

PIN = "33327cc9c4e3f408e7463afcfb8513d8debcef3d"
ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))

import numpy as np

from transition_tdvp.compact_siip import adaptive
from transition_tdvp.adaptive_spatial_siip import (
    accuracy_trials,
    crossing,
    crossing_grid,
    crossing_pair,
    crossing_halfmix,
    crossing_reference,
)
from transition_tdvp.dynamical_markov.model import TIMES, generator, terms


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    """Hash imported physical adapters and kernels, with paths relative to their checkout."""
    where = Path(adaptive.__file__).resolve().parents[2]
    assert where == Path.cwd().resolve()
    files = [
        Path(m.__file__).resolve()
        for name, m in list(sys.modules.items())
        if name.startswith(("transition_tdvp.", "factor_tdvp."))
        and getattr(m, "__file__", "").endswith(".py")
    ]
    return {p.relative_to(where).as_posix(): digest(p) for p in sorted(files)}


def watchdog():
    while True:
        if crossing.rss() >= 2048:
            print("RSS stop at 2 GiB", file=sys.stderr, flush=True)
            os._exit(77)
        threading.Event().wait(0.15)


def guard_archive(event, args):
    if event == "open" and isinstance(args[0], str):
        f = Path(args[0]).absolute()
        if f.suffix in (".gz", ".csv", ".json", ".npz") and f.is_relative_to(Path.cwd()):
            if (args[1] or "r").startswith("r"):
                raise AssertionError(f"unexpected data read {f}")


def cases():
    for row in crossing_grid.grid():
        n, v, mode = int(row[0]), float(row[1]), row[3]
        refined = mode == "refined"
        yield (
            f"{mode}_{n}_{v:g}",
            dict(
                n=n,
                V=v,
                mode=mode,
                seconds=float(row[row.index("--seconds") + 1]),
                until=8.0 if mode == "long" else 1.2,
                spin_only="--spin-only" in row,
                limit=11.0 if refined else 9.0,
                join_repeats=(1 if refined else 3)
                if n in (5, 7) and "--spin-only" not in row
                else 0,
                trial=0,
            ),
        )
    for seed in (7241, 197863):
        yield f"rotated_{seed}", dict(seed=seed, seconds=180.0)
    for name in ("halfmix", "pair"):
        yield name, {}


def folder(parent, case):
    if case.startswith(("rotated", "halfmix", "pair")):
        return parent / case
    name, n, v = case.split("_")
    return parent / f"{name}_candidate_{n}_{v}_0"  # inherited crossing_audit convention


def rotated(seed, seconds, solver, policy, path):
    tick = perf_counter()
    n = 7
    rng = np.random.default_rng(seed)
    axes = [np.diag(np.exp([1j * r / 2, -1j * r / 2])) for r in rng.uniform(-np.pi, np.pi, n)]

    def change(rows):
        return [
            (
                float(c * rng.uniform(0.85, 1.15)),
                {i: axes[i] @ a @ axes[i].conj().T for i, a in ops.items()},
            )
            for c, ops in rows
        ]

    h, l = map(change, terms(n, 0.5))
    clocks = [0.0, *TIMES]
    states, s = solver.evolve(
        None, clocks, generator(n, h, l), policy=policy, strings=(h, l), seconds=seconds
    )
    work = perf_counter() - tick
    start = perf_counter()
    goals = accuracy_trials.observe(n, h, l, [t for t, _ in states])
    rows = []
    for i, ((t, y), g) in enumerate(zip(states, goals)):
        a = crossing_reference.matrix(y)
        ev = np.linalg.eigvalsh((a + a.conj().T) / 2)
        info = crossing.scalar(s["steps_log"][i - 1]) if i else {}
        rows.append(
            dict(
                **info,
                t=t,
                idx=i,
                error=np.linalg.norm(a - g),
                delta=crossing_reference.GUARD,
                bond=max(b.shape[-1] for b in y),
                ranks=" ".join(str(b.shape[-1]) for b in y[:-1]),
                negative=np.linalg.norm(ev[ev < 0]),
                skew=np.linalg.norm(a - a.conj().T),
                drift=abs(np.linalg.norm(a) - 1),
            )
        )
    peak = max(rows, key=lambda x: x["error"])
    upper = peak["error"] + peak["delta"]
    result = dict(
        **crossing.scalar(s),
        seed=seed,
        n=n,
        seconds_budget=seconds,
        observer_s=perf_counter() - start,
        total_s=work,
        rss_mib=crossing.rss(),
        peak=peak["error"],
        peak_t=peak["t"],
        final=rows[-1]["error"],
        upper=upper,
        common=max(x["error"] for x in rows if x["t"] in clocks),
        passed=s["status"] == "complete" and rows[-1]["t"] == clocks[-1] and upper < 0.01,
    )
    crossing.output(path, result, dict(steps=rows))
    print(result, flush=True)


def run(arm, case, parent, cache):
    assert arm in ("baseline", "candidate")
    if arm == "baseline":
        solver = adaptive
        assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == PIN
    else:
        from transition_tdvp.compact_siip import scaling as solver

    where = folder(parent, case)
    where.mkdir(parents=True, exist_ok=False)
    params = dict(cases())[case]
    policy = solver.Policy(
        **(dict(opening=0.0005, join=0.0005) if case.startswith("refined") else {})
    )
    assert all(
        os.getenv(x) == "1"
        for x in (
            "VECLIB_MAXIMUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
        )
    )
    threading.Thread(target=watchdog, daemon=True).start()
    sys.addaudithook(guard_archive)
    calls = {}
    old_collect = crossing.collect

    def collect(tag, stats, states, runtime, t, k, det, rows, logs):
        stats["history_bytes"] = sum(a.nbytes for _, y in states for a in y)
        stats["solver_rss_mib"] = crossing.rss()
        block = old_collect(tag, stats, states, runtime, t, k, det, rows, logs)
        if k < 0:
            # Include generator construction in the standalone preparation clock.
            overhead = max(0.0, runtime - stats["seconds"])
            for row in block[1:]:
                row["elapsed_s"] += overhead
            if case.startswith("stress"):
                sub = cache / f"scaling-stress-{arm}-{tag['n']}"
                sub.mkdir(exist_ok=True, parents=True)
                for j, (time, y) in enumerate(states):
                    np.savez(sub / f"a_{j}.npz", *y, t=time)
                    block[j]["digest"] = crossing_pair.digest([(time, y)])
        return block

    def counted(name):
        fn = getattr(solver, name)

        def inner(*args, **kwargs):
            calls[name] = calls.get(name, 0) + 1
            return fn(*args, **kwargs)

        return inner

    evolve = counted("evolve")
    expose = counted("expose")
    # Only the imported experiment adapter is redirected. Each call reaches the
    # selected module's real entry point. No perturbation of solver internals.
    if case.startswith("rotated"):
        rotated(**params, solver=solver, policy=policy, path=where)
        calls["evolve"] = 1
    elif case in ("halfmix", "pair"):
        script = crossing_halfmix if case == "halfmix" else crossing_pair
        with patch.multiple(script, evolve=evolve, expose=expose, OUT=where):
            if case == "halfmix":
                script.run()
            else:
                crossing.save(where / "pair_preparations.csv.gz", list(script.run()))
    else:
        with (
            patch.multiple(adaptive, evolve=evolve, expose=expose),
            patch.object(crossing, "collect", collect),
        ):
            crossing.candidate(**params, policy=policy, path=where)
    meta = dict(
        arm=arm,
        case=case,
        solver=solver.__name__,
        entries=calls,
        high_water_mib=crossing.rss(),
        params=params,
        policy=vars(policy),
        files=sources(),
        driver=digest(Path(__file__)),
    )
    (where / "run.json").write_text(json.dumps(meta, indent=2, default=str, sort_keys=True) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("baseline", "candidate"))
    p.add_argument("cases", nargs="*")
    p.add_argument("--out", type=Path)
    p.add_argument("--cache", type=Path, default=Path("/private/tmp"))
    opts = p.parse_args()
    out = opts.out or ROOT / ("cross_base" if opts.arm == "baseline" else "cross_candidate")
    chosen = opts.cases or list(dict(cases()))
    if len(chosen) > 1:
        for key in chosen:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(Path(__file__).resolve()),
                    opts.arm,
                    key,
                    "--out",
                    str(out),
                    "--cache",
                    str(opts.cache),
                ],
                check=True,
            )
    else:
        run(opts.arm, chosen[0], out, opts.cache)


if __name__ == "__main__":
    main()
