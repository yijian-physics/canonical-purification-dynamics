"""Alternate matched spatial backends and integration strategies on development cases."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from ..compact_siip.adaptive import Policy, Runner, evolve, expose, jump_cores, orbit
from ..dynamical_markov.model import TC, X, generator, terms
from .crossing import OUT, anchors, collect, rss, save
from .crossing_reference import GUARD


def explicit(z, op, end, p, seconds):
    """Run the same general coupled channel branch with materialized cores.

    The initial non-default explicit ablation consumed a generator twice in
    Runner.coupled. Materializing its MPO once avoids this iterator bug.
    """
    r = Runner(p, seconds)
    r.accept(0.0, z)
    assert orbit(z, op, end, p.join) is None
    assert max(a.shape[-1] for a in z) > 4
    r.coupled([end], list(jump_cores(len(z), op)))
    return r.finish()


def benchmark(n, trials=3, out=OUT, seconds=120.0):
    end = 0.2 if n == 7 else 1.2
    V = 0.5
    runs = []
    scores = []
    calls = []

    def record(tag, history, details):
        peak = max(history, key=lambda s: s["error"])

        def total(k):
            return sum(x.get(k, 0) for x in details)

        status = details[-1]["status"]
        runs.append(
            dict(
                **tag,
                t=history[-1]["t"],
                V=V,
                backend=details[0]["backend"],
                status=status,
                limit=seconds,
                cost=total("measured_s"),
                observed=total("observer_s"),
                rss_mib=rss(),
                peak=peak["error"],
                peak_t=peak["t"],
                peak_u=peak["u"],
                final=history[-1]["error"],
                passed=(status == "complete" and peak["error"] + GUARD < 0.01),
                bond=max(x["bond"] for x in history),
                work=max(x["work_rank"] for x in details),
                **{
                    k: total(k)
                    for k in (
                        "forces",
                        "iterations",
                        "retries",
                        "misses",
                        "corrected",
                        "accepted",
                        "probe_s",
                        "setup_s",
                        "source_s",
                        "solve_s",
                        "retract_s",
                        "opening_s",
                        "predict_s",
                    )
                },
            )
        )
        scores.extend({**tag, **r} for r in history)
        calls.extend({**tag, **r} for r in details)
        f = f"profile_{n}"
        save(out / f"{f}_times.csv", runs)
        save(out / f"{f}_steps.csv.gz", scores)
        save(out / f"{f}_calls.csv", calls)
        print(n, tag, runs[-1]["status"], runs[-1]["cost"], peak["error"], flush=True)

    spin = None
    for trial in range(trials):
        for tiles in (False, True) if trial % 2 == 0 else (True, False):
            p = replace(Policy(), optimized=tiles)
            tag = dict(n=n, variant="tiled" if tiles else "original", trial=trial)
            tick = perf_counter()
            H, L = terms(n, V)
            states, log = evolve(
                None, anchors(n, end), generator(n, H, L), policy=p, strings=(H, L), seconds=seconds
            )
            dt = perf_counter() - tick
            history = []
            details = []
            collect(dict(n=n, V=V), log, states, dt, end, -1, None, history, details)
            record(tag, history, details)
            if n == 5 and tiles and spin is None:
                spin = next(y for t, y in states if t == TC)
    if spin is None:
        return
    for trial in range(trials):
        for implicit in (True, False) if trial % 2 == 0 else (False, True):
            tag = dict(n=n, variant="midpoint" if implicit else "rk4", trial=trial)
            p = replace(Policy(), implicit=implicit)
            history = []
            details = []
            z = [a.copy() for a in spin]
            remain = seconds
            for k in range(n // 2):
                tick = perf_counter()
                op = {2 * k: X, 2 * k + 2: X}
                if implicit:
                    path, log = expose(z, op, 9.0, policy=p, seconds=remain)
                else:
                    path, log = explicit(z, op, 9.0, p, remain)
                dt = perf_counter() - tick
                remain -= dt
                collect(dict(n=n, V=V), log, path, dt, TC, k, None, history, details)
                z = path[-1][1]
                if log["status"] != "complete":
                    break
            record(tag, history, details)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, choices=[5, 7])
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--seconds", type=float, default=120.0)
    p.add_argument("--trials", type=int, default=3)
    args = p.parse_args()
    benchmark(**vars(args))
