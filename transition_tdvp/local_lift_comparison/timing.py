"""Time a scored dephased-S120 profile in a fresh process without its observer."""

import argparse
import csv
import json
import os
import subprocess
import sys
from time import perf_counter, process_time

from .compare import OUT, BASE, read


def worker(n, method, w=0, r=0):
    from ..compact_siip.ring_study import rss_mib

    if method == "siip":
        from ..compact_siip import evolve
        from ..compact_siip.__main__ import setup

        model, cfg = setup("spin", n, 1.0)
        file = BASE / f"opening_budget_n{n}_g1_extra2.json.gz"
        steps = actions = 0
        tic, cpu = perf_counter(), process_time()
        for t, x, row in evolve(
            model, 8.0, cfg, [0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0]
        ):
            steps += int(row["accepted"] and t > 0)
            actions += sum(s["matvecs"] for s in row["stages"] if not s.get("reused"))
        secs, cpu_s, rss = perf_counter() - tic, process_time() - cpu, rss_mib()
        obs = read(file)
        assert (
            steps == sum(row["accepted"] for row in obs["rows"]) - 1
            and actions == obs["summary"]["matvecs"]
        )
        peak = obs["summary"]["peak_error"]
    else:
        from .spin import run

        fixed = method.endswith("-fixed")
        provider = method.removesuffix("-fixed")
        order = "sites-first" if provider == "scheduled" else "bonds-first"
        h = 0.5 if fixed else 8.0
        mesh = "fixed" if fixed else "matched"
        suffix = "_sites-first" if order == "sites-first" else ""
        file = (
            OUT
            / f"spin_n{n}_g1_w{w}_r{r}_c4_{provider}_s1_h{h:g}_t8{suffix}{'_fixed' if fixed else ''}.json.gz"
        )
        s = run(
            n,
            1.0,
            w,
            r,
            4,
            marginals=provider,
            order=order,
            mesh=mesh,
            max_step=h,
            cost_only=True,
        )["summary"]
        secs, cpu_s, rss = s["evolution_s"], s["cpu_s"], s["evolution_rss_mib"]
        t, steps, actions = s["reached"], s["steps"], s["gates"]
        obs = read(file)["summary"]
        assert (steps, actions) == (obs["steps"], obs["gates"])
        peak = obs["peak"]
    if t != 8 or peak > 0.01:
        raise ValueError("timing requires a complete 1% trajectory")
    return dict(
        model="spin",
        n=n,
        gamma=1,
        method=method,
        active=w or None,
        fit=r or None,
        cap=4,
        reached=t,
        peak_error=peak,
        steps=steps,
        actions_or_gates=actions,
        evolution_s=secs,
        cpu_s=cpu_s,
        evolution_rss_mib=rss,
        scored_journal=file.name,
    )


def timed_runs(n, choices):
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    rows = []
    for choice in choices:
        params = choice.split("/")
        output = subprocess.check_output(
            [sys.executable, "-m", __spec__.name, "--one", str(n), *params],
            text=True,
            env=env,
        )
        rows.append(json.loads(output))
        print(output.strip(), flush=True)
    with (OUT / f"timing_spin_n{n}.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("n", type=int)
    parser.add_argument(
        "cases",
        nargs="+",
        help="siip, incoming/W/R, scheduled/W/R, incoming-fixed/W/R or scheduled-fixed/W/R",
    )
    args = parser.parse_args()
    if args.one:
        print(json.dumps(worker(args.n, args.cases[0], *map(int, args.cases[1:]))))
    else:
        timed_runs(args.n, args.cases)
