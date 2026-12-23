"""Compare passing tensor algorithms in fresh processes without scoring or snapshots."""

import argparse
import csv
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter, process_time
from statistics import median

OUT = Path(__file__).with_name("results")


def worker(profile):
    from .study import MARKS, clocks

    s = profile
    n, alpha, prep, cap, T = (s[k] for k in ("n", "alpha", "prep", "cap", "horizon"))
    if s["method"] == "siip":
        from ..compact_siip.ring import Adapter
        from ..unified_siip.adaptive import Config, evolve
        from ..unified_siip.solver import SolverConfig

        if prep == "pairs":
            from .baseline import PairAdapter

            Adapter = PairAdapter
        begin, pcpu = perf_counter(), process_time()
        model = Adapter(n, alpha)
        cfg = Config(
            cap=cap,
            max_cap=cap,
            opening=0.01 if prep == "pairs" else 0.0,
            step=0.04,
            max_dt=0.4,
            atol=s["atol"],
            adaptive_bond=False,
            work_factor=2,
            positivity_tol=0.01,
            reuse_endpoint_force=True,
            seconds=1200.0,
            solver=SolverConfig(iterations=s.get("iterations", 96), rtol=1e-5),
        )
        actions = steps = 0
        for t, x, row in evolve(model, T, cfg, [k for k in MARKS if k <= T]):
            actions += sum(z["matvecs"] for z in row["stages"] if not z.get("reused"))
            steps += int(row["accepted"] and t > 0)
    else:
        from .tensor import ConditionalRing
        from .schedule import centers
        from .lift import event, uniformized_event

        begin, pcpu = perf_counter(), process_time()
        state = ConditionalRing(
            n,
            cap,
            prep,
            layout=s["layout"],
            seam_factor=s.get("seam_factor", 1),
            clock=uniformized_event if s.get("clock") == "poisson" else event,
        )
        steps = 0
        t = 0.0
        for end in clocks(T, s["dt"]):
            if end > t:
                if s.get("schedule", "spatial") == "spatial":
                    state.step(alpha, end - t, (s["left"], s["right"]))
                else:
                    order = centers(n, steps, s["schedule"])
                    for j in [*order, *reversed(order)]:
                        state.update(j, (end - t) / 2, alpha, (s["left"], s["right"]))
                steps += 1
                t = end
        actions = state.gates
    wall, cpu = perf_counter() - begin, process_time() - pcpu
    if t != T or (steps, actions) != (s["steps"], s["actions"]):
        raise ValueError("unmatched scored trajectory")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )
    return dict(cpu_s=cpu, wall_s=wall, rss_mib=rss, steps=steps, actions=actions)


def timed(chosen, repeats):
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    f = OUT / chosen
    with f.open() as stream:
        profiles = json.load(stream)
    rows = []
    for key, s in profiles.items():
        measurements = [
            json.loads(
                subprocess.check_output(
                    [sys.executable, "-m", __spec__.name, "--one", json.dumps(s)],
                    env=env,
                    text=True,
                )
            )
            for _ in range(repeats)
        ]
        row = dict(
            profile=key,
            n=s["n"],
            alpha=s["alpha"],
            prep=s["prep"],
            method=s["method"],
            cap=s["cap"],
            peak=s["peak"],
            repeats=repeats,
            **{
                k: median(x[k] for x in measurements)
                for k in ("cpu_s", "wall_s", "rss_mib")
            },
            actions=s["actions"],
            individual_cpu_s=" ".join(str(round(x["cpu_s"], 5)) for x in measurements),
            individual_rss_mib=" ".join(
                str(round(x["rss_mib"], 3)) for x in measurements
            ),
        )
        rows.append(row)
        print(key, row["cpu_s"], row["rss_mib"], flush=True)
        output = (
            "cost.csv"
            if chosen == "cost_profiles.json"
            else chosen.replace("profiles.json", "timing.csv")
        )
        with (OUT / output).open("w") as stream:
            w = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--one")
    p.add_argument("--profiles", default="cost_profiles.json")
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    if a.one:
        print(json.dumps(worker(json.loads(a.one))))
    else:
        timed(a.profiles, a.repeats)
