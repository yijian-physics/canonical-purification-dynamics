"""Component and capacity comparisons independent of time-step count."""

import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter, process_time
import tracemalloc
import numpy as np
from .pump import factor_opening
from .pump import projected_source
from .pump_study import signed_opening
from .pump_seed import jump_seed
from ..coherent_long_time.pump_schmidt import (
    schmidt_mpo,
    cut_lower_bound,
    cut_minorities,
)
from ..offcritical_siip.pump import projected_rhs, reference
from ..pump_scaling.kernels import make_space
from ..pump_scaling.representation import score
from ..unified_siip.pump import Adapter
from ..general_offcritical.word_gram import fast_seed
from factor_tdvp.tangent_solver import tn

OUT = Path(__file__).parent / "results"


def write(tag, rows):
    with (OUT / ("pump_" + tag + ".csv")).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def opening():
    rows = []
    for n, cap in ((8, 24), (16, 32), (32, 16), (64, 16)):
        for gamma in (0.0, 1.0):
            old = Adapter(n=n, gamma=gamma, support=False)
            for method, open_step in [
                ("givens", old.open),
                ("schmidt", lambda h, c, w: signed_opening(n, gamma, h, c)),
                ("factor", lambda h, c, w: factor_opening(n, gamma, h, c)),
            ]:
                tick = perf_counter()
                x, r = open_step(0.0001, cap, 2 * cap)
                elapsed = perf_counter() - tick
                obs = score(x, 0.0001, gamma, 0.01)
                rows.append(
                    dict(
                        n=n,
                        gamma=gamma,
                        method=method,
                        cap=cap,
                        seconds=elapsed,
                        stored_bond=x.bond_dimension(),
                        bound=r["signed_opening_bound"],
                        measured_lower=obs["lower"],
                        measured_upper=obs["upper"],
                    )
                )
    write("openings", rows)


def components():
    rows = []
    for n, cap in ((8, 24), (16, 16), (32, 16), (64, 16)):
        gamma = 1.0
        x, _ = signed_opening(n, gamma, 0.2, cap)
        space = make_space(x)
        for name, legacy, compact in [
            (
                "source",
                lambda: projected_rhs(x, space, gamma),
                lambda: projected_source(x, space, gamma),
            ),
            (
                "seed",
                lambda: fast_seed(x, space, gamma, 6),
                lambda: jump_seed(x, space, gamma, 6, True),
            ),
        ]:
            a, b = legacy(), compact()
            relative = np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-300)
            times = [[], []]
            for order in ((1, 0), (0, 1), (1, 0)):
                for k in order:
                    tick = perf_counter()
                    (legacy, compact)[k]()
                    times[k].append(perf_counter() - tick)
            rows.append(
                dict(
                    n=n,
                    cap=cap,
                    component=name,
                    old_median=median(times[0]),
                    compact_median=median(times[1]),
                    relative_difference=relative,
                )
            )
    write("components", rows)


def allocations():
    """Warm single-stage CPU and traced peak allocation separate from the scorer."""
    rows = []
    for n in (16, 32, 64):
        x, _ = signed_opening(n, 1.0, 0.2, 16)
        space = make_space(x)
        for name, method, fn in [
            ("source", "fused", lambda: projected_rhs(x, space, 1.0)),
            ("source", "factorized", lambda: projected_source(x, space, 1.0)),
            ("seed", "compiled words", lambda: fast_seed(x, space, 1.0, 6)),
            ("seed", "band", lambda: jump_seed(x, space, 1.0, 6, True)),
        ]:
            fn()
            tic = process_time()
            for _ in range(3):
                fn()
            cpu = (process_time() - tic) / 3
            tracemalloc.start()
            fn()
            peak = tracemalloc.get_traced_memory()[1] / 2**20
            tracemalloc.stop()
            rows.append(
                dict(
                    n=n,
                    cap=16,
                    component=name,
                    method=method,
                    cpu_seconds=cpu,
                    traced_peak_mib=peak,
                )
            )
    write("allocations", rows)


def current_cost_score(row):
    """Pair isolated costs with the independently scored current implementation."""
    label = "pump_g1_n64_replay.json.gz" if int(row["cap"]) == 16 else row["journal"]
    with gzip.open(OUT / label, "rt") as stream:
        summary = json.load(stream)["summary"]
    observed = tuple(int(row[key]) for key in ("steps", "fresh_forces", "matvecs"))
    original = tuple(
        int(row[key]) for key in ("scored_steps", "scored_forces", "scored_matvecs")
    )
    current = tuple(summary[key] for key in ("steps", "fresh_forces", "matvecs"))
    return dict(
        row,
        original_counts_match=observed == original,
        current_journal=label,
        current_scored_steps=current[0],
        current_scored_forces=current[1],
        current_scored_matvecs=current[2],
        current_scored_peak=summary["peak_upper"],
        current_counts_match=observed == current,
    )


def cost():
    """Measure each unobserved production CLI run in a fresh single-thread process."""
    child = """
import json
import resource
import sys
from transition_tdvp.compact_siip.__main__ import main

status = main(sys.argv[1:])
usage = resource.getrusage(resource.RUSAGE_SELF)
print(json.dumps(dict(cpu_s=usage.ru_utime + usage.ru_stime,
                      peak_rss_mib=usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024))))
raise SystemExit(status)
"""
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
    )
    common = ["pump", "--sites", "64", "--rate", "1", "--time", "8"]
    arms = [
        ("g1_n64_positive", []),
        (
            "cap12_tighter64",
            [
                "--cap",
                "12",
                "--work-factor",
                "2",
                "--jump-radius",
                "8",
                "--state-cut",
                ".00006",
                "--atol",
                ".0005",
                "--rtol",
                ".0005",
                "--open-at-work-bond",
            ],
        ),
    ]
    rows = []
    for tag, extra in arms:
        tick = perf_counter()
        result = subprocess.run(
            [sys.executable, "-c", child, *common, *extra],
            env=env,
            text=True,
            check=True,
            stdout=subprocess.PIPE,
        )
        elapsed = perf_counter() - tick
        receipt, usage = map(json.loads, result.stdout.splitlines())
        cfg, physical = receipt["controls"], receipt["physical_controls"]
        journal = "pump_" + tag + ".json.gz"
        with gzip.open(OUT / journal, "rt") as stream:
            scored = json.load(stream)["summary"]
        row = dict(
            journal=journal,
            n=receipt["sites"],
            gamma=receipt["rate"],
            T=receipt["horizon"],
            reached=receipt["reached"],
            cap=cfg["cap"],
            work=int(cfg["cap"] * cfg["work_factor"]),
            radius=physical["radius"],
            state_cut=physical["state_tol"],
            atol=cfg["atol"],
            iterations=cfg["solver"]["iterations"],
            rtol=cfg["solver"]["rtol"],
            opening=receipt["opening"],
            open_at_work_bond=physical["open_at_work_bond"],
            steps=receipt["steps"],
            fresh_forces=receipt["forces"],
            matvecs=receipt["matvecs"],
            scored_steps=scored["steps"],
            scored_forces=scored["fresh_forces"],
            scored_matvecs=scored["matvecs"],
            independently_scored_peak=scored["peak_upper"],
            evolution_s=receipt["seconds"],
            elapsed_s=elapsed,
            **usage,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    write("cost", [current_cost_score(row) for row in rows])


def trajectories():
    rows = []
    for file in sorted(OUT.glob("pump_*.json.gz")):
        journal = json.load(gzip.open(file))
        s, model = journal["summary"], journal["adapter"]
        stages = [
            v
            for step in journal["rows"]
            for v in step.get("stages", [])
            if not v.get("reused")
        ]
        accepted = [r for r in journal["rows"] if r["accepted"]]
        measured_round = all("round_seconds" in v for v in stages)
        round_time = sum(v.get("round_seconds", 0) for v in stages)
        resolved = all(r["score"]["resolved"] for r in accepted)
        rows.append(
            dict(
                tag=s["tag"],
                n=s["n"],
                gamma=s["gamma"],
                cap=journal["config"]["cap"],
                root_tol=model.get("state_tol", 0.0),
                seed=model["seed_method"],
                bridge=model["opening_method"],
                source=model.get("source_method", "fused"),
                reached=s["reached"],
                passed=s["complete"] and resolved and s["peak_upper"] <= s["target"],
                peak_upper=s["peak_upper"],
                terminal_upper=s["terminal_upper"],
                seconds=s["seconds"],
                scorer_seconds=s["scoring_seconds"],
                build_seconds=s["build_seconds"],
                seed_seconds=s["seed_seconds"],
                solve_seconds=s["solver_seconds"],
                round_seconds=round_time if measured_round else None,
                other_seconds=s["seconds"]
                - s["build_seconds"]
                - s["seed_seconds"]
                - s["solver_seconds"]
                - round_time,
                peak_process_mib=s["process_peak_mib"],
                root_bond=s["peak_root_bond"],
                force_bond=s["peak_force_bond"],
                coordinates=s["peak_tangent_dimension"],
                fresh_forces=s["fresh_forces"],
                converged=s["converged"],
                matvecs=s["matvecs"],
            )
        )
    write("trajectories", rows)


def rank_floor():
    """Necessary bond from exact cut tails on a fixed physical-time grid."""
    rows = []
    for n in (8, 16, 32, 64):
        for gamma in (0.0, 1.0):
            for t in (0.125, 0.5, 1.0, 2.0, 4.0, 8.0):
                cut = cut_minorities(reference(n, t, gamma).slater_orbitals())
                lo, hi = 0, 1
                while cut_lower_bound(cut, hi) > 0.01:
                    lo, hi = hi, hi * 2
                while lo + 1 < hi:
                    mid = (lo + hi) // 2
                    if cut_lower_bound(cut, mid) > 0.01:
                        lo = mid
                    else:
                        hi = mid
                rows.append(
                    dict(
                        n=n,
                        gamma=gamma,
                        t=t,
                        necessary_bond=hi,
                        cut_lower_at_16=cut_lower_bound(cut, 16),
                    )
                )
    write("rank_floor", rows)


def capacity():
    rows = []
    for file in sorted(OUT.glob("pump_*.json.gz")):
        journal = json.load(gzip.open(file))
        s = journal["summary"]
        r = max(
            (r for r in journal["rows"] if r["accepted"]),
            key=lambda r: r["score"]["upper"],
        )
        exact = reference(s["n"], r["t"], s["gamma"])
        y, info = schmidt_mpo(exact, r["bond"])
        rows.append(
            dict(
                tag=s["tag"],
                n=s["n"],
                gamma=s["gamma"],
                time=r["t"],
                bond=r["bond"],
                cut_lower=info["cut_lower"],
                normalized_construction_upper=info["signed_export_upper"]
                + abs(float(tn.norm(y)) - 1),
                trajectory_lower=r["score"]["lower"],
                trajectory_upper=r["score"]["upper"],
            )
        )
    write("capacity", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "operation",
        choices=(
            "opening",
            "components",
            "cost",
            "allocations",
            "capacity",
            "rank_floor",
            "trajectories",
        ),
    )
    globals()[p.parse_args().operation]()
