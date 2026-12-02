"""Staged pump configurations. Each case runs in an isolated one-thread process."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import os, subprocess, sys
from .pump import Settings
from .pump_runs import OUT, name, tables


def grid(group):
    for arm in ("S-PCG", "S-II-P"):
        base = Settings(arm=arm, work=16, mesh=0.1, iterations=3)
        if group == "training":
            for tol, iterations, metric, mesh in (
                (0.0003, 3, "product", 0.1),
                (0.0003, 3, "identity", 0.1),
                (0.0001, 4, "product", 0.055),
                (0.00003, 5, "identity", 0.035),
            ):
                yield replace(
                    base,
                    mesh=mesh,
                    rtol=tol,
                    metric=metric,
                    iterations=iterations,
                    group=group,
                )
            for assisted, sign_gate, order in (
                (False, False, 4),
                (False, True, 4),
                (True, True, 4),
                (True, False, 2),
            ):
                yield replace(
                    base,
                    assisted=assisted,
                    sign_gate=sign_gate,
                    order=order,
                    stop=2.0,
                    iterations=6,
                    group=f"{group}_gate{int(sign_gate)}",
                )
        if group == "size":
            for n, cap, work, time, budget in (
                (4, 8, 16, 16.0, 75.0),
                (6, 24, 48, 16.0, 130.0),
                (8, 12, 20, 16.0, 90.0),
                (12, 6, 10, 16.0, 50.0),
                (16, 4, 8, 16.0, 32.0),
                (24, 4, 8, 16.0, 24.0),
                (32, 4, 8, 16.0, 24.0),
            ):
                yield replace(
                    base,
                    n=n,
                    cap=cap,
                    work=work,
                    stop=time,
                    budget=budget,
                    iterations=2,
                    rtol=0.001,
                    mesh=0.12,
                    group=group,
                )
        if group == "diffusion":
            for n, cap, work, budget in (
                (4, 16, 16, 110.0),
                (6, 24, 32, 135.0),
                (8, 12, 20, 140.0),
                (16, 4, 8, 35.0),
                (24, 4, 8, 25.0),
                (32, 4, 8, 25.0),
            ):
                yield replace(
                    base,
                    n=n,
                    cap=cap,
                    work=work,
                    stop=float(n * n),
                    budget=budget,
                    mesh=0.15,
                    max_dt=0.55,
                    iterations=2,
                    rtol=0.001,
                    group=group,
                )
        if group == "opening":
            for h in (0.00025, 0.001, 0.003):
                yield replace(
                    base, n=4, cap=12, work=16, opening=h, stop=1.0, group=group
                )
        if group == "adapt":
            for minimum in (4, 0):
                yield replace(
                    base,
                    n=6,
                    cap=24,
                    work=32,
                    bond_min=minimum,
                    stop=2.0,
                    mesh=0.1,
                    group=group + str(minimum),
                )
        if group == "heldout":
            # Frozen once the four-site training gate is compared. The settings
            # differ by arm when the speed/accuracy tradeoff warrants it.
            raise ValueError("use the individually frozen selection file")


def launch(c):
    path = OUT / (name(c) + ".json.gz")
    if path.exists():
        return
    command = [sys.executable, "-m", "transition_tdvp.optimized_comparison.pump_runs"]
    values = asdict(c)
    for k, v in values.items():
        if k in (
            "assisted",
            "dark",
            "sign_gate",
            "split",
            "full_source",
            "positive_shift",
        ):
            if k == "positive_shift" and v:
                command.append("--positive-shift")
            if k == "full_source" and v:
                command.append("--full-source")
            if k == "split" and v:
                command.append("--split")
            if k == "sign_gate" and v:
                command.append("--sign-gate")
            if k == "assisted" and not v:
                command.append("--no-predictor")
            if k == "dark" and not v:
                command.append("--no-dark")
        else:
            command.extend(("--" + k.replace("_", "-"), str(v)))
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups", nargs="+")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    # Interleave arms at each design point for resource parity.
    pairs = []
    for g in a.groups:
        choices = list(grid(g))
        n = len(choices) // 2
        pairs.extend(z for pair in zip(choices[:n], choices[n:]) for z in pair)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(launch, pairs))
    tables()
