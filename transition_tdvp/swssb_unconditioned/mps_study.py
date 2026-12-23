"""Unconstrained MPS trajectories with two independent population references."""

import argparse
from pathlib import Path
from time import process_time

from .lift import step
from .plain_mps import MPS
from .sampler import advance_population, initial_population, score
from .study import OUT, PREPS, write


def _scores(name, x, y, seed, samples, linear=False):
    data = score(x, y, samples=samples, seed=seed, x_is_population=linear)
    return {name + "_" + k: v for k, v in dict(seed=seed, **data).items()}


def trajectories(n, alpha, prep, seed, cap=16, radius=3, *, refine=False):
    """Independent root fits and references, each evolved from t=0.

    Refinement repeats the polar trajectory with two finer references,
    sampling only the final endpoint at twice the original sample count.
    """
    dt = 0.125
    density = PREPS[prep]
    coarse_cap, fine_cap = (24, 32) if refine else (16, 24)
    coarse_steps, fine_steps = (4, 8) if refine else (2, 4)
    coarse, fine = [initial_population(n, density, k) for k in (coarse_cap, fine_cap)]
    roots, cpu, bonds = {}, {}, {}
    methods = ("polar",) if refine else ("plane", "polar")
    for method in methods:
        start = process_time()
        roots[method] = MPS(n, density, cap)
        cpu[method] = process_time() - start
        bonds[method] = roots[method].bond_dimension()
    rows = []
    for k in range(9):
        if k:
            for ref, count in ((coarse, coarse_steps), (fine, fine_steps)):
                for _ in range(count):
                    advance_population(ref, alpha, dt / count)
            for method, x in roots.items():
                start = process_time()
                step(x, alpha, dt, radius, radius, method)
                cpu[method] += process_time() - start
                bonds[method] = max(bonds[method], x.bond_dimension())
        if refine and k != 8:
            continue
        samples = 65536 if refine else (32768 if k == 8 else 8192)
        base = seed if refine else seed + k * 10
        difference = _scores("reference", coarse, fine, base, samples, linear=True)
        for i, (method, x) in enumerate(roots.items()):
            coarse_seed = base - 100 if refine else base + 2*i + 1
            fine_seed = base + 100 if refine else base + 2*i + 2
            rows.append(dict(
                n=n, alpha=alpha, prep=prep, method=method, radius=radius,
                cap=cap, dt=dt, t=k * dt, gates=x.gates, swaps=x.swaps,
                max_endpoint_bond=bonds[method], endpoint_bond=x.bond_dimension(),
                cpu_s=cpu[method], gate_cut=x.gate_cut, seam_cut=x.seam_cut,
                coarse_cap=coarse_cap, coarse_dt=dt / coarse_steps, coarse_bond=coarse.bond_dimension(),
                coarse_gate_cut=coarse.gate_cut, coarse_seam_cut=coarse.seam_cut,
                fine_cap=fine_cap, fine_dt=dt / fine_steps, fine_bond=fine.bond_dimension(),
                fine_gate_cut=fine.gate_cut, fine_seam_cut=fine.seam_cut,
                **_scores("coarse", x, coarse, coarse_seed, samples),
                **_scores("fine", x, fine, fine_seed, samples),
                **difference,
            ))
    return rows


def run(dest=OUT):
    rows = []
    for n, alpha in ((32, 0.05), (32, 0.44), (32, 0.8), (64, 0.05)):
        for prep in ("iid", "edges"):
            data = trajectories(n, alpha, prep, seed=512000 + len(rows) * 100)
            rows.extend(data)
            write("mps", rows, dest)
            for method in ("plane", "polar"):
                group = [r for r in data if r["method"] == method]
                worst = max(group, key=lambda r: r["fine_estimate"])
                print(n, alpha, prep, method, "t", worst["t"],
                      "peak", worst["fine_estimate"], "coarse", worst["coarse_estimate"],
                      "ref", max(r["reference_estimate"] for r in group),
                      "clips", sum(r["fine_clipped"] for r in group),
                      "cpu_s", group[-1]["cpu_s"], flush=True)


def refinement(dest=OUT):
    """Recheck the two edge-input cases with the largest observer shifts."""
    rows = []
    for n, alpha in ((32, 0.44), (64, 0.05)):
        row, = trajectories(n, alpha, "edges", seed=55600 + n, refine=True)
        rows.append(row)
        print("refinement", n, alpha, "polar", row["fine_estimate"],
              "interval", row["fine_lower"], row["fine_upper"],
              "coarse", row["coarse_estimate"], "ref", row["reference_estimate"],
              flush=True)
    write("mps_refinement", rows, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--refinement-only", action="store_true",
                        help="only reproduce mps_refinement.csv")
    args = parser.parse_args()
    if not args.refinement_only:
        run(args.out)
    refinement(args.out)
