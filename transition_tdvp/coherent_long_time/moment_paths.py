"""Construct archived, outward-checked S120 site tensors and late-interval bounds."""

import argparse
import csv
from fractions import Fraction as F
import hashlib
from pathlib import Path
from time import perf_counter
from .replica import SpinClocks, outward_decimal
from .moment_root import choose, taylor_readout, identity_lower
from .moment_export import save
from .moment_run import OUT


def physical(steps, n, target, order, output, taylor_degree=None):
    state = SpinClocks(n)
    for dt in steps:
        state = state.advance(dt)
    before = perf_counter()
    root, cm = choose(state, target, max_nodes=order)
    if taylor_degree is not None:
        root = taylor_readout(state, cm, taylor_degree)
    cores, upper, rounding = save(output, root)
    stationary = identity_lower(cm)
    reported_upper = outward_decimal(upper, 14)
    return dict(
        n=n,
        time=str(state.time),
        file=Path(output).name,
        sha256=hashlib.sha256(Path(output).read_bytes()).hexdigest(),
        steps=",".join(str(s) for s in steps),
        degree=root.degree,
        actual_bond=max(z.shape[-1] for z in cores),
        full_spatial_mpo_sites=len(cores),
        unique_bytes=sum(a.nbytes for a in {id(z): z for z in cores}.values()),
        signed_upper=reported_upper,
        target=target,
        target_met=F(reported_upper) <= F(str(target)),
        arithmetic_allowance=outward_decimal(rounding, 18),
        stationary_lower=F((stationary * 10**12).__floor__(), 10**12).__float__(),
        all_future_mathematical_upper=outward_decimal(root.bound, 14)
        if taylor_degree is not None
        else None,
        seconds=perf_counter() - before,
    )


def main():
    folder = OUT / "moment_mpo"
    folder.mkdir(exist_ok=True)
    cases = (
        (8, 1, 2, None),
        (32, 1, 3, None),
        (128, 1.25, 3, None),
        (128, 1.5, 2, 3),
        (1024, 1.5, 3, None),
        (1024, 2, 2, None),
        (4096, 1.75, 3, None),
        (4096, 2, 2, None),
        (4096, 2, 2, 3),
        (4096, 8, 2, None),
        (4096, 32, 2, None),
    )
    rows = []
    for n, t, order, degree in cases:
        tag = "taylor" if degree is not None else "adaptive"
        output = folder / f"n{n}_t{t}_{tag}.npz"
        ramp = F(str(t)) / 8
        r = physical([ramp] * 8, n, 0.0001, order, output, degree)
        rows.append(r)
        print(n, t, tag, r["signed_upper"], flush=True)
        with (OUT / "moment_paths.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(r), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int)
    parser.add_argument("--steps", nargs="+")
    parser.add_argument("--target", type=float, default=1e-4)
    parser.add_argument("--order", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.sites is None:
        main()
    else:
        if not args.steps or not args.output:
            parser.error("supply --steps and --output for a single export")
        print(
            physical(
                [F(v) for v in args.steps],
                args.sites,
                args.target,
                args.order,
                args.output,
            )
        )
