"""Reproduce low-memory window and enlarged seam-bond comparisons."""

import argparse
import csv
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
import numpy as np

from .tensor import ConditionalRing
from .study import clocks


def one(n, prep, cap, r, dt, horizon, layout, factor, save, reference=None):
    alpha = 0.05
    backend = layout.removesuffix("-minimum")
    policy = "minimum" if backend != layout else "fixed"
    x = ConditionalRing(n, cap, prep, backend, factor, seam_policy=policy)
    grids = list(clocks(horizon, dt))
    wall, cpu = perf_counter(), process_time()
    snapshots = []
    for t, end in zip(grids, grids[1:]):
        x.step(alpha, end - t, r)
        if n <= 12 or reference is not None:
            snapshots.append((x.order, [a.copy() for a in x.tensors]))
    seconds, cpu_s = perf_counter() - wall, process_time() - cpu
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )
    np.savez(
        save, order=np.asarray(x.order), **{f"c{i}": a for i, a in enumerate(x.tensors)}
    )
    peak = terminal = None
    upper = None
    if n <= 12:
        from .locality import references

        peaks = []
        for (order, cores), p in zip(snapshots, references(n, alpha, prep, grids[1:])):
            x.order, x.tensors = order, cores
            peaks.append(float(np.linalg.norm(x.dense() - np.sqrt(p))))
        peak = max(peaks)
        terminal = peaks[-1]
    elif reference is not None:
        from .scaling_fit_score import unpack
        from .scaling_reference import estimate

        result = []
        for t, (order, cores) in zip(grids[1:], snapshots):
            p, op = unpack(reference / f"t{t:g}.npz")
            result.append(
                estimate(cores, p, 16384, order_x=np.asarray(order), order_p=op)
            )
        peak = max(q["estimate"] for q in result)
        upper = max(q["two_se_upper"] for q in result)
        terminal = result[-1]["estimate"]
    stats = dict(
        n=n,
        prep=prep,
        alpha=alpha,
        cap=cap,
        buffer=r,
        dt=dt,
        horizon=horizon,
        layout=layout,
        seam_factor=factor,
        peak_signed=peak,
        terminal_signed=terminal,
        cpu_s=cpu_s,
        wall_s=seconds,
        rss_mib=rss,
        gates=x.gates,
        swaps=x.swaps,
        gate_drop=x.gate_cut,
        range_loss=x.range_loss,
        central_discard=x.central_discard,
        seam_drop=x.seam_cut,
        seam_final=x.seam_round,
        stream_passes=x.stream_passes,
    )
    if reference is not None:
        stats["reference"] = (
            "exact continuous-time Markov" if n <= 12 else reference.name
        )
        stats["sampled_peak_upper_2se"] = upper
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--one",
        nargs=9,
        metavar=("N", "PREP", "CAP", "B", "DT", "T", "LAYOUT", "FACTOR", "SAVE"),
    )
    ap.add_argument(
        "--factored",
        action="store_true",
        help="compare streamed rows with factored matrix actions",
    )
    ap.add_argument(
        "--cuts",
        action="store_true",
        help="compare fixed cuts to minimum cyclic transport",
    )
    ap.add_argument(
        "--reference",
        type=Path,
        help="optional independent population snapshots for the N32 short cut study",
    )
    args = ap.parse_args()
    if args.one:
        n, p, c, b, h, T, l, f, s = args.one
        r = tuple(map(int, b.split(","))) if "," in b else int(b)
        print(
            json.dumps(
                one(
                    int(n),
                    p,
                    int(c),
                    r,
                    float(h),
                    float(T),
                    l,
                    int(f),
                    s,
                    args.reference,
                )
            )
        )
        return
    from .scaling_observer import stable_distance

    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    specs = [
        (8, "uniform", 8, 2, 0.125, 8),
        (8, "uniform", 16, 2, 0.125, 8),
        (8, "pairs", 16, 2, 0.125, 8),
        (12, "uniform", 16, 4, 0.25, 8),
        (32, "uniform", 12, 6, 0.25, 0.25),
        (32, "uniform", 16, 6, 0.25, 0.25),
    ]
    profiles = [("moving", 1), ("stream", 1), ("stream", 2)]
    if args.factored:
        specs = [
            (12, "uniform", 16, 4, 0.25, 8),
            (32, "uniform", 32, "7,3", 0.25, 0.125),
            (32, "uniform", 40, "8,4", 0.25, 0.125),
        ]
        profiles = [("stream", 2), ("contracted", 2)]
    file = Path(__file__).with_name("results") / (
        "factored.csv" if args.factored else "wide.csv"
    )
    if args.cuts:
        specs = [
            (8, "uniform", 16, 2, 0.125, 8),
            (12, "uniform", 16, 4, 0.25, 8),
            (12, "pairs", 16, 4, 0.25, 8),
            (32, "uniform", 32, "7,3", 0.25, 0.125),
        ]
        profiles = [("contracted", 2), ("contracted-minimum", 2)]
        file = file.with_name("cuts.csv")
    with TemporaryDirectory() as tmp, file.open("w") as f:
        writer = None
        for case in specs:
            full = None
            for layout, factor in profiles:
                dest = Path(tmp) / "x.npz"
                proc = subprocess.check_output(
                    [
                        sys.executable,
                        "-m",
                        __spec__.name,
                        "--one",
                        *map(str, case),
                        layout,
                        str(factor),
                        str(dest),
                        *(
                            ["--reference", str(args.reference)]
                            if args.reference is not None
                            else []
                        ),
                    ],
                    env=env,
                    text=True,
                )
                data = json.loads(proc)
                with np.load(dest) as arr:
                    v = [arr[f"c{i}"] for i in range(case[0])]
                    order = arr["order"]
                if full is None:
                    full = (order, v)
                if not args.cuts:
                    assert np.array_equal(order, full[0])
                    data[
                        "terminal_distance_to_stream"
                        if args.factored
                        else "terminal_distance_to_direct"
                    ] = float(stable_distance(full[1], v))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=data, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(data)
                f.flush()


if __name__ == "__main__":
    main()
