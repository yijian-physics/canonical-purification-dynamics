"""Large-ring measured trajectories with count-law witnesses and stationary controls."""

import argparse
import json
from pathlib import Path
import resource
import sys
from time import perf_counter, process_time

import numpy as np

from .scaling_observer import MARKS, OUT, count_pmf, mc_file, stable_distance, witness
from .tensor import ConditionalRing


def parse_buffer(value):
    parts = tuple(int(i) for i in str(value).split(","))
    if len(parts) not in (1, 2) or min(parts) < 0:
        raise argparse.ArgumentTypeError(
            "buffer must be a radius or a nonnegative left,right pair"
        )
    return parts[0] if len(parts) == 1 else parts


def rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def run(
    n,
    alpha,
    prep,
    buffer,
    cap,
    dt,
    horizon,
    samples,
    stop,
    snapshots=None,
    layout="folded",
    seam_factor=1,
    all_steps=False,
):
    if dt <= 0 or horizon <= 0 or not np.isfinite([dt, horizon]).all() or samples < 2:
        raise ValueError(
            "positive finite time controls and at least two samples required"
        )
    state = ConditionalRing(n, cap, prep, layout=layout, seam_factor=seam_factor)
    initial = [a.copy() for a in state.tensors]
    stationary = alpha == 1 and prep == "uniform"
    reference = mc_file(n, alpha, prep, samples)
    obs = json.loads(reference.read_text())["hist"] if reference.exists() else {}
    rows = []
    t = 0.0
    seconds = cpu = observer = 0.0
    rss = rss_mib()

    def record():
        pmf = count_pmf(state.tensors)
        hist = obs.get(str(float(t)))
        v = witness(hist, pmf) if hist is not None else None
        exact = stable_distance(initial, state.tensors) if stationary else None
        forbidden = float(
            np.sqrt(pmf[(np.arange(n + 1) % 2) != (prep == "uniform")].sum())
        )
        row = dict(
            t=t,
            count_lcb=v,
            signed=exact,
            wrong_parity_norm=forbidden,
            root_bond=state.bond_dimension(),
            discarded_square=state.gate_cut,
            gates=state.gates,
            identities=state.identities,
            swaps=getattr(state, "swaps", 0),
            seam_cut=getattr(state, "seam_cut", 0.0),
            seam_round=getattr(state, "seam_round", 0.0),
            stream_passes=getattr(state, "stream_passes", 0),
            range_loss=getattr(state, "range_loss", 0.0),
            central_discard=getattr(state, "central_discard", 0.0),
        )
        rows.append(row)
        if snapshots:
            snapshots.mkdir(parents=True, exist_ok=True)
            np.savez(snapshots / f"t{t:g}.npz", *state.tensors, order=state.order)

    tic = perf_counter()
    record()
    observer += perf_counter() - tic
    for end in [v for v in MARKS if 0 < v < horizon] + [horizon]:
        while t < end:
            tic, tc = perf_counter(), process_time()
            h = min(dt, end - t)
            state.step(alpha, h, buffer)
            t = end if h == end - t else t + h
            seconds += perf_counter() - tic
            cpu += process_time() - tc
            rss = max(rss, rss_mib())
            if t == end or stationary or all_steps:
                tic = perf_counter()
                record()
                observer += perf_counter() - tic
        if stop and rows[-1]["count_lcb"] is not None and rows[-1]["count_lcb"] > 0.01:
            break
    return dict(
        n=n,
        alpha=alpha,
        prep=prep,
        layout=layout,
        seam_factor=seam_factor,
        all_steps=all_steps,
        buffer=buffer,
        cap=cap,
        dt=dt,
        horizon=horizon,
        reached=t,
        seconds=seconds,
        cpu_s=cpu,
        observer_s=observer,
        process_rss_mib=rss,
        point_risk=1e-9,
        histogram_source=reference.name if obs else None,
        snapshot_profile=snapshots.name if snapshots else None,
        signed_reference="exact stationary amplitude"
        if stationary
        else "defect-count lower bound only",
        signed_peak=max(
            (r["signed"] for r in rows if r["signed"] is not None), default=None
        ),
        peak_lower_bound=max([r["count_lcb"] or 0 for r in rows]),
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("alpha", type=float)
    parser.add_argument("prep", choices=["uniform", "pairs"])
    parser.add_argument(
        "buffer", type=parse_buffer, help="symmetric radius or left,right widths"
    )
    parser.add_argument("cap", type=int)
    parser.add_argument("dt", type=float)
    parser.add_argument("--time", type=float, default=8.0)
    parser.add_argument("--samples", type=int, default=32768)
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--snapshots", type=Path)
    parser.add_argument(
        "--layout",
        choices=["folded", "moving", "stream", "contracted"],
        default="folded",
    )
    parser.add_argument("--seam-factor", type=int, default=1)
    parser.add_argument(
        "--all-steps", action="store_true", help="retain every numerical endpoint"
    )
    args = parser.parse_args()
    data = run(
        args.n,
        args.alpha,
        args.prep,
        args.buffer,
        args.cap,
        args.dt,
        args.time,
        args.samples,
        args.stop,
        args.snapshots,
        args.layout,
        args.seam_factor,
        args.all_steps,
    )
    label = (
        "x".join(map(str, args.buffer))
        if isinstance(args.buffer, tuple)
        else str(args.buffer)
    )
    dest = OUT / (
        f"scaling_n{args.n}_a{args.alpha:g}_{args.prep}_b{label}_c{args.cap}_h{args.dt:g}_t{args.time:g}"
        + ("_stop" if args.stop else "")
        + ("_" + args.layout if args.layout != "folded" else "")
        + (f"_work{args.seam_factor}" if args.seam_factor != 1 else "")
        + ("_every" if args.all_steps else "")
        + ".json"
    )
    dest.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    print(
        dest.name,
        data["reached"],
        data["peak_lower_bound"],
        data["signed_peak"],
        data["cpu_s"],
        flush=True,
    )
