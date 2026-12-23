"""Time two periodic storage layouts at identical update, cap, and step size."""

import argparse
import csv
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter, process_time


def one(n, cap, buffer, layout):
    from .tensor import ConditionalRing

    state = ConditionalRing(n, cap, "uniform", layout)
    wall, cpu = perf_counter(), process_time()
    for _ in range(2):
        state.step(0.15, 0.25, buffer)
    secs, cpu_s = perf_counter() - wall, process_time() - cpu
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )
    peak_error = None
    if n <= 12:
        import numpy as np
        from ..spcg_galerkin_scaling.ring_reference import references

        p = next(iter(references(n, 0.15, "uniform", [0.5])))
        peak_error = float(np.linalg.norm(state.dense() - np.sqrt(p)))
    return dict(
        n=n,
        alpha=0.15,
        prep="uniform",
        cap=cap,
        buffer=buffer,
        layout=layout,
        horizon=0.5,
        dt=0.25,
        steps=2,
        gates=state.gates,
        swaps=state.swaps,
        gate_discarded=state.gate_cut,
        seam_discarded=state.seam_cut,
        terminal_signed=peak_error,
        cpu_s=cpu_s,
        wall_s=secs,
        peak_rss_mib=rss,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--one", nargs=4, metavar=("N", "CAP", "B", "LAYOUT"))
    args = ap.parse_args()
    if args.one:
        print(json.dumps(one(*map(int, args.one[:3]), args.one[3])))
        return
    dest = Path(__file__).with_name("results") / "layout.csv"
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    with dest.open("w") as f:
        writer = None
        for n, cap in [(10, 8), (32, 8), (32, 16)]:
            for buffer in (0, 1, 2, 3):
                for layout in ("folded", "moving"):
                    # The folded nine-site gate would assemble 17 binary sites.
                    # Only run that memory-intensive control at the smaller cap.
                    if n == 32 and cap == 16 and buffer == 3 and layout == "folded":
                        continue
                    result = subprocess.check_output(
                        [
                            sys.executable,
                            "-m",
                            __spec__.name,
                            "--one",
                            str(n),
                            str(cap),
                            str(buffer),
                            layout,
                        ],
                        env=env,
                        text=True,
                    )
                    row = json.loads(result)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()


if __name__ == "__main__":
    main()
