"""Compare projected source assembly on identical stored roots in fresh processes."""

import argparse
import csv
import json
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np

from ..root_only_certified import ring_tt as tt
from ..root_only_certified.ring_solver import Frame
from ..root_only_certified.ring_native import fetch
from .ring_channel import source
from .ring_fused import rhs


OUT = Path(__file__).with_name("results")
ARCHIVE = OUT.parents[1] / "optimized_comparison" / "results" / "ring"
CASES = ((8, 8, 16), (12, 32, 48), (14, 32, 48))


def load(n, cap, work):
    pattern = f"rescue_{n}_0.44_{cap}_G_8_*_{work}_product_rk4_*.npz"
    options = sorted(ARCHIVE.glob(pattern))
    if not options:
        options = sorted(ARCHIVE.glob(f"*_{n}_0.44_{cap}_G_*_{work}_product_rk4_*.npz"))
    for path in options:
        with np.load(path) as z:
            ids = [i for i, t in enumerate(z["times"]) if abs(t - 1.0) < 1e-10]
            if ids:
                return path.name, fetch(z, z["indices"][ids[0]], n)
    raise FileNotFoundError(pattern)


def one(k, mode, dest):
    n, cap, work = CASES[k]
    sourcefile, x = load(n, cap, work)
    tt.FAST_REDUCE.set(True)
    frame = Frame(x)
    start = perf_counter()
    cpu = process_time()
    if mode == "fused":
        b, r, peak = rhs(frame, x, 0.44, work)
    else:
        y, r, peak = source(x, 0.44, work, compress=mode == "rounded")
        b = frame.encode(y)
    wall = perf_counter() - start
    used = process_time() - cpu
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1048576 if sys.platform == "darwin" else 1024
    )
    np.save(dest, b)
    print(
        json.dumps(
            dict(
                n=n,
                cap=cap,
                work=work,
                bond=x.bond,
                t=1.0,
                source=sourcefile,
                mode=mode,
                seconds=wall,
                cpu_seconds=used,
                rss_mib=rss,
                peak_tt_bond=peak,
                radius=r,
                dimension=frame.dimension,
            )
        )
    )


def main():
    rows = []
    with TemporaryDirectory() as tmp:
        for k in range(len(CASES)):
            for rep in range(3):
                order = ("rounded", "explicit", "fused")
                order = order[rep:] + order[:rep]
                vectors = {}
                trial = []
                for mode in order:
                    file = str(Path(tmp) / f"{k}_{mode}.npy")
                    p = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            __spec__.name,
                            "--case",
                            str(k),
                            "--mode",
                            mode,
                            "--out",
                            file,
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    row = json.loads(p.stdout)
                    row["repeat"] = rep
                    trial.append(row)
                    vectors[mode] = np.load(file)
                for a in trial:
                    a["relative_to_uncompressed"] = np.linalg.norm(
                        vectors[a["mode"]] - vectors["explicit"]
                    ) / np.linalg.norm(vectors["explicit"])
                rows.extend(trial)
    with (OUT / "ring_frozen.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", type=int)
    p.add_argument("--mode")
    p.add_argument("--out")
    args = p.parse_args()
    if args.case is not None:
        one(args.case, args.mode, args.out)
    else:
        main()
