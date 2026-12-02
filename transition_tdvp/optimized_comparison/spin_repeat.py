"""Alternate separately launched one-thread S120 runs at two path-accuracy targets."""

import os
import json
import subprocess
import sys
from .spin_evolution import Config
from dataclasses import asdict


def main():
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    for rep in (1, 2, 3):
        arms = ("S-PCG", "S-II-P") if rep % 2 else ("S-II-P", "S-PCG")
        for arm in arms:
            for cap in (8, 16):
                cfg = Config(
                    4,
                    arm,
                    cap,
                    16,
                    0.75,
                    0.125,
                    order=4,
                    rk=(2 if cap == 8 else 4),
                    iterations=24,
                    range_check="spectrum",
                    chart=("native" if cap == 8 else "split"),
                    metric=("charge-spectrum" if cap == 8 else "local-spectrum"),
                    shift=1e-6,
                    rtol=1e-7,
                    relative=0.18,
                    policy="repeat-isolated",
                    rep=rep,
                )
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "transition_tdvp.optimized_comparison.spin_runs",
                        "custom",
                        "--config",
                        json.dumps(asdict(cfg)),
                    ],
                    env=env,
                    check=True,
                )


if __name__ == "__main__":
    main()
