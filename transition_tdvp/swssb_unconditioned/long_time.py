"""Longer connected trajectories, including the original single-seed input."""

import argparse
from pathlib import Path

import numpy as np

from .study import OUT, PREPS, populations, trajectory, write


def scan(dest=OUT):
    rows = []
    n = 16
    times = np.arange(33) / 4
    for alpha in (0.05, 0.44, 0.8):
        for prep in ("iid", "seeded", "edges"):
            refs = [np.sqrt(p) for p in populations(n, alpha, times, PREPS[prep])]
            for method in ("plane", "polar"):
                for l, r in ((3, 3), (6, 4), (5, 5)):
                    history, cpu = trajectory(n, alpha, prep, times, refs, method, l, r)
                    rows.extend(dict(n=n, alpha=alpha, prep=prep, method=method,
                                     left=l, right=r, dt=0.25, total_cpu_s=cpu, **item)
                                for item in history)
                    print(alpha, prep, method, l, r, max(a["signed"] for a in history),
                          cpu, flush=True)
            write("long_time", rows, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    scan(parser.parse_args().out)
