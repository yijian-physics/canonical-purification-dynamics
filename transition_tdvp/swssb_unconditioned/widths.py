"""Balanced window search, including the original single-seed preparation."""

import argparse
from pathlib import Path

import numpy as np

from .reference import populations
from .study import OUT, PREPS, one_clock, trajectory, write


def scan(dest=OUT):
    rows, info = [], []
    times = np.arange(5) / 4
    for n in (8, 10, 12, 14, 16):
        for alpha in (0.05, 0.44, 0.8):
            for prep in ("iid", "edges", "seeded"):
                laws = list(populations(n, alpha, times, PREPS[prep]))
                targets = [np.sqrt(p) for p in laws]
                if prep == "seeded":
                    for t, p in zip(times, laws):
                        for r in range((n - 2) // 2):
                            info.append(dict(n=n, alpha=alpha, prep=prep, t=t,
                                             center=0, radius=r, **one_clock(p, n, 0, r, alpha)))
                for method in ("plane", "polar"):
                    for w in range(3, n + 1):
                        left, right = (w - 2) // 2, (w - 3) // 2
                        history, cpu = trajectory(n, alpha, prep, times, targets,
                                                  method, left, right)
                        worst = max(history, key=lambda v: v["signed"])
                        passed = worst["signed"] <= 0.01
                        rows.append(dict(n=n, alpha=alpha, prep=prep, method=method,
                                         left=left, right=right, width=w, dt=0.25,
                                         horizon=1, peak=worst["signed"], worst_t=worst["t"],
                                         terminal=history[-1]["signed"], cpu_s=cpu,
                                         passed=int(passed)))
                        # Keep the complete plane curves, stop polar on success.
                        if passed and method == "polar":
                            break
                    print(n, alpha, prep, method, w, worst["signed"], flush=True)
            write("widths", rows, dest)
            write("seeded_locality", info, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    scan(parser.parse_args().out)
