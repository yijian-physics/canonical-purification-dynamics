"""A noisy opposite-site pair tests a correlation that a physical clock erases."""

import argparse
from pathlib import Path

import numpy as np

from .lift import clock
from .reference import populations
from .study import OUT, PREPS, one_clock, trajectory, write


def optimum(alpha, h, prob_equal=0.9):
    """Minimum signed error of any unitary omitting the far site, first event.

    Include the entire triple centered at site zero. The other fair sites
    factor out. The two conditional columns have equal norms. Their Gram
    matrices commute, giving the optimal overlap from the two spectra.
    """
    pair = np.array([[prob_equal, 1 - prob_equal], [1 - prob_equal, prob_equal]])
    table = np.repeat(np.tile(pair, (2, 1)), 2, axis=0) / 4

    def spectrum(t):
        f = np.sqrt(t[:, 0]) @ np.sqrt(t[:, 1])
        return np.array([1 + f, max(0, 1 - f)]) / 2

    before, after = spectrum(table), spectrum(clock(alpha, h) @ table)
    return float(np.linalg.norm(np.sqrt(before) - np.sqrt(after)))


def scan(dest=OUT):
    times = np.arange(5) / 4
    rows, info = [], []
    for n in (8, 10, 12, 14, 16):
        for alpha in (0.05, 0.44, 0.8):
            laws = list(populations(n, alpha, times, PREPS["pair"]))
            targets = [np.sqrt(p) for p in laws]
            for t, p in zip(times, laws):
                for r in range((n - 2) // 2):
                    info.append(dict(n=n, alpha=alpha, t=t, center=0, radius=r,
                                     initial_optimum=optimum(alpha, 0.125) if t == 0 else "",
                                     **one_clock(p, n, 0, r, alpha)))
            # All balanced proper windows omit the opposite site at clock zero.
            # Abort after the first failed endpoint for a rejected width.
            for method in ("plane", "polar"):
                for w in range(3, n + 1):
                    l, r = (w - 2) // 2, (w - 3) // 2
                    history, _ = trajectory(n, alpha, "pair", times[:2], targets[:2],
                                            method, l, r)
                    if history[-1]["signed"] <= 0.01:
                        history, _ = trajectory(n, alpha, "pair", times, targets, method, l, r)
                    worst = max(history, key=lambda row: row["signed"])
                    passed = worst["signed"] <= 0.01
                    rows.append(dict(n=n, alpha=alpha, method=method, width=w,
                                     left=l, right=r, dt=0.25, last_t=history[-1]["t"],
                                     peak_observed=worst["signed"], first=history[1]["signed"],
                                     passed=int(passed)))
                    if passed:
                        break
                print(n, alpha, method, w, worst["signed"], flush=True)
        write("pair_locality", info, dest)
        write("pair_widths", rows, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    scan(parser.parse_args().out)
