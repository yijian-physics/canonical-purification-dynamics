"""Find the first passing paired-site preparation width without assuming monotonicity."""

import csv
from pathlib import Path

from .pump import clocks
from .pump_benchmark import score
from .pump_sweep import prepare


def search(n, gamma):
    times = [0.0, *clocks(8.0, 0.25)]
    # A single failing endpoint rejects a width. Visiting the late transient
    # first avoids expensive early-time solves on already excluded widths.
    probes = [8.0, 6.25, 5.25, 4.25]
    times = probes + [t for t in times if t not in probes]
    target = 0.01
    for width in range(1, n + 1):
        errors = {}
        for t in times:
            errors[t] = score(prepare(n, gamma, t, width), t, gamma)[0]
            if errors[t] > target:
                break
        worst = max(errors, key=errors.get)
        peak = errors[worst]
        passed = peak <= target and len(errors) == len(times)
        yield dict(
            n=n, gamma=gamma, width=width, target=target, probes=len(errors),
            worst_tested_t=worst, largest_tested_error=peak, passed=passed,
        )
        if passed:
            if target == 0.001:
                return
            target = 0.001
            if peak <= target:
                return


def main():
    path = Path(__file__).parent / "results" / "local_pump" / "widths.csv"
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as out:
        writer = None
        for n in (32, 64, 128, 256):
            for gamma in (1.0, 0.0):
                for row in search(n, gamma):
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    if row["passed"]:
                        print(row, flush=True)
                        out.flush()


if __name__ == "__main__":
    main()
