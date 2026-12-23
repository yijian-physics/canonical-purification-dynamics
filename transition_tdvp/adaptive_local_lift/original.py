"""Exact replication of the original seven-site comparison and nine-site global controls."""

import sys, threading
from pathlib import Path
from ..dynamical_markov import lift_run as old, lift_prefix
from ..scaling_adaptive_siip.cross import watchdog

DATA = Path(__file__).parent / "data/original"


def main(case):
    DATA.mkdir(exist_ok=True, parents=True)
    threading.Thread(target=watchdog, daemon=True).start()
    if case == "diagnostic":
        a, b = old.trial(7, 0.5, 4, 6, 32, 0.05)
        old.save(DATA / "legacy.csv", a)
        old.save(DATA / "gate.csv.gz", b)
        old.save(DATA / "exact.csv.gz", list(lift_prefix.history(7, 0.5, 4, 6, a, b)))
    else:
        v = float(case)
        a, b = old.trial(9, v, 9, 9, 256, 0.08)
        old.save(DATA / ("full9_%s.csv" % case), a)
        old.save(DATA / ("full9_%s.csv.gz" % case), b)


if __name__ == "__main__":
    main(sys.argv[1])
