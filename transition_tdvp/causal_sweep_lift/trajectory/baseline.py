"""Repeat the two previous production inventories with their unchanged workers."""

import sys
import subprocess
from pathlib import Path
from ...predictor_drift_lift.trajectory import campaign as old

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def jobs():
    index = {k: (phase, j) for phase in ("base", "joint") for j, k in enumerate(old.jobs(phase))}
    for i in range(len(old.CASES)):
        order = ("joint", "ranked")
        for a in order if i % 2 == 0 else order[::-1]:
            phase, j = index[i, a, "own"]
            yield phase, j, f"{i}-{a}-own.json.gz"


def run(cache, dest=DATA):
    for phase, j, filename in jobs():
        if not (dest / filename).exists():
            subprocess.run(
                [
                    sys.executable,
                    "-Bu",
                    "-m",
                    old.__name__,
                    phase,
                    str(cache),
                    "--out",
                    str(dest),
                    "--job",
                    str(j),
                ],
                check=True,
            )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
