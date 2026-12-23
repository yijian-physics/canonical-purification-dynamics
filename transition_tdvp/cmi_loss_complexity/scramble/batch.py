"""One process for each held-out case, control and seed. Skip complete units."""

import argparse
import subprocess
import sys
from pathlib import Path

from .physics import CASES, SEEDS, HERE


def groups():
    for seed in SEEDS:
        for case in CASES:
            for mode in ("change", "preserve") if CASES[case][3] else ("change",):
                yield case, mode, seed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "data")
    out = parser.parse_args().out
    for case, mode, seed in groups():
        if not all(
            (out / f"{case}-{mode}-{seed}-{suffix}.csv.gz").exists() for suffix in ("rows", "cuts")
        ):
            subprocess.run(
                [
                    sys.executable,
                    "-Bu",
                    "-m",
                    __package__ + ".run",
                    case,
                    mode,
                    str(seed),
                    "--out",
                    str(out),
                ],
                check=True,
            )
