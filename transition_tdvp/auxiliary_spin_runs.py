"""Onset study of the native local spin jumps in Eq. (4), with complete-cell CMI."""
import argparse
import json
from pathlib import Path

from .benchmarks import run_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        for n, times, bonds in ((6, (.001, .02), (2, 4, 64)), (8, (.02,), (4,))):
            for start in times:
                for chi in bonds:
                    for method in ("A", "I", "II"):
                        row = run_case("auxiliary_spin", method, n, chi, start, 2*start, 2,
                                       rtol=1e-6, maxiter=60, witness_steps=1)
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                        stream.flush()


if __name__ == "__main__":
    main()
