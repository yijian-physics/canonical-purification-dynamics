"""Repeat the coherent-onset evolution at larger finite sizes and bond caps."""
import argparse
import json
from pathlib import Path

from .benchmarks import run_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        for n, bonds in ((5, (4, 8, 16)), (6, (4, 8, 64))):
            for chi in bonds:
                for model in ("fermion", "s120"):
                    for method in ("A", "I", "II"):
                        row = run_case(model, method, n, chi, .02, .04, 2, rtol=1e-6,
                                       maxiter=60, witness_steps=1)
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                        stream.flush()


if __name__ == "__main__":
    main()
