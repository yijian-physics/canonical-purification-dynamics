"""Compare separately regenerated tapes without identifying different tensor bytes."""

import csv
import io
import sys
from pathlib import Path

import numpy as np

from . import TC, digest, guess, name, sample
from .core import chain_distance


def compare(folder):
    buffer = io.StringIO()
    out = csv.writer(buffer, lineterminator="\n")
    out.writerow(["n", "done", "prior", "fresh", "raw_distance"])
    for n in [11, 17]:
        for i in range(6 if n == 11 else 1):
            with np.load(folder / name(n, 0.5, TC) / f"{i}.npz") as f:
                trial = [f[f"arr_{j}"] for j in range(n)]
            read = sample if n == 11 else guess.sample
            old, _ = read(n, 0.5, TC, i)
            distance = chain_distance(old, trial)
            out.writerow([n, i, digest(old), digest(trial), distance])
    return buffer.getvalue()


if __name__ == "__main__":
    print(compare(Path(sys.argv[1])), end="")
