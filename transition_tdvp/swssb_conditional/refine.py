"""Additional finite-size controls for splitting, bond, buffer and late relaxation."""

import argparse
from .study import OUT, RATES
import os, sys, subprocess
from concurrent.futures import ThreadPoolExecutor


def configurations(suite):
    if suite == "medium":
        for p in ("uniform", "pairs"):
            for a in (0.05, 0.15, 0.30, 0.44, 0.8, 1.0):
                for c in (12, 20, 32):
                    yield 12, a, p, (4, 4), c, 0.125, 8, "tensor", "natural"
        for a in (0.05, 0.15, 0.8):
            for c in (16, 24, 32):
                yield 16, a, "uniform", (5, 5), c, 0.125, 8, "tensor", "natural"
    elif suite == "accuracy":
        for a in RATES:
            for p in ("uniform", "pairs"):
                for dt in (0.125, 0.0625):
                    for cap in (8, 12, 16):
                        yield 8, a, p, (2, 2), cap, dt, 8, "tensor", "natural"
                for b in ((1, 2), (2, 1), (0, 3)):
                    yield 8, a, p, b, 16, 0.125, 8, "dense", "natural"
                yield 12, a, p, (4, 4), 0, 0.0625, 8, "dense", "natural"
    elif suite == "time":
        for p in ("uniform", "pairs"):
            for a in RATES:
                for r in (1, 2):
                    yield 8, a, p, (r, r), 0, 0.125, 32, "dense", "natural"
                yield 8, a, p, (2, 2), 16, 0.0625, 32, "tensor", "natural"
    elif suite == "size":
        for a in (0.05, 0.15, 0.30, 0.44, 0.8):
            for r in (3, 4, 5, 6):
                yield 16, a, "uniform", (r, r), 0, 0.125, 8, "dense", "natural"
        for a in (0.05, 0.15, 0.80):
            for r in (4, 5, 6):
                yield 16, a, "pairs", (r, r), 0, 0.125, 8, "dense", "natural"
    elif suite == "performance":
        for a in RATES:
            for p in ("uniform", "pairs"):
                for cap in (4, 6, 8, 10, 12, 16):
                    yield 8, a, p, (2, 2), cap, 0.25, 8, "tensor", "natural"


def main(suite, jobs):
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )

    def execute(z):
        n, a, p, b, c, dt, T, backend, layout = z
        key = (
            f"trajectory_{backend}_{p}_n{n}_a{a:g}_b{b[0]}-{b[1]}_c{c}_dt{dt:g}_t{T:g}"
            + (f"_{layout}" if backend == "tensor" else "")
        )
        if not (OUT / (key + ".json.gz")).exists():
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    f"{__package__}.trajectory",
                    str(n),
                    str(a),
                    p,
                    *map(str, b),
                    str(c),
                    "--dt",
                    str(dt),
                    "--horizon",
                    str(T),
                    "--backend",
                    backend,
                    "--layout",
                    layout,
                    "--split",
                ],
                env=env,
                check=True,
            )

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(execute, configurations(suite)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite", choices=["accuracy", "size", "time", "performance", "medium"]
    )
    parser.add_argument("--jobs", type=int, default=1)
    main(**vars(parser.parse_args()))
