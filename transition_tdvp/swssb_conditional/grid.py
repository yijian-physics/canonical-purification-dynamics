"""Run the archived finite-size comparisons in independent single-BLAS-thread processes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
from .study import OUT, RATES


def cases(suite):
    for prep in ("uniform", "pairs"):
        for alpha in RATES:
            if suite == "tune-siip":
                for cap, tol in (
                    (4, 0.003),
                    (8, 0.003),
                    (12, 0.003),
                    (12, 0.0003),
                    (16, 0.0003),
                ):
                    yield (
                        "baseline",
                        ["siip", 8, alpha, prep, cap, "--atol", tol],
                        f"baseline_siip_{prep}_n8_a{alpha:g}_c{cap}_t8_tol{tol:g}",
                    )
                for cap, tol in ((16, 0.0008), (24, 0.0003)):
                    yield (
                        "baseline",
                        ["siip", 12, alpha, prep, cap, "--atol", tol],
                        f"baseline_siip_{prep}_n12_a{alpha:g}_c{cap}_t8_tol{tol:g}",
                    )
            elif suite == "baselines":
                for tol in (0.0008, 0.00005):
                    yield (
                        "baseline",
                        ["siip", 8, alpha, prep, 16, "--atol", tol],
                        f"baseline_siip_{prep}_n8_a{alpha:g}_c16_t8_tol{tol:g}",
                    )
                yield (
                    "baseline",
                    ["original", 8, alpha, prep, 16],
                    f"baseline_original_{prep}_n8_a{alpha:g}_c16_t8_dt0.25_r5",
                )
            elif suite == "dense":
                for n in (8, 12):
                    for r in range((n - 4) // 2 + 1):
                        yield (
                            "trajectory",
                            [n, alpha, prep, r, r, 0, "--backend", "dense", "--split"],
                            f"trajectory_dense_{prep}_n{n}_a{alpha:g}_b{r}-{r}_c0_dt0.25_t8",
                        )
            elif suite == "tensor":
                for r, cap in ((0, 4), (1, 8), (2, 4), (2, 8), (2, 16)):
                    yield (
                        "trajectory",
                        [8, alpha, prep, r, r, cap, "--split"],
                        f"trajectory_tensor_{prep}_n8_a{alpha:g}_b{r}-{r}_c{cap}_dt0.25_t8_folded",
                    )


def main(suite, jobs):
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )

    def execute(case):
        module, args, key = case
        if not (OUT / (key + ".json.gz")).exists():
            subprocess.run(
                [sys.executable, "-m", f"{__package__}.{module}", *map(str, args)],
                check=True,
                env=env,
            )

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(execute, cases(suite)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["baselines", "dense", "tensor", "tune-siip"])
    p.add_argument("--jobs", type=int, default=1)
    main(**vars(p.parse_args()))
