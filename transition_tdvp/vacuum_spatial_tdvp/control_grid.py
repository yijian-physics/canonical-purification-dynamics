"""Matched prescriptions for the connected finite-chain tangent controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from .control_run import run


def cases(group):
    if group == "size":
        for model in ("pump", "s120"):
            for n in (2, 3, 4, 5, 6, 7, 8):
                yield (
                    model,
                    n,
                    4 ** (n // 2),
                    32.0,
                    0.2,
                    1 / 1024,
                    1e-8,
                    180.0,
                    "guarded",
                )
    elif group == "cap":
        for n in (4, 6, 8):
            for model in ("pump", "s120"):
                for cap in (8, 16, 32):
                    if cap >= 4 ** (n // 2):
                        continue
                    yield model, n, cap, 8.0, 0.15, 1 / 1024, 0.001, 130.0, "guarded"
    elif group == "mesh":
        for model in ("pump", "s120"):
            for mesh in (0.1, 0.05):
                for n in (4, 6, 8):
                    yield (
                        model,
                        n,
                        4 ** (n // 2),
                        8.0,
                        mesh,
                        1 / 1024,
                        1e-8,
                        150.0,
                        "guarded",
                    )
            for h in (1 / 4096, 1 / 256):
                yield model, 6, 64, 8.0, 0.1, h, 1e-8, 120.0, "guarded"
    elif group == "projector_controls":
        for model, cap, mesh, cutoff, stop, scheme in (
            ("pump", 12, 0.1, 0.0003, 8, "guarded"),
            ("s120", 16, 0.1, 0.0003, 8, "guarded"),
            ("s120", 8, 0.1, 0.002, 8, "guarded"),
            ("s120", 8, 0.2, 1e-8, 8, "rk4"),
            ("s120", 8, 0.1, 1e-8, 4, "midpoint"),
        ):
            yield model, 6, cap, float(stop), mesh, 1 / 1024, cutoff, 150.0, scheme
        for model in ("pump", "s120"):
            for mesh in (0.075, 0.0375):
                yield model, 6, 16, 8.0, mesh, 1 / 1024, 0.001, 150.0, "guarded"
    elif group == "diffusion":
        for n in (4, 6, 8):
            yield (
                "pump",
                n,
                4 ** (n // 2),
                float(n * n),
                0.15,
                1 / 1024,
                1e-8,
                220.0,
                "guarded",
            )
    else:
        raise ValueError(group)


def work(case):
    return run(*case)["status"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "groups",
        nargs="+",
        choices=("size", "cap", "mesh", "diffusion", "projector_controls"),
    )
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for _ in pool.map(
            work, [case for group in args.groups for case in cases(group)]
        ):
            pass
