"""Prespecified finite-grid launcher with clean worker processes for RSS measurements."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
import subprocess
import sys
from .ring_runs import Case


def grid(group):
    base = Case()
    arms = ("A", "G")
    if group == "train":
        for n, cap in ((6, 4), (6, 8), (8, 8), (8, 16), (10, 20)):
            for arm in arms:
                for h in (
                    (0.3, 0.15, 0.075, 0.0375) if n == 6 and cap == 8 else (0.3, 0.15)
                ):
                    yield replace(
                        base,
                        n=n,
                        cap=cap,
                        arm=arm,
                        work=min(48, max(16, cap * 2)),
                        h=h,
                        budget=100,
                    )
        for arm in arms:
            for metric in (
                ("identity", "product", "pair")
                if arm == "A"
                else ("identity", "product", "pair", "jacobi")
            ):
                yield replace(base, arm=arm, metric=metric, T=2.0, h=0.15)
            for scheme in ("rk4", "midpoint"):
                for warm in (True, False):
                    yield replace(
                        base, arm=arm, scheme=scheme, warm=warm, T=2.0, h=0.15
                    )
            for h in (0.15, 0.075):
                yield replace(base, arm=arm, h=h, initial_cap=2, T=8.0)
        return
    if group == "cross":
        for n, cap, work in (
            (6, 8, 16),
            (8, 4, 16),
            (8, 16, 32),
            (10, 24, 48),
            (12, 24, 48),
        ):
            for arm in arms:
                for h in (0.15, 0.075) if n <= 10 else (0.15,):
                    yield replace(
                        base,
                        n=n,
                        cap=cap,
                        arm=arm,
                        work=work,
                        h=h,
                        metric="cross",
                        group="cross",
                        budget=125,
                    )
        for arm in arms:
            for metric in ("chain1", "chain2", "lowcross"):
                yield replace(
                    base, arm=arm, cap=4, metric=metric, T=2.0, h=0.15, group="cross"
                )
        return
    if group == "strict":
        for arm in arms:
            for tol in (0.001, 0.0001):
                for t in (0.5, 8.0):
                    yield replace(
                        base,
                        arm=arm,
                        T=t,
                        h=0.25,
                        strict=tol,
                        group="strict",
                        budget=120,
                    )
        return
    if group == "selected":
        for n, cap, work in (
            (6, 8, 16),
            (8, 16, 32),
            (10, 24, 32),
            (12, 32, 48),
            (14, 32, 48),
        ):
            for alpha in (0.15, 0.46, 0.8) if n <= 10 else (0.15, 0.44, 0.8):
                for arm in arms:
                    for h in (0.15, 0.075) if n <= 8 and alpha == 0.46 else (0.15,):
                        yield replace(
                            base,
                            arm=arm,
                            alpha=alpha,
                            n=n,
                            cap=cap,
                            work=work,
                            h=h,
                            metric="cross" if arm == "A" else "product",
                            group=group,
                            budget=55 if n <= 10 else 45,
                        )
        return
    if group == "certfine":
        for n, h, T, tol in (
            (6, 0.12, 8.0, 1e-5),
            (8, 0.15, 0.5, 1e-4),
            (8, 0.15, 8.0, 1e-4),
        ):
            for arm in arms:
                yield replace(
                    base,
                    n=n,
                    cap=2 ** (n // 2),
                    work=2 ** (n // 2),
                    arm=arm,
                    h=h,
                    T=T,
                    strict=tol,
                    metric="cross" if arm == "A" else "product",
                    budget=90,
                    group=group,
                )
        return
    if group == "frontier":
        for n, cap, work, h in (
            (10, 32, 32, 0.15),
            (10, 32, 32, 0.075),
            (12, 32, 48, 0.15),
            (12, 32, 48, 0.075),
            (14, 40, 56, 0.15),
        ):
            for arm in arms:
                yield replace(
                    base,
                    n=n,
                    cap=cap,
                    arm=arm,
                    work=work,
                    h=h,
                    metric="cross" if arm == "A" else "product",
                    budget=120 if n < 14 else 90,
                    group=group,
                )
        return
    if group == "long":
        for n, cap, work, h, T in (
            (6, 8, 16, 0.2, 32.0),
            (8, 16, 32, 0.2, 32.0),
            (10, 24, 32, 0.2, 16.0),
        ):
            for arm in arms:
                yield replace(
                    base,
                    n=n,
                    cap=cap,
                    arm=arm,
                    work=work,
                    h=h,
                    T=T,
                    metric="cross" if arm == "A" else "product",
                    budget=90.0,
                    group=group,
                )
        return
    if group == "rescue":
        for n, cap, work, h in (
            (12, 32, 64, 0.22),
            (14, 32, 48, 0.22),
            (14, 32, 48, 0.14),
        ):
            for arm in arms:
                yield replace(
                    base,
                    n=n,
                    cap=cap,
                    arm=arm,
                    work=work,
                    h=h,
                    metric="cross" if arm == "A" else "product",
                    budget=230.0,
                    group=group,
                    refined=True,
                )
        return
    if group == "timing":
        for n, cap, T in ((6, 8, 8.0), (8, 4, 2.0)):
            for rep in range(3):
                for arm in ("A", "G") if rep % 2 == 0 else ("G", "A"):
                    yield replace(
                        base,
                        n=n,
                        cap=cap,
                        arm=arm,
                        work=16,
                        h=0.15,
                        T=T,
                        metric="cross" if arm == "A" else "product",
                        budget=90.0,
                        group=group,
                        refined=True,
                        repeat=rep,
                    )
        return
    if group == "held":
        for n, cap, work in (
            (6, 8, 16),
            (8, 16, 32),
            (10, 24, 48),
            (12, 24, 48),
            (14, 32, 64),
        ):
            for alpha in (0.15, 0.44, 0.46, 0.8) if n <= 10 else (0.15, 0.44, 0.8):
                for arm in arms:
                    for h in (0.15, 0.075) if n <= 8 else (0.15,):
                        yield replace(
                            base,
                            arm=arm,
                            alpha=alpha,
                            n=n,
                            cap=cap,
                            work=work,
                            h=h,
                            group="held",
                            budget=65 if n <= 10 else 55,
                        )
        return
    if group == "large":
        for n in (16, 20, 24, 32):
            for arm in arms:
                yield replace(
                    base,
                    arm=arm,
                    n=n,
                    cap=4,
                    work=12,
                    h=0.2,
                    T=8.0,
                    rtol=1e-5,
                    iterations=16,
                    budget=18,
                    group="large",
                )
        return
    if group == "repeats":
        for n, cap in ((6, 8), (8, 8)):
            for arm in arms:
                for rep in range(1, 4):
                    yield replace(
                        base,
                        arm=arm,
                        n=n,
                        cap=cap,
                        h=0.15,
                        T=2.0,
                        repeat=rep,
                        group=group,
                    )
        return
    raise ValueError(group)


def dispatch(c):
    cmd = [
        sys.executable,
        "-m",
        "transition_tdvp.optimized_comparison.ring_runs",
        json.dumps(asdict(c)),
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", nargs="+")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    cases = {c.name: c for group in a.group for c in grid(group)}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(dispatch, cases.values()))
