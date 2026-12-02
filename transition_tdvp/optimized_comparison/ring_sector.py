"""Finite diagonal-algebra controls with enumerated configurations; no reference in stages."""

from dataclasses import dataclass, asdict
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import resource
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from ..swssb import swssb_generator
from ..adaptive_stabilized.scan_tdvp import parity_round, parity
from ..spcg_galerkin_scaling.ring_force import OddFrame, pcg
from ..spcg_galerkin_scaling.ring_reference import references
from .ring_runs import GRID

OUT = Path(__file__).parent / "results" / "sector"


@dataclass(frozen=True)
class Config:
    n: int
    rate: float
    cap: int
    arm: str
    h: float
    T: float = 8.0

    @property
    def key(self):
        return f"N{self.n}_{self.rate:g}_c{self.cap}_{self.arm}_h{self.h:g}_t{self.T:g}"


def solve(c):
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / (c.key + ".json.gz")
    if dest.exists():
        return
    start = perf_counter()
    gen = swssb_generator(c.n, c.rate)
    odd = parity(c.n).astype(bool)

    def retract(x):
        z, cores, _ = parity_round(x, c.n, c.cap)
        return z, cores

    def deriv(current):
        x, cores = current
        if x[odd].min() <= 0:
            raise ArithmeticError("nonpositive occupied amplitude")
        s = OddFrame(cores)
        rhs = gen @ (x * x)
        inv = np.divide(0.5, x, out=np.zeros_like(x), where=odd)
        if c.arm == "A":
            y = rhs * inv
            v = s.project(y)
            count = 0
        else:
            b = s.project(rhs)
            v, info = pcg(
                lambda z: s.project(2 * x * z),
                b,
                np.zeros_like(b),
                lambda z: s.project(inv * z),
                2 * x[odd].min(),
                1e-9 * max(1e-8, np.linalg.norm(b)),
                120,
            )
            count = info["iterations"]
        return v - x * (x @ v), count

    x = odd / np.sqrt(odd.sum())
    state = retract(x)
    times = [0.0]
    saved = [state[0]]
    steps = 0
    iters = 0
    t = 0.0
    status = "complete"
    for stop in sorted({c.T, *[u for u in GRID if u < c.T]}):
        while t < stop - 1e-13:
            if perf_counter() - start > 100:
                status = "wall_budget"
                break
            h = min(c.h, stop - t)
            x, _ = state
            try:
                a, ia = deriv(state)
                b, ib = deriv(retract(x + 0.5 * h * a))
                d, id_ = deriv(retract(x + 0.5 * h * b))
                e, ie = deriv(retract(x + h * d))
                state = retract(x + h * (a + 2 * b + 2 * d + e) / 6)
            except ArithmeticError as err:
                status = str(err)
                break
            t = stop if h == stop - t else t + h
            iters += ia + ib + id_ + ie
            steps += 1
            saved.append(state[0])
            times.append(t)
        if status != "complete":
            break
    elapsed = perf_counter() - start
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1048576 if sys.platform == "darwin" else 1024
    )
    scores = []
    for time, root, p in zip(times, saved, references(c.n, c.rate, "uniform", times)):
        exact = np.sqrt(np.maximum(0.0, p))
        e = np.linalg.norm(exact - root)
        row = dict(t=time, error=e, density_l1=np.linalg.norm(root**2 - p, 1))
        if time in GRID or time == times[-1]:
            s = [
                np.linalg.svd(exact.reshape(2**j, -1), compute_uv=False)
                for j in range(1, c.n // 2 + 1)
            ]
            rank_error = max(np.linalg.norm(v[c.cap :]) for v in s)
            approx, _, _ = parity_round(exact, c.n, c.cap)
            row.update(floor=rank_error, ttsvd=np.linalg.norm(exact - approx))
        scores.append(row)
    out = dict(
        case=asdict(c),
        scores=scores,
        steps=steps,
        elapsed=elapsed,
        reached=t,
        status=status,
        scoring_seconds=perf_counter() - start - elapsed,
        rss_mib=peak_rss,
        iterations=iters,
    )
    with gzip.open(dest, "wt") as f:
        json.dump(out, f, allow_nan=False)
    print(c.key, status, t, max(v["error"] for v in scores), flush=True)


def grid(group):
    sizes = [
        (6, 4),
        (6, 8),
        (8, 4),
        (8, 8),
        (8, 16),
        (10, 16),
        (10, 24),
        (10, 32),
        (12, 24),
        (12, 32),
        (12, 40),
        (14, 32),
        (14, 48),
    ]
    for n, cap in sizes:
        if group == "small" and n > 10 or group == "large" and n <= 10:
            continue
        for alpha in (0.15, 0.44, 0.46, 0.8) if n <= 10 else (0.15, 0.44, 0.8):
            for arm in ("A", "G"):
                for h in (0.15, 0.075) if alpha == 0.44 or n <= 8 else (0.15,):
                    yield Config(n, alpha, cap, arm, h)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=("small", "large", "all"))
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(solve, grid(args.group)))
