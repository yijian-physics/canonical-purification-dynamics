"""Finite S120 root experiments with independent optional small-chain scoring."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
import numpy as np
from .spin import evaluate, physical_basis


def worker_peak_bytes():
    """Convert getrusage's Linux KiB or macOS bytes to bytes."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


@dataclass(frozen=True)
class Case:
    n: int
    t: float
    degree: int
    cap: int
    check_square: bool = True
    spectral: str = "basic"


def dense_score(n, t, cores):
    from ..coherent import spin_interval_xbasis

    # Convert the physical output back to the dephasing basis, only in observer.
    X = physical_basis(cores)
    v = X[0][0]
    for z in X[1:]:
        v = (v @ z.reshape(z.shape[0], -1)).reshape(-1, z.shape[-1])
    x = (
        v.reshape((2, 2) * n)
        .transpose(*range(0, 2 * n, 2), *range(1, 2 * n, 2))
        .reshape(2**n, 2**n)
    )
    rho = spin_interval_xbasis(n, t)
    lam, U = np.linalg.eigh(rho)
    target = (U * np.sqrt(np.maximum(0, lam))) @ U.T
    return dict(
        signed=float(np.linalg.norm(x - target)),
        density=float(np.linalg.norm(x @ x - rho)),
        negative=float(np.linalg.norm(np.minimum(0, np.linalg.eigvalsh(x)))),
        spectral_low=float(lam.min() * 2**n),
        spectral_high=float(lam.max() * 2**n),
    )


OUT = Path(__file__).parent / "results" / "spin"


def run(c):
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"N{c.n}_T{c.t:g}_k{c.degree}_D{c.cap}_s{int(c.check_square)}"
    if c.spectral != "basic":
        name += "_" + c.spectral
    path = OUT / (name + ".json")
    if path.exists():
        prior = json.loads(path.read_text())
        if prior.get("method") != "spectral identity":
            return prior
    start = perf_counter()
    try:
        res = evaluate(**asdict(c))
        report = dict(**res.audit, status="returned")
        if c.n <= 10:
            clock = perf_counter()
            report.update(
                dense_score(c.n, c.t, res.cores), score_seconds=perf_counter() - clock
            )
        if (c.n, c.t, c.degree, c.cap) in (
            (16, 1, 24, 12),
            (32, 2, 8, 10),
            (64, 2, 12, 12),
            (128, 4, 6, 8),
            (256, 4, 6, 8),
        ):
            np.savez_compressed(
                OUT / (name + ".npz"),
                **{f"site_{i}": a for i, a in enumerate(res.cores)},
            )
    except (ArithmeticError, np.linalg.LinAlgError, OverflowError) as exc:
        report = dict(status="failed", reason=str(exc))
    report.update(
        case=asdict(c),
        elapsed=perf_counter() - start,
        process_peak_bytes=worker_peak_bytes(),
    )
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    return report


def design():
    cases = []
    for n in (4, 6, 8, 10):
        for t in (0.02, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0):
            for k, ch in ((6, 4), (12, 8), (24, 12)):
                cases.append(Case(n, t, k, ch))
    for n in (12, 16, 24, 32, 64, 128, 256):
        for t in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
            if n >= 64 and t <= 1:
                continue
            pairs = [(4, 4), (8, 8)] if t < 8 else [(2, 4)]
            if n <= 32 and t <= 2:
                pairs.extend(((12, 10), (24, 12)))
            if n in (32, 64) and t == 2:
                pairs.extend(((8, 10), (12, 12), (24, 16)))
            if t == 4 and n >= 128:
                pairs.append((6, 8))
            for k, ch in pairs:
                cases.append(Case(n, t, k, ch))
    cases.extend(
        Case(n, t, k, ch, spectral="grouped")
        for n in (4, 8, 12, 16, 32, 64, 128, 256)
        for t in (0.5, 1.0, 2.0, 4.0)
        for k, ch in (
            ((16, 12), (32, 16)) if n <= 32 and t <= 1 else ((8, 8), (16, 12))
        )
        if not (n >= 64 and t <= 1) and not (n >= 128 and t == 4 and k > 8)
    )
    cases.extend(
        Case(n, t, k, ch, spectral="strip")
        for n, t in (
            (8, 0.5),
            (16, 0.5),
            (16, 1.0),
            (32, 1.0),
            (64, 1.0),
            (64, 2.0),
            (128, 2.0),
            (256, 2.0),
        )
        for k, ch in ((16, 8), (32, 12), (48, 12))
    )
    return sorted(set(cases), key=lambda c: (c.n, c.t, c.degree, c.cap, c.spectral))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--tier", choices=("small", "large", "grouped", "strip", "all"), default="all"
    )
    args = p.parse_args()
    selected = [
        c
        for c in design()
        if args.tier == "all"
        or (args.tier in ("grouped", "strip") and c.spectral == args.tier)
        or (args.tier in ("small", "large") and (c.n <= 10) == (args.tier == "small"))
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(run, selected):
            print(r["case"], r.get("cp_bound"), r.get("signed"), flush=True)
