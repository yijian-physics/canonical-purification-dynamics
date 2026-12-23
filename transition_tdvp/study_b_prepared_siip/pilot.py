"""Initial opt-in projection pilot. No shared controller changes."""

from dataclasses import dataclass
from time import perf_counter
import numpy as np
from ..compact_siip import ranked, rank_tail


@dataclass(frozen=True)
class Policy:
    orbit: bool = False
    tol: float = 0.0007
    cap: int = 54
    steps: int = 2
    rtol: float = 0.003
    iterations: int = 24
    seed: float = 0.0
    opening: float = 0.0015
    cut: float = 0.00055


def expose(y, op, end, *, policy=Policy(), seconds=180):
    p = policy
    a = perf_counter()
    x, disp, tail, growth = rank_tail.compress(ranked.tt(y), p.cap, p.tol, 4)
    h = -0.5 * np.expm1(-2 * end)
    profile = ranked.Policy(
        newton=p.steps,
        seed=p.seed or 1.0 / np.sqrt(1 - h),
        rtol=p.rtol,
        iterations=p.iterations,
        tol=p.cut,
        newton_tol=p.cut,
        inexact=0,
        retry=False,
        cap=p.cap,
        join=p.opening,
        workspace=8000000,
    )
    b = perf_counter()
    path, info = ranked.expose(
        x.tensors,
        op,
        end,
        policy=profile,
        seconds=None if seconds is None else max(0, seconds - b + a),
    )
    info.update(shift=disp, pre=b - a, pre_rank=x.bond_dimension())
    return [(0.0, y)] + path[1:], info
